#include "ts/turn_record.hpp"
#include "ts/observation.hpp"
#include "ts/action_mask.hpp"
#include "ts/canonical.hpp"
#include "ts/map_data.hpp"
#include "ts/card_data.hpp"
#include "ts/scoring.hpp"
#include "ts/ops.hpp"
#include "ts/space_race.hpp"
#include <cstring>
#include <algorithm>
#include <array>
#include <utility>

namespace ts {

namespace {

// The map facts the observation reads for every country, gathered once per process: the borders
// between countries, and each country's static board features (stability, battleground,
// superpower adjacency, region and sub-region) laid out as a board row from each side's point of
// view, so an observation copies them instead of recomputing them for 84 countries.
//
// Profiled on 2,439 positions of the E7 network's own games, the board block was 78% of an
// observation (4.5 of 5.7 us), and most of that was asking the same questions again: the
// realignment modifier recomputed control for every neighbour of every country -- some 670
// control computations for 84 countries -- and the regional scoring recomputed it six times
// over. Control is now computed once and the rest reads it.
struct BoardStatic {
    // Each border once, as (a, b) with a < b. Neighbour lists are mutually symmetric and repeat
    // no one (engine test MapTest.NeighbourListsAreSymmetricWithoutRepeats), so counting a border
    // from both ends counts every country's neighbours exactly once.
    std::array<std::pair<uint8_t, uint8_t>, 256> borders{};
    size_t num_borders = 0;
    // [0]: the US's point of view, [1]: the USSR's.
    std::array<std::array<float, 84 * V23_BOARD_FEATURES>, 2> rows{};
};

BoardStatic build_board_static() noexcept {
    BoardStatic b;
    for (uint8_t i = 0; i < 84; ++i) {
        const auto& c_info = MapData::get_country(i);
        for (uint8_t n = 0; n < c_info.num_neighbors; ++n) {
            const uint8_t j = c_info.neighbors[n];
            if (j < 84 && j > i && b.num_borders < b.borders.size()) b.borders[b.num_borders++] = {i, j};
        }
        for (int side = 0; side < 2; ++side) {
            const Player me = side == 0 ? Player::US : Player::USSR;
            const Player opp = side == 0 ? Player::USSR : Player::US;
            float* row = &b.rows[side][i * V23_BOARD_FEATURES];
            row[3] = static_cast<float>(c_info.stability) / 5.0f;
            row[4] = c_info.battleground ? 1.0f : 0.0f;
            row[8] = (c_info.superpower_adjacent == me) ? 1.0f : 0.0f;
            row[9] = (c_info.superpower_adjacent == opp) ? 1.0f : 0.0f;
            const size_t r_idx = static_cast<size_t>(c_info.region);
            if (r_idx < 6) row[10 + r_idx] = 1.0f;
            row[16] = c_info.in_western_europe ? 1.0f : 0.0f;
            row[17] = c_info.in_eastern_europe ? 1.0f : 0.0f;
            row[18] = c_info.in_southeast_asia ? 1.0f : 0.0f;
        }
    }
    return b;
}

const BoardStatic& board_static() noexcept {
    static const BoardStatic b = build_board_static();
    return b;
}

// Net realignment modifier for `p` in `country_id`: neighbours `p` controls minus neighbours the
// opponent controls (counted by the caller from control computed once), then the influence
// comparison, superpower adjacency and Iran-Contra -- the dice advantage of a realignment roll.
int16_t compute_net_realign_mod(const GameState& state, Player p, uint8_t country_id,
                                int16_t my_mod, int16_t opp_mod) noexcept {
    if (country_id >= 84 || p == Player::NONE) return 0;
    const auto& c_info = MapData::get_country(country_id);
    Player opp = (p == Player::US) ? Player::USSR : Player::US;

    uint8_t my_inf = state.countries[country_id].get_influence(p);
    uint8_t opp_inf = state.countries[country_id].get_influence(opp);
    if (my_inf > opp_inf) my_mod++;
    else if (opp_inf > my_inf) opp_mod++;

    if (c_info.superpower_adjacent == p) my_mod++;
    if (c_info.superpower_adjacent == opp) opp_mod++;

    if (p == Player::US && state.has_flag(effect_bits::IRAN_CONTRA_ACTIVE)) my_mod -= 1;
    if (opp == Player::US && state.has_flag(effect_bits::IRAN_CONTRA_ACTIVE)) opp_mod -= 1;

    return my_mod - opp_mod;
}

// Influence `mine` lacks to control a country of `stability` against `theirs`: the stability itself, or
// the margin over the other side, whichever is more; 0 once controlled. Board slots 24 and 25 read it / 5,
// capped at obs_features::BOARD_DEFICIT_CAP unless the model reads obs_features::UNCAPPED_DEFICIT.
int influence_deficit(int stability, int mine, int theirs) noexcept {
    return std::max({0, stability - mine, theirs + stability - mine});
}

// The observation written straight to its three blocks, wherever the caller keeps them.
void extract_into(const GameState& state, Player perspective, float* board, float* cards,
                  float* globals) noexcept {
    Player my_player = perspective;
    if (my_player == Player::NONE) {
        my_player = (state.ctx().decision_player != Player::NONE)
            ? state.ctx().decision_player : state.phasing_player;
        if (my_player == Player::NONE) my_player = Player::US;
    }
    const Player opp_player = (my_player == Player::US) ? Player::USSR : Player::US;

    // 1. Board features (84 * 26) -- canonical (myself vs opponent).
    //
    // can_my_realign and can_opp_realign used to sit between "can coup" and the node count.
    // can_realign is exactly can_coup_or_realign, and can_coup is that plus "The Reformer blocks
    // USSR coups in Europe", so the pair said almost nothing the coup pair does not -- 168 floats
    // for one late-war card. They are not computed here at all, which is also why this loop does
    // not call Operations::can_realign.
    //
    // Control is computed once per country and read by everything below that needs it: the
    // control features, the realignment modifier's neighbour counts, and the regional scoring in
    // the global block. The static features come from board_static()'s row for this side.
    const BoardStatic& stat = board_static();
    std::memcpy(board, stat.rows[my_player == Player::US ? 0 : 1].data(),
                84 * V23_BOARD_FEATURES * sizeof(float));
    Player control[84];
    for (uint8_t i = 0; i < 84; ++i) control[i] = Scoring::get_country_control(state, i);
    // Placement and coup legality for every country from both sides, in four calls rather than
    // 336. Coup legality is asked regardless of phase because the nuclear-hazard feature asks it
    // regardless of phase; the coup features are gated on the phase below, as they always were.
    const std::array<uint64_t, 2> my_place = Operations::placeable_countries(state, my_player);
    const std::array<uint64_t, 2> opp_place = Operations::placeable_countries(state, opp_player);
    const std::array<uint64_t, 2> my_coup = Operations::coupable_countries(state, my_player);
    const std::array<uint64_t, 2> opp_coup = Operations::coupable_countries(state, opp_player);
    auto has = [](const std::array<uint64_t, 2>& m, uint8_t i) { return ((m[i >> 6] >> (i & 63)) & 1) != 0; };
    int16_t my_neighbours[84] = {};
    int16_t opp_neighbours[84] = {};
    for (size_t e = 0; e < stat.num_borders; ++e) {
        const auto [a, b] = stat.borders[e];
        my_neighbours[a] += control[b] == my_player;
        opp_neighbours[a] += control[b] == opp_player;
        my_neighbours[b] += control[a] == my_player;
        opp_neighbours[b] += control[a] == opp_player;
    }

    for (uint8_t i = 0; i < 84; ++i) {
        const auto& c_info = MapData::get_country(i);
        const size_t offset = i * V23_BOARD_FEATURES;

        const float my_inf = static_cast<float>(my_player == Player::US ? state.countries[i].us_influence : state.countries[i].ussr_influence);
        const float opp_inf = static_cast<float>(my_player == Player::US ? state.countries[i].ussr_influence : state.countries[i].us_influence);

        board[offset + 0] = my_inf / 10.0f;
        board[offset + 1] = opp_inf / 10.0f;

        // Net realignment modifier: the dice advantage, normalised by 5.
        const int16_t net_realign = compute_net_realign_mod(state, my_player, i, my_neighbours[i],
                                                            opp_neighbours[i]);
        board[offset + 2] = std::clamp(static_cast<float>(net_realign) / 5.0f, -1.0f, 1.0f);

        // 3, 4, 8..18: static (board_static).

        const Player ctrl = control[i];
        board[offset + 5] = (ctrl == my_player) ? 1.0f : 0.0f;
        board[offset + 6] = (ctrl == opp_player) ? 1.0f : 0.0f;

        // 1.0 if couping here would take DEFCON to 1 and lose the game outright: a coup in a
        // battleground lowers DEFCON by 1, so at DEFCON 2 a legal one there is a nuclear loss. The base
        // ignores Nuclear Subs and the Cuban Missile Crisis, as every network trained before 2026-12-07 read it;
        // the slot as the coup plays it (Operations::coup_loses_game) is obs_features::COUP_LOSS_SLOT.
        board[offset + obs_features::BOARD_COUP_LOSES] =
            (state.defcon <= 2 && c_info.battleground && has(my_coup, i)) ? 1.0f : 0.0f;

        bool can_my_place = false;
        bool can_opp_place = false;
        if (state.current_phase == Phase::SETUP) {
            auto check_setup_place = [&](Player pl) -> bool {
                if (pl == Player::USSR) return c_info.in_eastern_europe;
                if (state.ctx().pending_ops_value == 0) return c_info.in_western_europe;
                return state.countries[i].us_influence > 0;
            };
            can_my_place = check_setup_place(my_player);
            can_opp_place = check_setup_place(opp_player);
        } else {
            can_my_place = has(my_place, i);
            can_opp_place = has(opp_place, i);
        }
        board[offset + 19] = can_my_place ? 1.0f : 0.0f;
        board[offset + 20] = can_opp_place ? 1.0f : 0.0f;

        const bool can_my_coup = (state.current_phase != Phase::SETUP) && has(my_coup, i);
        const bool can_opp_coup = (state.current_phase != Phase::SETUP) && has(opp_coup, i);
        board[offset + 21] = can_my_coup ? 1.0f : 0.0f;
        board[offset + 22] = can_opp_coup ? 1.0f : 0.0f;

        board[offset + 23] = static_cast<float>(state.ctx().node_count(i)) / 5.0f;

        // Influence deficit to my control (how many Ops it would take to reach control), and to the opponent's.
        const int stab = static_cast<int>(c_info.stability);
        board[offset + obs_features::BOARD_MY_DEFICIT] = std::min(
            static_cast<float>(influence_deficit(stab, static_cast<int>(my_inf), static_cast<int>(opp_inf))) / 5.0f,
            obs_features::BOARD_DEFICIT_CAP);
        board[offset + obs_features::BOARD_OPP_DEFICIT] = std::min(
            static_cast<float>(influence_deficit(stab, static_cast<int>(opp_inf), static_cast<int>(my_inf))) / 5.0f,
            obs_features::BOARD_DEFICIT_CAP);
    }

    // The card and global blocks are written sparsely, so they start from zero.
    std::memset(cards, 0, 110 * card_slots::V23_FEATURES * sizeof(float));
    std::memset(globals, 0, 100 * sizeof(float));

    // 2. Card features (110 * 14) -- canonical (myself vs opponent).
    //
    // The counts below are keyed off the card's location alone, which is why the China Card
    // override further down cannot disturb them: it is fixed at ONGOING_EVENT and so counts
    // toward neither hand.
    uint8_t draw_pile_cnt = 0;
    uint8_t discard_pile_cnt = 0;
    uint8_t my_hand_cnt = 0;
    uint8_t opp_hand_cnt = 0;

    const auto& ctx = state.ctx();
    for (uint8_t i = 1; i <= 110; ++i) {
        const auto& c_info = CardData::get_card(i);
        const size_t offset = static_cast<size_t>(i - 1) * card_slots::V23_FEATURES;
        const CardLocation loc = state.card_locations[i];

        // Defaults to DECK_OR_HIDDEN, which is where anything the chain below does not claim
        // ends up -- in practice HEADLINE_COMMITTED, a card face down in the headline, which is
        // then given its owner's hand slot further down.
        size_t slot = card_slots::DECK_OR_HIDDEN;
        if (loc == CardLocation::UNAVAILABLE) {
            slot = card_slots::NOT_IN_GAME;
        } else if (loc == CardLocation::DRAW_DECK) {
            slot = card_slots::DECK_OR_HIDDEN;
            draw_pile_cnt++;
        } else if (in_hand_of(loc, my_player)) {
            slot = card_slots::MY_HAND;
            my_hand_cnt++;
        } else if (in_hand_of(loc, opp_player)) {
            // A card the opponent holds that I have seen is public knowledge and gets its own
            // slot; one I have not seen goes back in with the draw deck, because from here those
            // two are the same thing. Anything else would leak the hand.
            slot = known_to_opponent(loc) ? card_slots::KNOWN_OPPONENT_HAND
                                          : card_slots::DECK_OR_HIDDEN;
            opp_hand_cnt++;
        } else if (loc == CardLocation::DISCARD_PILE) {
            slot = card_slots::DISCARD;
            discard_pile_cnt++;
        } else if (loc == CardLocation::REMOVED_FROM_GAME) {
            slot = card_slots::REMOVED;
        } else if (loc == CardLocation::ONGOING_EVENT) {
            slot = card_slots::ONGOING;
        } else if (loc == CardLocation::PEEKED_TEMP) {
            // Our Man in Tehran's five cards are the US's to see; to the USSR they are still the draw
            // deck (audit E-14, 2026-11-22: they showed in the USSR's view, which the afterstate
            // critic records).
            bool tehran = false;   // the cards Our Man in Tehran's US is looking at (cards drawn in the open are public)
            for (size_t d = 0; d <= state.ctx_stack_depth && d < state.ctx_stack.size(); ++d) {
                tehran = tehran || state.ctx_stack[d].resolving_card == card_ids::OUR_MAN_IN_TEHRAN;
            }
            if (my_player == Player::US || !tehran) {
                slot = card_slots::PEEKED;
            } else {
                slot = card_slots::DECK_OR_HIDDEN;
                draw_pile_cnt++;
            }
        }

        // The China Card is not in card_locations and must not be. It is fixed at ONGOING_EVENT
        // for the whole game because the cards that scan a hand -- Grain Sales To Soviets, Five
        // Year Plan, Missile Envy, The Cambridge Five, Terrorism -- test membership through
        // card_locations, and a hand variant there would let it be stolen, discarded or forced,
        // which the rules forbid. So the observation reads china_card_holder directly, which is
        // public knowledge: both players always know who holds it.
        //
        // Without this the card block showed it as an ongoing event in every position, to holder
        // and opponent alike, and the card branch never saw the one card that is always safe to
        // play -- 4 Ops, no event of its own, so it can never fire an opponent event and can never
        // move DEFCON. Whether it is playable *this* turn stays in global_features[11]; being face
        // down does not take it out of the hand.
        if (i == card_ids::THE_CHINA_CARD) {
            slot = (state.china_card_holder == my_player) ? card_slots::MY_HAND
                 : (state.china_card_holder == opp_player) ? card_slots::KNOWN_OPPONENT_HAND
                 : card_slots::DECK_OR_HIDDEN;
        }

        cards[offset + slot] = 1.0f;

        const size_t base = card_slots::PROPERTY_BASE;
        cards[offset + base + 0] = static_cast<float>(c_info.ops) / 4.0f;
        const float rel_side = (c_info.side == my_player) ? 1.0f
                             : ((c_info.side == opp_player) ? -1.0f : 0.0f);
        cards[offset + base + 1] = rel_side;
        cards[offset + base + 2] = static_cast<float>(c_info.era) / 2.0f;
        cards[offset + base + 3] = c_info.one_time ? 1.0f : 0.0f;
        cards[offset + base + 4] = c_info.is_scoring ? 1.0f : 0.0f;

        // The card this decision belongs to. resolving_card is the card whose event is
        // executing; pending_op_card is the one whose Ops are being spent. They are usually the
        // same card and are both marked, because "which card am I in the middle of" is the
        // question this feature answers. Without it the network was asked to place a point with
        // no indication of what it was spending.
        //
        // Graded across the whole chain, not a flag on the top frame. Events nest -- Missile
        // Envy takes a card whose Event fires, and that Event can make its opponent discard a
        // card whose Event fires in turn -- and a model mid-chain could previously see only the
        // innermost card. Walking ctx_stack costs no extra floats, because the slot is already
        // one per card.
        float active = 0.0f;
        for (size_t d = 0; d <= state.ctx_stack_depth && d < state.ctx_stack.size(); ++d) {
            const DecisionContext& frame = state.ctx_stack[d];
            if (frame.resolving_card != i && frame.pending_op_card != i) continue;
            active = (d == state.ctx_stack_depth) ? card_slots::ACTIVE_NOW
                                                  : card_slots::ACTIVE_SUSPENDED;
            if (d == state.ctx_stack_depth) break;
        }

        // The card committed to resolve after this one. Both headlines are revealed together and
        // then resolved in Ops order, so while the first is resolving the second is public and
        // known to be next -- which the model could see the owner of (HEADLINE_SECOND_MINE) but
        // not the identity of.
        if (active == 0.0f && state.headline_stage == 1 &&
            state.headline_second_card == i) {
            active = card_slots::ACTIVE_NEXT;
        }

        // A card committed to the headline has no branch in the location chain above, so it
        // arrives here as DECK_OR_HIDDEN -- indistinguishable from a card still in the deck.
        // That hides a player's own headline from them, and hides the opponent's once both are
        // revealed, which is public information. Both go to their owner's hand slot: the card
        // has technically left the hand, but whose it is and that it is in play is what the slot
        // is read for, and a dedicated slot would cost 110 floats to say the same thing.
        if (loc == CardLocation::HEADLINE_COMMITTED) {
            const Player owner = (state.headline_us_card == i) ? Player::US
                               : (state.headline_ussr_card == i) ? Player::USSR
                               : Player::NONE;
            if (owner != Player::NONE) {
                float* row = &cards[offset];
                for (size_t sl = 0; sl < 8; ++sl) row[sl] = 0.0f;
                row[(owner == my_player) ? card_slots::MY_HAND
                                         : card_slots::KNOWN_OPPONENT_HAND] = 1.0f;
                // Committed to the headline is in play. Only raise it -- a card already
                // resolving must not be demoted to "next".
                if (active < card_slots::ACTIVE_NOW) {
                    active = (state.headline_stage == 1 && state.headline_second_card == i)
                        ? card_slots::ACTIVE_NEXT : card_slots::ACTIVE_NOW;
                }
            }
        }

        // The headline card I have already picked, before the other side picks: it is still in my
        // hand, but it is committed, and I know it -- without this a first picker's position after the
        // pick was bit-identical whichever card it chose (audit E-16, 2026-11-22). Only my own pick:
        // the opponent's stays hidden until both are revealed.
        if (state.current_phase == Phase::HEADLINE && state.headline_stage == 0 && in_hand_of(loc, my_player) &&
            i == ((my_player == Player::US) ? state.headline_us_card : state.headline_ussr_card) &&
            active < card_slots::ACTIVE_NOW) {
            active = card_slots::ACTIVE_NOW;
        }

        cards[offset + card_slots::ACTIVE_CARD] = active;
    }

    // 3. Global features (72 board-and-track, then the 28-float decision context).
    const float my_vp = (my_player == Player::US) ? static_cast<float>(state.victory_points) : -static_cast<float>(state.victory_points);
    globals[0] = my_vp / 20.0f; // +1.0 = I am at +20 VP, -1.0 = I am at -20 VP
    globals[1] = static_cast<float>(state.defcon) / 5.0f;

    const float my_mil_ops = static_cast<float>(my_player == Player::US ? state.us_mil_ops : state.ussr_mil_ops);
    const float opp_mil_ops = static_cast<float>(my_player == Player::US ? state.ussr_mil_ops : state.us_mil_ops);
    globals[2] = my_mil_ops / 5.0f;
    globals[3] = opp_mil_ops / 5.0f;

    const float my_space = static_cast<float>(my_player == Player::US ? state.us_space_track : state.ussr_space_track);
    const float opp_space = static_cast<float>(my_player == Player::US ? state.ussr_space_track : state.us_space_track);
    globals[4] = my_space / 8.0f;
    globals[5] = opp_space / 8.0f;

    globals[6] = static_cast<float>(state.turn) / 10.0f;
    globals[7] = static_cast<float>(state.action_round) / 8.0f;
    globals[8] = (state.phasing_player == my_player) ? 1.0f : -1.0f;
    globals[9] = static_cast<float>(state.current_phase) / 6.0f;
    globals[10] = (state.china_card_holder == my_player) ? 1.0f : -1.0f;
    globals[11] = state.china_card_playable ? 1.0f : 0.0f;

    // Bits 0..44 only. The span is global_features[12..56]: 57 and 58 are defcon_dropped_to_2
    // and ctx_stack_depth, assigned just below, so a loop to 47 would write bits 45 and 46
    // (SPACE_USSR_ATTEMPT_1/2) and have them overwritten on the next two lines. Their information
    // reaches the model through global_features[59]/[60] instead. Anything added at bit >= 45
    // needs its own feature; it will not appear here.
    for (size_t b = 0; b < 45; ++b) {
        globals[12 + b] = ((state.persistent_effects & (1ULL << b)) != 0) ? 1.0f : 0.0f;
    }

    globals[57] = state.defcon_dropped_to_2 ? 1.0f : 0.0f;
    globals[58] = static_cast<float>(state.ctx_stack_depth) / 3.0f;
    globals[59] = static_cast<float>(state.get_space_turns_used(my_player)) / 2.0f;
    globals[60] = static_cast<float>(state.get_space_turns_used(opp_player)) / 2.0f;

    // Side identity.
    globals[61] = (my_player == Player::US) ? 1.0f : 0.0f; // I_AM_US

    // Deck tracking.
    globals[62] = static_cast<float>(draw_pile_cnt) / 100.0f;
    globals[63] = static_cast<float>(discard_pile_cnt) / 100.0f;

    // Real-time regional scoring VP differentials for the 6 regions.
    for (size_t r = 0; r < 6; ++r) {
        auto summary = Scoring::evaluate_region_with_control(state, static_cast<Region>(r), control);
        int16_t net = summary.net_delta;
        // Europe Control ends the game, but its control_vp is 0 against domination_vp 7, so
        // net_delta ranks a won position *below* a dominated one -- about 6 against 12 once
        // battlegrounds and adjacency are added. Report the win as a win; the engine's own
        // shaping potential already special-cases this the same way.
        // E9 (owner, 2026-11-22): Europe Control reads +/-100 VP (`EUROPE_CONTROL_VP`), an amount that always means an
        // instant win whatever the score -- +/-5.0 here, far beyond anything another region can show (about 0.5); it
        // read 20 (1.0), a margin the VP slot could cancel, then 40 (2.0) for E9's first hours. Only Europe's slot is
        // widened, to exactly that amount.
        bool europe_control = false;
        if (static_cast<Region>(r) == Region::EUROPE) {
            if (summary.us_status == RegionalStatus::CONTROL)         { net = effect_bits::EUROPE_CONTROL_VP; europe_control = true; }
            else if (summary.ussr_status == RegionalStatus::CONTROL)  { net = -effect_bits::EUROPE_CONTROL_VP; europe_control = true; }
        }
        const float my_region_vp = (my_player == Player::US) ? static_cast<float>(net) : -static_cast<float>(net);
        const float lim = europe_control ? effect_bits::EUROPE_CONTROL_VP / 20.0f : 1.0f;
        globals[64 + r] = std::clamp(my_region_vp / 20.0f, -lim, lim);
    }

    globals[70] = static_cast<float>(opp_hand_cnt) / 10.0f;
    globals[71] = static_cast<float>(my_hand_cnt) / 10.0f;

    // 4. Decision context. Every field here is a pure function of the state, so an observation
    // remains reproducible from a GameState alone -- which is what lets a run branch from a
    // snapshot, and what any decision-time search will need.
    const size_t dt = static_cast<size_t>(ctx.decision_type);
    if (dt < 8) globals[ctx_slots::DECISION_TYPE + dt] = 1.0f;

    // op_mode is only meaningful while an Op is being spent; SELECT_OP_MODE is where it is
    // chosen, and before that the field holds whatever the last Op left. Gate on there being a
    // pending Op so it reads as "no mode" rather than as a stale one.
    if (ctx.pending_op_card != 0 || ctx.decision_type == DecisionType::POINT_NODE) {
        const size_t om = static_cast<size_t>(ctx.op_mode);
        if (om < 3) globals[ctx_slots::OP_MODE + om] = 1.0f;
    }

    globals[ctx_slots::REMAINING_STEPS]    = static_cast<float>(ctx.remaining_steps) / 7.0f;
    globals[ctx_slots::PENDING_OPS_VALUE]  = static_cast<float>(ctx.pending_ops_value) / 5.0f;
    globals[ctx_slots::MAX_PER_COUNTRY]    = static_cast<float>(ctx.max_per_country) / 5.0f;
    // Compatibility, until the observation is next revised: an influence Ops play reads 1 here,
    // as it did when it could stop with points unspent, although CONFIRM_DONE is no longer
    // offered in it. Every checkpoint so far saw 1 there; the mask is what tells a model the stop
    // is gone. The engine's own flag is truthful -- it is only this slot that keeps the old value.
    // The frame's own flag, the same in every view (HONEST_CONTEXT's form, the mask's CONFIRM_DONE, is the decider's
    // alone: allow_early_stop_slot).
    globals[ctx_slots::ALLOW_EARLY_STOP]   = allow_early_stop_slot(state, false);
    // 255 means "no branch chosen", which is neither of these.
    globals[ctx_slots::TIMING_OPS_FIRST]   = (ctx.timing_branch == 0) ? 1.0f : 0.0f;
    globals[ctx_slots::TIMING_EVENT_FIRST] = (ctx.timing_branch == 1) ? 1.0f : 0.0f;
    globals[ctx_slots::EVENT_GRANTED_OPS]  = ctx.event_granted_ops ? 1.0f : 0.0f;
    globals[ctx_slots::SUPPRESS_OP_EVENT]  = ctx.suppress_op_card_event ? 1.0f : 0.0f;

    // Headline stage and resolution order. Which card resolves first is a mechanic (Space box 4
    // lets a player see the opponent's headline before choosing), and none of this reached the
    // model before.
    globals[ctx_slots::HEADLINE_STAGE] =
        static_cast<float>(state.headline_stage) / 3.0f;
    globals[ctx_slots::HEADLINE_FIRST_MINE] =
        (state.headline_first_owner == my_player) ? 1.0f : 0.0f;
    globals[ctx_slots::HEADLINE_SECOND_MINE] =
        (state.headline_second_owner == my_player) ? 1.0f : 0.0f;

    // Chernobyl's forbidden region, one-hot. All zero when it is not in play.
    if (state.has_flag(effect_bits::CHERNOBYL_ACTIVE)) {
        const size_t ch = static_cast<size_t>(
            (state.persistent_effects & effect_bits::CHERNOBYL_REGION_MASK)
            >> effect_bits::CHERNOBYL_REGION_SHIFT);
        if (ch < 6) globals[ctx_slots::CHERNOBYL_REGION + ch] = 1.0f;
    }
}

}  // namespace

void Observation::extract(const GameState& state, Player perspective,
                          ObservationBufferV23* out_buf) noexcept {
    if (!out_buf) return;
    extract_into(state, perspective, out_buf->board_features, out_buf->card_features,
                 out_buf->global_features);
}

void extract_observation(const GameState& state, Player perspective,
                         ObservationBufferV23* out_buf) noexcept {
    Observation::extract(state, perspective, out_buf);
}

namespace {

// Containment / Brezhnev +1, Red Scare / Purge -1: the shift every card's Ops gets for `p`.
float ops_modifier(const GameState& state, Player p) noexcept {
    if (p == Player::NONE) return 0.0f;
    const bool raise = state.has_flag(p == Player::US ? effect_bits::CONTAINMENT_ACTIVE
                                                      : effect_bits::BREZHNEV_DOCTRINE_ACTIVE);
    const bool purge = state.has_flag(p == Player::US ? effect_bits::PURGE_US_ACTIVE
                                                      : effect_bits::PURGE_USSR_ACTIVE);
    return static_cast<float>((raise ? 1 : 0) - (purge ? 1 : 0));
}

}  // namespace

float allow_early_stop_slot(const GameState& state, bool honest_context) noexcept {
    const auto& ctx = state.ctx();
    if (!honest_context) return (ctx.allow_early_stop || ctx.is_ops_influence_play()) ? 1.0f : 0.0f;
    if (ctx.decision_type == DecisionType::NONE) return 0.0f;
    uint8_t mask[FLAT_ACTION_SPACE_SIZE];
    ActionMask::generate_flat_mask_212(state, mask);
    return mask[flat_slots::CONFIRM_DONE] ? 1.0f : 0.0f;
}

bool reads_stop_slot(const GameState& state, Player perspective) noexcept {
    const Player decider = state.ctx().decision_player;
    return decider == Player::NONE || perspective == Player::NONE || perspective == decider;
}

size_t extract_observation_features(const GameState& state, Player perspective, uint32_t features,
                                    float* out) noexcept {
    // Straight into `out`: building it in an ObservationBufferV23 and copying it across cost a
    // tenth of the observation (0.8 of 7.7 us).
    static_assert(OBS_SIZE_V23 == 84 * V23_BOARD_FEATURES + 110 * card_slots::V23_FEATURES + 100);
    // The optional blocks read the same side the base did: NONE resolves exactly as extract_into
    // resolves it (audit E-15, 2026-11-22: they used to read NONE raw and come out zero).
    if (perspective == Player::NONE) {
        perspective = (state.ctx().decision_player != Player::NONE) ? state.ctx().decision_player
                                                                     : state.phasing_player;
        if (perspective == Player::NONE) perspective = Player::US;
    }
    extract_into(state, perspective, out, out + 84 * V23_BOARD_FEATURES,
                 out + 84 * V23_BOARD_FEATURES + 110 * card_slots::V23_FEATURES);
    size_t at = OBS_SIZE_V23;
    if (features & obs_features::OPS_BUDGET) {
        const auto& ctx = state.ctx();
        const Player decider = ctx.decision_player;
        out[at + 0] = (ctx.decision_type == DecisionType::SELECT_PLAY_MODE && ctx.pending_op_card != 0 &&
                       decider != Player::NONE)
            ? static_cast<float>(Operations::grant_ops_for_card(state, ctx.pending_op_card, decider)) / 5.0f
            : 0.0f;
        out[at + 1] = ops_modifier(state, perspective);
        out[at + 2] = ops_modifier(state, get_opponent(perspective));
        at += obs_features::OPS_BUDGET_WIDTH;
    }
    if (features & obs_features::LAST_PLAY) {
        // P59: the opponent's last completed card play, seen from the perspective.
        namespace of = obs_features;
        float* b = out + at;
        std::fill(b, b + of::LAST_PLAY_WIDTH, 0.0f);
        const Player opp = get_opponent(perspective);
        const LastPlayRecord& r = state.last_play[seat_index(opp)];
        if (r.card != 0) {
            for (size_t i = 0; i < 84; ++i) {
                b[of::LAST_PLAY_OPP_DELTA + i] = static_cast<float>(r.own_delta[i]) / of::LAST_PLAY_DELTA_SCALE;
                b[of::LAST_PLAY_MY_DELTA + i] = static_cast<float>(r.other_delta[i]) / of::LAST_PLAY_DELTA_SCALE;
            }
            const uint8_t use = static_cast<uint8_t>(r.use);
            if (use >= static_cast<uint8_t>(PlayUse::EVENT) && use <= static_cast<uint8_t>(PlayUse::SPACE)) {
                b[of::LAST_PLAY_USE + use - 1] = 1.0f;
            }
            const CardInfo& c = CardData::get_card(r.card);
            b[of::LAST_PLAY_OPS] = static_cast<float>(c.ops) / of::LAST_PLAY_OPS_SCALE;
            b[of::LAST_PLAY_WHOSE_EVENT] = c.side == perspective ? 1.0f : (c.side == opp ? -1.0f : 0.0f);
            b[of::LAST_PLAY_THIS_TURN] = r.turn == state.turn ? 1.0f : 0.0f;
        }
        at += of::LAST_PLAY_WIDTH;
    }
    if (features & obs_features::TURN_RECORD) {
        // P65: the turn's public micro-actions (GameState::turn_record), seen from the perspective.
        namespace of = obs_features;
        float* b = out + at;
        std::fill(b, b + of::TURN_RECORD_WIDTH, 0.0f);
        const TurnRecord& r = state.turn_record;
        const Player opp = get_opponent(perspective);
        const float sign = perspective == Player::US ? 1.0f : -1.0f;
        for (uint8_t i = 0; i < r.count && i < of::TURN_RECORD_ROWS; ++i) {
            const turn_record::Fields e = turn_record::decode(r.entries[i]);
            float* row = b + static_cast<size_t>(i) * of::TURN_RECORD_FIELDS;
            const bool mine_us = perspective == Player::US;
            row[0] = 1.0f;
            row[1] = e.who == perspective ? 1.0f : (e.who == opp ? -1.0f : 0.0f);
            row[2] = static_cast<float>(static_cast<uint8_t>(e.decision_type));
            row[3] = static_cast<float>(e.primary);
            row[4] = static_cast<float>(e.secondary);
            row[5] = static_cast<float>(e.flags);
            row[6] = static_cast<float>(e.card);
            row[7] = e.country < 84 ? static_cast<float>(e.country) : -1.0f;
            row[8] = static_cast<float>(mine_us ? e.us_before : e.ussr_before) / of::TURN_RECORD_INFLUENCE_SCALE;
            row[9] = static_cast<float>(mine_us ? e.ussr_before : e.us_before) / of::TURN_RECORD_INFLUENCE_SCALE;
            row[10] = static_cast<float>(mine_us ? e.us_after : e.ussr_after) / of::TURN_RECORD_INFLUENCE_SCALE;
            row[11] = static_cast<float>(mine_us ? e.ussr_after : e.us_after) / of::TURN_RECORD_INFLUENCE_SCALE;
            row[12] = static_cast<float>(e.defcon) / 5.0f;
            row[13] = sign * static_cast<float>(e.vp) / 20.0f;
        }
        b[of::TURN_RECORD_ROWS * of::TURN_RECORD_FIELDS] = static_cast<float>(r.count) / of::TURN_RECORD_ROWS;
        b[of::TURN_RECORD_ROWS * of::TURN_RECORD_FIELDS + 1] = r.overflow ? 1.0f : 0.0f;
        at += of::TURN_RECORD_WIDTH;
    }
    if (features & obs_features::PLACEMENT_LEGAL) {
        const auto& ctx = state.ctx();
        if (ctx.decision_type == DecisionType::POINT_NODE && ctx.decision_player == perspective &&
            (state.current_phase == Phase::SETUP || ctx.op_mode == OpMode::INFLUENCE)) {
            uint8_t mask[FLAT_ACTION_SPACE_SIZE];
            ActionMask::generate_flat_mask_212(state, mask);
            for (uint8_t i = 0; i < 84; ++i) {
                out[static_cast<size_t>(i) * V23_BOARD_FEATURES + obs_features::BOARD_MY_PLACEABLE] =
                    mask[flat_slots::NODE + i] ? 1.0f : 0.0f;
            }
        }
    }
    if (features & obs_features::PLACEMENT_ORDER) {
        // Only where a canonical run's floor is in force and has not been released for this choice (some legal target
        // at or above it): a country with access below the floor reads 0.5.
        const auto& ctx = state.ctx();
        const uint32_t order = canonical::run_order(state);
        const int floor = order != 0 ? canonical::floor_rank(state) : -1;
        if (floor >= 0 && ctx.decision_player == perspective) {
            uint8_t mask[FLAT_ACTION_SPACE_SIZE];
            ActionMask::generate_flat_mask_212(state, mask);
            bool released = true;
            for (uint8_t i = 0; i < 84; ++i) {
                if (mask[flat_slots::NODE + i] && canonical::rank_in(state, order, i) >= floor) released = false;
            }
            if (!released) {
                for (uint8_t i = 0; i < 84; ++i) {
                    float& slot = out[static_cast<size_t>(i) * V23_BOARD_FEATURES + obs_features::BOARD_MY_PLACEABLE];
                    if (slot > 0.0f && canonical::rank_in(state, order, i) < floor) slot = obs_features::BOARD_BLOCKED_BY_ORDER;
                }
            }
        }
    }
    if (features & obs_features::UNCAPPED_DEFICIT) {
        // Slots 24 and 25 as the base writes them, without the cap.
        const bool us = perspective == Player::US;
        for (uint8_t i = 0; i < 84; ++i) {
            const int stab = static_cast<int>(MapData::get_country(i).stability);
            const int mine = us ? state.countries[i].us_influence : state.countries[i].ussr_influence;
            const int theirs = us ? state.countries[i].ussr_influence : state.countries[i].us_influence;
            float* row = out + static_cast<size_t>(i) * V23_BOARD_FEATURES;
            row[obs_features::BOARD_MY_DEFICIT] = static_cast<float>(influence_deficit(stab, mine, theirs)) / 5.0f;
            row[obs_features::BOARD_OPP_DEFICIT] = static_cast<float>(influence_deficit(stab, theirs, mine)) / 5.0f;
        }
    }
    if (features & obs_features::HONEST_CONTEXT) {
        const auto& ctx = state.ctx();
        float* g = out + 84 * V23_BOARD_FEATURES + 110 * card_slots::V23_FEATURES;
        const DecisionType dt = ctx.decision_type;
        // A frame spending Ops: begin_op_mode opened it, with a card's (or an event's) Ops and no Event resolving in
        // it -- its target choices and its coup and realignment dice. Not the choices that pick the card, its use and
        // its op mode, and not a Space Race roll, which also holds its card in pending_op_card.
        const bool spending = ctx.pending_op_card != 0 && ctx.resolving_card == 0 &&
                              (dt == DecisionType::POINT_NODE ||
                               (dt == DecisionType::ROLL_DIE &&
                                (ctx.pending_roll == RollType::COUP || ctx.pending_roll == RollType::REALIGNMENT)));
        for (size_t k = 0; k < 3; ++k) g[ctx_slots::OP_MODE + k] = 0.0f;
        const size_t om = static_cast<size_t>(ctx.op_mode);
        if (spending && om < 3) g[ctx_slots::OP_MODE + om] = 1.0f;
        // The Event owed after these Ops: fire_owed_event's own test, on the Ops' spender -- the decider, or at a coup
        // or realignment die (decided by no one) the roller, who is the spender there.
        const Player spender = ctx.decision_player != Player::NONE ? ctx.decision_player : ctx.roll_actor;
        g[ctx_slots::TIMING_OPS_FIRST] =
            (spending && spender != Player::NONE && !ctx.suppress_op_card_event &&
             ctx.timing_branch == static_cast<uint8_t>(TimingBranch::OPS_FIRST) &&
             CardData::is_opponent_card(ctx.pending_op_card, spender)) ? 1.0f : 0.0f;
        // The decider's alone (owner, 2026-12-15): whether the mover may stop or pass can turn on its hidden hand, so
        // every other view reads 0 here; obs_features::LEAKY_STOP puts the decider's value back in every view.
        g[ctx_slots::ALLOW_EARLY_STOP] =
            (features & obs_features::LEAKY_STOP) || reads_stop_slot(state, perspective)
                ? allow_early_stop_slot(state, true) : 0.0f;
    }
    if (features & obs_features::RELATIVE_EFFECTS) {
        float* g = out + 84 * V23_BOARD_FEATURES + 110 * card_slots::V23_FEATURES + obs_features::GLOBAL_EFFECT_BITS;
        if (perspective == Player::USSR) {
            for (const auto& [a, b] : obs_features::RELATIVE_EFFECT_PAIRS) std::swap(g[a], g[b]);
        }
        const bool us = perspective == Player::US;
        g[obs_features::RELATIVE_ATTEMPT_1] =
            state.has_flag(us ? effect_bits::SPACE_US_ATTEMPT_1 : effect_bits::SPACE_USSR_ATTEMPT_1) ? 1.0f : 0.0f;
        g[obs_features::RELATIVE_ATTEMPT_2] =
            state.has_flag(us ? effect_bits::SPACE_US_ATTEMPT_2 : effect_bits::SPACE_USSR_ATTEMPT_2) ? 1.0f : 0.0f;
    }
    if (features & obs_features::OWN_KNOWN) {
        // P60 form A (owner, 2026-11-30): slot 2 on every card of mine whose holder is public. After the base's
        // headline override, which wrote the rows below. A HEADLINE_COMMITTED card is always revealed: both headlines
        // reach it together, once both are chosen (state_machine.cpp); before that a chosen card keeps its hand
        // location, and so its known mark.
        const Player opp = get_opponent(perspective);
        const uint8_t shown = SpaceRace::revealed_headline(state, opp);    // mine, revealed to a box-4 opponent
        const uint8_t my_headline = perspective == Player::US ? state.headline_us_card : state.headline_ussr_card;
        float* cards = out + 84 * V23_BOARD_FEATURES;
        for (uint8_t i = 1; i <= 110; ++i) {
            const CardLocation loc = state.card_locations[i];
            const bool public_mine =
                i == card_ids::THE_CHINA_CARD
                    ? state.china_card_holder == perspective
                    : (in_hand_of(loc, perspective) && (known_to_opponent(loc) || (shown != 0 && i == shown))) ||
                          (loc == CardLocation::HEADLINE_COMMITTED && my_headline == i);
            if (public_mine) cards[static_cast<size_t>(i - 1) * card_slots::V23_FEATURES +
                                  card_slots::KNOWN_OPPONENT_HAND] = 1.0f;
        }
    }
    if (features & obs_features::COUP_LOSS_SLOT) {
        // Slot 7 as the coup plays it (Operations::coup_loses_game), among the coups the perspective may make: at its
        // own choice of a coup target, the targets that choice offers (ActionMask::coup_choice_targets, the mask's own
        // generation -- an Event's coup or a region-locked free coup can offer fewer than can_coup); at any other
        // decision, can_coup. Without such a choice, a Cuban Missile Crisis against the perspective, or the US under
        // Nuclear Subs, that is the base's slot (a legal battleground coup at DEFCON <= 2), so only those states are
        // rewritten.
        uint8_t targets[84];
        const bool choosing = state.ctx().decision_player == perspective &&
                              ActionMask::coup_choice_targets(state, targets);
        if (choosing || cuban_missile_crisis_against(state, perspective) ||
            (perspective == Player::US && state.has_flag(effect_bits::NUCLEAR_SUBS_ACTIVE))) {
            for (uint8_t i = 0; i < 84; ++i) {
                const bool may = choosing ? targets[i] != 0 : Operations::can_coup(state, perspective, i);
                out[static_cast<size_t>(i) * V23_BOARD_FEATURES + obs_features::BOARD_COUP_LOSES] =
                    (may && Operations::coup_loses_game(state, perspective, i)) ? 1.0f : 0.0f;
            }
        }
    }
    if (features & obs_features::HEADLINE_REVEAL) {
        const uint8_t c = SpaceRace::revealed_headline(state, perspective);
        if (c != 0) {
            float* row = out + 84 * V23_BOARD_FEATURES + static_cast<size_t>(c - 1) * card_slots::V23_FEATURES;
            for (size_t sl = 0; sl < 8; ++sl) row[sl] = 0.0f;
            row[card_slots::KNOWN_OPPONENT_HAND] = 1.0f;
            row[card_slots::ACTIVE_CARD] = std::max(row[card_slots::ACTIVE_CARD], card_slots::ACTIVE_NEXT);
        }
    }
    return at;
}

} // namespace ts
