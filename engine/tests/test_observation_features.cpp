// obs_features::UNCAPPED_DEFICIT (owner, 2026-11-26): board slots 24 and 25, the influence each side lacks to
// control a country / 5, written without the base's cap of 2.0 (10 points). Clear, the observation is the
// capped base, bit for bit; set, only slots 24 and 25 of the countries past the cap move. Also every later no-width
// view bit (HONEST_CONTEXT, RELATIVE_EFFECTS, OWN_KNOWN, COUP_LOSS_SLOT), and the gate on global 86 with its OFF
// switch LEAKY_STOP.
#include "test_framework.hpp"
#include "ts/action_mask.hpp"
#include "ts/card_data.hpp"
#include "ts/engine.hpp"
#include "ts/map_data.hpp"
#include "ts/observation.hpp"
#include "ts/card_handlers.hpp"
#include "ts/ops.hpp"
#include "ts/space_race.hpp"

#include <algorithm>
#include <vector>

namespace {

namespace of = ts::obs_features;

std::vector<float> obs(const ts::GameState& s, ts::Player p, uint32_t features) {
    std::vector<float> v(ts::OBS_SIZE_V23 + of::extra_width(features));
    ts::extract_observation_features(s, p, features, v.data());
    return v;
}

float slot(const std::vector<float>& v, uint8_t country, size_t k) {
    return v[static_cast<size_t>(country) * ts::V23_BOARD_FEATURES + k];
}

}  // namespace

TEST(ObservationFeatures, UncappedDeficitWritesTheMarginPastTen) {
    ts::GameState s{};
    ts::Engine::init_game(s, 11);
    const uint8_t wg = ts::MapData::get_country_by_name("West Germany");     // stability 4
    const uint8_t fr = ts::MapData::get_country_by_name("France");           // stability 3
    s.countries[wg].us_influence = 0;
    s.countries[wg].ussr_influence = 40;
    s.countries[fr].us_influence = 5;
    s.countries[fr].ussr_influence = 0;
    for (uint32_t extra : {0u, of::OPS_BUDGET | of::HEADLINE_REVEAL}) {
        const auto ussr_cap = obs(s, ts::Player::USSR, extra);
        const auto ussr = obs(s, ts::Player::USSR, extra | of::UNCAPPED_DEFICIT);
        const auto us_cap = obs(s, ts::Player::US, extra);
        const auto us = obs(s, ts::Player::US, extra | of::UNCAPPED_DEFICIT);
        ASSERT_EQ(ussr.size(), ussr_cap.size());                                  // no width
        // WG, USSR 40 against US 0: the US lacks 40 + 4 = 44 points, 8.8; the base caps it at 2.0.
        ASSERT_EQ(slot(ussr_cap, wg, of::BOARD_OPP_DEFICIT), 2.0f);
        ASSERT_EQ(slot(ussr, wg, of::BOARD_OPP_DEFICIT), 44.0f / 5.0f);
        ASSERT_EQ(slot(ussr, wg, of::BOARD_MY_DEFICIT), 0.0f);                    // controlled: still 0
        ASSERT_EQ(slot(us_cap, wg, of::BOARD_MY_DEFICIT), 2.0f);
        ASSERT_EQ(slot(us, wg, of::BOARD_MY_DEFICIT), 44.0f / 5.0f);
        ASSERT_EQ(slot(us, wg, of::BOARD_OPP_DEFICIT), 0.0f);
        // France, US 5 against 0: the USSR lacks 5 + 3 = 8, under the cap, so both views agree.
        ASSERT_EQ(slot(us, fr, of::BOARD_OPP_DEFICIT), 8.0f / 5.0f);
        ASSERT_EQ(slot(us_cap, fr, of::BOARD_OPP_DEFICIT), 8.0f / 5.0f);
        // Nothing else moves: every other float of both views is the capped one's.
        for (const auto* pair : {&ussr, &us}) {
            const auto& with = *pair;
            const auto& plain = pair == &ussr ? ussr_cap : us_cap;
            for (size_t k = 0; k < with.size(); ++k) {
                if (k == static_cast<size_t>(wg) * ts::V23_BOARD_FEATURES + of::BOARD_MY_DEFICIT ||
                    k == static_cast<size_t>(wg) * ts::V23_BOARD_FEATURES + of::BOARD_OPP_DEFICIT) continue;
                ASSERT_EQ(with[k], plain[k]);
            }
        }
    }
}

TEST(ObservationFeatures, UncappedDeficitClearIsTheBaseBitForBit) {
    // Without the bit the observation is Observation::extract's, capped; with it, on a played-out board, slots 24
    // and 25 equal the base wherever the base is under its cap and exceed it only where the base reads the cap.
    size_t past_cap = 0;
    for (uint64_t seed = 1; seed <= 20; ++seed) {
        ts::GameState s{};
        ts::Engine::init_game(s, seed);
        uint64_t lcg = seed * 2654435761ULL;
        uint8_t mask[ts::FLAT_ACTION_SPACE_SIZE];
        for (int step = 0; step < 4000 && !ts::Engine::is_terminal(s); ++step) {
            ts::Engine::auto_advance_step(s);
            if (ts::Engine::is_terminal(s)) break;
            ts::ObservationBufferV23 base{};
            ts::Observation::extract(s, ts::Player::NONE, &base);
            const auto plain = obs(s, ts::Player::NONE, 0);
            ASSERT_TRUE(std::equal(plain.begin(), plain.begin() + 84 * ts::V23_BOARD_FEATURES, base.board_features));
            const auto with = obs(s, ts::Player::NONE, of::UNCAPPED_DEFICIT);
            for (size_t j = 0; j < with.size(); ++j) {
                const size_t sl = j % ts::V23_BOARD_FEATURES;
                const bool deficit = j < 84 * ts::V23_BOARD_FEATURES &&
                                     (sl == of::BOARD_MY_DEFICIT || sl == of::BOARD_OPP_DEFICIT);
                if (!deficit || plain[j] < of::BOARD_DEFICIT_CAP) {
                    ASSERT_EQ(with[j], plain[j]);
                } else {
                    ASSERT_TRUE(with[j] >= of::BOARD_DEFICIT_CAP);
                    past_cap += with[j] > of::BOARD_DEFICIT_CAP;
                }
            }
            ts::Engine::get_flat_action_mask(s, mask, ts::ActionView::E4);
            int legal[ts::FLAT_ACTION_SPACE_SIZE];
            int n = 0;
            for (int i = 0; i < ts::flat_slots::BASE_SIZE; ++i)
                if (mask[i]) legal[n++] = i;
            ASSERT_TRUE(n > 0);
            lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL;
            ASSERT_TRUE(ts::Engine::step_flat(s, static_cast<uint16_t>(legal[(lcg >> 33) % n]), false));
        }
    }
    ASSERT_TRUE(past_cap > 0);              // the random games did stack past 10 somewhere
}

namespace {

float glob(const std::vector<float>& v, size_t k) {
    return v[84 * ts::V23_BOARD_FEATURES + 110 * ts::card_slots::V23_FEATURES + k];
}

// The decision-context slots HONEST_CONTEXT rewrites: OP_MODE's three, ALLOW_EARLY_STOP, TIMING_OPS_FIRST.
bool honest_slot(size_t j) {
    const size_t g0 = 84 * ts::V23_BOARD_FEATURES + 110 * ts::card_slots::V23_FEATURES;
    if (j < g0) return false;
    const size_t k = j - g0;
    return (k >= ts::ctx_slots::OP_MODE && k < ts::ctx_slots::OP_MODE + 3) || k == ts::ctx_slots::ALLOW_EARLY_STOP ||
           k == ts::ctx_slots::TIMING_OPS_FIRST;
}

// One random game's states, handed to `visit` with the action about to be taken.
template <typename F>
void random_game(uint64_t seed, F visit) {
    ts::GameState s{};
    ts::Engine::init_game(s, seed);
    uint64_t lcg = seed * 2654435761ULL + 17;
    uint8_t mask[ts::FLAT_ACTION_SPACE_SIZE];
    // Every decision is visited and stepped here, forced ones and chance nodes too (auto-advance would take them
    // unseen), so a tracker sees every choice.
    for (int step = 0; step < 8000 && !ts::Engine::is_terminal(s); ++step) {
        ts::Engine::get_flat_action_mask(s, mask, ts::ActionView::E4);
        int legal[ts::FLAT_ACTION_SPACE_SIZE];
        int n = 0;
        for (int i = 0; i < ts::flat_slots::BASE_SIZE; ++i)
            if (mask[i]) legal[n++] = i;
        ASSERT_TRUE(n > 0);
        lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL;
        const uint16_t a = static_cast<uint16_t>(legal[(lcg >> 33) % n]);
        visit(s, mask, a);
        ASSERT_TRUE(ts::Engine::step_flat(s, a, false));
    }
}

}  // namespace

TEST(ObservationFeatures, HonestContextSaysWhatTheStateSays) {
    // Over random games, at every decision type: OP_MODE is the chosen op mode exactly while Ops are being spent (a
    // tracker records the op mode each frame chose, from the actions taken) and 0 before; TIMING_OPS_FIRST is 1
    // exactly while the Ops of an opponent's card played ops first are spent and its Event is still owed (from the
    // actions too); ALLOW_EARLY_STOP is the mask's CONFIRM_DONE. Nothing else in the observation moves.
    size_t seen[8][2] = {};          // [decision type][the base's TIMING_OPS_FIRST differs from the honest one]
    size_t ops_first = 0, chosen_modes[3] = {}, stop_differs = 0, mode_differs = 0;
    for (uint64_t seed = 1; seed <= 60; ++seed) {
        // The op mode a frame chose, keyed by its depth: (card, mode); and the frame whose ops-first Event is owed.
        int chosen_card[8], chosen_mode[8], owed_card[8];
        for (int d = 0; d < 8; ++d) chosen_card[d] = chosen_mode[d] = owed_card[d] = -1;
        random_game(seed, [&](const ts::GameState& s, const uint8_t* mask, uint16_t a) {
            const auto& ctx = s.ctx();
            const int d = s.ctx_stack_depth;
            for (int k = d + 1; k < 8; ++k) chosen_card[k] = chosen_mode[k] = owed_card[k] = -1;   // popped frames
            if (ctx.timing_branch != static_cast<uint8_t>(ts::TimingBranch::OPS_FIRST)) owed_card[d] = -1;  // fired
            const ts::Player p = ctx.decision_player;
            for (ts::Player view : {ts::Player::US, ts::Player::USSR}) {
                const auto base = obs(s, view, 0);
                const auto honest = obs(s, view, of::HONEST_CONTEXT);
                for (size_t j = 0; j < base.size(); ++j) {
                    if (!honest_slot(j)) ASSERT_EQ(honest[j], base[j]);
                }
                // Past this frame's choices of card, use and op mode, with no Event resolving in it.
                const bool spending = ctx.pending_op_card != 0 && ctx.resolving_card == 0 &&
                                      ctx.decision_type != ts::DecisionType::NONE &&
                                      ctx.decision_type != ts::DecisionType::SELECT_CARD &&
                                      ctx.decision_type != ts::DecisionType::SELECT_PLAY_MODE &&
                                      ctx.decision_type != ts::DecisionType::SELECT_OP_MODE;
                const bool tracked = chosen_card[d] == ctx.pending_op_card && spending;
                for (int m = 0; m < 3; ++m) {
                    const float want = (tracked && chosen_mode[d] == m) ? 1.0f : 0.0f;
                    ASSERT_EQ(glob(honest, ts::ctx_slots::OP_MODE + m), want);
                }
                const bool owed = spending && owed_card[d] == ctx.pending_op_card;
                ASSERT_EQ(glob(honest, ts::ctx_slots::TIMING_OPS_FIRST), owed ? 1.0f : 0.0f);
                // The decider's alone (2026-12-15): another view reads 0 there (StopSlotIsTheDecidersAlone).
                const bool reads = p == ts::Player::NONE || view == p;
                ASSERT_EQ(glob(honest, ts::ctx_slots::ALLOW_EARLY_STOP),
                          reads && mask[ts::flat_slots::CONFIRM_DONE] ? 1.0f : 0.0f);
                ASSERT_EQ(glob(obs(s, view, of::HONEST_CONTEXT | of::LEAKY_STOP), ts::ctx_slots::ALLOW_EARLY_STOP),
                          mask[ts::flat_slots::CONFIRM_DONE] ? 1.0f : 0.0f);
                if (view == ts::Player::US) {
                    const size_t dt = static_cast<size_t>(ctx.decision_type);
                    seen[dt][glob(base, ts::ctx_slots::TIMING_OPS_FIRST) != glob(honest, ts::ctx_slots::TIMING_OPS_FIRST)]++;
                    ops_first += owed;
                    stop_differs += glob(base, ts::ctx_slots::ALLOW_EARLY_STOP) != glob(honest, ts::ctx_slots::ALLOW_EARLY_STOP);
                    for (int m = 0; m < 3; ++m) {
                        mode_differs += glob(base, ts::ctx_slots::OP_MODE + m) != glob(honest, ts::ctx_slots::OP_MODE + m);
                        chosen_modes[m] += glob(honest, ts::ctx_slots::OP_MODE + m) > 0.0f;
                    }
                }
            }
            // Record what this action chooses: a use of the card for Ops (the play mode's OPS_*), or an op mode.
            if (ctx.decision_type == ts::DecisionType::SELECT_PLAY_MODE && a >= ts::flat_slots::OPS_INFLUENCE &&
                a < ts::flat_slots::OPS_INFLUENCE + 3) {
                chosen_card[d] = ctx.pending_op_card;
                chosen_mode[d] = a - ts::flat_slots::OPS_INFLUENCE;
                owed_card[d] = ts::CardData::is_opponent_card(ctx.pending_op_card, p) ? ctx.pending_op_card : -1;
            } else if (ctx.decision_type == ts::DecisionType::SELECT_OP_MODE && a >= ts::flat_slots::OP_MODE &&
                       a < ts::flat_slots::OP_MODE + 3) {
                chosen_card[d] = ctx.pending_op_card;
                chosen_mode[d] = a - ts::flat_slots::OP_MODE;
                owed_card[d] = -1;    // event first, a lent card, or an event's own Ops: nothing owed after them
            }
        });
    }
    // The base said "ops first" at card selection and play-mode choices, where nothing was chosen yet.
    ASSERT_TRUE(seen[static_cast<size_t>(ts::DecisionType::SELECT_CARD)][1] > 0);
    ASSERT_TRUE(seen[static_cast<size_t>(ts::DecisionType::SELECT_PLAY_MODE)][1] > 0);
    ASSERT_TRUE(ops_first > 0 && stop_differs > 0 && mode_differs > 0);
    for (size_t m = 0; m < 3; ++m) ASSERT_TRUE(chosen_modes[m] > 0);
}

TEST(ObservationFeatures, StopSlotIsTheDecidersAlone) {
    // Owner, 2026-12-15: HONEST_CONTEXT's global 86 (ALLOW_EARLY_STOP, the mask's CONFIRM_DONE) can turn on the mover's
    // hidden hand, so only the decider reads it. Over random games, at every state (chance nodes and forced steps too),
    // both views, under the base and with every no-width view bit set: the decider's view is the LEAKY_STOP view bit
    // for bit; under HONEST_CONTEXT the other view is it except at global 86, which reads 0; at a node nobody decides,
    // and in every view without HONEST_CONTEXT (the frame's own flag), every view is the LEAKY_STOP one; the
    // LEAKY_STOP slot is allow_early_stop_slot in every view, the value every engine before the gate wrote.
    const size_t g86 = 84 * ts::V23_BOARD_FEATURES + 110 * ts::card_slots::V23_FEATURES + ts::ctx_slots::ALLOW_EARLY_STOP;
    size_t gated = 0, base_ones = 0, other_views = 0, chance = 0;
    for (uint64_t seed = 101; seed <= 160; ++seed) {
        random_game(seed, [&](const ts::GameState& s, const uint8_t*, uint16_t) {
            const ts::Player d = s.ctx().decision_player;
            chance += d == ts::Player::NONE;
            for (uint32_t extra : {0u, of::HONEST_CONTEXT, of::HONEST_CONTEXT | of::OPS_BUDGET | of::UNCAPPED_DEFICIT |
                                   of::RELATIVE_EFFECTS | of::OWN_KNOWN | of::COUP_LOSS_SLOT | of::HEADLINE_REVEAL}) {
                const bool honest = (extra & of::HONEST_CONTEXT) != 0;
                for (ts::Player view : {ts::Player::US, ts::Player::USSR}) {
                    const auto g = obs(s, view, extra);
                    const auto leaky = obs(s, view, extra | of::LEAKY_STOP);
                    ASSERT_EQ(g.size(), leaky.size());                                 // no width
                    ASSERT_EQ(leaky[g86], ts::allow_early_stop_slot(s, honest));
                    if (d == ts::Player::NONE || view == d || !honest) {
                        ASSERT_TRUE(g == leaky);
                        base_ones += !honest && view != d && d != ts::Player::NONE && g[g86] != 0.0f;
                        continue;
                    }
                    ++other_views;
                    ASSERT_EQ(g[g86], 0.0f);
                    gated += leaky[g86] != 0.0f;
                    for (size_t k = 0; k < g.size(); ++k) {
                        if (k != g86) ASSERT_EQ(g[k], leaky[k]);
                    }
                }
            }
        });
    }
    // The gate acted, the base's slot was 1 in a view not deciding and kept, and the games reached nodes nobody decides.
    ASSERT_TRUE(gated > 0 && base_ones > 0 && other_views > 0 && chance > 0);
    // The base layout's own extractor (no feature set) is the base, the same slot.
    ts::GameState s{};
    ts::Engine::init_game(s, 7);
    ts::ObservationBufferV23 buf{};
    for (ts::Player view : {ts::Player::US, ts::Player::USSR}) {
        ts::Observation::extract(s, view, &buf);
        const auto g = obs(s, view, 0);
        ASSERT_EQ(buf.global_features[ts::ctx_slots::ALLOW_EARLY_STOP], g[g86]);
    }
}

TEST(ObservationFeatures, RelativeEffectsAreTheObserversOwn) {
    // A US observer's view is unchanged. A USSR observer's mirrored pairs are swapped, and the two space-attempt slots
    // read its own attempts (bits 45/46) instead of the US's. Nothing else moves; unset, the base bit for bit.
    ts::GameState s{};
    ts::Engine::init_game(s, 5);
    s.persistent_effects |= ts::effect_bits::CONTAINMENT_ACTIVE | ts::effect_bits::PURGE_USSR_ACTIVE |
                            ts::effect_bits::CMC_ACTIVE_US | ts::effect_bits::BEAR_TRAP_ACTIVE |
                            ts::effect_bits::DEATH_SQUADS_US | ts::effect_bits::SPACE_US_ATTEMPT_1 |
                            ts::effect_bits::SPACE_USSR_ATTEMPT_1 | ts::effect_bits::SPACE_USSR_ATTEMPT_2 |
                            ts::effect_bits::NATO_ACTIVE;
    const size_t E = of::GLOBAL_EFFECT_BITS;
    ASSERT_TRUE(obs(s, ts::Player::US, of::RELATIVE_EFFECTS) == obs(s, ts::Player::US, 0));
    const auto base = obs(s, ts::Player::USSR, 0);
    const auto rel = obs(s, ts::Player::USSR, of::RELATIVE_EFFECTS);
    // Base, absolute: Containment (US's +1) at 6, the USSR's Purge at 8, US's CMC at 11, Bear Trap at 15, US's Death
    // Squads at 22, the US's first attempt at 43.
    ASSERT_EQ(glob(base, E + 6), 1.0f);
    ASSERT_EQ(glob(base, E + 18), 0.0f);
    ASSERT_EQ(glob(base, E + 43), 1.0f);
    ASSERT_EQ(glob(base, E + 44), 0.0f);
    // Relative, the USSR's own in the US's slot: Brezhnev's (none) at 6, the opponent's Containment at 18; my Purge
    // at 7; my CMC (none) at 11, the opponent's at 12; my Bear Trap at 14; the opponent's Death Squads at 23; my
    // attempts, both used, at 43 and 44.
    ASSERT_EQ(glob(rel, E + 6), 0.0f);
    ASSERT_EQ(glob(rel, E + 18), 1.0f);
    ASSERT_EQ(glob(rel, E + 7), 1.0f);
    ASSERT_EQ(glob(rel, E + 8), 0.0f);
    ASSERT_EQ(glob(rel, E + 11), 0.0f);
    ASSERT_EQ(glob(rel, E + 12), 1.0f);
    ASSERT_EQ(glob(rel, E + 14), 1.0f);
    ASSERT_EQ(glob(rel, E + 15), 0.0f);
    ASSERT_EQ(glob(rel, E + 22), 0.0f);
    ASSERT_EQ(glob(rel, E + 23), 1.0f);
    ASSERT_EQ(glob(rel, E + 43), 1.0f);
    ASSERT_EQ(glob(rel, E + 44), 1.0f);
    ASSERT_EQ(glob(rel, E + 0), 1.0f);                                        // NATO: no side, unchanged
    std::vector<size_t> moved;
    for (const auto& [a, b] : of::RELATIVE_EFFECT_PAIRS) { moved.push_back(E + a); moved.push_back(E + b); }
    moved.push_back(E + 43);
    moved.push_back(E + 44);
    const size_t g0 = 84 * ts::V23_BOARD_FEATURES + 110 * ts::card_slots::V23_FEATURES;
    for (size_t j = 0; j < base.size(); ++j) {
        if (j >= g0 && std::find(moved.begin(), moved.end(), j - g0) != moved.end()) continue;
        ASSERT_EQ(rel[j], base[j]);
    }
    // Over random games: the US view never moves; the USSR's is the base with its pairs swapped and its own attempts.
    for (uint64_t seed = 1; seed <= 20; ++seed) {
        random_game(seed, [&](const ts::GameState& t, const uint8_t*, uint16_t) {
            ASSERT_TRUE(obs(t, ts::Player::US, of::RELATIVE_EFFECTS) == obs(t, ts::Player::US, 0));
            auto want = obs(t, ts::Player::USSR, 0);
            float* g = want.data() + g0 + E;
            for (const auto& [a, b] : of::RELATIVE_EFFECT_PAIRS) std::swap(g[a], g[b]);
            g[43] = t.has_flag(ts::effect_bits::SPACE_USSR_ATTEMPT_1) ? 1.0f : 0.0f;
            g[44] = t.has_flag(ts::effect_bits::SPACE_USSR_ATTEMPT_2) ? 1.0f : 0.0f;
            ASSERT_TRUE(obs(t, ts::Player::USSR, of::RELATIVE_EFFECTS) == want);
        });
    }
}

// obs_features::OWN_KNOWN (owner, 2026-11-30, P60 form A): the KNOWN_OPPONENT_HAND slot reads "a hand card whose
// holder is public" on both sides. Mine and known: MY_HAND + KNOWN_OPPONENT_HAND; mine and hidden: MY_HAND alone; the
// opponent's and known: KNOWN_OPPONENT_HAND alone. The China card is in; the mark is written after the headline
// override. Clear, the base bit for bit.
namespace {

namespace cs = ts::card_slots;

float card_slot(const std::vector<float>& v, uint8_t id, size_t k) {
    return v[84 * ts::V23_BOARD_FEATURES + static_cast<size_t>(id - 1) * cs::V23_FEATURES + k];
}

// The location slots of `id` that are set, as a bit set over slots 0..7.
unsigned loc_bits(const std::vector<float>& v, uint8_t id) {
    unsigned b = 0;
    for (size_t k = 0; k < 8; ++k) b |= card_slot(v, id, k) > 0.5f ? (1u << k) : 0u;
    return b;
}

constexpr unsigned MINE = 1u << cs::MY_HAND;
constexpr unsigned KNOWN = 1u << cs::KNOWN_OPPONENT_HAND;
constexpr unsigned HIDDEN = 1u << cs::DECK_OR_HIDDEN;

// A game at its first headline choice, both headlines still to pick: random legal play through the setup.
ts::GameState at_first_headline(uint64_t seed) {
    ts::GameState s{};
    ts::Engine::init_game(s, seed);
    uint64_t lcg = seed * 2654435761ULL + 5;
    uint8_t mask[ts::FLAT_ACTION_SPACE_SIZE];
    for (int step = 0; step < 400 && s.current_phase != ts::Phase::HEADLINE; ++step) {
        ts::Engine::get_flat_action_mask(s, mask, ts::ActionView::E4);
        int legal[ts::FLAT_ACTION_SPACE_SIZE];
        int n = 0;
        for (int i = 0; i < ts::flat_slots::BASE_SIZE; ++i)
            if (mask[i]) legal[n++] = i;
        ASSERT_TRUE(n > 0);
        lcg = lcg * 6364136223846793005ULL + 1442695040888963407ULL;
        ASSERT_TRUE(ts::Engine::step_flat(s, static_cast<uint16_t>(legal[(lcg >> 33) % n]), false));
    }
    ASSERT_TRUE(s.current_phase == ts::Phase::HEADLINE && s.headline_stage == 0);
    ASSERT_EQ(s.headline_us_card, 0);
    ASSERT_EQ(s.headline_ussr_card, 0);
    return s;
}

std::vector<uint8_t> hand_of(const ts::GameState& s, ts::Player p) {
    std::vector<uint8_t> h;
    for (uint8_t i = 1; i <= 110; ++i)
        if (ts::in_hand_of(s.card_locations[i], p)) h.push_back(i);
    return h;
}

// With the bit and without, from `p`: every float equal but card slot 2 of the cards in `marked` (and of the China card
// when `p` holds it), which the bit sets.
void only_marks(const ts::GameState& s, ts::Player p, std::vector<uint8_t> marked) {
    if (s.china_card_holder == p &&
        std::find(marked.begin(), marked.end(), ts::card_ids::THE_CHINA_CARD) == marked.end())
        marked.push_back(ts::card_ids::THE_CHINA_CARD);
    const auto plain = obs(s, p, 0);
    const auto with = obs(s, p, of::OWN_KNOWN);
    ASSERT_EQ(with.size(), plain.size());                                     // no width
    for (size_t j = 0; j < with.size(); ++j) {
        const size_t c0 = 84 * ts::V23_BOARD_FEATURES;
        const bool slot2 = j >= c0 && j < c0 + 110 * cs::V23_FEATURES && (j - c0) % cs::V23_FEATURES == 2;
        const uint8_t id = static_cast<uint8_t>((j - c0) / cs::V23_FEATURES + 1);
        if (slot2 && std::find(marked.begin(), marked.end(), id) != marked.end()) {
            ASSERT_EQ(plain[j], 0.0f);
            ASSERT_EQ(with[j], 1.0f);
        } else {
            ASSERT_EQ(with[j], plain[j]);
        }
    }
}

}  // namespace

TEST(ObservationFeatures, OwnKnownMarksMyCardsWhoseHolderIsPublic) {
    ts::GameState s = at_first_headline(3);
    const auto us = hand_of(s, ts::Player::US);
    const auto ussr = hand_of(s, ts::Player::USSR);
    ASSERT_TRUE(us.size() >= 2 && ussr.size() >= 1);
    const uint8_t a = us[0], b = us[1], c = ussr[0];
    s.card_locations[a] = ts::CardLocation::HAND_US_KNOWN;
    s.card_locations[b] = ts::CardLocation::HAND_US_UNKNOWN;
    s.card_locations[c] = ts::CardLocation::HAND_USSR_KNOWN;
    s.china_card_holder = ts::Player::US;
    const uint8_t china = ts::card_ids::THE_CHINA_CARD;
    const auto us_with = obs(s, ts::Player::US, of::OWN_KNOWN);
    const auto ussr_with = obs(s, ts::Player::USSR, of::OWN_KNOWN);
    // Mine and known: both slots; mine and hidden: MY_HAND alone; the opponent's and known: slot 2 alone.
    ASSERT_EQ(loc_bits(us_with, a), MINE | KNOWN);
    ASSERT_EQ(loc_bits(us_with, b), MINE);
    ASSERT_EQ(loc_bits(us_with, c), KNOWN);
    ASSERT_EQ(loc_bits(ussr_with, a), KNOWN);
    ASSERT_EQ(loc_bits(ussr_with, b), HIDDEN);
    ASSERT_EQ(loc_bits(ussr_with, c), MINE | KNOWN);
    // The China card: its holder is always public, so the holder's row carries both, the other's slot 2 alone.
    ASSERT_EQ(loc_bits(us_with, china), MINE | KNOWN);
    ASSERT_EQ(loc_bits(ussr_with, china), KNOWN);
    // Without the bit: the base, where my cards are MY_HAND alone.
    ASSERT_EQ(loc_bits(obs(s, ts::Player::US, 0), a), MINE);
    ASSERT_EQ(loc_bits(obs(s, ts::Player::US, 0), china), MINE);
    // Nothing else moves, for every other feature set it is combined with too.
    only_marks(s, ts::Player::US, {a, china});
    only_marks(s, ts::Player::USSR, {c});
    for (uint32_t f : {of::HEADLINE_REVEAL | of::UNCAPPED_DEFICIT | of::HONEST_CONTEXT | of::RELATIVE_EFFECTS,
                       of::OPS_BUDGET | of::LAST_PLAY}) {
        const auto x = obs(s, ts::Player::US, f), y = obs(s, ts::Player::US, f | of::OWN_KNOWN);
        for (size_t j = 0; j < x.size(); ++j) {
            const size_t c0 = 84 * ts::V23_BOARD_FEATURES;
            const bool marked = j == c0 + static_cast<size_t>(a - 1) * cs::V23_FEATURES + 2 ||
                                j == c0 + static_cast<size_t>(china - 1) * cs::V23_FEATURES + 2;
            ASSERT_EQ(y[j], marked ? 1.0f : x[j]);
        }
    }
    s.china_card_holder = ts::Player::USSR;
    ASSERT_EQ(loc_bits(obs(s, ts::Player::US, of::OWN_KNOWN), china), KNOWN);
    ASSERT_EQ(loc_bits(obs(s, ts::Player::USSR, of::OWN_KNOWN), china), MINE | KNOWN);
}

TEST(ObservationFeatures, OwnKnownAtTheHeadline) {
    const ts::GameState s0 = at_first_headline(7);
    const auto us = hand_of(s0, ts::Player::US);
    const auto ussr = hand_of(s0, ts::Player::USSR);
    const uint8_t a = us[0], b = us[1], d = ussr[0];
    {
        // My pick, made, the other side still to pick: it keeps its hand location, so a known card keeps its mark
        // (and the base's ACTIVE_NOW), a hidden one stays MY_HAND alone, and the opponent sees nothing of it.
        ts::GameState s = s0;
        s.card_locations[a] = ts::CardLocation::HAND_US_KNOWN;
        s.headline_us_card = a;
        const auto with = obs(s, ts::Player::US, of::OWN_KNOWN);
        ASSERT_EQ(loc_bits(with, a), MINE | KNOWN);
        ASSERT_EQ(card_slot(with, a, cs::ACTIVE_CARD), cs::ACTIVE_NOW);
        ASSERT_EQ(loc_bits(obs(s, ts::Player::USSR, of::OWN_KNOWN), a), KNOWN);   // known before, as in the base
        ASSERT_EQ(card_slot(obs(s, ts::Player::USSR, of::OWN_KNOWN), a, cs::ACTIVE_CARD), 0.0f);
        only_marks(s, ts::Player::US, {a});
        s.card_locations[a] = ts::CardLocation::HAND_US_UNKNOWN;
        ASSERT_EQ(loc_bits(obs(s, ts::Player::US, of::OWN_KNOWN), a), MINE);
        ASSERT_EQ(loc_bits(obs(s, ts::Player::USSR, of::OWN_KNOWN), a), HIDDEN);
        // ... unless the opponent holds Man in Earth Orbit (box 4): then my pick is revealed to it, so public.
        s.ussr_space_track = 4;
        s.us_space_track = 0;
        ASSERT_EQ(ts::SpaceRace::revealed_headline(s, ts::Player::USSR), a);
        ASSERT_EQ(loc_bits(obs(s, ts::Player::US, of::OWN_KNOWN), a), MINE | KNOWN);
        ASSERT_EQ(loc_bits(obs(s, ts::Player::US, 0), a), MINE);
        ASSERT_EQ(loc_bits(obs(s, ts::Player::USSR, of::HEADLINE_REVEAL | of::OWN_KNOWN), a), KNOWN);
    }
    {
        // Both picked and revealed: both cards HEADLINE_COMMITTED (state_machine.cpp commits them together), each in
        // its owner's slot by the base's override; with the bit mine carries both, whether it was known before or not.
        ts::GameState s = s0;
        s.card_locations[b] = ts::CardLocation::HAND_US_UNKNOWN;
        s.headline_us_card = b;
        s.headline_ussr_card = d;
        s.card_locations[b] = ts::CardLocation::HEADLINE_COMMITTED;
        s.card_locations[d] = ts::CardLocation::HEADLINE_COMMITTED;
        s.headline_stage = 1;
        s.headline_first_card = d;
        s.headline_first_owner = ts::Player::USSR;
        s.headline_second_card = b;
        s.headline_second_owner = ts::Player::US;
        ASSERT_EQ(loc_bits(obs(s, ts::Player::US, 0), b), MINE);
        ASSERT_EQ(loc_bits(obs(s, ts::Player::US, of::OWN_KNOWN), b), MINE | KNOWN);
        ASSERT_EQ(loc_bits(obs(s, ts::Player::US, of::OWN_KNOWN), d), KNOWN);
        ASSERT_EQ(loc_bits(obs(s, ts::Player::USSR, of::OWN_KNOWN), d), MINE | KNOWN);
        ASSERT_EQ(loc_bits(obs(s, ts::Player::USSR, of::OWN_KNOWN), b), KNOWN);
        ASSERT_EQ(card_slot(obs(s, ts::Player::US, of::OWN_KNOWN), b, cs::ACTIVE_CARD), cs::ACTIVE_NEXT);
        only_marks(s, ts::Player::US, {b});
        only_marks(s, ts::Player::USSR, {d});
    }
}

TEST(ObservationFeatures, OwnKnownOverRandomGamesIsTheBaseWithTheRule) {
    // Every position of 20 random games, both sides: the observation with the bit is the base with slot 2 set on
    // exactly the cards the rule names, and every one of them carries MY_HAND.
    size_t own_known = 0, committed = 0;
    for (uint64_t seed = 1; seed <= 20; ++seed) {
        random_game(seed, [&](const ts::GameState& t, const uint8_t*, uint16_t) {
            for (ts::Player p : {ts::Player::US, ts::Player::USSR}) {
                const uint8_t mine_hl = p == ts::Player::US ? t.headline_us_card : t.headline_ussr_card;
                const uint8_t shown = ts::SpaceRace::revealed_headline(t, ts::get_opponent(p));
                std::vector<uint8_t> marked;
                for (uint8_t i = 1; i <= 110; ++i) {
                    const ts::CardLocation l = t.card_locations[i];
                    const bool pub = i == ts::card_ids::THE_CHINA_CARD
                        ? t.china_card_holder == p
                        : (ts::in_hand_of(l, p) && (ts::known_to_opponent(l) || (shown && i == shown))) ||
                              (l == ts::CardLocation::HEADLINE_COMMITTED && mine_hl == i);
                    if (pub) marked.push_back(i);
                    if (pub && i != ts::card_ids::THE_CHINA_CARD) {
                        own_known += ts::in_hand_of(l, p);
                        committed += l == ts::CardLocation::HEADLINE_COMMITTED;
                    }
                }
                only_marks(t, p, marked);
                const auto with = obs(t, p, of::OWN_KNOWN);
                for (uint8_t i : marked) ASSERT_EQ(loc_bits(with, i), MINE | KNOWN);
            }
        });
    }
    ASSERT_GT(committed, 0u);                // revealed headlines resolving with decisions inside them
    ASSERT_GT(own_known, 0u);                // cards of mine the opponent has seen
}

// obs_features::COUP_LOSS_SLOT (owner, 2026-12-09): board slot 7 ("a coup here loses the game") exactly where the
// perspective's coup would end the game in its loss (Operations::coup_loses_game): any coup it can make under a Cuban
// Missile Crisis it cannot pay off, otherwise a coup that lowers DEFCON at DEFCON <= 2 (Nuclear Subs spares the US's).
// Clear, the slot every network before 2026-12-07 read: every battleground it can coup at DEFCON <= 2.
namespace {

namespace cid = ts::countries;

bool coup_loses_base(const ts::GameState& s, ts::Player p, uint8_t c) {
    return s.defcon <= 2 && ts::MapData::get_country(c).battleground && ts::Operations::can_coup(s, p, c);
}

// Whether p is choosing a coup target now: an Ops coup's target (op mode COUP) or an Event's own coup (Che, Ortega).
bool choosing_coup_target(const ts::GameState& s, ts::Player p) {
    const auto& ctx = s.ctx();
    if (ctx.decision_type != ts::DecisionType::POINT_NODE || ctx.decision_player != p) return false;
    if (ctx.resolving_card == ts::card_ids::CHE || ctx.resolving_card == ts::card_ids::ORTEGA_ELECTED_IN_NICARAGUA) {
        return true;
    }
    return ctx.resolving_card == 0 && s.current_phase != ts::Phase::SETUP && ctx.op_mode == ts::OpMode::COUP;
}

// Whether p may coup c now: at its own choice of a coup target, what the decision's mask offers; else can_coup.
bool may_coup(const ts::GameState& s, ts::Player p, uint8_t c) {
    if (!choosing_coup_target(s, p)) return ts::Operations::can_coup(s, p, c);
    uint8_t mask[256] = {};
    size_t n = 0;
    ts::ActionMask::generate_mask(s, mask, &n);
    ASSERT_EQ(n, 84u);
    return mask[c] != 0;
}

// The rule computed independently of coup_loses_game: if p may coup c now, make the coup on a copy and see whether
// the game ended in the coupers loss by the crisis or by DEFCON 1. `other_end` counts coups that ended it otherwise.
bool coup_ends_game(const ts::GameState& s, ts::Player p, uint8_t c, size_t& other_end) {
    if (!may_coup(s, p, c)) return false;
    ts::GameState t = s;
    ts::Operations::execute_coup(t, p, c, 1, 1);
    if (t.current_phase != ts::Phase::GAME_OVER) return false;
    const bool lost = t.has_flag(ts::effect_bits::CMC_SUICIDE_LOSS) || t.defcon <= 1;
    other_end += !lost;
    return lost;
}

// Every float but slot 7 is the base's; slot 7 is the base's rule clear and coup_ends_game's set. Returns the
// countries where the two forms differ.
size_t check_coup_slot(const ts::GameState& s, ts::Player p, uint32_t extra, size_t& other_end) {
    const auto base = obs(s, p, extra);
    const auto with = obs(s, p, extra | of::COUP_LOSS_SLOT);
    ASSERT_EQ(base.size(), with.size());
    size_t moved = 0;
    for (size_t j = 0; j < base.size(); ++j) {
        const bool slot7 = j < 84 * ts::V23_BOARD_FEATURES && j % ts::V23_BOARD_FEATURES == of::BOARD_COUP_LOSES;
        if (!slot7) {
            ASSERT_EQ(base[j], with[j]);
            continue;
        }
        const uint8_t c = static_cast<uint8_t>(j / ts::V23_BOARD_FEATURES);
        ASSERT_EQ(base[j], coup_loses_base(s, p, c) ? 1.0f : 0.0f);
        ASSERT_EQ(with[j], coup_ends_game(s, p, c, other_end) ? 1.0f : 0.0f);
        if (with[j] > 0.0f) ASSERT_TRUE(may_coup(s, p, c));      // never a country it cannot coup now
        moved += base[j] != with[j];
    }
    // Only a crisis against the perspective, the US under Nuclear Subs, or its own choice of a coup target (which can
    // offer fewer than can_coup) ever moves it.
    if (!ts::cuban_missile_crisis_against(s, p) && !choosing_coup_target(s, p) &&
        !(p == ts::Player::US && s.has_flag(ts::effect_bits::NUCLEAR_SUBS_ACTIVE))) {
        ASSERT_EQ(moved, 0u);
    }
    return moved;
}

float coup_slot(const ts::GameState& s, ts::Player p, uint32_t f, uint8_t c) {
    return slot(obs(s, p, f), c, of::BOARD_COUP_LOSES);
}

// A turn-1 board with both sides able to coup Nigeria (a battleground) and Somalia (not one) at DEFCON 2.
ts::GameState africa_at_defcon_2() {
    ts::GameState s{};
    ts::Engine::init_game(s, 5);
    for (const char* name : {"Nigeria", "Somalia"}) {
        const uint8_t c = ts::MapData::get_country_by_name(name);
        s.countries[c].us_influence = 1;
        s.countries[c].ussr_influence = 1;
    }
    s.defcon = 2;
    return s;
}

}  // namespace

TEST(ObservationFeatures, CoupLossSlotUnderNuclearSubsSparesTheUsOnly) {
    ts::GameState s = africa_at_defcon_2();
    const uint8_t ng = ts::MapData::get_country_by_name("Nigeria");
    const uint8_t so = ts::MapData::get_country_by_name("Somalia");
    ASSERT_TRUE(ts::MapData::get_country(ng).battleground && !ts::MapData::get_country(so).battleground);
    s.set_flag(ts::effect_bits::NUCLEAR_SUBS_ACTIVE);
    const auto US = ts::Player::US, USSR = ts::Player::USSR;
    // Clear: the pre-2026-12-07 slot, Nuclear Subs ignored.
    ASSERT_EQ(coup_slot(s, US, 0, ng), 1.0f);
    ASSERT_EQ(coup_slot(s, US, 0, so), 0.0f);
    ASSERT_EQ(coup_slot(s, USSR, 0, ng), 1.0f);
    // Set: the US's battleground coups do not lower DEFCON, the USSR's still do.
    ASSERT_EQ(coup_slot(s, US, of::COUP_LOSS_SLOT, ng), 0.0f);
    ASSERT_EQ(coup_slot(s, US, of::COUP_LOSS_SLOT, so), 0.0f);
    ASSERT_TRUE(obs(s, USSR, 0) == obs(s, USSR, of::COUP_LOSS_SLOT));
    size_t other = 0;
    ASSERT_GT(check_coup_slot(s, US, 0, other), 0u);
    // No Nuclear Subs, no crisis: the bit changes nothing on either side.
    s.persistent_effects &= ~ts::effect_bits::NUCLEAR_SUBS_ACTIVE;
    ASSERT_TRUE(obs(s, US, 0) == obs(s, US, of::COUP_LOSS_SLOT));
    ASSERT_TRUE(obs(s, USSR, 0) == obs(s, USSR, of::COUP_LOSS_SLOT));
    // Above DEFCON 2 no coup lowers it to 1.
    s.set_flag(ts::effect_bits::NUCLEAR_SUBS_ACTIVE);
    s.defcon = 3;
    ASSERT_EQ(coup_slot(s, US, 0, ng), 0.0f);
    ASSERT_EQ(coup_slot(s, US, of::COUP_LOSS_SLOT, ng), 0.0f);
    ASSERT_EQ(other, 0u);
}

TEST(ObservationFeatures, CoupLossSlotUnderAnUnpaidCrisisMarksEveryCoup) {
    const auto US = ts::Player::US, USSR = ts::Player::USSR;
    const uint8_t ng = ts::MapData::get_country_by_name("Nigeria");
    const uint8_t so = ts::MapData::get_country_by_name("Somalia");
    size_t other = 0;
    // The US played the crisis; the USSR has no 2 in Cuba. At DEFCON 3 every USSR coup loses -- the non-battleground
    // too -- and the base marks none. The US's view does not move.
    {
        ts::GameState s = africa_at_defcon_2();
        s.defcon = 3;
        s.set_flag(ts::effect_bits::CMC_ACTIVE_US);
        s.countries[cid::CUBA].ussr_influence = 1;
        ASSERT_FALSE(ts::can_pay_off_cuban_missile_crisis(s, USSR));
        ASSERT_EQ(coup_slot(s, USSR, of::COUP_LOSS_SLOT, ng), 1.0f);
        ASSERT_EQ(coup_slot(s, USSR, of::COUP_LOSS_SLOT, so), 1.0f);
        ASSERT_EQ(coup_slot(s, USSR, 0, ng), 0.0f);
        ASSERT_EQ(coup_slot(s, USSR, 0, so), 0.0f);
        ASSERT_TRUE(obs(s, US, 0) == obs(s, US, of::COUP_LOSS_SLOT));
        ASSERT_GT(check_coup_slot(s, USSR, 0, other), 1u);
        // A country it cannot coup is not marked: the slot is the mask's coup targets.
        const uint8_t ch = ts::MapData::get_country_by_name("Chile");
        ASSERT_FALSE(ts::Operations::can_coup(s, USSR, ch));
        ASSERT_EQ(coup_slot(s, USSR, of::COUP_LOSS_SLOT, ch), 0.0f);
    }
    // The USSR played it; the US has no 2 in West Germany or Turkey, and Nuclear Subs is in force at DEFCON 2: Nuclear
    // Subs spares nothing here, every US coup loses to the crisis.
    {
        ts::GameState s = africa_at_defcon_2();
        s.set_flag(ts::effect_bits::CMC_ACTIVE_USSR);
        s.set_flag(ts::effect_bits::NUCLEAR_SUBS_ACTIVE);
        s.countries[cid::WEST_GERMANY].us_influence = 1;
        s.countries[cid::TURKEY].us_influence = 1;
        ASSERT_FALSE(ts::can_pay_off_cuban_missile_crisis(s, US));
        ASSERT_EQ(coup_slot(s, US, of::COUP_LOSS_SLOT, ng), 1.0f);
        ASSERT_EQ(coup_slot(s, US, of::COUP_LOSS_SLOT, so), 1.0f);
        ASSERT_EQ(coup_slot(s, US, 0, ng), 1.0f);       // the base: a battleground at DEFCON 2
        ASSERT_EQ(coup_slot(s, US, 0, so), 0.0f);
        check_coup_slot(s, US, 0, other);
    }
    // The same, but the US can pay from Turkey: the coup pays, Nuclear Subs keeps DEFCON at 2, nothing is marked.
    {
        ts::GameState s = africa_at_defcon_2();
        s.set_flag(ts::effect_bits::CMC_ACTIVE_USSR);
        s.set_flag(ts::effect_bits::NUCLEAR_SUBS_ACTIVE);
        s.countries[cid::WEST_GERMANY].us_influence = 1;
        s.countries[cid::TURKEY].us_influence = 2;
        ASSERT_TRUE(ts::can_pay_off_cuban_missile_crisis(s, US));
        ASSERT_EQ(coup_slot(s, US, of::COUP_LOSS_SLOT, ng), 0.0f);
        ASSERT_EQ(coup_slot(s, US, of::COUP_LOSS_SLOT, so), 0.0f);
        ASSERT_EQ(coup_slot(s, US, 0, ng), 1.0f);
        check_coup_slot(s, US, 0, other);
        // Without Nuclear Subs the paid coup still lowers DEFCON to 1 in a battleground.
        s.persistent_effects &= ~ts::effect_bits::NUCLEAR_SUBS_ACTIVE;
        ASSERT_EQ(coup_slot(s, US, of::COUP_LOSS_SLOT, ng), 1.0f);
        ASSERT_EQ(coup_slot(s, US, of::COUP_LOSS_SLOT, so), 0.0f);
        check_coup_slot(s, US, 0, other);
    }
    // A payable crisis against the USSR at DEFCON 2: its battleground coups still lose by DEFCON, as in the base.
    {
        ts::GameState s = africa_at_defcon_2();
        s.set_flag(ts::effect_bits::CMC_ACTIVE_US);
        s.countries[cid::CUBA].ussr_influence = 3;
        ASSERT_TRUE(obs(s, USSR, 0) == obs(s, USSR, of::COUP_LOSS_SLOT));
        ASSERT_EQ(coup_slot(s, USSR, of::COUP_LOSS_SLOT, ng), 1.0f);
        check_coup_slot(s, USSR, 0, other);
    }
    ASSERT_EQ(other, 0u);
}

TEST(ObservationFeatures, CoupLossSlotAtAnEventsCoupMarksOnlyItsTargets) {
    // Che offers the USSR coups in non-battlegrounds of Central / South America and Africa. At DEFCON 2 the base marks
    // the battlegrounds it can coup -- which Che does not offer -- and the bit marks nothing outside Che's targets; under
    // a crisis the USSR cannot pay, every target Che offers is fatal and is marked, and still nothing outside them.
    namespace cid = ts::countries;
    const auto US = ts::Player::US, USSR = ts::Player::USSR;
    ts::GameState s{};
    ts::Engine::init_game(s, 5);
    s.current_phase = ts::Phase::ACTION_ROUND;
    s.turn = 5;
    s.defcon = 2;
    const uint8_t colombia = cid::COLOMBIA;                                     // non-battleground, South America
    const uint8_t venezuela = ts::MapData::get_country_by_name("Venezuela");   // battleground, South America
    const uint8_t nigeria = ts::MapData::get_country_by_name("Nigeria");       // battleground, Africa
    for (uint8_t c : {colombia, venezuela, nigeria}) s.countries[c].us_influence = 2;
    ASSERT_TRUE(!ts::MapData::get_country(colombia).battleground && ts::MapData::get_country(venezuela).battleground);
    ASSERT_FALSE(ts::CardHandlers::trigger_event(s, ts::card_ids::CHE, USSR));
    ASSERT_TRUE(s.ctx().decision_type == ts::DecisionType::POINT_NODE && s.ctx().decision_player == USSR);
    uint8_t targets[84];
    ASSERT_TRUE(ts::ActionMask::coup_choice_targets(s, targets));
    ASSERT_EQ(targets[colombia], 1);
    ASSERT_EQ(targets[venezuela], 0);
    ASSERT_TRUE(ts::Operations::can_coup(s, USSR, venezuela) && ts::Operations::can_coup(s, USSR, nigeria));
    ASSERT_EQ(coup_slot(s, USSR, 0, venezuela), 1.0f);                      // the base: a coupable battleground
    ASSERT_EQ(coup_slot(s, USSR, 0, nigeria), 1.0f);
    ASSERT_EQ(coup_slot(s, USSR, of::COUP_LOSS_SLOT, venezuela), 0.0f);    // not on offer
    ASSERT_EQ(coup_slot(s, USSR, of::COUP_LOSS_SLOT, nigeria), 0.0f);
    ASSERT_EQ(coup_slot(s, USSR, of::COUP_LOSS_SLOT, colombia), 0.0f);     // offered, and not a battleground
    size_t other = 0;
    ASSERT_GT(check_coup_slot(s, USSR, 0, other), 1u);
    // The US, observing the USSR's choice, keeps can_coup: its own coups are not this decision's.
    check_coup_slot(s, US, 0, other);
    // An unpaid crisis against the USSR: Che's coups are fatal, and the slot marks exactly them.
    s.set_flag(ts::effect_bits::CMC_ACTIVE_US);
    s.countries[cid::CUBA].ussr_influence = 0;
    ASSERT_EQ(coup_slot(s, USSR, of::COUP_LOSS_SLOT, colombia), 1.0f);
    ASSERT_EQ(coup_slot(s, USSR, of::COUP_LOSS_SLOT, venezuela), 0.0f);
    ASSERT_EQ(coup_slot(s, USSR, of::COUP_LOSS_SLOT, nigeria), 0.0f);
    const auto w = obs(s, USSR, of::COUP_LOSS_SLOT);
    for (uint8_t c = 0; c < 84; ++c) ASSERT_EQ(slot(w, c, of::BOARD_COUP_LOSES), targets[c] ? 1.0f : 0.0f);
    check_coup_slot(s, USSR, 0, other);
    ASSERT_EQ(other, 0u);
}

TEST(ObservationFeatures, CoupLossSlotAtOrtegasCoupMarksOnlyItsTargets) {
    // Ortega Elected in Nicaragua: one free USSR coup next to Nicaragua. At DEFCON 2 Cuba (a battleground next to it)
    // is fatal and marked; Panama, a battleground the USSR could otherwise coup, is not offered and not marked.
    namespace cid = ts::countries;
    const auto USSR = ts::Player::USSR;
    ts::GameState s{};
    ts::Engine::init_game(s, 5);
    s.current_phase = ts::Phase::ACTION_ROUND;
    s.turn = 5;
    s.defcon = 2;
    const uint8_t panama = ts::MapData::get_country_by_name("Panama");
    for (uint8_t c : {cid::CUBA, panama}) s.countries[c].us_influence = 1;
    ASSERT_FALSE(ts::CardHandlers::trigger_event(s, ts::card_ids::ORTEGA_ELECTED_IN_NICARAGUA, USSR));
    ASSERT_TRUE(s.ctx().decision_type == ts::DecisionType::POINT_NODE && s.ctx().decision_player == USSR);
    ASSERT_TRUE(ts::Operations::can_coup(s, USSR, panama) && ts::MapData::get_country(panama).battleground);
    ASSERT_EQ(coup_slot(s, USSR, 0, panama), 1.0f);
    ASSERT_EQ(coup_slot(s, USSR, of::COUP_LOSS_SLOT, panama), 0.0f);
    ASSERT_EQ(coup_slot(s, USSR, of::COUP_LOSS_SLOT, cid::CUBA), 1.0f);
    size_t other = 0;
    ASSERT_GT(check_coup_slot(s, USSR, 0, other), 0u);
    ASSERT_EQ(other, 0u);
}

TEST(ObservationFeatures, CoupLossSlotOverRandomGamesIsTheCoupsOwnOutcome) {
    // Every position of 16 random games, both sides, alone and with E9's default view bits, against the coup itself
    // (made on a copy): as played, and in three variants that meet the rule far more often than random play does --
    // Nuclear Subs at DEFCON <= 2; both crises in force as the board stands (mostly unpayable); and both crises with
    // Nuclear Subs at DEFCON <= 2 where each side can pay.
    const uint32_t e9 = of::HEADLINE_REVEAL | of::OPP_EVENT_GATED | of::UNCAPPED_DEFICIT | of::HONEST_CONTEXT |
                        of::RELATIVE_EFFECTS;
    size_t moved = 0, other_end = 0, positions = 0, coup_choices = 0, narrower = 0;
    for (uint64_t seed = 1; seed <= 16; ++seed) {
        random_game(seed, [&](const ts::GameState& t, const uint8_t*, uint16_t) {
            ++positions;
            for (ts::Player p : {ts::Player::US, ts::Player::USSR}) {
                if (!choosing_coup_target(t, p)) continue;
                ++coup_choices;
                for (uint8_t c = 0; c < 84; ++c) {
                    if (ts::Operations::can_coup(t, p, c) && !may_coup(t, p, c)) { ++narrower; break; }
                }
            }
            ts::GameState subs = t;
            subs.set_flag(ts::effect_bits::NUCLEAR_SUBS_ACTIVE);
            subs.defcon = std::min<uint8_t>(subs.defcon, 2);
            ts::GameState crisis = t;
            crisis.set_flag(ts::effect_bits::CMC_ACTIVE_US | ts::effect_bits::CMC_ACTIVE_USSR);
            ts::GameState paid = subs;
            paid.set_flag(ts::effect_bits::CMC_ACTIVE_US | ts::effect_bits::CMC_ACTIVE_USSR);
            paid.countries[cid::CUBA].ussr_influence = std::max<uint8_t>(paid.countries[cid::CUBA].ussr_influence, 2);
            paid.countries[cid::TURKEY].us_influence = std::max<uint8_t>(paid.countries[cid::TURKEY].us_influence, 2);
            // The variants' edits can leave an open frame with no legal target, so HONEST_CONTEXT (which builds the
            // mask) reads only the position as played.
            for (ts::Player p : {ts::Player::US, ts::Player::USSR}) {
                for (uint32_t extra : {0u, e9}) moved += check_coup_slot(t, p, extra, other_end);
                for (const ts::GameState* v : {&subs, &crisis, &paid}) {
                    for (uint32_t extra : {0u, e9 & ~of::HONEST_CONTEXT}) moved += check_coup_slot(*v, p, extra, other_end);
                }
            }
        });
    }
    ASSERT_GT(positions, 1000u);
    ASSERT_GT(moved, 0u);
    // A coup that ends the game another way (Yuri and Samantha's VP to the USSR's 20) is not a loss the slot names.
    ASSERT_GT(coup_choices, 0u);
    std::cout << "  coup loss slot: " << positions << " positions, " << coup_choices << " coup-target choices ("
              << narrower << " offering fewer than can_coup), " << moved << " slots moved, " << other_end
              << " coups ending the game otherwise\n";
}

TEST(ObservationFeatures, CoupLossSlotAtEveryCoupChoiceOfManyGames) {
    // Every coup-target choice of 400 random games -- Ops coups, the region-locked free coups (Junta, Tear Down This
    // Wall) and the Events' own (Che, Ortega) -- as played and with Nuclear Subs at DEFCON <= 2 and both crises in
    // force, against the coup made on a copy, among the targets the decision's mask offers.
    namespace cid = ts::countries;
    size_t choices = 0, narrower = 0, moved = 0, other_end = 0;
    for (uint64_t seed = 1; seed <= 400; ++seed) {
        random_game(seed, [&](const ts::GameState& t, const uint8_t*, uint16_t) {
            const ts::Player p = t.ctx().decision_player;
            if (p == ts::Player::NONE || !choosing_coup_target(t, p)) return;
            ++choices;
            for (uint8_t c = 0; c < 84; ++c) {
                if (ts::Operations::can_coup(t, p, c) && !may_coup(t, p, c)) { ++narrower; break; }
            }
            ts::GameState v = t;
            v.set_flag(ts::effect_bits::NUCLEAR_SUBS_ACTIVE | ts::effect_bits::CMC_ACTIVE_US | ts::effect_bits::CMC_ACTIVE_USSR);
            v.defcon = std::min<uint8_t>(v.defcon, 2);
            ts::GameState paid = v;
            paid.countries[cid::CUBA].ussr_influence = std::max<uint8_t>(paid.countries[cid::CUBA].ussr_influence, 2);
            paid.countries[cid::TURKEY].us_influence = std::max<uint8_t>(paid.countries[cid::TURKEY].us_influence, 2);
            for (ts::Player q : {ts::Player::US, ts::Player::USSR}) {
                moved += check_coup_slot(t, q, 0, other_end);
                moved += check_coup_slot(v, q, 0, other_end);
                moved += check_coup_slot(paid, q, 0, other_end);
            }
        });
    }
    ASSERT_GT(choices, 1000u);
    ASSERT_GT(narrower, 0u);
    std::cout << "  coup choices: " << choices << " (" << narrower << " offering fewer than can_coup), " << moved
              << " slots moved, " << other_end << " coups ending the game otherwise\n";
}
