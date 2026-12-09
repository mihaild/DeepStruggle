#include "ts/ops.hpp"
#include "ts/map_data.hpp"
#include "ts/card_data.hpp"
#include "ts/scoring.hpp"
#include "ts/prng.hpp"
#include "ts/defcon.hpp"
#include "ts/constants.hpp"
#include <algorithm>
#include "ts/victory_points.hpp"

namespace ts {

// Every Ops modifier, with the limit each one carries (owner's ruling, 2026-09-26):
//
//   Containment / Brezhnev Doctrine  +1, to at most 4 -- or 5 for the China Card in Asia, its own
//                                    Asia bonus counted inside that 5;
//   Red Scare/Purge                  -1, to no less than 1;
//   China Card in Asia               +1;
//   Vietnam Revolts                  +1 for the USSR in Southeast Asia, beyond any of those limits
//                                    (a 4 becomes 5, the China Card 6).
//
// The floor of 1 is Red Scare/Purge's, so it applies to the result: under both Purge and Vietnam
// Revolts a 1-Op card is 1 - 1 + 1 = 1. Flooring Purge's own result before the bonus made it 2 --
// at turn 2 AR6 of ts-replayer game 219 the USSR plays Truman Doctrine into Burma under both, and
// the log calls it "1 Ops". Containment/Brezhnev and Purge together net to the printed value.
static uint8_t combine_ops(const GameState& state, uint8_t base_ops, Player player, bool china,
                           bool in_asia, bool in_southeast_asia) noexcept {
    if (base_ops == 0 || player == Player::NONE) return 0;
    const bool raise = (player == Player::US)
        ? state.has_flag(effect_bits::CONTAINMENT_ACTIVE)
        : state.has_flag(effect_bits::BREZHNEV_DOCTRINE_ACTIVE);
    const bool purge = state.has_flag(
        player == Player::US ? effect_bits::PURGE_US_ACTIVE : effect_bits::PURGE_USSR_ACTIVE);

    int16_t ops = static_cast<int16_t>(base_ops) + (raise ? 1 : 0) - (purge ? 1 : 0);
    int16_t cap = 4;
    if (china && in_asia) {
        ops += 1;
        cap = 5;
    }
    if (raise) ops = std::min<int16_t>(ops, std::max<int16_t>(cap, base_ops));
    if (player == Player::USSR && in_southeast_asia &&
        state.has_flag(effect_bits::VIETNAM_REVOLTS_ACTIVE)) {
        ops += 1;
    }
    return static_cast<uint8_t>(std::max<int16_t>(ops, 1));
}

// `target_region` ASIA grants both regional bonuses up front, as the budget handed to a player
// about to spend Ops; the state machine withdraws them if the Ops leave the region.
uint8_t Operations::get_modified_ops(const GameState& state, uint8_t base_ops, Player player, Region target_region) noexcept {
    const bool asia = (target_region == Region::ASIA);
    return combine_ops(state, base_ops, player, false, asia, asia);
}

uint8_t Operations::get_effective_ops(const GameState& state, uint8_t card_id, Player player, Region target_region) noexcept {
    if (card_id < 1 || card_id > 110 || player == Player::NONE) return 0;
    const bool asia = (target_region == Region::ASIA);
    return combine_ops(state, CardData::get_card(card_id).ops, player,
                       card_id == card_ids::THE_CHINA_CARD, asia, asia);
}

uint8_t Operations::get_effective_ops_in(const GameState& state, uint8_t card_id, Player player,
                                         uint8_t country_id) noexcept {
    if (card_id < 1 || card_id > 110 || player == Player::NONE || country_id >= 84) return 0;
    const auto& c = MapData::get_country(country_id);
    return combine_ops(state, CardData::get_card(card_id).ops, player,
                       card_id == card_ids::THE_CHINA_CARD, c.region == Region::ASIA,
                       c.in_southeast_asia);
}

uint8_t Operations::grant_ops_for_card(const GameState& state, uint8_t card_id,
                                       Player player) noexcept {
    return get_effective_ops(state, card_id, player, Region::ASIA);
}

// Ops an event grants: "as if they played a 4 Ops card", "using the Operations value of this
// card". Deluxe rule 7.4.3: they "are treated as if a card had been played for its Operations
// Point Value ... subject to all the restrictions of rule 6.0 and other events limiting their
// placement or value", so Containment, Brezhnev Doctrine and Red Scare/Purge apply -- 7.4.2's
// Example 3 is CIA Created under Containment, worth 2. Region::ASIA grants the Vietnam Revolts
// bonus up front for the ladder to withdraw, as for a card.
uint8_t Operations::grant_ops(const GameState& state, uint8_t base_ops, Player player) noexcept {
    return get_modified_ops(state, base_ops, player, Region::ASIA);
}

void Operations::grant_card_ops_to_ctx(GameState& state, uint8_t card_id, Player player) noexcept {
    state.ctx().pending_ops_value = grant_ops_for_card(state, card_id, player);
    state.ctx().ops_plain = get_effective_ops(state, card_id, player, Region::NONE_REGION);
}

void Operations::grant_event_ops_to_ctx(GameState& state, uint8_t base_ops, Player player) noexcept {
    state.ctx().pending_ops_value = grant_ops(state, base_ops, player);
    state.ctx().ops_plain = get_modified_ops(state, base_ops, player, Region::NONE_REGION);
}

uint8_t Operations::plain_budget(const GameState& state, uint8_t op_card, Player player) noexcept {
    if (state.ctx().ops_plain != 0) return state.ctx().ops_plain;
    return get_effective_ops(state, op_card, player, Region::NONE_REGION);
}

uint8_t Operations::budget_if_spent_in(const GameState& state, Player player,
                                       uint8_t country_id) noexcept {
    const uint8_t budget = state.ctx().pending_ops_value;
    const uint8_t op_card = state.ctx().pending_op_card;
    const bool china = (op_card == card_ids::THE_CHINA_CARD);
    const bool vietnam = (player == Player::USSR &&
                          state.has_flag(effect_bits::VIETNAM_REVOLTS_ACTIVE));
    if (budget == 0 || !(china || vietnam) || country_id >= 84) return budget;

    const auto& c = MapData::get_country(country_id);
    const uint8_t plain = plain_budget(state, op_card, player);
    uint8_t keep = budget;
    if (vietnam && !c.in_southeast_asia) keep = std::min<uint8_t>(keep, plain + (china ? 1 : 0));
    if (china && c.region != Region::ASIA) keep = std::min<uint8_t>(keep, plain);
    return keep;
}

void Operations::mask_region_budget(const GameState& state, Player player, bool influence,
                                    uint8_t* mask_84) noexcept {
    const uint8_t budget = state.ctx().pending_ops_value;
    const uint8_t remaining = state.ctx().remaining_steps;
    const uint8_t spent = (budget > remaining) ? static_cast<uint8_t>(budget - remaining) : 0;
    for (uint8_t i = 0; i < 84; ++i) {
        if (!mask_84[i]) continue;
        const uint8_t keep = budget_if_spent_in(state, player, i);
        if (keep == budget) continue;
        const uint8_t cost = influence ? get_influence_cost(state, player, i) : 1;
        if (spent + cost > keep) mask_84[i] = 0;
    }
}

bool Operations::can_place_influence(const GameState& state, Player p, uint8_t country_id) noexcept {
    if (country_id >= 84 || p == Player::NONE) return false;

    const auto& c_info = MapData::get_country(country_id);

    // Chernobyl restriction check
    if (p == Player::USSR && state.has_flag(effect_bits::CHERNOBYL_ACTIVE)) {
        uint8_t ch_region = static_cast<uint8_t>((state.persistent_effects & effect_bits::CHERNOBYL_REGION_MASK) >> effect_bits::CHERNOBYL_REGION_SHIFT);
        if (c_info.region == static_cast<Region>(ch_region)) {
            return false;
        }
    }

    // Has influence already -- and had it at the start of the action round when `p` is spending
    // Ops, so that Influence an event-first Event gave `p` there does not count (ENG-8, The Iron
    // Lady). The same test as for a neighbour below.
    if (state.countries[country_id].get_influence(p) > 0 &&
        (!state.ctx().start_influence_owned_by(p) || state.ctx().has_start_influence(country_id))) {
        return true;
    }

    // Superpower adjacent
    if (c_info.superpower_adjacent == p) return true;

    // Adjacent to friendly influence (must have had influence at start of Op if snapshot exists).
    // Once the Ops begin the gate applies to either side's question, as it always has: the
    // observation asks it of both players, and changing what the other side's answer reads is a
    // separate decision. A pending snapshot (taken before an event-first Event) gates only its owner.
    const bool has_snapshot = state.ctx().has_start_influence_snapshot() &&
        (!state.ctx().start_influence_pending() || state.ctx().start_influence_owned_by(p));
    for (uint8_t i = 0; i < c_info.num_neighbors; ++i) {
        uint8_t n_id = c_info.neighbors[i];
        if (state.countries[n_id].get_influence(p) > 0) {
            if (!has_snapshot || state.ctx().has_start_influence(n_id)) {
                return true;
            }
        }
    }

    return false;
}

std::array<uint64_t, 2> Operations::placeable_countries(const GameState& state, Player p) noexcept {
    std::array<uint64_t, 2> mask{};
    for (uint8_t i = 0; i < 84; ++i)
        if (can_place_influence(state, p, i)) mask[i >> 6] |= 1ULL << (i & 63);
    return mask;
}

std::array<uint64_t, 2> Operations::coupable_countries(const GameState& state, Player p) noexcept {
    std::array<uint64_t, 2> mask{};
    for (uint8_t i = 0; i < 84; ++i)
        if (can_coup(state, p, i)) mask[i >> 6] |= 1ULL << (i & 63);
    return mask;
}

uint8_t Operations::get_influence_cost(const GameState& state, Player p, uint8_t country_id) noexcept {
    if (country_id >= 84 || p == Player::NONE) return 1;
    Player opp = get_opponent(p);
    return Scoring::is_controlled_by(state, country_id, opp) ? 2 : 1;
}

bool Operations::place_influence(GameState& state, Player p, uint8_t country_id) noexcept {
    if (!can_place_influence(state, p, country_id)) return false;
    state.countries[country_id].add_influence(p, 1);
    return true;
}

bool Operations::can_coup_or_realign(const GameState& state, Player p, uint8_t country_id) noexcept {
    if (country_id >= 84 || p == Player::NONE) return false;

    Player opp = get_opponent(p);
    if (state.countries[country_id].get_influence(opp) == 0) return false;

    const auto& c_info = MapData::get_country(country_id);

    // Special effects that circumvent DEFCON restrictions:
    // Tear Down This Wall (#96) allows US free Coup Attempts or Realignment rolls in Europe regardless of DEFCON
    bool defcon_exempt = (p == Player::US &&
                          state.ctx().pending_op_card == card_ids::TEAR_DOWN_THIS_WALL &&
                          state.ctx().event_granted_ops &&
                          c_info.region == Region::EUROPE);

    if (!defcon_exempt) {
        // DEFCON regional restrictions (Rule 8.1.5)
        if (state.defcon <= 4 && c_info.region == Region::EUROPE) return false;
        if (state.defcon <= 3 && c_info.region == Region::ASIA) return false;
        if (state.defcon <= 2 && c_info.region == Region::MIDDLE_EAST) return false;
    }

    // Special restrictions for USSR
    if (p == Player::USSR) {
        // US/Japan Pact: USSR cannot coup or realign in Japan
        if (state.has_flag(effect_bits::US_JAPAN_PACT_ACTIVE) && country_id == countries::JAPAN) {
            return false;
        }

        // NATO protection: USSR cannot coup or realign in US-controlled European countries
        if (state.has_flag(effect_bits::NATO_ACTIVE) && c_info.region == Region::EUROPE) {
            if (Scoring::is_controlled_by(state, country_id, Player::US)) {
                bool exempt = (country_id == countries::FRANCE && state.has_flag(effect_bits::NATO_CANCELED_FRANCE)) ||
                              (country_id == countries::WEST_GERMANY && state.has_flag(effect_bits::NATO_CANCELED_WEST_GERMANY));
                if (!exempt) return false;
            }
        }
    }

    return true;
}

bool Operations::can_coup_or_realign(const GameState& state, Player p) noexcept {
    if (p == Player::NONE) return false;
    for (uint8_t i = 0; i < 84; ++i) {
        if (can_coup_or_realign(state, p, i)) return true;
    }
    return false;
}

bool Operations::can_coup(const GameState& state, Player p, uint8_t country_id) noexcept {
    if (!can_coup_or_realign(state, p, country_id)) return false;

    const auto& c_info = MapData::get_country(country_id);

    // Coup-specific restrictions:
    // The Reformer prevents all USSR coups in Europe
    if (p == Player::USSR && state.has_flag(effect_bits::THE_REFORMER_PLAYED) && c_info.region == Region::EUROPE) {
        return false;
    }

    return true;
}

bool Operations::coup_lowers_defcon(const GameState& state, Player p, uint8_t country_id) noexcept {
    if (!MapData::get_country(country_id).battleground) return false;
    return !(p == Player::US && state.has_flag(effect_bits::NUCLEAR_SUBS_ACTIVE));
}

bool Operations::coup_loses_game(const GameState& state, Player p, uint8_t country_id) noexcept {
    if (country_id >= 84 || p == Player::NONE) return false;
    if (cuban_missile_crisis_against(state, p) && !can_pay_off_cuban_missile_crisis(state, p)) return true;
    return state.defcon <= 2 && coup_lowers_defcon(state, p, country_id);
}

CoupResult Operations::execute_coup(GameState& state, Player p, uint8_t country_id, uint8_t ops_value, uint8_t forced_roll) noexcept {
    CoupResult res{};
    if (country_id >= 84 || p == Player::NONE) return res;

    Player opp = get_opponent(p);
    const auto& c_info = MapData::get_country(country_id);
    bool defcon_one_loss = false;

    // 1. Cuban Missile Crisis check & cancellation (the crisis and whether it can be paid:
    // cuban_missile_crisis_against / can_pay_off_cuban_missile_crisis, which coup_loses_game reads too)
    if (p == Player::USSR && cuban_missile_crisis_against(state, p)) {
        if (can_pay_off_cuban_missile_crisis(state, p)) {
            // Cancel CMC by removing 2 USSR influence from Cuba
            state.countries[countries::CUBA].remove_influence(Player::USSR, 2);
            state.clear_flag(effect_bits::CMC_ACTIVE_US);
        } else {
            // USSR loses immediately. DEFCON is deliberately NOT set to 1: this is a Cuban
            // Missile Crisis loss, not a thermonuclear one. The flag records it so the loss
            // is distinguishable from a legitimate 20 VP win, which otherwise looks
            // identical from the outside -- same victory_points, same GAME_OVER, DEFCON
            // untouched.
            state.set_flag(effect_bits::CMC_SUICIDE_LOSS);
            state.victory_points = 20;
            state.current_phase = Phase::GAME_OVER;
            res.caused_defcon_suicide = true;
            return res;
        }
    }
    if (p == Player::US && cuban_missile_crisis_against(state, p)) {
        if (!can_pay_off_cuban_missile_crisis(state, p)) {
            // US loses immediately. See the note above on why DEFCON stays put.
            state.set_flag(effect_bits::CMC_SUICIDE_LOSS);
            state.victory_points = -20;
            state.current_phase = Phase::GAME_OVER;
            res.caused_defcon_suicide = true;
            return res;
        }
        if (state.countries[countries::WEST_GERMANY].us_influence >= 2) {
            state.countries[countries::WEST_GERMANY].remove_influence(Player::US, 2);
            state.clear_flag(effect_bits::CMC_ACTIVE_USSR);
        } else {
            state.countries[countries::TURKEY].remove_influence(Player::US, 2);
            state.clear_flag(effect_bits::CMC_ACTIVE_USSR);
        }
    }

    // 2. Military Operations Credit (uses effective ops_value with modifiers). A coup made
    // with an event's own free attempt earns none -- see free_action::coup_earns_no_military_ops.
    if (free_action::coup_earns_no_military_ops(state.ctx().pending_op_card,
                                                state.ctx().event_granted_ops,
                                                state.ctx().resolving_card)) {
        // nothing spent, nothing to record
    } else if (p == Player::US) {
        state.us_mil_ops = static_cast<uint8_t>(std::min(5, static_cast<int>(state.us_mil_ops) + ops_value));
    } else {
        state.ussr_mil_ops = static_cast<uint8_t>(std::min(5, static_cast<int>(state.ussr_mil_ops) + ops_value));
    }

    // 3. DEFCON Degradation on Battleground Coup
    {
        if (coup_lowers_defcon(state, p, country_id)) {
            if (state.defcon > 1) {
                state.defcon--;
                res.defcon_degraded = true;
                if (state.defcon == 2) {
                    state.defcon_dropped_to_2 = 1;
                }
            }

            // The coup that takes DEFCON to 1 still happens: the die is rolled and the
            // influence moves, and only then does the game end with the couping player
            // losing. Returning here instead skipped the roll entirely, so the board froze
            // -- at turn 5's headline of ts-replayer game 102 the USSR's Panama coup removed
            // the two US influence in the log and none in the engine. Deferred to the end.
            defcon_one_loss = (state.defcon == 1);
        }
    }

    // 4. Die Roll & Modifiers
    uint8_t roll = (forced_roll > 0) ? forced_roll : Prng::roll_d6(state.rng_state);
    res.die_roll = roll;
    state.last_die_roll = roll;

    int16_t mod_roll = roll;

    // Latin American Death Squads: each side's play is its own effect, so when both sides have
    // played it this turn both apply and every coup there nets 0.
    bool in_latin_america = (c_info.region == Region::CENTRAL_AMERICA || c_info.region == Region::SOUTH_AMERICA);
    if (in_latin_america) {
        if (state.has_flag(effect_bits::DEATH_SQUADS_US)) {
            mod_roll += (p == Player::US ? 1 : -1);
        }
        if (state.has_flag(effect_bits::DEATH_SQUADS_USSR)) {
            mod_roll += (p == Player::USSR ? 1 : -1);
        }
    }

    // SALT Negotiations
    if (state.has_flag(effect_bits::SALT_ACTIVE)) {
        mod_roll -= 1;
    }

    // 5. Margin Calculation
    int16_t total = mod_roll + ops_value;
    int16_t margin = total - (2 * c_info.stability);
    res.margin = margin;

    if (margin > 0) {
        res.success = true;
        uint8_t opp_inf = state.countries[country_id].get_influence(opp);
        uint8_t to_remove = static_cast<uint8_t>(std::min(static_cast<int16_t>(opp_inf), margin));
        state.countries[country_id].remove_influence(opp, to_remove);
        res.opp_inf_removed = to_remove;

        uint8_t remaining = static_cast<uint8_t>(margin - to_remove);
        if (remaining > 0) {
            state.countries[country_id].add_influence(p, remaining);
            res.player_inf_added = remaining;
        }
    }

    // 6. Yuri and Samantha (#109)
    if (p == Player::US && state.has_flag(effect_bits::YURI_AND_SAMANTHA_ACTIVE)) {
        award_vp(state, -1);
    }

    state.last_roll = DieRollRecord{
        .type = RollType::COUP,
        .roller = p,
        .card_id = 0,
        .country_id = country_id,
        .roll1 = roll,
        .mod1 = static_cast<int8_t>(ops_value + (mod_roll - roll)),
        .roll2 = 0,
        .mod2 = static_cast<int8_t>(2 * c_info.stability),
        .success = (margin > 0),
        .net_delta = static_cast<int8_t>(res.opp_inf_removed + res.player_inf_added)
    };

    // Record turn aggregate
    size_t p_idx = player_to_index(p);
    size_t r_idx = static_cast<size_t>(c_info.region);
    if (p_idx < 2 && r_idx < 6) {
        state.turn_aggregates.coups_by_region[p_idx][r_idx]++;
    }

    if (defcon_one_loss) {
        res.caused_defcon_suicide = true;
        resolve_defcon_one_loss(state, p);
    }

    return res;
}

bool Operations::can_realign(const GameState& state, Player p, uint8_t country_id) noexcept {
    return can_coup_or_realign(state, p, country_id);
}

RealignResult Operations::execute_realign(GameState& state, Player p, uint8_t country_id, uint8_t forced_us_roll, uint8_t forced_ussr_roll) noexcept {
    RealignResult res{};
    if (country_id >= 84 || p == Player::NONE) return res;

    const auto& c_info = MapData::get_country(country_id);

    res.us_roll = (forced_us_roll > 0) ? forced_us_roll : Prng::roll_d6(state.rng_state);
    res.ussr_roll = (forced_ussr_roll > 0) ? forced_ussr_roll : Prng::roll_d6(state.rng_state);
    state.last_die_roll = res.us_roll;
    state.last_opp_die_roll = res.ussr_roll;

    // Compute modifiers
    int16_t us_mod = 0;
    int16_t ussr_mod = 0;

    // +1 for each adjacent controlled country
    for (uint8_t i = 0; i < c_info.num_neighbors; ++i) {
        uint8_t n_id = c_info.neighbors[i];
        if (Scoring::is_controlled_by(state, n_id, Player::US)) us_mod++;
        if (Scoring::is_controlled_by(state, n_id, Player::USSR)) ussr_mod++;
    }

    // +1 if player has more influence in target than opponent
    uint8_t us_inf = state.countries[country_id].us_influence;
    uint8_t ussr_inf = state.countries[country_id].ussr_influence;
    if (us_inf > ussr_inf) us_mod++;
    else if (ussr_inf > us_inf) ussr_mod++;

    // +1 if adjacent to superpower home
    if (c_info.superpower_adjacent == Player::US) us_mod++;
    if (c_info.superpower_adjacent == Player::USSR) ussr_mod++;

    // Iran-Contra Scandal: US -1 Realignment
    if (state.has_flag(effect_bits::IRAN_CONTRA_ACTIVE)) {
        us_mod -= 1;
    }

    res.us_mod = us_mod;
    res.ussr_mod = ussr_mod;
    res.us_total = res.us_roll + us_mod;
    res.ussr_total = res.ussr_roll + ussr_mod;

    if (res.us_total > res.ussr_total) {
        res.winner = Player::US;
        uint8_t diff = static_cast<uint8_t>(res.us_total - res.ussr_total);
        uint8_t to_remove = std::min(diff, state.countries[country_id].ussr_influence);
        state.countries[country_id].remove_influence(Player::USSR, to_remove);
        res.inf_removed = to_remove;
    } else if (res.ussr_total > res.us_total) {
        res.winner = Player::USSR;
        uint8_t diff = static_cast<uint8_t>(res.ussr_total - res.us_total);
        uint8_t to_remove = std::min(diff, state.countries[country_id].us_influence);
        state.countries[country_id].remove_influence(Player::US, to_remove);
        res.inf_removed = to_remove;
    } else {
        res.winner = Player::NONE;
    }

    state.last_roll = DieRollRecord{
        .type = RollType::REALIGNMENT,
        .roller = p,
        .card_id = 0,
        .country_id = country_id,
        .roll1 = res.us_roll,
        .mod1 = static_cast<int8_t>(us_mod),
        .roll2 = res.ussr_roll,
        .mod2 = static_cast<int8_t>(ussr_mod),
        .success = (res.winner == p),
        .net_delta = static_cast<int8_t>(res.inf_removed)
    };

    // Record turn aggregate
    size_t p_idx = player_to_index(p);
    size_t r_idx = static_cast<size_t>(c_info.region);
    if (p_idx < 2 && r_idx < 6) {
        state.turn_aggregates.realignments_by_region[p_idx][r_idx]++;
    }

    return res;
}

void Operations::get_influence_placement_mask(const GameState& state, Player p, uint8_t ops_available, uint8_t* out_mask_84) noexcept {
    for (uint8_t i = 0; i < 84; ++i) {
        if (can_place_influence(state, p, i)) {
            uint8_t cost = get_influence_cost(state, p, i);
            out_mask_84[i] = (ops_available >= cost) ? 1 : 0;
        } else {
            out_mask_84[i] = 0;
        }
    }
}

void Operations::get_coup_target_mask(const GameState& state, Player p, uint8_t* out_mask_84) noexcept {
    for (uint8_t i = 0; i < 84; ++i) {
        out_mask_84[i] = can_coup(state, p, i) ? 1 : 0;
    }
}

void Operations::get_realign_target_mask(const GameState& state, Player p, uint8_t* out_mask_84) noexcept {
    for (uint8_t i = 0; i < 84; ++i) {
        out_mask_84[i] = can_realign(state, p, i) ? 1 : 0;
    }
}

} // namespace ts
