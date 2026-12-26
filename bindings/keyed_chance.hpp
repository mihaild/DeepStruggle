// Keyed chance: a world's randomness tied to the situation it is drawn in, not to how many draws
// came before (the playout batches' `keyed` option).
//
// Every random draw the engine makes -- a coup or realignment die, a war or space-race roll, a
// random discard, the next turn's deal -- comes from `state.rng_state` (SplitMix64). Sharing one
// stream between two continuations of a decision (the rollout root's `shared_dice`, the labeller's
// sibling slice) keeps them paired only until they consume it differently, which is almost at once:
// measured on P34's sibling slice, two candidates' results in one world correlate at 0.23, all of it
// from the shared deal. Here the stream is reset before every engine step to
// hash(world key, situation): two continuations that reach the same situation -- the same turn,
// action round, phasing side, phase, decision, staged roll with its target and roller, steps left
// and resolving card -- draw the same dice and the same cards, however they got there.
//
// Each world's draws are still a fresh random stream (the world key is), so a single continuation
// plays the same game distribution as before; only the coupling between continuations changes.
// No engine change: the engine reads rng_state, and this sets it.
//
// Three packings of the situation, chosen by the mode (the batches' keyed2=True / keyedsym=True, the
// rollout player's chance=keyed2 / chance=keyedsym). The first, `keyed`, widens the player fields as
// signed bytes: Player::USSR is -1, so it sets every higher bit of its word, and whenever the USSR is
// phasing the turn and action round drop out of the situation (the phase, packed below it, stays; the
// decision type and staged roll drop out too when it decides or rolls) -- two of a world's USSR draws
// can then reuse one die across turns. It is kept bit for bit, so every keyed result measured with it stays a measurement of one
// searcher. `keyed2` narrows each player field to its byte first, so every field it lists separates
// situations. `keyedsym` makes keyed's accident symmetric: any side (US or USSR) in a player field is
// ORed in as all ones, so the same fields drop out for both sides -- a coup's die does not depend on
// the turn or action round it is rolled in, which pairs "coup X now, Y later" with "Y now, X later"
// (the owner, 2026-11-22) -- and one more word, the three player fields as bytes, keeps the two sides'
// situations apart. keyed and keyed2 are unchanged by it.
//
// A fourth mode, keyedev (Mode::kEvent, the `ev` section below), keys no situation at all: each chance event by
// itself -- a die by its event and occurrence this turn, a random pick by card priority, a deal by card priority
// per deal epoch. The three packings are untouched by it, bit for bit.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstring>
#include <cstdint>
#include <type_traits>
#include <utility>

#include "ts/card_data.hpp"
#include "ts/constants.hpp"
#include "ts/engine.hpp"
#include "ts/game_state.hpp"
#include "ts/prng.hpp"
#include "ts/action_mask.hpp"
#include "ts/chance.hpp"
#include "ts/turn_record.hpp"
#include "rollout_batch.hpp"

namespace ts::keyed {

inline uint64_t mix(uint64_t h, uint64_t v) noexcept {
    uint64_t z = h ^ (v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2));
    return Prng::next_u64(z);
}

// The packing of a situation's player fields (see the top of this file).
enum class Mode : uint8_t {
    kKeyed = 0,     // widened as signed bytes: the USSR (-1) hides every field above it
    kKeyed2 = 1,    // narrowed to a byte: every field counts
    kKeyedSym = 2,  // any side widened as all ones, both sides hide alike; the players as bytes mixed in apart
    kEvent = 3,     // keyedev: no situation at all -- each chance EVENT keyed by itself (the `ev` section below)
};

// The mode a batch's options name: keyed2, keyedsym and keyedev are exclusive (the bindings refuse two).
constexpr Mode mode_of(bool keyed2, bool keyedsym, bool keyedev = false) noexcept {
    return keyedev ? Mode::kEvent : keyedsym ? Mode::kKeyedSym : keyed2 ? Mode::kKeyed2 : Mode::kKeyed;
}

// The situation a step is taken in, hashed with the world's key, its player fields packed by `mode`.
inline uint64_t situation(const GameState& s, uint64_t world_key, Mode mode) noexcept {
    const auto player = [mode](Player p) noexcept -> uint64_t {
        switch (mode) {
            case Mode::kKeyed2: return uint64_t{static_cast<uint8_t>(p)};
            case Mode::kKeyedSym: return p == Player::NONE ? uint64_t{0} : ~uint64_t{0};
            case Mode::kKeyed: break;
        }
        return uint64_t(p);
    };
    const auto byte = [](Player p) noexcept { return uint64_t{static_cast<uint8_t>(p)}; };
    const auto& c = s.ctx();
    uint64_t h = world_key;
    h = mix(h, (uint64_t{s.turn} << 24) | (uint64_t{s.action_round} << 16) |
               (player(s.phasing_player) << 8) | uint64_t(s.current_phase));
    h = mix(h, (uint64_t(c.decision_type) << 40) | (player(c.decision_player) << 32) |
               (uint64_t(c.pending_roll) << 24) | (uint64_t{c.roll_target} << 16) |
               (player(c.roll_actor) << 8) | uint64_t{c.remaining_steps});
    h = mix(h, (uint64_t{c.resolving_card} << 24) | (uint64_t{c.pending_op_card} << 16) |
               (uint64_t{s.ctx_stack_depth} << 8) | uint64_t{s.headline_stage});
    if (mode == Mode::kKeyedSym)   // the sides the all-ones fields no longer tell apart
        h = mix(h, (byte(s.phasing_player) << 16) | (byte(c.decision_player) << 8) | byte(c.roll_actor));
    return h;
}


// The next deal from one deck order per world: each card a fixed priority hash(world key, card), and
// each player dealt the deck's cards in priority order (the USSR first, as the engine deals) through
// the engine's forced-deal slots. Keyed draws alone pick by index among the deck's cards, so two
// decks differing by one card deal differently from there on; by priority, they deal the same cards
// except where that card is concerned. The deck is predicted as the deal will see it: today's deck,
// plus the era's cards at turns 4 and 8 (StateMachine::add_era_cards_to_deck). A deal the deck cannot
// cover -- a reshuffle mid-deal -- is left to the keyed stream.
inline void force_deal(GameState& s, uint64_t world_key) noexcept {
    const int next = s.turn + 1;
    if (next > 10) return;
    const WarEra era_added = next == 4 ? WarEra::MID : next == 8 ? WarEra::LATE : WarEra::EARLY;
    uint8_t deck[111];
    uint64_t prio[111];
    size_t n = 0;
    int hand_us = 0, hand_ussr = 0;
    for (uint8_t i = 1; i <= 110; ++i) {
        const CardLocation loc = s.card_locations[i];
        hand_us += in_hand_of(loc, Player::US) ? 1 : 0;
        hand_ussr += in_hand_of(loc, Player::USSR) ? 1 : 0;
        const bool joins = era_added != WarEra::EARLY && i != card_ids::THE_CHINA_CARD &&
                           CardData::get_card(i).era == era_added;
        if (loc == CardLocation::DRAW_DECK || joins) {
            deck[n] = i;
            prio[n] = mix(world_key ^ 0xDEC0DEDULL, i);
            ++n;
        }
    }
    // One card more than each hand lacks, as a reserve: the Eagle/Bear Has Landed privilege may discard a card
    // after this, before the deal, and that hand then takes one more -- from its own reserve, never
    // from a card meant for the other hand. An unused reserve stays in the deck.
    const int target = next <= 3 ? 8 : 9;
    const int need_ussr = std::min<int>(GameState::FORCED_DEAL_MAX, std::max(0, target - hand_ussr) + 1);
    const int need_us = std::min<int>(GameState::FORCED_DEAL_MAX, std::max(0, target - hand_us) + 1);
    if (need_ussr + need_us > static_cast<int>(n)) return;
    for (size_t a = 1; a < n; ++a) {          // insertion sort by priority: n <= 110, once a turn
        for (size_t b = a; b > 0 && prio[b] < prio[b - 1]; --b) {
            std::swap(prio[b], prio[b - 1]);
            std::swap(deck[b], deck[b - 1]);
        }
    }
    for (int k = 0; k < need_ussr; ++k) s.forced_deal_ussr[k] = deck[k];
    for (int k = 0; k < need_us; ++k) s.forced_deal_us[k] = deck[need_ussr + k];
    s.forced_deal_ussr_count = static_cast<uint8_t>(need_ussr);
    s.forced_deal_us_count = static_cast<uint8_t>(need_us);
    s.forced_deal_ussr_pos = 0;
    s.forced_deal_us_pos = 0;
}

// Key the stream for the step about to be taken from `s` (and, at the turn's end, the deal). The
// situation modes only: keyedev keys a step by what the step does, so it needs the step (`step_flat`,
// `step_auto` below); keyed with Mode::kEvent this keys as keyed2.
inline void key(GameState& s, uint64_t world_key, Mode mode) noexcept {
    s.rng_state = situation(s, world_key, mode == Mode::kEvent ? Mode::kKeyed2 : mode);
    if (rollout::at_turn_cleanup(s)) force_deal(s, world_key);   // the turn end deals next
}

// ---------------------------------------------------------------------------------------------------------------
// keyedev (Mode::kEvent; the owner, 2026-12-16): each chance EVENT keyed by itself, not by the situation it is
// drawn in -- for the search (candidates compared at the same worlds) and evaluation matches (a seat-swapped pair
// staying close), not a training baseline. Three kinds of draw, each a function of (world key, state) alone:
//
//  * A DIE: the stream is reset to hash(world key, roll kind, the event's own fields, turn, occurrence), where
//    the fields name the event and nothing about how it was reached -- a coup is (target, roller), never the card
//    or its Ops, the steps left or the action round, so a 4-Ops and a 3-Ops coup at one country roll the same
//    die -- and the occurrence is how many earlier dice of that event this turn's record holds (`dice_event`).
//    A two-dice roll (realignment, Summit, Olympic Games with its re-rolls) takes the event stream's
//    successive draws, so each side's die is the event's too.
//  * A RANDOM PICK -- Five Year Plan's, Terrorism's (one or two discards) and Grain Sales' from a hand, Our Man
//    in Tehran's five and Ask Not's replacements from the deck: each candidate a priority hash(world key, event,
//    turn, occurrence, card), the lowest present taken, so two continuations of a world take the same card
//    whenever both hold it; across worlds the lowest of iid priorities is uniform over the candidates, several
//    draws of one event take the lowest few (a uniform subset), and two occurrences have independent priorities.
//    The engine's own pick sites name the card through the pick hook (ts/chance.hpp), set by a scoped guard
//    around this one step only (`step`); the draw itself still advances rng_state as before.
//  * A DEAL: one priority per (world, deal epoch, card) chooses which cards the deck deals (the top n), an
//    independent one splits them between the hands, through the engine's forced-deal slots; a reshuffle in
//    mid-deal starts the next epoch (`plan_deal`). Exactly a uniform shuffle's distribution.
//
// Every draw is coupled this way. The stream a non-dice step starts from (`other_key`) decides nothing unless a
// planned deal is refused (`stats().deal_misses`, never seen). Under an overflowed turn record the occurrence
// cannot be counted, and a hash of the state stands in: keys stay distinct, the coupling is lost there.
namespace ev {

constexpr uint64_t kGolden = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t inverse_odd(uint64_t a) noexcept {   // a^-1 mod 2^64 (Newton: each pass doubles the bits)
    uint64_t x = a;
    for (int i = 0; i < 6; ++i) x *= 2 - a * x;
    return x;
}
constexpr uint64_t kInvGolden = inverse_odd(kGolden);
// Draws a step consumed from a stream that started at `from` (each next_u64 adds the golden ratio).
inline uint64_t draws(uint64_t from, uint64_t to) noexcept { return (to - from) * kInvGolden; }

// The tags that keep the kinds of draw apart.
constexpr uint64_t kDie = 0xD1CEull << 48, kPick = 0x91C4ull << 48,
                   kDeal = 0xDEA1ull << 48, kSplit = 0x5B11ull << 48, kOther = 0x07E4ull << 48,
                   kOverflow = 0x0F10ull << 48;

// What keyedev did, process-wide (a diagnostic the tests read; every counter but the first two should stay 0
// outside the documented cases).
struct Stats {
    std::atomic<uint64_t> dice{0};             // dice steps keyed by their event
    std::atomic<uint64_t> picks{0};            // random picks named by card priority (through the pick hook)
    std::atomic<uint64_t> deals{0};            // deals planned through the forced-deal slots
    std::atomic<uint64_t> stream_draws{0};     // draws of a step no pick and no plan named (expected: 0)
    std::atomic<uint64_t> deal_misses{0};      // a deal that drew from the stream (its plan not taken whole)
    std::atomic<uint64_t> overflow_keys{0};    // dice or picks keyed while the turn record had overflowed
};
inline Stats& stats() noexcept {
    static Stats s;
    return s;
}

inline turn_record::Fields entry(const GameState& s, int i) noexcept {
    return turn_record::decode(s.turn_record.entries[static_cast<size_t>(i)]);
}

// Folds one value's bytes into h. A type with padding does not compile: its padding would be hashed, and that is
// whatever the memory held before, so two equal states could hash apart.
template <typename T>
inline uint64_t hash_value(uint64_t h, const T& v) noexcept {
    static_assert(std::has_unique_object_representations_v<T>, "hash a type with padding member by member");
    const auto* b = reinterpret_cast<const unsigned char*>(&v);
    size_t i = 0;
    for (; i + 8 <= sizeof(T); i += 8) {
        uint64_t w;
        std::memcpy(&w, b + i, 8);
        h = mix(h, w);
    }
    if (i < sizeof(T)) {
        uint64_t w = 0;
        std::memcpy(&w, b + i, sizeof(T) - i);
        h = mix(h, w);
    }
    return h;
}
template <typename... T>
inline uint64_t hash_values(uint64_t h, const T&... v) noexcept {
    ((h = hash_value(h, v)), ...);
    return h;
}

inline uint64_t frame_hash(uint64_t h, const DecisionContext& c) noexcept {
    const auto& [player, type, op_mode, op_card, ops_value, steps, per_country, early_stop, resolving, timing, start,
                 visited, node_counts, suppress, granted, roll, roll_target, roll_actor, stage, ops_plain, canon_floor,
                 canon_left, canon_tag] = c;
    return hash_values(h, player, type, op_mode, op_card, ops_value, steps, per_country, early_stop, resolving, timing,
                       start, visited, node_counts, suppress, granted, roll, roll_target, roll_actor, stage, ops_plain,
                       canon_floor, canon_left, canon_tag);
}

// Under an overflowed record the occurrence cannot be counted: the event is keyed by everything in the state
// instead (every member but the stream itself), so two of its dice in one turn still differ wherever the
// state does. Rare (the cap is 192 entries a turn); coupling is lost there, uniqueness is not by construction.
// Member by member, never the raw bytes: the padding between members is not part of the state. The bindings name
// every member, so one added to GameState or DecisionContext does not compile until it is hashed here.
inline uint64_t state_hash(const GameState& s) noexcept {
    const auto& [vp, defcon, us_mil, ussr_mil, us_space, ussr_space, turn, round, phasing, hl_us, hl_ussr, hl_first,
                 hl_second, hl_stage, hl_first_owner, hl_second_owner, phase, forced_player, forced_card, dropped_to_2,
                 last_roll, last_die, last_opp_die, tracks, track_count, deal_us, deal_ussr, deal_us_n, deal_ussr_n,
                 deal_us_pos, deal_ussr_pos, china_holder, china_playable, seat_rules, canon_prio, canon_prio_tag,
                 effects, cards, countries, frames, depth, record, last_play, open_play, rng] = s;
    static_cast<void>(rng);   // the stream itself: left out
    uint64_t h = hash_values(kOverflow, vp, defcon, us_mil, ussr_mil, us_space, ussr_space, turn, round, phasing, hl_us,
                             hl_ussr, hl_first, hl_second, hl_stage, hl_first_owner, hl_second_owner, phase,
                             forced_player, forced_card, dropped_to_2, last_roll, last_die, last_opp_die, tracks,
                             track_count, deal_us, deal_ussr, deal_us_n, deal_ussr_n, deal_us_pos, deal_ussr_pos,
                             china_holder, china_playable, seat_rules, canon_prio, canon_prio_tag, effects, cards,
                             countries, depth, record, last_play, open_play);
    for (const DecisionContext& c : frames) h = frame_hash(h, c);
    return h;
}

// A die's event: (kind, roller, target, card) and its occurrence this turn. The roller is the engine's own
// (roll_actor, else the phasing side); the occurrence counts this turn's earlier recorded dice that could be the
// same event -- a superset is safe (it only ever counts more), a subset would let two dice share a key, so each
// count takes every entry its kind can write:
//   coup, war  the same roller and country with no second die (a coup's and a war's record has none),
//   realign    the same roller and country with a second die (the opponent's),
//   space, trap the same roller, no country, no second die,
//   Olympics, Summit  no country with a second die (each rolls two), either side.
struct DiceEvent {
    RollType kind;
    Player roller;
    uint8_t target;   // the country, else 255
    uint8_t card;     // a war's card, else 0
    uint8_t turn;
    uint32_t occurrence;
    bool overflow;
};

inline DiceEvent dice_event(const GameState& s) noexcept {
    const auto& c = s.ctx();
    DiceEvent e{c.pending_roll, c.roll_actor != Player::NONE ? c.roll_actor : s.phasing_player, 255, 0, s.turn, 0,
                s.turn_record.overflow != 0};
    switch (e.kind) {
        case RollType::COUP:
        case RollType::REALIGNMENT:
            e.target = c.roll_target;
            break;
        case RollType::WAR_EVENT:
            e.target = c.roll_target;
            e.card = c.resolving_card;
            break;
        case RollType::OLYMPIC_GAMES:   // the sponsor rolls with a +2 against the opponent
            break;
        case RollType::SUMMIT:          // both sides alike, whoever played it
            e.roller = Player::NONE;
            break;
        default:                        // space race, trap escape: the side rolling
            break;
    }
    const bool country = e.target < 84;
    const bool two = e.kind == RollType::REALIGNMENT || e.kind == RollType::OLYMPIC_GAMES || e.kind == RollType::SUMMIT;
    uint32_t n = 0;
    for (int i = 0; i < s.turn_record.count; ++i) {
        const turn_record::Fields f = entry(s, i);
        if (f.decision_type != DecisionType::ROLL_DIE) continue;
        const bool f_country = f.country < 84;
        const bool f_two = f.secondary != 0;
        if (f_country != country || f_two != two) continue;
        if (country && (f.country != e.target || f.who != e.roller)) continue;
        if (!country && !two && f.who != e.roller) continue;
        ++n;
    }
    e.occurrence = n;
    return e;
}

inline uint64_t dice_key(const GameState& s, uint64_t world_key) noexcept {
    const DiceEvent e = dice_event(s);
    uint64_t h = mix(world_key ^ kDie, (uint64_t(e.kind) << 32) | (uint64_t{static_cast<uint8_t>(e.roller)} << 24) |
                                           (uint64_t{e.target} << 16) | (uint64_t{e.card} << 8) | uint64_t{e.turn});
    h = mix(h, e.occurrence);
    if (e.overflow) h = mix(h, state_hash(s));
    return h;
}

// A pick event's occurrence: this turn's earlier draws of that event in the record (a pick writes one SELECT_CARD
// entry per card drawn, its card field the picking event).
inline uint32_t pick_occurrence(const GameState& s, uint8_t event) noexcept {
    uint32_t n = 0;
    for (int i = 0; i < s.turn_record.count; ++i) {
        const turn_record::Fields f = entry(s, i);
        n += (f.decision_type == DecisionType::SELECT_CARD && f.card == event) ? 1 : 0;
    }
    return n;
}

inline uint64_t pick_priority(uint64_t world_key, uint8_t event, uint8_t turn, uint32_t occurrence, uint8_t card,
                              uint64_t overflow_salt) noexcept {
    uint64_t h = mix(world_key ^ kPick, (uint64_t{event} << 8) | turn);
    h = mix(h, occurrence);
    if (overflow_salt) h = mix(h, overflow_salt);
    return mix(h, card);
}

// The event a pick site keys by: the card whose event picks (its id, as the turn record names the picking event).
inline uint8_t site_event(chance::PickSite site) noexcept {
    switch (site) {
        case chance::PickSite::FIVE_YEAR_PLAN: return card_ids::FIVE_YEAR_PLAN;
        case chance::PickSite::TERRORISM: return card_ids::TERRORISM;
        case chance::PickSite::GRAIN_SALES: return card_ids::GRAIN_SALES;
        case chance::PickSite::OUR_MAN_IN_TEHRAN: return card_ids::OUR_MAN_IN_TEHRAN;
        case chance::PickSite::ASK_NOT: return card_ids::ASK_NOT_WHAT_YOUR_COUNTRY_CAN_DO_FOR_YOU;
    }
    return 0;
}

// The occurrence of a pick: this turn's earlier draws of its event in the record for the three the record writes
// (Five Year Plan, Terrorism, Grain Sales); 0 for Our Man in Tehran and Ask Not, which the record does not write
// and which are removed once their event has drawn (one occurrence a game). The record is the step's pre-step one
// throughout the step (record_step writes after it), so every draw of one event in a step shares one occurrence
// and takes the next lowest priority: Terrorism's two discards, Our Man in Tehran's five cards.
inline uint32_t site_occurrence(const GameState& s, chance::PickSite site) noexcept {
    switch (site) {
        case chance::PickSite::OUR_MAN_IN_TEHRAN:
        case chance::PickSite::ASK_NOT:
            return 0;
        default:
            return pick_occurrence(s, site_event(site));
    }
}

// The pick hook keyedev sets for one step: the candidate of lowest priority.
struct HookCtx {
    uint64_t world_key;
    mutable uint32_t calls;   // picks named in this step
};
inline uint32_t choose(const void* ctx, const GameState& s, chance::PickSite site, const uint8_t* cands,
                       uint32_t cnt) noexcept {
    const HookCtx& c = *static_cast<const HookCtx*>(ctx);
    ++c.calls;
    const uint8_t event = site_event(site);
    const uint32_t occ = site_occurrence(s, site);
    uint64_t salt = 0;
    if (s.turn_record.overflow) {
        salt = state_hash(s);
        stats().overflow_keys.fetch_add(1, std::memory_order_relaxed);
    }
    uint32_t best = 0;
    uint64_t best_p = pick_priority(c.world_key, event, s.turn, occ, cands[0], salt);
    for (uint32_t j = 1; j < cnt; ++j) {
        const uint64_t p = pick_priority(c.world_key, event, s.turn, occ, cands[j], salt);
        if (p < best_p) { best_p = p; best = j; }
    }
    stats().picks.fetch_add(1, std::memory_order_relaxed);
    return best;
}

// The stream a step with no die starts from; it decides only draws nothing else keys (see the top of `ev`).
inline uint64_t other_key(const GameState& s, uint64_t world_key, uint32_t action) noexcept {
    const auto& c = s.ctx();
    uint64_t h = mix(world_key ^ kOther, (uint64_t{s.turn} << 40) | (uint64_t{s.action_round} << 32) |
                                             (uint64_t(c.decision_type) << 24) | (uint64_t{c.resolving_card} << 16) |
                                             (uint64_t{c.pending_op_card} << 8) | uint64_t{s.ctx_stack_depth});
    return mix(h, action);
}

// The next deal, planned through the forced-deal slots at the step that deals (the turn's cleanup, or the
// Eagle/Bear Has Landed discard that precedes it, `discarded` its card). The engine deals one card at a time,
// the USSR first, alternately, a full hand sitting out, and reshuffles the discard pile in when the deck runs
// out; under a uniform shuffle the cards a deck segment deals are a uniform subset and their split between
// the hands, by the draw order's counts, uniform. Here: the segment's top n cards by priority(world, epoch,
// card) are dealt and split by a second, independent priority -- the same law, and a deck differing by one
// card deals at most that card differently, not a cascade. Epoch: the turn dealt, and 1 more for the
// reshuffled pile.
inline void plan_deal(GameState& s, uint64_t world_key, uint8_t discarded, Player discarder) noexcept {
    s.forced_deal_us_count = s.forced_deal_ussr_count = 0;
    s.forced_deal_us_pos = s.forced_deal_ussr_pos = 0;
    const int next = s.turn + 1;
    if (next > 10) return;
    const WarEra era_added = next == 4 ? WarEra::MID : next == 8 ? WarEra::LATE : WarEra::EARLY;
    uint8_t deck[111], pile[111];
    int nd = 0, np = 0;
    int have[2] = {0, 0};   // USSR, US (the engine's order)
    for (uint8_t i = 1; i <= 110; ++i) {
        CardLocation loc = s.card_locations[i];
        if (i == discarded) loc = CardLocation::DISCARD_PILE;
        const bool joins = era_added != WarEra::EARLY && i != card_ids::THE_CHINA_CARD &&
                           CardData::get_card(i).era == era_added;
        if (joins || loc == CardLocation::DRAW_DECK) deck[nd++] = i;
        else if (loc == CardLocation::DISCARD_PILE && i != card_ids::THE_CHINA_CARD) pile[np++] = i;
        else {
            have[0] += in_hand_of(loc, Player::USSR) ? 1 : 0;
            have[1] += in_hand_of(loc, Player::US) ? 1 : 0;
        }
    }
    (void)discarder;
    const int target = next <= 3 ? 8 : 9;
    // The draw order: who draws the j-th card.
    uint8_t who[2 * GameState::FORCED_DEAL_MAX];
    int n = 0;
    {
        int cnt[2] = {have[0], have[1]};
        while (cnt[0] < target || cnt[1] < target) {
            for (int k = 0; k < 2; ++k) {
                if (cnt[k] >= target) continue;
                who[n++] = static_cast<uint8_t>(k);
                ++cnt[k];
            }
        }
    }
    uint8_t q[2][GameState::FORCED_DEAL_MAX];
    int qn[2] = {0, 0};
    auto segment = [&](uint8_t* cards, int m, int first, int count, uint64_t epoch) {
        // the top `count` of the m cards by the deal priority, then the first `ussr` of those by the split's
        uint64_t pr[111];
        for (int j = 0; j < m; ++j) pr[j] = mix(mix(world_key ^ kDeal, epoch), cards[j]);
        for (int a = 1; a < m; ++a)
            for (int b = a; b > 0 && pr[b] < pr[b - 1]; --b) { std::swap(pr[b], pr[b - 1]); std::swap(cards[b], cards[b - 1]); }
        int ussr = 0;
        for (int j = first; j < first + count; ++j) ussr += who[j] == 0 ? 1 : 0;
        for (int j = 0; j < count; ++j) pr[j] = mix(mix(world_key ^ kSplit, epoch), cards[j]);
        for (int a = 1; a < count; ++a)
            for (int b = a; b > 0 && pr[b] < pr[b - 1]; --b) { std::swap(pr[b], pr[b - 1]); std::swap(cards[b], cards[b - 1]); }
        for (int j = 0; j < count; ++j) {
            const int side = j < ussr ? 0 : 1;
            if (qn[side] < GameState::FORCED_DEAL_MAX) q[side][qn[side]++] = cards[j];
        }
    };
    const int from_deck = std::min(n, nd);
    const int from_pile = std::min(n - from_deck, np);
    const uint64_t epoch = uint64_t(next) << 8;
    if (from_deck > 0) segment(deck, nd, 0, from_deck, epoch);
    if (from_pile > 0) segment(pile, np, from_deck, from_pile, epoch | 1);
    for (int k = 0; k < qn[0]; ++k) s.forced_deal_ussr[k] = q[0][k];
    for (int k = 0; k < qn[1]; ++k) s.forced_deal_us[k] = q[1][k];
    s.forced_deal_ussr_count = static_cast<uint8_t>(qn[0]);
    s.forced_deal_us_count = static_cast<uint8_t>(qn[1]);
    stats().deals.fetch_add(1, std::memory_order_relaxed);
}

inline bool at_landed_discard(const GameState& s) noexcept {
    return s.ctx().decision_type == DecisionType::SELECT_CARD &&
           s.ctx().resolving_card == card_ids::EAGLE_BEAR_LANDED_DISCARD;
}

inline bool dice_step(const GameState& s) noexcept {
    const auto& c = s.ctx();
    return c.decision_player == Player::NONE && c.decision_type == DecisionType::ROLL_DIE &&
           c.pending_roll != RollType::TURN_CLEANUP && c.pending_roll != RollType::NONE;
}

// One step under keyedev. `apply` takes the step on a state and says whether it did; `action` is the flat
// action (UINT32_MAX for an auto step).
template <class Apply>
inline bool step(GameState& s, uint64_t world_key, Apply&& apply, uint32_t action) noexcept {
    if (dice_step(s)) {
        if (s.turn_record.overflow) stats().overflow_keys.fetch_add(1, std::memory_order_relaxed);
        s.rng_state = dice_key(s, world_key);
        stats().dice.fetch_add(1, std::memory_order_relaxed);
        return apply(s);
    }
    if (rollout::at_turn_cleanup(s)) {
        plan_deal(s, world_key, 0, Player::NONE);
    } else if (at_landed_discard(s) && action != UINT32_MAX) {
        const MicroAction ma = ActionMask::decode_flat_action_212(s, static_cast<uint16_t>(action));
        const uint8_t card = ma.primary_id;
        const bool discards = ma.decision_type == DecisionType::SELECT_CARD && !ma.is_confirm_done() && card >= 1 &&
                              card <= 110;
        plan_deal(s, world_key, discards ? card : 0, s.ctx().decision_player);
    }
    const uint8_t turn = s.turn;
    const uint64_t r0 = other_key(s, world_key, action);
    s.rng_state = r0;
    const HookCtx ctx{world_key, 0};
    const chance::PickHook hook{&choose, &ctx};
    bool ok;
    {
        const chance::ScopedPickHook guard(&hook);   // this step only, this thread only; cleared on every exit
        ok = apply(s);
    }
    if (!ok) return false;
    // Every draw is a pick the hook named (a pick of more than one candidate draws once) or nothing: anything
    // else drew from the stream. A step that dealt draws nothing when its plan was taken whole.
    const uint64_t k = draws(r0, s.rng_state);
    if (k > ctx.calls) {
        if (s.turn != turn) stats().deal_misses.fetch_add(1, std::memory_order_relaxed);
        else stats().stream_draws.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

}  // namespace ev

// A match deal's world key (tools/tournament.py --chance): the pair seed in a hash domain of its own, so it is no
// stream any searcher draws (they draw their worlds' keys from their own generators).
inline uint64_t match_key(uint64_t pair_seed) noexcept {
    return mix(mix(0x4D41544348ULL /* "MATCH" */, 0x6B65796564ULL /* "keyed" */), pair_seed);
}

// One decision step, keyed: the situation modes key the stream and take it (what every caller did before
// keyedev existed, bit for bit); keyedev keys the step by its events.
inline bool step_flat(GameState& s, uint64_t world_key, Mode mode, uint16_t a) noexcept {
    if (mode != Mode::kEvent) {
        key(s, world_key, mode);
        return Engine::step_flat(s, a);
    }
    return ev::step(s, world_key, [a](GameState& x) noexcept { return Engine::step_flat(x, a); }, a);
}

// One micro-step of Engine::auto_advance_step, keyed; 0 when there is none to take.
inline size_t step_auto(GameState& s, uint64_t world_key, Mode mode) noexcept {
    if (mode != Mode::kEvent) {
        key(s, world_key, mode);
        return Engine::auto_advance_step(s, 1);
    }
    return ev::step(s, world_key, [](GameState& x) noexcept { return Engine::auto_advance_step(x, 1) != 0; },
                    UINT32_MAX) ? 1 : 0;
}

// Engine::auto_advance_step, one micro-step at a time with the stream keyed before each: the
// position the full drain would reach, every draw on the way keyed. Returns the steps taken.
inline size_t advance(GameState& s, uint64_t world_key, Mode mode) noexcept {
    size_t n = 0;
    for (; n < 4096; ++n) {
        if (Engine::is_terminal(s)) break;
        if (step_auto(s, world_key, mode) == 0) break;
    }
    return n;
}

}  // namespace ts::keyed
