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
#include <utility>

#include "ts/card_data.hpp"
#include "ts/constants.hpp"
#include "ts/engine.hpp"
#include "ts/game_state.hpp"
#include "ts/prng.hpp"
#include "ts/action_mask.hpp"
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
//  * A RANDOM PICK from a hand (Five Year Plan, Terrorism -- one or two discards --, Grain Sales): each
//    candidate a priority hash(world key, event, turn, occurrence, card), the top one present taken, so two
//    continuations of a world pick the same card whenever both hold it; across worlds the top of iid
//    priorities is uniform over the candidates, and two occurrences have independent priorities. The engine
//    picks by index from rng_state, so the index is realised by inverting SplitMix64 (`state_for_output`):
//    the candidate list is read off the engine itself, one probe step per index (`realise_picks`).
//  * A DEAL: one priority per (world, deal epoch, card) chooses which cards the deck deals (the top n), an
//    independent one splits them between the hands, through the engine's forced-deal slots; a reshuffle in
//    mid-deal starts the next epoch (`plan_deal`). Exactly a uniform shuffle's distribution.
//
// What rng_state cannot realise is left to an event-keyed stream (`other_key`), still a fresh random stream
// per world: the deck draws of Our Man in Tehran and Ask Not (up to five draws in one handler call) and a pick
// fired inside another pick's step (Five Year Plan discarding Grain Sales or Our Man in Tehran) -- one seed
// fixes one draw; `stats()` counts them.
namespace ev {

constexpr uint64_t kGolden = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t inverse_odd(uint64_t a) noexcept {   // a^-1 mod 2^64 (Newton: each pass doubles the bits)
    uint64_t x = a;
    for (int i = 0; i < 6; ++i) x *= 2 - a * x;
    return x;
}
constexpr uint64_t kInvGolden = inverse_odd(kGolden);
constexpr uint64_t unshift(uint64_t y, int k) noexcept {   // the inverse of x ^ (x >> k)
    uint64_t x = y;
    for (int s = k; s < 64; s += k) x ^= y >> s;
    return x;
}
// The state whose next_u64 is `v`: SplitMix64's output function is a bijection.
constexpr uint64_t state_for_output(uint64_t v) noexcept {
    uint64_t z = unshift(v, 31);
    z *= inverse_odd(0x94D049BB133111EBULL);
    z = unshift(z, 27);
    z *= inverse_odd(0xBF58476D1CE4E5B9ULL);
    z = unshift(z, 30);
    return z - kGolden;
}
inline constexpr bool inverts(uint64_t v) noexcept { uint64_t x = state_for_output(v); return Prng::next_u64(x) == v; }
static_assert(inverts(0) && inverts(5) && inverts(0x123456789ABCDEFULL) && inverts(~uint64_t{0}));

// Draws a step consumed from a stream that started at `from` (each next_u64 adds the golden ratio).
inline uint64_t draws(uint64_t from, uint64_t to) noexcept { return (to - from) * kInvGolden; }

// The tags that keep the kinds of draw apart.
constexpr uint64_t kDie = 0xD1CEull << 48, kPick = 0x91C4ull << 48, kPickStream = 0x5EEDull << 48,
                   kDeal = 0xDEA1ull << 48, kSplit = 0x5B11ull << 48, kOther = 0x07E4ull << 48,
                   kOverflow = 0x0F10ull << 48;

// What keyedev did, process-wide (a diagnostic the tests read; every counter but the first two should stay 0
// outside the documented cases).
struct Stats {
    std::atomic<uint64_t> dice{0};             // dice steps keyed by their event
    std::atomic<uint64_t> picks{0};            // random picks realised by card priority
    std::atomic<uint64_t> deals{0};            // deals planned through the forced-deal slots
    std::atomic<uint64_t> stream_draws{0};     // steps whose draws only the event-keyed stream decides
    std::atomic<uint64_t> pick_misses{0};      // a pick whose realised card is not the planned one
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

// Under an overflowed record the occurrence cannot be counted: the event is keyed by everything in the state
// instead (bytes, the stream itself excluded), so two of its dice in one turn still differ wherever the
// state does. Rare (the cap is 192 entries a turn); coupling is lost there, uniqueness is not by construction.
inline uint64_t state_hash(const GameState& s) noexcept {
    GameState c = s;
    c.rng_state = 0;
    const auto* b = reinterpret_cast<const unsigned char*>(&c);
    uint64_t h = kOverflow;
    size_t i = 0;
    for (; i + 8 <= sizeof(GameState); i += 8) {
        uint64_t w;
        std::memcpy(&w, b + i, 8);
        h = mix(h, w);
    }
    for (; i < sizeof(GameState); ++i) h = mix(h, b[i]);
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

inline bool is_pick_event(uint8_t card) noexcept {
    return card == card_ids::FIVE_YEAR_PLAN || card == card_ids::TERRORISM || card == card_ids::GRAIN_SALES;
}

// The draws a step wrote to the record: its entries after the step's own first one (record_step writes the step,
// then the picks it staged), SELECT_CARD for a picking event. `from` is the record's count before the step.
struct Drawn {
    uint8_t n = 0;
    uint8_t event[8];
    uint8_t card[8];
};
inline Drawn drawn(const GameState& s, int from) noexcept {
    Drawn d;
    for (int i = from + 1; i < s.turn_record.count && d.n < 8; ++i) {
        const turn_record::Fields f = entry(s, i);
        if (f.decision_type == DecisionType::SELECT_CARD && is_pick_event(f.card)) {
            d.event[d.n] = f.card;
            d.card[d.n] = f.primary;
            ++d.n;
        }
    }
    return d;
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

// The pick index that takes candidate `idx` of `n`, as one 64-bit output whose higher part is random (the
// stream after the pick stays a random stream of the key, not a function of the index).
inline uint64_t output_for(uint64_t h, uint32_t n, uint32_t idx) noexcept {
    uint64_t block = h - h % n;
    if (block > ~uint64_t{0} - n) block -= n;
    return block + idx;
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
    const GameState pre = s;
    const uint64_t r0 = other_key(s, world_key, action);
    s.rng_state = r0;
    if (!apply(s)) return false;
    const uint64_t k = draws(r0, s.rng_state);
    if (k == 0) return true;
    const int from = pre.turn_record.count;
    const bool same_turn = s.turn == pre.turn;
    if (!same_turn) {   // the step dealt (a planned deal draws nothing) -- or ended the game
        stats().deal_misses.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    const Drawn d = !s.turn_record.overflow ? drawn(s, from) : Drawn{};
    if (d.n == 0 || pre.turn_record.overflow) {
        stats().stream_draws.fetch_add(1, std::memory_order_relaxed);
        return true;   // nothing recorded to key by card: the event-keyed stream's draws stand
    }
    // The first pick: its candidates read off the engine, index j taken by forcing the pick's output to j, until
    // the list comes round to its first card again (j mod n = 0).
    const uint8_t event = d.event[0];
    uint8_t cand[111];
    uint32_t n = 0;
    for (uint32_t j = 0; j <= 110; ++j) {
        GameState x = pre;
        x.rng_state = state_for_output(j);
        if (!apply(x)) break;
        const Drawn dx = drawn(x, from);
        if (dx.n == 0 || dx.event[0] != event) break;
        if (j > 0 && dx.card[0] == cand[0]) { n = j; break; }
        cand[j] = dx.card[0];
    }
    if (n < 2) {   // a list not read whole (or of one card, which draws nothing): the stream's draws stand
        stats().stream_draws.fetch_add(1, std::memory_order_relaxed);
        if (n == 0) stats().pick_misses.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    const uint32_t occ = pick_occurrence(pre, event);
    const uint64_t salt = 0;
    uint64_t pr[111];
    uint32_t best = 0, second = UINT32_MAX;
    for (uint32_t j = 0; j < n; ++j) pr[j] = pick_priority(world_key, event, pre.turn, occ, cand[j], salt);
    for (uint32_t j = 1; j < n; ++j) best = pr[j] < pr[best] ? j : best;
    for (uint32_t j = 0; j < n; ++j)
        if (j != best && (second == UINT32_MAX || pr[j] < pr[second])) second = j;
    const uint64_t h = mix(mix(world_key ^ kPickStream, (uint64_t{event} << 8) | pre.turn), occ);
    // A second card drawn by the same event in this step (Terrorism under the Iranian Hostage Crisis) is the next
    // by the same priority: searched for among the outputs that take the first, a draw the seed's tail decides.
    const bool two = d.n >= 2 && d.event[1] == event && k >= 2;
    uint64_t chosen = state_for_output(output_for(h, n, best));
    if (two) {
        bool found = false;
        for (uint32_t m = 0; m < 64 * n && !found; ++m) {
            const uint64_t r = state_for_output(output_for(mix(h, m), n, best));
            GameState x = pre;
            x.rng_state = r;
            if (!apply(x)) break;
            const Drawn dx = drawn(x, from);
            if (dx.n >= 2 && dx.card[0] == cand[best] && dx.card[1] == cand[second]) {
                chosen = r;
                found = true;
            }
        }
        if (!found) stats().pick_misses.fetch_add(1, std::memory_order_relaxed);
    }
    s = pre;
    s.rng_state = chosen;
    if (!apply(s)) return false;
    const Drawn ds = drawn(s, from);
    if (ds.n == 0 || ds.card[0] != cand[best]) stats().pick_misses.fetch_add(1, std::memory_order_relaxed);
    stats().picks.fetch_add(1, std::memory_order_relaxed);
    // More drawn than the keyed picks (the card taken fired an event that draws again): the tail's draws are the
    // stream's, still a function of the world key and the pick's event.
    const uint32_t keyed_draws = two ? 2u : 1u;
    if (draws(chosen, s.rng_state) > keyed_draws) stats().stream_draws.fetch_add(1, std::memory_order_relaxed);
    return true;
}

}  // namespace ev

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
