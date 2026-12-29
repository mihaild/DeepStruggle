#pragma once
// P65 (owner, 2026-12-14, "Level 1"): the turn record -- the current turn's PUBLIC engine micro-actions, in order,
// each with the raw local facts at the time (GameState::turn_record; the entry layout is TurnRecordEntry's).
//
// One writer: StateMachine::step, right after step_impl succeeds (`write_step`). Whatever applies an action --
// Engine::step / step_flat, auto-advance and the forced settles, the batch runner, the searches' copies, the
// page -- passes through it, so a forced or auto-advanced step is written exactly as a chosen one. Cleared at the
// top of StateMachine::start_turn. Nothing here is read by a rule: a game is the same with or without the record.
//
// What is written:
//   * every applied micro-action, as the engine applied it, who acted, and the card being resolved;
//   * the headline: nothing at the first choice, both cards at the second ("Both headlines selected"), the first
//     chooser's then the second's -- never a card before it is revealed;
//   * a die (ROLL_DIE): the realized dice in the forced-die form, so the entry replays its roll -- primary the
//     acting side's die, secondary the opponent's (a realignment's), except the Summit, whose forced form is the
//     US's die then the USSR's, and the Olympic Games, the sponsor's raw die then the opponent's; who = the roller;
//   * the three random picks a handler draws with no decision of its own, as the card choice they would be:
//     Five Year Plan's discard (who: the USSR), Terrorism's discard(s) (who: the side discarding), Grain Sales'
//     draw (who: the US) -- SELECT_CARD with the card, after the step's own entry;
//   * not the turn's cleanup (a "die" that rolls nothing and deals the next hands), nor a step that ends the turn
//     or the setup (the record is cleared within it), nor the Eagle/Bear Landed discard even when a held scoring
//     card ends the game there and the turn never advances.
// Facts: for an entry that points at a country -- a POINT_NODE on 0..83, or the die of a coup, a realignment or a
// war (roll_target), where the result is -- both sides' influence there just before and just after the step;
// DEFCON and VP after the step, for every entry.
#include <atomic>
#include <cstdint>
#include "game_state.hpp"
#include "micro_action.hpp"

namespace ts::turn_record {

constexpr uint8_t NO_COUNTRY = 127;
// The largest influence an entry stores (7 bits). The engine's own CountryState holds up to 255; the largest seen in
// 9,286 games is 42. A value at or past the cap is stored as the cap -- and engine/tests (ts_fuzz's invariant,
// tests/engine_logic/test_turn_record.py) fail if any influence ever reaches it, so the cap is never met silently.
constexpr uint8_t INFLUENCE_CAP = 127;

// How many entries were dropped by a full record, process-wide (a diagnostic; the state's own `overflow` flag is
// what the observation shows).
inline std::atomic<uint64_t> overflow_drops{0};

inline uint8_t who_code(Player p) noexcept {
    return p == Player::US ? 1 : (p == Player::USSR ? 2 : 0);
}

// An entry unpacked (TurnRecordEntry's layout, game_state.hpp).
struct Fields {
    DecisionType decision_type = DecisionType::NONE;
    Player who = Player::NONE;
    uint8_t flags = 0;          // 0x20 / 0x40 / 0x80, in place
    uint8_t primary = 0;
    uint8_t secondary = 0;      // 0..7
    uint8_t card = 0;           // 0..110
    uint8_t country = NO_COUNTRY;
    uint8_t us_before = 0, ussr_before = 0, us_after = 0, ussr_after = 0;   // 0..INFLUENCE_CAP
    uint8_t defcon = 0;
    int8_t vp = 0;
};

inline uint8_t capped(uint8_t v) noexcept { return v < INFLUENCE_CAP ? v : INFLUENCE_CAP; }

inline TurnRecordEntry encode(const Fields& f) noexcept {
    TurnRecordEntry e{};
    e.bytes[0] = static_cast<uint8_t>((static_cast<uint8_t>(f.decision_type) & 0x7) | (who_code(f.who) << 3) |
                                      (f.flags & 0xE0));
    const int vp = f.vp < -32 ? -32 : (f.vp > 31 ? 31 : f.vp);
    const uint64_t payload =
        static_cast<uint64_t>(f.primary) |
        (static_cast<uint64_t>(f.secondary < 7 ? f.secondary : 7) << 8) |
        (static_cast<uint64_t>(f.card & 0x7F) << 11) |
        (static_cast<uint64_t>(capped(f.us_before)) << 18) |
        (static_cast<uint64_t>(capped(f.ussr_before)) << 25) |
        (static_cast<uint64_t>(capped(f.us_after)) << 32) |
        (static_cast<uint64_t>(capped(f.ussr_after)) << 39) |
        (static_cast<uint64_t>(f.country & 0x7F) << 46) |
        (static_cast<uint64_t>(f.defcon & 0x7) << 53) |
        (static_cast<uint64_t>(static_cast<unsigned>(vp) & 0x3F) << 56);
    for (int k = 0; k < 8; ++k) e.bytes[1 + k] = static_cast<uint8_t>(payload >> (8 * k));
    return e;
}

inline Fields decode(const TurnRecordEntry& e) noexcept {
    uint64_t payload = 0;
    for (int k = 0; k < 8; ++k) payload |= static_cast<uint64_t>(e.bytes[1 + k]) << (8 * k);
    Fields f;
    f.decision_type = static_cast<DecisionType>(e.bytes[0] & 0x7);
    const uint8_t w = (e.bytes[0] >> 3) & 0x3;
    f.who = w == 1 ? Player::US : (w == 2 ? Player::USSR : Player::NONE);
    f.flags = static_cast<uint8_t>(e.bytes[0] & 0xE0);
    f.primary = static_cast<uint8_t>(payload & 0xFF);
    f.secondary = static_cast<uint8_t>((payload >> 8) & 0x7);
    f.card = static_cast<uint8_t>((payload >> 11) & 0x7F);
    f.us_before = static_cast<uint8_t>((payload >> 18) & 0x7F);
    f.ussr_before = static_cast<uint8_t>((payload >> 25) & 0x7F);
    f.us_after = static_cast<uint8_t>((payload >> 32) & 0x7F);
    f.ussr_after = static_cast<uint8_t>((payload >> 39) & 0x7F);
    f.country = static_cast<uint8_t>((payload >> 46) & 0x7F);
    f.defcon = static_cast<uint8_t>((payload >> 53) & 0x7);
    const int v = static_cast<int>((payload >> 56) & 0x3F);
    f.vp = static_cast<int8_t>(v >= 32 ? v - 64 : v);
    return f;
}

// An entry: `ma` as applied, `who`, the card being resolved, the country its facts are of (NO_COUNTRY: none) with
// both sides' influence there before the step (`us_before`, `ussr_before`) and in `post`, and DEFCON and VP of `post`.
inline TurnRecordEntry make(const MicroAction& ma, Player who, uint8_t card, uint8_t country, uint8_t us_before,
                            uint8_t ussr_before, const GameState& post) noexcept {
    Fields f;
    f.decision_type = ma.decision_type;
    f.who = who;
    f.flags = static_cast<uint8_t>(ma.flags & 0xE0);
    f.primary = ma.primary_id;
    f.secondary = ma.secondary_id;
    f.card = card;
    if (country < 84) {
        f.country = country;
        f.us_before = us_before;
        f.ussr_before = ussr_before;
        f.us_after = post.countries[country].us_influence;
        f.ussr_after = post.countries[country].ussr_influence;
    }
    f.defcon = post.defcon;
    f.vp = post.victory_points;
    return encode(f);
}

inline void clear(GameState& s) noexcept {
    s.turn_record.count = 0;
    s.turn_record.overflow = 0;
    s.turn_record.entries = {};
}

// Append, or -- the record full -- stop recording this turn: the flag is set and the drop counted, never a failure.
inline void append(GameState& s, const TurnRecordEntry& e) noexcept {
    TurnRecord& r = s.turn_record;
    if (r.overflow || r.count >= TurnRecord::CAPACITY) {
        r.overflow = 1;
        overflow_drops.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    r.entries[r.count++] = e;
}

// The random picks a handler draws within a step (Five Year Plan, Terrorism, Grain Sales), staged here and written
// by write_step after the step's own entry. Per thread: a step runs on one thread, and StateMachine::step empties
// it before every step, so a handler called outside a step (a test) leaves nothing behind that a step would write.
struct Draw {
    Player who;
    uint8_t resolving;
    uint8_t card;
};
struct Staged {
    static constexpr uint8_t MAX = 8;
    Draw draws[MAX];
    uint8_t n = 0;
};
inline thread_local Staged staged{};

inline void stage_draw(Player who, uint8_t resolving, uint8_t card) noexcept {
    if (staged.n < Staged::MAX) staged.draws[staged.n++] = Draw{who, resolving, card};
}

}  // namespace ts::turn_record
