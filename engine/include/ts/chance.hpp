#pragma once
// The engine's random picks -- a card drawn from a hand or the deck by an event -- through one function, with a
// hook a harness can set for ONE step (owner, 2026-12-16: keyed chance's keyedev, bindings/keyed_chance.hpp).
//
// `pick` is what every pick site used to call, Prng::random_index(state.rng_state, cnt), and with no hook set it
// is exactly that. With a hook set it still draws -- rng_state advances exactly as it would have, so every later
// draw of the game is the one it would have been -- and then the hook names the index among the site's
// candidates. The hook sees the state read-only and the candidates in the order the site built them; it can
// choose a card and nothing else.
//
// The hook is thread-local state outside GameState, so it is only ever set by `ScopedPickHook`, a guard around
// one engine step on the calling thread: set on entry, cleared on every exit (it is a destructor). Nothing else
// sets it. The batch runner's step paths (and any other path that must play the plain engine) call
// `require_no_hook` on entry, which fails loudly if a hook is somehow set there. The deal is not a pick site:
// keyed chance drives it through the forced-deal slots (GameState::forced_deal_*).
#include <cstdint>

#include "ts/game_state.hpp"
#include "ts/invariant_failed.hpp"
#include "ts/prng.hpp"

namespace ts::chance {

// Where a pick is made. The values are stable (a harness keys by them).
enum class PickSite : uint8_t {
    FIVE_YEAR_PLAN = 1,      // the USSR's random discard (events/early_war.cpp)
    TERRORISM = 2,           // the opponent's random discard(s) (events/late_war.cpp)
    GRAIN_SALES = 3,         // the card drawn from the USSR hand (events/mid_war.cpp)
    OUR_MAN_IN_TEHRAN = 4,   // each of the five cards drawn from the deck (events/mid_war.cpp)
    ASK_NOT = 5,             // each replacement drawn from the deck (card_dispatcher.cpp)
};

// The hook: the index (< cnt) to take among `cands[0..cnt)` at `site`, the state as it stands at the pick. An
// index out of range is a broken hook and fails loudly.
struct PickHook {
    uint32_t (*choose)(const void* ctx, const GameState& state, PickSite site, const uint8_t* cands,
                       uint32_t cnt) noexcept;
    const void* ctx;
};

namespace detail {
inline thread_local const PickHook* hook = nullptr;
}  // namespace detail

inline bool hook_set() noexcept { return detail::hook != nullptr; }

// Fail loudly if a hook is set where the plain engine must play (`where` names the path).
inline void require_no_hook(const char* where) noexcept {
    if (detail::hook != nullptr) invariant_failed(where, 0);
}

// The pick at `site` among `cands[0..cnt)`: Prng::random_index(state.rng_state, cnt), the draw always made as
// before, the hook (when set) naming the index instead.
inline uint32_t pick(GameState& state, PickSite site, const uint8_t* cands, uint32_t cnt) noexcept {
    const uint32_t drawn = Prng::random_index(state.rng_state, cnt);
    const PickHook* h = detail::hook;
    if (h == nullptr || cnt <= 1) return drawn;
    const uint32_t chosen = h->choose(h->ctx, state, site, cands, cnt);
    if (chosen >= cnt) invariant_failed("chance hook chose an index out of range", static_cast<int>(chosen));
    return chosen;
}

// Sets the hook for its lifetime on this thread; refuses to nest (one step, one hook).
class ScopedPickHook {
public:
    explicit ScopedPickHook(const PickHook* h) noexcept {
        if (detail::hook != nullptr) invariant_failed("chance hook already set on this thread", 0);
        detail::hook = h;
    }
    ~ScopedPickHook() { detail::hook = nullptr; }
    ScopedPickHook(const ScopedPickHook&) = delete;
    ScopedPickHook& operator=(const ScopedPickHook&) = delete;
};

}  // namespace ts::chance
