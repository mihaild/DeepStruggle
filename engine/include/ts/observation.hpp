#pragma once
#include <cstdint>
#include "types.hpp"
#include "game_state.hpp"

namespace ts {

class Observation {
public:
    // Extracts the observation from `perspective`'s point of view -- layout v2.3, and the only
    // layout there is.
    //
    // This used to be a chain: v2.3 was built on v2.1, which was built on the legacy extractor,
    // each stage copying the sections that were meant to be identical so they could not drift.
    // That was the right shape while three layouts had to agree. With one layout the chain is
    // just two intermediate buffers and a restride, so it is written out directly.
    static void extract(const GameState& state, Player perspective,
                        ObservationBufferV23* out_buf) noexcept;
};

void extract_observation(const GameState& state, Player perspective,
                         ObservationBufferV23* out_buf) noexcept;

// The base layout followed by the blocks `features` (obs_features bits) appends, written to `out`,
// which must hold OBS_SIZE_V23 + obs_features::extra_width(features) floats. Returns that width.
// Unknown bits are the caller's error and are rejected by the bindings before this is reached.
size_t extract_observation_features(const GameState& state, Player perspective, uint32_t features,
                                    float* out) noexcept;

// Global 86 (ctx_slots::ALLOW_EARLY_STOP) as the decider reads it: with `honest_context`
// (obs_features::HONEST_CONTEXT) whether the flat mask offers CONFIRM_DONE, else the base's value (the
// context's allow_early_stop, or 1 in any influence Ops play: the frame's own flag, public, and the same in
// every view). HONEST_CONTEXT's form can turn on the mover's hidden hand, so every other view reads 0 there
// unless obs_features::LEAKY_STOP is set (the view every engine before 2026-12-15 wrote: the decider's value
// in every view). One statement for the observation and for anything that counts where the two views part.
float allow_early_stop_slot(const GameState& state, bool honest_context) noexcept;

// Whether `perspective` reads HONEST_CONTEXT's global 86 as the decider does: it is ctx().decision_player
// (NONE, the observation's default, resolves to it), or nobody decides -- a chance node, where the slot is 0
// in every view.
bool reads_stop_slot(const GameState& state, Player perspective) noexcept;

} // namespace ts
