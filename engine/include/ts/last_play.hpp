#pragma once
// P59 (owner, 2026-11-29): each side's last completed card play, kept in the state for the LAST_PLAY observation
// block (obs_features::LAST_PLAY). A card play is one side's action round from its card choice to the round's end --
// every Event inside it and every answer the other side was asked for included -- or its own headline. The state
// machine opens a play at its card choice (`begin`), notes how the card is used (`note_use`) and writes the record
// when the play completes (`close`). Nothing here is read by a rule: a game is the same with or without it.
#include <cstdint>
#include "game_state.hpp"

namespace ts::last_play {

inline bool is_open(const GameState& s) noexcept { return s.open_play.owner != Player::NONE; }

// Whether the pending decision is a card choice that opens a card play: a headline choice, or the phasing side's card
// choice on the round's own frame with no play open. (A card chosen inside an Event -- a discard, Grain Sales' play,
// Missile Envy's gift -- is not one.) Read by P59's opponent heads to find each side's card plays in a rollout.
inline bool opens_card_play(const GameState& s) noexcept {
    const DecisionContext& c = s.ctx();
    if (c.decision_type != DecisionType::SELECT_CARD || c.resolving_card != 0 || s.ctx_stack_depth != 0) return false;
    if (s.current_phase == Phase::HEADLINE) return s.headline_stage == 0;
    if (s.current_phase == Phase::ACTION_ROUND) return c.decision_player == s.phasing_player && !is_open(s);
    return false;
}

// Open `owner`'s play of `card` on the board as it stands (the board at its card choice).
inline void begin(GameState& s, Player owner, uint8_t card, PlayUse use) noexcept {
    s.open_play.start = s.countries;
    s.open_play.owner = owner;
    s.open_play.card = card;
    s.open_play.use = use;
    s.open_play.turn = s.turn;
}

// How the open play uses its card, when `p` decides it for the play's own card on the round's own frame: a card a
// play makes another card play (Grain Sales' drawn card) or a nested Event's choice does not change it. Set once,
// except that an opponent's card played event first (PENDING_OPS) takes its Ops mode when the Ops begin.
inline void note_use(GameState& s, Player p, uint8_t card, PlayUse use) noexcept {
    OpenPlay& o = s.open_play;
    if (o.owner == Player::NONE || o.owner != p || o.card != card || s.ctx_stack_depth != 0) return;
    if (o.use == PlayUse::NONE || (o.use == PlayUse::PENDING_OPS && use != PlayUse::PENDING_OPS)) o.use = use;
}

// The open play is complete: its owner's record becomes the board's change since its card choice.
inline void close(GameState& s) noexcept {
    OpenPlay& o = s.open_play;
    if (o.owner == Player::NONE) return;
    const Player other = get_opponent(o.owner);
    LastPlayRecord& r = s.last_play[o.owner == Player::USSR ? 1 : 0];
    for (size_t i = 0; i < 84; ++i) {
        r.own_delta[i] = static_cast<int16_t>(static_cast<int>(s.countries[i].get_influence(o.owner)) -
                                              static_cast<int>(o.start[i].get_influence(o.owner)));
        r.other_delta[i] = static_cast<int16_t>(static_cast<int>(s.countries[i].get_influence(other)) -
                                                static_cast<int>(o.start[i].get_influence(other)));
    }
    r.card = o.card;
    // Event first on an opponent's card whose Ops never came (declined): the Event is all the play did.
    r.use = o.use == PlayUse::PENDING_OPS ? PlayUse::EVENT : o.use;
    r.turn = o.turn;
    r.reserved = 0;
    o.owner = Player::NONE;
    o.card = 0;
    o.use = PlayUse::NONE;
    o.turn = 0;
    o.start = {};
}

}  // namespace ts::last_play
