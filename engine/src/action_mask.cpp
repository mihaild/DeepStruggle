#include "ts/action_mask.hpp"
#include "ts/invariant.hpp"
#include "ts/map_data.hpp"
#include "ts/card_data.hpp"
#include "ts/canonical.hpp"
#include "ts/card_handlers.hpp"
#include "ts/ops.hpp"
#include "ts/scoring.hpp"
#include "ts/space_race.hpp"
#include "ts/state_machine.hpp"
#include <cstring>

namespace ts {

namespace {

// An Ops coup's targets for p: can_coup, and a region-locked free coup (Junta, Tear Down This Wall) kept to its region.
// The mask's and ActionMask::coup_choice_targets' one statement of them.
void ops_coup_targets(const GameState& state, Player p, uint8_t* mask_out) noexcept {
    const auto& ctx = state.ctx();
    Operations::get_coup_target_mask(state, p, mask_out);
    if (free_action::region_locked(ctx.pending_op_card, ctx.event_granted_ops)) {
        for (uint8_t i = 0; i < 84; ++i) {
            const auto& c = MapData::get_country(i);
            if (ctx.pending_op_card == card_ids::JUNTA) {
                if (c.region != Region::CENTRAL_AMERICA && c.region != Region::SOUTH_AMERICA) mask_out[i] = 0;
            } else if (c.region != Region::EUROPE) {
                mask_out[i] = 0;
            }
        }
    }
}

// The action rounds `p` has left this turn, this one included (StateMachine::action_rounds_this_turn).
uint8_t action_rounds_left(const GameState& state, Player p) noexcept {
    const uint8_t cap = StateMachine::action_rounds_this_turn(state, p);
    return (state.action_round <= cap) ? static_cast<uint8_t>(cap - state.action_round + 1) : 0;
}

// Whether `p` holds scoring cards enough to need every action round left, this one included, to
// play them. Holding a scoring card past the turn's end loses the game outright, so then nothing
// that spends a round on anything else is offered: not the Missile Envy force, not a trap's
// discard, and not the China Card (owner's ruling, 2026-12-02).
bool scoring_cards_need_every_round(const GameState& state, Player p) noexcept {
    uint8_t held = 0;
    for (uint8_t i = 1; i <= 110; ++i) {
        if (in_hand_of(state.card_locations[i], p) && CardData::is_scoring_card(i)) held++;
    }
    return held > 0 && held >= action_rounds_left(state, p);
}

}  // namespace

void ActionMask::generate_mask(const GameState& state, uint8_t* mask_out, size_t* out_size) noexcept {
    if (!mask_out || !out_size) return;

    if (state.current_phase == Phase::GAME_OVER) {
        *out_size = 0;
        return;
    }

    const auto& ctx = state.ctx();

    // A decision needs somebody to make it. The one exception is a chance node -- a ROLL_DIE the
    // engine owns -- which is resolved by the caller draining it, not by choosing from this mask.
    // Substituting `phasing_player` here used to offer that player's moves at a node they do not
    // own; harmless while `step` refused them, and legality-inventing once `step` trusts the mask.
    if (ctx.decision_player == Player::NONE && ctx.decision_type != DecisionType::ROLL_DIE) {
        *out_size = 0;
        return;
    }
    Player p = (ctx.decision_player != Player::NONE) ? ctx.decision_player : state.phasing_player;

    switch (ctx.decision_type) {
        case DecisionType::NONE:
            // Not a decision, so nothing is legal. This used to emit a confirm/done.
            *out_size = 0;
            break;

        case DecisionType::SELECT_CARD: {
            *out_size = 112;
            std::memset(mask_out, 0, 112);

            // 0. Eagle/Bear Has Landed (Box 6) end-of-turn discard. A held card, never a scoring card: those
            // may not be held at all, and the held-card check comes after this discard, so offering
            // one let the player throw it away instead of losing for holding it (ENG-7). The engine's
            // own networks had learned to: 29 of 30 times in self-play of E8's top network.
            if (ctx.resolving_card == card_ids::EAGLE_BEAR_LANDED_DISCARD) {
                for (uint8_t i = 1; i <= 110; ++i) {
                    if (in_hand_of(state.card_locations[i], p) && !CardData::is_scoring_card(i)) {
                        mask_out[i] = 1;
                    }
                }
                mask_out[0] = 1; // Allow early stop / pass
                return;
            }

            // 1. If currently inside an active event's sub-decision:
            if (ctx.resolving_card != 0) {
                CardHandlers::get_event_action_mask(state, mask_out, out_size);
                bool any_legal = false;
                for (size_t i = 0; i < *out_size; ++i) {
                    if (mask_out[i]) { any_legal = true; break; }
                }
                if (!any_legal || ctx.allow_early_stop) {
                    mask_out[0] = 1;
                }
                return;
            }

            // 2. UN Intervention's companion selection used to be handled here, and was
            // unreachable: block 1 above returns whenever resolving_card is set, and the
            // companion decision always sets it. The rule existed twice and this was the copy
            // nobody could run -- see ENG-1, where the reachable copy in
            // CardHandlers::get_event_action_mask was offering the player's whole hand while
            // this one had the rule right.
            //
            // Confirmed dead before removal rather than argued: a report_anomaly probe in this
            // branch fired 0 times over 20,000 fuzz games (3.57M steps) and all 300 corpus games.

            // 3. Forced play (Missile Envy). Action rounds only: the card must be used "during
            // their next action round", so it does not force the headline. At turn 6's headline of
            // ts-replayer game 114 the USSR held Missile Envy from a turn 5 exchange and the
            // engine would let them headline nothing else. It does keep Missile Envy itself out
            // of that headline (block 5): owed for Operations, it may not be headlined as an Event.
            //
            // Held scoring outranks the force and DEFERS it: holding scoring cards past the end
            // of the turn loses the game outright, so the obligation that can lose it wins, and
            // the forced flags are left alone to bind on the next action round instead.
            //
            // Under a trap the mask is the same single card whenever Missile Envy is a legal
            // discard -- 2 Ops printed -- and discarding it is the whole action round and
            // satisfies both obligations at the first opportunity. The state machine's trap
            // branch clears the force when the discarded card is the forced one.
            //
            // Red Scare/Purge makes it 1 Op, which the trap will not take (traps judge effective
            // Ops, as below). Then the trap outranks the force and DEFERS it, as held scoring
            // does: the player discards another eligible card or, holding none, plays their
            // scoring cards and skips (block 4), and Missile Envy stays owed for the first round
            // it can be played -- once the player is out, Red Scare/Purge has ended, or
            // Containment / Brezhnev Doctrine lifts it back to 2 (owner's ruling, 2026-11-18).
            // Offered here instead, it was refused as a discard and fell through to an ordinary
            // play, and the trapped player couped with it.
            const bool trapped_now = state.current_phase == Phase::ACTION_ROUND &&
                ((p == Player::US && state.has_flag(effect_bits::QUAGMIRE_ACTIVE)) ||
                 (p == Player::USSR && state.has_flag(effect_bits::BEAR_TRAP_ACTIVE)));
            const bool envy_defers_to_trap = trapped_now &&
                Operations::get_effective_ops(state, card_ids::MISSILE_ENVY, p) < 2;
            if (state.current_phase == Phase::ACTION_ROUND &&
                state.forced_card_player == p &&
                !envy_defers_to_trap &&
                in_hand_of(state.card_locations[card_ids::MISSILE_ENVY], p)) {
                // The eighth action round is still theirs to leave, forced card or not (audit E-12).
                const bool ar8_optional = state.action_round == 8;
                if (scoring_cards_need_every_round(state, p)) {
                    for (uint8_t i = 1; i <= 110; ++i) {
                        if (in_hand_of(state.card_locations[i], p) && CardData::is_scoring_card(i)) {
                            mask_out[i] = 1;
                        }
                    }
                    if (ar8_optional) mask_out[0] = 1;
                    return;
                }
                mask_out[card_ids::THE_CHINA_CARD] = 0;   // the force blocks it too
                mask_out[card_ids::MISSILE_ENVY] = 1;
                if (ar8_optional) mask_out[0] = 1;
                return;
            }

            // 4. Quagmire / Bear Trap. Action rounds only: the trap constrains what a player
            // may *do on their turn*, and says nothing about the headline. Headlining any card
            // stays legal and its event resolves normally -- at turn 9's headline of
            // ts-replayer game 105 the USSR headlined Europe Scoring while trapped, which the
            // engine would not allow because a scoring card is not a 2 Ops card.
            bool trapped = state.current_phase == Phase::ACTION_ROUND &&
                           ((p == Player::US && state.has_flag(effect_bits::QUAGMIRE_ACTIVE)) ||
                            (p == Player::USSR && state.has_flag(effect_bits::BEAR_TRAP_ACTIVE)));

            if (trapped) {
                // Effective Ops, as the discard itself is judged -- the same reading Latin
                // American Debt Crisis takes of its own 3. Containment and Brezhnev Doctrine
                // each add one to their side's cards and Red Scare/Purge takes one away, and
                // a card is eligible for the trap on what it is worth now, not on what is
                // printed. At turn 6 AR1 of ts-replayer game 229 the USSR discards Panama
                // Canal Returned, 1 Op printed, which Brezhnev Doctrine makes 2.
                //
                // No target region, because a discard has none: the Asia bonuses that Vietnam
                // Revolts and the China Card carry are for operations conducted there.
                bool has_2ops = false;
                for (uint8_t i = 1; i <= 110; ++i) {
                    if (in_hand_of(state.card_locations[i], p) &&
                        Operations::get_effective_ops(state, i, p) >= 2) {
                        has_2ops = true;
                        mask_out[i] = 1;
                    }
                }
                // A scoring card may be played out of a trap on either of two counts: there
                // is nothing the trap will take, or the player holds as many scoring cards as
                // they have action rounds left to play them in. The second is what stops a
                // trap from costing a player the game by holding their scoring cards past the
                // turn's end, which is a loss outright. At turn 4 AR7 of ts-replayer game 63
                // the USSR has spent two rounds discarding to Bear Trap and plays Central
                // America Scoring on the last one; at turn 7 AR7 of game 237 the USSR lays
                // Quagmire and the US plays Africa Scoring on the very next round.
                if (!has_2ops || scoring_cards_need_every_round(state, p)) {
                    for (uint8_t i = 1; i <= 110; ++i) {
                        if (in_hand_of(state.card_locations[i], p) && CardData::is_scoring_card(i)) {
                            mask_out[i] = 1;
                        }
                    }
                }
                bool any = false;
                for (size_t i = 0; i < 112; ++i) if (mask_out[i]) { any = true; break; }
                if (!any) mask_out[0] = 1;
                // A trapped player may still leave an eighth action round (audit E-12, 2026-11-22).
                if (state.current_phase == Phase::ACTION_ROUND && state.action_round == 8) mask_out[0] = 1;
                return;
            }

            // 5. Standard Hand Selection
            //
            // A player who owes Missile Envy (it was played against them and they still hold it)
            // may not headline it: it is owed for Operations on their next action round, and a
            // headline would play it as an Event instead. US Missile Envy on turn N AR7 leaves the
            // USSR holding it through turn N+1's headline, so they headline something else and
            // play it on AR1 (owner, 2026-12-03).
            const bool owes_missile_envy = state.forced_card_player == p &&
                in_hand_of(state.card_locations[card_ids::MISSILE_ENVY], p);
            for (uint8_t i = 1; i <= 110; ++i) {
                if (i == card_ids::THE_CHINA_CARD) continue; // China card handled below
                if (state.current_phase == Phase::HEADLINE && i == card_ids::UN_INTERVENTION) continue;
                if (state.current_phase == Phase::HEADLINE && i == card_ids::MISSILE_ENVY && owes_missile_envy) continue;
                if (in_hand_of(state.card_locations[i], p)) {
                    mask_out[i] = 1;
                }
            }

            // A player holding cards must play one; passing is only for a player who has run
            // out. The China Card is the exception: it is not part of the hand a player is
            // required to spend, so holding it and nothing else is still a choice between
            // playing it and passing the action round.
            bool holds_a_card = false;
            for (size_t i = 1; i <= 110; ++i) if (mask_out[i]) { holds_a_card = true; break; }
            if (!holds_a_card) mask_out[0] = 1;

            // The eighth action round is the other exception. It is not part of the turn: it
            // is granted by North Sea Oil or a Space Station to the one player who earned it,
            // and it is theirs to take or to leave. At turn 9 AR8 of ts-replayer game 16 the
            // USSR has it and declines -- the log records "Turn 9, USSR AR8:" and no card.
            if (state.current_phase == Phase::ACTION_ROUND && state.action_round == 8) {
                mask_out[0] = 1;
            }

            // The China Card -- but not when the scoring cards held need every action round left:
            // played then, it strands one, and the player loses at the turn's end (owner, 2026-12-02).
            if (state.china_card_holder == p && state.china_card_playable && state.current_phase != Phase::HEADLINE &&
                !scoring_cards_need_every_round(state, p)) {
                mask_out[card_ids::THE_CHINA_CARD] = 1;
            }
            break;
        }

        case DecisionType::SELECT_PLAY_MODE: {
            // P17: the merged resolution node. Five options, not four -- see `Resolution`.
            //
            // Ops legality follows the engine's own mechanics rather than a uniform rule.
            // Placement and realignment are REPEATABLE actions with a stop, so choosing one with
            // nothing to do resolves to "stop immediately" and they are offered unconditionally.
            // A coup is a SINGLE action with no stop: once chosen it must happen, so it is gated
            // on a target existing. That is the one lookahead this node does.
            *out_size = static_cast<size_t>(Resolution::COUNT);
            std::memset(mask_out, 0, static_cast<size_t>(Resolution::COUNT));
            uint8_t card = ctx.pending_op_card;

            // Grain Sales drew UN Intervention during a headline. UN Intervention may not be
            // played in a headline, so handing the card back is the only legal answer and no
            // resolution is offered -- the decline is CONFIRM_DONE, added by the flat mask.
            //
            // This belongs HERE and not only in the flat builder. `step` validates against the
            // flat mask, so a rule written there alone is enforced but invisible to every caller
            // that builds an action from this one: the fuzzer did exactly that and had its
            // Operations play refused.
            if (ctx.resolving_card == card_ids::GRAIN_SALES &&
                state.current_phase == Phase::HEADLINE &&
                card == card_ids::UN_INTERVENTION) {
                return;
            }

            // Ops options, shared by every branch below that allows Ops play at all.
            auto set_ops_options = [&]() {
                mask_out[static_cast<size_t>(Resolution::OPS_INFLUENCE)] = 1;
                mask_out[static_cast<size_t>(Resolution::OPS_REALIGN)] = 1;
                uint8_t coup_mask[84];
                Operations::get_coup_target_mask(state, p, coup_mask);
                for (uint8_t i = 0; i < 84; ++i) {
                    if (coup_mask[i]) {
                        mask_out[static_cast<size_t>(Resolution::OPS_COUP)] = 1;
                        break;
                    }
                }
            };

            if (CardData::is_scoring_card(card)) {
                mask_out[static_cast<size_t>(Resolution::EVENT)] = 1;
                return;
            }

            // The China Card has no Event of its own, so Operations or the Space Race. Racing
            // with it is a poor play -- it is the best Ops card in the game and passes to the
            // opponent either way -- but it is a legal one, and at turn 10 AR4 of ts-replayer
            // game 247 the US does exactly that, to box 5.
            if (card == card_ids::THE_CHINA_CARD) {
                set_ops_options();
                if (SpaceRace::can_attempt_space(state, p, card)) {
                    mask_out[static_cast<size_t>(Resolution::SPACE)] = 1;
                }
                return;
            }

            // Forced play (Missile Envy recipient must play it for Operations). Three tests,
            // and each rules out a defect this branch used to have:
            //   ACTION_ROUND      -- the card says "on their next action round", so a headline is
            //                        unconstrained and its card is played as its Event as usual;
            //   MISSILE_ENVY held -- the obligation is live only while the card is still in hand,
            //                        so a stale forced_card_id restricts nothing;
            //   card == MISSILE_ENVY -- the restriction is on THAT card. `forced_card_id` only
            //                        ever holds MISSILE_ENVY, so the old disjunct
            //                        `forced_card_id == card || forced_card_id == MISSILE_ENVY`
            //                        was always true and read as "every card must go to Ops".
            // The last one is also what makes ordering irrelevant: a scoring card and the China
            // Card are never card 49, so their branches above can no longer be overtaken.
            if (state.current_phase == Phase::ACTION_ROUND &&
                state.forced_card_player == p &&
                card == card_ids::MISSILE_ENVY &&
                in_hand_of(state.card_locations[card_ids::MISSILE_ENVY], p)) {
                set_ops_options();
                return;
            }

            // Defectors cannot be played as an event by US during Action Round
            if (card == card_ids::DEFECTORS && p == Player::US && state.current_phase == Phase::ACTION_ROUND) {
                set_ops_options();
                if (SpaceRace::can_attempt_space(state, p, card)) {
                    mask_out[static_cast<size_t>(Resolution::SPACE)] = 1;
                }
                return;
            }

            // EVENT means "the event resolves now". For a friendly or neutral card that is the
            // whole play; for an OPPONENT's card it is event-first: the event fires, for its
            // owner, and the Ops choice is deferred. Either way it is offered only where
            // can_trigger_event allows it for the player it fires for (ENG-9) -- except to a seat
            // playing the pre-ENG-9 rule (no OPP_EVENT_GATED), where an opponent's card always
            // offered it and an unmet prerequisite fizzled into Ops.
            if (CardData::is_opponent_card(card, p)) {
                if (!seat_plays_rule(state, p, obs_features::OPP_EVENT_GATED) ||
                    CardHandlers::can_trigger_event(state, card, get_opponent(p))) {
                    mask_out[static_cast<size_t>(Resolution::EVENT)] = 1;
                }
            } else if (CardHandlers::can_trigger_event(state, card, p) &&
                       (!seat_plays_rule(state, p, obs_features::OWN_EVENT_GATED) ||
                        CardHandlers::event_has_effect(state, card, p))) {
                // A seat playing OWN_EVENT_GATED is not offered its own or a neutral card's Event
                // where nothing would happen: an unmet "If ..." (event_has_effect).
                mask_out[static_cast<size_t>(Resolution::EVENT)] = 1;
            }

            // Ops play: always legal for non-scoring cards. Which Ops MODES are legal is the
            // gating above -- coup needs a target, the other two do not.
            set_ops_options();

            // Space play: legal if prerequisites are met
            if (SpaceRace::can_attempt_space(state, p, card)) {
                mask_out[static_cast<size_t>(Resolution::SPACE)] = 1;
            }
            break;
        }

        case DecisionType::CHOOSE_TIMING_BRANCH: {
            // P17: retired. The merged resolution node carries the timing -- EVENT on an
            // opponent's card IS event-first, any OPS_* on one is ops-first -- so this node no
            // longer occurs. Emitting nothing means an unexpected arrival is refused loudly
            // instead of being handed a choice that no longer means anything.
            *out_size = 0;
            break;
        }

        case DecisionType::SELECT_OP_MODE: {
            *out_size = 3;
            std::memset(mask_out, 0, 3);
            uint8_t ops = ctx.pending_ops_value;
            uint8_t op_card = ctx.pending_op_card;

            // Junta and Tear Down This Wall grant free Ops usable only for a coup or a
            // realignment, and their bonus action is optional, so INFLUENCE stands for
            // declining it. That restriction belongs to the Ops the event granted, not to the
            // card: the player whose card it is still has their own Ops afterwards and may
            // place Influence with them. Keying it on the card alone left those Ops with
            // nothing but a decline on offer -- at turn 9 AR1 of ts-replayer game 146 the USSR
            // could not spend Tear Down This Wall's own three Ops at all.
            const bool free_action_bars_influence =
                ctx.event_granted_ops
                && (op_card == card_ids::JUNTA || op_card == card_ids::TEAR_DOWN_THIS_WALL);
            if (!free_action_bars_influence) {
                uint8_t inf_mask[84];
                Operations::get_influence_placement_mask(state, p, ops, inf_mask);
                for (uint8_t i = 0; i < 84; ++i) {
                    if (inf_mask[i]) {
                        mask_out[static_cast<size_t>(OpMode::INFLUENCE)] = 1;
                        break;
                    }
                }
            }
            // P17: when the free action bars Influence, INFLUENCE is simply NOT legal. It used to
            // be set here to stand for "decline the free action", which is what gave index 116
            // three meanings and cost three engine bugs (ts-replayer games 141, 146, 105). The
            // decline is the shared index, added by the flat layer below.

            // KAL-007 and Glasnost restrict the *free action their event grants*, not the card
            // itself: played for Ops, either allows a coup like any other card. Barring it
            // whenever the card was the Ops source conflated the two, and at turn 8 AR1 of
            // ts-replayer game 105 the US played Glasnost for its 4 Ops and couped Mexico --
            // which the engine could not do, so the Ops went into influence instead.
            const bool free_action_bars_coup =
                state.ctx().event_granted_ops
                && (op_card == card_ids::SOVIETS_SHOOT_DOWN_KAL_007 || op_card == card_ids::GLASNOST);
            if (!free_action_bars_coup) {
                uint8_t coup_mask[84];
                Operations::get_coup_target_mask(state, p, coup_mask);
                for (uint8_t i = 0; i < 84; ++i) {
                    if (coup_mask[i]) {
                        if (free_action::region_locked(op_card, ctx.event_granted_ops)) {
                            const auto& c = MapData::get_country(i);
                            if (op_card == card_ids::JUNTA) {
                                if (c.region != Region::CENTRAL_AMERICA && c.region != Region::SOUTH_AMERICA) continue;
                            } else if (c.region != Region::EUROPE) {
                                continue;
                            }
                        }
                        mask_out[static_cast<size_t>(OpMode::COUP)] = 1;
                        break;
                    }
                }
            }

            // Check if realign is possible
            uint8_t realign_mask[84];
            Operations::get_realign_target_mask(state, p, realign_mask);
            for (uint8_t i = 0; i < 84; ++i) {
                if (realign_mask[i]) {
                    if (free_action::region_locked(op_card, ctx.event_granted_ops)) {
                        const auto& c = MapData::get_country(i);
                        if (op_card == card_ids::JUNTA) {
                            if (c.region != Region::CENTRAL_AMERICA && c.region != Region::SOUTH_AMERICA) continue;
                        } else if (c.region != Region::EUROPE) {
                            continue;
                        }
                    }
                    mask_out[static_cast<size_t>(OpMode::REALIGN)] = 1;
                    break;
                }
            }
            // P17: no fallback here. This used to set INFLUENCE(0) to mean "skip", which is the
            // third meaning that index carried -- a real placement, "nothing is legal", and
            // "decline this event's free bonus". An all-zero mask here is answered by the flat
            // layer with the shared decline index, which means exactly one thing.
            break;
        }

        case DecisionType::POINT_NODE: {
            *out_size = 84;
            std::memset(mask_out, 0, 84);

            if (ctx.resolving_card != 0) {
                CardHandlers::get_event_action_mask(state, mask_out, out_size);
                *out_size = 84;
                return;
            }

            // Setup Phase placement
            if (state.current_phase == Phase::SETUP) {
                if (p == Player::USSR) {
                    for (uint8_t i = 0; i < 84; ++i) {
                        if (MapData::get_country(i).in_eastern_europe) mask_out[i] = 1;
                    }
                } else if (p == Player::US) {
                    if (ctx.pending_ops_value == 0) {
                        // Stage 0: 7 Western Europe placements
                        for (uint8_t i = 0; i < 84; ++i) {
                            if (MapData::get_country(i).in_western_europe) mask_out[i] = 1;
                        }
                    } else {
                        // Stage 1: 2 Bonus placements in countries with existing US presence
                        for (uint8_t i = 0; i < 84; ++i) {
                            if (state.countries[i].us_influence > 0) mask_out[i] = 1;
                        }
                    }
                }
                return;
            }

            // Standard Op Mode Node Selection
            if (ctx.op_mode == OpMode::COUP) {
                ops_coup_targets(state, p, mask_out);
            } else if (ctx.op_mode == OpMode::REALIGN) {
                Operations::get_realign_target_mask(state, p, mask_out);
                Operations::mask_region_budget(state, p, /*influence=*/false, mask_out);
                if (free_action::region_locked(ctx.pending_op_card, ctx.event_granted_ops)) {
                    for (uint8_t i = 0; i < 84; ++i) {
                        const auto& c = MapData::get_country(i);
                        if (ctx.pending_op_card == card_ids::JUNTA) {
                            if (c.region != Region::CENTRAL_AMERICA && c.region != Region::SOUTH_AMERICA) mask_out[i] = 0;
                        } else if (c.region != Region::EUROPE) {
                            mask_out[i] = 0;
                        }
                    }
                }
            } else {
                if (ctx.remaining_steps > 0) {
                    Operations::get_influence_placement_mask(state, p, ctx.remaining_steps, mask_out);
                    Operations::mask_region_budget(state, p, /*influence=*/true, mask_out);
                }
            }
            *out_size = 84;
            break;
        }

        case DecisionType::CHOOSE_BRANCH: {
            *out_size = 8;
            std::memset(mask_out, 0, 8);
            if (ctx.resolving_card != 0) {
                CardHandlers::get_event_action_mask(state, mask_out, out_size);
                bool any_legal = false;
                for (size_t i = 0; i < *out_size; ++i) {
                    if (mask_out[i]) { any_legal = true; break; }
                }
                if (!any_legal) {
                    mask_out[0] = 1;
                }
            }
            // No else. A CHOOSE_BRANCH outside an event frame offered branch 0 and branch 1, and
            // `StateMachine::step` has no case for it -- that type is handled only inside the
            // `resolving_card != 0` block -- so both were refused and the position could not
            // advance. Every setter of CHOOSE_BRANCH is in a card handler that also sets
            // `resolving_card`, so the branch was dead; 7,745 CHOOSE_BRANCH nodes sampled from
            // self-play were all inside an event frame.
            break;
        }

        case DecisionType::ROLL_DIE: {
            *out_size = 7;
            std::memset(mask_out, 0, 7);
            mask_out[0] = 1; // 0 = Auto-roll
            for (uint8_t r = 1; r <= 6; ++r) mask_out[r] = 1; // 1..6 = Forced roll
            break;
        }
    }
}


void ActionMask::generate_flat_mask_212(const GameState& state, uint8_t* mask_212) noexcept {
    if (!mask_212) return;
    std::memset(mask_212, 0, FLAT_ACTION_SPACE_SIZE);

    if (state.current_phase == Phase::GAME_OVER || state.victory_points >= 20 || state.victory_points <= -20) {
        return;
    }

    uint8_t temp_mask[128];
    size_t temp_size = 0;
    generate_mask(state, temp_mask, &temp_size);

    const auto& ctx = state.ctx();
    switch (ctx.decision_type) {
        case DecisionType::NONE:
            // Not a decision, so nothing is legal -- `step` has no case for it either.
            break;

        case DecisionType::SELECT_CARD:
            for (size_t i = 1; i <= 110 && i < temp_size; ++i) {
                if (temp_mask[i]) {
                    mask_212[i - 1] = 1;
                }
            }
            if (temp_mask[0]) {
                mask_212[flat_slots::CONFIRM_DONE] = 1; // Pass / early stop
            }
            break;

        case DecisionType::SELECT_PLAY_MODE:
            // P17: the merged resolution node, five slots [110..114].
            for (size_t i = 0; i < static_cast<size_t>(Resolution::COUNT) && i < temp_size; ++i) {
                if (temp_mask[i]) {
                    mask_212[flat_slots::RESOLUTION + i] = 1;
                }
            }
            // Grain Sales resolves the card it drew on this same node, and adds two actions
            // that exist nowhere else in the action space.
            if (ctx.resolving_card == card_ids::GRAIN_SALES) {
                const Player gp = ctx.decision_player;
                const uint8_t drawn = ctx.pending_op_card;
                // The headline case needs nothing here: generate_mask already returned no
                // resolutions, so only the decline below is offered and auto-advance settles it.
                if (state.current_phase != Phase::HEADLINE &&
                    in_hand_of(state.card_locations[card_ids::UN_INTERVENTION], gp) &&
                    CardData::is_opponent_card(drawn, gp) &&
                    !CardData::is_scoring_card(drawn)) {
                    // UN Intervention played ON the drawn card. This is the ONLY node in the
                    // game where a card slot is legal at a resolution decision: everywhere else
                    // UN Intervention is the card played and it NAMES a companion, but here the
                    // companion already exists and UN Intervention is named as its resolution.
                    // decode_flat_action routes the card range without consulting decision_type,
                    // so the encoding already carries it.
                    mask_212[card_ids::UN_INTERVENTION - 1] = 1;
                }
                // Handing the card back is always available -- it is the card's other half.
                mask_212[flat_slots::CONFIRM_DONE] = 1;
            }
            break;

        case DecisionType::CHOOSE_TIMING_BRANCH:
            // P17: unreachable. The merged node carries the timing choice -- EVENT on an
            // opponent's card IS event-first, and any OPS_* on one is ops-first. Kept as a case
            // so an unexpected arrival emits an empty mask and is refused loudly, rather than
            // falling through to something that looks legal.
            break;

        case DecisionType::SELECT_OP_MODE:
            // The deferred Ops choice after an event-first event. Reuses the resolution node's
            // three OPS_* slots [112..114]: the same question reached by another route, so the
            // head sees one concept rather than two.
            for (size_t i = 0; i < 3 && i < temp_size; ++i) {
                if (temp_mask[i]) {
                    mask_212[flat_slots::OP_MODE + i] = 1;
                }
            }
            // The decline, explicitly rather than borrowed. Two cases need it: nothing is
            // spendable at all, or the Ops came from an event whose bonus action is optional
            // (Junta, Tear Down This Wall -- `region_locked` is exactly that predicate).
            if ((!mask_212[flat_slots::OP_MODE] && !mask_212[flat_slots::OP_MODE + 1] && !mask_212[flat_slots::OP_MODE + 2]) ||
                free_action::region_locked(ctx.pending_op_card, ctx.event_granted_ops)) {
                mask_212[flat_slots::CONFIRM_DONE] = 1;
            }
            break;

        case DecisionType::POINT_NODE: {
            bool any_target = false;
            for (size_t i = 0; i < 84 && i < temp_size; ++i) {
                if (temp_mask[i]) {
                    mask_212[flat_slots::NODE + i] = 1;
                    any_target = true;
                }
            }
            // P43: a canonical run drops the countries below its floor -- unless that leaves no target
            // where free order has one, when the floor is released for this choice (ts/canonical.hpp).
            // CONFIRM_DONE below still follows free order: canonical order never ends a run free order
            // would continue.
            if (const uint32_t order = canonical::run_order(state); order != 0 && any_target) {
                const int floor = canonical::floor_rank(state);
                if (floor >= 0) {
                    bool kept = false;
                    for (uint8_t i = 0; i < 84; ++i) {
                        if (mask_212[flat_slots::NODE + i] && canonical::rank_in(state, order, i) >= floor) kept = true;
                    }
                    if (kept) {
                        for (uint8_t i = 0; i < 84; ++i) {
                            if (canonical::rank_in(state, order, i) < floor) mask_212[flat_slots::NODE + i] = 0;
                        }
                    }
                }
            }
            if (ctx.allow_early_stop) {
                mask_212[flat_slots::CONFIRM_DONE] = 1;
            } else if (!any_target && ctx.is_ops_influence_play()) {
                // Influence Ops must all be spent, and here the board has nowhere left to
                // spend them: the play ends with the rest unspent, which is correct.
                mask_212[flat_slots::CONFIRM_DONE] = 1;
            } else if (!any_target) {
                // A choice the board cannot supply a single legal target for. The mask would
                // otherwise be empty and the game would sit on this decision until something
                // else timed out, far from the cause, so the player is let out either way.
                //
                // Whether that is worth hearing about depends on the card. A few may
                // legitimately come up empty and fizzle quietly; for every other card this is
                // a defect, and the whole position is reported so it can be replayed rather
                // than guessed at. Keeping the list explicit is what keeps the report worth
                // reading.
                if (!may_fizzle::allowed(ctx.resolving_card)) {
                    report_anomaly("POINT_NODE with no legal target and no early stop", state);
                }
                mask_212[flat_slots::CONFIRM_DONE] = 1;
            }
            break;
        }

        case DecisionType::CHOOSE_BRANCH:
            // P17 section 4. Three cards name a concept the game already has rather than a
            // branch index, and get a head for it. The test a head must pass is that the
            // concept is first-class: DEFCON and Region are, "participate vs boycott" is not.
            if (ctx.resolving_card == card_ids::HOW_I_LEARNED_TO_STOP_WORRYING) {
                // "Set the DEFCON level to any level desired (1-5)."
                for (uint8_t v = 1; v <= flat_slots::DEFCON_COUNT; ++v) {
                    mask_212[flat_slots::DEFCON_VALUE + v - 1] = 1;
                }
                break;
            }
            if (ctx.resolving_card == card_ids::SUMMIT) {
                // "may degrade or improve the DEFCON level by 1" -- so leaving it alone is a
                // legal outcome, and the mask says which three values that allows. As a pair of
                // +1/-1 branches there was no way to express it at all.
                const int d = static_cast<int>(state.defcon);
                for (int v = d - 1; v <= d + 1; ++v) {
                    if (v >= 1 && v <= static_cast<int>(flat_slots::DEFCON_COUNT)) {
                        mask_212[flat_slots::DEFCON_VALUE + v - 1] = 1;
                    }
                }
                break;
            }
            if (ctx.resolving_card == card_ids::CHERNOBYL) {
                // "designate a single Region" -- every region is always available.
                for (uint8_t r = 0; r < flat_slots::REGION_COUNT; ++r) {
                    mask_212[flat_slots::REGION + r] = 1;
                }
                break;
            }
            for (size_t i = 0; i < 8 && i < temp_size; ++i) {
                if (temp_mask[i]) {
                    mask_212[flat_slots::BRANCH + i] = 1;
                }
            }
            if (ctx.allow_early_stop) {
                mask_212[flat_slots::CONFIRM_DONE] = 1;
            }
            break;

        case DecisionType::ROLL_DIE:
            // P17: its own index. A chance node with one legal action is not a decline, and
            // sharing 211 was the same aliasing being removed elsewhere -- cheaper only because
            // the decode already special-cased it. 211 now means exactly one thing.
            mask_212[flat_slots::ROLL_DIE] = 1;
            break;
    }

    // No blanket fallback. There used to be one here -- "ensure at least one action is legal" --
    // which set flat 211 whenever a case emitted nothing. It is what turned a missing ROLL_DIE
    // case into a die roll of 255 (`9f78026`), and it would silently re-add an action to exactly
    // the three cases above that deliberately emit none: NONE, a CHOOSE_BRANCH outside an event
    // frame, and a node with no decision player.
    //
    // An empty mask now means what it says. `StateMachine::step` validates against this mask, so
    // a position that offers nothing refuses everything -- loudly, at the point of the mistake,
    // rather than by inventing a move.
}

namespace {

bool is_op_choice(DecisionType t) noexcept {
    return t == DecisionType::SELECT_PLAY_MODE || t == DecisionType::SELECT_OP_MODE;
}

bool is_node_slot(uint16_t idx) noexcept {
    return idx >= flat_slots::NODE && idx < flat_slots::NODE + flat_slots::NODE_COUNT;
}

// What OPS_INFLUENCE leads to, which decides what the merged view can compose with it.
enum class AfterInfluence : uint8_t {
    PLACEMENT,  // the mover's first placement: compose NODE X and "place nothing" with it
    GAME_OVER,  // the commit itself ended the game (e.g. We Will Bury You's 3 VP falling due):
                // there is nothing to compose, so OPS_INFLUENCE is just the commit
    OTHER,      // anything else: no composition exists, and it is reported rather than guessed
};

bool is_game_over(const GameState& s) noexcept {
    return s.current_phase == Phase::GAME_OVER || s.victory_points >= 20 || s.victory_points <= -20;
}

AfterInfluence after_influence(const GameState& state, GameState& after) noexcept {
    after = state;  // trivially copyable: one memcpy
    const MicroAction commit =
        ActionMask::decode_flat_action_212(state, flat_slots::OPS_INFLUENCE);
    if (!StateMachine::step(after, commit)) return AfterInfluence::OTHER;
    if (is_game_over(after)) return AfterInfluence::GAME_OVER;
    if (after.ctx().decision_type == DecisionType::POINT_NODE &&
        after.ctx().decision_player == state.ctx().decision_player) {
        return AfterInfluence::PLACEMENT;
    }
    return AfterInfluence::OTHER;
}

} // namespace

void ActionMask::generate_flat_mask_merged(const GameState& state, uint8_t* mask) noexcept {
    generate_flat_mask_212(state, mask);
    if (!mask || !is_op_choice(state.ctx().decision_type) || !mask[flat_slots::OPS_INFLUENCE]) {
        return;
    }
    // OPS_INFLUENCE changes meaning in this view, so it is cleared and re-derived below.
    mask[flat_slots::OPS_INFLUENCE] = 0;

    GameState after;
    switch (after_influence(state, after)) {
        case AfterInfluence::PLACEMENT:
            break;
        case AfterInfluence::GAME_OVER:
            // The commit ends the game, so there is no placement to fold in and nothing to
            // choose between: the E4 option survives as itself, under its own index.
            mask[flat_slots::OPS_INFLUENCE] = 1;
            return;
        case AfterInfluence::OTHER:
            // E4 offers influence here and it leads neither to the mover's placement nor to the
            // end of the game. Not composed, not papered over: reported, and not offered.
            report_anomaly("P23: OPS_INFLUENCE leads neither to a placement nor to game over", state);
            return;
    }
    uint8_t post[FLAT_ACTION_SPACE_SIZE];
    generate_flat_mask_212(after, post);
    for (uint16_t i = flat_slots::NODE; i < flat_slots::NODE + flat_slots::NODE_COUNT; ++i) {
        if (post[i]) mask[i] = 1;
    }
    // "Influence, place nothing": legal exactly when stopping before the first point is.
    if (post[flat_slots::CONFIRM_DONE]) mask[flat_slots::OPS_INFLUENCE] = 1;
}

bool ActionMask::is_merged_influence_action(const GameState& state, uint16_t action_idx) noexcept {
    return is_op_choice(state.ctx().decision_type) &&
           (is_node_slot(action_idx) || action_idx == flat_slots::OPS_INFLUENCE);
}

int ActionMask::apply_macro_expansion(GameState& state, uint8_t country) noexcept {
    if (country >= flat_slots::NODE_COUNT || state.ctx().decision_type != DecisionType::POINT_NODE) return 0;
    const Player side = state.ctx().decision_player;
    // A macro is a run of placements: Influence (an Ops placement, or an Event's), not a removal, a
    // coup or a realignment, and inside one frame, one Event stage and one op mode -- it used to run on
    // through De-Stalinization's removal into its placement, and past a coup into the Cuban Missile
    // Crisis' cancellation (audit E-18, 2026-11-22).
    const DecisionContext start = state.ctx();
    const uint8_t depth = state.ctx_stack_depth;
    if (start.resolving_card == 0 && start.op_mode != OpMode::INFLUENCE) return 0;
    int placed = 0;
    // A country takes at most a stability's worth plus the opponent's influence; 64 bounds any
    // play by far, and only guards against a step that is accepted without ever ending.
    for (int guard = 0; guard < 64; ++guard) {
        const uint8_t before = state.countries[country].get_influence(side);
        const MicroAction point = decode_flat_action_212(state, flat_slots::NODE + country);
        GameState next = state;   // a step that is not a placement is not taken at all
        if (!StateMachine::step(next, point)) break;
        if (next.countries[country].get_influence(side) <= before) break;   // not a placement
        state = next;
        ++placed;
        if (is_game_over(state)) break;
        if (state.ctx_stack_depth != depth || state.ctx().decision_type != DecisionType::POINT_NODE ||
            state.ctx().decision_player != side || state.ctx().resolving_card != start.resolving_card ||
            state.ctx().event_stage != start.event_stage || state.ctx().op_mode != start.op_mode) break;
        if (Scoring::get_country_control(state, country) == side) break;
    }
    return placed;
}

void ActionMask::generate_flat_mask_macro(const GameState& state, uint8_t* mask) noexcept {
    generate_flat_mask_212(state, mask);
    if (!mask || state.ctx().decision_type != DecisionType::POINT_NODE) return;
    for (uint8_t c = 0; c < flat_slots::NODE_COUNT; ++c) {
        if (!mask[flat_slots::NODE + c]) continue;
        GameState copy = state;
        if (apply_macro_expansion(copy, c) >= 2) mask[flat_slots::MACRO_NODE + c] = 1;
    }
}

bool ActionMask::is_macro_action(uint16_t action_idx) noexcept {
    return action_idx >= flat_slots::MACRO_NODE && action_idx < flat_slots::MACRO_NODE + flat_slots::NODE_COUNT;
}

MicroAction ActionMask::decode_flat_action_212(const GameState& state, uint16_t action_idx) noexcept {
    const auto& ctx = state.ctx();

    // P17: ROLL_DIE has its own index now. primary_id carries the forced die value, so 0 means
    // "roll normally" (ops.cpp reads `forced_roll > 0`) and the 255 sentinel used for
    // confirm/done would have been read as a forced roll of 255.
    if (action_idx == flat_slots::ROLL_DIE) {
        return MicroAction{DecisionType::ROLL_DIE, 0, 0, 0};
    }

    if (action_idx == flat_slots::CONFIRM_DONE) {
        if (ctx.decision_type == DecisionType::SELECT_CARD) {
            // primary_id stays 0, which every card sub-decision already accepts as "decline",
            // but the flag has to be set too: without it is_confirm_done() reported false for
            // the one action that means exactly that, so a caller inspecting the decoded
            // action read a pass as a request to discard card 0.
            return MicroAction{DecisionType::SELECT_CARD, 0, 0, action_flags::CONFIRM_DONE};
        }
        return MicroAction{ctx.decision_type, 255, 0, action_flags::CONFIRM_DONE};
    }

    if (action_idx < flat_slots::RESOLUTION) {
        return MicroAction{DecisionType::SELECT_CARD, static_cast<uint8_t>(action_idx + 1), 0, 0};
    }
    // The merged resolution node. Its last three slots do double duty as the deferred Ops
    // choice, so the decision type decides which of the two this is -- the same slot means
    // "spend Ops on X" either way, which is why they share.
    if (action_idx < flat_slots::ROLL_DIE) {
        if (ctx.decision_type == DecisionType::SELECT_OP_MODE &&
            action_idx >= flat_slots::OP_MODE) {
            return MicroAction{DecisionType::SELECT_OP_MODE,
                               static_cast<uint8_t>(action_idx - flat_slots::OP_MODE), 0, 0};
        }
        return MicroAction{DecisionType::SELECT_PLAY_MODE,
                           static_cast<uint8_t>(action_idx - flat_slots::RESOLUTION), 0, 0};
    }
    if (action_idx < flat_slots::BRANCH) {
        return MicroAction{DecisionType::POINT_NODE,
                           static_cast<uint8_t>(action_idx - flat_slots::NODE), 0, 0};
    }
    if (action_idx < flat_slots::CONFIRM_DONE) {
        return MicroAction{DecisionType::CHOOSE_BRANCH,
                           static_cast<uint8_t>(action_idx - flat_slots::BRANCH), 0, 0};
    }
    if (action_idx >= flat_slots::DEFCON_VALUE && action_idx < flat_slots::REGION) {
        // "Set DEFCON to V", V in 1..5. Summit and How I Learned share the head; the mask
        // narrows it per card, which is what makes Summit's "unchanged" a positive choice
        // rather than a third branch.
        return MicroAction{DecisionType::CHOOSE_BRANCH,
                           static_cast<uint8_t>(action_idx - flat_slots::DEFCON_VALUE + 1),
                           0, action_flags::DEFCON_VALUE};
    }
    if (action_idx >= flat_slots::REGION && action_idx < flat_slots::BASE_SIZE) {
        return MicroAction{DecisionType::CHOOSE_BRANCH,
                           static_cast<uint8_t>(action_idx - flat_slots::REGION),
                           0, action_flags::REGION};
    }

    // Outside the flat space. Not a pass: a decision type of NONE is a decision no state
    // asks for, so StateMachine::step refuses it (encode_micro_action_212 maps it to -1).
    return MicroAction{DecisionType::NONE, 0, 0, 0};
}

int16_t ActionMask::encode_micro_action_212(const GameState& state, const MicroAction& action) noexcept {
    if (action.is_confirm_done() || action.primary_id == 255) {
        return flat_slots::CONFIRM_DONE;
    }

    switch (action.decision_type) {
        case DecisionType::SELECT_CARD:
            if (action.primary_id == 0) return flat_slots::CONFIRM_DONE;
            if (action.primary_id >= 1 && action.primary_id <= 110) {
                return static_cast<int16_t>(action.primary_id - 1);
            }
            return -1;

        case DecisionType::SELECT_PLAY_MODE:
            if (action.primary_id < static_cast<uint8_t>(Resolution::COUNT)) {
                return static_cast<int16_t>(flat_slots::RESOLUTION + action.primary_id);
            }
            return -1;

        case DecisionType::SELECT_OP_MODE:
            // Shares the resolution node's OPS_* slots.
            if (action.primary_id < flat_slots::OP_MODE_COUNT) {
                return static_cast<int16_t>(flat_slots::OP_MODE + action.primary_id);
            }
            return -1;

        case DecisionType::ROLL_DIE:
            return flat_slots::ROLL_DIE;

        case DecisionType::POINT_NODE:
            if (action.primary_id < flat_slots::NODE_COUNT) {
                return static_cast<int16_t>(flat_slots::NODE + action.primary_id);
            }
            return -1;

        case DecisionType::CHOOSE_BRANCH: {
            // Three heads land on CHOOSE_BRANCH and the RESOLVING CARD says which, not a flag on
            // the action. A flag cannot work here: a caller building a MicroAction from the
            // per-decision mask has only a decision type and an index, and no way to know a head
            // is involved -- the fuzzer did exactly that and had every Summit choice refused.
            // The card is already the thing that decided the head, so ask it.
            const uint8_t rc = state.ctx().resolving_card;
            if (rc == card_ids::SUMMIT || rc == card_ids::HOW_I_LEARNED_TO_STOP_WORRYING) {
                if (action.primary_id >= 1 && action.primary_id <= flat_slots::DEFCON_COUNT) {
                    return static_cast<int16_t>(flat_slots::DEFCON_VALUE + action.primary_id - 1);
                }
                return -1;
            }
            if (rc == card_ids::CHERNOBYL) {
                if (action.primary_id < flat_slots::REGION_COUNT) {
                    return static_cast<int16_t>(flat_slots::REGION + action.primary_id);
                }
                return -1;
            }
            if (action.primary_id < flat_slots::BRANCH_COUNT) {
                return static_cast<int16_t>(flat_slots::BRANCH + action.primary_id);
            }
            return -1;
        }

        // NONE, and CHOOSE_TIMING_BRANCH, which P17 retired (the merged resolution node carries
        // the timing): no slot encodes them.
        case DecisionType::NONE:
        default:
            return -1;
    }
}

bool ActionMask::coup_choice_targets(const GameState& state, uint8_t* out_84) noexcept {
    const auto& ctx = state.ctx();
    if (ctx.decision_type != DecisionType::POINT_NODE || ctx.decision_player == Player::NONE) return false;
    if (ctx.resolving_card == card_ids::CHE || ctx.resolving_card == card_ids::ORTEGA_ELECTED_IN_NICARAGUA) {
        // The Event's own coup: its targets are what generate_mask's POINT_NODE asks the card for.
        uint8_t buf[256] = {};
        size_t n = 84;
        CardHandlers::get_event_action_mask(state, buf, &n);
        std::memcpy(out_84, buf, 84);
        return true;
    }
    if (ctx.resolving_card != 0 || state.current_phase == Phase::SETUP || ctx.op_mode != OpMode::COUP) return false;
    ops_coup_targets(state, ctx.decision_player, out_84);
    return true;
}

} // namespace ts
