"""A headlined Missile Envy's player who loses to DEFCON 1 is "DEFCON 1 (headline)", not their own decision.

Owner, 2026-12-08: Missile Envy can lose its player the game, and that is not counted as "own decision". The card takes
the opponent's highest-Ops card; an own or neutral one fires at once for the Missile Envy player (Duck and Cover, taken
by a US Missile Envy after the USSR's headline took DEFCON to 2, kills the US), an opponent's one gives its Ops. Kept
simple on purpose: a battleground coup at DEFCON 2 with those Ops is labelled the same way. Every other headline ending
and every action-round ending keeps its label (bindings/state_json.cpp, missile_envy_headline_loss).

Also the record of what the final state holds: the Event path ends with the headline machinery run on to stage 3 (it
clears headline_first_card / headline_second_card), the Ops path at the stage that was resolving; the loser's own
headline (headline_us_card / headline_ussr_card) is Missile Envy in both, which is what the label reads.
"""
from typing import List

import ts_engine as ts

from ai.eval.positions import PLAY_MODE_ACTION, PositionBuilder
from ai.rewards.reward_calculator import ENDING_FAMILY
from bindings.ts_env import _classify_ending, credits_defcon_blunder

MISSILE_ENVY = 49
WE_WILL_BURY_YOU = 50      # USSR, 4 Ops: DEFCON -1
DUCK_AND_COVER = 4         # US, 3 Ops: DEFCON -1
COMECON = 14               # USSR, 3 Ops
ROMANIAN_ABDICATION = 12   # USSR, 1 Op
CIA_CREATED = 26           # US, 1 Op
MEXICO = 64                # a Central American battleground: couping it at DEFCON 2 is legal and ends the game
OPS_MODE_COUP = 1          # OpMode.COUP


def _at_headline() -> ts.GameState:
    state = ts.GameState()
    ts.Engine.init_game(state, 12345)
    while state.current_phase == ts.Phase.SETUP:
        legal = [i for i, v in enumerate(ts.ActionMask.generate_flat_mask(state)) if v]
        ts.Engine.step_flat(state, legal[0])
    assert state.current_phase == ts.Phase.HEADLINE
    return state


def _set_hand(state: ts.GameState, player: ts.Player, cards: List[int]) -> None:
    for c in range(1, 111):
        if ts.in_hand_of(state.get_card_location(c), player):
            state.set_card_location(c, ts.CardLocation.DISCARD_PILE)
    for c in cards:
        state.set_card_location(c, ts.hand_of(player))


def _headline(us: List[int], ussr: List[int], defcon: int) -> ts.GameState:
    """Both sides headline the first card of their hand, at `defcon`."""
    state = _at_headline()
    _set_hand(state, ts.Player.US, us)
    _set_hand(state, ts.Player.USSR, ussr)
    state.defcon = defcon
    for _ in range(2):
        p = state.ctx().decision_player
        ts.Engine.step_flat(state, (us[0] if p == ts.Player.US else ussr[0]) - 1)
    return state


def _legal(state: ts.GameState) -> List[int]:
    return [i for i, v in enumerate(ts.ActionMask.generate_flat_mask(state)) if v]


def _finish(state: ts.GameState) -> None:
    """Roll whatever die is asked for; take the single legal action otherwise."""
    for _ in range(20):
        if state.current_phase == ts.Phase.GAME_OVER:
            return
        ctx = state.ctx()
        if ctx.decision_player == ts.Player.NONE and ctx.decision_type == ts.DecisionType.ROLL_DIE:
            ts.Engine.step(state, ts.MicroAction(ts.DecisionType.ROLL_DIE, 0, 0, 0))
            continue
        legal = _legal(state)
        assert len(legal) == 1, f"expected a forced step, got {len(legal)} at {ctx.decision_type}"
        ts.Engine.step_flat(state, legal[0])
    raise AssertionError("the game did not end")


def _labelled_headline(state: ts.GameState) -> None:
    """The label, and every consumer agreeing with it: its metric key, its reward family, no blunder credit."""
    assert ts.game_ending_reason(state) == "DEFCON 1 (headline)"
    assert _classify_ending(state, held_scoring=False) == "defcon1_headline"
    assert ENDING_FAMILY["DEFCON 1 (headline)"] == "defcon"
    assert not credits_defcon_blunder(state), "not the loser's own decision, so not its blunder either"


def _labelled_own(state: ts.GameState) -> None:
    assert ts.game_ending_reason(state) == "DEFCON 1 (own decision)"
    assert _classify_ending(state, held_scoring=False) == "defcon1_self"
    assert credits_defcon_blunder(state)


def _over_by_defcon(state: ts.GameState, loser: ts.Player) -> None:
    assert state.current_phase == ts.Phase.GAME_OVER
    assert int(state.defcon) == 1
    assert int(state.victory_points) == (-20 if loser == ts.Player.US else 20)
    assert not state.has_flag(ts.EffectBits.DEFCON_SUICIDE_PROVOKED)
    assert int(state.action_round) == 0


def test_the_taken_cards_own_event_firing_is_a_headline_ending() -> None:
    """(a) The USSR's We Will Bury You resolves first (4 Ops), DEFCON 3 -> 2; the US Missile Envy takes Duck and Cover,
    the USSR's highest card and a US one, so it fires for the US and takes DEFCON to 1."""
    state = _headline([MISSILE_ENVY, CIA_CREATED], [WE_WILL_BURY_YOU, DUCK_AND_COVER, ROMANIAN_ABDICATION], defcon=3)
    _over_by_defcon(state, ts.Player.US)
    # What the final state holds: the Event ended without a decision, so the headline machinery ran on to stage 3 and
    # cleared the two resolving cards; the loser's own headline still names Missile Envy.
    assert int(state.headline_stage) == 3
    assert int(state.headline_first_card) == 0 and int(state.headline_second_card) == 0
    assert int(state.headline_us_card) == MISSILE_ENVY and state.phasing_player == ts.Player.US
    assert int(state.ctx().resolving_card) == MISSILE_ENVY and int(state.ctx().pending_op_card) == 0
    _labelled_headline(state)


def test_a_coup_with_the_taken_cards_ops_is_a_headline_ending_too() -> None:
    """(b) Missile Envy takes Comecon, a USSR card, so the US gets its Ops; a coup in Mexico at DEFCON 2 ends the game.
    An informed choice, labelled with (a) all the same: the owner's rule is the simple one."""
    state = _at_headline()
    state.set_country(MEXICO, 0, 1)
    _set_hand(state, ts.Player.US, [MISSILE_ENVY, CIA_CREATED])
    _set_hand(state, ts.Player.USSR, [WE_WILL_BURY_YOU, COMECON, ROMANIAN_ABDICATION])
    state.defcon = 3
    for _ in range(2):
        p = state.ctx().decision_player
        ts.Engine.step_flat(state, (MISSILE_ENVY if p == ts.Player.US else WE_WILL_BURY_YOU) - 1)
    assert state.ctx().decision_type == ts.DecisionType.SELECT_OP_MODE
    assert int(state.ctx().pending_op_card) == COMECON
    coup_mode = [i for i in _legal(state)
                 if int(ts.ActionMask.decode_flat_action(state, i).primary_id) == OPS_MODE_COUP]
    assert len(coup_mode) == 1
    ts.Engine.step_flat(state, coup_mode[0])
    _finish(state)
    _over_by_defcon(state, ts.Player.US)
    # The Ops path stops where the coup ended the game: the second headline still resolving, Comecon's Ops pending.
    assert int(state.headline_stage) == 2 and int(state.headline_second_card) == MISSILE_ENVY
    assert int(state.ctx().pending_op_card) == COMECON
    _labelled_headline(state)


def test_a_first_resolving_ussr_missile_envy() -> None:
    """The USSR's Missile Envy (2 Ops) resolves before the US's 1-Op headline and takes We Will Bury You at DEFCON 2:
    the USSR loses in stage 1, and the US headline never resolves."""
    state = _headline([CIA_CREATED, WE_WILL_BURY_YOU, ROMANIAN_ABDICATION], [MISSILE_ENVY, COMECON], defcon=2)
    _over_by_defcon(state, ts.Player.USSR)
    assert int(state.headline_ussr_card) == MISSILE_ENVY and state.phasing_player == ts.Player.USSR
    _labelled_headline(state)


def test_another_headline_death_keeps_its_label() -> None:
    """The US headlines Duck and Cover itself after We Will Bury You took DEFCON to 2: still its own decision."""
    state = _headline([DUCK_AND_COVER, CIA_CREATED], [WE_WILL_BURY_YOU, COMECON], defcon=3)
    _over_by_defcon(state, ts.Player.US)
    assert int(state.headline_us_card) == DUCK_AND_COVER
    _labelled_own(state)


def test_the_opponents_missile_envy_does_not_relabel_a_loss() -> None:
    """A USSR Missile Envy resolving second cannot reach the US's loss in the first headline: the US headlines Duck and
    Cover at DEFCON 2 (3 Ops, first) and loses before the Missile Envy is played."""
    state = _headline([DUCK_AND_COVER, CIA_CREATED], [MISSILE_ENVY, COMECON], defcon=2)
    _over_by_defcon(state, ts.Player.US)
    assert int(state.headline_ussr_card) == MISSILE_ENVY
    _labelled_own(state)


def test_an_action_round_missile_envy_death_keeps_its_label() -> None:
    """Missile Envy played for its Event in an action round, taking Duck and Cover at DEFCON 2: own decision."""
    state = PositionBuilder(hand=[MISSILE_ENVY, CIA_CREATED], side=ts.Player.US, defcon=2, turn=5,
                            opponent_hand=[DUCK_AND_COVER, ROMANIAN_ABDICATION]).build()
    ts.Engine.step_flat(state, MISSILE_ENVY - 1)
    ts.Engine.step_flat(state, PLAY_MODE_ACTION["event"])
    assert state.current_phase == ts.Phase.GAME_OVER and int(state.defcon) == 1
    assert int(state.action_round) >= 1
    assert not state.has_flag(ts.EffectBits.DEFCON_SUICIDE_PROVOKED)
    _labelled_own(state)
