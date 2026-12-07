"""Python's named observation slots read what the engine writes there.

The engine writes most global slots as literal indices (engine/src/observation.cpp), so modules that read
one keep its number. The block offsets now come from the bindings (ts.OBS_GLOBAL_OFFSET, ...); the slots
themselves are pinned here against observations of a real position, so a moved slot fails a test instead
of silently feeding a rule or a reward the wrong float.
"""

from __future__ import annotations

import numpy as np

import ts_engine as ts
from ai.models.ladder_net import ACTIVE_CARD_SLOT, I_AM_US_GLOBAL, MY_HAND_SLOT
from ai.rewards import take_reward
from tools.lib import learner_rules


def _mid_game() -> ts.GameState:
    """An action-round decision in turn 2, reached by always taking the first legal action."""
    st = ts.GameState()
    ts.Engine.init_game(st, 5)
    for _ in range(2000):
        if int(st.turn) >= 2 and st.ctx().decision_player != ts.Player.NONE \
                and st.current_phase == ts.Phase.ACTION_ROUND:
            return st
        if st.ctx().decision_player == ts.Player.NONE:
            ts.Engine.step(st, ts.MicroAction(ts.DecisionType.ROLL_DIE, 0, 0, 0))
            continue
        legal = np.flatnonzero(np.asarray(ts.get_flat_action_mask(st, False)))
        ts.Engine.step_flat(st, int(legal[0]))
    raise AssertionError("no turn-2 action round reached")


def test_the_layout_blocks_add_up() -> None:
    assert ts.OBS_GLOBAL_OFFSET == 84 * ts.OBS_BOARD_FEATURES + 110 * ts.OBS_CARD_FEATURES
    assert ts.OBS_SIZE == ts.OBS_GLOBAL_OFFSET + 100
    assert learner_rules._GLOBAL == take_reward.GLOBAL_OFFSET == ts.OBS_GLOBAL_OFFSET


def test_the_named_global_slots_hold_what_they_are_named() -> None:
    st = _mid_game()
    for me in (ts.Player.US, ts.Player.USSR):
        obs = np.asarray(ts.extract_observation(st, me))
        assert obs[learner_rules._G_TURN] == np.float32(int(st.turn) / 10.0)
        assert obs[learner_rules._G_AR] == np.float32(int(st.action_round) / 8.0)
        assert obs[learner_rules._G_PHASING] == (1.0 if st.phasing_player == me else -1.0)
        assert obs[learner_rules._G_PHASE] == np.float32(int(st.current_phase) / 6.0)
        dt = learner_rules._G_DECISION_TYPE
        assert obs[dt + int(st.ctx().decision_type)] == 1.0
        assert obs[ts.OBS_GLOBAL_OFFSET + I_AM_US_GLOBAL] == (1.0 if me == ts.Player.US else 0.0)


def test_the_named_board_and_card_slots_hold_what_they_are_named() -> None:
    st = _mid_game()
    me = st.ctx().decision_player
    opp = ts.Player.USSR if me == ts.Player.US else ts.Player.US
    obs = np.asarray(ts.extract_observation(st, me))
    w = ts.OBS_BOARD_FEATURES
    for c in range(84):
        ctrl = ts.Scoring.get_country_control(st, c)
        for slot in (learner_rules._SLOT_MY_CONTROL, take_reward.SLOT_MY_CONTROL):
            assert obs[c * w + slot] == (1.0 if ctrl == me else 0.0)
        for slot in (learner_rules._SLOT_OPP_CONTROL, take_reward.SLOT_OPP_CONTROL):
            assert obs[c * w + slot] == (1.0 if ctrl == opp else 0.0)
    cards = obs[84 * w: ts.OBS_GLOBAL_OFFSET].reshape(110, ts.OBS_CARD_FEATURES)
    held = {i + 1 for i in range(110) if cards[i, MY_HAND_SLOT] == 1.0}
    mine = ((ts.CardLocation.HAND_US_UNKNOWN, ts.CardLocation.HAND_US_KNOWN) if me == ts.Player.US
            else (ts.CardLocation.HAND_USSR_UNKNOWN, ts.CardLocation.HAND_USSR_KNOWN))
    hand = {c for c in range(1, 111) if st.get_card_location(c) in mine}
    china = int(ts.CardData.get_card_by_name("The China Card"))
    assert hand and hand <= held and held - hand <= {china}
    assert ACTIVE_CARD_SLOT == ts.OBS_CARD_ACTIVE
