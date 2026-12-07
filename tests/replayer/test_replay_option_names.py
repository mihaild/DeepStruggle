"""A conversion mismatch names the choices on offer from the engine's own enums.

The play-mode names were a hand-kept table in the retired PlayMode numbering, indexed by the flat
slot minus 110: a Space Race attempt printed as "ops", an influence play as "space race", a coup as
"pass" and a realignment as "play mode 114" -- in exactly the text read when a mismatch is debugged.
"""

from __future__ import annotations

import numpy as np

import ts_engine as ts
from tools.lib.ts_replayer_convert import _name_options


def _at_play_mode() -> ts.GameState:
    """A position at an action-round SELECT_PLAY_MODE, reached by always taking the first legal action."""
    st = ts.GameState()
    ts.Engine.init_game(st, 11)
    for _ in range(400):
        if st.ctx().decision_type == ts.DecisionType.SELECT_PLAY_MODE:
            return st
        if st.ctx().decision_player == ts.Player.NONE:
            ts.Engine.step(st, ts.MicroAction(ts.DecisionType.ROLL_DIE, 0, 0, 0))
            continue
        legal = np.flatnonzero(np.asarray(ts.get_flat_action_mask(st, False)))
        ts.Engine.step_flat(st, int(legal[0]))
    raise AssertionError("no SELECT_PLAY_MODE reached")


def test_every_play_mode_is_named_by_what_it_resolves_to() -> None:
    st = _at_play_mode()
    legal = np.flatnonzero(np.asarray(ts.get_flat_action_mask(st, False)))
    names = _name_options(st, ts.DecisionType.SELECT_PLAY_MODE, legal)
    want = {ts.Resolution.EVENT: "event", ts.Resolution.SPACE: "space",
            ts.Resolution.OPS_INFLUENCE: "ops for influence", ts.Resolution.OPS_COUP: "ops for coup",
            ts.Resolution.OPS_REALIGN: "ops for realign"}
    assert len(names) == len(legal) > 1
    for a, name in zip(legal, names):
        primary = ts.Resolution(int(ts.ActionMask.decode_flat_action(st, int(a)).primary_id))
        assert name == want[primary], (int(a), name)
