"""Roll outcomes and the turn record (2026-12-16): outcomes that differ only in GameState::turn_record are one outcome
for every reader that does not read the record (it holds each die's value, so keeping them apart split almost every
node and pushed a long compound chain past kMaxCompoundOutcomes -- the width run's crash); a TURN_RECORD reader keeps
them apart. The merged outcomes equal those of the same position with an empty record."""

from __future__ import annotations

import json
import random

import numpy as np
import ts_engine as ts

from bindings.ts_env import legal_mask
from tools.lib.game_step import drain_chance

TURN_RECORD = 1 << 17


def _chance_nodes(games: int, seed: int) -> list[ts.GameState]:
    rng = random.Random(seed)
    out: list[ts.GameState] = []
    for g in range(games):
        s = ts.GameState()
        ts.Engine.init_game(s, seed * 1000 + g)
        drain_chance(s)
        for _ in range(700):
            if ts.Engine.is_terminal(s):
                break
            acts = np.flatnonzero(legal_mask(s, False, 0))
            if len(acts) == 0:
                break
            c = s.clone()
            ts.Engine.try_step_flat(c, int(rng.choice(list(acts))), False)
            if len(ts.roll_outcomes(c, ts.Player.US, 0, True, True)[1]):
                out.append(c.clone())
            s = c
            drain_chance(s)
    return out


def _without_record(s: ts.GameState) -> ts.GameState:
    d = json.loads(s.to_save_json())
    d.pop("turn_record", None)
    return ts.state_from_save_json(json.dumps(d))


def test_outcomes_merge_across_the_record_unless_it_is_read() -> None:
    nodes = _chance_nodes(60, 11)
    assert len(nodes) > 500
    split = 0
    for c in nodes:
        obs0, p0, t0, r0 = ts.roll_outcomes(c, ts.Player.US, 0, True, True)
        _, p1, _, _ = ts.roll_outcomes(c, ts.Player.US, TURN_RECORD, True, True)
        assert abs(sum(p0) - 1.0) < 1e-5 and abs(sum(p1) - 1.0) < 1e-5
        assert len(p1) >= len(p0)
        split += len(p1) > len(p0)
        # Merged across the record = the same position with an empty record, outcome for outcome.
        obs2, p2, t2, r2 = ts.roll_outcomes(_without_record(c), ts.Player.US, 0, True, True)
        assert len(p2) == len(p0)
        assert np.allclose(np.asarray(p0), np.asarray(p2), atol=1e-6)
        assert t0 == t2 and np.allclose(np.asarray(r0), np.asarray(r2))
        assert np.array_equal(np.asarray(obs0), np.asarray(obs2))
    assert split > 0  # the record does split outcomes: the test exercises the merge
