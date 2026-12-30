"""The hand-knowledge probe: the truth it plays out from, how a guess is scored, and points a game."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pytest

import ts_engine as ts
from ai.eval import hand_knowledge_probe as hk
from ai.search.belief import Now, card_locations


def _position() -> ts.GameState:
    """A position after the deal: hands and a draw deck exist."""
    runner = ts.VectorizedBatchRunner(1, 5)
    for _ in range(40):
        masks = np.asarray(runner.get_action_masks())
        runner.step_flat_all([int(masks[0].argmax())], True)
    st = runner.get_state(0)
    assert Now.of(st, 1).hand > 0
    return st


def test_the_playouts_start_from_the_true_hands() -> None:
    st = _position()
    a, b = hk.true_start(st, 11), hk.true_start(st, 12)
    assert (card_locations(a) == card_locations(st)).all() and (card_locations(b) == card_locations(st)).all()
    assert int(a.rng_state) == 11 and int(b.rng_state) == 12


def test_a_perfect_guess_is_all_right_and_the_prior_gains_nothing() -> None:
    st = _position()
    for me in (1, 2):
        now = Now.of(st, me)
        unknown = int(ts.CardLocation.HAND_USSR_UNKNOWN if me == 1 else ts.CardLocation.HAND_US_UNKNOWN)
        truth = (now.locs == unknown).astype(float)
        prior = np.where(now.pool, now.hand / now.pool.sum(), 0.0)
        got = hk.hand_scores(now, {"belief": truth, "belief_choices": prior, "nothing": None}, now.locs)
        cards, base, loss, right, guessed, unseen = got["belief"]
        assert cards == now.pool.sum() and unseen == now.hand == guessed and loss < 0.02 < base
        assert right == pytest.approx(now.hand ** 2 / now.pool.sum())
        assert got["belief_choices"][2] == pytest.approx(base) and got["belief_choices"][4] == pytest.approx(right)
        assert "nothing" not in got


def test_points_a_game_count_the_positions_where_the_pick_did_not_change() -> None:
    rows: List[Dict[str, Any]] = [{"game": "1/0", "gain": {"oracle": [0.02, 0.0]}}, {"game": "1/0"},
                                  {"game": "1/1"}, {"game": "1/1", "gain": {"oracle": [0.0, 0.0]}}]
    gain, se = hk.per_game(rows, "oracle", decisions=400.0)
    assert gain == pytest.approx(0.5 * 200)      # 2 points at one position in four, 200 decisions a side
    assert se > 0
