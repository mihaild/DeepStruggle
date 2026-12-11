"""The chance-outcome dedup reads a state's member bytes only (bindings/chance_outcomes.hpp, 2026-12-11).

It used to compare sizeof(GameState) bytes, whose last 24 are tail padding that assignment leaves as stack garbage:
two equal outcome states merged or not depending on what ran before, and the probabilities' float sums regrouped --
a 1-ulp difference between identical training launches. Here the same before-roll states go through `roll_outcomes`
and `roll_chain` in several orders, with other states' rolls run in between to dirty the stack, and every
probability, outcome count and outcome observation must come out bit for bit the same."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import ts_engine as ts

from ai.training.afterstate_critic import BEFORE_ROLL, walk_afterstates
from bindings.ts_env import TsVectorizedEnv

FEATURES = (int(ts.OBS_FEATURE_HEADLINE_REVEAL) | int(ts.OBS_FEATURE_UNCAPPED_DEFICIT)
            | int(ts.OBS_FEATURE_HONEST_CONTEXT) | int(ts.OBS_FEATURE_RELATIVE_EFFECTS))


def _before_roll_states(n: int, seed: int = 11, envs: int = 32) -> List[Tuple[Any, Any]]:
    """Before-roll moments of random play's decisions (each a state waiting on a die, and its side)."""
    env = TsVectorizedEnv(num_envs=envs, base_seed=seed)
    _, masks, _ = env.reset_all()
    r = env.runner
    rng = np.random.default_rng(seed)
    out: List[Tuple[Any, Any]] = []
    while len(out) < n:
        acts = np.array([rng.choice(np.flatnonzero(m)) for m in np.asarray(masks)])
        dp = np.asarray(r.get_decision_players())
        for e in np.flatnonzero(dp != 0):
            side = ts.Player.US if dp[e] == 1 else ts.Player.USSR
            for kind, st in walk_afterstates(r.get_state(int(e)), int(acts[e]), side, exact=True)[0]:
                if kind == BEFORE_ROLL:
                    out.append((st, side))
        _, masks, _, _, _ = env.step(acts)
    return out[:n]


def _probe(states: Sequence[Tuple[Any, Any]], order: Iterable[int]) -> Dict[int, Tuple[bytes, int, bytes]]:
    res: Dict[int, Tuple[bytes, int, bytes]] = {}
    for i in order:
        st, side = states[int(i)]
        obs, prob, _, _ = ts.roll_outcomes(st, side, FEATURES, True, True)
        res[int(i)] = (np.asarray(prob, np.float32).tobytes(), int(ts.roll_chain(st, True)[1]),
                       np.asarray(obs).tobytes())
    return res


def test_roll_outcomes_do_not_depend_on_what_ran_before() -> None:
    states = _before_roll_states(1500)
    assert len(states) == 1500
    base = _probe(states, range(len(states)))
    rng = np.random.default_rng(0)
    orders = [np.arange(len(states))[::-1]] + [rng.permutation(len(states)) for _ in range(3)]
    for order in orders:
        # Other states' rolls first, so the stack under each call holds another state's bytes.
        _probe(states, rng.permutation(len(states))[:200].tolist())
        cur = _probe(states, [int(i) for i in order])
        differ = [i for i in base if cur[i] != base[i]]
        assert not differ, f"{len(differ)} of {len(states)} states' outcomes changed with the call order"
