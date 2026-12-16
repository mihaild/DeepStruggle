"""What the trainer stores from the engine, pinned exactly, so a change to it has to be deliberate.

The trainer's rollout keeps, besides the decision rows, the afterstate moments (P56), each before-roll row's chance
outcomes -- their observations, probabilities, finished-game flags and results -- and the pre-deal rows (P33), all built
by the batch runner (bindings/ts_bindings.cpp, bindings/chance_outcomes.hpp). A change to GameState's bytes can move them
without touching a rule or an observation: P65's turn record kept each die's value, so the chance-outcome dedup (which
compared the member bytes) stopped merging the faces of a roll -- ~90% of nodes split, up to 110 distinct states in 131k
self-play decisions against 12 merged, and a long compound chain under network play passed kMaxCompoundOutcomes and
stopped the width run at ~4,074M (fixed in b70d6c5). The stored rows did not move then (roll_outcomes merges again by
observation; the trainer-level check of 2026-12-16 found 1 probability in 26,347 nodes 1 ulp apart, absorbed before the
advantages), but nothing would have said so.

This test plays a seeded random policy through the runner with the trainer's own capture (AfterstateCapture with roll
faces and every decider, the exact walk of --afterstate-advantage; the pre-deal capture) in the default feature set of new
runs, and compares against a golden file:

* the hash of every stored array, step by step (rows, kinds, sides, envs, outcome observations / probabilities / flags /
  results / owners, pre-deal rows) -- the bytes a trainer iteration would store from this game stream;
* per before-roll node, the number of outcome rows stored and the number of distinct outcome states the enumeration met
  (`ts.roll_chain`), as histograms. The second is what P65 moved (and what crashed the run): it is pinned too, and
  bounded by kMaxCompoundOutcomes (`_MAX_OUTCOMES`; no legal chain comes near it once merged) whatever the golden says.

The policy draws from numpy, not a network, so the file holds on any machine the observation golden holds on
(tests/engine_logic/test_observation_golden.py) -- a full trainer iteration's hashes depend on torch's CPU kernels and
thread count, so they are compared build against build on one machine instead (the trainer-level check above).

Regenerate deliberately, never to make a red test green -- after a change that is MEANT to move what the trainer stores,
and say in the commit why it moved:

    PYTHONPATH=.:build/release .venv/bin/python tests/training/test_trainer_identity.py
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from collections import Counter
from typing import Any, Dict, List

import numpy as np
import torch

import ts_engine as ts
from ai.rewards.reward_calculator import ZeroSumTerminalReward
from ai.training.afterstate_critic import AfterstateCapture, AfterstateRows
from ai.training.generic_trainer import DEFAULT_OBS_FEATURES, obs_feature_bits
from bindings.ts_env import TsVectorizedEnv

GOLDEN = pathlib.Path(__file__).resolve().parent / "trainer_identity.golden.json"

_SEED = 20261216
_ENVS = 16
_STEPS = 400
#: The cap on distinct outcome states per compound chance node (chance_outcomes.hpp's kMaxCompoundOutcomes, 512).
#: Merged across the turn record, a die has at most 11 (a realignment), 6 (a coup), 3 (the Summit) or 2 (the Olympic
#: Games, a war, a trap escape, a space attempt) outcomes. A chain is at most the two headlines' dice and then both sides'
#: forced trap escapes (a trapped player with one eligible discard), or an action round's coup / realignment, its owed
#: war and the opponent's forced trap escape; a realignment or coup only opens one (it follows a choice), and a Summit
#: winner's DEFCON choice ends it. So a legal chain stays below 11 x 11 x 2 x 2 = 484 however the headlines combine (a
#: headline realignment -> a war headline -> both trap escapes, 11 x 2 x 2 x 2 = 88, is the largest built from rolls
#: seen in play; the most measured, 2026-12-16, is 33 in 14M decisions of network play). Before the merge the record
#: made every face its own state: 11 x 6 x 6 = 396 measured, 11 x 6 x 6 x 6 = 2,376 possible -- the width run's crash.
_MAX_OUTCOMES = int(ts.MAX_COMPOUND_OUTCOMES)


class _Digests:
    """One digest per step (where a change first shows) and one per kind of array over the whole walk (what moved)."""

    def __init__(self) -> None:
        self.step: Dict[str, Any] = {}
        self.kind: Dict[str, Any] = {}

    def put(self, t: int, kind: str, x: Any) -> None:
        a = np.ascontiguousarray(x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x))
        b = f"{kind}{a.dtype}{list(a.shape)}".encode() + a.tobytes()
        self.step.setdefault(str(t), hashlib.sha256()).update(b)
        self.kind.setdefault(kind, hashlib.sha256()).update(f"{t}".encode() + b)

    def out(self) -> Dict[str, Dict[str, str]]:
        return {"per_step": {k: v.hexdigest()[:16] for k, v in self.step.items()},
                "per_kind": {k: v.hexdigest()[:16] for k, v in sorted(self.kind.items())}}


def _rolls_a_die(s: Any) -> bool:
    c = s.ctx()
    return (int(c.decision_player) == int(ts.Player.NONE) and c.decision_type == ts.DecisionType.ROLL_DIE
            and int(c.pending_roll_type) not in (int(ts.RollType.NONE), int(ts.RollType.TURN_CLEANUP))
            and not ts.Engine.is_terminal(s))


def _at_chance(s: Any) -> bool:
    c = s.ctx()
    return int(c.decision_player) == int(ts.Player.NONE) and c.decision_type == ts.DecisionType.ROLL_DIE


def _distinct_states(state: Any, action: int) -> List[int]:
    """The runner's exact walk (walk_afterstates_exact) after `action`, on a copy: per compound chance node met, its
    distinct outcome states before the merge by observation (ts.roll_chain)."""
    s = state.clone()
    ts.Engine.step_flat(s, action, False)
    out: List[int] = []
    if _rolls_a_die(s):
        out.append(int(ts.roll_chain(s, True)[1]))
    chained = False
    for k in range(64):
        if ts.Engine.is_terminal(s):
            break
        if _at_chance(s):
            die = _rolls_a_die(s)
            if die and not chained and k > 0:
                out.append(int(ts.roll_chain(s, True)[1]))
            if ts.Engine.auto_advance_step(s, 1) == 0:
                break
            chained = die and ts.die_ahead(s, True) is not None
            continue
        if ts.Engine.auto_advance_step(s, 1) == 0:
            break
    return out


def _play() -> Dict[str, Any]:
    feats = obs_feature_bits(DEFAULT_OBS_FEATURES)
    env = TsVectorizedEnv(num_envs=_ENVS, base_seed=_SEED, game_seed=_SEED, reward_calculator=ZeroSumTerminalReward())
    env.set_obs_features(feats, feats)
    env.set_capture_predeal(True)
    _obs, masks, _info = env.reset_all()
    cap = AfterstateCapture(1.0, feats, int(env.observation_size), forced=bool(env._auto_advance), seed=_SEED,
                            roll_faces=True, every_decider=True)
    rng = np.random.default_rng(_SEED)
    dig = _Digests()
    rows_hist: Counter[int] = Counter()
    states_hist: Counter[int] = Counter()
    for t in range(_STEPS):
        masks = np.asarray(masks)
        actions = np.array([int(rng.choice(np.flatnonzero(m))) for m in masks], dtype=np.int64)
        for i in range(_ENVS):
            st = env.runner.get_state(i)
            if int(st.ctx().decision_player) != int(ts.Player.NONE) and not ts.Engine.is_terminal(st):
                states_hist.update(_distinct_states(st, int(actions[i])))
        deciders = np.asarray(env.runner.get_decision_players(), dtype=np.int8)
        cap.before(env.runner, np.ones(_ENVS, dtype=bool), deciders)
        obs, masks, rewards, dones, _info = env.step(actions)
        for kind, x in (("obs", obs), ("masks", masks), ("rewards", rewards), ("dones", dones)):
            dig.put(t, kind, x)
        rows: AfterstateRows | None = cap.after(env.runner, t, dones, torch.device("cpu"))
        if rows is not None:
            for k, v in sorted(vars(rows).items()):
                if isinstance(v, (torch.Tensor, np.ndarray)):
                    dig.put(t, f"as.{k}", v)
            if rows.face_row is not None and len(rows.face_row):
                per = np.bincount(np.asarray(rows.face_row))
                rows_hist.update(int(n) for n in per if n > 0)
        flags, us, ussr = env.runner.get_predeal()
        parked = np.flatnonzero(np.asarray(flags))
        if parked.size:
            dig.put(t, "pd.envs", parked)
            dig.put(t, "pd.us", np.asarray(us)[parked])
            dig.put(t, "pd.ussr", np.asarray(ussr)[parked])
    return {**dig.out(),
            "rows_per_node": {str(k): v for k, v in sorted(rows_hist.items())},
            "states_per_node": {str(k): v for k, v in sorted(states_hist.items())}}


def test_the_trainers_stored_rows_are_the_golden_ones() -> None:
    got = _play()
    rows = {int(k): v for k, v in got["rows_per_node"].items()}
    states = {int(k): v for k, v in got["states_per_node"].items()}
    # The walk on a copy met every node the runner stored outcomes for, and never fewer states than stored rows.
    assert sum(rows.values()) == sum(states.values()) > 0
    assert max(rows) <= max(states) <= _MAX_OUTCOMES, (
        "a chance node has more distinct outcome states than kMaxCompoundOutcomes: bytes the rules never read split its "
        f"outcomes (the P65 turn record did; chance_outcomes.hpp); states per node {states}")
    want = json.loads(GOLDEN.read_text())
    assert got["states_per_node"] == want["states_per_node"], (
        f"distinct outcome states per chance node moved: {want['states_per_node']} -> {got['states_per_node']}")
    assert got["rows_per_node"] == want["rows_per_node"], (
        f"outcome rows per chance node moved: {want['rows_per_node']} -> {got['rows_per_node']}")
    kinds = [k for k in sorted(set(got["per_kind"]) | set(want["per_kind"]))
             if got["per_kind"].get(k) != want["per_kind"].get(k)]
    steps = [int(t) for t in sorted(set(got["per_step"]) | set(want["per_step"]), key=int)
             if got["per_step"].get(t) != want["per_step"].get(t)]
    assert not kinds and not steps, (
        f"the stored arrays moved: kinds {kinds}; {len(steps)} steps, the first {steps[:8]}")


if __name__ == "__main__":
    GOLDEN.write_text(json.dumps(_play(), indent=0, sort_keys=True) + "\n")
    print(f"wrote {GOLDEN}")
