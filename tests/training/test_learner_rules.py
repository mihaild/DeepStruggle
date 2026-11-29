"""P58's rule imposed as a mask restriction (tools/lib/learner_rules.py; owner, 2026-11-29): a battleground the player
held at the start of the opponent's last action round, now contested and back within the points it has left, is where
its Ops influence goes."""
from __future__ import annotations

import random
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import ts_engine as ts

from ai.models.coldwar_net_v2 import create_coldwar_net_v2
from ai.training.nash_pg import NashPGTrainer
from ai.training.opponent_pool import OpponentPool
from bindings.ts_env import TsVectorizedEnv
from tools.lib.learner_rules import (BATTLEGROUNDS, CARD_OPS, INFLUENCE_SLOT, NODE_OFFSET, RuleTracker, board_of,
                                     controls, repair_targets, restricted_mask)
from tools.lib.player_agent import load_agent

E = ts.Engine
L = ts.CardLocation
US, USSR = ts.Player.US, ts.Player.USSR
ANGOLA, SOUTH_AFRICA = 59, 63
ZAIRE = int(ts.MapData.get_country_by_name("Zaire"))
BOTSWANA = int(ts.MapData.get_country_by_name("Botswana"))
MARSHALL_PLAN = int(ts.CardData.get_card_by_name("Marshall Plan"))         # 4 Ops, the US's own card
OPS_INFLUENCE, OPS_COUP = 112, 113
BG = np.isin(np.arange(84), BATTLEGROUNDS)


def _reach(seed: int, want: Callable[[ts.GameState], bool]) -> ts.GameState:
    for k in range(200):
        s = ts.GameState()
        E.init_game(s, seed + k)
        rng = random.Random(seed + k)
        for _ in range(20000):
            if E.is_terminal(s):
                break
            if want(s):
                return s
            E.step_flat(s, rng.choice([i for i, v in enumerate(E.get_flat_action_mask(s)) if v]))
    raise AssertionError("no such position reached")


def _us_ops_placement(*countries: Tuple[int, int, int], mode: int = OPS_INFLUENCE) -> ts.GameState:
    """A US action round, Marshall Plan (4 Ops) played for `mode`, with the given (country, US, USSR) influence set
    first: the position at the first point decision."""
    def want(s: ts.GameState) -> bool:
        return (s.current_phase == ts.Phase.ACTION_ROUND and s.ctx_stack_depth == 0
                and s.ctx().decision_type == ts.DecisionType.SELECT_CARD and s.ctx().decision_player == US
                and s.phasing_player == US and 2 <= s.turn <= 3 and s.action_round <= 5)
    s = _reach(3, want)
    s.set_card_location(MARSHALL_PLAN, L.HAND_US_UNKNOWN)
    s.defcon = 5
    for c, us, ussr in countries:
        s.set_country(c, us, ussr)
    E.step_flat(s, MARSHALL_PLAN - 1)
    E.step_flat(s, mode)
    assert s.ctx().decision_type == ts.DecisionType.POINT_NODE
    return s


def _had(*countries: int) -> np.ndarray:
    h = np.zeros(84, dtype=bool)
    h[list(countries)] = True
    return h


def _nodes(mask: Optional[np.ndarray]) -> List[int]:
    assert mask is not None
    return [int(i) - NODE_OFFSET for i in np.flatnonzero(mask)]


def _mask(s: ts.GameState) -> np.ndarray:
    return np.asarray(E.get_flat_action_mask(s), dtype=np.uint8)


# ---- The restriction at one position ----

def test_a_held_contested_battleground_within_reach_is_the_only_placement() -> None:
    s = _us_ops_placement((ANGOLA, 1, 1), (BOTSWANA, 1, 0))      # Angola (stability 1): 1 more US point controls it
    out, kind = restricted_mask(s, _mask(s), 1, _had(ANGOLA), "repair")
    assert kind == "point" and _nodes(out) == [ANGOLA]


def test_only_the_cheapest_repairs_are_offered_and_ties_stay_the_policys() -> None:
    s = _us_ops_placement((ANGOLA, 1, 1), (ZAIRE, 1, 1), (SOUTH_AFRICA, 1, 1), (BOTSWANA, 1, 0))
    # A tie of 1 or 2 points between Angola and Zaire, South Africa (stability 3) 3.
    costs = dict((c, cost) for cost, c in repair_targets(s, 1, _had(ANGOLA, ZAIRE, SOUTH_AFRICA), 4))
    assert costs[SOUTH_AFRICA] == 3
    out, _ = restricted_mask(s, _mask(s), 1, _had(ANGOLA, ZAIRE, SOUTH_AFRICA), "repair")
    cheapest = min(costs.values())
    assert sorted(_nodes(out)) == sorted(c for c, v in costs.items() if v == cheapest)
    out, _ = restricted_mask(s, _mask(s), 1, _had(SOUTH_AFRICA), "repair")
    assert _nodes(out) == [SOUTH_AFRICA]


def test_a_repair_beyond_the_points_left_or_three_is_not_forced() -> None:
    s = _us_ops_placement((SOUTH_AFRICA, 1, 2), (BOTSWANA, 1, 0))  # 2 + 3 - 1 = 4 points: beyond the cap of 3
    assert restricted_mask(s, _mask(s), 1, _had(SOUTH_AFRICA), "repair")[0] is None


def test_a_battleground_not_held_before_the_opponents_round_or_controlled_now_is_left_alone() -> None:
    s = _us_ops_placement((ANGOLA, 1, 1), (BOTSWANA, 1, 0))
    assert restricted_mask(s, _mask(s), 1, _had(), "repair")[0] is None
    s = _us_ops_placement((ANGOLA, 0, 2), (BOTSWANA, 1, 0))     # the USSR controls it: not contested
    assert restricted_mask(s, _mask(s), 1, _had(ANGOLA), "repair")[0] is None


def test_a_coup_target_is_never_restricted() -> None:
    s = _us_ops_placement((ANGOLA, 1, 1), (BOTSWANA, 1, 0), mode=OPS_COUP)
    assert restricted_mask(s, _mask(s), 1, _had(ANGOLA), "repair")[0] is None


def test_the_strong_form_forces_the_influence_mode_and_a_covering_card() -> None:
    def want(s: ts.GameState) -> bool:
        return (s.current_phase == ts.Phase.ACTION_ROUND and s.ctx_stack_depth == 0
                and s.ctx().decision_type == ts.DecisionType.SELECT_CARD and s.ctx().decision_player == US
                and s.phasing_player == US and 2 <= s.turn <= 3 and s.action_round <= 5)
    s = _reach(3, want)
    s.set_card_location(MARSHALL_PLAN, L.HAND_US_UNKNOWN)
    s.defcon = 5
    s.set_country(SOUTH_AFRICA, 1, 1)                             # 3 points to control again
    s.set_country(BOTSWANA, 1, 0)
    m = _mask(s)
    assert restricted_mask(s, m, 1, _had(SOUTH_AFRICA), "repair")[0] is None   # the plain rule: placements only
    out, kind = restricted_mask(s, m, 1, _had(SOUTH_AFRICA), "repair_strong")
    assert kind == "card" and out is not None
    legal = [c for c in range(1, 111) if m[c - 1]]
    assert sorted(int(i) + 1 for i in np.flatnonzero(out)) == [
        c for c in legal if CARD_OPS[c] == 0 or int(ts.Operations.get_effective_ops(s, c, US)) >= 3]
    E.step_flat(s, MARSHALL_PLAN - 1)
    out, kind = restricted_mask(s, _mask(s), 1, _had(SOUTH_AFRICA), "repair_strong")
    assert kind == "mode" and out is not None and list(np.flatnonzero(out)) == [INFLUENCE_SLOT]


def test_unknown_rules_and_rules_on_bots_are_refused() -> None:
    with pytest.raises(ValueError):
        RuleTracker(4, "hold")
    with pytest.raises(ValueError):
        load_agent("rule:hold:random", device="cpu")
    with pytest.raises(ValueError, match="network"):
        load_agent("rule:repair:random", device="cpu")


# ---- The tracker over a runner, against the definition read from the positions ----

def _key(st: ts.GameState) -> Tuple[int, int, int]:
    ph = int(st.current_phase)
    if ph in (int(ts.Phase.ACTION_ROUND), int(ts.Phase.INTERRUPT)):
        return (int(st.turn), 100 + int(st.action_round), 1 if st.phasing_player == US else -1)
    return (int(st.turn), ph, 0)


@pytest.mark.parametrize("rule", ["repair", "repair_strong"])
def test_the_tracker_matches_the_definition_on_random_play(rule: str) -> None:
    """Random games in a runner, both sides under the rule: at every decision the battlegrounds the tracker says the
    decider held, read from the cached observations, are those it controlled at the start of the opponent's last
    action round (read from the positions), and every restricted mask is the rule's at that position."""
    n = 16
    r = ts.VectorizedBatchRunner(n, 21)
    feats = int(ts.OBS_FEATURE_HEADLINE_REVEAL | ts.OBS_FEATURE_HONEST_CONTEXT)
    r.set_obs_features([feats] * n, [0] * n)
    tr = RuleTracker(n, rule)
    rng = np.random.default_rng(1)
    keys: List[Optional[Tuple[int, int, int]]] = [None] * n
    start: List[np.ndarray] = [np.zeros((84, 2), dtype=np.int64)] * n
    prev: List[np.ndarray] = [np.zeros((84, 2), dtype=np.int64)] * n
    prev_side = [0] * n
    fired = checked = 0
    kinds: Dict[str, int] = {}
    for _ in range(3000):
        obs, masks = np.asarray(r.get_observations()), np.asarray(r.get_action_masks())
        dps = np.asarray(r.get_decision_players(), dtype=np.int8)
        states = [r.get_state(e) for e in range(n)]
        for e, st in enumerate(states):
            k = _key(st)
            if keys[e] is None:
                keys[e], start[e], prev_side[e] = k, board_of(st), 0
            elif k != keys[e]:
                prev[e], prev_side[e] = start[e], int(keys[e][2])   # type: ignore[index]
                start[e], keys[e] = board_of(st), k
        out, rows = tr.restrict(obs, masks, dps, np.ones(n, dtype=bool), r.get_state)
        for e, st in enumerate(states):
            side = int(dps[e])
            want_had = (controls(prev[e], side) & BG) if prev_side[e] == -side else np.zeros(84, dtype=bool)
            assert (tr.had(e, side) == want_had).all()
            ph = st.current_phase in (ts.Phase.ACTION_ROUND, ts.Phase.INTERRUPT)
            want, kind = (restricted_mask(st, masks[e], side, want_had, rule)
                          if ph and int(st.phasing_player) == side else (None, ""))
            checked += 1
            if want is None:
                assert e not in rows and (out[e] == masks[e]).all()
            else:
                assert e in rows and (out[e] == want).all()
                fired += 1
                kinds[kind] = kinds.get(kind, 0) + 1
        acts = [int(rng.choice(np.flatnonzero(m))) for m in out]
        r.step_flat_all(acts, True)
        for e, done in enumerate(r.get_terminals()):
            if done:
                r.reset_game(e, int(rng.integers(1, 1 << 30)))
                tr.reset([e])
                keys[e] = None
    assert fired >= 20 and kinds.get("point", 0) > 0
    if rule == "repair_strong":
        assert kinds.get("card", 0) > 0 and kinds.get("mode", 0) > 0


def test_nothing_restricted_returns_the_same_masks() -> None:
    r = ts.VectorizedBatchRunner(4, 3)
    tr = RuleTracker(4, "repair")
    masks = np.asarray(r.get_action_masks())
    out, rows = tr.restrict(np.asarray(r.get_observations()), masks, np.asarray(r.get_decision_players()),
                            np.zeros(4, dtype=bool), r.get_state)
    assert out is masks and rows.size == 0


# ---- In the trainer: the stored mask and log-prob are the restricted ones ----

class _Recording(RuleTracker):
    def __init__(self, num_envs: int) -> None:
        super().__init__(num_envs, "repair")
        self.log: List[Tuple[np.ndarray, np.ndarray]] = []

    def restrict(self, obs, masks, deciders, rows, get_state, active=None):  # type: ignore[no-untyped-def,override]
        out, fired = super().restrict(obs, masks, deciders, rows, get_state, active)
        self.log.append((fired, np.array(out, copy=True)))
        return out, fired


def test_the_rollout_samples_stores_and_scores_the_restricted_distribution() -> None:
    n, steps = 32, 400
    env = TsVectorizedEnv(num_envs=n, base_seed=77)
    torch.manual_seed(0)
    tr = NashPGTrainer(active_net=create_coldwar_net_v2(), env=env, num_envs=n, buffer_size=steps, device="cpu")
    tr.opponent_pool = OpponentPool([create_coldwar_net_v2()], num_envs=n, frac=1.0, seed=5, lock_learner_side=1)
    rec = _Recording(n)
    tr.learner_rule = rec
    tr.collect_rollouts()
    b = tr.buffer
    masks = b.masks.reshape(steps, n, -1)
    learner = b.learner.reshape(steps, n).bool()
    fired_rows = 0
    for t, (fired, out) in enumerate(rec.log):
        assert torch.equal(masks[t].to(torch.uint8), torch.from_numpy(out.astype(np.uint8)))
        for e in fired.tolist():
            assert bool(learner[t, e])                          # only the learner's rows
            m = masks[t, e].bool()
            legal = torch.nonzero(m).flatten().tolist()
            assert legal and all(a - NODE_OFFSET in set(BATTLEGROUNDS.tolist()) for a in legal)
            assert bool(m[int(b.actions.reshape(steps, n)[t, e])])   # the move is inside the restriction
            fired_rows += 1
    assert fired_rows >= 3, "no restricted row in the rollout: nothing was checked"
    # The stored log-prob is the policy's under the stored (restricted) mask, on every row.
    obs = b.obs.reshape(steps * n, -1)
    with torch.no_grad():
        logits, _, _ = tr.active_net(obs, b.masks.reshape(steps * n, -1))
    lp = F.log_softmax(logits.float(), dim=-1).gather(1, b.actions.reshape(-1, 1).long()).squeeze(1)
    sel = b.learner.reshape(-1).bool()
    assert torch.allclose(lp[sel], b.log_probs.reshape(-1)[sel], atol=1e-4)
    counts = rec.take_counts()
    assert counts["rows"] == fired_rows and counts["point"] == fired_rows
