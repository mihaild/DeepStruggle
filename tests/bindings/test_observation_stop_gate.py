"""Global 86 is the decider's alone, and LEAKY_STOP, its OFF switch (owner, 2026-12-15; engine/AGENTS.md section 30).

Under HONEST_CONTEXT, global 86 (ALLOW_EARLY_STOP) is the flat mask's CONFIRM_DONE, and whether the mover may stop or pass
can turn on its hidden hand: UN Intervention's card choice, an action-round pass legal only with no playable card. A
view from the side not deciding read it through every engine before 2026-12-15 (the afterstate critic's rows, the rollout
root's leaves, a tree search's opponent nodes). The engine now writes 0 there in every view but the decider's;
`OBS_FEATURE_LEAKY_STOP` puts the decider's value back in every view, the earlier view, for comparisons and old records.
Without HONEST_CONTEXT the slot is the frame's own flag, the same in every view, and nothing changes.

* every view is the LEAKY_STOP view except a non-decider's global 86 under HONEST_CONTEXT, which reads 0;
* with the gate a redeal of the cards a side cannot see changes none of its observations (LEAKY_STOP: global 86 does);
* games are the same whichever seat reads LEAKY_STOP (play reads only the decider's view);
* `RolloutBatch.leaf_stop_counts` counts exactly the leaves the switch changes.
"""

from __future__ import annotations

import hashlib
import random
from typing import List, Tuple

import numpy as np

import ts_engine as ts

from bindings.ts_env import observe

L = int(ts.OBS_FEATURE_LEAKY_STOP)
H = int(ts.OBS_FEATURE_HONEST_CONTEXT)
#: A48's view (R226): the default of 2026-11-26 plus own_known.
A48 = (int(ts.OBS_FEATURE_HEADLINE_REVEAL) | int(ts.OBS_FEATURE_OPP_EVENT_GATED) | int(ts.OBS_FEATURE_UNCAPPED_DEFICIT)
       | H | int(ts.OBS_FEATURE_RELATIVE_EFFECTS) | int(ts.OBS_FEATURE_OWN_KNOWN))
SETS = (0, H, A48, A48 | int(ts.OBS_FEATURE_COUP_LOSS_SLOT) | int(ts.OBS_FEATURE_OPS_BUDGET)
        | int(ts.OBS_FEATURE_LAST_PLAY) | int(ts.OBS_FEATURE_TURN_RECORD))
#: Global 86: the base layout ends with its 100 globals.
SLOT = int(ts.OBS_SIZE) - 100 + 86
P = ts.Player


def _other(p: "ts.Player") -> "ts.Player":
    return P.USSR if p == P.US else P.US


def _random_states(games: int, seed: int) -> List[ts.GameState]:
    """Every decision of `games` random games (forced steps and chance nodes auto-advanced)."""
    out: List[ts.GameState] = []
    for g in range(games):
        st = ts.GameState()
        ts.Engine.init_game(st, seed + g)
        rng = random.Random(seed + g)
        for _ in range(6000):
            ts.Engine.auto_advance_step(st)
            if ts.Engine.is_terminal(st):
                break
            out.append(st.clone())
            m = np.flatnonzero(np.asarray(ts.Engine.get_flat_action_mask(st)))
            ts.Engine.step_flat(st, int(rng.choice(m)))
    return out


STATES = _random_states(24, 77_000)


def _un_intervention_choices(n: int) -> List[ts.GameState]:
    """The first `n` card choices of UN Intervention's Event (resolving card 32) in random games from seed 5000: there
    the decider may pass when it holds no card of the opponent's, which a redeal of its hand changes."""
    out: List[ts.GameState] = []
    for g in range(400):
        st = ts.GameState()
        ts.Engine.init_game(st, 5000 + g)
        rng = random.Random(g)
        for _ in range(6000):
            ts.Engine.auto_advance_step(st)
            if ts.Engine.is_terminal(st):
                break
            c = st.ctx()
            if c.resolving_card == 32 and c.decision_type == ts.DecisionType.SELECT_CARD:
                out.append(st.clone())
                break
            m = np.flatnonzero(np.asarray(ts.Engine.get_flat_action_mask(st)))
            ts.Engine.step_flat(st, int(rng.choice(m)))
        if len(out) == n:
            return out
    raise AssertionError(f"only {len(out)} UN Intervention card choices in 400 random games")


UN_CHOICES = _un_intervention_choices(10)


def test_the_switch_is_a_view_bit_of_no_width() -> None:
    assert L == 1 << 18 and L & int(ts.OBS_FEATURES_ALL) and not L & int(ts.OBS_FEATURES_RULES)
    assert int(ts.obs_size_for(L)) == int(ts.OBS_SIZE) and int(ts.obs_size_for(A48 | L)) == int(ts.obs_size_for(A48))
    assert SLOT == 3810


def test_only_a_non_deciders_honest_slot_86_changes() -> None:
    gated = base_ones = 0
    for st in STATES + UN_CHOICES:
        d = st.ctx().decision_player
        for f in SETS:
            for p in (P.US, P.USSR):
                g, leaky = observe(st, p, f), observe(st, p, f | L)
                if p == d or not f & H:
                    assert np.array_equal(g, leaky)
                    base_ones += int(p != d and leaky[SLOT] != 0)
                    continue
                diff = np.flatnonzero(g != leaky).tolist()
                assert diff in ([], [SLOT]) and g[SLOT] == 0
                assert leaky[SLOT] == observe(st, d, f)[SLOT]          # the decider's value, as before the gate
                gated += int(bool(diff))
    assert gated > 0 and base_ones > 0


def test_a_redeal_changes_no_observation_with_the_gate() -> None:
    """ts.determinize(keep_revealed) redeals the cards a side cannot see: the opponent's unknown hand and the deck. With
    the gate no view of either side moves; in the leaky view a non-decider's global 86 does, at UN Intervention's card
    choice (the random games' other decisions, and both views, never move)."""
    leaks = 0
    for i, st in enumerate(STATES[::3] + UN_CHOICES):
        d = st.ctx().decision_player
        for p in (d, _other(d)):
            worlds = [ts.determinize(st, p, 1_000_003 * i + k, keep_revealed=True) for k in range(8)]
            for f in (A48, SETS[-1]):
                o = observe(st, p, f)
                for w in worlds:
                    assert np.array_equal(o, observe(w, p, f)), (i, f)
            o = observe(st, p, A48 | L)
            moved = [np.flatnonzero(o != observe(w, p, A48 | L)).tolist() for w in worlds]
            assert all(m in ([], [SLOT]) for m in moved)
            leaks += int(any(moved))
    assert leaks > 0


def _greedy_by_row(rows: np.ndarray, masks: np.ndarray) -> List[int]:
    """A stand-in network: each row's move a function of the row's bytes alone (0 for a finished game's empty mask)."""
    out = []
    for r, m in zip(rows, masks):
        legal = np.flatnonzero(m)
        if not legal.size:
            out.append(0)
            continue
        h = int.from_bytes(hashlib.blake2b(r.tobytes(), digest_size=8).digest(), "little")
        out.append(int(legal[h % len(legal)]))
    return out


def _play(us: int, ussr: int, n: int = 16, seed: int = 4040) -> Tuple[str, str]:
    r = ts.VectorizedBatchRunner(n, seed)
    r.set_obs_features([us] * n, [ussr] * n)
    moves, rows = hashlib.sha256(), hashlib.sha256()
    for _ in range(20_000):
        term = np.asarray(r.get_terminals(), dtype=bool)
        if term.all():
            break
        obs = np.asarray(r.get_observations(), dtype=np.float32)
        acts = _greedy_by_row(obs, np.asarray(r.get_action_masks()))
        moves.update(np.asarray(acts, dtype=np.int32).tobytes())
        rows.update(obs[~term].tobytes())
        r.step_flat_all(acts)
    return moves.hexdigest(), rows.hexdigest()


def test_a_seat_reading_the_leaky_view_plays_the_same_games() -> None:
    """Play reads only the decider's rows, which the switch never changes: one seat with LEAKY_STOP, either one, plays
    the games both seats without it play, row for row."""
    plain = _play(A48, A48)
    assert _play(A48 | L, A48) == plain
    assert _play(A48, A48 | L) == plain


def _batch(features: int, positions: List[ts.GameState], leaf: str) -> Tuple[ts.RolloutBatch, np.ndarray]:
    b = ts.RolloutBatch(horizon=3, shared_dice=True, guard=True, features=features, seed=99, stop="earlier", leaf=leaf)
    for st in positions:
        m = np.asarray(ts.Engine.get_flat_action_mask(st), dtype=np.uint8)
        cands = ts.rollout_candidates(np.zeros(m.shape[0], dtype=np.float32), m, 3)
        if len(cands) >= 2:
            b.add(st, cands, 4)
    while not b.all_done():
        obs, m = b.fill_live()
        b.step(np.zeros(np.asarray(m).shape, dtype=np.float32))
    obs, _m = b.fill_leaves()
    b.set_leaf_values(np.zeros(obs.shape[0], dtype=np.float32))
    return b, np.asarray(obs)


def test_rollout_leaves_read_the_batchs_view_and_the_count_is_where_they_part() -> None:
    positions = STATES[::40]
    for leaf in ("mover", "own"):
        gb, g = _batch(A48, positions, leaf)
        lb, lk = _batch(A48 | L, positions, leaf)
        assert g.shape == lk.shape and g.shape[0] > 0
        parts = np.flatnonzero((g != lk).any(axis=1))
        assert np.unique(np.nonzero(g[parts] != lk[parts])[1]).tolist() in ([], [SLOT]) and (g[parts, SLOT] == 0).all()
        counts = gb.leaf_stop_counts()
        assert counts == lb.leaf_stop_counts()                 # the same leaves, whichever view the batch reads
        leaves, non_decider, differ = counts
        assert leaves == g.shape[0] and differ == parts.size and differ <= non_decider <= leaves
        if leaf == "mover":
            assert differ > 0
        else:
            # leaf=own (the deployed root's): every leaf is read at the root mover's own next decision, so no leaf is
            # a non-decider's view and the gated and leaky batches read the same leaves.
            assert non_decider == 0 and np.array_equal(g, lk)
        # Without HONEST_CONTEXT the slot is the same in every view: nothing parts.
        assert _batch(0, positions, leaf)[0].leaf_stop_counts()[2] == 0
