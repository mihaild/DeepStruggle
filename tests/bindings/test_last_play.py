"""P59 (owner, 2026-11-29): the opponent's last completed card play, in the state and in the LAST_PLAY block.

The engine keeps each side's last completed card play (GameState::last_play): the change of both sides' Influence in
every country across it, the card, how it was used and the turn. The block shows the decider its opponent's. These
tests drive games through the bindings: the record equals the board's change across each action round, the block is
the opponent's record seen from the decider, the record survives a copy, a save and the batch runner, and an older
save loads with none. The engine's own tests (engine/tests/test_last_play.cpp) pin headlines, an Event inside an Event
and a play that changes nothing.
"""

from __future__ import annotations

import json
from typing import Dict, List, Tuple

import numpy as np

import ts_engine as ts

LP = int(ts.OBS_FEATURE_LAST_PLAY)
W = int(ts.OBS_LAST_PLAY_WIDTH)
BASE = int(ts.OBS_SIZE)
SIDES = (ts.Player.US, ts.Player.USSR)


def _board(st: "ts.GameState") -> np.ndarray:
    return np.array([[st.get_country(i).us_influence, st.get_country(i).ussr_influence] for i in range(84)],
                    dtype=np.int64)


def _frame(d: np.ndarray, p: "ts.Player") -> Tuple[np.ndarray, np.ndarray]:
    """A board change in `p`'s frame: (p's own change, the other side's)."""
    return (d[:, 0], d[:, 1]) if p == ts.Player.US else (d[:, 1], d[:, 0])


def _expected_block(st: "ts.GameState", d: "ts.Player") -> np.ndarray:
    o = ts.Player.USSR if d == ts.Player.US else ts.Player.US
    r = st.last_play_record(o)
    out = np.zeros(W, dtype=np.float32)
    if r["card"] == 0:
        return out
    out[ts.OBS_LAST_PLAY_OPP_DELTA:ts.OBS_LAST_PLAY_OPP_DELTA + 84] = np.asarray(r["own_delta"]) / 4.0
    out[ts.OBS_LAST_PLAY_MY_DELTA:ts.OBS_LAST_PLAY_MY_DELTA + 84] = np.asarray(r["other_delta"]) / 4.0
    if 1 <= r["use"] <= 5:
        out[ts.OBS_LAST_PLAY_USE + r["use"] - 1] = 1.0
    info = ts.CardData.get_card_info(r["card"])
    name = {ts.Player.US: "US", ts.Player.USSR: "USSR"}
    out[ts.OBS_LAST_PLAY_OPS] = int(info["ops"]) / 4.0
    out[ts.OBS_LAST_PLAY_WHOSE_EVENT] = 1.0 if info["side"] == name[d] else (-1.0 if info["side"] == name[o] else 0.0)
    out[ts.OBS_LAST_PLAY_THIS_TURN] = 1.0 if r["turn"] == st.turn else 0.0
    return out


def _random_games(seeds: range, max_steps: int = 5000):
    """(state before, action, state after) along random games, stepping without auto-advance."""
    for seed in seeds:
        st = ts.GameState()
        ts.Engine.init_game(st, seed)
        rng = np.random.default_rng(seed)
        for _ in range(max_steps):
            if ts.Engine.is_terminal(st):
                break
            legal = np.flatnonzero(np.asarray(ts.get_flat_action_mask(st)))
            a = int(rng.choice(legal))
            before = st.clone()
            ts.Engine.step_flat(st, a, False)
            yield before, a, st


def test_the_block_is_the_opponents_record_seen_from_the_decider() -> None:
    n = 0
    for k, (_, _, st) in enumerate(_random_games(range(1, 21))):
        if k % 5:
            continue
        for d in SIDES:
            full = np.asarray(ts.extract_observation_features(st, d, LP), dtype=np.float32)
            assert full.shape[0] == BASE + W
            got = full[BASE:]
            want = _expected_block(st, d)
            assert np.array_equal(got, want)
            # and the base in front of it is the observation without the bit, float for float
            assert np.array_equal(full[:BASE], np.asarray(ts.extract_observation_features(st, d, 0)))
            n += 1
    assert n > 1000


def test_each_action_rounds_record_is_the_board_change_across_it() -> None:
    plays = 0
    opened: Dict[int, Tuple["ts.Player", np.ndarray, int, int]] = {}
    for before, a, st in _random_games(range(20, 44)):
        key = id(st)
        c = before.ctx()
        if (key not in opened and before.current_phase == ts.Phase.ACTION_ROUND
                and c.decision_type == ts.DecisionType.SELECT_CARD and c.resolving_card == 0
                and before.ctx_stack_depth == 0 and c.decision_player == before.phasing_player and a < 110):
            opened[key] = (before.phasing_player, _board(before), before.turn, before.action_round)
        if key in opened:
            p, b0, turn, ar = opened[key]
            if (st.turn, st.action_round, st.phasing_player, st.current_phase) != (turn, ar, p, ts.Phase.ACTION_ROUND):
                del opened[key]
                if st.current_phase == ts.Phase.GAME_OVER:
                    continue
                r = st.last_play_record(p)
                own, other = _frame(_board(st) - b0, p)
                assert r["own_delta"] == own.tolist() and r["other_delta"] == other.tolist()
                assert r["turn"] == turn and 1 <= r["card"] <= 110
                plays += 1
    assert plays > 300


def test_a_copy_a_save_and_the_runner_carry_it() -> None:
    saves = 0
    for k, (_, _, st) in enumerate(_random_games(range(40, 44), max_steps=1500)):
        if k % 37:
            continue
        for d in SIDES:
            want = np.asarray(ts.extract_observation_features(st, d, LP))
            assert np.array_equal(np.asarray(ts.extract_observation_features(st.clone(), d, LP)), want)
            back = ts.state_from_save_json(st.to_save_json())
            assert np.array_equal(np.asarray(ts.extract_observation_features(back, d, LP)), want)
            assert back.open_play_owner == st.open_play_owner
            for p in SIDES:
                assert back.last_play_record(p) == st.last_play_record(p)
        # The play in progress travels too: the next completed record agrees after a reload.
        a = ts.state_from_save_json(st.to_save_json())
        b = st.clone()
        rng = np.random.default_rng(k)
        for _ in range(60):
            if ts.Engine.is_terminal(b):
                break
            act = int(rng.choice(np.flatnonzero(np.asarray(ts.get_flat_action_mask(b)))))
            ts.Engine.step_flat(b, act, False)
            ts.Engine.step_flat(a, act, False)
        for p in SIDES:
            assert a.last_play_record(p) == b.last_play_record(p)
        saves += 1
    assert saves >= 8


def test_an_older_save_loads_with_no_record() -> None:
    st = None
    for _, _, s in _random_games(range(50, 51), max_steps=400):
        st = s
    assert st is not None and any(st.last_play_record(p)["card"] for p in SIDES)
    save = json.loads(st.to_save_json())
    assert "last_play" in save and "open_play" in save
    old = {k: v for k, v in save.items() if k not in ("last_play", "open_play")}
    back = ts.state_from_save_json(json.dumps(old))
    for p in SIDES:
        assert back.last_play_record(p)["card"] == 0
        assert not np.asarray(ts.extract_observation_features(back, p, LP))[BASE:].any()
    assert back.open_play_owner == ts.Player.NONE
    # A save before any play is the save it always was: no record, no keys.
    fresh = ts.GameState()
    ts.Engine.init_game(fresh, 1)
    assert "last_play" not in json.loads(fresh.to_save_json())


def test_the_display_state_names_each_sides_last_play() -> None:
    st = None
    for _, _, s in _random_games(range(60, 61), max_steps=600):
        st = s
    assert st is not None
    d = st.to_dict()
    for name, p in (("US", ts.Player.US), ("USSR", ts.Player.USSR)):
        shown = d["last_play"][name]
        r = st.last_play_record(p)
        assert shown["card_id"] == r["card"] and shown["turn"] == r["turn"]
        changed = {c: (r["own_delta"][c], r["other_delta"][c]) for c in range(84)
                   if r["own_delta"][c] or r["other_delta"][c]}
        assert {c: (own, other) for c, own, other in shown["changes"]} == changed


def test_the_batch_runner_writes_the_block_of_each_seats_view() -> None:
    r = ts.VectorizedBatchRunner(8, 17)
    us: List[int] = [LP, 0, LP, 0, LP, LP, 0, 0]
    ussr: List[int] = [LP, LP, 0, 0, 0, LP, LP, 0]
    r.set_obs_features(us, ussr)
    assert r.obs_width == BASE + W
    rng = np.random.default_rng(4)
    checked = 0
    for _ in range(300):
        masks = np.asarray(r.get_action_masks())
        r.step_flat_all([int(rng.choice(np.flatnonzero(m))) if m.any() else 0 for m in masks], True)
        obs = np.asarray(r.get_observations())
        for i in range(8):
            st = r.get_state(i)
            p = st.ctx().decision_player if int(st.ctx().decision_player) != 0 else st.phasing_player
            want = np.asarray(ts.extract_observation_features(st, p, us[i] if p == ts.Player.US else ussr[i]))
            assert np.array_equal(obs[i, :len(want)], want) and not obs[i, len(want):].any()
            checked += 1
    assert checked == 2400
