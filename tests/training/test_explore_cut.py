"""--explore-cut (P64 change 3c part 2, owner 2026-12-08: "Critic: lets use cut"): every return cut at the turn boundary
and continued from each side's pre-deal value read at the inputs of a turn nobody explores.

Held to: ts.gae_per_player's and ts.vp_returns_per_player's cut against the numpy reference loops (both sides, the node
chain, the VP chain), and without a cut exactly what they were; a cut at the buffer's last row replaces the bootstrap
past the buffer; a done is never bootstrapped (a cut there is refused, and the kernel lets the done win); the
afterstate and pre-deal targets across a boundary (`next_decision_targets`); on real rollouts, the boundary row is the
step the pre-deal park is filed at -- the step whose move ends the turn --, its bootstrap is the rollout network's value
of that park at nobody's inputs, the returns of each side's last decision before it are that value, a game that ends
at its turn end is not cut; the refusals and the recorded flag."""

from __future__ import annotations

import sys
from typing import Any, Dict, List

import numpy as np
import pytest
import torch

import ts_engine as ts
from ai.models.ladder_net import temperature_value_inputs, with_value_inputs
from ai.training import train as train_cli
from ai.training.afterstate_critic import missing_last_moments, next_decision_targets
from ai.training.nash_pg import PredealRows, _value_only, _vp_only
from ai.training.temperature_pairs import headline_choice_rows
from tests.training.test_afterstate_advantage import _gae_numpy
from tests.training.test_explore_windows import WINDOWS, _no_launch, _trainer, fixed_threads  # noqa: F401
from tests.training.test_launch_flags import _lf, _run
from tests.training.test_per_player_vp_return import _reference as _vp_reference
from tools.scripts import run_codes

#: card_ids::EAGLE_BEAR_LANDED_DISCARD: the turn-end discard decided after the park (test_explore_windows).
EAGLE_BEAR_LANDED_DISCARD = 250


# --- the kernels against the reference loops -------------------------------------------------------------------------

def _random_chain(seed: int, T: int = 96, N: int = 40) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    players = rng.choice([1, -1, 1], size=(T, N)).astype(np.int8)
    dones = rng.random((T, N)) < 0.03
    rewards = np.where(dones, rng.choice([-1.0, 1.0], size=(T, N)), 0).astype(np.float32)
    cut = (rng.random((T, N)) < 0.06) & ~dones
    cut[T - 1, : N // 4] = True                                 # some boundaries at the buffer's end
    cut &= ~dones
    cb = np.where(cut[None], rng.uniform(-0.7, 0.7, (2, T, N)), np.nan).astype(np.float32)
    u = rng.uniform(-0.6, 0.6, (T, N)).astype(np.float32)
    u[rng.random((T, N)) < 0.4] = np.nan
    post = (u + rng.uniform(-0.2, 0.2, (T, N))).astype(np.float32)
    post[rng.random((T, N)) < 0.1] = np.nan
    return dict(players=players, dones=dones, rewards=rewards, cut=cut, cut_boot=cb,
                values=rng.uniform(-0.8, 0.8, (T, N)).astype(np.float32),
                last_v=rng.uniform(-0.5, 0.5, N).astype(np.float32),
                last_r=rng.uniform(-0.5, 0.5, N).astype(np.float32), u=u, post=post,
                lo=rng.choice([1.0, 0.8, 0.5], N).astype(np.float32),
                ex=np.where(rng.random((T, N)) < 0.1, rng.uniform(-0.2, 0.2, (T, N)), 0).astype(np.float32),
                nt=(rng.random((T, N)) < 0.05).astype(np.float32),
                vps=rng.uniform(-20, 20, (T, N)).astype(np.float32),
                boot=(rng.random((2, N)) < 0.5).astype(np.uint8))


def _kernel(c: Dict[str, np.ndarray], gamma: float, cut_boot: Any, boot: Any = None) -> List[np.ndarray]:
    T, N = c["players"].shape
    got = [np.zeros((T, N), np.float32) for _ in range(3)]
    mb = np.zeros((0, 0), np.uint8) if boot is None else boot
    dones = c["dones"].astype(np.uint8)
    sr = np.zeros((0, 0, 0), np.float32)
    if cut_boot is None:
        ts.gae_per_player(c["players"], dones, c["rewards"], c["values"], c["last_v"], c["last_r"], gamma, 0.96, c["u"],
                          c["post"], c["lo"], c["ex"], c["nt"], sr, mb, got[0], got[1], got[2])
    else:
        ts.gae_per_player(c["players"], dones, c["rewards"], c["values"], c["last_v"], c["last_r"], gamma, 0.96, c["u"],
                          c["post"], c["lo"], c["ex"], c["nt"], sr, mb, got[0], got[1], got[2], cut_boot=cut_boot)
    return got


@pytest.mark.parametrize("seed", range(4))
def test_the_cut_is_the_reference_loop(seed: int) -> None:
    """Both sides, the plain and node chains, gamma 1 and below, with and without moment bootstraps: the kernel's cut
    is the numpy loop's."""
    c = _random_chain(seed)
    node = (c["u"], c["post"], c["lo"], c["ex"], c["nt"])
    for gamma in (1.0, 0.999):
        for boot in (None, c["boot"]):
            want = _gae_numpy(c["players"], c["dones"], c["rewards"], c["values"], c["last_v"], gamma, 0.96, node,
                              c["last_r"], boot=boot, cut_boot=c["cut_boot"])
            got = _kernel(c, gamma, c["cut_boot"], boot)
            for a, b in zip(got, want):
                np.testing.assert_allclose(a, b, rtol=0, atol=2e-6)
            plain = _kernel(c, gamma, None, boot)
            assert any(not np.array_equal(a, b) for a, b in zip(got, plain))       # the cut changed something


def test_no_cut_is_bit_identical() -> None:
    """cut_boot None (the default) and an all-NaN cut_boot give exactly the kernel's results without the argument."""
    c = _random_chain(7)
    base = _kernel(c, 1.0, None)
    nan = _kernel(c, 1.0, np.full((2, *c["players"].shape), np.nan, np.float32))
    for a, b in zip(base, nan):
        assert np.array_equal(a, b)
    T, N = c["players"].shape
    cuts = c["dones"].astype(np.uint8)
    r0, r1 = np.zeros((T, N), np.float32), np.zeros((T, N), np.float32)
    ts.vp_returns_per_player(c["players"], cuts, cuts, c["vps"], c["last_v"], c["last_r"], r0)
    ts.vp_returns_per_player(c["players"], cuts, cuts, c["vps"], c["last_v"], c["last_r"], r1,
                             cut_boot=np.full((2, T, N), np.nan, np.float32))
    assert np.array_equal(r0, r1)


@pytest.mark.parametrize("seed", range(3))
def test_the_vp_cut_is_the_reference_loop(seed: int) -> None:
    c = _random_chain(seed)
    T, N = c["players"].shape
    cuts = c["dones"].astype(np.uint8)
    got = np.zeros((T, N), np.float32)
    ts.vp_returns_per_player(c["players"], cuts, cuts, c["vps"], c["last_v"], c["last_r"], got, cut_boot=c["cut_boot"])
    want = _vp_reference(c["players"], c["dones"], c["dones"], c["vps"], np.stack([c["last_v"], c["last_r"]]),
                         cut_boot=c["cut_boot"])
    np.testing.assert_allclose(got, want, rtol=0, atol=2e-6)


def test_a_boundary_at_the_buffer_s_end_replaces_the_bootstrap_past_it() -> None:
    """A cut at the last row: each side's last decision bootstraps from its cut value, never from the value past the
    buffer (the next turn's first position, read at its draw's inputs)."""
    T, N = 6, 1
    players = np.array([[1], [-1], [1], [-1], [1], [-1]], np.int8)
    dones = np.zeros((T, N), bool)
    rewards = np.zeros((T, N), np.float32)
    values = np.full((T, N), 0.1, np.float32)
    cb = np.full((2, T, N), np.nan, np.float32)
    cb[0, T - 1, 0], cb[1, T - 1, 0] = 0.4, -0.3
    out = [np.zeros((T, N), np.float32) for _ in range(3)]
    ts.gae_per_player(players, dones.astype(np.uint8), rewards, values, np.array([0.9], np.float32),
                      np.array([-0.9], np.float32), 1.0, 0.96, np.zeros((0, 0), np.float32), np.zeros((0, 0), np.float32),
                      np.ones(N, np.float32), np.zeros((0, 0), np.float32), np.zeros((0, 0), np.float32),
                      np.zeros((0, 0, 0), np.float32), np.zeros((0, 0), np.uint8), out[0], out[1], out[2], cut_boot=cb)
    ret = out[1]
    assert ret[T - 2, 0] == pytest.approx(0.4) and ret[T - 1, 0] == pytest.approx(-0.3)   # US at 4, USSR at 5
    vp = np.zeros((T, N), np.float32)
    vpcb = np.full((2, T, N), np.nan, np.float32)
    vpcb[0, T - 1, 0], vpcb[1, T - 1, 0] = 0.5, -0.25
    z = np.zeros((T, N), np.uint8)
    ts.vp_returns_per_player(players, z, z, np.zeros((T, N), np.float32), np.array([0.9], np.float32),
                             np.array([0.9], np.float32), vp, cut_boot=vpcb)
    assert vp[T - 2, 0] == pytest.approx(0.9 * 0.5) and vp[T - 1, 0] == pytest.approx(0.9 * -0.25)
    # and the side not to move at the end needs no moment of its own past a cut at the last row
    need = missing_last_moments(np.full((2, N), np.nan, np.float32), players, ~np.isnan(cb[0]), np.array([1]))
    assert not need.any()


def test_a_done_is_never_bootstrapped() -> None:
    """A terminal turn end: the kernel lets a done win over a cut value at the same row (the result, no bootstrap), and
    the buffer refuses a cut at a done outright."""
    c = _random_chain(3)
    cb = c["cut_boot"].copy()
    d = np.argwhere(c["dones"])
    cb[:, d[:, 0], d[:, 1]] = 0.5                                # a cut value at every done row
    with_done_cuts = _kernel(c, 1.0, cb)
    base = _kernel(c, 1.0, c["cut_boot"])
    for a, b in zip(with_done_cuts, base):
        assert np.array_equal(a, b)
    t = _trainer(explore_cut=True)
    t.collect_rollouts()
    assert t._cut_win is not None and t._cut_vp is not None
    dones = t.buffer.dones.numpy() > 0.5
    assert not (np.isfinite(t._cut_win[0]) & dones).any()
    bad_win, bad_vp = t._cut_win.copy(), t._cut_vp.copy()
    e = np.argwhere(dones)
    if e.size:
        bad_win[:, e[0, 0], e[0, 1]] = 0.0
        bad_vp[:, e[0, 0], e[0, 1]] = 0.0
        with pytest.raises(ValueError, match="done"):
            t.buffer.check_cut_boot(bad_win, bad_vp)


# --- targets across a boundary ----------------------------------------------------------------------------------------

def test_targets_across_a_boundary() -> None:
    """One env, US decides at 0 and 3, USSR at 1 and 4; the turn ends with the move at row 2 (a cut there). A moment of
    step 1 (the USSR's last decision before the boundary) and of step 2 take the side's cut value; the pre-deal row
    filed at the cut (strict) takes its next decision's return; a moment after the cut takes the next return; a game
    that ends before the cut takes its result."""
    players = np.array([[1], [-1], [1], [1], [-1], [1]], np.int8)
    dones = np.zeros((6, 1), bool)
    rewards = np.zeros((6, 1), np.float32)
    rets = np.array([[0.11], [0.22], [0.33], [0.44], [0.55], [0.66]], np.float32)
    learner = np.ones((6, 1), bool)
    cb = np.full((2, 6, 1), np.nan, np.float32)
    cb[0, 2, 0], cb[1, 2, 0] = 0.7, -0.6
    # moments of the decider of each step: the USSR at 1 (its last move of the turn), the US at 2 (the move ending it),
    # the US at 0 (its next move, at 2, is inside the turn) and the US at 3 (after the boundary)
    t = np.array([1, 2, 0, 3])
    e = np.zeros(4, np.int64)
    side = np.array([-1, 1, 1, 1])
    tgt, keep = next_decision_targets(t, e, side, players, dones, rewards, rets, learner, cut_boot=cb)
    np.testing.assert_allclose(tgt, [-0.6, 0.7, 0.33, 0.66])
    assert keep.all()
    # the pre-deal rows at the cut (strict): the next decision's return, past the cut
    tp, kp = next_decision_targets(np.array([2, 2]), np.zeros(2, np.int64), np.array([1, -1]), players, dones, rewards,
                                   rets, learner, cut_boot=cb, strict_cut=True)
    np.testing.assert_allclose(tp, [0.44, 0.55])
    # without the cut: the next decisions' returns, as before
    t0, _ = next_decision_targets(t, e, side, players, dones, rewards, rets, learner)
    np.testing.assert_allclose(t0, [0.55, 0.44, 0.33, 0.66])
    # a game ending before the cut: its result
    d2 = dones.copy()
    d2[1, 0] = True
    r2 = rewards.copy()
    r2[1, 0] = 1.0                                               # the USSR's move at row 1 wins (mover frame)
    tg, _ = next_decision_targets(np.array([1, 1]), np.zeros(2, np.int64), np.array([1, -1]), players, d2, r2, rets,
                                  learner, cut_boot=cb)
    np.testing.assert_allclose(tg, [-1.0, 1.0])


# --- on real rollouts -------------------------------------------------------------------------------------------------

def test_the_boundary_row_is_the_pre_deal_step(fixed_threads: Any) -> None:
    """Every cut row is the step a pre-deal park of a game that goes on is filed at, and every such park is a cut: the
    step whose move ends the turn -- the env's next decision is the next turn's headline choice or the turn-end Eagle /
    Bear Has Landed discard. Its bootstrap is the rollout network's value of both sides' park views at nobody's inputs,
    and each side's last decision before it returns exactly that value (win), and 0.1 x its VP + 0.9 x it (VP)."""
    t = _trainer(explore_cut=True, envs=16, buffer_size=160)
    t.collect_rollouts()
    pd_seen = list(t._predeal_rows)                              # filed by the rollout, read by the update
    assert t._cut_win is not None and t._cut_vp is not None
    cut = np.isfinite(t._cut_win[0])
    T, N = cut.shape
    dones = t.buffer.dones.numpy() > 0.5
    players = t.buffer.players.numpy().astype(np.int64)
    turns = t.buffer.turns.numpy().astype(np.int64)
    rows_n = T * N
    hl = headline_choice_rows(t.buffer.obs.view(rows_n, -1), t.buffer.masks.view(rows_n, -1)).view(T, N).numpy()
    parks = np.zeros((T, N), bool)
    w = t.buffer.obs_dim
    net = t.active_net
    checked = 0
    for pd in pd_seen:
        for j, e in enumerate(pd.envs):
            if dones[pd.step, e]:
                assert not cut[pd.step, e]                       # a game ending at its park is not cut
                continue
            parks[pd.step, e] = True
            obs = torch.cat([pd.us[j:j + 1, :w], pd.ussr[j:j + 1, :w]])
            x = with_value_inputs(obs, temperature_value_inputs(torch.full((2,), 0.3), torch.full((2,), 0.3)))
            with torch.no_grad():
                vw, vv = _value_only(net, x).reshape(-1), _vp_only(net, x).reshape(-1)
            np.testing.assert_allclose(t._cut_win[:, pd.step, e], vw.numpy(), rtol=0, atol=1e-6)
            np.testing.assert_allclose(t._cut_vp[:, pd.step, e], vv.numpy(), rtol=0, atol=1e-6)
            checked += 1
    assert checked > 0 and np.array_equal(parks, cut)
    ret, rvp, vps = t.buffer.returns_win.numpy(), t.buffer.returns_vp.numpy(), t.buffer.vps.numpy()
    boundary_moves = 0
    for c, e in np.argwhere(cut):
        if c + 1 < T and not dones[c, e]:
            nxt_ok = bool(hl[c + 1, e]) or turns[c + 1, e] == turns[c, e]       # the headline, or the turn-end discard
            assert nxt_ok and turns[c + 1, e] in (turns[c, e], turns[c, e] + 1)
        for q, qi in ((1, 0), (-1, 1)):
            prev = np.flatnonzero(players[:c + 1, e] == q)
            if prev.size == 0:
                continue
            k = int(prev[-1])
            if dones[k:c + 1, e].any() or cut[k:c, e].any():
                continue
            assert ret[k, e] == pytest.approx(float(t._cut_win[qi, c, e]), abs=1e-6)
            want_vp = 0.1 * float(vps[k, e]) * q / 20.0 + 0.9 * float(t._cut_vp[qi, c, e])
            assert rvp[k, e] == pytest.approx(want_vp, abs=1e-6)
            boundary_moves += int(k == c)
    assert boundary_moves > 0


@pytest.mark.parametrize("chunk", [32768, 7])
def test_the_batched_read_is_a_read_at_each_park(fixed_threads: Any, chunk: int) -> None:
    """The rollout's cut values are read in a few batches after its last step (one host copy a rollout): on a hand-built
    rollout of real park views -- several parks a step, steps with none, a park dropped (a game that ended at its park),
    batches split mid-step -- each step's values are the separate forward of that step's kept parks at nobody's inputs
    (the read at each park the batching replaced) within float noise, NaN everywhere else."""
    t = _trainer(explore_cut=True, envs=16, buffer_size=160)
    t.collect_rollouts()
    w = t.buffer.obs_dim
    rows = [PredealRows(pd.step, pd.envs, pd.us[:, :w], pd.ussr[:, :w]) for pd in t._predeal_rows]
    keep = [np.ones(r.envs.size, dtype=bool) for r in rows]
    multi = next(i for i, r in enumerate(rows) if r.envs.size > 1)
    keep[multi][0] = False
    assert sum(r.envs.size for r in rows) > chunk or chunk > 1000
    got_win, got_vp = t._read_cut_values(rows, keep, chunk=chunk)
    want_win = np.full_like(got_win, np.nan)
    want_vp = np.full_like(got_vp, np.nan)
    for r, k in zip(rows, keep):
        envs = r.envs[k]
        n = int(envs.size)
        x = with_value_inputs(torch.cat([r.us[k], r.ussr[k]]).float(),
                              temperature_value_inputs(torch.full((2 * n,), 0.3), torch.full((2 * n,), 0.3)))
        with torch.no_grad():
            vw, vv = _value_only(t.active_net, x).reshape(-1).numpy(), _vp_only(t.active_net, x).reshape(-1).numpy()
        want_win[0, r.step, envs], want_win[1, r.step, envs] = vw[:n], vw[n:]
        want_vp[0, r.step, envs], want_vp[1, r.step, envs] = vv[:n], vv[n:]
    assert np.array_equal(np.isfinite(got_win), np.isfinite(want_win))
    assert np.array_equal(np.isfinite(got_vp), np.isfinite(want_win))
    assert not np.isfinite(got_win[:, rows[multi].step, rows[multi].envs[0]]).any()
    assert int(np.isfinite(got_win[0]).sum()) == sum(int(k.sum()) for k in keep) > 0
    np.testing.assert_allclose(got_win, want_win, rtol=0, atol=1e-6)
    np.testing.assert_allclose(got_vp, want_vp, rtol=0, atol=1e-6)
    all_win, _ = t._read_cut_values(rows, chunk=chunk)               # keep None: every park
    assert int(np.isfinite(all_win[0]).sum()) == sum(r.envs.size for r in rows)
    with pytest.raises(ValueError, match="keep flags"):
        t._read_cut_values(rows, keep[:-1])
    empty_win, empty_vp = t._read_cut_values([])
    assert np.isnan(empty_win).all() and np.isnan(empty_vp).all() and empty_win.shape == got_win.shape


def test_metrics_and_the_update(fixed_threads: Any) -> None:
    t = _trainer(explore_cut=True, policy_temp1_only=True, envs=16, buffer_size=160)
    m = t.train_iteration()
    assert m["explore_cut_boundaries"] > 0 and 0.0 < m["explore_cut_row_frac"] < 0.2
    assert 0.0 < m["explore_cut_boot_frac"] < 1.0
    for d in ("none", "us", "ussr"):
        assert np.isfinite(m[f"tpair/explorer-{d}/value_loss"])
    assert np.isfinite(m["predeal_value_loss"])


# --- refusals and the record ------------------------------------------------------------------------------------------

def test_refusals(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="explore-windows"):
        _trainer(None, explore_cut=True)
    with pytest.raises(ValueError, match="per-player-gae"):
        _trainer(explore_cut=True, per_player_gae=False, afterstate_advantage=False)
    with pytest.raises(ValueError, match="slice-turn-boundaries"):
        _trainer(explore_cut=True, slice_turn_boundaries=True)
    monkeypatch.setattr(train_cli, "train_pipeline", _no_launch)
    for argv in (["--explore-cut"],
                 ["--explore-cut", "--explore-windows", "--predeal-value-coef", "1"],
                 ["--explore-cut", "--explore-windows", "--predeal-value-coef", "1", "--per-player-gae",
                  "--reward-scheme", "shaped"]):
        monkeypatch.setattr(sys, "argv", ["train.py", *argv])
        with pytest.raises(SystemExit):
            train_cli.main()


def test_it_is_a_recorded_recipe_flag() -> None:
    lf = _lf()
    assert lf._defaults()["explore_cut"] is False and run_codes.category("explore_cut") == "R"
    old = _run({"run_name": "E9-A48-R221-S45", "ladder_config": {"side_nets": True}})
    assert lf.recorded(old)["explore_cut"] is False and "explore_cut" not in lf.unrecorded(old)
    new = _run({"run_name": "E9-A48-R221-S45", **WINDOWS.record(), "explore_cut": True,
                "ladder_config": {"side_nets": True, "value_temp_inputs": True}})
    assert lf.non_default(new)["explore_cut"] is True
    assert lf.as_flags({"explore_cut": True}) == ["--explore-cut"]
