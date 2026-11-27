"""P57 (owner, 2026-11-27): dense rewards under --per-player-gae, paid to each side separately (a `per_side` reward).

A reward the environment pays to side s at any step -- s's own decision, the opponent's, the step that ends the game --
joins s's transition open at that step (from s's last decision to its next one, or the end); the other side's rewards
never enter s's chain. A reward is booked at the END of the step it arose in, after every captured moment of that step,
so a moment's value (the afterstate node, a side's last-moment bootstrap, the afterstate critic's target) is the
expected return from it including the whole step's reward. The side not to move at the rollout's end bootstraps from
such a moment of its own last decision and adds none of the rewards that moment already holds.

Checked here: (a) all rewards terminal: bit-identical to the zero-sum pass; (b) a scripted chain with interleaved
opponent moves and dense rewards against hand-computed advantages and returns; (c) a reward moved within its open
transition changes nothing; (d) the other side's rewards never enter a side's chain; (e) the afterstate node, the
last-moment bootstrap (a perfect critic gives zero advantages everywhere), the afterstate targets and the die faces that
end the game. Then the scoring-VP reward itself (ai/rewards/region_reward.py with every region) and the refusals.
"""

from __future__ import annotations

from typing import Any, List, Optional

import numpy as np
import pytest
import torch
import ts_engine as ts

from ai.rewards.region_reward import (REGIONS, SCORING_CARDS, RegionTargetedReward, final_scoring_vp_us,
                                      parse_regions)
from ai.rewards.reward_calculator import ZeroSumTerminalReward
from ai.training.afterstate_critic import AfterstateRows, next_decision_targets, remap_terminal_faces
from ai.training.nash_pg import check_reward_form
from ai.training.opponent_games import SCORE_STEMS, summarize_opponent_episodes
from ai.training.rollout_buffer import RolloutBuffer
from bindings.ts_env import TsVectorizedEnv

OBS, ACT = 4, 3
US, USSR = 1, -1


def _buffer(players: np.ndarray, values: np.ndarray, dones: np.ndarray, rewards: Optional[np.ndarray] = None,
            side_rewards: Optional[np.ndarray] = None) -> RolloutBuffer:
    T, N = players.shape
    buf = RolloutBuffer(buffer_size=T, num_envs=N, obs_dim=OBS, action_dim=ACT, device="cpu")
    for t in range(T):
        buf.add(obs=torch.zeros(N, OBS), masks=torch.ones(N, ACT, dtype=torch.uint8),
                actions=torch.zeros(N, dtype=torch.long), log_probs=torch.zeros(N),
                rewards=(np.zeros(N, np.float32) if rewards is None else rewards[t].astype(np.float32)),
                dones=torch.tensor(dones[t], dtype=torch.float32), values_win=torch.tensor(values[t], dtype=torch.float32),
                values_vp=torch.zeros(N), players=torch.tensor(players[t], dtype=torch.int8),
                side_rewards=None if side_rewards is None else side_rewards[:, t])
    return buf


def _pass(buf: RolloutBuffer, last_v: float | np.ndarray, last_player: int, lam: float,
          last_side: Optional[np.ndarray] = None, node: Optional[tuple] = None) -> tuple:
    N = buf.num_envs
    lv = torch.as_tensor(np.broadcast_to(np.asarray(last_v, np.float32), (N,)).copy())
    ls = None if last_side is None else torch.as_tensor(np.asarray(last_side, np.float32))
    adv, ret, nadv = buf._gae_per_player_both(1.0, lam, lv, torch.full((N,), last_player, dtype=torch.int8), node, ls)
    return adv.numpy(), ret.numpy(), nadv.numpy()


# ---- (a) terminal-only rewards: bit for bit the zero-sum pass ----

def test_terminal_rewards_as_side_rewards_are_bit_identical_to_the_zero_sum_pass() -> None:
    rng = np.random.default_rng(0)
    T, N = 64, 48
    players = rng.choice([US, USSR], size=(T, N)).astype(np.int8)
    dones = rng.random((T, N)) < 0.05
    rewards = np.where(dones, rng.choice([-1.0, 1.0, 0.0], size=(T, N)), 0.0).astype(np.float32)   # mover's frame
    values = rng.uniform(-0.9, 0.9, (T, N)).astype(np.float32)
    # Each side's own terminal reward: the zero-sum one seen from that side.
    sr = np.stack([rewards * players, -rewards * players]).astype(np.float32)
    last_side = rng.uniform(-0.5, 0.5, (2, N)).astype(np.float32)
    for lam in (0.96, 1.0):
        old = _pass(_buffer(players, values, dones, rewards), 0.3, US, lam, last_side)
        new = _pass(_buffer(players, values, dones, rewards, sr), 0.3, US, lam, last_side)
        for a, b in zip(old, new):
            assert np.array_equal(a, b)
        # The bootstrap-from-a-moment rule adds nothing to a terminal-only chain: the pass without it is the same.
        buf = _buffer(players, values, dones, rewards)
        lv_us = np.full(N, 0.3, np.float32)
        lv_ussr = np.where(np.isfinite(last_side[1]), last_side[1], -lv_us).astype(np.float32)
        got = [np.zeros((T, N), np.float32) for _ in range(3)]
        ts.gae_per_player(players, buf.per_player_cuts().astype(np.uint8), rewards, values, lv_us, lv_ussr, 1.0, lam,
                          np.zeros((0, 0), np.float32), np.zeros((0, 0), np.float32), np.ones(N, np.float32),
                          np.zeros((0, 0), np.float32), np.zeros((0, 0), np.float32), np.zeros((0, 0, 0), np.float32),
                          np.zeros((0, 0), np.uint8), *got)
        assert np.array_equal(got[0], old[0]) and np.array_equal(got[1], old[1])


# ---- (b) a scripted chain, by hand ----

#: Six steps of one game: US decides 0, 3, 5; USSR 1, 2, 4; the game ends at step 5 (the US's step).
P6 = np.array([[US], [USSR], [USSR], [US], [USSR], [US]], dtype=np.int8)
V6 = np.array([[0.10], [-0.20], [0.30], [0.25], [-0.15], [0.40]], dtype=np.float32)
D6 = np.array([[0], [0], [0], [0], [0], [1]], dtype=bool)
R_US = np.array([0.10, 0.20, 0.00, 0.05, 0.30, 1.00], dtype=np.float32)      # the US's own reward at each step
R_USSR = np.array([-0.50, 0.00, 0.15, 0.00, 0.25, -1.00], dtype=np.float32)  # the USSR's own


def _sr6(r_us: np.ndarray = R_US, r_ussr: np.ndarray = R_USSR) -> np.ndarray:
    return np.stack([r_us, r_ussr])[:, :, None].astype(np.float32)


@pytest.mark.parametrize("lam", [1.0, 0.5])
def test_a_scripted_chain_with_interleaved_moves_gives_the_hand_computed_values(lam: float) -> None:
    adv, ret, _ = _pass(_buffer(P6, V6, D6, side_rewards=_sr6()), 0.0, US, lam)
    v = V6[:, 0]
    # US: its last decision (5) ends the game and collects that step's reward; 3 collects 3 and 4 (the USSR's step)
    # then bootstraps from V5; 0 collects 0, 1, 2.
    a5 = R_US[5] - v[5]
    a3 = R_US[3] + R_US[4] + v[5] - v[3] + lam * a5
    a0 = R_US[0] + R_US[1] + R_US[2] + v[3] - v[0] + lam * a3
    # USSR: 4 collects its own step and the end the US's step brought; 2 collects 2 and 3; 1 only its own step's 0.
    a4 = R_USSR[4] + R_USSR[5] - v[4]
    a2 = R_USSR[2] + R_USSR[3] + v[4] - v[2] + lam * a4
    a1 = R_USSR[1] + v[2] - v[1] + lam * a2
    want = np.array([a0, a1, a2, a3, a4, a5], dtype=np.float32)
    assert np.allclose(adv[:, 0], want, atol=1e-6)
    assert np.allclose(ret[:, 0], want + v, atol=1e-6)
    if lam == 1.0:
        # The realised return: every reward the side is paid from its decision to the end.
        for t, p in enumerate(P6[:, 0]):
            own = R_US if p == US else R_USSR
            assert ret[t, 0] == pytest.approx(float(own[t:].sum()), abs=1e-6)


def test_the_side_not_to_move_bootstraps_from_its_own_moment_without_its_rewards_again() -> None:
    """No end in the buffer; the US moves next. The USSR's last decision (3) bootstraps from its own last moment M,
    whose value already holds the rewards of step 3 and 4: neither is added. The US (to move) adds its step-4 reward
    and bootstraps from its own value past the buffer."""
    P = np.array([[US], [USSR], [US], [USSR], [US]], dtype=np.int8)
    V = np.array([[0.1], [0.2], [0.3], [-0.1], [0.05]], dtype=np.float32)
    D = np.zeros((5, 1), bool)
    r_us = np.array([0.0, 0.1, 0.2, 0.3, 0.4], np.float32)
    r_ussr = np.array([0.5, 0.6, 0.7, 0.8, 0.9], np.float32)
    M, V_END = -0.35, 0.6
    adv, ret, _ = _pass(_buffer(P, V, D, side_rewards=np.stack([r_us, r_ussr])[:, :, None]), V_END, US, 1.0,
                        last_side=np.array([[np.nan], [M]], np.float32))
    assert ret[3, 0] == pytest.approx(M)                                    # nothing of steps 3, 4 added
    assert ret[1, 0] == pytest.approx(r_ussr[1] + r_ussr[2] + M)            # = r1 + r2 + V3 at lambda 1, telescoped
    assert ret[4, 0] == pytest.approx(r_us[4] + V_END)
    assert ret[2, 0] == pytest.approx(r_us[2] + r_us[3] + r_us[4] + V_END)


# ---- (c) a reward moved within its open transition ----

def test_moving_a_reward_within_the_same_open_transition_changes_nothing() -> None:
    base = _pass(_buffer(P6, V6, D6, side_rewards=_sr6()), 0.0, US, 0.7)
    # The US's transition from its decision 0 is open over steps 0, 1, 2: its own step, then the USSR's two.
    for src, dst in ((1, 2), (0, 2), (2, 0)):
        r_us = R_US.copy()
        r_us[dst] += r_us[src]
        r_us[src] = 0.0
        moved = _pass(_buffer(P6, V6, D6, side_rewards=_sr6(r_us=r_us)), 0.0, US, 0.7)
        for a, b in zip(base, moved):
            assert np.allclose(a, b, atol=1e-7)
    # The USSR's transition from 4 is open over 4 and 5 (the US's step that ended the game).
    r_ussr = R_USSR.copy()
    r_ussr[5] += r_ussr[4]
    r_ussr[4] = 0.0
    moved = _pass(_buffer(P6, V6, D6, side_rewards=_sr6(r_ussr=r_ussr)), 0.0, US, 0.7)
    for a, b in zip(base, moved):
        assert np.allclose(a, b, atol=1e-7)
    # Moving it across the side's own decision is not neutral: it changes which transition is paid.
    r_us = R_US.copy()
    r_us[3] += r_us[2] + 0.5
    r_us[2] = -0.5
    assert not np.allclose(_pass(_buffer(P6, V6, D6, side_rewards=_sr6(r_us=r_us)), 0.0, US, 0.7)[0], base[0])


# ---- (d) the other side's rewards never enter a side's chain ----

def test_the_other_sides_rewards_never_enter_a_sides_chain() -> None:
    rng = np.random.default_rng(3)
    T, N = 40, 16
    players = rng.choice([US, USSR], size=(T, N)).astype(np.int8)
    dones = rng.random((T, N)) < 0.06
    values = rng.uniform(-0.8, 0.8, (T, N)).astype(np.float32)
    sr = rng.uniform(-0.3, 0.3, (2, T, N)).astype(np.float32)
    last_side = rng.uniform(-0.5, 0.5, (2, N)).astype(np.float32)
    base = _pass(_buffer(players, values, dones, side_rewards=sr), 0.2, USSR, 0.9, last_side)
    for q, code in ((0, US), (1, USSR)):
        other = sr.copy()
        other[1 - q] = rng.uniform(-5, 5, (T, N)).astype(np.float32)        # the other side's rewards, anything
        got = _pass(_buffer(players, values, dones, side_rewards=other), 0.2, USSR, 0.9, last_side)
        mine = players == code
        for a, b in zip(base, got):
            assert np.array_equal(a[mine], b[mine])
            assert not np.array_equal(a[~mine], b[~mine])


# ---- (e) the afterstate node, the last-moment bootstrap, the critic's targets, the faces ----

def test_with_a_perfect_critic_every_advantage_is_zero() -> None:
    """Every value the realised return from its moment, the step's own reward booked at its end: a decision's value
    is its rewards from its step on; the side to move at the end bootstraps from its own value; the other side from
    its last decision's moment, whose value is that decision's step reward and every later one. Then the plain and
    the node chain give 0 everywhere, at any lambda and lambda_opp -- the bootstrap counts no reward twice."""
    rng = np.random.default_rng(5)
    T, N = 30, 12
    players = rng.choice([US, USSR], size=(T, N)).astype(np.int8)
    players[0] = USSR                                       # each side decides at least once
    players[-1] = US                                        # the US moves again past the buffer
    dones = np.zeros((T, N), bool)
    sr = np.where(rng.random((2, T, N)) < 0.3, rng.uniform(-0.2, 0.2, (2, T, N)), 0.0).astype(np.float32)
    future = rng.uniform(-0.5, 0.5, (2, N)).astype(np.float64)                 # each side's return past the buffer
    tail = np.cumsum(sr[:, ::-1].astype(np.float64), axis=1)[:, ::-1] + future[:, None, :]   # from step t on
    values = np.where(players == US, tail[0], tail[1]).astype(np.float32)
    last_side = np.full((2, N), np.nan, np.float32)
    for e in range(N):
        t_last = int(np.flatnonzero(players[:, e] == USSR)[-1])
        last_side[1, e] = tail[1, t_last, e]               # the USSR's last moment holds step t_last on
    u = values.copy()                                       # a node at every decision: U = U_post = the moment's value
    node = (torch.from_numpy(u), torch.from_numpy(u.copy()), torch.full((N,), 0.6), torch.zeros(T, N),
            torch.zeros(T, N))
    for lam in (0.5, 1.0):
        adv, ret, nadv = _pass(_buffer(players, values, dones, side_rewards=sr), future[0].astype(np.float32), US, lam,
                               last_side, node)
        assert np.allclose(adv, 0.0, atol=2e-6) and np.allclose(nadv, 0.0, atol=2e-6)
        assert np.allclose(ret, values, atol=2e-6)


def test_the_node_takes_the_steps_reward_after_the_moment() -> None:
    """A US decision with a die: U the roll average, U_post the value after the roll that came. Its step's reward and
    the opponent's step's are booked after the moment, in the node's second term: A = (U - V) + lambda_opp
    (R + V_next - U_post + lambda A_next); at lambda_opp 1 that is the plain advantage less the roll's luck."""
    P = np.array([[US], [USSR], [US]], dtype=np.int8)
    V = np.array([[0.1], [0.2], [0.3]], dtype=np.float32)
    D = np.array([[0], [0], [1]], dtype=bool)
    r_us = np.array([0.25, 0.1, 0.5], np.float32)
    r_ussr = np.array([0.0, 0.0, -0.4], np.float32)
    nan = float("nan")
    U, UP = 0.42, 0.31
    u = np.array([[U], [nan], [nan]], np.float32)
    up = np.array([[UP], [nan], [nan]], np.float32)
    for lo in (1.0, 0.6):
        node = (torch.from_numpy(u), torch.from_numpy(up), torch.tensor([lo]), torch.zeros(3, 1), torch.zeros(3, 1))
        adv, _, nadv = _pass(_buffer(P, V, D, side_rewards=np.stack([r_us, r_ussr])[:, :, None]), 0.0, US, 0.8,
                             None, node)
        a2 = r_us[2] - V[2, 0]
        target0 = r_us[0] + r_us[1] + V[2, 0]
        assert adv[0, 0] == pytest.approx(target0 - V[0, 0] + 0.8 * a2)
        assert nadv[0, 0] == pytest.approx((U - V[0, 0]) + lo * ((target0 - UP) + 0.8 * a2))
        if lo == 1.0:
            assert nadv[0, 0] == pytest.approx(adv[0, 0] - (UP - U))


def test_the_afterstate_targets_add_each_sides_own_rewards_from_the_moments_step() -> None:
    """A moment in step t of side s: s's rewards from step t (booked at its end, after the moment) to its next
    decision, plus that decision's return; or through the end when the game ends first. Without side rewards the
    target is as before (the next return, or the clipped terminal reward)."""
    rets = np.array([[0.0], [0.0], [0.0], [0.7], [-0.6], [0.0]], np.float32)
    learner = np.ones((6, 1), bool)
    t = np.array([0, 1, 3, 4, 5])
    e = np.zeros(5, np.int64)
    side = np.array([US, USSR, US, USSR, US])
    rewards = np.where(D6, np.array([[1.0]]), 0.0).astype(np.float32)        # the US mover's terminal +1
    sr = _sr6()
    got, keep = next_decision_targets(t, e, side, P6, D6, rewards, rets, learner, sr)
    assert keep.all()
    want = [R_US[0] + R_US[1] + R_US[2] + rets[3, 0],          # US moment in step 0 -> its decision 3
            R_USSR[1] + rets[2, 0],                             # USSR moment in step 1 -> its decision 2
            R_US[3] + R_US[4] + rets[5, 0],                     # US moment in step 3 -> its decision 5
            R_USSR[4] + R_USSR[5],                              # USSR moment in step 4 -> the end at step 5
            R_US[5]]                                            # US moment in step 5 -> the end, that step's reward
    assert np.allclose(got, want, atol=1e-6)
    old, _ = next_decision_targets(t, e, side, P6, D6, rewards, rets, learner)
    assert np.allclose(old, [rets[3, 0], rets[2, 0], rets[5, 0], -1.0, 1.0])


def test_a_die_face_that_ends_the_game_is_worth_what_the_step_would_pay() -> None:
    r = RegionTargetedReward("all", learner_side=US, scale=10.0, num_envs=2, dense_share=1.0, per_side=True)
    r.pending_us[:] = [5.0, 0.0]                         # env 0: +5 for the US learner this step
    side_r = r.compute_side_rewards(np.array([US, USSR]), np.array([False, False]), np.zeros(2), np.zeros(2),
                                    np.zeros(2))
    assert side_r[0, 0] == pytest.approx(0.8 * 0.5) and side_r[1].tolist() == [0.0, 0.0]
    vals = r.terminal_face_values(np.array([0, 0, 0, 1, 0]), np.array([US, US, US, US, USSR]),
                                  np.array([1.0, -1.0, 0.0, 1.0, 1.0]))
    x = 0.5
    assert vals[0] == pytest.approx(0.8 * x + 0.2)                        # a win: the step's dense pay + the bonus
    assert vals[1] == pytest.approx(0.8 * x - 1.0 + (0.2 - 1.0) * 0.8 * x)   # a loss gives the share back
    assert vals[2] == pytest.approx(0.8 * x + (0.2 - 1.0) * 0.8 * x)
    assert vals[3] == pytest.approx(0.2)                                   # env 1: nothing scored, a bare win
    assert vals[4] == 0.0                                                  # the opponent's side is paid nothing
    rows = AfterstateRows(0, np.array([0, 1]), np.array([US, US], np.int8), np.array([1, 1], np.int8),
                          torch.zeros(2, 4))
    rows.face_row = np.array([0, 0, 1])
    rows.face_term = np.array([True, False, True])
    rows.face_res = np.array([1.0, 0.0, -1.0], np.float32)
    rows.face_prob = np.array([0.5, 0.5, 1.0], np.float32)
    remap_terminal_faces(rows, r.terminal_face_values)
    assert rows.face_res[0] == pytest.approx(0.8 * x + 0.2) and rows.face_res[1] == 0.0
    assert rows.face_res[2] == pytest.approx(-1.0)


# ---- the scoring-VP reward ----

def test_target_region_all_names_every_region_and_their_scoring_cards() -> None:
    assert parse_regions("all") == list(REGIONS)
    assert parse_regions("europe,asia") == ["europe", "asia"]
    for bad in ("", "europe,europe", "antarctica", "all,europe"):
        with pytest.raises(ValueError):
            parse_regions(bad)
    r = RegionTargetedReward("all", US, 18.0, 1)
    assert sorted(r.cards) == sorted(SCORING_CARDS) and r.region == "all"


def _finished(seed: int) -> Any:
    env = TsVectorizedEnv(num_envs=1, base_seed=seed, auto_reset=False)
    _, masks, _ = env.reset_all()
    rng = np.random.default_rng(seed)
    for _ in range(6000):
        st = env.runner.get_state(0)
        if ts.Engine.is_terminal(st):
            return st
        _, masks, _, _, _ = env.step(np.array([int(rng.choice(np.flatnonzero(np.asarray(masks)[0])))]))
    raise AssertionError("no finished game")


@pytest.mark.parametrize("seat", [US, USSR])
def test_paid_densely_the_games_total_is_the_region_exploiters(seat: int) -> None:
    """dense_share 1 pays 0.8 x the change in x at each scoring; a win adds 0.2, a loss -1 and gives back 0.8 of the
    VP part (0.2 of it kept), a draw gives back the same: the totals of dense_share 0.2 (the region exploiters')."""
    st = _finished(11)
    final = sum(final_scoring_vp_us(st, g) for g in REGIONS)
    for u in (float(seat), -float(seat), 0.0):
        totals = []
        for dense in (None, 1.0):
            r = RegionTargetedReward("all", seat, 10.0, 1, dense_share=dense, per_side=True)
            total, first = 0.0, None
            for vp in (4.0 * seat, -2.0 * seat, 9.0 * seat):
                r.pending_us[:] = [vp]
                got = r.compute_side_rewards(np.array([seat]), np.array([False]), np.zeros(1), np.zeros(1), np.zeros(1))
                assert got[1 if seat == US else 0, 0] == 0.0                  # the other side is paid nothing
                pay = float(got[0 if seat == US else 1, 0])
                first = pay if first is None else first
                total += pay
            if dense == 1.0:
                assert first == pytest.approx(0.8 * 0.4)
            got = r.compute_side_rewards(np.array([seat]), np.array([True]), np.array([u]), np.zeros(1), np.zeros(1),
                                         [st])
            total += float(got[0 if seat == US else 1, 0])
            totals.append(total)
        x = float(np.clip((11.0 * seat + final) * seat / 10.0, -1.0, 2.0))
        want = 0.2 + 0.8 * x if u == seat else (-1.0 if u == -seat else 0.0) + 0.2 * 0.8 * x
        assert totals[0] == pytest.approx(want, abs=1e-6) and totals[1] == pytest.approx(want, abs=1e-6)


def test_an_env_pays_each_side_its_own_and_records_each_games_scoring() -> None:
    r = RegionTargetedReward("all", learner_side=USSR, scale=20.0, num_envs=32, dense_share=1.0, per_side=True)
    env = TsVectorizedEnv(num_envs=32, base_seed=4, reward_calculator=r)
    r.attach(env.runner)
    _, masks, _ = env.reset_all()
    rng = np.random.default_rng(2)
    games: List[dict] = []
    paid = 0
    for _ in range(3000):
        movers = np.asarray(env.runner.get_decision_players())
        acts = np.array([int(rng.choice(np.flatnonzero(m))) for m in np.asarray(masks)])
        _, masks, rew, dones, info = env.step(acts)
        sr = info["side_rewards"]
        assert sr.shape == (2, 32) and np.all(sr[0] == 0.0)                    # the US (not the learner): nothing
        assert np.array_equal(rew, np.where(movers == US, sr[0], sr[1]).astype(np.float32))
        paid += int(np.count_nonzero(sr[1][~np.asarray(dones, bool)]))
        games += info["completed_episodes"]
        if len(games) >= 24:
            break
    assert paid > 0 and len(games) >= 24
    for g in games:
        assert {key for _stem, key in SCORE_STEMS} <= set(g)
        assert g["score_vp_learner_all"] == pytest.approx(sum(g[f"score_vp_learner_{k}"] for k in REGIONS))
    stats = summarize_opponent_episodes([{**g, "learner_seat": USSR} for g in games])
    assert "vs_opp_score_vp_europe" in stats and "vs_opp_opp_score_vp_all_learner_ussr" in stats


# ---- refusals ----

def test_a_per_side_reward_needs_per_player_gae_and_a_zero_sum_dense_one_is_still_refused() -> None:
    per_side = RegionTargetedReward("all", US, 18.0, 1, per_side=True)
    zero_sum = RegionTargetedReward("all", US, 18.0, 1)
    with pytest.raises(ValueError, match="per_side"):
        check_reward_form(per_side, False)
    with pytest.raises(ValueError, match="terminal-only"):
        check_reward_form(zero_sum, True)
    check_reward_form(per_side, True)
    check_reward_form(ZeroSumTerminalReward(), True)
    check_reward_form(zero_sum, False)
    with pytest.raises(RuntimeError):
        zero_sum.compute_side_rewards(np.array([US]), np.array([False]), np.zeros(1), np.zeros(1), np.zeros(1))


def test_the_buffer_refuses_side_rewards_outside_the_per_player_pass_and_a_step_without_them() -> None:
    P = np.array([[US], [USSR]], dtype=np.int8)
    buf = _buffer(P, np.zeros((2, 1), np.float32), np.zeros((2, 1), bool), side_rewards=np.zeros((2, 2, 1), np.float32))
    with pytest.raises(ValueError, match="per_player_gae"):
        buf.compute_gae(last_v_win=torch.zeros(1), last_v_vp=torch.zeros(1), last_players=torch.ones(1, dtype=torch.int8))
    buf.reset()
    with pytest.raises(ValueError, match="without side_rewards"):
        buf.add(obs=torch.zeros(1, OBS), masks=torch.ones(1, ACT, dtype=torch.uint8), actions=torch.zeros(1, dtype=torch.long),
                log_probs=torch.zeros(1), rewards=np.zeros(1, np.float32), dones=torch.zeros(1), values_win=torch.zeros(1),
                values_vp=torch.zeros(1), players=torch.ones(1, dtype=torch.int8))
