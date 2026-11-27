"""Seat-true fixed pool members (--opponent-seat; owner, 2026-11-27, the absorption arm).

A share of the main's games goes to fixed members that play ONE seat only -- one side's network of a
--ladder-side-nets run trained alone (A41, tools/scripts/extract_side_net.py), never asked to play the seat it was
never trained in --, the learner always the other seat. The two side networks are independent models (owner): in those
games only the learner's own seat's rows train it, and the learner's other-seat network sees self-play alone."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pytest
import torch

from ai.models.ladder_net import LadderNet, create_ladder_net
from ai.training.generic_trainer import fixed_member_seats
from ai.training.nash_pg import NashPGTrainer
from ai.training.opponent_games import ResultSmoother, opponent_iteration_stats
from ai.training.opponent_pool import OpponentPool
from bindings.ts_env import TsVectorizedEnv
from tests.training.test_side_split import CFG

NUM_ENVS = 8


def _member(seed: int) -> LadderNet:
    """One side's network alone: a plain LadderNet (an A41)."""
    torch.manual_seed(seed)
    return create_ladder_net("cpu", **CFG).eval()


def _pool(nets: List[Any], frac: float = 0.5, **kw: Any) -> OpponentPool:
    args: Dict[str, Any] = dict(num_envs=NUM_ENVS, frac=frac, seed=3, lock_learner_side=1,
                                seats=[-1] * len(nets), per_game_own=True)
    args.update(kw)
    return OpponentPool(nets, **args)


def _check(**kw: Any) -> Any:
    args: Dict[str, Any] = dict(opponent_checkpoints=["a.pt", "b.pt"], opponent_seat="ussr", opponent_lock_side=None,
                                opponent_frac=0.15, opponent_self_pool=False, league_dirs=None, seat_balance=False,
                                opponent_fixed_env_sides=False)
    args.update(kw)
    return fixed_member_seats(**args)


def test_the_seat_seats_every_member_and_refuses_what_would_add_or_reseat_one() -> None:
    assert _check() == [-1, -1]
    assert _check(opponent_seat="us") == [1, 1]
    assert _check(opponent_seat=None) is None
    for kw, needle in ((dict(opponent_self_pool=True), "--opponent-self-pool"),
                       (dict(league_dirs=["x"]), "--league-dirs"),
                       (dict(opponent_lock_side="us"), "--opponent-lock-side"),
                       (dict(seat_balance=True), "--seat-balance"),
                       (dict(opponent_fixed_env_sides=True), "--opponent-fixed-env-sides"),
                       (dict(opponent_frac=0.0), "--opponent-frac"),
                       (dict(opponent_checkpoints=[]), "--opponent-checkpoints")):
        with pytest.raises(ValueError, match=needle):
            _check(**kw)


def test_a_side_only_member_plays_its_own_seat_or_is_refused(tmp_path: Any) -> None:
    """The weights of one side's network alone are a plain LadderNet's; its run's resume states say which side."""
    run = tmp_path / "run"
    run.mkdir()
    torch.save({"model_state_dict": {}, "side_only": "ussr"}, str(run / "resume_100steps.pt"))
    member = str(run / "swa_1-2M.pt")
    assert _check(opponent_checkpoints=[member]) == [-1]
    assert _check(opponent_checkpoints=[member], opponent_seat=None, opponent_lock_side="us") is None
    for kw in (dict(opponent_seat="us"), dict(opponent_seat=None),
               dict(opponent_seat=None, opponent_lock_side="ussr")):
        with pytest.raises(ValueError, match="ussr network of a --ladder-side-nets run trained alone"):
            _check(opponent_checkpoints=[member], **kw)


def test_seated_members_need_the_learner_locked_to_the_other_seat() -> None:
    nets = [_member(1), _member(2)]
    with pytest.raises(ValueError, match="seated own-pool members"):
        _pool(nets, lock_learner_side=None)
    with pytest.raises(ValueError, match="seated own-pool members"):
        _pool(nets, lock_learner_side=-1)
    with pytest.raises(ValueError, match="seated own-pool members"):
        _pool(nets, seats=[-1, 1])
    with pytest.raises(ValueError, match="seated own-pool members"):
        _pool(nets, seats=[-1, None])


def test_each_game_has_one_member_in_its_seat_drawn_evenly() -> None:
    pool = _pool([_member(1), _member(2)], frac=1.0)
    counts = {oid: 0 for oid in pool.ids}
    for g in range(4000):
        env = g % NUM_ENVS
        pool.start_iteration()
        assert int(pool.learner_side[env]) == 1
        oid = int(pool.env_member[env])
        counts[oid] += 1
        pool.on_episode_end(env, victory_points=5.0 if g % 3 else -5.0)
    assert all(int(x) >= 0 for x in pool.env_member)
    assert abs(counts[0] - counts[1]) < 200, counts
    st = pool.stats()
    assert st["opp_wrong_seat_games"] == 0.0 and st["opp_pool_size"] == 2.0
    assert st["opp_m0_games"] > 0 and 0.55 < st["opp_m0_win_rate"] < 0.75   # the learner (US) wins 2 in 3
    # The learner in the US seat, the members in the USSR's, in every mixed env.
    assert (pool.learner_acts(np.full(NUM_ENVS, 1)) == True).all()           # noqa: E712
    assert not pool.learner_acts(np.full(NUM_ENVS, -1)).any()


def test_per_member_results_are_reported() -> None:
    eps = [{"learner_seat": 1, "winner": "US", "ending_reason": "20vp", "victory_points": 20, "opponent_member": 0},
           {"learner_seat": 1, "winner": "USSR", "ending_reason": "20vp", "victory_points": -20, "opponent_member": 1},
           {"learner_seat": 1, "winner": "US", "ending_reason": "20vp", "victory_points": 12, "opponent_member": 1}]
    sm = ResultSmoother(memory_games=100.0)
    s = opponent_iteration_stats(eps, sm)
    assert s["vs_opp_m0_games"] == 1.0 and s["vs_opp_m0_win_rate"] == 1.0
    assert s["vs_opp_m1_games"] == 2.0 and s["vs_opp_m1_win_rate"] == 0.5 and s["vs_opp_m1_mean_vp"] == -4.0
    assert s["vs_opp_m1_win_rate_ema"] == 0.5
    s2 = opponent_iteration_stats([{**eps[1]}] * 10, sm)
    assert s2["vs_opp_m1_win_rate_ema"] == pytest.approx(0.45)
    assert s2["vs_opp_m0_win_rate_ema"] == 1.0 and "vs_opp_m0_games" not in s2


def _trainer(rows_only: bool) -> NashPGTrainer:
    torch.manual_seed(0)
    net = create_ladder_net("cpu", **{**CFG, "side_nets": True})
    t = NashPGTrainer(active_net=net, env=TsVectorizedEnv(num_envs=NUM_ENVS, base_seed=7), num_envs=NUM_ENVS,
                      buffer_size=48, batch_size=96, lr=3e-4, eta=0.1, ref_update_freq=500, cuda_graphs=False,
                      device=torch.device("cpu"), per_player_gae=True, afterstate_value_coef=1.0, afterstate_frac=1.0,
                      afterstate_advantage=True, predeal_value_coef=1.0, side_independent_update=True,
                      adv_norm_learner_only=rows_only, update_learner_rows_only=rows_only, zero_avoid_coef=0.01)
    t.opponent_pool = _pool([_member(1), _member(2)], frac=0.5)
    return t


def _step(rows_only: bool, corrupt: bool) -> tuple:
    """One rollout and update; with `corrupt`, every advantage, return and behaviour log-prob of the member games (the
    mixed envs: the learner's US rows and the member's USSR rows alike) is replaced by noise before the update reads
    it -- before the advantages are normalised, so the normalisation's statistics are covered too."""
    t = _trainer(rows_only)
    buf = t.buffer
    mixed = torch.from_numpy(np.flatnonzero(t.opponent_pool.is_mixed))  # type: ignore[union-attr]
    orig = buf.normalise_advantages

    def noisy() -> None:
        if corrupt:
            g = torch.Generator().manual_seed(5)
            shape = (buf.buffer_size, int(mixed.numel()))
            buf.advantages[:, mixed] = 3.0 * torch.randn(shape, generator=g)
            buf.returns_win[:, mixed] = 2.0 * torch.rand(shape, generator=g) - 1.0
            buf.returns_vp[:, mixed] = 10.0 * torch.randn(shape, generator=g)
            buf.log_probs[:, mixed] = buf.log_probs[:, mixed] - torch.rand(shape, generator=g)
        orig()

    buf.normalise_advantages = noisy        # type: ignore[method-assign]
    torch.manual_seed(11)
    np.random.seed(11)
    t.collect_rollouts()
    learner = buf.learner > 0.5
    # The member games: the learner always US, the member always USSR; self-play is every row the learner's.
    m = mixed
    assert bool((buf.players[:, m][learner[:, m]] == 1).all())
    assert bool((buf.players[:, m][~learner[:, m]] == -1).all())
    assert bool((~learner[:, m]).any()) and bool(learner[:, ~t.opponent_pool.is_mixed].all())  # type: ignore[union-attr]
    torch.manual_seed(12)
    t.train_step()
    sd = {k: v.detach().clone() for k, v in t.active_net.named_parameters()}
    return ({k: v for k, v in sd.items() if not k.startswith("ussr_net.")},
            {k: v for k, v in sd.items() if k.startswith("ussr_net.")})


def _max_diff(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]) -> float:
    return max(float((a[k] - b[k]).abs().max()) for k in a)


@pytest.mark.parametrize("rows_only", [True, False])
def test_the_learners_ussr_network_takes_nothing_from_member_games(rows_only: bool) -> None:
    """With --update-learner-rows-only (and the --adv-norm-learner-only it needs) under --side-independent-update and
    --per-player-gae, the learner's USSR network's update is the same whatever the member games hold; its US network's
    is not (the learner's US rows there train it). Without the option the member's USSR rows reach the learner's USSR
    network (the value loss, the KL to pi_ref, the advantage statistics), so it would be trained on another network's
    play -- the control that shows the test can fail.

    Two identical CPU updates already differ by ~3e-7 (threaded reductions), so "the same" is within 1e-5 against a
    corrupted US update's ~1e-2."""
    us_a, ussr_a = _step(rows_only, corrupt=False)
    us_b, ussr_b = _step(rows_only, corrupt=True)
    assert _max_diff(us_a, us_b) > 1e-3, "the corruption must reach the US network's update"
    if rows_only:
        assert _max_diff(ussr_a, ussr_b) < 1e-5
    else:
        assert _max_diff(ussr_a, ussr_b) > 1e-3
