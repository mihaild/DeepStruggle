"""The learner's games against an opponent, and the training statistics of a run that has one (owner, 2026-11-26:
"TensorBoard for the per-side exploiter is broken -- it doesn't show winrate and result split. Make sure it shows,
and that it takes statistics only from the training side").

What must hold: with an opponent (a pool, a fixed exploit target at --opponent-frac 1.0, seat-locked or both seats),
every game the learner played against it is counted, from the learner's side and under the seat it played; the
self-play statistics keep only self-play games; the per-seat advantage, critic, clip-fraction and KL figures read the
learner's own rows only; and a run without an opponent reports exactly what it did before."""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
import torch

from ai.training import opponent_games
from ai.training.generic_trainer import TensorBoardLogger, _tb_tag
from ai.training.nash_pg import NashPGTrainer
from ai.training.opponent_games import (ResultSmoother, opponent_iteration_stats,
                                        summarize_opponent_episodes)
from ai.training.opponent_pool import OpponentPool
from bindings.ts_env import ENDING_REASON_KEYS, TsVectorizedEnv
from tests.training.test_update_learner_rows_only import _net


def _ep(seat: int, winner: str, reason: str, vp: int, turn: int = 7, env: int = 0) -> Dict[str, Any]:
    return {"env_idx": env, "winner": winner, "ending_reason": reason, "victory_points": vp, "turn": turn,
            "ply": 10 * turn, "learner_seat": seat, "start_turn": 1}


#: The learner as US: won by 20 VP and by final scoring, lost by its own DEFCON 1, drew once.
US_GAMES = [_ep(1, "US", "20vp", 20, turn=6), _ep(1, "US", "final_scoring", 4, turn=10),
            _ep(1, "USSR", "defcon1_self", -3, turn=4), _ep(1, "DRAW", "final_scoring", 0, turn=10)]
#: The learner as USSR: won by Europe Control and by the US setting off DEFCON 1, lost by wargames.
USSR_GAMES = [_ep(-1, "USSR", "europe_control", -5, turn=5), _ep(-1, "USSR", "defcon1_self", 2, turn=3),
              _ep(-1, "US", "wargames", 6, turn=8)]


def test_the_learner_as_us_is_counted_from_its_side() -> None:
    s = summarize_opponent_episodes(US_GAMES, seats_seen=[1])
    for sfx in ("", "_learner_us"):
        assert s[f"vs_opp_games{sfx}"] == 4
        assert s[f"vs_opp_win_rate{sfx}"] == 0.5
        assert s[f"vs_opp_draw_rate{sfx}"] == 0.25
        assert s[f"vs_opp_loss_rate{sfx}"] == 0.25
        assert s[f"vs_opp_win_by_20vp{sfx}"] == 0.25
        assert s[f"vs_opp_win_by_final_scoring{sfx}"] == 0.25
        assert s[f"vs_opp_loss_by_defcon1_self{sfx}"] == 0.25       # the learner set off DEFCON 1 itself
        assert s[f"vs_opp_loss_by_defcon1{sfx}"] == 0.25
        assert s[f"vs_opp_win_by_defcon1{sfx}"] == 0.0
        assert s[f"vs_opp_mean_vp{sfx}"] == pytest.approx((20 + 4 - 3 + 0) / 4)
        assert s[f"vs_opp_mean_vp_margin{sfx}"] == pytest.approx((20 + 4 + 3 + 0) / 4)
        assert s[f"vs_opp_mean_turn{sfx}"] == pytest.approx(7.5)
    # A seat the learner never played reports nothing at all, not a flat 0.
    assert not [k for k in s if k.endswith("_learner_ussr")]


def test_the_learner_as_ussr_is_counted_from_its_side() -> None:
    s = summarize_opponent_episodes(USSR_GAMES, seats_seen=[-1])
    sfx = "_learner_ussr"
    assert s[f"vs_opp_games{sfx}"] == 3
    assert s[f"vs_opp_win_rate{sfx}"] == pytest.approx(2 / 3)
    assert s[f"vs_opp_loss_rate{sfx}"] == pytest.approx(1 / 3)
    assert s[f"vs_opp_win_by_europe_control{sfx}"] == pytest.approx(1 / 3)
    assert s[f"vs_opp_win_by_defcon1_self{sfx}"] == pytest.approx(1 / 3)  # the US (the loser) set it off
    assert s[f"vs_opp_loss_by_wargames{sfx}"] == pytest.approx(1 / 3)
    # VP from the USSR's side: -5 and +2 US-positive are +5 and -2 for it; +6 is -6.
    assert s[f"vs_opp_mean_vp{sfx}"] == pytest.approx((5 - 2 - 6) / 3)
    assert not [k for k in s if k.endswith("_learner_us")]


def test_both_seats_split_by_the_seat_the_learner_played() -> None:
    s = summarize_opponent_episodes(US_GAMES + USSR_GAMES, seats_seen=[1, -1])
    assert s["vs_opp_games"] == 7
    assert s["vs_opp_games_learner_us"] == 4 and s["vs_opp_games_learner_ussr"] == 3
    assert s["vs_opp_win_rate"] == pytest.approx(4 / 7)
    assert s["vs_opp_win_rate_learner_us"] == 0.5
    assert s["vs_opp_win_rate_learner_ussr"] == pytest.approx(2 / 3)
    for sfx in ("", "_learner_us", "_learner_ussr"):
        wins = sum(s[f"vs_opp_win_by_{k}{sfx}"] for k in ENDING_REASON_KEYS)
        losses = sum(s[f"vs_opp_loss_by_{k}{sfx}"] for k in ENDING_REASON_KEYS)
        assert wins == pytest.approx(s[f"vs_opp_win_rate{sfx}"])
        assert losses == pytest.approx(s[f"vs_opp_loss_rate{sfx}"])
        assert (s[f"vs_opp_win_rate{sfx}"] + s[f"vs_opp_draw_rate{sfx}"] + s[f"vs_opp_loss_rate{sfx}"]
                == pytest.approx(1.0))


def test_the_target_ending_win_rate() -> None:
    s = summarize_opponent_episodes(US_GAMES + USSR_GAMES, target_endings=["20vp", "defcon"], seats_seen=[1, -1])
    assert s["vs_opp_target_win_rate_learner_us"] == 0.25          # the 20 VP win; final scoring is not a target
    assert s["vs_opp_target_win_rate_learner_ussr"] == pytest.approx(1 / 3)   # the win at DEFCON 1
    assert s["vs_opp_target_win_rate"] == pytest.approx(2 / 7)
    assert "vs_opp_target_win_rate" not in summarize_opponent_episodes(US_GAMES)


def test_an_iteration_without_games_holds_back_everything_but_the_counts() -> None:
    s = summarize_opponent_episodes([], seats_seen=[-1])
    assert s == {"vs_opp_games": 0.0, "vs_opp_games_learner_ussr": 0.0}


def test_an_episode_without_a_learner_seat_is_refused() -> None:
    with pytest.raises(ValueError, match="learner seat"):
        summarize_opponent_episodes([{**US_GAMES[0], "learner_seat": 0}])


def test_the_smoothed_win_rate_remembers_about_its_games() -> None:
    sm = ResultSmoother(memory_games=100.0)
    first = opponent_iteration_stats([_ep(-1, "USSR", "20vp", -20)] * 10, sm)
    assert first["vs_opp_win_rate"] == 1.0 and first["vs_opp_win_rate_ema"] == 1.0   # the first sets it
    second = opponent_iteration_stats([_ep(-1, "US", "20vp", 20)] * 10, sm)
    assert second["vs_opp_win_rate"] == 0.0
    assert second["vs_opp_win_rate_ema_learner_ussr"] == pytest.approx(0.9)          # 10 of 100 games' memory
    third = opponent_iteration_stats([], sm)
    assert third["vs_opp_win_rate_ema_learner_ussr"] == pytest.approx(0.9)           # held, not decayed
    assert "vs_opp_win_rate_learner_ussr" not in third and third["vs_opp_games_learner_ussr"] == 0.0
    assert "vs_opp_win_rate_ema_learner_us" not in third


def test_every_vs_opponent_key_charts_under_vs_opponent_with_one_line_per_seat(tmp_path: Any) -> None:
    s = opponent_iteration_stats(US_GAMES + USSR_GAMES, ResultSmoother(), target_endings=["20vp"])
    assert {k[len("vs_opp_"):].removesuffix("_learner_us").removesuffix("_learner_ussr") for k in s} \
        <= set(opponent_games.STEMS)
    tb = TensorBoardLogger(str(tmp_path / "tb"))
    assert tb.active, "tensorboard (requirements.txt) is needed to check where the lines are written"
    assert not (tmp_path / "tb" / "learner_us").exists()   # opened on first use only
    for key in s:
        writer, base, _sfx = tb._writer_for(key)
        assert _tb_tag(base).startswith("vs_opponent/"), key
        expect = (tb.side_writers["learner_us"] if key.endswith("_learner_us")
                  else tb.side_writers["learner_ussr"] if key.endswith("_learner_ussr") else tb.writer)
        assert writer is expect, key
    tb.log_metrics(s, step=1)
    tb.close()
    assert (tmp_path / "tb" / "learner_us").is_dir() and (tmp_path / "tb" / "learner_ussr").is_dir()


# ---- the trainer: a fixed opponent on a real (tiny, CPU) rollout ---------------------------------------------------

def _trainer(update_learner_rows_only: bool = False, **kw: Any) -> NashPGTrainer:
    torch.manual_seed(5)
    np.random.seed(5)
    args: Dict[str, Any] = dict(active_net=_net(), env=TsVectorizedEnv(num_envs=8, base_seed=7), num_envs=8,
                                buffer_size=96, batch_size=192, lr=3e-4, eta=0.1, ref_update_freq=500,
                                cuda_graphs=False, device=torch.device("cpu"), per_player_gae=True,
                                afterstate_value_coef=1.0, afterstate_frac=1.0,
                                adv_norm_learner_only=True, update_learner_rows_only=update_learner_rows_only)
    args.update(kw)
    return NashPGTrainer(**args)


def _with_pool(t: NashPGTrainer, frac: float, lock: Optional[int],
               seat_balance: bool = False) -> List[Tuple[int, int, bool]]:
    """Attach a pool of one frozen copy; returns the (env, learner side, mixed) the pool held as each game ended,
    read inside on_episode_end before it redraws them -- the record the trainer's own must match."""
    t.opponent_pool = OpponentPool([copy.deepcopy(t.active_net).eval()], num_envs=8, frac=frac, seed=3,
                                   lock_learner_side=lock, seat_balance=seat_balance)
    seen: List[Tuple[int, int, bool]] = []
    pool = t.opponent_pool
    orig = pool.on_episode_end

    def spy(env_index: int, victory_points: Optional[float] = None) -> None:
        seen.append((int(env_index), int(pool.learner_side[env_index]), bool(pool.is_mixed[env_index])))
        orig(env_index, victory_points=victory_points)

    pool.on_episode_end = spy  # type: ignore[method-assign]
    return seen


def _roll(t: NashPGTrainer, games: int = 6, max_rollouts: int = 12) -> Tuple[List[Dict[str, Any]],
                                                                             List[Dict[str, Any]], Dict[str, Any]]:
    """Rollouts until `games` games finished; (self-play episodes, opponent episodes, the last rollout's metrics)."""
    sp: List[Dict[str, Any]] = []
    vs: List[Dict[str, Any]] = []
    m: Dict[str, Any] = {}
    for _ in range(max_rollouts):
        m = t.collect_rollouts()
        sp += m["completed_episodes"]
        vs += m.get("opponent_episodes", [])
        if len(sp) + len(vs) >= games:
            break
    assert len(sp) + len(vs) >= games, "the rollouts finished too few games to test anything"
    return sp, vs, m


@pytest.mark.parametrize("lock", [-1, 1, None], ids=["learner_ussr", "learner_us", "both_seats"])
def test_a_fixed_opponents_games_are_the_learners_under_the_seat_it_played(lock: Optional[int]) -> None:
    t = _trainer()
    seen = _with_pool(t, frac=1.0, lock=lock)
    sp, vs, _m = _roll(t)
    assert sp == [], "no game at --opponent-frac 1.0 is self-play"
    assert len(vs) == len(seen)
    # Each game under the seat the pool had the learner in as it ended (not the one drawn for the next game).
    assert sorted((int(e["env_idx"]), int(e["learner_seat"])) for e in vs) == sorted((e, s) for e, s, _ in seen)
    if lock is not None:
        assert {int(e["learner_seat"]) for e in vs} == {lock}
    s = opponent_iteration_stats(vs, ResultSmoother())
    assert s["vs_opp_games"] == len(vs)
    for seat, sfx, _run in opponent_games.SEATS:
        n = sum(1 for e in vs if int(e["learner_seat"]) == seat)
        assert s.get(f"vs_opp_games{sfx}", 0.0) == n


@pytest.mark.parametrize("seat_balance", [False, True])
def test_a_mixed_run_reports_self_play_and_the_opponents_games_apart(seat_balance: bool) -> None:
    """Under seat balance the pool redraws whether an env is mixed as its game ends: the game is still filed under
    the kind it was played as (it used to take the next game's)."""
    t = _trainer()
    seen = _with_pool(t, frac=0.5, lock=None, seat_balance=seat_balance)
    sp, vs, _m = _roll(t, games=10)
    mixed = [(e, s) for e, s, mx in seen if mx]
    assert sorted((int(e["env_idx"]), int(e["learner_seat"])) for e in vs) == sorted(mixed)
    assert sorted(int(e["env_idx"]) for e in sp) == sorted(e for e, _s, mx in seen if not mx)
    assert all("learner_seat" not in e for e in sp)


@pytest.mark.parametrize("rows_only", [True, False])
def test_the_per_seat_statistics_read_the_learners_rows_only(rows_only: bool) -> None:
    """A USSR-locked exploiter: the advantage, critic, clip and KL figures are the learner's USSR rows; the US seat,
    which only the opponent plays, has none -- absent, not a figure made of the opponent's rows."""
    t = _trainer(update_learner_rows_only=rows_only)
    _with_pool(t, frac=1.0, lock=-1)
    m = t.collect_rollouts()
    learner = t.buffer.learner.reshape(-1) > 0.5
    players = t.buffer.players.reshape(-1)
    assert bool((~learner).any()), "the opponent must have rows for this to test anything"
    assert m["adv_n_ussr"] == float(int((learner & (players == -1)).sum()))
    assert m["adv_n_ussr"] == m["adv_learner_n_ussr"] and m["adv_mean_ussr"] == m["adv_learner_mean_ussr"]
    for key in ("adv_n_us", "adv_mean_us", "adv_std_us", "adv_learner_n_us", "explained_variance_us", "entropy_us"):
        assert key not in m, key
    assert "explained_variance_ussr" in m
    u = t.train_step()
    for key in ("clip_frac_us", "kl_div_us", "approx_kl_us", "kl_stop_frac_us"):
        assert key not in u, key
    assert u["clip_frac"] == pytest.approx(u["clip_frac_ussr"])
    assert u["kl_div"] == pytest.approx(u["kl_div_ussr"])


def test_without_an_opponent_nothing_changes() -> None:
    """Self-play: no opponent episodes, no per-seat learner figures, and the per-seat advantages over every row."""
    t = _trainer()
    assert not t.has_opponent
    m = t.collect_rollouts()
    assert "opponent_episodes" not in m
    side = t.buffer.side_advantage
    for tag in ("us", "ussr"):
        assert m[f"adv_mean_{tag}"] == side[tag]["mean"] and m[f"adv_n_{tag}"] == float(side[tag]["n"])
        assert f"explained_variance_{tag}" not in m
    u = t.train_step()
    for key in ("clip_frac_us", "clip_frac_ussr", "kl_div_us", "kl_div_ussr"):
        assert key not in u, key
    assert "approx_kl_us" in u and "approx_kl_ussr" in u
