"""A pool must reject incompatible observations before inference, even at equal widths."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
import torch
import ts_engine as ts

from ai.models.ladder_net import create_ladder_net
from ai.training.nash_pg import NashPGTrainer
from ai.training.opponent_pool import OpponentPool, load_pool
from bindings.ts_env import TsVectorizedEnv, observe
from tests.training.test_ladder_tokens import SHALLOW


@pytest.mark.parametrize("features", [int(ts.OBS_FEATURE_HEADLINE_REVEAL), int(ts.OBS_FEATURE_OPS_BUDGET)])
def test_loaded_opponents_must_match_the_learner(tmp_path: Path, features: int) -> None:
    opponent = create_ladder_net("cpu", **SHALLOW, obs_features=0)
    path = tmp_path / "opponent.pt"
    torch.save(opponent.state_dict(), path)
    nets = load_pool([str(path)], torch.device("cpu"))
    with pytest.raises(ValueError, match="observation features"):
        OpponentPool(nets, 1, obs_features=features)


@pytest.mark.parametrize("group", ["self", "league"])
def test_added_members_are_checked_before_being_frozen(group: str) -> None:
    features = int(ts.OBS_FEATURE_HEADLINE_REVEAL)
    seed = create_ladder_net("cpu", **SHALLOW, obs_features=features)
    pool = OpponentPool([seed], 1, league_capacity=2, obs_features=features)
    wrong = create_ladder_net("cpu", **SHALLOW, obs_features=0)
    with pytest.raises(ValueError, match="observation features"):
        pool.add(wrong, 10, group=group)
    assert len(pool.nets) == 1
    assert wrong.training and all(p.requires_grad for p in wrong.parameters())
    pool.add(create_ladder_net("cpu", **SHALLOW, obs_features=features), 10, group=group)
    assert len(pool.nets) == 2


def test_mixed_seed_features_are_rejected() -> None:
    nets = [create_ladder_net("cpu", **SHALLOW, obs_features=f)
            for f in (0, int(ts.OBS_FEATURE_HEADLINE_REVEAL))]
    with pytest.raises(ValueError, match="observation features"):
        OpponentPool(nets, 1)


def test_direct_trainer_pool_assignment_is_checked_before_rollout() -> None:
    net = create_ladder_net("cpu", **SHALLOW, obs_features=int(ts.OBS_FEATURE_HEADLINE_REVEAL))
    env = TsVectorizedEnv(num_envs=1, base_seed=1)
    trainer = NashPGTrainer(net, env=env, num_envs=1, buffer_size=2, batch_size=2, device="cpu")
    trainer.opponent_pool = OpponentPool([create_ladder_net("cpu", **SHALLOW)], 1)
    before = env.runner.get_state(0).raw_bytes()
    with pytest.raises(ValueError, match="observation features"):
        trainer.collect_rollouts()
    assert env.runner.get_state(0).raw_bytes() == before


def test_a_fixed_opponent_may_differ_in_rule_bits_only_and_keeps_its_own_seat() -> None:
    reveal, gated = int(ts.OBS_FEATURE_HEADLINE_REVEAL), int(ts.OBS_FEATURE_OPP_EVENT_GATED)
    learner, opponent = reveal | gated, reveal
    pool = OpponentPool([create_ladder_net("cpu", **SHALLOW, obs_features=opponent)], 4, frac=1.0,
                        lock_learner_side=1, obs_features=learner, opponent_obs_features=opponent)
    us, ussr = pool.seat_features()
    assert us.tolist() == [learner] * 4 and ussr.tolist() == [opponent] * 4
    # A self-grown member would have the learner's bits, which this pool does not hold.
    with pytest.raises(ValueError, match="observation features"):
        pool.add(create_ladder_net("cpu", **SHALLOW, obs_features=learner), 10)


def test_rule_bit_opponents_need_a_locked_side_in_every_environment() -> None:
    reveal, gated = int(ts.OBS_FEATURE_HEADLINE_REVEAL), int(ts.OBS_FEATURE_OPP_EVENT_GATED)
    nets = [create_ladder_net("cpu", **SHALLOW, obs_features=reveal)]
    with pytest.raises(ValueError, match="locked"):
        OpponentPool(nets, 4, frac=1.0, obs_features=reveal | gated, opponent_obs_features=reveal)
    with pytest.raises(ValueError, match="locked"):
        OpponentPool(nets, 4, frac=0.5, lock_learner_side=1, obs_features=reveal | gated, opponent_obs_features=reveal)


def test_an_opponent_differing_in_observation_bits_is_still_refused() -> None:
    reveal = int(ts.OBS_FEATURE_HEADLINE_REVEAL)
    with pytest.raises(ValueError, match="observation bits"):
        OpponentPool([create_ladder_net("cpu", **SHALLOW, obs_features=0)], 4, frac=1.0, lock_learner_side=1,
                     obs_features=reveal, opponent_obs_features=0)


# The per-seat exploiters of R185 from J1 / B6 (2026-11-28): an A8 learner reading 0x4 (+ the rule bit opp_event_gated)
# or 0xc against R185's 0x380c, which reads three more observation bits. Each seat is observed in its own set.
_REVEAL, _GATED = int(ts.OBS_FEATURE_HEADLINE_REVEAL), int(ts.OBS_FEATURE_OPP_EVENT_GATED)
_R185_BITS = (_REVEAL | _GATED | int(ts.OBS_FEATURE_UNCAPPED_DEFICIT) | int(ts.OBS_FEATURE_HONEST_CONTEXT)
              | int(ts.OBS_FEATURE_RELATIVE_EFFECTS))


def test_an_opponent_in_its_own_observation_bits_is_seated_in_its_own_set() -> None:
    pool = OpponentPool([create_ladder_net("cpu", **SHALLOW, obs_features=_R185_BITS)], 4, frac=1.0,
                        lock_learner_side=-1, obs_features=_REVEAL, opponent_obs_features=_R185_BITS,
                        opponent_own_view=True)
    us, ussr = pool.seat_features()
    assert us.tolist() == [_R185_BITS] * 4 and ussr.tolist() == [_REVEAL] * 4
    assert pool.observation_bits_differ == _R185_BITS & ~_REVEAL & ~int(ts.OBS_FEATURES_RULES)
    with pytest.raises(ValueError, match="observation features"):       # never a member in the learner's bits
        pool.add(create_ladder_net("cpu", **SHALLOW, obs_features=_REVEAL), 10)
    with pytest.raises(ValueError, match="locked"):
        OpponentPool([create_ladder_net("cpu", **SHALLOW, obs_features=_R185_BITS)], 4, frac=0.5,
                     lock_learner_side=-1, obs_features=_REVEAL, opponent_obs_features=_R185_BITS,
                     opponent_own_view=True)


def _own_view_trainer(learner_bits: int, opponent_bits: int, side: int, **kw: Any) -> NashPGTrainer:
    torch.manual_seed(0)
    n = 6
    learner = create_ladder_net("cpu", **SHALLOW, obs_features=learner_bits)
    opponent = create_ladder_net("cpu", **SHALLOW, obs_features=opponent_bits)
    args: Dict[str, Any] = dict(env=TsVectorizedEnv(num_envs=n, base_seed=11), num_envs=n, buffer_size=64,
                                batch_size=128, lr=1e-4, cuda_graphs=False, device=torch.device("cpu"),
                                per_player_gae=True, afterstate_value_coef=1.0, afterstate_frac=1.0,
                                predeal_value_coef=1.0, adv_norm_learner_only=True, update_learner_rows_only=True)
    args.update(kw)
    trainer = NashPGTrainer(learner, **args)
    trainer.opponent_pool = OpponentPool([opponent], n, frac=1.0, lock_learner_side=side, obs_features=learner_bits,
                                         opponent_obs_features=opponent_bits, opponent_own_view=True)
    trainer.seat_env(*trainer.opponent_pool.seat_features())
    return trainer


def test_own_view_needs_per_player_gae_and_the_learner_rows_update() -> None:
    trainer = _own_view_trainer(_REVEAL | _GATED, _R185_BITS, 1, update_learner_rows_only=False)
    before = trainer.env.runner.get_state(0).raw_bytes()
    with pytest.raises(ValueError, match="--update-learner-rows-only"):
        trainer.collect_rollouts()
    assert trainer.env.runner.get_state(0).raw_bytes() == before


def test_own_view_refuses_an_env_not_seated_as_the_pool_says() -> None:
    trainer = _own_view_trainer(_REVEAL | _GATED, _R185_BITS, 1)
    trainer.env.set_obs_features(_REVEAL | _GATED, _REVEAL | _GATED)
    with pytest.raises(ValueError, match="seat each side"):
        trainer.collect_rollouts()


@pytest.mark.parametrize("side", [1, -1])
def test_a_seat_locked_run_with_mixed_bits_observes_and_rules_each_seat_in_its_own_set(side: int) -> None:
    """J1's case: the learner reads headline_reveal alone (no opp_event_gated), R185 0x380c. Every row a network is fed
    is the observation its seat has in its own set, and each seat plays its own rule bits; the update then runs."""
    learner_bits = _REVEAL
    trainer = _own_view_trainer(learner_bits, _R185_BITS, side)
    env = trainer.env
    real_step = env.step
    seen = {"learner": 0, "opponent": 0, "opponent_views_differ": 0}

    def checked_step(actions: Any, **kw: Any) -> Any:
        dp = np.asarray(env.runner.get_decision_players())
        for i in range(env.num_envs):
            if int(dp[i]) == 0:
                continue
            st = env.runner.get_state(i)
            p = ts.Player.US if int(dp[i]) > 0 else ts.Player.USSR
            mine = int(dp[i]) == side
            bits = learner_bits if mine else _R185_BITS
            np.testing.assert_array_equal(np.asarray(trainer._obs_np)[i], observe(st, p, bits))
            # Each seat plays the rule bits of its own set: R185's seat opp_event_gated, the learner's not.
            for q, q_bits in ((ts.Player.US, learner_bits if side == 1 else _R185_BITS),
                              (ts.Player.USSR, learner_bits if side == -1 else _R185_BITS)):
                assert st.seat_plays_rule(q, _GATED) == bool(q_bits & _GATED)
            seen["learner" if mine else "opponent"] += 1
            if not mine and not np.array_equal(observe(st, p, bits), observe(st, p, learner_bits)):
                seen["opponent_views_differ"] += 1
        return real_step(actions, **kw)

    env.step = checked_step  # type: ignore[method-assign]
    trainer.collect_rollouts()
    assert seen["learner"] > 0 and seen["opponent"] > 0
    assert seen["opponent_views_differ"] > 0, "no opponent row whose view differs: the test has no power"
    stats = trainer.train_step()
    assert np.isfinite(float(stats["policy_loss"]))
