"""P59's second arm: the opponent's next card play (J2) and its hidden hand (J3), training-only heads.

The targets come from the rollout itself (the next card) and from the engine (the true hand); the heads read the trunk
and nothing reads them back, so the policy and the value are those of a network without them; each side's head learns
from its own side's rows alone.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import torch

import ts_engine as ts

from ai.models.ladder_net import LadderNet, create_ladder_net, ladder_config_from_state_dict
from ai.training.nash_pg import NashPGTrainer, side_mean
from ai.training.opponent_heads import OpponentTargets, hidden_pool, opponent_head_losses
from bindings.ts_env import TsVectorizedEnv
from tests.training.test_side_split import CFG

A40 = (int(ts.OBS_FEATURE_HEADLINE_REVEAL) | int(ts.OBS_FEATURE_OPP_EVENT_GATED) | int(ts.OBS_FEATURE_UNCAPPED_DEFICIT)
       | int(ts.OBS_FEATURE_HONEST_CONTEXT) | int(ts.OBS_FEATURE_RELATIVE_EFFECTS))
HEADS: Dict[str, Any] = {"opp_card_aux": True, "opp_hand_aux": True}


def _net(seed: int = 0, **over: Any) -> LadderNet:
    torch.manual_seed(seed)
    return create_ladder_net("cpu", **{**CFG, "side_nets": True, "obs_features": A40, **over})


def test_the_targets_are_the_opponents_next_card_and_its_hand() -> None:
    """Random games on the runner: every target the recorder set is the card the opponent chose at its next card
    choice, found again from the logged sequence; every hand row is the decider's opponent's hand in the engine."""
    n, steps = 6, 400
    runner = ts.VectorizedBatchRunner(n, 31)
    tg = OpponentTargets(steps, n, card=True, hand=True, hand_frac=1.0, seed=3)
    tg.reset()
    rng = np.random.default_rng(1)
    assert tg.hand_bits is not None
    bits = tg.hand_bits
    log: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for t in range(steps):
        dp = np.asarray(runner.get_decision_players(), dtype=np.int8)
        masks = np.asarray(runner.get_action_masks())
        acts = np.array([int(rng.choice(np.flatnonzero(m))) if m.any() else 0 for m in masks])
        tg.record(t, runner, dp, acts)
        for i in range(n):
            st = runner.get_state(i)
            p = st.ctx().decision_player if int(st.ctx().decision_player) != 0 else st.phasing_player
            opp = ts.Player.USSR if p == ts.Player.US else ts.Player.US
            locs = [st.get_card_location(c) for c in range(1, 111)]
            held = np.array([int(loc) in (int(ts.CardLocation.HAND_US_UNKNOWN), int(ts.CardLocation.HAND_US_KNOWN))
                             if opp == ts.Player.US else
                             int(loc) in (int(ts.CardLocation.HAND_USSR_UNKNOWN), int(ts.CardLocation.HAND_USSR_KNOWN))
                             for loc in locs])
            assert np.array_equal(bits[t, i] > 0, held)
        log.append((dp.copy(), tg.choice.copy(), acts.copy(), np.zeros(n, dtype=bool)))
        runner.step_flat_all([int(a) for a in acts], True)
        done = np.asarray(runner.get_terminals(), dtype=bool)
        if done.any():
            tg.game_over(np.flatnonzero(done))
            for i in np.flatnonzero(done):
                runner.reset_game(int(i), int(1000 + 37 * t + i))
        log[-1][3][:] = done
    # Recompute: for each card choice row, the next card choice of the other side in the same game.
    want = np.full((steps, n), -1, dtype=np.int64)
    for i in range(n):
        for t in range(steps):
            dp, ch, acts, _ = log[t]
            if not (ch[i] and dp[i] != 0):
                continue
            for u in range(t + 1, steps):
                if log[u - 1][3][i]:
                    break                       # the game ended before it
                dpu, chu, actsu, _ = log[u]
                if chu[i] and dpu[i] == -dp[i]:
                    want[t, i] = int(actsu[i]) if int(actsu[i]) < 110 else -1
                    break
    assert np.array_equal(tg.card_tgt.astype(np.int64), want)
    assert int((want >= 0).sum()) > 50 and tg.choices_seen > 100


def test_the_heads_change_nothing_the_policy_or_value_reads() -> None:
    plain, with_heads = _net(), _net(**HEADS)
    cfg = ladder_config_from_state_dict(with_heads.state_dict())
    assert cfg is not None and cfg["opp_hand_aux"] is True
    sd = with_heads.state_dict()
    for k, v in plain.state_dict().items():
        assert torch.equal(v, sd[k]), k                  # the heads are registered last: the rest is identical
    obs = torch.randn(12, int(ts.obs_size_for(A40)))
    obs[:, 3724 + 61] = (torch.arange(12) % 2).float()
    mask = torch.ones(12, 220, dtype=torch.bool)
    for a, b in zip(plain.eval()(obs, mask), with_heads.eval()(obs, mask)):
        assert torch.equal(a, b)
    card, hand = with_heads.forward_opponent_heads(obs)
    assert card is not None and hand is not None and card.shape == hand.shape == (12, 110)
    assert not hand.abs().any()                          # a zero correction: the head starts at the prior


def test_each_sides_head_learns_from_its_own_rows() -> None:
    """With only US rows in the batch, the USSR network's heads get no gradient, under the per-side mean."""
    net = _net(**HEADS)
    g = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.05)
    runner = ts.VectorizedBatchRunner(16, 9)
    runner.set_obs_features([A40] * 16, [A40] * 16)
    rng = np.random.default_rng(0)
    for _ in range(40):
        masks = np.asarray(runner.get_action_masks())
        runner.step_flat_all([int(rng.choice(np.flatnonzero(m))) if m.any() else 0 for m in masks], True)
    obs = torch.from_numpy(np.asarray(runner.get_observations(), dtype=np.float32))
    us = net.is_us(obs)
    obs = obs[us]
    n = obs.shape[0]
    assert n > 0 and bool(hidden_pool(obs).any())
    card_tgt = torch.randint(0, 110, (n,))
    hand_bits = torch.rand(n, 110) < 0.3
    sides = lambda o: (net.is_us(o).float(), (~net.is_us(o)).float())   # noqa: E731
    lc, lh, st = opponent_head_losses(net.forward_opponent_heads, obs, torch.ones(n), card_tgt, hand_bits,
                                      torch.ones(n, dtype=torch.bool), sides, side_mean, True, True)
    (lc + lh).backward()
    grads = {k: p.grad for k, p in net.named_parameters()}
    for k in ("opp_card_head.0.weight", "opp_hand_head.2.weight"):
        mine, theirs = grads[k], grads["ussr_net." + k]
        assert mine is not None and float(mine.abs().sum()) > 0
        assert theirs is None or not bool(theirs.abs().any())
    assert float(st["card_n"]) == n and float(st["hand_entries"]) > 0


def test_a_side_independent_update_trains_both_heads() -> None:
    net = _net(**HEADS)
    trainer = NashPGTrainer(active_net=net, env=TsVectorizedEnv(num_envs=8, base_seed=5), num_envs=8,
                            buffer_size=64, batch_size=128, lr=3e-4, eta=0.1, ref_update_freq=500, cuda_graphs=False,
                            device=torch.device("cpu"), per_player_gae=True, side_independent_update=True,
                            afterstate_value_coef=1.0, afterstate_frac=1.0, predeal_value_coef=1.0,
                            aux_opp_card=0.5, aux_opp_hand=0.5, aux_opp_hand_frac=1.0)
    trainer.collect_rollouts()
    assert trainer._opp_targets is not None and trainer._opp_targets.targets_set > 0
    out = trainer.train_step()
    for k in ("opp_card_loss", "opp_card_acc", "opp_hand_loss", "opp_hand_prior_loss", "opp_card_targets"):
        assert k in out and np.isfinite(out[k]), k
    # The correction starts at zero: the hand head's first losses are the prior's, give or take the steps taken.
    assert abs(out["opp_hand_loss"] - out["opp_hand_prior_loss"]) < 0.05
    assert 0.0 < out["opp_card_loss"] < np.log(110) + 0.5
