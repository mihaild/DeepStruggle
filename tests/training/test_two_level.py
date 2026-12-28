"""P67 (research/plans/P67_two_level_network.md): level 1 run once a card play, level 2 every decision.

* The level-1 points read from a row's observation are the engine's rule (open_play, phase, headline stage) on random
  games, plain and in the default feature set; the headline re-encode fires once a side and headline.
* Zero read-ins are the plain network bit for bit: a grown A53-shaped network on real rows in float32 and float64, and a
  real trainer iteration -- the rollout's stored arrays and the plain parameters after an update -- against the plain
  network's trainer from the same seeds.
* The update: a play's rows share one level-1 pass, and its gradient is the sum of the rows' gradients computed one row
  at a time; the stored log-probs and values are recomputed exactly by the play-grouped minibatches, also for the plays
  carried over a rollout boundary; game ends clear what is kept; nothing of one side reaches the other's gradient.
* Raw play in the match runner; a plain-width row refused; the configuration, the CLI, the optimiser's exclusions.
"""

from __future__ import annotations

import json
import random
from typing import Any, Dict, List, cast

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import ts_engine as ts
from ai.models.ladder_net import (LadderNet, create_ladder_net, grow_level1, kept_width, ladder_config_from_state_dict,
                                  level1_kept, token_vector_names)
from ai.models.level1 import AGE_CAP, AGE_WIDTH, Level1
from ai.training import NashPGTrainer
from ai.training.nash_pg import BaseNashPGTrainer, make_optimizer
from ai.training.side_split import SplitForward
from ai.training.train import _ladder_config, build_parser
from ai.training.two_level import (AGE_APPLIED, AGE_COUNT_KEY, AGE_DECISIONS, KeptPlayer, KeptState, TwoLevelRows, applied_steps,
                                   card_choice_rows, headline_revealed_rows,
                                   partition_plays, point_reference, self_contained, set_age_count, setup_rows, tag)
from bindings.action_encoder import ActionEncoder
from bindings.ts_env import TsVectorizedEnv, legal_mask, observe
from tests.training.test_side_split import _batch
from tools.lib.batch_tournament import BatchMatchRunner
from tools.lib.game_step import drain_chance
from tools.lib.learner_rules import RULES
from tools.lib.player_agent import NeuralAgent, RandomAgent
from tools.scripts import launch_flags

#: A53's shape (fusion 960, projections 512, a network a side), for the bit-for-bit identity of the model.
A53: Dict[str, Any] = dict(input_mode="grouped", aggregation="flatten", entity_dim=16, card_self_attention=False,
                           cross_attention=False, per_entity_heads=64, head_context=True, head_static=True,
                           head_entities="country", head_center=True, identity_dim=0, drop_static=True, hidden_dim=960,
                           num_res_blocks=0, num_attn_heads=4, card_lookup=False, card_lookup_heads=0,
                           card_lookup_dim=0, card_lookup_identity_dim=0, categorical_value=False, branch_head=True,
                           play_mode_head=True, entity_proj_dim=512, side_nets=True, obs_features=0)
S_LEVEL1 = dict(layers=3, dim=128, heads=4, mlp_mult=2, registers=8)
#: The same structure, small, for the trainer.
SMALL: Dict[str, Any] = dict(A53, hidden_dim=64, per_entity_heads=16, entity_proj_dim=32)
SMALL_L1 = dict(layers=1, dim=32, heads=4, mlp_mult=2, registers=2)
I_AM_US = LadderNet.GLOBAL_OFFSET + 61


def _apart(net: LadderNet, seed: int = 5) -> LadderNet:
    """Every parameter moved (the read-ins too), so a row read through the wrong play or side shows."""
    with torch.no_grad():
        g = torch.Generator().manual_seed(seed)
        for _, p in net.named_parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g))
    return net


def _small(seed: int = 0) -> LadderNet:
    torch.manual_seed(seed)
    return create_ladder_net("cpu", **SMALL, level1=SMALL_L1)


# ------------------------------------------------------------------ the points


@pytest.mark.parametrize("features", [0, -1])
def test_the_points_are_the_engines_rule(features: int) -> None:
    feats = features if features >= 0 else int(ts.OBS_FEATURE_HEADLINE_REVEAL | ts.OBS_FEATURE_HONEST_CONTEXT
                                                | ts.OBS_FEATURE_RELATIVE_EFFECTS | ts.OBS_FEATURE_UNCAPPED_DEFICIT)
    rng = random.Random(1)
    rows = bad = reveals = 0
    for g in range(12):
        s = ts.GameState()
        ts.Engine.init_game(s, 500 + g)
        drain_chance(s)
        valid = {ts.Player.US: False, ts.Player.USSR: False}
        refreshed = {ts.Player.US: False, ts.Player.USSR: False}
        while not ts.Engine.is_terminal(s):
            p = s.ctx().decision_player
            if p == ts.Player.NONE:
                break
            o = torch.from_numpy(np.asarray(observe(s, p, feats), dtype=np.float32))[None]
            m = torch.from_numpy(np.asarray(legal_mask(s, False, None, False)))[None]
            got = bool(card_choice_rows(o, m)[0]) or (bool(setup_rows(o)[0]) and not valid[p]) or \
                (bool(headline_revealed_rows(o)[0]) and valid[p] and not refreshed[p])
            ref = point_reference(s, valid[p], refreshed[p])
            rows += 1
            bad += int(got != ref)
            if ref:
                card = s.ctx().decision_type == ts.DecisionType.SELECT_CARD and s.open_play_owner == ts.Player.NONE
                valid[p] = True
                if s.current_phase == ts.Phase.HEADLINE:
                    refreshed[p] = not card
                    reveals += int(not card)
            ts.Engine.step_flat(s, rng.choice(ActionEncoder.get_legal_indices(s)))
            drain_chance(s)
    assert rows > 1000 and bad == 0 and reveals > 0


def test_the_headline_reencode_fires_once_a_side_and_headline() -> None:
    """Driven through KeptState on one env: a side's first decision at headline stage 1 or 2 is a point, its later ones
    in that headline are not, and its next headline choice opens the next turn's."""
    net = _small().eval()
    ks = KeptState(1, int(ts.OBS_SIZE), kept_width(net), torch.device("cpu"), AGE_APPLIED)
    rng = random.Random(3)
    seen: Dict[int, List[bool]] = {}
    for g in range(6):
        s = ts.GameState()
        ts.Engine.init_game(s, 900 + g)
        drain_chance(s)
        ks.reset(np.array([0]))
        while not ts.Engine.is_terminal(s):
            p = s.ctx().decision_player
            if p == ts.Player.NONE:
                break
            o = torch.from_numpy(np.asarray(observe(s, p, 0), dtype=np.float32))[None]
            m = torch.from_numpy(np.asarray(legal_mask(s, False, None, False)))[None]
            code = 1 if p == ts.Player.US else -1
            pt = bool(ks.points(o, m, torch.tensor([code]))[0])
            ks.advance(net, o, m, torch.tensor([code]), torch.zeros(1, dtype=torch.long))
            if s.current_phase == ts.Phase.HEADLINE and s.headline_stage in (1, 2):
                seen.setdefault(hash((g, int(s.turn), code)), []).append(pt)
            ts.Engine.step_flat(s, rng.choice(ActionEncoder.get_legal_indices(s)))
            drain_chance(s)
    assert seen and all(v[0] and not any(v[1:]) for v in seen.values())
    assert any(len(v) > 1 for v in seen.values())


# ------------------------------------------------------------------ zero read-ins: the plain network


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_zero_readins_are_a53_bit_for_bit(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    plain = create_ladder_net("cpu", **A53).eval().to(dtype)
    two = grow_level1(plain.state_dict(), S_LEVEL1).eval().to(dtype)
    obs, masks = _batch(24)
    obs = obs.to(dtype)
    with torch.no_grad():
        kept = level1_kept(two, obs)
        assert kept.abs().max() == 0 and kept.shape[1] == 960 + 84 * 64
        # The age read-in is zero too: any age reads as none.
        age = torch.rand(obs.shape[0], AGE_WIDTH, dtype=dtype)
        for a, b in zip(plain(obs, masks), two(torch.cat([obs, kept, age], 1), masks)):
            assert torch.equal(a, b)
        _apart(two)                                            # with level 1 it reads something else
        moved = two(torch.cat([obs, level1_kept(two, obs), age], 1), masks)[0]
        assert not torch.equal(moved, two(torch.cat([obs, level1_kept(two, obs), age * 0], 1), masks)[0])
        assert not torch.equal(moved, plain(obs, masks)[0])
    cfg = ladder_config_from_state_dict(two.state_dict())
    assert cfg is not None and cfg["level1"] == S_LEVEL1 and cfg["side_nets"] is True


def _trainer(net: LadderNet, **kw: Any) -> NashPGTrainer:
    args: Dict[str, Any] = dict(active_net=net, env=TsVectorizedEnv(num_envs=6, base_seed=11), num_envs=6, buffer_size=48,
                                batch_size=96, lr=3e-4, eta=0.1, ref_update_freq=500, cuda_graphs=False, device="cpu",
                                side_independent_update=True, per_player_gae=True, num_epochs=1,
                                afterstate_value_coef=1.0, afterstate_frac=1.0, predeal_value_coef=1.0,
                                zero_avoid_coef=0.01, afterstate_advantage=True, clip_eps=0.1)
    args.update(kw)
    return NashPGTrainer(**args)


def test_zero_readins_through_a_real_trainer_iteration(monkeypatch: pytest.MonkeyPatch) -> None:
    """The plain network's trainer and the grown network's from the same seeds: every array the rollout stores, and
    every plain parameter after an update, bit for bit. Shuffles fixed (randperm as arange) so both update on the rows
    in the same order -- one minibatch of all of them, which is also a set of whole plays -- and gradients unclipped (the
    clip reads level 1's gradient norm too)."""
    monkeypatch.setattr(torch, "randperm", lambda n, **kw: torch.arange(n, device=kw.get("device")))
    torch.manual_seed(0)
    plain = create_ladder_net("cpu", **SMALL)
    two = grow_level1(plain.state_dict(), SMALL_L1)
    runs = []
    for net in (plain, two):
        torch.manual_seed(7)
        np.random.seed(7)
        t = _trainer(net, batch_size=10_000, max_grad_norm=1e9)
        t.collect_rollouts()
        b = t.buffer
        stored = [b.obs, b.actions, b.log_probs, b.values_win, b.advantages, b.returns_win, b.returns_vp]
        stored = [x.clone() for x in stored]
        t.train_step()
        runs.append((stored, {k: v.clone() for k, v in net.state_dict().items()}, t))
    (s0, w0, _), (s1, w1, t1) = runs
    assert all(torch.equal(a, b) for a, b in zip(s0, s1))
    assert all(torch.equal(w0[k], w1[k]) for k in w0)
    assert any(float(v.abs().sum()) > 0 for k, v in w1.items() if "readin" in k)       # level 1 did learn
    assert t1._kept is not None and t1._kept.points_seen > 0


# ------------------------------------------------------------------ the update


def test_a_plays_rows_share_one_pass_and_its_gradient_is_the_sum_over_rows() -> None:
    torch.manual_seed(0)
    np.random.seed(0)
    net = _apart(_small())
    t = _trainer(net)
    t.collect_rollouts()
    assert t._row_plays is not None and t._play_obs is not None
    rp = t._row_plays.view(-1)
    pp = partition_plays(rp, int(t._play_obs.shape[0]), 96)
    idx = pp.chunks_of(rp)[0]
    n_obs = t.buffer.obs.view(rp.numel(), -1)
    masks = t.buffer.masks.view(rp.numel(), -1)
    calls: List[int] = []
    hooks = [m.register_forward_hook(lambda _m, inp, _o: calls.append(int(inp[0].shape[0])))
             for m in net.modules() if isinstance(m, Level1)]
    net.train(False)
    net.zero_grad()
    ext = t._minibatch_kept(pp, 0)
    assert t._row_age is not None
    ages = t._row_age.view(-1, AGE_WIDTH)
    logits, v, _ = net(ext(tag(n_obs[idx], rp[idx], ages[idx])), masks[idx])
    (logits.float().logsumexp(-1).sum() + v.sum()).backward()
    for h in hooks:
        h.remove()
    plays = rp[idx]
    n_plays = int(torch.unique(plays[plays >= 0]).numel())
    assert sum(calls) == n_plays and n_plays < int(idx.numel())        # one level-1 row a play, fewer than the rows
    grouped = {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}
    net.zero_grad()
    rows = self_contained(n_obs[idx], plays, ages[idx], t._play_obs)     # every row with its own level-1 pass
    lg2, v2, _ = TwoLevelRows(net)(rows, masks[idx])
    assert torch.allclose(lg2, logits, atol=1e-5) and torch.allclose(v2, v, atol=1e-6)
    (lg2.float().logsumexp(-1).sum() + v2.sum()).backward()
    for n, p in net.named_parameters():
        if ".level1." in f".{n}":
            g = p.grad if p.grad is not None else torch.zeros_like(p)
            ref = grouped.get(n, torch.zeros_like(p))
            assert torch.allclose(g, ref, atol=1e-5 * max(1.0, float(ref.abs().max()))), n


@pytest.mark.parametrize("layers", [1, 3])
def test_skipping_the_unread_card_outputs_changes_nothing(layers: int) -> None:
    """--level1-skip-unread: the kept output and every parameter's gradient are those of the full last block (the last
    card MLP's a zero gradient, not a missing one: the optimiser treats it as it did)."""
    torch.manual_seed(0)
    net = _apart(create_ladder_net("cpu", **SMALL, level1=dict(SMALL_L1, layers=layers)))
    l1 = net.level1
    assert isinstance(l1, Level1)
    x = net._split_input(torch.randn(6, LadderNet.GLOBAL_OFFSET + 100))
    out: List[torch.Tensor] = []
    grads: List[Dict[str, torch.Tensor]] = []
    seen: List[int] = []
    hook = l1.tok_main.register_forward_hook(lambda _m, _i, o: seen.append(int(o.shape[1])))
    weigh = torch.randn(6, l1.kept_width)
    for skip in (False, True):
        l1.skip_unread = skip
        net.zero_grad()
        y = l1(*x)
        (y * weigh).sum().backward()
        out.append(y.detach())
        grads.append({n: p.grad.clone() for n, p in l1.named_parameters() if p.grad is not None})
    hook.remove()
    lead = 1 + l1.registers
    assert seen == [lead + 84 + 110, lead + 84]
    assert torch.allclose(out[0], out[1], rtol=1e-5, atol=1e-5)
    assert grads[0].keys() == grads[1].keys() and f"tok_main.blocks.{layers - 1}.mlp_card.0.weight" in grads[1]
    for n, g in grads[0].items():
        assert torch.allclose(g, grads[1][n], rtol=1e-4, atol=1e-5 * max(1.0, float(g.abs().max()))), n


def test_an_update_skipping_the_unread_card_outputs_is_the_same_update() -> None:
    """--level1-skip-unread in the trainer (rollout, pi_ref and update): from the same seeds, the same rollout, every
    optimiser step's gradient and the weights after two iterations, up to rounding."""
    runs = []
    for skip in (False, True):
        torch.manual_seed(0)
        np.random.seed(0)
        net = _apart(_small())
        for m in net.modules():
            if isinstance(m, Level1):
                m.skip_unread = skip
        t = _trainer(net, level1_groups=2, num_epochs=2, no_decay=token_vector_names(net))
        assert all(m.skip_unread == skip for n_ in (t.active_net, t.reference_net) for m in n_.modules()
                   if isinstance(m, Level1))
        grads: List[Dict[str, torch.Tensor]] = []
        step = t.optimizer.step

        def record(*a: Any, _net: LadderNet = net, _g: List[Dict[str, torch.Tensor]] = grads, _s: Any = step,
                   **k: Any) -> Any:
            _g.append({n: p.grad.clone() for n, p in _net.named_parameters() if p.grad is not None})
            return _s(*a, **k)

        setattr(t.optimizer, "step", record)
        actions = []
        for _ in range(2):
            t.collect_rollouts()
            actions.append(t.buffer.actions.clone())
            t.train_step()
        runs.append((grads, actions, {n: p.detach().clone() for n, p in net.named_parameters()}))
    (g0, a0, w0), (g1, a1, w1) = runs
    assert all(torch.equal(x, y) for x, y in zip(a0, a1))
    assert len(g0) == len(g1) > 4
    for k, (x, y) in enumerate(zip(g0, g1)):
        assert x.keys() == y.keys()
        for n in x:
            assert torch.allclose(x[n], y[n], rtol=1e-3, atol=1e-5 * max(1.0, float(x[n].abs().max()))), (k, n)
    for n in w0:
        a, b = w0[n], w1[n]
        if n.endswith("qkv.bias"):
            # A bias on every key adds the same amount to all of a query's scores, which the softmax drops: its gradient
            # is rounding alone, and Adam steps on that. The function does not depend on it.
            d = a.numel() // 3
            a, b = (torch.cat([t[:d], t[2 * d:]]) for t in (a, b))
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-5), n


def test_grouped_update_is_the_ungrouped_one() -> None:
    """--level1-groups 3: from the same seeds, the same optimiser steps on the same rows, each step's gradient (decision,
    pre-deal and afterstate losses) the ungrouped minibatch's, level 1 once per play, and the same logs."""
    runs = []
    for groups in (1, 3):
        torch.manual_seed(0)
        np.random.seed(0)
        net = _apart(_small())
        t = _trainer(net, level1_groups=groups, num_epochs=2)
        t.collect_rollouts()
        assert t._play_obs is not None
        grads: List[Dict[str, torch.Tensor]] = []
        passes: List[int] = []
        step = t.optimizer.step

        def record(*a: Any, _net: LadderNet = net, _g: List[Dict[str, torch.Tensor]] = grads, _s: Any = step,
                   **k: Any) -> Any:
            _g.append({n: p.grad.clone() for n, p in _net.named_parameters() if p.grad is not None})
            return _s(*a, **k)

        monkey = [m.register_forward_hook(lambda _m, inp, _o, _p=passes: _p.append(int(inp[0].shape[0]))
                                          if torch.is_grad_enabled() else None)
                  for m in net.modules() if isinstance(m, Level1)]
        setattr(t.optimizer, "step", record)
        m = t.train_step()
        for h in monkey:
            h.remove()
        runs.append((grads, passes, m))
    (g1, p1, m1), (g3, p3, m3) = runs
    assert len(g1) == len(g3) > 2 and sum(p1) == sum(p3) and len(p3) > 2 * len(p1)
    for k, (a, b) in enumerate(zip(g1, g3)):
        assert a.keys() == b.keys()
        for n in a:
            assert torch.allclose(a[n], b[n], rtol=1e-3, atol=1e-5 * max(1.0, float(a[n].abs().max()))), (k, n)
    for key in ("policy_loss", "value_loss", "kl_div", "entropy", "clip_frac", "afterstate_loss", "predeal_value_loss",
                "approx_kl_us", "approx_kl_ussr"):
        if key in m1 or key in m3:
            assert m3[key] == pytest.approx(m1[key], rel=1e-3, abs=1e-6), key


def test_the_update_recomputes_the_stored_rows_across_a_rollout_boundary() -> None:
    """The second rollout follows an update: its first rows belong to plays opened in the first, re-filed and recomputed
    with the updated weights, so the play-grouped update reads exactly the behaviour policy's log-probs and values."""
    torch.manual_seed(0)
    np.random.seed(0)
    net = _small()
    t = _trainer(net)
    t.collect_rollouts()
    t.train_step()
    t.collect_rollouts()
    assert t._row_plays is not None and t._play_obs is not None and t._kept is not None
    rp = t._row_plays.view(-1)
    carried = t._kept.carried                                    # plays filed at this rollout's head: at most 2 per env
    assert 0 < carried <= 2 * t.num_envs and bool(((rp >= 0) & (rp < carried)).any())
    assert any(float(p.abs().sum()) > 0 for n, p in net.named_parameters() if "readin" in n)
    pp = partition_plays(rp, int(t._play_obs.shape[0]), t.batch_size)
    n = rp.numel()
    obs, masks = t.buffer.obs.view(n, -1), t.buffer.masks.view(n, -1)
    assert t._row_age is not None
    ages = t._row_age.view(-1, AGE_WIDTH)
    assert float(ages[:, 0].sum()) > 0 and float(ages[:, 1].sum()) > 0       # the age is read, and it varies
    # The counts run on across the boundary: a carried play's first rows here are not at age zero.
    first = (rp[: t.num_envs] >= 0) & (rp[: t.num_envs] < carried)
    assert float(ages[: t.num_envs][first].abs().sum()) > 0
    worst = 0.0
    net.eval()
    with torch.no_grad():
        for j, idx in enumerate(pp.chunks_of(rp)):
            lg, v, _ = net(t._minibatch_kept(pp, j)(tag(obs[idx], rp[idx], ages[idx])), masks[idx])
            lp = F.log_softmax(lg.float(), -1).gather(1, t.buffer.actions.view(n)[idx].unsqueeze(1)).squeeze(1)
            worst = max(worst, float((lp - t.buffer.log_probs.view(n)[idx]).abs().max()),
                        float((v.squeeze(-1) - t.buffer.values_win.view(n)[idx]).abs().max()))
    assert worst < 1e-5


def test_a_finished_game_keeps_nothing() -> None:
    net = _small().eval()
    ks = KeptState(4, int(ts.OBS_SIZE), kept_width(net), torch.device("cpu"), AGE_APPLIED)
    ks.kept.fill_(1.0)
    ks.valid.fill_(True)
    ks.play.fill_(3)
    ks.own_n.fill_(3)
    ks.opp_n.fill_(2)
    ks.reset(np.array([1, 3]))
    assert bool((ks.own_n[:, [1, 3]] == 0).all()) and bool((ks.opp_n[:, [1, 3]] == 0).all())
    assert bool((ks.own_n[:, [0, 2]] == 3).all())
    assert bool((ks.kept[:, [1, 3]] == 0).all()) and not bool(ks.valid[:, [1, 3]].any())
    assert bool((ks.kept[:, [0, 2]] == 1).all()) and bool((ks.play[:, [1, 3]] == -1).all())
    # A game's first decision (a setup placement) of a side that keeps nothing is its point.
    s = ts.GameState()
    ts.Engine.init_game(s, 1)
    drain_chance(s)
    o = torch.from_numpy(np.asarray(observe(s, s.ctx().decision_player, 0), dtype=np.float32))[None].repeat(4, 1)
    m = torch.from_numpy(np.asarray(legal_mask(s, False, None, False)))[None].repeat(4, 1)
    code = 1 if s.ctx().decision_player == ts.Player.US else -1
    assert ks.points(o, m, torch.full((4,), code)).tolist() == [False, True, False, True]
    # The match runner's player resets an env whose game starts again.
    with pytest.raises(ValueError, match="not\\s+recorded"):
        KeptPlayer(net, 2, int(ts.OBS_SIZE), torch.device("cpu"))
    set_age_count(net, AGE_DECISIONS)
    kp = KeptPlayer(net, 2, int(ts.OBS_SIZE), torch.device("cpu"))
    kp.state.valid.fill_(True)
    kp.left_setup.fill_(True)
    kp.inputs(o[:1], m[:1], torch.tensor([code]), torch.tensor([1]), ts.VectorizedBatchRunner(2, 1))
    side = 0 if code == 1 else 1
    assert bool(kp.state.valid[:, 0].all())                                     # env 0 untouched
    assert bool(kp.state.valid[side, 1]) and not bool(kp.state.valid[1 - side, 1])   # env 1 reset, its decider filed


def test_nothing_of_one_side_reaches_the_others_gradient() -> None:
    torch.manual_seed(0)
    np.random.seed(0)
    net = _apart(_small())
    t = _trainer(net)
    t.collect_rollouts()
    assert t._row_plays is not None and t._play_obs is not None
    rp = t._row_plays.view(-1)
    n = rp.numel()
    obs, masks = t.buffer.obs.view(n, -1), t.buffer.masks.view(n, -1)
    pp = partition_plays(rp, int(t._play_obs.shape[0]), 10_000)
    idx = pp.chunks_of(rp)[0]
    us = obs[idx, I_AM_US] > 0.5
    for side_rows, other in ((idx[us], "ussr_net."), (idx[~us], "")):
        net.zero_grad()
        assert t._row_age is not None
        ages = t._row_age.view(-1, AGE_WIDTH)
        lg, v, _ = net(t._minibatch_kept(pp, 0)(tag(obs[side_rows], rp[side_rows], ages[side_rows])), masks[side_rows])
        (lg.float().logsumexp(-1).sum() + v.sum()).backward()
        for name, p in net.named_parameters():
            mine = not name.startswith("ussr_net.") if other == "ussr_net." else name.startswith("ussr_net.")
            g = 0.0 if p.grad is None else float(p.grad.abs().sum())
            if not mine:
                assert g == 0.0, name
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
                   for name, p in net.named_parameters() if ".level1." in f".{name}")


def test_the_trainer_refuses_what_it_was_not_built_for() -> None:
    t = _trainer(_small(), priority_alpha=0.5)
    with pytest.raises(ValueError, match="priority_alpha"):
        t.collect_rollouts()


# ------------------------------------------------------------------ play, configuration, optimiser


def test_raw_play_in_the_match_runner(tmp_path: Any) -> None:
    net = _apart(_small())
    torch.save(net.state_dict(), tmp_path / "net.pt")
    (tmp_path / "metadata.json").write_text(json.dumps({AGE_COUNT_KEY: AGE_DECISIONS}))
    agent = NeuralAgent.from_checkpoint(str(tmp_path / "net.pt"), device="cpu")
    res = BatchMatchRunner.play_parallel_matchup(agent, RandomAgent(), games_per_side=1, device="cpu", temperature=1.0)
    assert res["total_games"] == 2
    held = getattr(agent, "_kept_player")[1]
    assert isinstance(held, KeptPlayer) and held.state.points_seen > 0
    # The opponent's (random) decisions were noted: the age counts them as the trainer does.
    assert int(held.state.opp_n.sum()) > 0


def _saved_agent(net: LadderNet, path: Any) -> NeuralAgent:
    torch.save(net.state_dict(), path)
    (path.parent / "metadata.json").write_text(json.dumps({AGE_COUNT_KEY: AGE_APPLIED}))
    return NeuralAgent.from_checkpoint(str(path), device="cpu")


def test_every_decision_of_a_match_is_noted_once(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each decision of a P67 agent's games reaches its kept state exactly once, its own or the opponent's: also in
    steps where it decides nothing, before its first decision, and in a second chunk (a fresh player). The match's own
    step count is the reference; the pairing and the packed runner alike."""
    seen = {"own": 0, "other": 0}
    players: List[KeptPlayer] = []
    own, other = KeptPlayer.inputs, KeptPlayer.note_others

    def inputs(self: KeptPlayer, *a: Any) -> torch.Tensor:
        seen["own"] += int(a[3].numel())
        if not any(self is p for p in players):
            players.append(self)
        return own(self, *a)

    def note_others(self: KeptPlayer, envs: torch.Tensor, who: torch.Tensor) -> None:
        seen["other"] += int(envs.numel())
        other(self, envs, who)

    monkeypatch.setattr(KeptPlayer, "inputs", inputs)
    monkeypatch.setattr(KeptPlayer, "note_others", note_others)
    agent = _saved_agent(_apart(_small()), tmp_path / "net.pt")
    # One env a chunk (one seat, one deal): the agent has no row in every step the opponent decides.
    res = BatchMatchRunner.play_parallel_matchup(agent, RandomAgent(), games_per_side=2, batch_chunk_size=2,
                                                 device="cpu", temperature=1.0, seat_a="ussr")
    assert len(players) == 2                                     # a fresh player a chunk
    assert seen["own"] > 0 and seen["other"] > 0
    assert seen["own"] + seen["other"] == round(res["avg_steps"] * res["total_games"])
    seen.update(own=0, other=0)
    res = BatchMatchRunner.play_packed_matchups([(agent, RandomAgent())], games_per_side=1, device="cpu",
                                                temperature=1.0)[0]
    assert seen["other"] > 0 and seen["own"] + seen["other"] == round(res["avg_steps"] * 2)
    # Both seats the same agent: every decision is its own.
    seen.update(own=0, other=0)
    res = BatchMatchRunner.play_parallel_matchup(agent, agent, games_per_side=1, device="cpu", temperature=1.0)
    assert seen["other"] == 0 and seen["own"] == round(res["avg_steps"] * 2)


def test_the_packed_runner_plays_a_level_1_network_as_the_pairing_does(tmp_path: Any) -> None:
    a = _saved_agent(_apart(_small()), tmp_path / "a.pt")
    b = _saved_agent(_apart(_small(1), seed=6), tmp_path / "b.pt")
    kw: Dict[str, Any] = dict(games_per_side=2, device="cpu", deterministic=True)
    one = BatchMatchRunner.play_parallel_matchup(a, b, **kw)
    packed = BatchMatchRunner.play_packed_matchups([(a, b), (b, a)], **kw)[0]
    for key in ("a_wins", "b_wins", "avg_steps", "avg_turn", "avg_vp_margin_a", "deal_scores"):
        assert one.get(key) == packed.get(key), key


def test_a_rule_player_on_a_level_1_network_is_refused(tmp_path: Any) -> None:
    agent = _saved_agent(_small(), tmp_path / "net.pt")
    setattr(agent, "learner_rule", next(iter(RULES)))
    with pytest.raises(ValueError, match="level 1"):
        BatchMatchRunner.play_parallel_matchup(agent, RandomAgent(), games_per_side=1, device="cpu")


def test_a_plain_width_row_is_refused() -> None:
    obs, masks = _batch(4)
    with pytest.raises(ValueError, match="level 1"):
        _small()(obs, masks)


def test_the_cli_and_the_recorded_flags() -> None:
    parser = build_parser()
    base = ["--arch", "ladder", "--ladder-input-mode", "grouped", "--ladder-aggregation", "flatten",
            "--ladder-entity-dim", "16", "--ladder-entity-proj-dim", "512", "--per-entity-heads", "64",
            "--ladder-head-entities", "country", "--ladder-head-center", "--ladder-head-context", "--ladder-head-static",
            "--ladder-hidden-dim", "960", "--ladder-res-blocks", "0", "--no-ladder-card-lookup", "--drop-static",
            "--ladder-side-nets"]
    assert "level1" not in (_ladder_config(parser.parse_args(base)) or {})
    cfg = _ladder_config(parser.parse_args(base + ["--ladder-level1-layers", "4", "--ladder-level1-dim", "192",
                                                   "--ladder-level1-heads", "6"]))
    assert cfg is not None and cfg["level1"] == dict(layers=4, dim=192, heads=6, mlp_mult=2, registers=8)
    assert launch_flags._RENAMED.get("token_chunk") is not None


def test_token_no_decay_reaches_level_1() -> None:
    names = token_vector_names(_small())
    for prefix in ("", "ussr_net."):
        for n in ("level1.tok_country_id", "level1.tok_card_id", "level1.tok_registers", "level1.tok_main.norm.gain"):
            assert prefix + n in names
    assert not any("readin" in n for n in names)
    assert isinstance(BaseNashPGTrainer, type)


def test_level_1_can_have_its_own_groups_rate_and_warmup() -> None:
    """--level1-warmup-steps keeps level 1's parameters in groups of their own (`level1`), in the model's order;
    without it the optimiser is the one it was."""
    net = _small()
    l1 = [n for n, _ in net.named_parameters() if ".level1." in f".{n}"]
    opt = make_optimizer(net, 1e-3, 0.1, lr_mults={n: 0.5 for n in l1}, apart=l1)
    by_id = {id(p): n for n, p in net.named_parameters()}
    for g in opt.param_groups:
        names = [by_id[id(p)] for p in g["params"]]
        own = all(n in l1 for n in names)
        assert own or not any(n in l1 for n in names)
        assert bool(g.get("level1", False)) == own and g["lr_mult"] == (0.5 if own else 1.0)
    assert [p for g in opt.param_groups for p in g["params"]] == list(net.parameters())
    assert len(make_optimizer(net, 1e-3, 0.1).param_groups) == 1


def test_the_compiled_side_split_update_with_level_1() -> None:
    """--compile-update's side split (dynamo, aot_eager on the CPU) over level 2's rows with the kept columns, level 1
    chunked and run beside it once a play: a step trains both levels of both sides."""
    torch.manual_seed(0)
    np.random.seed(0)
    net = _small()
    for m in net.modules():
        if isinstance(m, Level1):
            m.token_chunk = 16
    t = _trainer(net, no_decay=token_vector_names(net))
    torch._dynamo.reset()
    t.compile_update = "default"
    for n_ in (t.active_net, t.reference_net):
        t._compiled_methods[(id(n_), "forward")] = (
            n_, SplitForward(cast(LadderNet, n_), "forward", {"backend": "aot_eager"} if n_ is t.active_net else None, bucket=8))
    t.collect_rollouts()
    m = t.train_step()
    # The read-ins start at zero, so the first step's gradient reaches level 1 through them: both sides' move off zero.
    readins = [p for n, p in net.named_parameters() if n.endswith("level1.readin_global.weight")]
    assert np.isfinite(m["loss"]) and len(readins) == 2 and all(float(p.abs().sum()) > 0 for p in readins)
    t.collect_rollouts()
    blocks = {n: p.detach().clone() for n, p in net.named_parameters() if "level1.tok_main.blocks.0.qkv.weight" in n}
    t.train_step()
    assert len(blocks) == 2 and all(not torch.allclose(blocks[n], net.get_parameter(n), rtol=0, atol=1e-7)
                                    for n in blocks)


def test_the_age_against_the_engines_step_stream() -> None:
    """Random games stepped as the runner steps them (the decision, then Engine.auto_advance_step's forced steps and
    dice), every decision row through KeptState with the stream's applied-step count: the own and opponent counts
    since each side's pass are exact, and the flag is exactly "applied steps since the pass > own decision rows since
    the pass" -- no miss, no false alarm."""
    net = _small().eval()
    rng = random.Random(5)
    rows = flagged = 0
    for g in range(10):
        ks = KeptState(1, int(ts.OBS_SIZE), kept_width(net), torch.device("cpu"), AGE_APPLIED)
        s = ts.GameState()
        ts.Engine.init_game(s, 1300 + g)
        ts.Engine.auto_advance_step(s)
        applied = 0
        ref: Dict[int, Dict[str, int]] = {}       # per side since its pass: own rows, opponent rows, every applied step
        while not ts.Engine.is_terminal(s):
            p = s.ctx().decision_player
            if p == ts.Player.NONE:
                break
            code = 1 if p == ts.Player.US else -1
            o = torch.from_numpy(np.asarray(observe(s, p, 0), dtype=np.float32))[None]
            m = torch.from_numpy(np.asarray(legal_mask(s, False, None, False)))[None]
            pt = bool(ks.points(o, m, torch.tensor([code]))[0])
            _, _, age = ks.advance(net, o, m, torch.tensor([code]), torch.tensor([applied]))
            if pt:
                ref[code] = {"own": 0, "opp": 0, "all": 0}
            elif code in ref:
                r = ref[code]
                exact = float(r["all"] > r["own"])
                want = torch.tensor([exact, min(r["own"], AGE_CAP) / AGE_CAP, min(r["opp"], AGE_CAP) / AGE_CAP])
                assert torch.allclose(age[0], want), (g, r, age)
                rows += 1
                flagged += int(exact)
            ts.Engine.step_flat(s, rng.choice(ActionEncoder.get_legal_indices(s)))
            step = 1 + int(ts.Engine.auto_advance_step(s))
            applied += step
            for side, r in ref.items():
                r["own" if side == code else "opp"] += 1
                r["all"] += step
    assert rows > 1000 and 0 < flagged < rows


def _splitmix(state: int) -> "tuple[int, int]":
    """ts::Prng::next_u64: (the new state, the output)."""
    m = (1 << 64) - 1
    state = (state + 0x9E3779B97F4A7C15) & m
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
    return state, z ^ (z >> 31)


@pytest.mark.parametrize("chance", ["plain", "captured", "keyedev", "keyedsym"])
def test_the_runners_applied_step_counter_is_the_engine_stream(chance: str) -> None:
    """VectorizedBatchRunner.get_applied_steps: each env's steps since the runner was made. Plain: against a copy of
    each env stepped by Engine.step_flat and Engine.auto_advance_step. Keyed: every keyed step draws the env's visible
    PRNG once (rng_state = its output) -- the auto-advance's closing call too, which finds nothing to step -- so a step's
    count is the advance of the env's rng_state in that sequence, less that call where the game goes on. Captured: plain
    chance with the trainer's afterstate capture on (which keyed chance does not take), whose walk applies the forced
    steps and dice itself; until 2026-12-28 it did not count them."""
    n = 12
    r = ts.VectorizedBatchRunner(n, 77)
    captured, forced = chance == "captured", 0
    if captured:
        chance = "plain"
        r.set_capture_predeal(True)
        r.set_capture_afterstates(True, True)
    seq: Dict[int, Dict[int, int]] = {}
    if chance != "plain":
        r.set_chance(chance)
        for i in range(n):
            r.set_world_key(i, 5000 + i)
            st, pos, table = int(r.get_state(i).rng_state), 0, {}
            for k in range(1, 6000):
                st, out = _splitmix(st)
                table[out] = k
            seq[i] = table
    base = np.asarray(r.get_applied_steps()).astype(np.int64).copy()
    rng = np.random.default_rng(1)
    checked = 0
    for _ in range(250):
        before = np.asarray(r.get_applied_steps()).astype(np.int64).copy()
        states = [r.get_state(i) for i in range(n)]
        masks = np.asarray(r.get_action_masks())
        acts = [int(rng.choice(np.flatnonzero(m))) if m.any() else 0 for m in masks]
        if captured:
            r.set_afterstate_envs(np.ones(n, dtype=np.uint8))
        r.step_flat_all(acts, True)
        after = np.asarray(r.get_applied_steps()).astype(np.int64)
        for i in range(n):
            if ts.Engine.is_terminal(states[i]):
                assert after[i] == before[i]
                continue
            if chance == "plain":
                s = states[i]
                ts.Engine.step_flat(s, acts[i], False)
                more = int(ts.Engine.auto_advance_step(s))
                assert after[i] - before[i] == 1 + more
                forced += more
            else:
                # Each keyed call draws once, the auto-advance's last one too (it finds nothing to step) unless the
                # game is over: draws this step = steps + (0 if it ended else 1).
                now = r.get_state(i)
                draws = seq[i][int(now.rng_state)]
                seq_prev = seq[i].get(int(states[i].rng_state), 0)
                assert after[i] - before[i] == (draws - seq_prev) - (0 if ts.Engine.is_terminal(now) else 1)
            checked += 1
    assert checked > 1000 and (chance != "plain" or forced > 100)


@pytest.mark.parametrize("forced", [True, False])
@pytest.mark.parametrize("faces", [False, True])
def test_a_captured_moment_reads_its_own_step_count(faces: bool, forced: bool) -> None:
    """With the afterstate and pre-deal captures on, the walk's own steps are counted: the env's total is the total with
    no capture, and each kept row's and park's count is that of a copy stepped alone to where its observation is."""
    n = 8
    env, plain = (TsVectorizedEnv(num_envs=n, base_seed=21, game_seed=22) for _ in range(2))
    _, masks, _ = env.reset_all()
    plain.reset_all()
    env._auto_advance = plain._auto_advance = forced
    env.runner.set_capture_afterstates(True, faces)
    env.runner.set_capture_predeal(True)
    rng = np.random.default_rng(6)
    before = np.asarray(env.runner.get_applied_steps()).astype(np.int64)
    rows = later = parks = 0
    for _ in range(400):
        acts = np.array([rng.choice(np.flatnonzero(m)) for m in np.asarray(masks)])
        states = [env.runner.get_state(i) for i in range(n)]
        env.runner.set_afterstate_envs(np.ones(n, dtype=np.uint8))
        _, masks, _, _, _ = env.step(acts)
        plain.step(acts)
        after = np.asarray(env.runner.get_applied_steps()).astype(np.int64)
        assert np.array_equal(after, np.asarray(plain.runner.get_applied_steps()).astype(np.int64))
        streams: List[List[ts.GameState]] = []        # streams[i][k]: env i's state k steps after `before`
        for i, s in enumerate(states):
            ts.Engine.step_flat(s, int(acts[i]))
            seen = [states[i], s.clone()]
            while len(seen) <= after[i] - before[i] and ts.Engine.auto_advance_step(s, 1):
                seen.append(s.clone())
            streams.append(seen)
        envs, sides, _, obs, cut = env.runner.get_afterstates()
        counts = np.asarray(env.runner.get_afterstate_applied()).astype(np.int64)
        assert cut == 0 and len(counts) == len(np.asarray(envs))
        for e, side, o, c in zip(np.asarray(envs), np.asarray(sides), np.asarray(obs), counts):
            at = streams[e][c - before[e]]
            want = observe(at, ts.Player.US if side == 1 else ts.Player.USSR, 0)
            assert c > before[e] and np.array_equal(o[:len(want)], want)
            rows += 1
            later += int(c - before[e] > 1)
        flag, us, _ = env.runner.get_predeal()
        park = np.asarray(env.runner.get_predeal_applied()).astype(np.int64)
        for e in np.flatnonzero(np.asarray(flag)):
            want = observe(streams[e][park[e] - before[e]], ts.Player.US, 0)
            assert np.array_equal(np.asarray(us)[e][:len(want)], want)
            parks += 1
        before = after
    assert rows > 1000 and later > 50 and (parks > 20) == forced       # the park is captured in the forced settle only


def test_the_exact_flag_under_keyed_chance() -> None:
    """KeptState driven over a keyedev runner with the runner's counter: the age against a reference whose step counts
    come from the envs' visible PRNG alone (see the counter test) -- no miss, no false alarm."""
    net = _small().eval()
    n = 8
    r = ts.VectorizedBatchRunner(n, 91)
    r.set_chance("keyedev")
    tables: List[Dict[int, int]] = []
    for i in range(n):
        r.set_world_key(i, 7000 + i)
        st, table = int(r.get_state(i).rng_state), {int(r.get_state(i).rng_state): 0}
        for k in range(1, 6000):
            st, out = _splitmix(st)
            table[out] = k
        tables.append(table)
    ks = KeptState(n, int(ts.OBS_SIZE), kept_width(net), torch.device("cpu"), AGE_APPLIED)
    ref: Dict[tuple, Dict[str, int]] = {}
    steps_ref = np.zeros(n, dtype=np.int64)
    rng = np.random.default_rng(4)
    rows = flagged = 0
    for _ in range(300):
        obs = torch.from_numpy(np.asarray(r.get_observations(), dtype=np.float32).copy())
        masks_np = np.asarray(r.get_action_masks()).copy()
        players = torch.from_numpy(np.asarray(r.get_decision_players(), dtype=np.int64))
        term = np.asarray(r.get_terminals())
        pts = ks.points(obs, torch.from_numpy(masks_np), players)
        _, _, age = ks.advance(net, obs, torch.from_numpy(masks_np), players, applied_steps(r, torch.device("cpu")))
        for i in range(n):
            if term[i]:
                continue
            key = (i, int(players[i]))
            if bool(pts[i]):
                ref[key] = {"own": 0, "opp": 0, "all": 0}
            elif key in ref:
                q = ref[key]
                want = torch.tensor([float(q["all"] > q["own"]), min(q["own"], AGE_CAP) / AGE_CAP,
                                     min(q["opp"], AGE_CAP) / AGE_CAP])
                assert torch.allclose(age[i], want), (i, q, age[i])
                rows += 1
                flagged += int(q["all"] > q["own"])
        prev = [int(r.get_state(i).rng_state) for i in range(n)]
        acts = [int(rng.choice(np.flatnonzero(m))) if m.any() else 0 for m in masks_np]
        r.step_flat_all(acts, True)
        for i in range(n):
            if term[i]:
                continue
            now = r.get_state(i)
            step = tables[i][int(now.rng_state)] - tables[i][prev[i]] - (0 if ts.Engine.is_terminal(now) else 1)
            steps_ref[i] += step
            for (e, side), q in ref.items():
                if e == i:
                    q["own" if side == int(players[i]) else "opp"] += 1
                    q["all"] += step
    assert rows > 500 and 0 < flagged < rows
