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

import random
from typing import Any, Dict, List, cast

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import ts_engine as ts
from ai.models.ladder_net import (LadderNet, create_ladder_net, grow_level1, kept_width, ladder_config_from_state_dict,
                                  level1_kept, token_vector_names)
from ai.models.level1 import Level1
from ai.training import NashPGTrainer
from ai.training.nash_pg import BaseNashPGTrainer, make_optimizer
from ai.training.side_split import SplitForward
from ai.training.train import _ladder_config, build_parser
from ai.training.two_level import (KeptPlayer, KeptState, TwoLevelRows, card_choice_rows, headline_revealed_rows,
                                   partition_plays, point_reference, self_contained, setup_rows, tag)
from bindings.action_encoder import ActionEncoder
from bindings.ts_env import TsVectorizedEnv, legal_mask, observe
from tests.training.test_side_split import _batch
from tools.lib.batch_tournament import BatchMatchRunner
from tools.lib.game_step import drain_chance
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
    ks = KeptState(1, int(ts.OBS_SIZE), kept_width(net), torch.device("cpu"))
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
            ks.advance(net, o, m, torch.tensor([code]))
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
        for a, b in zip(plain(obs, masks), two(torch.cat([obs, kept], 1), masks)):
            assert torch.equal(a, b)
        _apart(two)                                            # with level 1 it reads something else
        moved = two(torch.cat([obs, level1_kept(two, obs)], 1), masks)[0]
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
    logits, v, _ = net(ext(tag(n_obs[idx], rp[idx])), masks[idx])
    (logits.float().logsumexp(-1).sum() + v.sum()).backward()
    for h in hooks:
        h.remove()
    plays = rp[idx]
    n_plays = int(torch.unique(plays[plays >= 0]).numel())
    assert sum(calls) == n_plays and n_plays < int(idx.numel())        # one level-1 row a play, fewer than the rows
    grouped = {n: p.grad.clone() for n, p in net.named_parameters() if p.grad is not None}
    net.zero_grad()
    rows = self_contained(n_obs[idx], plays, t._play_obs)               # every row with its own level-1 pass
    lg2, v2, _ = TwoLevelRows(net)(rows, masks[idx])
    assert torch.allclose(lg2, logits, atol=1e-5) and torch.allclose(v2, v, atol=1e-6)
    (lg2.float().logsumexp(-1).sum() + v2.sum()).backward()
    for n, p in net.named_parameters():
        if ".level1." in f".{n}":
            g = p.grad if p.grad is not None else torch.zeros_like(p)
            ref = grouped.get(n, torch.zeros_like(p))
            assert torch.allclose(g, ref, atol=1e-5 * max(1.0, float(ref.abs().max()))), n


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
    carried = int(t._kept.valid.sum())                          # plays filed at this rollout's head: at most 2 per env
    assert bool((rp[: t.num_envs] < 2 * t.num_envs).all()) and carried > 0
    assert any(float(p.abs().sum()) > 0 for n, p in net.named_parameters() if "readin" in n)
    pp = partition_plays(rp, int(t._play_obs.shape[0]), t.batch_size)
    n = rp.numel()
    obs, masks = t.buffer.obs.view(n, -1), t.buffer.masks.view(n, -1)
    worst = 0.0
    net.eval()
    with torch.no_grad():
        for j, idx in enumerate(pp.chunks_of(rp)):
            lg, v, _ = net(t._minibatch_kept(pp, j)(tag(obs[idx], rp[idx])), masks[idx])
            lp = F.log_softmax(lg.float(), -1).gather(1, t.buffer.actions.view(n)[idx].unsqueeze(1)).squeeze(1)
            worst = max(worst, float((lp - t.buffer.log_probs.view(n)[idx]).abs().max()),
                        float((v.squeeze(-1) - t.buffer.values_win.view(n)[idx]).abs().max()))
    assert worst < 1e-5


def test_a_finished_game_keeps_nothing() -> None:
    net = _small().eval()
    ks = KeptState(4, int(ts.OBS_SIZE), kept_width(net), torch.device("cpu"))
    ks.kept.fill_(1.0)
    ks.valid.fill_(True)
    ks.play.fill_(3)
    ks.reset(np.array([1, 3]))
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
    kp = KeptPlayer(net, 2, int(ts.OBS_SIZE), torch.device("cpu"))
    kp.state.valid.fill_(True)
    kp.left_setup.fill_(True)
    kp.inputs(o[:1], m[:1], torch.tensor([code]), torch.tensor([1]))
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
        lg, v, _ = net(t._minibatch_kept(pp, 0)(tag(obs[side_rows], rp[side_rows])), masks[side_rows])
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
    agent = NeuralAgent.from_checkpoint(str(tmp_path / "net.pt"), device="cpu")
    res = BatchMatchRunner.play_parallel_matchup(agent, RandomAgent(), games_per_side=1, device="cpu", temperature=1.0)
    assert res["total_games"] == 2
    held = getattr(agent, "_kept_player")[1]
    assert isinstance(held, KeptPlayer) and held.state.points_seen > 0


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
