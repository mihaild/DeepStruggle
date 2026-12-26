"""--resume-widen (ai/models/grow.py): a LadderNet's grouped projections and its fusion trunk widened in place without
changing its function -- every side's network of a --ladder-side-nets state, the USSR head copies of a
--ladder-side-heads one, pi_ref, an EMA average and Adam's moments alike."""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest
import torch

import ts_engine as ts
from ai.models.grow import SPLIT, SPLIT_BEFORE_RECORDED, TRUNK_READERS, widen_factors, widen_optimizer_state, widen_state_dict
from ai.models.ladder_net import LadderNet, create_ladder_net
from ai.training.generic_trainer import load_resume_state

#: Every head that reads the trunk, so the test covers every reader the widening must split.
ALL_HEADS: Dict[str, Any] = dict(branch_head=True, play_mode_head=True, aux_heads=True, card_aux=True,
                                 opp_legal_aux=True, prior_gain=True, opp_card_aux=True, opp_hand_aux=True,
                                 head_norm=True)


def _net(proj: int, hidden: int = 48, seed: int = 0, **extra: Any) -> LadderNet:
    torch.manual_seed(seed)
    return create_ladder_net("cpu", input_mode="grouped", aggregation="flatten", entity_dim=16,
                             entity_proj_dim=proj, card_self_attention=False, cross_attention=False,
                             per_entity_heads=16, head_context=True, head_static=True,
                             head_entities="country", head_center=True, identity_dim=0,
                             drop_static=True, hidden_dim=hidden, num_attn_heads=4,
                             card_lookup=False, card_lookup_heads=0, card_lookup_dim=0,
                             card_lookup_identity_dim=0, categorical_value=False,
                             **{"num_res_blocks": 0, **extra}).eval()


def _trained(proj: int, hidden: int, seed: int = 0, **extra: Any) -> LadderNet:
    """A network whose every parameter is non-trivial (LadderNet starts several readouts at zero, and the USSR copy of a
    side-split network as the US one), so every reader's split is exercised."""
    net = _net(proj, hidden, seed, **extra)
    g = torch.Generator().manual_seed(seed + 100)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.1)
    return net


def _batch(n: int = 48) -> tuple[torch.Tensor, torch.Tensor]:
    """Real observations and masks from a few random games, so the inputs have the layout's structure."""
    runner = ts.VectorizedBatchRunner(n, 1234)
    rng = np.random.default_rng(5)
    for _ in range(40):
        masks = np.asarray(runner.get_action_masks())
        acts = [int(rng.choice(np.flatnonzero(m))) if m.any() else 0 for m in masks]
        runner.step_flat_all(acts, True)
    obs = torch.from_numpy(np.asarray(runner.get_observations(), dtype=np.float32))
    return obs, torch.from_numpy(np.asarray(runner.get_action_masks()))


def _outputs(net: LadderNet, obs: torch.Tensor, masks: torch.Tensor) -> List[torch.Tensor]:
    """Everything the network computes: logits, both values, the DEFCON risk and every training-only head."""
    with torch.no_grad():
        out = [t for t in net.forward_with_risk(obs, masks) if isinstance(t, torch.Tensor)]
        if net.aux_heads:
            out += list(net.forward_aux(obs))
            out += [net.forward_card_aux(obs), net.forward_opp_legal(obs), net.forward_prior_gain(obs)]
            out += [t for t in net.forward_opponent_heads(obs) if t is not None]
    return out


def _max_rel_diff(a: List[torch.Tensor], b: List[torch.Tensor]) -> float:
    worst = 0.0
    for x, y in zip(a, b):
        assert x.shape == y.shape
        live = torch.isfinite(x) & (x.abs() < 1e8)           # masked logits are a fill value
        assert torch.equal(live, torch.isfinite(y) & (y.abs() < 1e8))
        worst = max(worst, float(((x[live] - y[live]).abs() / x[live].abs().clamp(min=1.0)).max()))
    return worst


@pytest.mark.parametrize("side", ["shared", "side_nets", "side_heads"])
@pytest.mark.parametrize("k_p,k_h", [(2, 1), (1, 2), (2, 2), (4, 4)])
def test_widening_computes_the_same_function_in_float64(side: str, k_p: int, k_h: int) -> None:
    extra = dict(ALL_HEADS, **({side: True} if side != "shared" else {}))
    old = _trained(16, 24, **extra)
    new = _net(16 * k_p, 24 * k_h, seed=1, **extra)
    assert widen_factors(old.state_dict(), new.state_dict()) == (k_p, k_h)
    stats: Dict[str, int] = {}
    new.load_state_dict(widen_state_dict(old.state_dict(), k_p, k_h, seed=45, stats=stats))
    assert stats["inexact"] == 0                     # power-of-two factors split exactly in float32
    obs, masks = _batch()
    # Float64: the widened network sums the same terms in another order (the copies' shares, a LayerNorm over k times
    # the units), so the outputs agree to rounding, ~1e-15; exact arithmetic would give 0.
    obs64 = obs.double()
    assert _max_rel_diff(_outputs(old.double(), obs64, masks), _outputs(new.double(), obs64, masks)) < 1e-12


def _copies_gradient_angle(split: float) -> Dict[str, float]:
    """Median angle (degrees) between the gradients of the two copies of a unit's incoming weights, by layer."""
    old = _trained(16, 24, branch_head=True)
    new = _net(32, 48, branch_head=True)
    new.load_state_dict(widen_state_dict(old.state_dict(), 2, 2, seed=45, split=split))
    obs, masks = _batch()
    new = new.double()
    logits, v_win, v_vp = new(obs.double(), masks)
    (logits[torch.isfinite(logits)].clamp(-50, 50).square().sum() * 1e-3 + v_win.sum() + v_vp.sum()).backward()
    out: Dict[str, float] = {}
    params = dict(new.named_parameters())
    for name in ("lad_board.0.weight", "lad_card.0.weight", "fusion_in.0.weight"):
        g = params[name].grad
        assert g is not None
        n = g.shape[0] // 2
        cos = torch.nn.functional.cosine_similarity(g[:n], g[n:], dim=1).clamp(-1, 1)
        out[name] = float(torch.rad2deg(torch.arccos(cos)).median())
    return out


def test_the_default_split_gives_the_copies_gradients_of_their_own() -> None:
    """Adam takes a gradient's direction, not its size, so copies whose gradients point the same way never separate and the
    added width is not used (P68, 2026-12-25: every widening at 0.01)."""
    assert SPLIT == 1.0
    for name, angle in _copies_gradient_angle(SPLIT).items():
        assert angle > 10.0, (name, angle)
    for name, angle in _copies_gradient_angle(SPLIT_BEFORE_RECORDED).items():
        assert angle < 2.0, (name, angle)


def test_a_split_of_no_size_is_refused() -> None:
    sd = _trained(16, 24).state_dict()
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="never separate"):
            widen_state_dict(sd, 2, 2, seed=45, split=bad)


@pytest.mark.parametrize("split", [SPLIT_BEFORE_RECORDED, SPLIT])
def test_the_split_is_exact_in_storage_and_the_copies_differ(split: float) -> None:
    old = _trained(16, 24, side_nets=True, branch_head=True).state_dict()
    new = widen_state_dict(old, 2, 2, seed=45, split=split)
    for pre in ("", "ussr_net."):
        # The trunk's copies: incoming weights, bias and LayerNorm identical, so their activations are.
        f_old, f_new = old[f"{pre}fusion_in.0.weight"], new[f"{pre}fusion_in.0.weight"]
        assert f_new.shape == (48, f_old.shape[1] + 32)
        assert torch.equal(f_new[:24], f_new[24:])
        for leaf in ("fusion_in.0.bias", "fusion_in.1.weight", "fusion_in.1.bias"):
            assert torch.equal(new[pre + leaf], old[pre + leaf].repeat(2))
        # The projections' copies read by the fusion layer: the shares sum to the old column exactly, and differ.
        for at, n in ((0, 0), (16, 32)):                   # board, card
            a, b = f_new[:24, n:n + 16], f_new[:24, n + 16:n + 32]
            assert torch.equal(a.double() + b.double(), f_old[:, at:at + 16].double())
            assert not torch.equal(a, b)
        assert torch.equal(f_new[:24, 64:], f_old[:, 32:])             # the globals, unchanged
        # Every reader of the trunk: the old column split across its copies, exactly; the rest of its input unchanged.
        for name in (f"{pre}policy_head.0.weight", f"{pre}pe_trunk.weight", f"{pre}branch_head_net.0.weight",
                     f"{pre}val_win_head.0.weight", f"{pre}defcon_risk_head.0.weight"):
            r_old, r_new = old[name], new[name]
            a, b = r_new[:, :24], r_new[:, 24:48]
            assert torch.equal(a.double() + b.double(), r_old[:, :24].double())
            assert not torch.equal(a, b)
            share = (a.double() / r_old[:, :24].double()).flatten()
            assert 0.05 * split < float((share - 0.5).abs().median()) < 0.5 * split     # ~0.5 * (1 +- split), some even
            assert torch.equal(r_new[:, 48:], r_old[:, 24:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU: the device a resume loads to")
def test_a_state_on_the_gpu_widens_exactly_as_on_the_cpu() -> None:
    """A resume loads the state to the trainer's device before widening it; the split's draws come from a CPU
    generator, so the GPU state must split exactly as the CPU one (probe (b), 2026-12-15, failed on the mixed devices).
    GPU-gated, like the host-copy tests: run on the GPU as acceptance for a change to grow.py."""
    sd = _trained(16, 24, side_nets=True).state_dict()
    cpu = widen_state_dict(sd, 2, 2, seed=45)
    gpu = widen_state_dict({n: t.cuda() for n, t in sd.items()}, 2, 2, seed=45)
    assert all(torch.equal(cpu[n], gpu[n].cpu()) for n in cpu)


def test_every_reader_of_the_trunk_is_split() -> None:
    """A tensor whose second dimension is the trunk width, outside the trunk itself, is one of TRUNK_READERS'."""
    old = _net(16, 24, side_nets=True, **ALL_HEADS).state_dict()
    readers = {f"{m}.0.weight" for m in TRUNK_READERS} | {f"{m}.weight" for m in TRUNK_READERS}
    for name, t in old.items():
        base = name.removeprefix("ussr_net.")
        if t.dim() == 2 and t.shape[1] in (24, 24 + 110) and not base.startswith("fusion_in."):
            assert base in readers, name


def test_the_seed_and_the_name_decide_the_split() -> None:
    sd = _trained(16, 24, side_nets=True).state_dict()
    a, b = widen_state_dict(sd, 2, 2, seed=45), widen_state_dict(sd, 2, 2, seed=45)
    assert all(torch.equal(a[n], b[n]) for n in a)
    c = widen_state_dict(sd, 2, 2, seed=46)
    assert not torch.equal(a["policy_head.0.weight"], c["policy_head.0.weight"])
    # A partial state (theta_0 of --head-l2-init-coef) splits as the full one does.
    part = {n: t for n, t in sd.items() if n.startswith(("policy_head.", "ussr_net.val_win_head."))}
    d = widen_state_dict(part, 2, 2, seed=45, dims={"": (16, 24), "ussr_net.": (16, 24)})
    assert all(torch.equal(d[n], a[n]) for n in d)


def test_adam_moments_follow_the_copies() -> None:
    old = _trained(16, 24, side_nets=True, branch_head=True).train()
    obs, masks = _batch()
    opt = torch.optim.AdamW(old.parameters(), lr=1e-3)
    logits, v_win, v_vp = old(obs, masks)
    (logits[torch.isfinite(logits)].clamp(-50, 50).sum() * 1e-3 + v_win.sum() + v_vp.sum()).backward()
    opt.step()
    names = [n for n, _ in old.named_parameters()]
    saved = opt.state_dict()
    widened = widen_optimizer_state(saved, names, old.state_dict(), 2, 2)
    idx = {n: i for i, n in enumerate(names)}
    for pre in ("", "ussr_net."):
        def st(d: Dict[str, Any], name: str, key: str) -> torch.Tensor:
            return d["state"][idx[pre + name]][key]
        # projection rows: copied, 1/k and 1/k^2
        assert torch.equal(st(widened, "lad_card.0.weight", "exp_avg"),
                           st(saved, "lad_card.0.weight", "exp_avg").repeat(2, 1) / 2)
        assert torch.equal(st(widened, "lad_board.1.weight", "exp_avg_sq"),
                           st(saved, "lad_board.1.weight", "exp_avg_sq").repeat(2) / 4)
        # trunk units: copied, 1/k and 1/k^2
        for leaf in ("fusion_in.0.bias", "fusion_in.1.weight", "fusion_in.1.bias"):
            assert torch.equal(st(widened, leaf, "exp_avg"), st(saved, leaf, "exp_avg").repeat(2) / 2)
            assert torch.equal(st(widened, leaf, "exp_avg_sq"), st(saved, leaf, "exp_avg_sq").repeat(2) / 4)
        # the fusion weight: its projection columns copied as they were, its rows copied at 1/k and 1/k^2
        f_old, f_new = st(saved, "fusion_in.0.weight", "exp_avg_sq"), st(widened, "fusion_in.0.weight", "exp_avg_sq")
        cols = torch.cat([f_old[:, :16].repeat(1, 2), f_old[:, 16:32].repeat(1, 2), f_old[:, 32:]], dim=1)
        assert torch.equal(f_new, cols.repeat(2, 1) / 4)
        # a reader's trunk columns keep the old column's moments; its other columns are unchanged
        for name in ("policy_head.0.weight", "pe_trunk.weight", "branch_head_net.0.weight"):
            r_old, r_new = st(saved, name, "exp_avg"), st(widened, name, "exp_avg")
            assert torch.equal(r_new, torch.cat([r_old[:, :24].repeat(1, 2), r_old[:, 24:]], dim=1))
        # every other parameter as it was
        assert torch.equal(st(widened, "policy_head.3.weight", "exp_avg"), st(saved, "policy_head.3.weight", "exp_avg"))
    new = _net(32, 48, seed=1, side_nets=True, branch_head=True).train()
    new.load_state_dict(widen_state_dict(old.state_dict(), 2, 2, seed=45))
    opt_new = torch.optim.AdamW(new.parameters(), lr=1e-3)
    opt_new.load_state_dict(widened)                       # the shapes line up
    # The copies separate: a few steps on the widened network move each copy's incoming weights differently.
    for _ in range(3):
        opt_new.zero_grad()
        logits, v_win, v_vp = new(obs, masks)
        (logits[torch.isfinite(logits)].clamp(-50, 50).sum() * 1e-3 + v_win.sum() + v_vp.sum()).backward()
        opt_new.step()
    for pre in ("", "ussr_net."):
        w = new.state_dict()[f"{pre}fusion_in.0.weight"]
        assert not torch.equal(w[:24], w[24:])
        p = new.state_dict()[f"{pre}lad_board.0.weight"]
        assert not torch.equal(p[:16], p[16:])


def test_the_trunk_is_widened_only_where_the_fusion_layer_is_the_whole_trunk() -> None:
    old = _net(16, 24, num_res_blocks=1).state_dict()
    with pytest.raises(ValueError, match="whole trunk"):
        widen_state_dict(old, 1, 2, seed=0)
    with pytest.raises(ValueError, match="integer multiple"):
        widen_factors(_net(16, 24).state_dict(), _net(16, 36).state_dict())
    level1 = _net(16, 24, side_nets=True, level1=dict(layers=1, dim=32, heads=4, mlp_mult=2, registers=2)).state_dict()
    with pytest.raises(ValueError, match="whole trunk; level1"):
        widen_state_dict(level1, 1, 2, seed=0)
    record = _net(16, 24, record_gru_dim=16, obs_features=ts.OBS_FEATURE_TURN_RECORD).state_dict()
    with pytest.raises(ValueError, match="whole trunk; rec_gru_out"):
        widen_state_dict(record, 1, 2, seed=0)


def _blob(tmp_path: Any, net: LadderNet, ref: LadderNet, ema: bool) -> tuple[str, torch.optim.AdamW]:
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    obs, masks = _batch(8)
    net.train()
    logits, v_win, v_vp = net(obs, masks)
    (v_win.sum() + v_vp.sum()).backward()
    opt.step()
    net.eval()
    blob: Dict[str, Any] = {"model_state_dict": net.state_dict(), "reference_state_dict": ref.state_dict(),
                            "optimizer_state_dict": opt.state_dict(),
                            "optimizer_param_names": [n for n, _ in net.named_parameters()],
                            "total_env_steps": 1000, "iteration": 3, "elapsed_seconds": 1.0, "seed": 45,
                            "torch_rng_state": torch.get_rng_state(), "numpy_rng_state": np.random.get_state(),
                            "ema_state_dict": ref.state_dict() if ema else None}
    path = os.path.join(str(tmp_path), "resume.pt")
    torch.save(blob, path)
    return path, opt


def test_load_resume_state_widens_a_side_split_network_its_reference_and_its_average(tmp_path: Any) -> None:
    old = _trained(16, 24, seed=0, side_nets=True, branch_head=True)
    ref = _trained(16, 24, seed=7, side_nets=True, branch_head=True)
    path, _ = _blob(tmp_path, old, ref, ema=True)
    new, new_ref = (_net(32, 48, seed=s, side_nets=True, branch_head=True) for s in (1, 2))
    trainer = SimpleNamespace(device="cpu", optimizer=torch.optim.AdamW(new.parameters(), lr=1e-3),
                              reference_net=new_ref, total_env_steps=0)
    state = load_resume_state(path, new, trainer, seed=45, widen=True)
    assert state["total_env_steps"] == 1000
    obs, masks = _batch()
    ema = _net(32, 48, seed=3, side_nets=True, branch_head=True)
    ema.load_state_dict(state["ema_state_dict"])
    for a, b in ((old, new), (ref, new_ref), (ref, ema)):
        obs64 = obs.double()
        assert _max_rel_diff(_outputs(a.double(), obs64, masks), _outputs(b.double(), obs64, masks)) < 1e-12
    params = dict(new.named_parameters())
    for name in ("fusion_in.1.weight", "ussr_net.fusion_in.1.weight"):           # the moments came along, widened
        assert trainer.optimizer.state[params[name]]["exp_avg"].shape == (48,)


def test_pi_ref_equal_to_the_network_widens_identically(tmp_path: Any) -> None:
    old = _trained(16, 24, side_nets=True)
    ref = _net(16, 24, side_nets=True)
    ref.load_state_dict(old.state_dict())
    path, _ = _blob(tmp_path, old, ref, ema=False)
    torch.save(dict(torch.load(path, weights_only=False), reference_state_dict=old.state_dict()), path)
    new, new_ref = _net(32, 48, seed=1, side_nets=True), _net(32, 48, seed=2, side_nets=True)
    trainer = SimpleNamespace(device="cpu", optimizer=torch.optim.AdamW(new.parameters(), lr=1e-3),
                              reference_net=new_ref, total_env_steps=0)
    load_resume_state(path, new, trainer, seed=45, widen=True)
    a, b = new.state_dict(), new_ref.state_dict()
    assert all(torch.equal(a[n], b[n]) for n in a)


def test_a_sphere_grown_after_a_widened_trunk_is_refused(tmp_path: Any) -> None:
    old = _net(16, 24)
    path, _ = _blob(tmp_path, old, old, ema=False)
    new = _net(16, 48, sphere_blocks=1, sphere_carry_norm=True)
    trainer = SimpleNamespace(device="cpu", optimizer=torch.optim.AdamW(new.parameters(), lr=1e-3),
                              reference_net=_net(16, 48, sphere_blocks=1, sphere_carry_norm=True), total_env_steps=0)
    with pytest.raises(ValueError, match="whole trunk"):
        load_resume_state(path, new, trainer, seed=45, widen=True, grow_sphere=True)
