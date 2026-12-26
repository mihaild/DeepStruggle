"""--resume-rescale-norms-from (ai/models/rescale.py, P68): every Linear followed by a LayerNorm scaled to its norm in an
earlier snapshot, in both sides' networks and pi_ref, Adam's moments to match -- the function unchanged, the turn a step
gives those layers larger by 1 / factor."""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import pytest
import torch
import torch.nn as nn

import ts_engine as ts
from ai.models.hold_norms import held_parameters
from ai.models.ladder_net import LadderNet
from ai.models.rescale import (normed_linears, other_matrices, rescale_factors, rescale_optimizer_state,
                               rescale_state_dict, turn_degrees)
from ai.training.generic_trainer import load_resume_state
from tests.training.test_grow import _batch, _blob, _max_rel_diff, _net, _outputs, _trained

HEADS: Dict[str, Any] = dict(side_nets=True, branch_head=True, play_mode_head=True)
#: Every layer of the base's network (A48) that a LayerNorm follows, in each side's network.
LAYERS = ("global_proj.0", "lad_board.0", "lad_card.0", "fusion_in.0", "policy_head.0", "val_win_head.0", "val_vp_head.0",
          "defcon_risk_head.0")


#: Networks with a module that adds to a normalised layer's output before its LayerNorm, and that module's name.
ADDENDS: List[Tuple[Dict[str, Any], str]] = [
    (dict(level1=dict(layers=1, dim=32, heads=4, mlp_mult=2, registers=2)), "level1"),
    (dict(value_temp_inputs=True), "value_temp"),
    (dict(record_layers=1, record_dim=32, record_queries=2, obs_features=ts.OBS_FEATURE_TURN_RECORD), "rec_trunk_out"),
    (dict(record_scatter_dim=8, record_scatter_proj=16, obs_features=ts.OBS_FEATURE_TURN_RECORD), "rec_scatter_out"),
    (dict(record_gru_dim=16, obs_features=ts.OBS_FEATURE_TURN_RECORD), "rec_gru_out")]


def _shrunk(net: LadderNet, f: float) -> Dict[str, torch.Tensor]:
    """An 'earlier snapshot': the network's shapes with other directions and `f` times the norms, layer by layer."""
    g = torch.Generator().manual_seed(3)
    out = {}
    for i, (n, t) in enumerate(net.state_dict().items()):
        r = torch.randn(t.shape, generator=g)
        out[n] = r * (float(t.norm()) * f * (1.0 + 0.05 * (i % 5)) / float(r.norm()))
    return out


def _no_eps(net: LadderNet) -> LadderNet:
    for m in net.modules():
        if isinstance(m, nn.LayerNorm):
            m.eps = 0.0
    return net


def test_the_layers_are_the_linears_a_layernorm_follows() -> None:
    net = _net(16, 24, **HEADS)
    assert sorted(normed_linears(net)) == sorted(p + n for p in ("", "ussr_net.") for n in LAYERS)
    left = other_matrices(net.state_dict(), normed_linears(net))
    for n in ("policy_head.3.weight", "pe_trunk.weight", "branch_head_net.0.weight", "play_mode_head_net.0.weight"):
        assert n in left and f"ussr_net.{n}" in left


def test_the_norms_reach_the_snapshots_and_the_function_stays() -> None:
    old = _trained(16, 24, **HEADS)
    snap = _shrunk(old, 0.2)
    layers = normed_linears(old)
    factors = rescale_factors(old.state_dict(), snap, layers)
    new = _net(16, 24, seed=1, **HEADS)
    # In float64 throughout: f W stored in float32 is rounded, which is not what this test is about.
    new.double().load_state_dict(rescale_state_dict(old.double().state_dict(), factors))
    sd_old, sd_new = old.state_dict(), new.state_dict()
    for n, t in sd_new.items():
        mod, _, leaf = n.rpartition(".")
        if mod in layers:
            assert torch.allclose(t, sd_old[n] * factors[mod], rtol=1e-12, atol=0.0)
            if leaf == "weight":
                assert float(t.norm()) == pytest.approx(float(snap[n].double().norm()), rel=1e-9)
        else:
            assert torch.equal(t, sd_old[n]), n
    obs, masks = _batch()
    with_eps = _max_rel_diff(_outputs(old, obs.double(), masks), _outputs(new, obs.double(), masks))
    exact = _max_rel_diff(_outputs(_no_eps(old), obs.double(), masks), _outputs(_no_eps(new), obs.double(), masks))
    assert exact < 1e-12                     # without the LayerNorms' epsilon the two are one function
    assert exact < with_eps < 1e-2           # with it, the only difference (these small test layers feel it most)


def test_adams_moments_follow_and_the_step_turns_the_layer_further() -> None:
    """The rescaled layer's gradient is 1 / f of the old one, so with its moments scaled to match Adam's step is the old
    step, element for element, on a weight f times the size: the turn is 1 / f larger."""
    old = _no_eps(_trained(16, 24, **HEADS).double())
    obs, masks = _batch()
    f = 0.2
    layers = normed_linears(old)
    factors = {n: f for n in layers}
    opt_old = torch.optim.AdamW(old.parameters(), lr=1e-5, eps=1e-30, weight_decay=0.0)

    def step(net: LadderNet, opt: torch.optim.Optimizer) -> None:
        opt.zero_grad()
        logits, v_win, v_vp = net(obs.double(), masks)
        (logits[torch.isfinite(logits)].clamp(-50, 50).sum() * 1e-3 + v_win.sum() + v_vp.sum()).backward()
        opt.step()

    for _ in range(3):
        step(old, opt_old)
    names = [n for n, _ in old.named_parameters()]
    new = _no_eps(_net(16, 24, seed=1, **HEADS).double())
    new.load_state_dict(rescale_state_dict(old.state_dict(), factors))
    opt_new = torch.optim.AdamW(new.parameters(), lr=1e-5, eps=1e-30, weight_decay=0.0)
    opt_new.load_state_dict(rescale_optimizer_state(opt_old.state_dict(), names, factors))
    w0 = {n: p.detach().clone() for n, p in old.named_parameters()}
    v0 = {n: p.detach().clone() for n, p in new.named_parameters()}
    step(old, opt_old)
    step(new, opt_new)
    p_old, p_new = dict(old.named_parameters()), dict(new.named_parameters())
    for n in layers:
        w = f"{n}.weight"
        d_old, d_new = p_old[w].detach() - w0[w], p_new[w].detach() - v0[w]
        if not bool(d_old.any()):
            continue                                                             # the DEFCON-risk head is not in this loss
        assert torch.allclose(d_new, d_old, rtol=1e-5, atol=1e-12), n
        a, b = turn_degrees(w0[w], p_old[w].detach()), turn_degrees(v0[w], p_new[w].detach())
        assert b / a == pytest.approx(1.0 / f, rel=0.02), n
    for n in ("policy_head.3.weight", "ussr_net.pe_trunk.weight"):               # a layer left alone steps as it did
        assert torch.allclose(p_new[n], p_old[n], rtol=1e-9, atol=1e-12)


def _trainer(net: LadderNet, ref: LadderNet) -> SimpleNamespace:
    return SimpleNamespace(device="cpu", optimizer=torch.optim.AdamW(net.parameters(), lr=1e-3), reference_net=ref,
                           total_env_steps=0)


@pytest.mark.parametrize("widen", [False, True])
def test_a_resume_rescales_the_network_its_reference_and_the_moments(tmp_path: Any, widen: bool,
                                                                     capsys: pytest.CaptureFixture[str]) -> None:
    old, ref = _trained(16, 24, seed=0, **HEADS), _trained(16, 24, seed=7, **HEADS)
    path, opt = _blob(tmp_path, old, ref, ema=True)
    snap = os.path.join(str(tmp_path), "snapshot_600steps.pt")
    torch.save(_shrunk(old, 0.25), snap)
    k = 2 if widen else 1
    new, new_ref = (_net(16 * k, 24 * k, seed=s, **HEADS) for s in (1, 2))
    trainer = _trainer(new, new_ref)
    state = load_resume_state(path, new, trainer, seed=45, widen=widen, rescale_from=snap)
    said = capsys.readouterr().out
    assert "[resume rescale] 16 layers" in said and "ussr_net.fusion_in.0:" in said and "pe_trunk.weight" in said
    factors = rescale_factors(old.state_dict(), torch.load(snap, weights_only=False), normed_linears(old))
    ema = _net(16 * k, 24 * k, seed=3, **HEADS)
    ema.load_state_dict(state["ema_state_dict"])
    obs, masks = _batch()
    for a, b in ((old, new), (ref, new_ref), (ref, ema)):                       # pi_ref and the average by the network's
        f = factors["global_proj.0"]                                            # factors, not their own
        assert torch.allclose(b.state_dict()["global_proj.0.weight"].double(),
                              a.state_dict()["global_proj.0.weight"].double() * f)
        x, y = _outputs(_no_eps(a.double()), obs.double(), masks), _outputs(_no_eps(b.double()), obs.double(), masks)
        assert _max_rel_diff(x, y) < 1e-5                                       # the weights are stored in float32
    if not widen:
        p_old, p_new = dict(old.named_parameters()), dict(new.named_parameters())
        for n in ("fusion_in.0.weight", "ussr_net.val_win_head.0.bias", "pe_trunk.weight"):
            f = factors.get(n.rpartition(".")[0], 1.0)
            if p_old[n] not in opt.state:
                continue
            s_old, s_new = opt.state[p_old[n]], trainer.optimizer.state[p_new[n]]
            assert torch.allclose(s_new["exp_avg"].double(), s_old["exp_avg"].double() / f, atol=0.0)
            assert torch.allclose(s_new["exp_avg_sq"].double(), s_old["exp_avg_sq"].double() / f ** 2, atol=0.0)
            assert float(s_new["step"]) == float(s_old["step"])


def test_what_it_cannot_do_it_refuses(tmp_path: Any) -> None:
    old = _trained(16, 24, **HEADS)
    path, _ = _blob(tmp_path, old, old, ema=False)
    other = os.path.join(str(tmp_path), "snapshot_700steps.pt")
    torch.save(_net(32, 24, **HEADS).state_dict(), other)                        # another network's shapes
    new, ref = _net(16, 24, seed=1, **HEADS), _net(16, 24, seed=2, **HEADS)
    with pytest.raises(ValueError, match="same network"):
        load_resume_state(path, new, _trainer(new, ref), seed=45, rescale_from=other)
    shared = _trained(16, 24)
    path_shared, _ = _blob(tmp_path, shared, shared, ema=False)
    with pytest.raises(ValueError, match="combines with --resume-widen only"):
        load_resume_state(path_shared, shared, _trainer(shared, shared), seed=45, rescale_from=other, grow_tokens=True)
    with pytest.raises(ValueError, match="head-norm"):
        normed_linears(_net(16, 24, head_norm=True, **HEADS))
    for extra, name in ADDENDS:
        net = _net(16, 24, **HEADS, **extra)
        for refuses in (normed_linears, held_parameters):
            with pytest.raises(ValueError, match=f"network with {name} "):
                refuses(net)
    sd = old.state_dict()
    layers: List[str] = normed_linears(old)
    with pytest.raises(ValueError, match="missing from the snapshot"):
        rescale_factors(sd, {n: t for n, t in sd.items() if n != "fusion_in.0.weight"}, layers)
    with pytest.raises(ValueError, match="norm"):
        rescale_factors(sd, dict(sd, **{"fusion_in.0.weight": torch.zeros_like(sd["fusion_in.0.weight"])}), layers)
