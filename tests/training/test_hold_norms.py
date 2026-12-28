"""--hold-norms (ai/models/hold_norms.py): every Linear followed by a LayerNorm kept at one norm while it trains -- the
function untouched by each projection, the turn a step gives set by the learning rate alone, undecayed, its rate on a
table of its own, the norms carried by the resume state."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import pytest
import torch

import ai.training.generic_trainer as gt
from ai.models.hold_norms import NormHold, held_parameters, parse_rate, rate_multiplier, split_side
from ai.models.rescale import normed_linears, turn_degrees
from ai.training.nash_pg import make_optimizer, optimizer_param_names
from ai.training.train import build_parser
from tests.training.test_grow import _batch, _max_rel_diff, _net, _outputs, _trained
from tests.training.test_rescale import HEADS, _no_eps
from tests.training.test_side_split import CFG
from tools.scripts import launch_flags, run_codes


def test_each_projection_leaves_the_function_as_it_was() -> None:
    net = _no_eps(_trained(16, 24, **HEADS)).double()
    hold = NormHold(net)
    obs, masks = _batch()
    g = torch.Generator().manual_seed(0)
    params = dict(net.named_parameters())
    held = held_parameters(net)
    for scale in (1e-3, 0.3):                       # one step's size, and a change no step makes
        with torch.no_grad():
            for n in held:
                params[n].add_(torch.randn(params[n].shape, generator=g, dtype=torch.float64) * scale)
        before = _outputs(net, obs.double(), masks)
        others = {n: p.detach().clone() for n, p in params.items() if n not in held}
        hold.project()
        assert _max_rel_diff(before, _outputs(net, obs.double(), masks)) < 1e-11
        for n, p in others.items():
            assert torch.equal(p, params[n]), n
        for n, t in hold.targets.items():
            assert float(params[f"{n}.weight"].detach().norm()) == pytest.approx(t, rel=1e-12)
    assert set(hold.layers) == set(normed_linears(net)) and any(n.startswith("ussr_net.") for n in hold.layers)


def test_a_layer_no_step_touched_keeps_its_bits() -> None:
    net = _trained(16, 24, **HEADS)
    hold = NormHold(net)
    before = {n: p.detach().clone() for n, p in net.named_parameters()}
    hold.project()
    for n, p in net.named_parameters():
        assert torch.equal(p, before[n]), n


def _turns(held: bool, steps: int, every: int) -> Dict[str, List[float]]:
    """Mean turn a step of each normalised layer, over consecutive windows of `every` optimiser steps, under gradients
    that are fresh noise of one size: the regime in which a weight grows and only its norm changes the turn (a small
    network's own gradients vary several-fold from window to window, held or not)."""
    net = _net(16, 24, seed=2, **HEADS)
    opt = make_optimizer(net, 1e-2, held=held_parameters(net) if held else None)
    layers = normed_linears(net)
    if held:
        NormHold(net).attach(opt)
    g = torch.Generator().manual_seed(9)
    params = dict(net.named_parameters())
    prev = {n: params[f"{n}.weight"].detach().clone() for n in layers}
    out: Dict[str, List[float]] = {n: [] for n in layers}
    acc = {n: 0.0 for n in layers}
    for i in range(steps):
        for p in params.values():
            p.grad = torch.randn(p.shape, generator=g)
        opt.step()
        for n in layers:
            w = params[f"{n}.weight"].detach()
            acc[n] += turn_degrees(prev[n], w)
            prev[n] = w.clone()
        if (i + 1) % every == 0:
            for n in layers:
                out[n].append(acc[n] / every)
                acc[n] = 0.0
    return out


def test_the_turn_per_update_stays_where_the_plain_trainers_falls() -> None:
    plain, held = _turns(False, 600, 100), _turns(True, 600, 100)
    for n in plain:
        assert held[n][-1] == pytest.approx(held[n][1], rel=0.05), (n, held[n])
        assert plain[n][-1] < 0.75 * plain[n][1], (n, plain[n])


def test_steps_at_float32s_resolution_do_not_drift() -> None:
    """A real run's step lengthens a layer by about 1e-7 of its norm, so each factor is a rounding away from 1."""
    ends = {}
    for held in (False, True):
        net = _net(16, 24, seed=2, **HEADS)
        params = dict(net.named_parameters())
        layers = normed_linears(net)
        opt = make_optimizer(net, 8e-5, held=held_parameters(net) if held else None)
        if held:
            NormHold(net).attach(opt)
        first = {n: float(params[f"{n}.weight"].detach().double().norm()) for n in layers}
        g = torch.Generator().manual_seed(4)
        for _ in range(3000):
            for p in params.values():
                p.grad = torch.randn(p.shape, generator=g)
            opt.step()
        ends[held] = {n: float(params[f"{n}.weight"].detach().double().norm()) / first[n] - 1.0 for n in layers}
    assert max(abs(x) for x in ends[True].values()) < 1e-6, ends[True]
    assert min(abs(x) for x in ends[False].values()) > 1e-4, ends[False]      # free, they wander


def test_held_layers_are_undecayed_groups_of_their_own_in_model_order() -> None:
    net = _net(16, 24, **HEADS)
    names = held_parameters(net)
    opt = make_optimizer(net, 1e-3, weight_decay=1e-4, lr_mults={"fusion_in.0.weight": 0.5}, held=names)
    assert optimizer_param_names(opt, net) == [n for n, _ in net.named_parameters()]
    by_id = {id(p): n for n, p in net.named_parameters()}
    for g in opt.param_groups:
        for p in g["params"]:
            n = by_id[id(p)]
            assert bool(g.get("held", False)) == (n in names), n
            assert g["weight_decay"] == (0.0 if n in names else 1e-4), n
            assert g["lr_mult"] == (0.5 if n == "fusion_in.0.weight" else 1.0), n
    # Off, the optimiser every earlier run had.
    assert len(make_optimizer(net, 1e-3, weight_decay=1e-4).param_groups) == 1


def test_the_rate_table_is_a_power_law_between_its_points() -> None:
    pts = parse_rate(["4800e6:0.678", "2400000000:1"])
    assert pts == [(2.4e9, 1.0), (4.8e9, 0.678)]
    assert rate_multiplier(1e9, pts) == 1.0 and rate_multiplier(9e9, pts) == 0.678
    assert rate_multiplier(4.8e9, pts) == pytest.approx(0.678)
    assert rate_multiplier(2.4e9 * 2 ** 0.5, pts) == pytest.approx(0.678 ** 0.5)
    assert rate_multiplier(5.0, []) == 1.0
    for bad in (["5"], ["a:1"], ["5:0"], ["0:1"], ["5:1", "5:2"], ["5:nan"]):
        with pytest.raises(ValueError):
            parse_rate(bad)


def test_targets_of_other_layers_are_refused() -> None:
    net = _net(16, 24)
    with pytest.raises(ValueError, match="normalised layers"):
        NormHold(net, {"fusion_in.0": 1.0})
    assert split_side("ussr_net.fusion_in.0") == ("ussr", "fusion_in.0") and split_side("lad_card.0") == ("us", "lad_card.0")


# What train_pipeline takes itself is not part of its ladder_config.
_LADDER = {**{k: v for k, v in CFG.items() if k not in ("categorical_value", "obs_features")},
           "side_nets": True, "head_norm": False}
_TINY: Dict[str, Any] = dict(arch="ladder", ladder_config=_LADDER, num_envs=2, buffer_size=8, batch_size=16,
                             device="cpu", cuda_graphs=False, tensorboard=False, eval_games_per_side=0, tf32=False, seed=1,
                             snapshot_every_steps=64, lr=1e-3, per_player_gae=True,
                             afterstate_value_coef=1.0, afterstate_frac=1.0)


def _train(monkeypatch: pytest.MonkeyPatch, out: str, steps: int, **kw: Any) -> List[Dict[str, Any]]:
    monkeypatch.setattr(gt, "evaluate_and_log_snapshot", lambda **_: {})
    args: Dict[str, Any] = {**_TINY, "train_steps": steps, "output_dir": out, **kw}
    gt.train_pipeline(**args)
    with open(os.path.join(out, "training_metrics.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _norms(sd: Dict[str, torch.Tensor], layers: List[str]) -> Dict[str, float]:
    return {n: float(sd[f"{n}.weight"].norm()) for n in layers}


def test_a_held_run_its_continuation_and_its_release(monkeypatch: pytest.MonkeyPatch, tmp_path: Any, capsys: Any) -> None:
    out = str(tmp_path / "run")
    kw = dict(hold_norms=True, hold_norms_rate=["64:1", "256:0.25"])
    rows = _train(monkeypatch, out, 128, **kw)
    start = torch.load(os.path.join(out, "snapshot_0s.pt"), weights_only=True)
    blob = torch.load(os.path.join(out, "resume_state.pt"), weights_only=False)
    targets = blob["held_norms"]
    assert targets == pytest.approx(_norms(start, list(targets)), rel=1e-6)
    assert _norms(blob["model_state_dict"], list(targets)) == pytest.approx(targets, rel=1e-6)
    assert not torch.equal(start["fusion_in.0.weight"], blob["model_state_dict"]["fusion_in.0.weight"])
    # The scheduled rate is the unheld layers'; the held ones' follows the table.
    assert {r["lr"] for r in rows} == {1e-3}
    assert rows[0]["held_lr"] == 1e-3 and rows[-1]["held_lr"] < 1e-3
    lrs = {bool(g.get("held", False)): g["lr"] for g in blob["optimizer_state_dict"]["param_groups"]}
    assert lrs[False] == 1e-3 and lrs[True] == pytest.approx(rows[-1]["held_lr"])

    _train(monkeypatch, out, 256, resume=out, **kw)
    text = capsys.readouterr().out
    assert "at the norms the state was held at" in text, text
    cont = torch.load(os.path.join(out, "resume_state.pt"), weights_only=False)
    assert cont["held_norms"] == targets
    assert _norms(cont["model_state_dict"], list(targets)) == pytest.approx(targets, rel=1e-6)

    free = str(tmp_path / "free")
    rows = _train(monkeypatch, free, 384, resume=os.path.join(out, "resume_state.pt"))
    assert "lets them grow" in capsys.readouterr().out
    assert "held_lr" not in rows[-1]
    assert torch.load(os.path.join(free, "resume_state.pt"), weights_only=False)["held_norms"] is None


def test_a_rescaling_branch_holds_the_snapshots_norms(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    out, arm = str(tmp_path / "run"), str(tmp_path / "arm")
    _train(monkeypatch, out, 256)
    snap = os.path.join(out, "snapshot_64steps.pt")
    _train(monkeypatch, arm, 320, resume=os.path.join(out, "resume_state.pt"), resume_rescale_norms_from=snap, hold_norms=True)
    held = torch.load(os.path.join(arm, "resume_state.pt"), weights_only=False)["held_norms"]
    assert held == pytest.approx(_norms(torch.load(snap, weights_only=True), list(held)), rel=1e-5)


def test_the_turn_is_logged_over_whole_intervals() -> None:
    net = _net(16, 24)
    hold = NormHold(net)
    hold.mark(2_400_000_000 + 4_000_000)
    assert hold.turns(2_400_000_000 + 9_990_000) is None
    assert hold.turns(2_400_000_000 + 10_010_000) is None       # 6M since the start: not an interval
    with torch.no_grad():
        w = dict(net.named_parameters())["fusion_in.0.weight"]
        w.add_(torch.randn(w.shape) * 0.1)
    got = hold.turns(2_400_000_000 + 20_000_000)
    assert got is not None and got["fusion_in.0"] > 1.0 and got["lad_board.0"] == pytest.approx(0.0, abs=1e-2)
    assert got["span_steps"] == 9_990_000


def test_refusals(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    with pytest.raises(ValueError, match="give both"):
        _train(monkeypatch, str(tmp_path / "a"), 32, hold_norms_rate=["1:1"])
    with pytest.raises(ValueError, match="head-l2"):
        _train(monkeypatch, str(tmp_path / "b"), 32, hold_norms=True, head_l2_init_coef=1e-4)


def test_the_flags_and_the_recorded_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    ns = build_parser().parse_args([])
    assert ns.hold_norms is False and ns.hold_norms_rate is None
    out = str(tmp_path / "run")
    _train(monkeypatch, out, 32, hold_norms=True, hold_norms_rate=["64:1", "128:0.5"])
    got = launch_flags.launch_settings(out)
    assert got["hold_norms"] is True and got["hold_norms_rate"] == ["64:1", "128:0.5"]
    assert {run_codes.category(k) for k in ("hold_norms", "hold_norms_rate")} == {"R"}
    plain = str(tmp_path / "plain")
    _train(monkeypatch, plain, 32)
    assert not {"hold_norms", "hold_norms_rate"} & set(launch_flags.launch_settings(plain))
