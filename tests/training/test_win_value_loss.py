"""--win-value-loss (owner, 2026-11-30): the win head fitted by the cross-entropy of p(win) = sigmoid(2x) against
(return + 1) / 2 instead of the squared error of tanh(x).

Held to: the default ("mse") is the update as it was, bit for bit, and never reads the head before its tanh; the
cross-entropy, at twice its weight, has MSE's gradient at x = 0 (and 2 (v - t) everywhere, without MSE's (1 - v^2));
its target is soft (a draw 0.5) and clipped to [0, 1]; it trains every row the win head is trained on -- the
decisions, the pre-deal and afterstate rows; the critic prior is added in log-odds; each side's network still gets the
gradient of its own rows alone under --side-independent-update, plain and compiled; every read of v_win outside the
update stays tanh(x); a network with no tanh win head, an unknown value and the other modes are refused; the setting
is recorded and read by launch_flags as a recipe flag."""

from __future__ import annotations

import hashlib
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import ai.training.nash_pg as nash_pg
import tests.training.test_side_independent_update as tsi
from ai.models.coldwar_net_v2 import ColdWarNetV2
from ai.models.ladder_net import create_ladder_net
from ai.training import train as train_cli
from ai.training.nash_pg import (NashPGTrainer, check_win_head_logits, prior_apply, prior_apply_logit, win_bce_rows,
                                 win_head_logits)
from bindings.ts_env import TsVectorizedEnv
from tests.training.test_launch_flags import _lf, _run
from tests.training.test_side_split import CFG
from tools.scripts import run_codes


def _trainer(net: Optional[nn.Module] = None, **kw: Any) -> NashPGTrainer:
    torch.manual_seed(0)
    np.random.seed(0)
    args: Dict[str, Any] = dict(active_net=create_ladder_net("cpu", **CFG) if net is None else net,
                                env=TsVectorizedEnv(num_envs=8, base_seed=7), num_envs=8, buffer_size=48,
                                batch_size=96, lr=3e-4, eta=0.1, ref_update_freq=500, cuda_graphs=False,
                                device=torch.device("cpu"), per_player_gae=True, afterstate_value_coef=1.0,
                                afterstate_frac=1.0, predeal_value_coef=1.0, num_epochs=1)
    args.update(kw)
    return NashPGTrainer(**args)


def _update_hash(**kw: Any) -> str:
    t = _trainer(**kw)
    t.collect_rollouts()
    torch.manual_seed(12)
    t.train_step()
    h = hashlib.sha256()
    for p in t.active_net.parameters():
        h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


def _copies(net: nn.Module) -> List[ColdWarNetV2]:
    return [m for m in net.modules() if isinstance(m, ColdWarNetV2)]


# --- the loss itself ------------------------------------------------------------------------------------------------

def test_twice_the_cross_entropy_has_mse_s_gradient_at_even_positions() -> None:
    """d/dx (tanh x - t)^2 = 2 (v - t)(1 - v^2) is -2t at x = 0; d/dx BCE(sigmoid(2x), (t+1)/2) = v - t is -t there:
    at twice its weight the cross-entropy's gradient at x = 0 is MSE's. Away from 0 it is 2 (v - t), MSE's without
    the (1 - v^2) factor -- so a saturated head still learns from a target on the other side."""
    t = torch.tensor([-1.0, -0.6, -0.1, 0.0, 0.3, 0.8, 1.0], dtype=torch.float64)
    x0 = torch.zeros_like(t, requires_grad=True)
    (g_mse,) = torch.autograd.grad(((torch.tanh(x0) - t) ** 2).sum(), x0)
    x1 = torch.zeros_like(t, requires_grad=True)
    (g_bce,) = torch.autograd.grad(win_bce_rows(2.0 * x1, t).sum(), x1)
    assert torch.allclose(g_mse, -2.0 * t) and torch.allclose(g_bce, g_mse)
    x = torch.tensor([-12.0, -3.0, -0.4, 0.2, 1.5, 4.0, 12.0], dtype=torch.float64, requires_grad=True)
    (g,) = torch.autograd.grad(win_bce_rows(2.0 * x, t).sum(), x)
    assert torch.allclose(g, 2.0 * (torch.tanh(x) - t))
    # a saturated head (x = -12) against a win: MSE's gradient is gone, the cross-entropy's is not
    xs = torch.tensor([-12.0], dtype=torch.float64, requires_grad=True)
    (gm,) = torch.autograd.grad(((torch.tanh(xs) - 1.0) ** 2).sum(), xs)
    xb = torch.tensor([-12.0], dtype=torch.float64, requires_grad=True)
    (gb,) = torch.autograd.grad(win_bce_rows(2.0 * xb, torch.ones(1, dtype=torch.float64)).sum(), xb)
    assert abs(float(gm)) < 1e-8 and float(gb) == pytest.approx(-4.0)


def test_the_target_is_soft_and_clipped() -> None:
    """(t + 1) / 2: a draw (t = 0) is a target of 0.5, whose loss is least at x = 0; a return outside [-1, 1] counts as
    the end it passed."""
    z = torch.linspace(-3.0, 3.0, 601, dtype=torch.float64)
    draw = win_bce_rows(z, torch.zeros_like(z))
    assert float(z[int(draw.argmin())]) == pytest.approx(0.0)
    assert float(draw.min()) == pytest.approx(2.0 * np.log(2.0))
    lean = win_bce_rows(z, torch.full_like(z, 0.5))           # p = 0.75: least where sigmoid(z) = 0.75
    assert float(torch.sigmoid(z[int(lean.argmin())])) == pytest.approx(0.75, abs=0.01)
    zz = torch.tensor([-2.0, 0.0, 2.0], dtype=torch.float64)
    assert torch.equal(win_bce_rows(zz, torch.full_like(zz, 1.7)), win_bce_rows(zz, torch.ones_like(zz)))
    assert torch.equal(win_bce_rows(zz, torch.full_like(zz, -4.0)), win_bce_rows(zz, -torch.ones_like(zz)))


def test_the_prior_in_log_odds_is_prior_apply() -> None:
    """The critic prior on the logit z = 2x: tanh((z + shift) / 2) is prior_apply's value of tanh(x) (no clamp)."""
    x = torch.tensor([-2.0, -0.5, 0.0, 0.7, 2.0], dtype=torch.float64)
    shift = torch.tensor([0.4, 0.0, -1.1, 0.9, -0.3], dtype=torch.float64)
    v = prior_apply(torch.tanh(x), shift)
    z = prior_apply_logit(2.0 * x, shift)
    assert torch.allclose(torch.tanh(0.5 * z), v)
    assert float(z[1]) == float(2.0 * x[1])                  # an unshifted row is untouched


# --- the network's switch -------------------------------------------------------------------------------------------

def test_the_head_before_its_tanh_is_read_only_inside_the_switch() -> None:
    net = create_ladder_net("cpu", **{**CFG, "side_nets": True})
    net.eval()
    obs = torch.from_numpy(np.asarray(TsVectorizedEnv(num_envs=4, base_seed=3).reset_all()[0])).float()
    v = net(obs, None)[1]
    with win_head_logits(net, True):
        assert all(m.win_logit_out for m in _copies(net))
        x = net(obs, None)[1]
        xv = net.forward_value(obs)
    assert not any(m.win_logit_out for m in _copies(net))
    assert torch.equal(torch.tanh(x), v) and torch.equal(xv, x)
    assert torch.equal(net(obs, None)[1], v)
    with win_head_logits(net, False):
        assert torch.equal(net(obs, None)[1], v)


# --- the update -----------------------------------------------------------------------------------------------------

def test_the_default_update_is_the_mse_update_and_never_reads_the_logit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default is "mse", and its update never takes the head before the tanh (the before/after hash of this
    update was checked against the code before the switch when it was written: identical)."""
    seen: List[bool] = []
    orig = ColdWarNetV2._win_out

    def spy(self: ColdWarNetV2, head: nn.Module, h: torch.Tensor) -> torch.Tensor:
        seen.append(self.win_logit_out)
        return orig(self, head, h)
    monkeypatch.setattr(ColdWarNetV2, "_win_out", spy)
    a = _update_hash()
    assert seen and not any(seen)
    monkeypatch.setattr(ColdWarNetV2, "_win_out", orig)
    assert a == _update_hash(win_value_loss="mse")
    assert a != _update_hash(win_value_loss="bce")


def test_every_win_value_row_takes_the_cross_entropy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under bce the decisions, the pre-deal rows and the afterstate rows all go through win_bce_rows -- one epoch
    reads each once -- and the network is back to tanh(x) when the update ends; the logged val_loss is the
    cross-entropy and win_value_mse the squared error beside it."""
    rows: List[int] = []
    orig = nash_pg.win_bce_rows

    def spy(z: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        rows.append(int(z.numel()))
        return orig(z, target)
    t = _trainer(win_value_loss="bce", buffer_size=96)
    t.collect_rollouts()
    t.train_step()
    t.collect_rollouts()
    monkeypatch.setattr(nash_pg, "win_bce_rows", spy)
    m = t.train_step()
    n_all = t.buffer.buffer_size * t.num_envs
    assert int(m["afterstate_rows"]) > 0 and int(m["predeal_rows"]) > 0
    assert sum(rows) == n_all + int(m["predeal_rows"]) + int(m["afterstate_rows"])
    assert not any(c.win_logit_out for c in _copies(t.active_net))
    assert m["val_loss"] > m["win_value_mse"] > 0.0
    t.collect_rollouts()                                      # the rollout reads tanh(x) again
    assert float(t.buffer.values_win.abs().max()) <= 1.0


def _close(a: List[torch.Tensor], b: List[torch.Tensor], rel: float = 1e-4) -> bool:
    """Every tensor of `a` within `rel` of `b`'s norm."""
    return all(float((x - y).norm()) <= rel * float(y.norm()) for x, y in zip(a, b))


def test_side_independence_holds_under_the_cross_entropy(monkeypatch: pytest.MonkeyPatch) -> None:
    """--side-independent-update with bce: the US network's gradient is its own rows' alone -- bitwise with the USSR
    rows (and the USSR network) changed, on the plain and the compiled side-split update; to rounding with them removed.

    Why not bitwise with them removed: the cross-entropy's backward is sigmoid(z) - p, and ATen's CPU sigmoid gives
    a row in the SIMD body of the loop 1 ulp apart from the same row in its scalar tail. Removing rows moves the US
    rows between the two -- which rows, by the CPU's vector width (AVX2 here passed bitwise, GitHub's AVX-512 runners
    did not). Position, not the other side's values: changing those keeps every row where it was, and stays bitwise.
    The squared error (sub, mul) is exact on either path, so its test (test_side_independent_update) stays bitwise."""
    orig = tsi._trainer

    def bce_trainer(side_independent: bool = True, net: Optional[nn.Module] = None, **kw: Any) -> NashPGTrainer:
        return orig(side_independent, net, win_value_loss="bce", **kw)
    monkeypatch.setattr(tsi, "_trainer", bce_trainer)
    base = tsi._us_grads(True, tsi._unchanged)
    assert _close(tsi._us_grads(True, tsi._us_rows_only), base)
    # The tolerance still sees the pooled update, whose US gradient removing the USSR rows moves by ~50%.
    assert not _close(tsi._us_grads(False, tsi._us_rows_only), tsi._us_grads(False, tsi._unchanged))
    assert tsi._same(tsi._us_grads(True, tsi._ussr_changed), base)
    assert not tsi._same(tsi._us_grads(False, tsi._ussr_changed), tsi._us_grads(False, tsi._unchanged))
    compiled = tsi._us_grads(True, tsi._unchanged, compiled=True)
    assert tsi._same(tsi._us_grads(True, tsi._ussr_changed, compiled=True), compiled)
    monkeypatch.setattr(tsi, "_trainer", orig)
    assert not tsi._same(base, tsi._us_grads(True, tsi._unchanged))     # bce is not mse


# --- refusals and records -------------------------------------------------------------------------------------------

class _NoTanh(nn.Module):
    def forward(self, obs: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Any:
        raise AssertionError("never run")


def test_refusals() -> None:
    with pytest.raises(ValueError, match="win-value-loss must be one of"):
        _trainer(win_value_loss="huber")
    with pytest.raises(ValueError, match="ColdWarNetV2"):
        check_win_head_logits(_NoTanh())
    net = create_ladder_net("cpu", **CFG)
    net.val_win_head[-1] = nn.Identity()                      # type: ignore[index]
    with pytest.raises(ValueError, match="end in a tanh"):
        check_win_head_logits(net)
    # --categorical-value replaces the VP head; the win head keeps its tanh, so it is accepted
    check_win_head_logits(create_ladder_net("cpu", **{**CFG, "categorical_value": True}))
    check_win_head_logits(create_ladder_net("cpu", **{**CFG, "side_heads": True}))


def test_the_cli_refuses_it_outside_the_rl_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["train.py", "--mode", "warmup", "--win-value-loss", "bce"])
    with pytest.raises(SystemExit):
        train_cli.main()


def test_it_is_a_recorded_recipe_flag() -> None:
    lf = _lf()
    assert lf._defaults()["win_value_loss"] == "mse"
    assert run_codes.category("win_value_loss") == "R"
    old = _run({"run_name": "E9-A8-R169-S45"})
    assert lf.recorded(old)["win_value_loss"] == "mse" and "win_value_loss" not in lf.non_default(old)
    new = _run({"run_name": "E9-A8-R169-S45", "win_value_loss": "bce"})
    assert lf.non_default(new)["win_value_loss"] == "bce"
