"""P28 step 2: --lr-schedule and --ema-weights (ai/training/schedule.py)."""

from __future__ import annotations

import math
from typing import Dict

import pytest
import torch
import torch.nn as nn

from ai.training.generic_trainer import resolve_lr_schedule_start
from ai.training.schedule import WeightEMA, scheduled_lr, warmup_factor


def _leg(start_steps: int, **kw: object) -> Dict[str, object]:
    leg: Dict[str, object] = {"lr": 3e-4, "lr_schedule": "step", "lr_schedule_every": 110_000_000,
                              "lr_schedule_values": [1e-4, 3e-5], "lr_schedule_span": 200_000_000, "lr_min": 3e-5,
                              "lr_schedule_start": None, "start_steps": start_steps}
    leg.update(kw)
    return leg


def test_an_unchanged_continuation_keeps_counting_its_schedule() -> None:
    """R8 launched at 0 and continued in place at 165M: the schedule still counts from 0, so 230M runs 3e-5, where
    restarting it at the leg ran 3e-4 again."""
    legs = [_leg(0), _leg(165_000_000)]
    start = resolve_lr_schedule_start(None, 165_000_000, legs, in_place=True)
    assert start == 0
    assert scheduled_lr(230_000_000, 3e-4, "step", start=start, every=110_000_000, values=(1e-4, 3e-5)) == 3e-5
    # A third leg reads the second's recorded resolution.
    legs = [_leg(0, lr_schedule_start_resolved=0), _leg(165_000_000, lr_schedule_start_resolved=0),
            _leg(300_000_000)]
    assert resolve_lr_schedule_start(None, 300_000_000, legs, in_place=True) == 0


def test_a_run_whose_legs_restarted_the_schedule_carries_on_without_a_jump() -> None:
    """Legs written before resolutions were recorded each restarted the schedule at their own start: the leg from
    165M trained at 1e-4 up to 300M. Continuing at 300M keeps that leg's start (1e-4 still), where counting from
    the first leg's 0 would have dropped to 3e-5 mid-run."""
    legs = [_leg(0), _leg(165_000_000), _leg(300_000_000)]
    start = resolve_lr_schedule_start(None, 300_000_000, legs, in_place=True)
    assert start == 165_000_000
    kw = dict(kind="step", every=110_000_000, values=(1e-4, 3e-5))
    assert scheduled_lr(299_000_000, 3e-4, start=165_000_000, **kw) == scheduled_lr(300_000_000, 3e-4, start=start,
                                                                                     **kw) == 1e-4


def test_a_branch_a_changed_schedule_or_an_explicit_start_counts_from_its_own() -> None:
    legs = [_leg(0), _leg(165_000_000)]
    assert resolve_lr_schedule_start(None, 165_000_000, legs, in_place=False) == 165_000_000   # a branch
    assert resolve_lr_schedule_start(40, 165_000_000, legs, in_place=True) == 40                # explicit
    changed = [_leg(0, lr_schedule="constant"), _leg(165_000_000)]                              # switched on here
    assert resolve_lr_schedule_start(None, 165_000_000, changed, in_place=True) == 165_000_000
    assert resolve_lr_schedule_start(None, 0, [_leg(0)], in_place=False) == 0                  # a new run


def test_constant_is_the_base_rate_everywhere() -> None:
    for s in (0, 10**6, 10**9):
        assert scheduled_lr(s, 3e-4) == 3e-4


def test_step_schedule_steps_down_every_interval_from_its_start() -> None:
    kw = dict(kind="step", start=560_000_000, every=60_000_000, values=(1e-4, 3e-5))
    assert scheduled_lr(100_000_000, 3e-4, **kw) == 3e-4          # before the start
    assert scheduled_lr(560_000_000, 3e-4, **kw) == 3e-4
    assert scheduled_lr(619_999_999, 3e-4, **kw) == 3e-4
    assert scheduled_lr(620_000_000, 3e-4, **kw) == 1e-4
    assert scheduled_lr(680_000_000, 3e-4, **kw) == 3e-5
    assert scheduled_lr(900_000_000, 3e-4, **kw) == 3e-5          # the last value holds


def test_cosine_runs_from_the_base_rate_to_the_floor_over_its_span() -> None:
    kw = dict(kind="cosine", start=0, span=200, lr_min=3e-5)
    assert math.isclose(scheduled_lr(0, 3e-4, **kw), 3e-4)
    assert math.isclose(scheduled_lr(100, 3e-4, **kw), (3e-4 + 3e-5) / 2)
    assert math.isclose(scheduled_lr(200, 3e-4, **kw), 3e-5)
    assert math.isclose(scheduled_lr(10_000, 3e-4, **kw), 3e-5)


def test_warmup_ramps_linearly_from_zero_over_its_steps_then_holds() -> None:
    assert warmup_factor(0, 50_000_000) == 0.0
    assert warmup_factor(25_000_000, 50_000_000) == pytest.approx(0.5)
    assert warmup_factor(50_000_000, 50_000_000) == 1.0
    assert warmup_factor(12_400_000_000, 50_000_000) == 1.0      # a branch from a trained state: untouched
    assert warmup_factor(0, 0) == 1.0 and warmup_factor(10, 0) == 1.0   # 0 is no warmup
    with pytest.raises(ValueError):
        warmup_factor(0, -1)


def test_an_unknown_schedule_is_refused() -> None:
    with pytest.raises(ValueError):
        scheduled_lr(0, 3e-4, kind="linear")


def test_the_average_moves_by_one_minus_exp_of_steps_over_tau() -> None:
    live = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        live.weight.fill_(0.0)
    ema = WeightEMA(live, tau_steps=100.0)
    with torch.no_grad():
        live.weight.fill_(1.0)
    alpha = ema.update(live, 100)
    assert math.isclose(alpha, 1 - math.exp(-1))
    assert torch.allclose(ema.state_dict()["weight"], torch.full((1, 2), alpha))
    # the live weights are untouched, and the average is not trainable
    assert torch.allclose(live.weight, torch.ones(1, 2))
    assert not any(p.requires_grad for p in ema.model.parameters())


def test_the_average_restores_from_a_saved_state() -> None:
    live = nn.Linear(2, 1, bias=False)
    saved = {"weight": torch.full((1, 2), 0.25)}
    ema = WeightEMA(live, tau_steps=10.0, state=saved)
    assert torch.allclose(ema.state_dict()["weight"], torch.full((1, 2), 0.25))
