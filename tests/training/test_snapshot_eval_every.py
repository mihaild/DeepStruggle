"""--snapshot-eval-every-steps: snapshots on their own interval, the snapshot evaluation on a coarser grid.

Measured on a live run (2026-12-05): at 10M snapshots and ~105k steps/s the evaluation every snapshot (600 games and
the probe suite) took ~21 s of each ~95 s interval, 18-19% of wall time. The flag moves only the evaluation; the
snapshot file, resume_state.pt, the tagged resume states and the pool stay where they were, and unset it changes
nothing. Each case is a real (tiny, CPU) run of the training loop with the evaluation replaced by a recorder.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Union

import pytest
import torch

import ai.training.generic_trainer as gt
from ai.training.train import build_parser
from tools.scripts import launch_flags, run_codes

_SNAP = re.compile(r"^snapshot_(\d+)steps\.pt$")
#: 2 envs x 8 steps: 16 env steps an iteration, so every interval below is crossed exactly.
_TINY: Dict[str, Any] = dict(arch="v2", num_envs=2, buffer_size=8, batch_size=16, device="cpu", cuda_graphs=False,
                             tensorboard=False, eval_games_per_side=0, tf32=False, seed=1)
SNAP = 32
EVAL = 8 * SNAP


def _snapshot_steps(out_dir: str) -> List[int]:
    return sorted(int(m.group(1)) for f in os.listdir(out_dir) if (m := _SNAP.match(f)))


def _run(monkeypatch: pytest.MonkeyPatch, out_dir: str, train_steps: int, eval_every: Optional[int],
         resume: Optional[str] = None) -> List[Union[int, str]]:
    """Train; return the step of each snapshot evaluation (the newest snapshot file when it ran), "final" last."""
    calls: List[Union[int, str]] = []

    def record(**kw: Any) -> Dict[str, float]:
        if not kw["add_to_opponents_after"]:
            calls.append("final")
        else:
            steps = _snapshot_steps(kw["out_dir"])
            calls.append(steps[-1] if steps else 0)      # 0: the start, before any snapshot of this run's
        return {}

    monkeypatch.setattr(gt, "evaluate_and_log_snapshot", record)
    gt.train_pipeline(**_TINY, train_steps=train_steps, snapshot_every_steps=SNAP,
                      snapshot_eval_every_steps=eval_every, output_dir=out_dir, resume=resume)
    return calls


def test_unset_evaluates_every_snapshot(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    out = str(tmp_path / "run")
    calls = _run(monkeypatch, out, 8 * SNAP, None)
    assert calls == [0, *range(SNAP, 8 * SNAP + 1, SNAP), "final"], calls
    assert _snapshot_steps(out) == list(range(SNAP, 8 * SNAP + 1, SNAP))


def test_a_coarser_grid_moves_the_evaluation_and_nothing_else(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    base, coarse = str(tmp_path / "base"), str(tmp_path / "coarse")
    _run(monkeypatch, base, 2 * EVAL, None)
    calls = _run(monkeypatch, coarse, 2 * EVAL, EVAL)
    # The start, each multiple of the grid, and the final evaluation.
    assert calls == [0, EVAL, 2 * EVAL, "final"], calls
    # A snapshot at every interval all the same, and the same training: the weights match the run evaluated each time.
    assert _snapshot_steps(coarse) == list(range(SNAP, 2 * EVAL + 1, SNAP))
    for name in ("snapshot_final.pt", f"snapshot_{EVAL + SNAP}steps.pt"):
        a = torch.load(os.path.join(base, name), weights_only=True)
        b = torch.load(os.path.join(coarse, name), weights_only=True)
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a), name
    meta = launch_flags._metadata(coarse)
    assert meta["snapshot_eval_every_steps"] == EVAL and launch_flags._metadata(base)["snapshot_eval_every_steps"] is None


def test_a_resume_mid_grid_evaluates_at_the_next_multiple(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    first, second = str(tmp_path / "first"), str(tmp_path / "second")
    assert _run(monkeypatch, first, EVAL + SNAP, EVAL) == [0, EVAL, "final"]
    # Resumed at EVAL + SNAP: the next evaluation is at 2 x EVAL, not at the first snapshot after the resume.
    calls = _run(monkeypatch, second, 3 * EVAL, EVAL, resume=first)
    assert calls[1:] == [2 * EVAL, 3 * EVAL, "final"], calls
    assert _snapshot_steps(second) == list(range(EVAL + 2 * SNAP, 3 * EVAL + 1, SNAP))


def test_a_nonpositive_grid_is_refused() -> None:
    with pytest.raises(ValueError, match="snapshot_eval_every_steps must be positive"):
        gt.train_pipeline(train_steps=1_000, snapshot_every_steps=100, snapshot_eval_every_steps=0)


def test_the_flag_is_bookkeeping_not_recipe() -> None:
    """Changing it keeps a continuation's run code: neither an A, R nor V flag, and no blind spot on older runs."""
    assert build_parser().parse_args([]).snapshot_eval_every_steps is None
    assert build_parser().parse_args(["--snapshot-eval-every-steps", "80000000"]).snapshot_eval_every_steps == 80_000_000
    assert run_codes.category("snapshot_eval_every_steps") == "B"
    assert "snapshot_eval_every_steps" in launch_flags.UNCHECKED_BY_DESIGN
