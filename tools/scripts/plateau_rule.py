#!/usr/bin/env python3
"""The rate-drop rule in its rollback form: has a run stopped improving, and what would the drop be?

A run's weight averages are each played against its own average some steps earlier (`tools/tournament.py --output-json`). When
the newer average has gained less than `--min-gain` points (over 50) in `--reads` consecutive reads, the steps of that flat stretch bought nothing,
and the drop is best tried from the state before them: the control -- those same steps at the old rate -- has already been run.
The tool says whether the rule fires, names the state, and prints the branch's command and the paired read that will judge it.
It launches nothing, and it is not a decision: every branch needs the owner's word.

    PYTHONPATH=.:build/release .venv/bin/python tools/scripts/plateau_rule.py <run-dir> <report.json> <report.json> ...

Each report is one match with the run's newer average as either player and its older one as the other (`swa_<lo>-<hi>M.pt`: the
steps are read from the names). Exit 0: the rule fires; 1: it does not; 2: the inputs do not support an answer.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tools.lib.average_window import SWA_WINDOW_M, average_window
from tools.scripts.launch_flags import check_command, command_flags, launch_settings

_SCHEDULE = ("lr_schedule", "lr_schedule_start", "lr_schedule_span", "lr_schedule_every", "lr_schedule_values", "lr_min")
#: A saved state further than this from the step the rule names is another state, not that one (they are 80M apart).
_STATE_TOLERANCE = 45_000_000


@dataclass(frozen=True)
class Read:
    """The newer average's score (percent) against the older one, both named by the last step they cover (M)."""
    old_m: int
    new_m: int
    score: float
    se: float


def parse_read(report: Dict[str, Any], run_name: str) -> Read:
    m = report["matchup"]
    ends: List[int] = []
    for label in (str(m["agent_a"]), str(m["agent_b"])):
        w = average_window(label)
        if w is None or label.rsplit("@", 1)[0] != run_name:
            raise ValueError(f"{label!r} is not a weight average of {run_name}")
        ends.append(w[1])
    if ends[0] == ends[1]:
        raise ValueError(f"both players are the average at {ends[0]}M")
    score, se = 100.0 * float(m["score"]["mean"]), 100.0 * float(m["score"]["se_deals"])
    return Read(min(ends), max(ends), score if ends[0] > ends[1] else 100.0 - score, se)


def flat_stretch(reads: Sequence[Read], need: int, min_gain: float) -> List[Read]:
    """The latest consecutive reads that each gained less than `min_gain` points; empty when there are fewer than `need`."""
    out: List[Read] = []
    for r in sorted(reads, key=lambda r: r.new_m, reverse=True):
        if r.score - 50.0 >= min_gain:
            break
        out.append(r)
    return out[::-1] if len(out) >= need else []


def saved_state(run_dir: str, step_m: int) -> Tuple[int, str]:
    steps = [int(m[1]) for f in os.listdir(run_dir) for m in [re.fullmatch(r"resume_(\d+)steps\.pt", f)] if m]
    best = min(steps, key=lambda s: abs(s - step_m * 1_000_000), default=None)
    if best is None or abs(best - step_m * 1_000_000) > _STATE_TOLERANCE:
        raise ValueError(f"{run_dir} keeps no resume state near {step_m}M")
    return best, os.path.join(run_dir, f"resume_{best}steps.pt")


def logged_rate(run_dir: str, step: int) -> float:
    """The rate the run was training at when it reached `step`, from its metrics."""
    best: Optional[Tuple[int, float]] = None
    with open(os.path.join(run_dir, "training_metrics.jsonl"), encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if isinstance(row.get("lr"), (int, float)) and "total_steps" in row:
                d = abs(int(row["total_steps"]) - step)
                if best is None or d < best[0]:
                    best = (d, float(row["lr"]))
    if best is None:
        raise ValueError(f"{run_dir} logs no learning rate")
    return best[1]


def branch_flags(run_dir: str, rate: float, state: str, budget: int) -> List[str]:
    """The run's own flags with a constant `rate`, from `state`. What the run did once when it was itself branched (`--resume-...`)
    is already in the state and is left out."""
    settings = {k: v for k, v in launch_settings(run_dir).items()
                if k not in _SCHEDULE and k not in ("lr", "train_steps") and not k.startswith("resume")}
    parts, bad = command_flags(settings)
    problems = bad + check_command(parts, settings)
    if problems:
        raise ValueError(f"today's train.py cannot relaunch {run_dir}: " + "; ".join(problems))
    return parts + [f"--lr {rate:g}", "--lr-schedule constant", f"--resume {shlex.quote(state)}", f"--train-steps {budget}",
                    "--snapshot-eval-every-steps 80000000"]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("reports", nargs="+", help="tournament JSON reports, newer average against the run's own older one")
    ap.add_argument("--reads", type=int, default=2, help="consecutive flat reads that make the rule fire (default 2)")
    ap.add_argument("--min-gain", type=float, default=1.0,
                    help="points over 50 a read must gain to count as improvement (default 1.0)")
    ap.add_argument("--factor", type=float, default=0.5, help="the branch's rate over the run's rate at the state (default 0.5)")
    ap.add_argument("--deals", type=int, default=4000, help="deals a side of the judging match (default 4000)")
    a = ap.parse_args(argv)
    run_dir = a.run_dir.rstrip("/")
    name = re.sub(r"_\d{8}_\d{6}$", "", os.path.basename(run_dir))
    try:
        if a.reads < 1 or not 0.0 < a.factor < 1.0:
            raise ValueError("--reads must be at least 1 and --factor between 0 and 1")
        reads: List[Read] = []
        for p in a.reports:
            with open(p, encoding="utf-8") as f:
                reads.append(parse_read(json.load(f), name))
        reads.sort(key=lambda r: r.new_m)
        lags = {r.new_m - r.old_m for r in reads}
        if len(lags) > 1:
            raise ValueError(f"the reads look back different distances ({sorted(lags)}M): one gain threshold does not fit them")
        if any(y.old_m != x.new_m for x, y in zip(reads, reads[1:])):
            raise ValueError("the reads do not follow one another: each must start where the one before ended")
        for r in reads:
            print(f"{r.new_m}M against its own average at {r.old_m}M: {r.score:.1f}% +- {r.se:.2f} "
                  f"({'flat' if r.score - 50.0 < a.min_gain else 'gained'})")
        flat = flat_stretch(reads, a.reads, a.min_gain)
        if not flat:
            print(f"The rule does not fire: it needs {a.reads} flat reads in a row at the end (under {50 + a.min_gain:g}%).")
            return 1
        step, state = saved_state(run_dir, flat[0].old_m)
        rate, last = logged_rate(run_dir, step), logged_rate(run_dir, flat[-1].new_m * 1_000_000)
        flags = branch_flags(run_dir, rate * a.factor, state, step + (flat[-1].new_m - flat[0].old_m) * 1_000_000)
    except (ValueError, KeyError, OSError) as e:
        print(f"plateau_rule: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    print(f"The rule fires: nothing gained from {flat[0].old_m}M to {flat[-1].new_m}M. Roll back to {state}")
    print(f"The run's rate there: {rate:g}; the branch's: {rate * a.factor:g} (x{a.factor:g}), constant.")
    if abs(last - rate) > 1e-3 * rate:
        print(f"NOTE: the run's own rate went on to {last:g} by {flat[-1].new_m}M, so the control is not one constant rate.")
    print("\nThe branch (NOT launched; it needs the owner's word, a run name with its R code and a --description):")
    print("  tools/scripts/check_engine_fresh.sh && TRITON_CACHE_DIR=.triton_cache PYTHONPATH=.:build/release \\")
    print("    .venv/bin/python tools/train.py \\\n      " + " \\\n      ".join(flags + ["--run-name <name>@<step>M+<R code>", "--description <...>"]))
    print("\nThe paired read that judges it, at each step below: the branch against the run itself at the same step, the same steps "
          "behind both\n(averages from tools/scripts/average_weights.py; "
          f"a branch younger than {SWA_WINDOW_M}M is averaged over what it has):")
    for r in flat:
        w = f"swa_{r.new_m - SWA_WINDOW_M}-{r.new_m}M.pt"
        print(f"  PYTHONPATH=.:build/release .venv/bin/python tools/tournament.py --models <branch-dir>/{w} {shlex.quote(run_dir + '/' + w)} "
              f"--games-per-side {a.deals} --temperature 0 --chance keyedev --output-json <report.json>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
