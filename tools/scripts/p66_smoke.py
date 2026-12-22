#!/usr/bin/env python3
"""P66's and P67's days on our own card (research/plans/P66_clean_transformer.md, "A day on our own card"): the commands, derived
from the base's own launch, and the read of what they wrote. **Prints by default; runs only with --go.** Nothing here is
approved to run: the owner approved the CPU code work (2026-12-21), not the smoke test or any GPU run.

Three steps, each a subcommand:

* ``speed`` -- (i) the real trainer for S and M, 32-bit and 16-bit token blocks, compiled, at batches 32,768 and
  65,536: eight short runs (``--speed-steps`` each, past the compile), then ``speed-report`` reads each one's median
  steps_per_sec over its second half.
* ``rate`` -- (ii) 30M steps of S at peak rates 3e-4, 1.5e-4 and 7.5e-5, each with a 10M linear warm-up
  (``--lr-warmup-steps``); then ``rate-report`` prints, per update, the approximate KL (each side), clip fraction,
  entropy and value loss beside the base's at the same steps, and each arm's means over 10-30M against the base's
  (0.0022 / 0.11 over its first 30M).
* ``fast-start`` -- (iii) the chosen rate from scratch to 400M, then ``read`` plays its 200M and 400M snapshots against
  the base's own snapshots at those steps and against J1's best (tools/tournament.py, --chance keyedev).

Flags: the base's (E9-A48-R219-S45) as tools/scripts/launch_flags.py reconstructs them, with only these changed --
the architecture (the token path with 8 registers read out, per-country head as the base; the base's grouped
projections off; coup_loss_slot in --obs-features as the width run E9-A53-R219-S45, on the gated engine: no leaky_stop),
--token-no-decay (the plan's optimiser change; a recipe flag), the warm-up and the rate, plus bookkeeping (steps,
cadence, the output directory). ``diff`` prints that difference by code category before anything runs; after a launch,
``tools/scripts/launch_flags.py <base> --diff <run>`` checks what the run recorded. No A/R codes are allocated: the
runs write under /workspace/data/scratch/p66/ with no --run-name.

    PYTHONPATH=.:build/release .venv/bin/python tools/scripts/p66_smoke.py diff
    PYTHONPATH=.:build/release .venv/bin/python tools/scripts/p66_smoke.py speed            # prints the 8 commands
    PYTHONPATH=.:build/release .venv/bin/python tools/scripts/p66_smoke.py speed --go       # runs them, one at a time
    PYTHONPATH=.:build/release .venv/bin/python tools/scripts/p66_smoke.py speed-report
    PYTHONPATH=.:build/release .venv/bin/python tools/scripts/p66_smoke.py rate [--go]
    PYTHONPATH=.:build/release .venv/bin/python tools/scripts/p66_smoke.py rate-report
    PYTHONPATH=.:build/release .venv/bin/python tools/scripts/p66_smoke.py fast-start --lr 1.5e-4 [--go]
    PYTHONPATH=.:build/release .venv/bin/python tools/scripts/p66_smoke.py read [--go]

**P67** (research/plans/P67_two_level_network.md; the owner's go for the CPU work 2026-12-21, the GPU steps not approved):
the two-level network -- level 2 exactly the width run's network (A53: projections 512, fusion 960, a network a side,
coup_loss_slot), level 1 P66's S or M with 8 registers -- derived from the WIDTH RUN's launch (E9-A53-R219-S45), with only
level 1's flags, its compile / chunk / precision, --token-no-decay, its rate and warm-up and bookkeeping changed:

* ``p67-diff``; ``p67-speed`` / ``speed-report``: S and M, fp32 / bf16 level 1, compiled, batches 32,768 and 65,536;
* ``p67-rate`` / ``rate-report``: 30M steps with level 2 at R219's 3e-4 and level 1 at x1, x0.5, x0.25 of it
  (--level1-lr-mult), level 1 alone warmed up over 10M (--level1-warmup-steps; level 2 trains as the width run did);
* ``p67-fast-start --level1-mult X`` to 400M; ``read`` (the newest fast start, P66's or P67's) against the base's and the
  width run's snapshots at 200M and 400M and J1's best.

Expected speed on the 4090 (estimate, research note in the P67 report): S about 18k to 30k steps a second, M 9k to 15k.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from tools.scripts import launch_flags
from tools.scripts.run_codes import category

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHECKPOINTS = "/workspace/data/checkpoints"
#: The base run: its flags are the smoke's, its first 400M the comparison.
BASE = os.path.join(CHECKPOINTS, "E9-A48-R219-S45_20261203_222755")
#: J1's best (E8-A8-R102-S44's SWA), the fixed reference of the reads.
J1_BEST = os.path.join(CHECKPOINTS, "E8-A8-R102-S44_20261030_200841", "swa_13520-13600M.pt")
OUT = "/workspace/data/scratch/p66/smoke"

#: The two sizes (P66, "Two sizes"): blocks, width, heads; the MLP twice the width; 8 registers read out.
SIZES: Dict[str, Dict[str, Any]] = {
    "S": dict(ladder_token_layers=3, ladder_token_dim=128, ladder_token_heads=4),
    "M": dict(ladder_token_layers=4, ladder_token_dim=192, ladder_token_heads=6),
}
#: Rows per checkpointed pass of the token path (--ladder-token-chunk; the function unchanged, memory only). The 203
#: tokens' activations do not fit a 32,768-row minibatch in 24 GB (J5 ran 1,024 rows at 16,384).
CHUNK = {"S": 2048, "M": 1024}
RATES = (3e-4, 1.5e-4, 7.5e-5)
#: P67: the update's minibatch in this many groups of whole plays (--level1-groups), and a chunk no group reaches, so
#: nothing is recomputed. RTX 4090, 2026-12-22, batch 32,768, bf16 level 1: S 5.96 s an update against 7.07 with the
#: chunks' recompute, M 10.25 against 12.44; 4-8 groups (S) and 6-8 (M) are level, 12 slower.
LEVEL1_GROUPS = 6
LEVEL1_CHUNK = 4096
#: P67: the width run, whose network is level 2 and whose launch the two-level runs are derived from.
WIDTH = os.path.join(CHECKPOINTS, "E9-A53-R219-S45_20261216_084126")
#: P67: level 1's rate as a multiple of level 2's (R219's 3e-4): 3e-4, 1.5e-4, 7.5e-5.
LEVEL1_MULTS = (1.0, 0.5, 0.25)
LEVEL1 = {"S": dict(ladder_level1_layers=3, ladder_level1_dim=128, ladder_level1_heads=4),
          "M": dict(ladder_level1_layers=4, ladder_level1_dim=192, ladder_level1_heads=6)}


def level1_settings(size: str, precision: str, mult: float, warmup: int, batch: Optional[int] = None
                    ) -> Dict[str, Any]:
    """The width run's settings with level 1 of `size` added: its compile, chunk and precision, the token-path decay
    exclusions, its rate multiple and its own warm-up; level 2 and everything else as the width run."""
    s = dict(launch_flags.launch_settings(WIDTH))
    s.update(LEVEL1[size])
    s.update(ladder_level1_mlp_mult=2, ladder_level1_registers=8, ladder_token_compile=True,
             ladder_token_chunk=LEVEL1_CHUNK, level1_groups=LEVEL1_GROUPS, token_no_decay=True, level1_lr_mult=float(mult),
             level1_warmup_steps=int(warmup))
    if precision != "bf16":
        s["ladder_token_precision"] = "fp32"           # bf16 is the GPU default ("auto")
    if "leaky_stop" in list(s.get("obs_features") or []):
        raise SystemExit("the width run reads leaky_stop; the smoke runs the gated engine's view")
    if batch is not None:
        s["batch_size"] = int(batch)
    return s
WARMUP = 10_000_000


def base_settings() -> Dict[str, Any]:
    """The base's launch settings, as tools/scripts/launch_flags.py reconstructs them (today's parser's dests)."""
    return dict(launch_flags.launch_settings(BASE))


def token_settings(size: str, precision: str, lr: float, warmup: int, batch: Optional[int] = None) -> Dict[str, Any]:
    """The base's settings with the token transformer in place of the grouped network, the rate and the warm-up."""
    s = base_settings()
    s.update(SIZES[size])
    # 16-bit is the token path's default on the GPU ("auto": bf16 autocast there), so it needs no flag; 32-bit is
    # --ladder-token-precision fp32.
    s.update(ladder_token_main=True, ladder_token_mlp_mult=2, ladder_token_registers=8, ladder_token_readout="registers",
             ladder_entity_proj_dim=0, ladder_token_compile=True,
             ladder_token_precision="auto" if precision == "bf16" else "fp32",
             ladder_token_chunk=CHUNK[size], token_no_decay=True, lr=float(lr), lr_warmup_steps=int(warmup))
    if s["ladder_token_precision"] == "auto":
        s.pop("ladder_token_precision")                # the default: no flag
    feats = list(s.get("obs_features") or [])
    if "coup_loss_slot" not in feats:
        feats.append("coup_loss_slot")                 # the width run's observation (A53), on the gated engine
    if "leaky_stop" in feats:
        raise SystemExit("the base reads leaky_stop; the smoke runs the gated engine's view (no leaky_stop)")
    s["obs_features"] = feats
    if batch is not None:
        s["batch_size"] = int(batch)
    return s


def command(settings: Dict[str, Any], out_dir: str, steps: int, description: str, extra: Dict[str, Any]) -> str:
    s = dict(settings)
    s.update(extra)
    s.update(train_steps=int(steps), output_dir=out_dir, description=description)
    s.pop("run_name", None)
    flags, bad = launch_flags.command_flags(s)
    if bad:
        raise SystemExit(f"settings today's train.py cannot express: {bad}")
    problems = launch_flags.check_command(flags, s)
    if problems:
        raise SystemExit("the command does not parse back to its settings: " + "; ".join(problems))
    return ("tools/scripts/check_engine_fresh.sh && TRITON_CACHE_DIR=.triton_cache PYTHONPATH=.:build/release "
            ".venv/bin/python tools/train.py " + " ".join(flags))


def settings_diff(a: Dict[str, Any], b: Dict[str, Any]) -> List[Tuple[str, str, Any, Any]]:
    """(code category, dest, base value, new value) for every setting that differs."""
    out = []
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            out.append((category(k), k, a.get(k), b.get(k)))
    return out


def run(cmds: List[str], go: bool) -> None:
    for c in cmds:
        print(c, flush=True)
        if go:
            print(f"[p66 smoke] {time.strftime('%H:%M:%S')} running", flush=True)
            if subprocess.run(c, shell=True, cwd=REPO).returncode != 0:
                raise SystemExit("[p66 smoke] a step failed; stopping")
    if not go:
        print("# printed only: --go runs them, one at a time (the smoke is not approved to run)", flush=True)


def _stamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def _rows(run_dir: str, upto: Optional[float] = None) -> List[Dict[str, Any]]:
    rows = []
    with open(os.path.join(run_dir, "training_metrics.jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if "total_steps" not in d:
                continue
            if upto is not None and d["total_steps"] > upto:
                break
            rows.append(d)
    return rows


def _latest(pattern: str) -> List[str]:
    return sorted(glob.glob(os.path.join(OUT, pattern)))


# ------------------------------------------------------------------ the steps


def cmd_diff(_: argparse.Namespace) -> None:
    b = base_settings()
    for size in SIZES:
        print(f"# {size}, 16-bit token blocks, rate 1.5e-4 -- what differs from {os.path.basename(BASE)}:")
        for cat, k, x, y in settings_diff(b, token_settings(size, "bf16", 1.5e-4, WARMUP)):
            print(f"  {cat}  {k}: {x!r} -> {y!r}")


def cmd_speed(a: argparse.Namespace) -> None:
    cmds = []
    for size in SIZES:
        for precision in ("fp32", "bf16"):
            for batch in (32768, 65536):
                label = f"speed_{size}_{precision}_{batch}"
                cmds.append(command(token_settings(size, precision, 3e-4, 0, batch), f"{OUT}/{label}_{_stamp()}",
                                    a.speed_steps, f"P66 smoke (i): {label}, not a training run",
                                    {"snapshot_every_steps": 10 ** 12, "snapshot_eval_every_steps": 10 ** 12,
                                     "eval_games_per_side": 2}))
    run(cmds, a.go)


def cmd_p67_diff(_: argparse.Namespace) -> None:
    b = dict(launch_flags.launch_settings(WIDTH))
    for size in LEVEL1:
        print(f"# P67 {size}, level 1 at x0.5 -- what differs from {os.path.basename(WIDTH)}:")
        for cat, k, x, y in settings_diff(b, level1_settings(size, "bf16", 0.5, WARMUP)):
            print(f"  {cat}  {k}: {x!r} -> {y!r}")


def cmd_p67_speed(a: argparse.Namespace) -> None:
    cmds = []
    for size in LEVEL1:
        for precision in ("fp32", "bf16"):
            for batch in (32768, 65536):
                label = f"speed_p67_{size}_{precision}_{batch}"
                cmds.append(command(level1_settings(size, precision, 1.0, 0, batch), f"{OUT}/{label}_{_stamp()}",
                                    a.speed_steps, f"P67 smoke (i): {label}, not a training run",
                                    {"snapshot_every_steps": 10 ** 12, "snapshot_eval_every_steps": 10 ** 12,
                                     "eval_games_per_side": 2}))
    run(cmds, a.go)


def cmd_p67_rate(a: argparse.Namespace) -> None:
    cmds = [command(level1_settings(a.size, a.precision, m, WARMUP), f"{OUT}/rate_p67_{a.size}_x{m:g}_{_stamp()}",
                    30_000_000, f"P67 smoke (ii): {a.size}, level 1 at x{m:g} of 3e-4 (10M warm-up), 30M", {})
            for m in LEVEL1_MULTS]
    run(cmds, a.go)


def cmd_p67_fast_start(a: argparse.Namespace) -> None:
    cmd = command(level1_settings(a.size, a.precision, a.level1_mult, WARMUP),
                  f"{OUT}/fast_start_p67_{a.size}_x{a.level1_mult:g}_{_stamp()}", 400_000_000,
                  f"P67 smoke (iii): {a.size}, level 1 at x{a.level1_mult:g} (10M warm-up) from scratch to 400M, read "
                  "at 200M and 400M", {"snapshot_every_steps": 10_000_000})
    run([cmd], a.go)


def cmd_speed_report(_: argparse.Namespace) -> None:
    for d in _latest("speed_*"):
        rows = _rows(d)
        sps = [r["steps_per_sec"] for r in rows[len(rows) // 2:] if r.get("steps_per_sec")]
        upd = [r["update_time"] for r in rows[len(rows) // 2:] if r.get("update_time")]
        print(f"{os.path.basename(d):48s} rows {len(rows):3d}  steps/s {statistics.median(sps) if sps else float('nan'):9.0f}"
              f"  update s {statistics.median(upd) if upd else float('nan'):6.2f}")


def cmd_rate(a: argparse.Namespace) -> None:
    cmds = [command(token_settings("S", a.precision, lr, WARMUP), f"{OUT}/rate_S_{lr:g}_{_stamp()}", 30_000_000,
                    f"P66 smoke (ii): S at peak rate {lr:g}, 10M warm-up, 30M", {})
            for lr in RATES]
    run(cmds, a.go)


KEYS = ("approx_kl_us", "approx_kl_ussr", "clip_frac", "entropy", "value_loss")


def cmd_rate_report(a: argparse.Namespace) -> None:
    base = {round(r["total_steps"] / 1e6): r for r in _rows(BASE, 30.5e6)}
    for d in _latest("rate_S_*") + _latest("rate_p67_*"):
        rows = _rows(d, 30.5e6)
        print(f"# {os.path.basename(d)} against the base at the same steps "
              f"({' / '.join(KEYS)}; the base in brackets)")
        for r in rows[:: max(1, a.every)]:
            m = round(r["total_steps"] / 1e6)
            b = base.get(m, {})
            print(f"  {r['total_steps'] / 1e6:6.1f}M lr {r.get('lr', float('nan')):.2e}  " + "  ".join(
                f"{r.get(k, float('nan')):.4f} [{b.get(k, float('nan')):.4f}]" for k in KEYS))
        late = [r for r in rows if r["total_steps"] > WARMUP]
        bl = [r for r in base.values() if r["total_steps"] > WARMUP]
        if late:
            print("  10-30M means: " + "  ".join(
                f"{k} {statistics.mean(r[k] for r in late if k in r):.4f} "
                f"[{statistics.mean(r[k] for r in bl if k in r):.4f}]" for k in KEYS))


def cmd_fast_start(a: argparse.Namespace) -> None:
    cmd = command(token_settings("S", a.precision, a.lr, WARMUP), f"{OUT}/fast_start_S_{a.lr:g}_{_stamp()}",
                  400_000_000, f"P66 smoke (iii): S at {a.lr:g} (10M warm-up) from scratch to 400M, read at 200M and "
                  "400M", {"snapshot_every_steps": 10_000_000})
    run([cmd], a.go)


_SNAP = re.compile(r"snapshot_(\d+)steps\.pt$")


def nearest_snapshot(run_dir: str, target: int) -> str:
    """The first snapshot at or past `target` steps (snapshots land every 10M, a few rows past it)."""
    snaps = sorted((int(m.group(1)), p) for p in glob.glob(os.path.join(run_dir, "snapshot_*steps.pt"))
                   for m in [_SNAP.search(p)] if m)
    past = [p for s, p in snaps if s >= target]
    if not past:
        raise SystemExit(f"no snapshot at or past {target:,} steps in {run_dir}")
    return past[0]


def cmd_read(a: argparse.Namespace) -> None:
    runs = sorted(_latest("fast_start_S_*") + _latest("fast_start_p67_*"), key=os.path.getmtime)
    if not runs and not a.run:
        raise SystemExit("no fast-start run under " + OUT)
    run_dir = a.run or runs[-1]
    cmds = []
    for step in (200_000_000, 400_000_000):
        mine = nearest_snapshot(run_dir, step)
        for label, other in (("base", nearest_snapshot(BASE, step)), ("width", nearest_snapshot(WIDTH, step)),
                             ("j1best", J1_BEST)):
            out = f"{run_dir}/read_{step // 1_000_000}M_vs_{label}"
            cmds.append("tools/scripts/check_engine_fresh.sh && PYTHONPATH=.:build/release .venv/bin/python "
                        f"tools/tournament.py --models {shlex.quote(mine)} {shlex.quote(other)} "
                        f"--games-per-side {a.games_per_side} --chance keyedev "
                        f"--output-json {shlex.quote(out)}.json --output-report {shlex.quote(out)}.md")
    run(cmds, a.go)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    for name in ("diff", "speed", "speed-report", "rate", "rate-report", "fast-start", "read",
                 "p67-diff", "p67-speed", "p67-rate", "p67-fast-start"):
        q = sub.add_parser(name)
        q.add_argument("--go", action="store_true", help="run the commands (default: print them)")
        q.add_argument("--precision", choices=["bf16", "fp32"], default="bf16",
                       help="the token blocks' arithmetic for rate / fast-start (default bf16, the plan's)")
        q.add_argument("--lr", type=float, default=1.5e-4, help="fast-start: the rate rate-report chose")
        q.add_argument("--speed-steps", type=int, default=15_000_000, help="speed: steps per run (past the compile)")
        q.add_argument("--every", type=int, default=4, help="rate-report: print every n-th update")
        q.add_argument("--games-per-side", type=int, default=1000, help="read: games per side per match")
        q.add_argument("--run", type=str, default=None, help="read: the fast-start run (default: the newest)")
        q.add_argument("--size", choices=["S", "M"], default="S", help="P67: level 1's size for rate / fast-start")
        q.add_argument("--level1-mult", type=float, default=0.5,
                       help="P67 fast-start: level 1's rate multiple that p67 rate-report chose")
    a = p.parse_args(argv)
    {"diff": cmd_diff, "speed": cmd_speed, "speed-report": cmd_speed_report, "rate": cmd_rate,
     "rate-report": cmd_rate_report, "fast-start": cmd_fast_start, "read": cmd_read, "p67-diff": cmd_p67_diff,
     "p67-speed": cmd_p67_speed, "p67-rate": cmd_p67_rate, "p67-fast-start": cmd_p67_fast_start}[a.step](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
