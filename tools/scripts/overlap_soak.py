#!/usr/bin/env python3
"""Soak and time --overlap-rollout (ai/training/overlap.py) at the base recipe's shape, on an idle GPU.

Two modes; each builds NashPGTrainer directly with the base recipe's trainer options (E9-A48-R219-S45's recorded
network, 1,024 games x 128 steps, minibatch 32,768, afterstate advantage, pre-deal critic, per-player GAE,
side-independent update, zero-avoid 0.01) and keeps nothing: no checkpoint, no metrics file, nothing under data/.

* default (soak + timing): `--serial-iters` iterations of today's serial trainer first (steps a second, for the
  comparison), then `--iters` overlapped iterations. Every window checks that the actor collected with the learner's
  weights from before the update it ran beside (exactly), and every update that its losses are finite; any CUDA error
  ends the run with its traceback (exit 1). A line every `--every` iterations and a summary: steps a second serial and
  overlapped, the overlapped iteration's rollout / update / wait.
* `--twin-envs N` (bit-for-bit): two overlapped trainers at N games with lr 0, in lockstep -- one threaded, one running
  each window's update after its rollout on the main thread -- and every hand-off (buffer, afterstate and pre-deal rows)
  and the network compared exactly, every iteration, for `--iters` iterations. lr 0 keeps the network fixed, so the
  rollouts must be equal while every update kernel still runs beside the threaded one's rollout.

`--fast-host` lets the overlapped trainer take the fast host copies (allow-listed for overlap on this branch); without
it the overlapped trainer takes the plain path. Example:

    tools/scripts/check_engine_fresh.sh && PYTHONPATH=.:build/release .venv/bin/python tools/scripts/overlap_soak.py \\
        --iters 3000 --serial-iters 30 --fast-host
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import sys
import time
import traceback
from concurrent.futures import Future
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from ai.models.ladder_net import create_ladder_net, ladder_config_from_state_dict
from ai.rewards.reward_calculator import ZeroSumTerminalReward
from ai.training.nash_pg import NashPGTrainer
from ai.training.overlap import Handoff, OverlapState
from bindings.ts_env import TsVectorizedEnv
from tools.lib.engine_fingerprint import require_fresh

BASE_GLOB = "/workspace/data/checkpoints/E9-A48-R219-S45_2*"


class Deferred(Future):  # type: ignore[type-arg]
    """A future that runs its call when its result is first asked for: the update after the rollout, serially."""

    def __init__(self, fn: Callable[..., Any], args: Tuple[Any, ...]) -> None:
        super().__init__()
        self._call = (fn, args)

    def result(self, timeout: Optional[float] = None) -> Any:
        if not self.done():
            fn, args = self._call
            try:
                self.set_result(fn(*args))
            except BaseException as e:
                self.set_exception(e)
        return super().result(timeout)


def base_run(path: Optional[str]) -> str:
    if path:
        return path
    runs = sorted(glob.glob(BASE_GLOB))
    if not runs:
        raise SystemExit(f"no base run matches {BASE_GLOB}; pass --run-dir")
    return runs[0]


def latest_snapshot(run_dir: str) -> Optional[str]:
    snaps = [p for p in glob.glob(os.path.join(run_dir, "snapshot_*steps.pt"))]
    if not snaps:
        return None
    return max(snaps, key=lambda p: int(os.path.basename(p)[len("snapshot_"):-len("steps.pt")]))


def make_trainer(args: argparse.Namespace, envs: int, overlap_on: bool, lr: float, seed: int) -> NashPGTrainer:
    dev = torch.device(args.device)
    meta = json.load(open(os.path.join(base_run(args.run_dir), "metadata.json")))
    torch.manual_seed(seed)
    np.random.seed(seed)
    weights = args.weights if args.weights != "auto" else latest_snapshot(base_run(args.run_dir))
    if weights and weights != "none":
        sd = torch.load(weights, map_location=dev)
        cfg = ladder_config_from_state_dict(sd)
        if cfg is None:
            raise SystemExit(f"{weights}: not a LadderNet state")
        net = create_ladder_net(dev, **cfg)
        net.load_state_dict(sd)
    else:
        net = create_ladder_net(dev, **{"categorical_value": False, **meta["ladder_config"]})
    env = TsVectorizedEnv(num_envs=envs, base_seed=1000 + seed, game_seed=1000 + seed,
                          reward_calculator=ZeroSumTerminalReward())
    t = NashPGTrainer(active_net=net, env=env, num_envs=envs, buffer_size=args.steps, batch_size=args.batch, lr=lr,
                      eta=float(meta.get("eta", 0.1)), ref_update_freq=int(meta.get("ref_update_freq", 400000)),
                      clip_eps=0.1, ent_coef=0.0, gae_lambda=0.96, zero_avoid_coef=0.01, afterstate_value_coef=1.0,
                      afterstate_frac=1.0, afterstate_advantage=True, per_player_gae=True, predeal_value_coef=1.0,
                      side_independent_update=True, compile_update=args.compile, cuda_graphs=dev.type == "cuda",
                      overlap_rollout=overlap_on, device=dev)
    return t


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def peak_gb() -> str:
    """The device memory peak since the last reset, allocated / reserved by the caching allocator."""
    if not torch.cuda.is_available():
        return "n/a"
    return f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB allocated, {torch.cuda.max_memory_reserved() / 1e9:.1f} GB reserved"


def reset_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def finite(m: Dict[str, Any]) -> bool:
    return all(math.isfinite(float(m[k])) for k in ("loss", "val_loss", "kl_div") if k in m)


def weights(net: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


def same(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def serial_rate(args: argparse.Namespace) -> Optional[float]:
    if args.serial_iters <= 0:
        return None
    reset_peak()
    t = make_trainer(args, args.envs, overlap_on=False, lr=args.lr, seed=args.seed)
    print(f"[serial] warming up ({args.warmup} iterations; the first compiles)", flush=True)
    for _ in range(args.warmup):
        t.train_iteration()
    sync()
    t0, s0 = time.time(), t.total_env_steps
    for _ in range(args.serial_iters):
        m = t.train_iteration()
        if not finite(m):
            raise RuntimeError(f"serial: non-finite losses {m.get('loss')}")
    sync()
    rate = (t.total_env_steps - s0) / (time.time() - t0)
    print(f"[serial] {args.serial_iters} iterations: {rate:,.0f} steps/s; device memory peak {peak_gb()}", flush=True)
    del t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rate


def soak(args: argparse.Namespace) -> int:
    rate_serial = serial_rate(args)
    reset_peak()
    t = make_trainer(args, args.envs, overlap_on=True, lr=args.lr, seed=args.seed)
    t.fast_host_copies = bool(args.fast_host)
    before: Dict[str, torch.Tensor] = {}
    bad: List[str] = []
    take = type(t)._overlap_take

    def check(self: NashPGTrainer, ov: OverlapState, metrics: Dict[str, Any], steps: int) -> Handoff:
        if not same(weights(ov.actor), before):
            bad.append(f"iteration {self.total_iterations}: the actor is not the learner's pre-update weights")
        return take(self, ov, metrics, steps)
    t.__class__ = type("SoakChecked", (type(t),), {"_overlap_take": check})
    print(f"[overlap] {args.iters} iterations at {args.envs} games x {args.steps} steps, compile {args.compile}, "
          f"fast host copies {'on' if args.fast_host else 'off'}", flush=True)
    rows: List[Dict[str, float]] = []
    t_start = time.time()
    s_start = 0
    for i in range(1, args.iters + 1):
        before = weights(t.active_net)
        m = t.train_iteration()
        if not finite(m):
            raise RuntimeError(f"iteration {i}: non-finite losses {m.get('loss')}")
        if bad:
            raise RuntimeError(bad[0])
        if i == args.warmup:
            sync()
            t_start, s_start = time.time(), t.total_env_steps
        if i > args.warmup:
            rows.append({k: float(m[k]) for k in ("overlap_iteration_time", "overlap_concurrent_rollout_time",
                                                  "update_time", "overlap_wait_update_time") if k in m})
        if i % args.every == 0 or i == args.iters:
            sync()
            rate = (t.total_env_steps - s_start) / max(1e-9, time.time() - t_start) if i > args.warmup else 0.0
            print(f"[overlap] it {i}: {t.total_env_steps:,} steps, {rate:,.0f} steps/s since warm-up, loss "
                  f"{float(m['loss']):.4f}, staleness {m.get('overlap_staleness')}, fast path {t._fast_host_path()}",
                  flush=True)
    sync()
    rate_ovl = (t.total_env_steps - s_start) / (time.time() - t_start)
    print("\n[summary]")
    for k in ("overlap_iteration_time", "overlap_concurrent_rollout_time", "update_time", "overlap_wait_update_time"):
        vals = [r[k] for r in rows if k in r]
        if vals:
            print(f"  {k}: mean {statistics.mean(vals):.3f} s, median {statistics.median(vals):.3f} s")
    print(f"  overlapped: {rate_ovl:,.0f} steps/s over {len(rows)} iterations; device memory peak {peak_gb()}")
    if rate_serial:
        print(f"  serial:     {rate_serial:,.0f} steps/s  ->  x{rate_ovl / rate_serial:.3f}")
    print("  no CUDA error, every window's actor exact, every loss finite")
    return 0


def tensors(h: Handoff) -> Dict[str, torch.Tensor]:
    out = {f"buffer.{k}": v for k, v in vars(h.buffer).items() if isinstance(v, torch.Tensor)}
    for i, r in enumerate(h.as_rows):
        for k, v in vars(r).items():
            if isinstance(v, torch.Tensor):
                out[f"as{i}.{k}"] = v
            elif isinstance(v, np.ndarray):
                out[f"as{i}.{k}"] = torch.from_numpy(np.ascontiguousarray(v))
    for i, r in enumerate(h.predeal_rows):
        out[f"pd{i}.us"], out[f"pd{i}.ussr"] = r.us, r.ussr
        out[f"pd{i}.envs"] = torch.from_numpy(np.asarray(r.envs))
    return out


def equal(x: torch.Tensor, y: torch.Tensor) -> bool:
    """Bit for bit, NaN where both hold NaN."""
    if x.is_floating_point():
        return bool(torch.equal(torch.isnan(x), torch.isnan(y))) and \
            bool(torch.equal(torch.nan_to_num(x, nan=0.0), torch.nan_to_num(y, nan=0.0)))
    return bool(torch.equal(x, y))


def twin(args: argparse.Namespace) -> int:
    # Each twin's own state is made right after it (its rollout generator is seeded from torch's global stream), and
    # numpy's global stream is reset before each twin's first rollout (the afterstate capture seeds itself from it).
    a = make_trainer(args, args.twin_envs, overlap_on=True, lr=0.0, seed=args.seed)
    a._overlap_state()
    b = make_trainer(args, args.twin_envs, overlap_on=True, lr=0.0, seed=args.seed)
    ov_b = b._overlap_state()
    ov_b.submit = lambda fn, *xs: Deferred(fn, xs)  # type: ignore[method-assign,assignment]
    print(f"[twin] {args.iters} iterations at {args.twin_envs} games, lr 0: threaded against the serial schedule",
          flush=True)
    for i in range(1, args.iters + 1):
        if i == 1:
            np.random.seed(args.seed)
        a.train_iteration()
        if i == 1:
            np.random.seed(args.seed)
        b.train_iteration()
        ra, rb = a._overlap, b._overlap
        assert ra is not None and rb is not None
        if (ra.ready is None) != (rb.ready is None):
            raise RuntimeError(f"iteration {i}: one twin has a rollout ready, the other not")
        if ra.ready is not None and rb.ready is not None:
            ta, tb = tensors(ra.ready), tensors(rb.ready)
            if ta.keys() != tb.keys():
                raise RuntimeError(f"iteration {i}: the hand-offs hold different rows")
            differ = [k for k in ta if not equal(ta[k], tb[k].to(ta[k].device))]
            if differ:
                raise RuntimeError(f"iteration {i}: the hand-offs differ in {differ[:8]}")
        if not same(weights(a.active_net), weights(b.active_net)):
            raise RuntimeError(f"iteration {i}: the networks differ")
        if i % args.every == 0 or i == args.iters:
            print(f"[twin] it {i}: every hand-off equal so far", flush=True)
    print("\n[summary] the threaded rollouts are the serial schedule's bit for bit; no CUDA error")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", default=None, help=f"the base run whose network shape is used (default {BASE_GLOB})")
    p.add_argument("--weights", default="auto",
                   help="a snapshot's state dict to start from; 'auto' (default): the run's latest snapshot; 'none'")
    p.add_argument("--envs", type=int, default=1024)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--batch", type=int, default=32768)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--compile", default="max-autotune", choices=["off", "default", "max-autotune"])
    p.add_argument("--fast-host", action="store_true",
                   help="let the overlapped trainer take the fast host copies (else the plain path)")
    p.add_argument("--iters", type=int, default=2000)
    p.add_argument("--serial-iters", type=int, default=20, help="serial iterations timed first (0: none)")
    p.add_argument("--warmup", type=int, default=3, help="iterations left out of the timing")
    p.add_argument("--every", type=int, default=50)
    p.add_argument("--twin-envs", type=int, default=0, help="the bit-for-bit mode at this many games (0: soak)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda", help="cuda; cpu only to smoke-test this script at a tiny shape")
    p.add_argument("--switch-interval", type=float, default=0.0,
                   help="sys.setswitchinterval for this process (0: Python's default, 0.005 s)")
    args = p.parse_args()
    require_fresh()
    if args.device != "cpu" and not torch.cuda.is_available():
        raise SystemExit("needs a GPU")
    if args.switch_interval > 0:
        sys.setswitchinterval(args.switch_interval)
    try:
        return twin(args) if args.twin_envs > 0 else soak(args)
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
