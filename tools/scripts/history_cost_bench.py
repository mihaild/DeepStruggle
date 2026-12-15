#!/usr/bin/env python3
"""P65 step 3: what each network form would cost the trainer, from timings of its parts (measures; trains nothing).

The RL trainer's iteration on R226's recipe is a rollout (1,024 envs x 128 steps: the engine and one forward at batch
1,024 per step) and an update (4 epochs over 131,072 rows in minibatches of 32,768, compiled max-autotune; on R226,
0.55 s and 0.56 s at 118k steps/s, `--a48-rollout-s` / `--a48-update-s`). Each candidate (the history-fit spec,
`RUN_NAME|LR|SEED|SETTINGS` over the teacher's settings) is timed on rows of the dataset:

* the forward at batch 1,024, no gradient (the rollout's): eager, and -- on the GPU -- replayed as the trainer's CUDA
  graph (`ai.training.graphed_forward.GraphedForward`), which the prediction uses when present;
* a forward and backward at batch 32,768 of the policy's log-likelihood and the value (the update's), eager and
  compiled (`--compile-mode`, the trainer's max-autotune);
* the runner's step with and without the record's observation block (CPU, 1,024 envs).

**Each (candidate, bucket) runs in a process of its own** (the first G1 attempt ran out of memory at its fourth
candidate: the earlier ones' graph pools and compiled code were never released in one process). Its memory is its own:
the model with its optimiser (`model_gib`), the CUDA graph's pool (`graph_pool_gib`, reserved memory the capture added),
and the peak of each update (`update_eager_peak_gib`, `update_compiled_peak_gib`). **An update that does not fit at
32,768 rows is not an error:** the record readers are then run `record_chunk` rows at a time, checkpointed (recomputed
in the backward, `ai.models.record_encoder.set_record_chunk`, the token path's `--ladder-token-chunk` mechanism: the
same function), at the largest chunk of 8,192 / 4,096 / 2,048 / 1,024 / 512 rows that fits; the form is reported as
needing that chunk (`fits_update_batch` false), its cost measured with it -- the micro-batching the trainer would need
and what it costs. A form that does not fit at any chunk is reported so.

A record form is timed at each static record length of `--record-bucket` (default 96 and 128 entries: the trainer's
graphs and compiled update see static shapes; a record is 30 entries at the median, 72 at p99, 114 at most in the P65
set's 134.8M rows, and 1.05e-5 of them are longer than 96); a longer record is cut with the overflow flag set
(`ai.models.record_encoder.set_record_bucket`). The decision is at `--decision-bucket` (128, the one static length every
record form uses, owner's plan 2026-12-15); other buckets are for the cost table only. If no record form reaches half
of A48's predicted steps/s at the decision bucket, the bench says so: the plan stops before the learning-rate grid.

The predicted trainer time per iteration scales R226's measured parts by each part's ratio to A48's own:
rollout_s x (engine + forward of the candidate) / (engine + forward of A48) + update_s x (update of the candidate) /
(update of A48), both updates compiled (or both eager where a compile failed); steps/s = 131,072 / that.

    PYTHONPATH=.:build/release python tools/scripts/history_cost_bench.py --dataset <set> --teacher <R226 swa.pt> \\
        --candidate "A48|0|0|" --candidate "iii|0|0|record_layers=2,...,features=+turn_record" --out cost.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

import ts_engine as ts
from ai.models.ladder_net import create_ladder_net, ladder_config_from_state_dict
from ai.models.record_encoder import set_record_bucket, set_record_chunk
from ai.training.graphed_forward import GraphedForward
from ai.training import history_rows as H
from ai.training.history_fit import Candidate, parse_candidate
from tools.lib.engine_fingerprint import require_fresh

ROLLOUT_STEPS = 128
ENVS = 1024
UPDATE_ROWS = 131072
UPDATE_BATCH = 32768
EPOCHS = 4
#: Record-reader chunks tried, largest first, when the update does not fit in one pass.
CHUNKS = (8192, 4096, 2048, 1024, 512)
GIB = float(2 ** 30)


def timed(fn: Callable[[], Any], dev: torch.device, repeats: int) -> float:
    """Median seconds of `fn` after two warm-up calls."""
    for _ in range(2):
        fn()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    out: List[float] = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        out.append(time.perf_counter() - t)
    return float(np.median(out))


def bench_rows(dataset: str, n: int) -> Dict[str, np.ndarray]:
    """`n` rows (own rows, the update's kind) of the dataset's dev games, tiled when there are fewer."""
    games = H.read_games(dataset, "dev", limit=200)
    parts = [c for c in H.replay_rows(games, envs=64)]
    rows = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    own = np.flatnonzero(rows["kind"] == H.KIND_OWN)
    pick = own[np.arange(n) % len(own)]
    return {"obs": rows["obs"][pick], "mask": rows["mask"][pick], "count": rows["count"][own]}


def runner_step_seconds(features: int, repeats: int = 30) -> float:
    r = ts.VectorizedBatchRunner(ENVS, 7)
    r.set_obs_features([features] * ENVS, [features] * ENVS)
    rng = np.random.default_rng(0)
    out: List[float] = []
    for _ in range(repeats):
        m = np.asarray(r.get_action_masks())[:, :H.ACTIONS]
        a = [int(rng.choice(np.flatnonzero(row))) if row.any() else 0 for row in m]
        t = time.perf_counter()
        r.step_flat_all(a)
        np.asarray(r.get_observations())
        out.append(time.perf_counter() - t)
    return float(np.median(out))


def _oom(e: BaseException) -> bool:
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


def bench(cand: Candidate, base: Dict[str, Any], rows: Dict[str, np.ndarray], dev: torch.device, repeats: int,
          compile_mode: Optional[str], bucket: int) -> Dict[str, Any]:
    """One candidate at one bucket, in this process (run it in a process of its own: `main` does)."""
    cuda = dev.type == "cuda"
    torch.manual_seed(cand.seed)
    model = create_ladder_net(dev, **{**base, **cand.settings, "obs_features": cand.features})
    if bucket:
        set_record_bucket(model, bucket)
    cols = torch.from_numpy(H.candidate_columns(cand.features))
    obs_all = torch.from_numpy(rows["obs"]).index_select(1, cols).to(dev)
    mask_all = torch.from_numpy(rows["mask"]).to(dev)
    out: Dict[str, Any] = {"parameters": float(sum(p.numel() for p in model.parameters()))}
    o1, m1 = obs_all[:ENVS], mask_all[:ENVS]
    model.eval()
    with torch.no_grad():
        out["forward_1024_eager_s"] = timed(lambda: model(o1, m1), dev, repeats)
    if cuda:
        torch.cuda.synchronize()
        before = torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        g = GraphedForward(model, ENVS, int(o1.shape[1]), int(m1.shape[1]), dev)
        out["graph_capture_s"] = time.perf_counter() - t0
        out["graph_pool_gib"] = (torch.cuda.memory_reserved() - before) / GIB
        out["forward_graph_peak_gib"] = torch.cuda.max_memory_allocated() / GIB
        g.load(o1, m1)
        out["forward_1024_graph_s"] = timed(g.replay, dev, repeats)
        del g
        torch.cuda.empty_cache()
    model.train()
    ob, mb = obs_all[:UPDATE_BATCH], mask_all[:UPDATE_BATCH]
    act = torch.argmax(mb[:, :H.ACTIONS].float() + torch.rand_like(mb[:, :H.ACTIONS].float()), dim=1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-6)

    def step_fn(fwd: Callable[..., Any]) -> Callable[[], None]:
        def step() -> None:
            logits, v, vp = fwd(ob, mb)
            lp = torch.log_softmax(logits[:, :H.ACTIONS].float().masked_fill(mb[:, :H.ACTIONS] == 0, -1e9), -1)
            loss = -lp.gather(1, act[:, None]).mean() + (v.float() ** 2).mean() + (vp.float() ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        return step

    def attempt(key: str, fn: Callable[[], None]) -> bool:
        """Time `fn` as `key`; False on an out-of-memory (recorded), True when it ran."""
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        try:
            out[f"{key}_s"] = timed(fn, dev, repeats)
        except Exception as e:      # noqa: BLE001 -- an OOM is a reading; anything else is re-raised
            if not _oom(e):
                raise
            out[f"{key}_oom"] = True
            opt.zero_grad(set_to_none=True)
            return False
        finally:
            if cuda:
                out[f"{key}_peak_gib"] = torch.cuda.max_memory_allocated() / GIB
        return True

    step = step_fn(model)
    chunk = 0
    fits = attempt("update_eager", step)
    if not fits:
        for c in CHUNKS:
            set_record_chunk(model, c)
            if attempt("update_eager", step):
                chunk = c
                out.pop("update_eager_oom", None)
                break
        else:
            set_record_chunk(model, 0)
            out["update_fits_at_no_chunk"] = True
    out["fits_update_batch"] = bool(fits)
    out["record_chunk"] = chunk
    if cuda:
        # The weights, their gradients and the optimiser's moments, as the update leaves them.
        out["model_gib"] = torch.cuda.memory_allocated() / GIB
    if compile_mode and "update_eager_s" in out:
        try:
            t0 = time.perf_counter()
            compiled = torch.compile(model, mode=compile_mode)
            cstep = step_fn(compiled)
            cstep()
            out["compile_s"] = time.perf_counter() - t0
            attempt("update_compiled", cstep)
        except Exception as e:      # noqa: BLE001 -- a compile that fails is reported, the eager timing stands
            if _oom(e):
                out["update_compiled_oom"] = True
            else:
                out["compile_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    return out


def _child(spec: Dict[str, Any]) -> None:
    """The `--child` process: one (candidate, bucket), its result as JSON at spec["out"]."""
    torch.set_num_threads(int(spec["threads"]))
    dev = torch.device(spec["device"])
    sd = torch.load(spec["teacher"], map_location="cpu", weights_only=True)
    base = ladder_config_from_state_dict(sd)
    if base is None:
        raise SystemExit(f"{spec['teacher']} is not a LadderNet")
    rows = bench_rows(spec["dataset"], int(spec["rows"]))
    res = bench(parse_candidate(spec["candidate"]), base, rows, dev, int(spec["repeats"]), spec["compile_mode"],
                int(spec["bucket"]))
    with open(spec["out"], "w", encoding="utf-8") as f:
        json.dump(res, f)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--teacher", required=True, help="R226's checkpoint: the base settings")
    ap.add_argument("--candidate", action="append", default=[])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--threads", type=int, default=8, help="torch CPU threads of each candidate's process")
    ap.add_argument("--no-compile", action="store_true", help="eager only (a CPU smoke)")
    ap.add_argument("--compile-mode", default="max-autotune", help="the update's torch.compile mode (the trainer's)")
    ap.add_argument("--record-bucket", type=int, nargs="+", default=[96, 128],
                    help="static record lengths a record form is timed at (the cost table)")
    ap.add_argument("--decision-bucket", type=int, default=128,
                    help="the static record length the forms are judged at (every record form trains and plays at it)")
    ap.add_argument("--rows", type=int, default=UPDATE_BATCH)
    ap.add_argument("--a48-rollout-s", type=float, default=0.547, help="R226's measured rollout per iteration")
    ap.add_argument("--a48-update-s", type=float, default=0.563, help="R226's measured update per iteration")
    ap.add_argument("--out", default=None)
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    require_fresh()
    if a.child is not None:
        with open(a.child, encoding="utf-8") as f:
            _child(json.load(f))
        return 0
    if not a.candidate or not a.out:
        ap.error("give --candidate (A48 first) and --out")
    cands = [parse_candidate(c) for c in a.candidate]
    if cands[0].features & H.TURN_RECORD or cands[0].settings:
        raise SystemExit("the first candidate is the reference: A48 with no settings")
    counts = bench_rows(a.dataset, 1)["count"]
    cut = {b: float((counts > b).mean()) for b in a.record_bucket}
    print("bench rows whose record a bucket cuts:", {b: f"{100 * v:.3f}%" for b, v in cut.items()}, flush=True)
    engine = {"base_s": runner_step_seconds(H.FEATURES_A48),
              "record_s": runner_step_seconds(H.FEATURES_A48 | H.TURN_RECORD)}
    results: Dict[str, Dict[str, Any]] = {}
    label: Dict[str, Tuple[str, bool]] = {}
    with tempfile.TemporaryDirectory(prefix="history_cost_") as tmp:
        for c, spec in zip(cands, a.candidate):
            record = bool(c.features & H.TURN_RECORD)
            for b in (a.record_bucket if record else [0]):
                key = f"{c.run_name}@{b}" if record else c.run_name
                job = {"candidate": spec, "bucket": b, "device": a.device, "teacher": a.teacher, "dataset": a.dataset,
                       "rows": a.rows, "repeats": a.repeats, "threads": a.threads,
                       "compile_mode": None if a.no_compile else a.compile_mode,
                       "out": os.path.join(tmp, f"{len(results)}.json")}
                path = os.path.join(tmp, f"{len(results)}.spec.json")
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(job, f)
                t0 = time.perf_counter()
                proc = subprocess.run([sys.executable, os.path.abspath(__file__), "--dataset", a.dataset, "--teacher",
                                       a.teacher, "--child", path], capture_output=True, text=True)
                if proc.returncode != 0 or not os.path.exists(job["out"]):
                    tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
                    results[key] = {"failed": " | ".join(tail), "bucket": float(b)}
                else:
                    with open(job["out"], encoding="utf-8") as f:
                        results[key] = {**json.load(f), "bucket": float(b)}
                results[key]["process_s"] = time.perf_counter() - t0
                label[key] = (c.run_name, record)
                print(key, json.dumps(results[key]), flush=True)
    ref = results[cands[0].run_name]
    if "failed" in ref:
        raise SystemExit(f"the reference {cands[0].run_name} failed: {ref['failed']}")
    fwd = "forward_1024_graph_s" if "forward_1024_graph_s" in ref else "forward_1024_eager_s"
    for key, r in results.items():
        if "failed" in r or "update_eager_s" not in r:
            continue
        upd = ("update_compiled_s" if "update_compiled_s" in r and "update_compiled_s" in ref
               else "update_eager_s")
        r["update_basis"] = upd
        eng = engine["record_s"] if label[key][1] else engine["base_s"]
        roll = a.a48_rollout_s * (eng + r[fwd]) / (engine["base_s"] + ref[fwd])
        update = a.a48_update_s * r[upd] / ref[upd]
        r["predicted_steps_per_s"] = UPDATE_ROWS / (roll + update)
        r["predicted_vs_first"] = r["predicted_steps_per_s"] / (UPDATE_ROWS / (a.a48_rollout_s + a.a48_update_s))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"engine": engine, "candidates": results, "first_is_reference": cands[0].run_name,
                   "rows_cut_by_bucket": cut}, f, indent=1)
    for key, r in results.items():
        if "predicted_steps_per_s" not in r:
            why = r.get("failed") or ("no update fits at any record chunk" if r.get("update_fits_at_no_chunk")
                                      else "not timed")
            print(f"{key:28} -- {why}")
            continue
        mem = (f"peak {r.get('update_eager_peak_gib', float('nan')):.1f} GiB, graph pool "
               f"{r.get('graph_pool_gib', float('nan')):.2f} GiB") if "update_eager_peak_gib" in r else ""
        fit = "" if r.get("fits_update_batch") else f", needs record chunk {r['record_chunk']}"
        print(f"{key:28} {r['parameters'] / 1e6:6.2f}M  predicted {r['predicted_steps_per_s'] / 1e3:6.1f}k "
              f"steps/s ({100 * r['predicted_vs_first']:.0f}% of {cands[0].run_name}; {r['update_basis']}) {mem}{fit}")
    judged = [k for k in results if label[k][1] and int(results[k]["bucket"]) == a.decision_bucket]
    passing = sorted(k for k in judged if results[k].get("predicted_vs_first", 0.0) >= 0.5)
    if not judged:
        print(f"VERDICT: no record form was benched at the decision bucket {a.decision_bucket}")
    elif passing:
        print(f"VERDICT: record forms at >= 50% of {cands[0].run_name}'s predicted steps/s at bucket "
              f"{a.decision_bucket}: {', '.join(passing)} -- the plan goes on to the learning-rate grid with these")
    else:
        print(f"VERDICT: NO record form reaches 50% of {cands[0].run_name}'s predicted trainer steps/s at bucket "
              f"{a.decision_bucket} -- the plan STOPS before the learning-rate grid (G2)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
