#!/usr/bin/env python3
"""P65 step 3: what each network form would cost the trainer, from timings of its parts (measures; trains nothing).

The RL trainer's iteration on R226's recipe is a rollout (1,024 envs x 128 steps: the engine and one forward at batch
1,024 per step) and an update (4 epochs over 131,072 rows in minibatches of 32,768, compiled max-autotune; on R226,
0.55 s and 0.56 s at 118k steps/s, `--a48-rollout-s` / `--a48-update-s`). Each candidate (the history-fit spec,
`RUN_NAME|LR|SEED|SETTINGS` over the teacher's settings) is timed on rows of the dataset:

* the forward at batch 1,024, no gradient (the rollout's), eager and compiled;
* a forward and backward at batch 32,768 of the policy's log-likelihood and the value (the update's), compiled
  max-autotune (static shapes: the record at all 192 entries) and eager (the record cut to the batch's longest);
* the peak GPU memory of the update step;
* the runner's step with and without the record's observation block (CPU, 1,024 envs).

The predicted trainer time per iteration scales R226's measured parts by each part's ratio to A48's own:
rollout_s x (engine + forward of the candidate) / (engine + forward of A48) + update_s x (update of the candidate) /
(update of A48); steps/s = 131,072 / that. The rule asks for at least half of A48's.

    PYTHONPATH=.:build/release python tools/scripts/history_cost_bench.py --dataset <set> --teacher <R226 swa.pt> \\
        --candidate "a48|0|0|" --candidate "iii|0|0|record_layers=2,...,features=+turn_record" --out cost.json
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

import ts_engine as ts
from ai.models.ladder_net import create_ladder_net, ladder_config_from_state_dict
from ai.training import history_rows as H
from ai.training.history_fit import Candidate, parse_candidate
from tools.lib.engine_fingerprint import require_fresh

ROLLOUT_STEPS = 128
ENVS = 1024
UPDATE_ROWS = 131072
UPDATE_BATCH = 32768
EPOCHS = 4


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
    return {"obs": rows["obs"][pick], "mask": rows["mask"][pick]}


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


def bench(cand: Candidate, base: Dict[str, Any], rows: Dict[str, np.ndarray], dev: torch.device, repeats: int,
          compile_update: bool) -> Dict[str, float]:
    torch.manual_seed(cand.seed)
    model = create_ladder_net(dev, **{**base, **cand.settings, "obs_features": cand.features})
    cols = torch.from_numpy(H.candidate_columns(cand.features))
    obs_all = torch.from_numpy(rows["obs"]).index_select(1, cols).to(dev)
    mask_all = torch.from_numpy(rows["mask"]).to(dev)
    out: Dict[str, float] = {"parameters": float(sum(p.numel() for p in model.parameters()))}
    o1, m1 = obs_all[:ENVS], mask_all[:ENVS]
    model.eval()
    with torch.no_grad():
        out["forward_1024_eager_s"] = timed(lambda: model(o1, m1), dev, repeats)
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

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    out["update_32768_eager_s"] = timed(step_fn(model), dev, repeats)
    if dev.type == "cuda":
        out["update_peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    if compile_update:
        compiled = torch.compile(model, mode="max-autotune")
        out["update_32768_compiled_s"] = timed(step_fn(compiled), dev, repeats)
        model.eval()
        with torch.no_grad():
            out["forward_1024_compiled_s"] = timed(lambda: compiled(o1, m1), dev, repeats)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--teacher", required=True, help="R226's checkpoint: the base settings")
    ap.add_argument("--candidate", action="append", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--no-compile", action="store_true", help="eager only (a CPU smoke)")
    ap.add_argument("--rows", type=int, default=UPDATE_BATCH)
    ap.add_argument("--a48-rollout-s", type=float, default=0.547, help="R226's measured rollout per iteration")
    ap.add_argument("--a48-update-s", type=float, default=0.563, help="R226's measured update per iteration")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    require_fresh()
    dev = torch.device(a.device)
    sd = torch.load(a.teacher, map_location="cpu", weights_only=True)
    base = ladder_config_from_state_dict(sd)
    if base is None:
        raise SystemExit(f"{a.teacher} is not a LadderNet")
    rows = bench_rows(a.dataset, min(a.rows, UPDATE_BATCH))
    cands = [parse_candidate(c) for c in a.candidate]
    engine = {"base_s": runner_step_seconds(H.FEATURES_A48),
              "record_s": runner_step_seconds(H.FEATURES_A48 | H.TURN_RECORD)}
    results: Dict[str, Dict[str, float]] = {}
    for c in cands:
        results[c.run_name] = bench(c, base, rows, dev, a.repeats, not a.no_compile)
        print(c.run_name, json.dumps(results[c.run_name]), flush=True)
    ref = results[cands[0].run_name]
    fwd = "forward_1024_compiled_s" if not a.no_compile else "forward_1024_eager_s"
    upd = "update_32768_compiled_s" if not a.no_compile else "update_32768_eager_s"
    for c in cands:
        r = results[c.run_name]
        eng = engine["record_s"] if c.features & H.TURN_RECORD else engine["base_s"]
        roll = a.a48_rollout_s * (eng + r[fwd]) / (engine["base_s"] + ref[fwd])
        update = a.a48_update_s * r[upd] / ref[upd]
        r["predicted_steps_per_s"] = UPDATE_ROWS / (roll + update)
        r["predicted_vs_first"] = r["predicted_steps_per_s"] / (UPDATE_ROWS / (a.a48_rollout_s + a.a48_update_s))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"engine": engine, "candidates": results, "first_is_reference": cands[0].run_name}, f, indent=1)
    for c in cands:
        r = results[c.run_name]
        print(f"{c.run_name:24} {r['parameters'] / 1e6:6.2f}M  predicted {r['predicted_steps_per_s'] / 1e3:6.1f}k "
              f"steps/s ({100 * r['predicted_vs_first']:.0f}% of {cands[0].run_name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
