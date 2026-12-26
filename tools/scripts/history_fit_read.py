#!/usr/bin/env python3
"""P65 step 3: the comparison's table and its pre-registered rule, from the fits' final readings and the references.

Each run directory is a `--mode history-fit` student (its `history_fit_metrics.jsonl` final line, read on the test
split with `--history-references`, so its `ref_*` readings are on the references' own positions). Students are grouped
into forms by `--form NAME=RUN_PREFIX` (the run name before `-S<seed>`); the rule (owner's go, 2026-12-15) compares a
record form against the controls `--a48` and `--a51`:

1. its worse seed beats the better seed of each control on the opponent's hand -- log loss per hidden-pool card at the
   opponent's card-play openings, AR2+ (`ref_hand_logloss`);
2. it closes at least 20% of the gap from the capacity control to the posterior on that measure:
   (L_a51 - L_form) / (L_a51 - L_posterior) >= 0.20, with each form's and control's mean over seeds;
3. the next play agrees: its next-card cross-entropy at the same positions below both controls' (means over seeds);
4. predicted trainer steps/s at least half of A48's (`--cost`, tools/scripts/history_cost_bench.py's output, its
   candidates named by the form labels and A48 first). The bench times a record form at each length its batches are cut to
   and names it `<label>@<rows>`; the one read is `--cost-bucket`'s, the fits' own `--history-record-bucket`.

    python tools/scripts/history_fit_read.py --references refs.json --runs <dir> ... --a48 E9-A48-R<n> --a51 ... \\
        --form iii=E9-A<m>-R<n> --form iv_s=... --cost cost.json [--bucket AR2+]
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def final_readings(run_dir: str) -> Dict[str, Any]:
    with open(os.path.join(run_dir, "history_fit_metrics.jsonl"), encoding="utf-8") as f:
        finals = [json.loads(line) for line in f if '"final": true' in line]
    if not finals:
        raise SystemExit(f"{run_dir}: no final reading (the fit did not finish)")
    return finals[-1]


def run_name(run_dir: str) -> str:
    with open(os.path.join(run_dir, "metadata.json"), encoding="utf-8") as f:
        return str(json.load(f)["run_name"])


def prefix(name: str) -> str:
    return re.sub(r"-S\d+$", "", name)


def speed_of(cost: Dict[str, Any], label: str, bucket: int) -> float:
    """The cost bench's predicted steps/s of the form `label` over its first candidate's, its records cut to `bucket` rows.
    A form the bench did not time, or could not, is an error: read as "too slow" it would fail the rule unseen."""
    key = next((k for k in (f"{label}@{bucket}", label) if k in cost), None)
    if key is None:
        raise SystemExit(f"--cost has no {label} at {bucket} record rows; it holds {sorted(cost)}")
    if "predicted_vs_first" not in cost[key]:
        raise SystemExit(f"--cost could not time {key}: {cost[key].get('failed', 'no update fits')}")
    return float(cost[key]["predicted_vs_first"])


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--references", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--a48", required=True, help="the plain control's run prefix (without -S<seed>)")
    ap.add_argument("--a51", required=True, help="the capacity control's run prefix")
    ap.add_argument("--form", action="append", default=[], metavar="NAME=PREFIX", help="a record form")
    ap.add_argument("--extra", action="append", default=[], metavar="NAME=PREFIX", help="shown, not judged (A50)")
    ap.add_argument("--cost", default=None)
    ap.add_argument("--cost-bucket", type=int, default=128, help="record rows of the timing read from --cost")
    ap.add_argument("--bucket", default="AR2+", help="the turn stage the references are read at")
    a = ap.parse_args(argv)
    with open(a.references, encoding="utf-8") as f:
        refs = json.load(f)["summary"][a.bucket]
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for d in a.runs:
        r = final_readings(d)
        if r.get("split") != "test":
            raise SystemExit(f"{d}: its final reading is on {r.get('split')}, not the test split")
        groups.setdefault(prefix(run_name(d)), []).append(r["readings"])
    cost: Dict[str, Any] = {}
    if a.cost:
        with open(a.cost, encoding="utf-8") as f:
            cost = json.load(f)["candidates"]

    def vals(pfx: str, key: str, zeroed: bool = False) -> np.ndarray:
        rows = groups.get(pfx)
        if not rows:
            raise SystemExit(f"no runs named {pfx}-S<seed>")
        return np.asarray([g["record_zeroed" if zeroed else "record"][a.bucket][key] for g in rows])

    forms = dict(f.split("=", 1) for f in a.form)
    extra = dict(f.split("=", 1) for f in a.extra)
    table = {"A48": a.a48, "A51": a.a51, **extra, **forms}
    l_post = refs["logloss_posterior"]
    print(f"references ({a.bucket}, {int(refs['positions'])} positions): hand log loss / pool card prior "
          f"{refs['logloss_prior']:.4f}, observation probe {refs['logloss_observation']:.4f}, posterior {l_post:.4f}; "
          f"next card CE prior-predictive {refs['next_card_ce_prior_predictive']:.3f}, posterior-predictive "
          f"{refs['next_card_ce_posterior_predictive']:.3f}, true hand {refs['next_card_ce_true_hand']:.3f}")
    l51 = float(vals(a.a51, "ref_hand_logloss").mean())
    print(f"{'form':8} {'seeds':>5} {'hand loss (min..max)':>24} {'gap closed':>10} {'logP hand':>10} {'next card':>10} "
          f"{'zeroed hand':>12} {'own KL':>8} {'win MSE':>8}")
    for label, pfx in table.items():
        h = vals(pfx, "ref_hand_logloss")
        gap = (l51 - h.mean()) / (l51 - l_post) if l51 > l_post else float("nan")
        zero = (f"{vals(pfx, 'ref_hand_logloss', True).mean():.4f}" if pfx in forms.values() else "")
        print(f"{label:8} {len(h):5d} {h.mean():.4f} ({h.min():.4f}..{h.max():.4f}) {100 * gap:9.1f}% "
              f"{vals(pfx, 'ref_hand_logp').mean():10.3f} {vals(pfx, 'ref_card_ce').mean():10.3f} {zero:>12} "
              f"{vals(pfx, 'own_kl').mean():8.4f} {vals(pfx, 'win_mse').mean():8.4f}")
    a48_h, a51_h = vals(a.a48, "ref_hand_logloss"), vals(a.a51, "ref_hand_logloss")
    a48_c, a51_c = vals(a.a48, "ref_card_ce").mean(), vals(a.a51, "ref_card_ce").mean()
    for label, pfx in forms.items():
        h = vals(pfx, "ref_hand_logloss")
        c1 = h.max() < min(a48_h.min(), a51_h.min())
        gap = (l51 - h.mean()) / (l51 - l_post) if l51 > l_post else float("nan")
        c2 = gap >= 0.20
        c3 = vals(pfx, "ref_card_ce").mean() < min(a48_c, a51_c)
        speed = speed_of(cost, label, a.cost_bucket) if a.cost else None
        c4 = speed is not None and speed >= 0.5
        verdict = "GOES FORWARD" if (c1 and c2 and c3 and c4) else "does not"
        print(f"{label}: worse seed beats both controls' better {c1}; gap {100 * gap:.1f}% >= 20% {c2}; next card "
              f"agrees {c3}; speed {'n/a' if speed is None else f'{100 * speed:.0f}%'} >= 50% {c4} -> {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
