#!/usr/bin/env python3
"""P62's readings of policy-fit students against their targets file, per side.

A student is a `tools/train.py --mode policy-fit` checkpoint (`policy_fit_last.pt`, `policy_fit_best_heldout.pt`, or
its run directory for the last); the targets file is the `tools/distill_targets.py` set it was fitted on, and the
original network (`--base`, default the set's own checkpoint) is the one whose entry decisions it holds. Every number
is read per side (I_AM_US, as a --ladder-side-nets network routes its rows) and over both.

**Departures**, each a definition of "the root's move" and of where it departs from the network's argmax
(`net_argmax`); every definition the file has fields for is read:

* `pick` (a, the decision rule's) -- the root's z2 pick, `pick_T` (`pick2_T` the second seed's): where the root, as
  deployed, plays another move than the network;
* `top_q` (b, the wider one) -- the root's top-valued candidate, the candidate in `cand_T` with the largest mean
  value `q_T` (`cand2_T` / `q2_T` the second seed's; the network's move where the root did not search, `worlds_T`
  0): where the root values another move highest, whether or not it clears the rule;
* `target_top` -- the improved policy's top move, `acts_T[:, 0]` (`acts2_T` the second seed's): the departures
  policy-fit's own `train_fit` / `held_agree_dep` read.

Per definition and side: the student's **training fit** on the training rows' departures (its argmax is the root's
move); its **held-out agreement** on the held-out departures and on every held-out row; the **root's self-agreement**
on the held-out rows (its second seed's move against its first, where `worlds2_T` > 0: the ceiling); and two
baselines on the held-out departures -- **uniform** over the other legal moves (the expected agreement,
1 / (legal - 1)) and the **original network's own second choice**.

Per side, the **realised gain** of the student's argmax as the root values it on the held-out games, which no student
saw: the mean over both seeds of the root's paired lead of that move over the network's (0 where it plays the
network's move), over the rows where the root searched the move (`coverage`), with the student's departure rate (its
argmax is not the network's) beside it, and the root's own cross-seed gain as the bar (`ai.training.q_fit`:
`judged_leads`, `judge_xseed_leads`). The held-out rows read are those searched twice (`worlds2_T` > 0).

A student's network is rebuilt from its weights alone (`ladder_config_from_state_dict`), so every grown form -- token
layers (S1), the per-card head with its identity embeddings (S4) and both (S2) -- is read as it was fitted.

    PYTHONPATH=.:build/release .venv/bin/python tools/student_read.py --dataset targets.npz --target r64 \\
        --students S0=<run0> S1=<run1>/policy_fit_best_heldout.pt --token-chunk 4096 --json read.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import ts_engine  # noqa: E402, F401 -- the build require_fresh() checks
from ai.models.coldwar_net_v2 import set_on_every_copy  # noqa: E402
from ai.models.ladder_net import create_ladder_net, ladder_config_from_state_dict  # noqa: E402
from ai.training.npz_mmap import load_npz_mmap  # noqa: E402
from ai.training.policy_fit import masks_of  # noqa: E402
from ai.training.q_fit import gain_summary, judge_xseed_leads, judged_leads  # noqa: E402
from ai.training.value_fit import Codes  # noqa: E402
from tools.lib.engine_fingerprint import check_raw_states, require_fresh  # noqa: E402

#: The definitions of the root's move, in the order they are reported, and what each reads.
DEFINITIONS: Dict[str, str] = {
    "pick": "(a) the root's z2 pick: pick_T / pick2_T (the decision rule's departures)",
    "top_q": "(b) the root's top-valued candidate: argmax of q_T over cand_T / q2_T over cand2_T (the wider departures)",
    "target_top": "the improved policy's top move: acts_T[:, 0] / acts2_T[:, 0] (what policy-fit's own metrics read)",
}
SIDES: Tuple[str, ...] = ("US", "USSR", "both")


def load_network(path: str, dev: torch.device, token_chunk: int = 0) -> nn.Module:
    """A LadderNet from a bare state dict (a policy fit's checkpoint, an RL snapshot) or a run directory (its
    `policy_fit_last.pt`), in eval mode."""
    if os.path.isdir(path):
        path = os.path.join(path, "policy_fit_last.pt")
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    sd.pop("keep_idx", None)
    lcfg = ladder_config_from_state_dict(sd)
    if lcfg is None:
        raise SystemExit(f"{path}: not a LadderNet state")
    model = create_ladder_net(dev, **lcfg)
    model.load_state_dict(sd, strict=True)
    if token_chunk and getattr(model, "token_layers", 0):
        set_on_every_copy(model, "token_chunk", int(token_chunk))
    return model.eval()


def top_valued(cand: np.ndarray, q: np.ndarray, net: np.ndarray) -> np.ndarray:
    """Per row the candidate with the largest mean value; the network's move where no candidate has a value."""
    val = np.where((cand >= 0) & np.isfinite(q), q, -np.inf)
    best = val.argmax(1)
    move = cand[np.arange(cand.shape[0]), best].astype(np.int64)
    return np.where(np.isfinite(val.max(1)), move, net)


def root_moves(d: Mapping[str, np.ndarray], t: str, net: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Per definition the file has fields for: (first seed's move, second seed's move; -1 where none) per row."""
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    if f"pick_{t}" in d:
        out["pick"] = (d[f"pick_{t}"].astype(np.int64), d[f"pick2_{t}"].astype(np.int64))
    if f"q_{t}" in d and f"cand_{t}" in d:
        w1 = d[f"worlds_{t}"] > 0
        w2 = d[f"worlds2_{t}"] > 0
        m1 = np.where(w1, top_valued(d[f"cand_{t}"].astype(np.int64), d[f"q_{t}"], net), net)
        m2 = np.where(w2, top_valued(d[f"cand2_{t}"].astype(np.int64), d[f"q2_{t}"], net), -1)
        out["top_q"] = (m1, m2)
    out["target_top"] = (d[f"acts_{t}"][:, 0].astype(np.int64), d[f"acts2_{t}"][:, 0].astype(np.int64))
    return out


@torch.no_grad()
def top2(model: nn.Module, codes: Codes, x: np.ndarray, masks: np.ndarray, rows: np.ndarray, dev: torch.device,
         batch: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    """Each row's argmax and second choice among its legal moves (-1 where it has one legal move)."""
    first = np.full(rows.size, -1, np.int64)
    second = np.full(rows.size, -1, np.int64)
    for lo in range(0, rows.size, batch):
        r = rows[lo:lo + batch]
        m = torch.from_numpy(masks[r]).to(dev)
        lg = model(codes.decode(torch.from_numpy(x[r]).to(dev)), m)[0].float().masked_fill(m == 0, float("-inf"))
        v, i = lg.topk(2, dim=-1)
        first[lo:lo + r.size] = i[:, 0].cpu().numpy()
        second[lo:lo + r.size] = np.where(torch.isfinite(v[:, 1]).cpu().numpy(), i[:, 1].cpu().numpy(), -1)
    return first, second


@torch.no_grad()
def sides_of(model: nn.Module, codes: Codes, x: np.ndarray, dev: torch.device) -> np.ndarray:
    """Each row's I_AM_US, as a side-split network routes it."""
    out = [getattr(model, "is_us")(codes.decode(torch.from_numpy(x[lo:lo + 65536]).to(dev))).cpu().numpy()
           for lo in range(0, x.shape[0], 65536)]
    return np.concatenate(out) if out else np.zeros(0, bool)


def _share(hit: np.ndarray) -> float:
    return float(hit.mean()) if hit.size else float("nan")


class Reader:
    """The student-independent half of the readings (rows, departures, baselines) and each student's half."""

    def __init__(self, d: Mapping[str, np.ndarray], target: str, base: nn.Module, dev: torch.device) -> None:
        if f"acts_{target}" not in d:
            names = sorted(k[5:] for k in d if k.startswith("acts_"))
            raise SystemExit(f"the targets file has no teacher {target!r} (it has {names})")
        if f"lead_{target}" not in d:
            raise SystemExit(f"teacher {target!r} has no candidate statistics (lead_T): the realised gain cannot be read")
        self.d, self.t, self.dev = d, target, dev
        self.codes = Codes(int(getattr(base, "obs_feature_bits", 0)), dev)
        self.x = self.codes.encode(d["states"])
        self.masks = masks_of(d["states"])
        self.n_legal = self.masks.sum(1).astype(np.int64)
        self.net = d["net_argmax"].astype(np.int64)
        held = d["heldout"].astype(bool)
        searched = (d[f"worlds_{target}"] > 0) & ((d[f"cand_{target}"] >= 0).sum(1) >= 2)
        self.tr = np.flatnonzero(~held)
        self.ho = np.flatnonzero(held & searched & (d[f"worlds2_{target}"] > 0))
        is_us = sides_of(base, self.codes, self.x, dev)
        self.side_sel: Dict[str, np.ndarray] = {"US": is_us, "USSR": ~is_us, "both": np.ones_like(is_us)}
        self.moves = root_moves(d, target, self.net)
        b1, b2 = top2(base, self.codes, self.x, self.masks, self.ho, dev)
        self.base_agrees = _share(b1 == self.net[self.ho])
        self.base_second = np.full(self.net.size, -1, np.int64)
        self.base_second[self.ho] = b2
        dep_rows = [self.tr[m1[self.tr] != self.net[self.tr]] for m1, _ in self.moves.values()]
        self.read_rows = np.unique(np.concatenate(dep_rows + [self.ho]))
        x1, x2 = judge_xseed_leads(d, target, self.ho, self.net[self.ho])
        self.xseed = (x1, x2)

    def of(self, rows: np.ndarray, side: str) -> np.ndarray:
        return rows[self.side_sel[side][rows]]

    def baselines(self) -> Dict[str, Dict[str, Dict[str, float]]]:
        out: Dict[str, Dict[str, Dict[str, float]]] = {}
        for name, (m1, m2) in self.moves.items():
            out[name] = {}
            for side in SIDES:
                tr, ho = self.of(self.tr, side), self.of(self.ho, side)
                dep_tr = tr[m1[tr] != self.net[tr]]
                dep_ho = ho[m1[ho] != self.net[ho]]
                twice = ho[m2[ho] >= 0]
                twice_dep = dep_ho[m2[dep_ho] >= 0]
                out[name][side] = {
                    "train_rows": float(tr.size), "train_departures": float(dep_tr.size),
                    "heldout_rows": float(ho.size), "heldout_departures": float(dep_ho.size),
                    "heldout_departure_rate": _share(m1[ho] != self.net[ho]),
                    "root_self_agree_dep": _share(m2[twice_dep] == m1[twice_dep]),
                    "root_self_agree_all": _share(m2[twice] == m1[twice]),
                    "uniform_other_dep": float((1.0 / np.maximum(self.n_legal[dep_ho] - 1, 1)).mean())
                    if dep_ho.size else float("nan"),
                    "base_second_choice_dep": _share(self.base_second[dep_ho] == m1[dep_ho]),
                }
        return out

    def bars(self) -> Dict[str, Dict[str, float]]:
        """The root's own cross-seed gain per side (the gain's bar)."""
        out: Dict[str, Dict[str, float]] = {}
        sel_ho = {s: self.side_sel[s][self.ho] for s in SIDES}
        for side in SIDES:
            g1, g2 = (gain_summary(v[sel_ho[side]]) for v in self.xseed)
            out[side] = {"gain_judge_xseed": 0.5 * (g1["gain"] + g2["gain"]),
                         "gain_judge_xseed_coverage": 0.5 * (g1["coverage"] + g2["coverage"])}
        return out

    def student(self, model: nn.Module) -> Dict[str, Any]:
        if int(getattr(model, "obs_feature_bits", 0)) != self.codes.features:
            raise SystemExit("the student reads another observation feature set than the original network")
        amax = np.full(self.net.size, -1, np.int64)
        amax[self.read_rows] = top2(model, self.codes, self.x, self.masks, self.read_rows, self.dev)[0]
        res: Dict[str, Any] = {"definitions": {}, "gain": {}}
        for name, (m1, _m2) in self.moves.items():
            res["definitions"][name] = {}
            for side in SIDES:
                tr, ho = self.of(self.tr, side), self.of(self.ho, side)
                dep_tr = tr[m1[tr] != self.net[tr]]
                dep_ho = ho[m1[ho] != self.net[ho]]
                res["definitions"][name][side] = {
                    "train_fit_dep": _share(amax[dep_tr] == m1[dep_tr]),
                    "held_agree_dep": _share(amax[dep_ho] == m1[dep_ho]),
                    "held_agree_all": _share(amax[ho] == m1[ho]),
                    "held_keep_net_dep": _share(amax[dep_ho] == self.net[dep_ho]),
                }
        v = judged_leads(self.d, self.t, self.ho, amax[self.ho], self.net[self.ho], [("cand", "lead"), ("cand2", "lead2")])
        for side in SIDES:
            sel = self.side_sel[side][self.ho]
            vs = v[sel]
            have = vs[np.isfinite(vs)]
            res["gain"][side] = {**gain_summary(vs),
                                 "gain_se": float(have.std() / math.sqrt(have.size)) if have.size > 1 else float("nan"),
                                 "departure_rate": _share(amax[self.ho][sel] != self.net[self.ho][sel])}
        return res


def _pct(x: float) -> str:
    return "--" if x != x else f"{100 * x:.1f}%"


def report(reader: Reader, results: Dict[str, Dict[str, Any]], base_rows: Dict[str, Dict[str, Dict[str, float]]],
           bars: Dict[str, Dict[str, float]]) -> str:
    lines: List[str] = [f"# Students against teacher {reader.t}", "",
                        f"{reader.tr.size:,} training rows; {reader.ho.size:,} held-out rows searched twice. The "
                        f"original network's argmax is the file's net_argmax on {_pct(reader.base_agrees)} of them.", "",
                        "Departure definitions read:", ""]
    lines += [f"* `{n}` -- {DEFINITIONS[n]}" for n in reader.moves]
    lines += ["", "## The root and the baselines (held-out departures unless named)", "",
              "| definition | side | train departures | held-out departures (rate) | root self-agreement: departures / all "
              "| uniform over the other legal moves | the original's second choice |",
              "|:---|:---|---:|---:|---:|---:|---:|"]
    for name, per in base_rows.items():
        for side, b in per.items():
            lines.append(f"| {name} | {side} | {int(b['train_departures']):,} | {int(b['heldout_departures']):,} "
                         f"({_pct(b['heldout_departure_rate'])}) | {_pct(b['root_self_agree_dep'])} / "
                         f"{_pct(b['root_self_agree_all'])} | {_pct(b['uniform_other_dep'])} | "
                         f"{_pct(b['base_second_choice_dep'])} |")
    lines += ["", "## The students' agreement with the root's move", "",
              "| student | definition | side | training fit (departures) | held-out: departures | held-out: all | "
              "keeps the network's move (held-out departures) |", "|:---|:---|:---|---:|---:|---:|---:|"]
    for stu, r in results.items():
        for name, per in r["definitions"].items():
            for side, a in per.items():
                lines.append(f"| {stu} | {name} | {side} | {_pct(a['train_fit_dep'])} | {_pct(a['held_agree_dep'])} | "
                             f"{_pct(a['held_agree_all'])} | {_pct(a['held_keep_net_dep'])} |")
    lines += ["", "## Realised gain on the held-out games (the root's two-seed lead of the student's argmax over the "
              "network's move, per decision)", "",
              "| student | side | departs | gain | SE | coverage | the root's own cross-seed gain (coverage) |",
              "|:---|:---|---:|---:|---:|---:|---:|"]
    for stu, r in results.items():
        for side, g in r["gain"].items():
            lines.append(f"| {stu} | {side} | {_pct(g['departure_rate'])} | {g['gain']:+.4f} | {g['gain_se']:.4f} | "
                         f"{_pct(g['coverage'])} | {bars[side]['gain_judge_xseed']:+.4f} "
                         f"({_pct(bars[side]['gain_judge_xseed_coverage'])}) |")
    return "\n".join(lines) + "\n"


def _named(spec: str) -> Tuple[str, str]:
    if "=" in spec:
        name, path = spec.split("=", 1)
        return name, path
    p = spec.rstrip("/")
    return (os.path.basename(p) if os.path.isdir(p) else os.path.basename(os.path.dirname(p)) or p), spec


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="the tools/distill_targets.py set the students were fitted on")
    ap.add_argument("--target", required=True, help="the teacher's name in it (e.g. r64)")
    ap.add_argument("--students", nargs="+", required=True, metavar="[NAME=]PATH",
                    help="policy-fit checkpoints or run directories (a directory reads its policy_fit_last.pt)")
    ap.add_argument("--base", default=None, help="the original network (default: the set's own checkpoint)")
    ap.add_argument("--token-chunk", type=int, default=4096, help="rows per token-path pass for a token student")
    ap.add_argument("--device", default=None)
    ap.add_argument("--json", default=None, help="also write the readings here")
    ap.add_argument("--markdown", default=None, help="also write the report here")
    a = ap.parse_args(argv)
    require_fresh()
    check_raw_states(a.dataset)
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    base_path = a.base
    meta_path = a.dataset + ".meta.json"
    if base_path is None:
        with open(meta_path, encoding="utf-8") as fh:
            base_path = json.load(fh).get("checkpoint")
        if not base_path:
            raise SystemExit(f"{meta_path} names no checkpoint: pass --base")
    d = load_npz_mmap(a.dataset)
    reader = Reader(d, a.target, load_network(base_path, dev, a.token_chunk), dev)
    base_rows, bars = reader.baselines(), reader.bars()
    results: Dict[str, Dict[str, Any]] = {}
    for spec in a.students:
        name, path = _named(spec)
        results[name] = reader.student(load_network(path, dev, a.token_chunk))
        results[name]["path"] = path
        print(f"read {name} ({path})", flush=True)
    text = report(reader, results, base_rows, bars)
    print(text)
    if a.markdown:
        with open(a.markdown, "w", encoding="utf-8") as fh:
            fh.write(text)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as fh:
            json.dump({"dataset": a.dataset, "target": a.target, "base": base_path, "definitions": DEFINITIONS,
                       "base_agrees_with_net_argmax": reader.base_agrees, "baselines": base_rows, "bars": bars,
                       "students": results}, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
