#!/usr/bin/env python3
"""Seed-matched trainer iterations on two engine builds, compared array by array (2026-12-16).

**Run it for any change to GameState's bytes** (a member added, moved or resized -- even one no rule or observation
reads), against the build before, beside the seed-matched games and `tests/training/test_trainer_identity.py`. P65's turn
record was such a change: the chance-outcome dedup compared the member bytes, so every face of a roll became its own
outcome state, and a long compound chain under network play passed kMaxCompoundOutcomes and stopped the width run at
~4,074M. Whether the trainer's stored data had moved too could only be answered by running the trainer on both builds;
this is that check (it found the stored rollouts equal but for one probability 1 ulp apart in 26,347 chance nodes,
absorbed before the advantages, and the distinct outcome states split from at most 12 to 110 per node).

Each build runs `NashPGTrainer.train_iteration` on the CPU, seeded alike, with the base recipe's trainer options (R219:
afterstate advantage with roll faces, the pre-deal critic, per-player GAE, side-independent update, zero-avoid 0.01, clip
0.1, lambda 0.96, lr 3e-4) on a small A48-shaped LadderNet, and hashes at each update's entry every buffer tensor
(advantages and returns included), every afterstate row's arrays (rows, roll outcomes and their probabilities, values,
averages), the pre-deal rows, the afterstate and pre-deal targets as built, and the active and reference networks after
every update. Arrays of up to 2M elements are kept, so a difference is reported with its largest absolute and relative
size. `--count` (on by default in `pair`) also replays every env step on a copy of its state, the runner's exact walk, and
counts per compound chance node its distinct outcome states (`ts.roll_chain`) and the outcome rows stored
(`ts.roll_outcomes`); every replay is checked against the runner's own state after the step.

The torch numerics depend on the machine and the thread count, so compare two builds on one machine with the same
`--threads`; a build against itself is bit for bit (checked 2026-12-16, with and without `--count`).

Usage -- one command, two worktrees, each built (clang) and fresh (`tools/scripts/check_engine_fresh.sh` in each):

    CUDA_VISIBLE_DEVICES="" PYTHONPATH=.:build/release nice -n 15 .venv/bin/python tools/scripts/trainer_identity.py \\
        pair <worktree of the build before> <worktree of the build after>

A worktree of the build before: `git worktree add --detach <path> <commit>`, then configure and build it as CLAUDE.md
says. Each build runs in its own process with PYTHONPATH=<worktree>:<worktree>/build/release (this file is run, the
trainer and engine are the worktree's own; a build older than the hooks below -- NashPGTrainer.train_step,
_build_predeal_targets, nash_pg.build_afterstate_targets -- raises). Exit 0: bit for bit; 1: something differs (the
report says what and by how much). Or one build at a time, and the comparison:

    PYTHONPATH=<wt>:<wt>/build/release .venv/bin/python tools/scripts/trainer_identity.py run --out <prefix> --count
    PYTHONPATH=.:build/release .venv/bin/python tools/scripts/trainer_identity.py compare <prefix a> <prefix b>

Outputs (`<prefix>.json`, hashes and counts; `<prefix>.npz`, the kept arrays, tens of MB) go under the shared data tree
(`data/scratch/trainer_identity/<stamp>`), removed after `pair` unless `--keep`. The default feature set is the width
run's (E9-A53-R219-S45, the default of new runs plus own_known); `--features` takes others (B1's: leaky_stop in place of
coup_loss_slot) and `--overlap` runs --overlap-rollout (B1's R227). `--level1 <age count>` runs the two-level network (P67's R228: a
small level 1 on the side networks, with --level1-skip-unread, --level1-groups, --level1-lr-mult and --token-no-decay)
under that age count (ai/training/two_level.py), without the chance-node counts, which no network's shape changes. A
build from before the counts were named (2026-12-28) has one, `decisions` under this capture.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Callable, Dict, List, Optional, cast

import numpy as np
import torch

import ts_engine as ts
from ai.models.ladder_net import create_ladder_net, token_vector_names
from ai.models.level1 import Level1
from ai.training import two_level as age
from ai.rewards.reward_calculator import ZeroSumTerminalReward
from ai.training import nash_pg
from ai.training.generic_trainer import obs_feature_bits
from ai.training.nash_pg import NashPGTrainer
from bindings.ts_env import TsVectorizedEnv
from tools.lib.data_root import data_path
from tools.lib.engine_fingerprint import require_fresh

#: The test suites' small A48-shaped LadderNet (tests/training/test_overlap_rollout.py).
CFG: Dict[str, Any] = dict(input_mode="grouped", aggregation="flatten", branch_head=True, play_mode_head=True,
                           entity_dim=16, entity_proj_dim=32, per_entity_heads=16, head_context=True,
                           head_static=True, head_entities="country", head_center=True, identity_dim=0,
                           drop_static=True, hidden_dim=64, num_res_blocks=0, num_attn_heads=4, card_lookup=False,
                           card_lookup_heads=0, card_lookup_dim=0, card_lookup_identity_dim=0,
                           categorical_value=False, side_nets=True,
                           card_self_attention=False, cross_attention=False)
#: The width run's set (E9-A53-R219-S45).
FEATURES = ["headline_reveal", "opp_event_gated", "uncapped_deficit", "honest_context", "relative_effects",
            "own_known", "coup_loss_slot"]
#: Arrays up to this many elements are kept for the float comparison; larger ones (observations) are hashed only.
SMALL = 2_000_000


def as_array(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().contiguous().numpy()
    return np.ascontiguousarray(np.asarray(x))

#: P67's two-level network, small: A54's structure (a network a side, each with its own level 1).
LEVEL1: Dict[str, Any] = dict(layers=2, dim=32, heads=4, mlp_mult=2, registers=2)


class Recorder:
    """Every array recorded, by iteration and name: its dtype, shape and hash, and the array itself if small."""

    def __init__(self) -> None:
        self.it = 0
        self.hashes: Dict[str, str] = {}
        self.keep: Dict[str, np.ndarray] = {}

    def put(self, key: str, x: Any) -> None:
        a = as_array(x)
        k = f"it{self.it}.{key}"
        self.hashes[k] = f"{a.dtype}{list(a.shape)}:" + hashlib.sha256(a.tobytes()).hexdigest()[:24]
        if a.size <= SMALL and a.dtype.kind in "fiub":
            self.keep[k] = a


class ChanceCounts:
    """Per compound chance node the runner's exact walk meets: distinct outcome states and outcome rows stored."""

    def __init__(self, features: int) -> None:
        self.features = features
        self.nodes = 0
        self.states: Counter[int] = Counter()
        self.rows: Counter[int] = Counter()
        self.dice: Counter[int] = Counter()
        self.replay_ok = 0
        self.replay_bad = 0

    def node(self, s: Any, side: Any) -> None:
        dice, nstates = ts.roll_chain(s, True)
        _obs, prob, _term, _res = ts.roll_outcomes(s, side, self.features, True, True)
        self.nodes += 1
        self.states[int(nstates)] += 1
        self.rows[len(prob)] += 1
        self.dice[int(dice)] += 1

    def walk(self, state: Any, action: int) -> Any:
        """The runner's walk_afterstates_exact after `action`, on a copy; returns the state it stops at."""
        s = state.clone()
        side = s.ctx().decision_player
        ts.Engine.step_flat(s, action, False)
        if rolls_a_die(s):
            self.node(s, side)
        chained = False
        for k in range(64):
            if ts.Engine.is_terminal(s):
                break
            if at_chance(s):
                die = rolls_a_die(s)
                if die and not chained and k > 0:
                    self.node(s, side)
                if ts.Engine.auto_advance_step(s, 1) == 0:
                    break
                chained = die and ts.die_ahead(s, True) is not None
                continue
            if ts.Engine.auto_advance_step(s, 1) == 0:
                break
        return s

    def summary(self) -> Dict[str, Any]:
        return {"nodes": self.nodes, "states_per_node": dict(sorted(self.states.items())),
                "rows_per_node": dict(sorted(self.rows.items())), "dice_per_node": dict(sorted(self.dice.items())),
                "replay_ok": self.replay_ok, "replay_bad": self.replay_bad}


def at_chance(s: Any) -> bool:
    c = s.ctx()
    return int(c.decision_player) == int(ts.Player.NONE) and c.decision_type == ts.DecisionType.ROLL_DIE


def rolls_a_die(s: Any) -> bool:
    return (at_chance(s) and int(s.ctx().pending_roll_type) not in (int(ts.RollType.NONE), int(ts.RollType.TURN_CLEANUP))
            and not ts.Engine.is_terminal(s))


def hook_trainer(rec: Recorder) -> None:
    """Record the rollout at each update's entry (in an overlapped run: the hand-off, on the update thread) and the
    targets as the update builds them."""
    orig_train_step: Callable[[NashPGTrainer], Dict[str, float]] = NashPGTrainer.train_step

    def train_step(self: NashPGTrainer) -> Dict[str, float]:
        for k, v in sorted(vars(self.buffer).items()):
            if isinstance(v, torch.Tensor):
                rec.put("buffer." + k, v)
        for i, r in enumerate(self._as_rows):
            for k, v in sorted(vars(r).items()):
                if isinstance(v, (torch.Tensor, np.ndarray)):
                    rec.put(f"as{i}.{k}", v)
        for i, r in enumerate(self._predeal_rows):
            rec.put(f"pd{i}.us", r.us)
            rec.put(f"pd{i}.ussr", r.ussr)
            rec.put(f"pd{i}.envs", np.asarray(r.envs))
        return orig_train_step(self)

    NashPGTrainer.train_step = train_step  # type: ignore[method-assign]

    orig_targets: Callable[..., Any] = nash_pg.build_afterstate_targets

    def build_afterstate_targets(*a: Any, **kw: Any) -> Any:
        out = orig_targets(*a, **kw)
        for j, x in enumerate(out[:3]):
            if x is not None:
                rec.put(f"as_targets.{j}", x)
        return out

    nash_pg.build_afterstate_targets = build_afterstate_targets

    orig_pd: Callable[[NashPGTrainer], None] = NashPGTrainer._build_predeal_targets

    def build_predeal_targets(self: NashPGTrainer) -> None:
        orig_pd(self)
        if self._pd_obs is not None:
            rec.put("pd_targets.obs", self._pd_obs)
            rec.put("pd_targets.tgt", self._pd_tgt)

    NashPGTrainer._build_predeal_targets = build_predeal_targets  # type: ignore[method-assign]


def hook_counting(counts: ChanceCounts) -> None:
    """Before each env step, replay every env's walk on a copy and count its chance nodes; after it, check the copy
    reached the runner's own state (an env whose game ended is reset by then, and not checked)."""
    orig_step: Callable[..., Any] = TsVectorizedEnv.step

    def step(self: TsVectorizedEnv, actions: Any, *a: Any, **kw: Any) -> Any:
        acts = np.asarray(actions).astype(np.int64)
        replays = []
        for i in range(self.num_envs):
            s = self.runner.get_state(i)
            if int(s.ctx().decision_player) == int(ts.Player.NONE) or ts.Engine.is_terminal(s):
                continue
            replays.append((i, counts.walk(s, int(acts[i]))))
        out = orig_step(self, actions, *a, **kw)
        dones = np.asarray(out[3])
        for i, s in replays:
            if bool(dones[i]):
                continue
            got = self.runner.get_state(i)
            same = (got.rng_state == s.rng_state and got.turn == s.turn and got.action_round == s.action_round
                    and int(got.ctx().decision_type) == int(s.ctx().decision_type))
            if same:
                counts.replay_ok += 1
            else:
                counts.replay_bad += 1
        return out

    TsVectorizedEnv.step = step  # type: ignore[method-assign]


def run(args: argparse.Namespace) -> int:
    require_fresh()
    torch.set_num_threads(int(args.threads))
    feats = obs_feature_bits(args.features)
    rec = Recorder()
    hook_trainer(rec)
    counts: Optional[ChanceCounts] = None
    if args.count:
        counts = ChanceCounts(feats)
        hook_counting(counts)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cpu")
    two_level: Dict[str, Any] = {}
    if args.level1:
        net = create_ladder_net(dev, **{**CFG, "obs_features": feats, "level1": LEVEL1})
        for m in net.modules():
            if isinstance(m, Level1):
                m.skip_unread = True
        if hasattr(age, "set_age_count"):
            age.set_age_count(net, args.level1)
        elif args.level1 != "decisions":
            raise SystemExit("this build's trainer stores the age count `decisions` only")
        own = [n for n, _ in net.named_parameters() if ".level1." in f".{n}"]
        two_level = dict(level1_groups=2, lr_mults={n: 0.25 for n in own}, optimizer_apart=own,
                         no_decay=token_vector_names(net))
    else:
        net = create_ladder_net(dev, **{**CFG, "obs_features": feats})
    env = TsVectorizedEnv(num_envs=args.envs, base_seed=1000 + args.seed, game_seed=1000 + args.seed,
                          reward_calculator=ZeroSumTerminalReward())
    t = NashPGTrainer(active_net=net, env=env, num_envs=args.envs, buffer_size=args.steps, batch_size=args.batch,
                      lr=args.lr, eta=0.1, ref_update_freq=2 * args.envs * args.steps, clip_eps=0.1, ent_coef=0.0,
                      gae_lambda=0.96, zero_avoid_coef=0.01, afterstate_value_coef=1.0, afterstate_frac=1.0,
                      afterstate_advantage=True, per_player_gae=True, predeal_value_coef=1.0,
                      side_independent_update=True, cuda_graphs=False, overlap_rollout=args.overlap, device=dev, **two_level)
    for k, v in sorted(t.active_net.state_dict().items()):
        rec.put("net0." + k, v)
    for it in range(1, args.iters + 1):
        rec.it = it
        t0 = time.time()
        m = t.train_iteration()
        for k, v in sorted(t.active_net.state_dict().items()):
            rec.put("net." + k, v)
        for k, v in sorted(t.reference_net.state_dict().items()):
            rec.put("ref." + k, v)
        print(f"[{ts.__file__}] iteration {it}: {t.total_env_steps} steps, "
              f"{int(m.get('afterstate/rows_before_roll', 0))} before-roll rows, {time.time() - t0:.1f}s", flush=True)
    out: Dict[str, Any] = {"hashes": rec.hashes, "features": feats, "args": vars(args), "engine": ts.__file__}
    if counts is not None:
        out["counts"] = counts.summary()
    with open(args.out + ".json", "w") as f:
        json.dump(out, f)
    cast(Any, np.savez_compressed)(args.out + ".npz", **rec.keep)
    return 0


def compare(a: str, b: str) -> int:
    """Print what differs between two runs' outputs; 0 if bit for bit, else 1."""
    ja, jb = json.load(open(a + ".json")), json.load(open(b + ".json"))
    ha, hb = ja["hashes"], jb["hashes"]
    print(f"{a}\n  vs {b}: {len(ha)} / {len(hb)} arrays")
    for name, j in (("a", ja), ("b", jb)):
        if "counts" in j:
            c = j["counts"]
            print(f"  {name}: {c['nodes']} chance nodes (dice per node {c['dice_per_node']}); distinct outcome states "
                  f"per node {c['states_per_node']}; outcome rows stored per node {c['rows_per_node']}; replays "
                  f"{c['replay_ok']} matched, {c['replay_bad']} not")
    if ha.keys() != hb.keys():
        print(f"  the arrays recorded differ: {sorted(set(ha) ^ set(hb))[:20]}")
        return 1
    diff = [k for k in ha if ha[k] != hb[k]]
    if not diff:
        print("  BIT FOR BIT")
        return 0
    za, zb = np.load(a + ".npz"), np.load(b + ".npz")
    by_it: Dict[str, List[str]] = defaultdict(list)
    for k in diff:
        by_it[k.split(".")[0]].append(k)
    print(f"  {len(diff)} arrays differ")
    for it in sorted(by_it, key=lambda s: int(s[2:])):
        ks = by_it[it]
        print(f"  {it}: {len(ks)} differ")
        for k in ks[:40]:
            if k in za.files and k in zb.files and za[k].shape == zb[k].shape:
                x, y = za[k].astype(np.float64), zb[k].astype(np.float64)
                fin = np.isfinite(x) & np.isfinite(y)
                nan_mismatch = int((np.isnan(x) != np.isnan(y)).sum())
                d = np.abs(x - y)[fin]
                rel = d / np.maximum(np.abs(x[fin]), 1e-30)
                print(f"    {k} {ha[k].split(':')[0]}: {int((d > 0).sum())} elements differ, max abs "
                      f"{d.max() if d.size else 0.0:.3e}, max rel {rel.max() if rel.size else 0.0:.3e}, "
                      f"NaN mismatches {nan_mismatch}")
            else:
                print(f"    {k}: {ha[k].split(':')[0]} vs {hb[k].split(':')[0]} (not kept, or the shape differs)")
    return 1


def pair(args: argparse.Namespace) -> int:
    out_dir = args.out_dir or data_path("scratch", "trainer_identity", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    prefixes = []
    try:
        for name, wt in (("before", args.before), ("after", args.after)):
            wt = os.path.abspath(wt)
            prefix = os.path.join(out_dir, name)
            env = {**os.environ, "PYTHONPATH": f"{wt}:{os.path.join(wt, 'build', 'release')}",
                   "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": str(args.threads)}
            cmd = [sys.executable, os.path.abspath(__file__), "run", "--out", prefix, "--envs", str(args.envs),
                   "--steps", str(args.steps), "--iters", str(args.iters), "--batch", str(args.batch),
                   "--lr", str(args.lr), "--seed", str(args.seed), "--threads", str(args.threads),
                   "--features", *args.features]
            if args.overlap:
                cmd.append("--overlap")
            if args.level1:
                cmd += ["--level1", args.level1]
            elif not args.no_count:
                cmd.append("--count")
            print(f"== {name}: {wt}", flush=True)
            subprocess.run(cmd, env=env, cwd=wt, check=True)
            prefixes.append(prefix)
        return compare(prefixes[0], prefixes[1])
    finally:
        if not args.keep:
            shutil.rmtree(out_dir, ignore_errors=True)
        else:
            print(f"outputs kept in {out_dir}")


def add_run_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--steps", type=int, default=128, help="buffer steps a rollout")
    p.add_argument("--iters", type=int, default=16)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=45)
    p.add_argument("--threads", type=int, default=4, help="torch / OpenMP threads; compare runs with the same")
    p.add_argument("--features", nargs="+", default=list(FEATURES))
    p.add_argument("--overlap", action="store_true", help="--overlap-rollout (B1's R227)")
    p.add_argument("--level1", choices=("decisions", "applied_steps"), default=None,
                   help="the two-level network's path (P67's R228) under this age count")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("pair", help="run both builds and compare them")
    pr.add_argument("before", help="worktree of the build before (built and fresh)")
    pr.add_argument("after", help="worktree of the build after (built and fresh)")
    pr.add_argument("--out-dir", default=None)
    pr.add_argument("--keep", action="store_true", help="keep the outputs (tens of MB)")
    pr.add_argument("--no-count", action="store_true", help="skip the chance-node counts")
    add_run_options(pr)
    r = sub.add_parser("run", help="one build: the one on PYTHONPATH")
    r.add_argument("--out", required=True, help="output prefix (.json and .npz)")
    r.add_argument("--count", action="store_true", help="count each chance node's outcome states and rows")
    add_run_options(r)
    c = sub.add_parser("compare", help="compare two runs' outputs")
    c.add_argument("a")
    c.add_argument("b")
    return p


def main() -> int:
    args = build_parser().parse_args()
    if args.cmd == "run":
        return run(args)
    if args.cmd == "compare":
        return compare(args.a, args.b)
    return pair(args)


if __name__ == "__main__":
    sys.exit(main())
