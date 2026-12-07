#!/usr/bin/env python3
"""The search disagreement bank: where Gumbel search departs from the raw network, and why.

An offline diagnostic. Nothing here changes how a player or a training run behaves; the Gumbel
root is driven through its ordinary agent (`gumbel:` spec), and only reads its per-candidate
statistics (`GumbelRoot.last_stats`).

Stages (each resumable, each writing JSONL.gz rows of schema `SCHEMA`):

* `select` -- (local) the bank: a stratified random sample of the annotated positions, most of it
  where some searcher departs from the raw network and the rest an agreement control. Strata are
  (agreement, decision group, era, departure size), and every row carries `weight` = positions in
  its stratum / positions kept from it, so population figures (regret per game, the share of regret
  in the tail) reweight the bank back to the decisions the raw network meets.
* `reference` -- each bank position solved by a larger Gumbel root (`--ref-k`, default 16, so the
  reference can choose a move outside every deployed searcher's candidates) at `--ref-sims`, with
  `--ref-seeds` independent runs; then the moves that matter (raw, each searcher's, every reference
  run's, the raw network's top `--top`) each valued by an equal-budget search (`--value-sims`) in
  the same `--worlds` redealt worlds, and by the bare critic (one evaluation) in those worlds, so
  the difference between two moves is taken world by world.
* `oracle` -- for bank rows carrying a `target` move (the reference best) that a deployed searcher
  never considered, that searcher run again with the target forced into its candidates in place of
  its least probable one (the set's size unchanged), `--seeds` times: does search pick the move once
  it is shown it? Diagnostic only (`GumbelRoot.choose(candidates=...)`).
* `playouts` -- for bank rows carrying `pmoves`, paired playouts of each move by the raw network
  playing both sides (ai/eval/paired_playouts.py: the mover's unseen cards redealt per pair, the dice
  shared): an outcome-based check on the search-valued regret, independent of the value head.
* `report` -- (local) the tables: reference recall against raw top-k, the regret distribution and its
  concentration, each method's agreement with the reference, breakdowns, the worst raw decisions,
  the candidate/ranking decomposition, the oracle and the playout check (`analysis()`).
* `event-select` -- (local) the event-decision bank, a second bank from the same annotated positions:
  every action-round play-mode decision where the event is legal beside another play, at most
  `--cap` per (card, side), weighted back to its group's population. Each row's `pmoves` are the
  event and the raw network's most probable alternative; on an opponent's card the event is the
  event-first play, the alternative the most probable Ops-first mode, and Space is added, the one
  play that keeps the opponent's event from firing. The `playouts` stage plays them.
* `event-report` -- (local) per card and side: how often the decision comes up, how often raw
  events, the event's playout lead over the alternative, raw's split-sample regret and its loss a
  game split into missed events, wrong events and other departures, beside the model's and the
  human corpus's action-round event rates (event_play_census dumps).
* `subs-select` -- (local) every US play-mode decision for Nuclear Subs with the event legal in the
  annotated positions, with `alt`, the raw network's most probable non-event play.
* `subs` -- per row, paired playouts of four branches (ai/eval/subs_followup.py): `alt`; the Subs
  event with the model playing on; the event then one scripted battleground coup (`next`); the
  event then a battleground coup at every US play-mode decision left in the turn (`all`); with the
  US's coups for the rest of the turn counted in each.
* `subs-report` -- (local) does the model follow Subs with battleground coups, and what the event
  is worth with and without the scripted follow-up, by DEFCON.
* `screen-select` / `confirm-select` -- (local) the playout-judged census, for a player no search
  reference judges well (annotate's `--player`): every bank row's candidates -- the player's move,
  the network's `--top` most probable, k=8 @256's -- go to `playouts` at a modest pair count (the
  screen); `confirm-select` takes the best on those pairs and, where its paired lead over the
  player's move is at least `--floor` and `--z` standard errors, sends the two to `playouts` again
  with a fresh `--seed` (the confirmation), so choosing the best of several noisy scores does not
  inflate the gain the `leak` stage reads (`--screen`, `--large 0`). A row not escalated counts as
  no loss, so the leak is a lower bound: what a full-playout judge can find and recover.
* `regret` -- P64's K2, the last-turn regret: at every `late` position of a start bank
  (tools/lib/start_bank.py, `tools/tournament.py --write-start-bank`: the card choices of turn 10's
  action rounds 5-7), every legal card x mode played out to the end by --model on common futures,
  screened on `--pairs`, the best then confirmed against each player's own line on `--confirm-pairs`
  fresh pairs (ai/eval/move_regret.py): the regret of the raw network's greedy line and, with
  `--player`, of a searched player's, per side. Rows to --out, the tables to <out>.md (+ .json).
* `annotate` -- the raw network plays itself (`--temperature`, default 0.1, the tournaments'
  setting); one decision in `--sample` with two or more legal moves is kept, and each is put to the
  raw network and to every Gumbel configuration in `--budgets` (default the three measured in
  research/log/E7_gumbel_headroom.md: k=4 @16, k=4 @64, k=8 @256), recording each one's choice,
  its candidates, their evaluations and mean values, and when each was dropped. `--part k/N` takes
  a disjoint share of the games, so CI runners split the work. With `--player SPEC` (a player spec
  without its checkpoint, e.g. `rollout:4:32:4:z2`, run on `--model`) that player plays itself
  instead, and every later stage studies *its* move: a row's `raw` is the player's choice and the
  network's argmax moves to `net` -- so the census measures the searched player's leak.

Every Gumbel tree here (annotate's budgets, `reference`, `oracle`, `playouts --continue-with`) takes
`--value`: `auto` (the default) is `value_side="searcher"` for a per-side network (A39 / A40, which
refuses "mover") and "mover", as before, for any other. The stage's `.meta.json` records it.

A row (`SCHEMA` 1):

    id          sha1 of the position token, 16 hex
    model       the checkpoint's file name; the run's sidecar <out>.meta.json holds its sha256
    game        {"seed", "index"}: TsVectorizedEnv base seed and the game's slot; "decision" its
                decision count in the game
    side, turn, ar, phase, decision_type, card   (card: the card the decision is about, or 0)
    legal       legal flat actions, ascending
    logits      the raw network's logit of each legal action, same order
    raw         the raw network's argmax -- with `--player`, the player's choice (the move under study)
    net         with `--player` only: the raw network's argmax
    played      the action self-play took (sampled at the temperature; with `--player` its choice)
    methods     {label: {"spec", "choice", "candidates", "n", "q", "dropped", "value"}}
                (n / q / dropped keyed by action, as strings in JSON; q is the mover's mean value
                of the candidate's position, value the network's value of the position for the mover)
    names       a readable name for every action that appears above
    pos         the workbench's pos= token (tools/scripts/event_play_census.position_token)

    PYTHONPATH=.:build/release python tools/search_bank.py annotate --model swa.pt \\
        --games 1100 --part 1/20 --out part1.jsonl.gz
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import ts_engine as ts
from tools.lib.engine_fingerprint import require_fresh

from ai.eval.move_regret import (Chooser, format_summary, greedy_chooser, own_lines, own_lines_and_candidates,
                                 position_regrets, summarise)
from ai.eval.paired_playouts import compare
from ai.eval.subs_followup import BRANCHES, COUNTS, NUCLEAR_SUBS, subs_branches
from bindings.action_encoder import ActionEncoder
from bindings.engine_ids import card_id
from ai.models.head_registry import is_side_split
from tools.lib.corpus_driver import load_policy, position_token, selfplay, selfplay_seeded, state_from_token
from tools.lib.player_agent import NeuralAgent, OnnxAgent, load_agent
from tools.lib.position_bank import move_name, position_seed
from tools.lib.start_bank import bank_states, read_bank
from tools.scripts.bank_clarity import value_moves_per_world
from tools.scripts.event_play_census import load_holding
from tools.lib.jsonl import sha256_file

SCHEMA = 1
#: label -> (simulations, k): the configurations of research/log/E7_gumbel_headroom.md
DEFAULT_BUDGETS = ("g16=16:4", "g64=64:4", "g256=256:8")


def value_side(model: str, choice: str) -> str:
    """The Gumbel trees' `value_side` for `--value`: as given, or for "auto" "searcher" on a per-side network
    (A39 / A40: one critic per side, which refuses "mover") and "mover", the searchers' default, on any other."""
    if choice != "auto":
        return choice
    return "searcher" if is_side_split(NeuralAgent.from_checkpoint(model, device="cpu").model) else "mover"


def gumbel_spec(model: str, budget: str, value: str) -> str:
    """The `gumbel:` agent spec of `model` at `budget` ("sims:k"), its tree valued from `value`'s side (the spec's
    eighth field; fpu, node filter and worlds keep their defaults)."""
    return f"gumbel:{model}:{budget}::::{value}"


def parse_budgets(specs: Sequence[str]) -> List[Tuple[str, int, int]]:
    out: List[Tuple[str, int, int]] = []
    for s in specs:
        label, rest = s.split("=", 1)
        sims, k = (int(x) for x in rest.split(":"))
        out.append((label, sims, k))
    return out


def row_id(pos: str) -> str:
    return hashlib.sha1(pos.encode()).hexdigest()[:16]


def mover_of(st: ts.GameState) -> ts.Player:
    ctx = st.ctx()
    return ctx.decision_player if ctx.decision_player != ts.Player.NONE else st.phasing_player


def decision_card(st: ts.GameState) -> int:
    """The card a decision is about: the one resolving, else the one being played for Ops, else 0
    (a card choice is about the card chosen, which the action names)."""
    ctx = st.ctx()
    return int(ctx.resolving_card) or int(ctx.pending_op_card)


def legal_actions(st: ts.GameState) -> List[int]:
    return [int(a) for a in np.flatnonzero(np.asarray(ActionEncoder.get_legal_mask(st)))]


def raw_rank(logits: Sequence[float], legal: Sequence[int], action: int) -> int:
    """1-based rank of `action` among the legal moves by raw logit (ties to the lower action id,
    as a stable sort of the legal list gives)."""
    order = sorted(range(len(legal)), key=lambda i: -logits[i])
    return 1 + [legal[i] for i in order].index(action)


def softmax(logits: Sequence[float]) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = np.exp(z - z.max())
    return z / z.sum()


class Sampler:
    """Keeps one decision in `every` with two or more legal moves, from one game."""

    def __init__(self, every: int, seed: int) -> None:
        self.every = every
        self.rng = random.Random(seed)
        self.decision = 0
        self.kept: List[Tuple[int, ts.GameState, int]] = []

    def observe(self, st: ts.GameState, a: int) -> None:
        self.decision += 1
        if len(legal_actions(st)) >= 2 and self.rng.randrange(self.every) == 0:
            self.kept.append((self.decision, st, a))


def _key(d: Dict[int, Any]) -> Dict[str, Any]:
    return {str(a): (round(v, 5) if isinstance(v, float) else v) for a, v in d.items()}


def annotate_states(states: Sequence[ts.GameState], logits_fn: Any, features: int,
                    searchers: Sequence[Tuple[str, str, Any]], seed: int) -> List[Dict[str, Any]]:
    """The raw network's and every searcher's answer at each position (positions of one game)."""
    obs = np.stack([np.asarray(ts.extract_observation_features(s, mover_of(s), features), dtype=np.float32)
                    for s in states])
    masks = np.stack([np.asarray(ActionEncoder.get_legal_mask(s), dtype=np.uint8) for s in states])
    lg = np.asarray(logits_fn(obs, masks), dtype=np.float64)
    rows: List[Dict[str, Any]] = []
    for i, st in enumerate(states):
        legal = legal_actions(st)
        ctx = st.ctx()
        rows.append({
            "schema": SCHEMA, "side": "US" if mover_of(st) == ts.Player.US else "USSR",
            "turn": int(st.turn), "ar": int(st.action_round), "phase": str(st.current_phase).split(".")[-1],
            "decision_type": str(ctx.decision_type).split(".")[-1], "card": decision_card(st),
            "legal": legal, "logits": [round(float(lg[i, a]), 4) for a in legal],
            "raw": legal[int(np.argmax([lg[i, a] for a in legal]))],
            "methods": {}, "pos": position_token(st),
        })
    for label, spec, agent in searchers:
        agent.reseed(seed)
        picks = agent.select_actions_batch(list(states))
        stats = agent.mcts._gumbel.last_stats
        if len(stats) != len(states):
            raise RuntimeError(f"{label}: {len(stats)} search records for {len(states)} positions "
                               "(a position was not searched)")
        for r, a, s in zip(rows, picks, stats):
            r["methods"][label] = {"spec": spec, "choice": int(a), "candidates": list(s["candidates"]),
                                   "n": _key(s["n"]), "q": _key(s["q"]), "dropped": _key(s["dropped"]),
                                   "value": round(float(s["value"]), 5)}
    for r, st in zip(rows, states):
        seen = {r["raw"]} | {m["choice"] for m in r["methods"].values()}
        for m in r["methods"].values():
            seen |= set(m["candidates"])
        r["names"] = {str(a): ActionEncoder.get_action_name(st, a) for a in sorted(seen)}
        r["id"] = row_id(r["pos"])
    return rows


def annotate(a: argparse.Namespace) -> int:

    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 1))))
    k, n = (int(x) for x in a.part.split("/"))
    # Game g (0-based, over all parts) is played from seed base + g; this part takes g = k-1 mod n.
    mine = [g for g in range(a.games) if g % n == k - 1]
    ledger = a.out + ".games.jsonl"
    done = set()
    if os.path.exists(ledger):
        if not a.resume:
            raise SystemExit(f"{a.out} exists: pass --resume to continue it, or remove it")
        done = {json.loads(line)["game"] for line in open(ledger)}
    todo = [g for g in mine if g not in done]
    budgets = parse_budgets(a.budgets)
    value = value_side(a.model, a.value)
    json.dump({"schema": SCHEMA, "model": os.path.basename(a.model), "model_sha256": sha256_file(a.model),
               "temperature": None if a.player else a.temperature, "player": a.player,
               "sample": a.sample, "seed": a.seed, "games": a.games,
               "part": a.part, "budgets": {lb: {"simulations": s, "k": kk} for lb, s, kk in budgets},
               "value_side": value},
              open(a.out + ".meta.json", "w"), indent=1)
    logits_fn, features = load_policy(a.model)
    player: Any = None
    if a.player:
        head, _, rest = a.player.partition(":")
        player = load_agent(f"{head}:{a.model}" + (f":{rest}" if rest else ""), device=a.device)
    searchers = []
    for label, sims, kk in budgets:
        searchers.append((label, f"gumbel:{sims}:{kk}",
                          load_agent(gumbel_spec(a.model, f"{sims}:{kk}", value), device=a.device)))
    t0 = time.time()
    total = 0
    gi = 0
    for c0 in range(0, len(todo), a.games_at_once):
        chunk = todo[c0:c0 + a.games_at_once]
        if player is not None:
            player.reseed(a.seed + chunk[0])
        if len(chunk) == 1:
            trackers = selfplay(logits_fn, features, 1, a.seed + chunk[0], 1, a.temperature,
                                lambda: Sampler(a.sample, a.seed + chunk[0]),
                                states_fn=None if player is None else player.select_actions_batch)
        else:
            trackers = selfplay_seeded(logits_fn, features, [a.seed + g for g in chunk], a.temperature,
                                       [lambda g=g: Sampler(a.sample, a.seed + g) for g in chunk],
                                       states_fn=None if player is None else player.select_actions_batch)
        for g, tracker in zip(chunk, trackers):
            gi += 1
            total += _annotate_game(a, g, gi, len(todo), tracker.kept, logits_fn, features, searchers, player,
                                    ledger, total, t0)
    return 0


def _annotate_game(a: Any, g: int, gi: int, n_todo: int, kept: List[Any], logits_fn: Any, features: int,
                   searchers: List[Any], player: Any, ledger: str, total: int, t0: float) -> int:
    """One played game's kept positions put to the searchers and appended to the part's output."""
    rows: List[Dict[str, Any]] = []
    for lo in range(0, len(kept), a.chunk):
        part = kept[lo:lo + a.chunk]
        got = annotate_states([s for _, s, _ in part], logits_fn, features, searchers, seed=a.seed + g)
        for (dec, _s, played), r in zip(part, got):
            r.update({"model": os.path.basename(a.model), "game": {"seed": a.seed + g, "index": g},
                      "decision": dec, "played": played})
            if player is not None:
                # The player's move is the one under study; every later stage reads it as `raw`.
                r["net"], r["raw"] = r["raw"], int(played)
                r["names"].setdefault(str(int(played)), ActionEncoder.get_action_name(_s, int(played)))
            rows.append(r)
    with gzip.open(a.out, "at") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    with open(ledger, "a") as f:
        f.write(json.dumps({"game": g, "rows": len(rows)}) + "\n")
    print(f"[{gi}/{n_todo}] game {g}: {len(rows)} positions ({total + len(rows)} this run, "
          f"{time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
    return len(rows)


def decision_group(r: Dict[str, Any]) -> str:
    """Coarse decision class for stratification: the card decisions apart, then the rest by type."""
    dt = r["decision_type"]
    if dt == "SELECT_CARD":
        return "headline" if r["phase"] == "HEADLINE" else "card"
    if dt in ("SELECT_PLAY_MODE", "SELECT_OP_MODE", "POINT_NODE"):
        return dt.lower()
    return "event_choice"


def era(turn: int) -> str:
    return "early" if turn <= 3 else ("mid" if turn <= 7 else "late")


def departure(r: Dict[str, Any], label: Optional[str] = None) -> float:
    """How much better a searcher (default the last, i.e. the largest, budget) thinks its move is than
    the raw argmax: q(choice) - q(raw), both from the searcher's own record (0 where it played the
    raw move or lacks a value)."""
    m = r["methods"][label or list(r["methods"])[-1]]
    qc, qr = m["q"].get(str(m["choice"])), m["q"].get(str(r["raw"]))
    if m["choice"] == r["raw"] or qc is None or qr is None:
        return 0.0
    return float(qc) - float(qr)


@dataclass(frozen=True, order=True)
class Stratum:
    """A bank row's sampling stratum; ordered as the fields read, the order `select` allocates in."""
    kind: str        #: "agree" (every searcher plays the raw move) or "disagree"
    decision: str    #: `decision_group`
    era: str         #: `era` of the turn
    size: str        #: the departure's size, "-" where every searcher agrees

    @property
    def label(self) -> str:
        """The stored `stratum` field: the four parts joined by "/"."""
        return "/".join((self.kind, self.decision, self.era, self.size))


def stratum(r: Dict[str, Any]) -> Stratum:
    choices = {m["choice"] for m in r["methods"].values()}
    agree = choices == {r["raw"]}
    d = departure(r)
    size = "-" if agree else ("small" if d < 0.02 else ("medium" if d < 0.08 else "large"))
    return Stratum("agree" if agree else "disagree", decision_group(r), era(int(r["turn"])), size)


def select(rows: Sequence[Dict[str, Any]], size: int, control: int, seed: int) -> List[Dict[str, Any]]:
    """`size - control` disagreement rows spread as evenly as availability allows over their strata
    (water-filling), and `control` agreement rows the same way; each row weighted by its stratum's
    population over its sample."""
    rng = random.Random(seed)
    groups: Dict[Stratum, List[Dict[str, Any]]] = {}
    for r in sorted(rows, key=lambda r: r["id"]):
        groups.setdefault(stratum(r), []).append(r)
    out: List[Dict[str, Any]] = []
    for kind, budget in (("disagree", size - control), ("agree", control)):
        keys = sorted(k for k in groups if k.kind == kind)
        alloc = {k: 0 for k in keys}
        left = budget
        open_ = [k for k in keys if groups[k]]
        while left > 0 and open_:
            share = max(1, left // len(open_))
            for k in list(open_):
                take = min(share, len(groups[k]) - alloc[k], left)
                alloc[k] += take
                left -= take
                if alloc[k] >= len(groups[k]):
                    open_.remove(k)
                if left == 0:
                    break
        for k in keys:
            if alloc[k] == 0:
                continue
            pick = rng.sample(groups[k], alloc[k])
            w = len(groups[k]) / alloc[k]
            for r in pick:
                out.append(dict(r, stratum=k.label, weight=round(w, 4)))
    return out


def moves_to_value(r: Dict[str, Any], ref_choices: Sequence[int], top: int) -> List[int]:
    """The moves a reference values at a position: the raw argmax, every searcher's choice, every
    reference run's, and the raw network's `top` most probable, most probable first."""
    order = sorted(range(len(r["legal"])), key=lambda i: -r["logits"][i])
    want = [r["legal"][i] for i in order[:top]] + [r["raw"]]
    want += [m["choice"] for m in r["methods"].values()] + list(ref_choices)
    rank = {r["legal"][i]: k for k, i in enumerate(order)}
    return sorted(dict.fromkeys(int(a) for a in want), key=lambda a: rank[a])


def reference(a: argparse.Namespace) -> int:

    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 1))))
    k, n = (int(x) for x in a.part.split("/"))
    rows = sorted(read_rows([a.bank]), key=lambda r: r["id"])
    rows = [r for i, r in enumerate(rows) if i % n == k - 1]
    done = set()
    if os.path.exists(a.out):
        if not a.resume:
            raise SystemExit(f"{a.out} exists: pass --resume to continue it, or remove it")
        with gzip.open(a.out, "rt") as f:
            done = {json.loads(line)["id"] for line in f}
    todo = [r for r in rows if r["id"] not in done]
    value = value_side(a.model, a.value)
    json.dump({"schema": SCHEMA, "stage": "reference", "model": os.path.basename(a.model),
               "model_sha256": sha256_file(a.model), "ref": {"simulations": a.ref_sims, "k": a.ref_k,
                                                          "seeds": a.ref_seeds},
               "values": {"simulations": a.value_sims, "worlds": a.worlds, "top": a.top},
               "critic": {"simulations": a.critic_sims}, "value_side": value},
              open(a.out + ".meta.json", "w"), indent=1)
    agent: Any = load_agent(gumbel_spec(a.model, f"{a.ref_sims}:{a.ref_k}", value), device="cpu")
    t0 = time.time()
    for lo in range(0, len(todo), a.chunk):
        batch = todo[lo:lo + a.chunk]
        states = [state_from_token(r["pos"]) for r in batch]
        runs: List[List[Dict[str, Any]]] = [[] for _ in batch]
        for j in range(a.ref_seeds):
            seed = (int(batch[0]["id"], 16) + 7919 * j) % (1 << 31)
            agent.reseed(seed)
            picks = agent.select_actions_batch(states)
            for i, (c, st) in enumerate(zip(picks, agent.mcts._gumbel.last_stats)):
                runs[i].append({"seed": seed, "choice": int(c), "candidates": list(st["candidates"]),
                                "n": _key(st["n"]), "q": _key(st["q"])})
        moves = [moves_to_value(r, [x["choice"] for x in rr], a.top) for r, rr in zip(batch, runs)]
        seed = int(batch[0]["id"], 16) % (1 << 31)
        vals = value_moves_per_world(agent.mcts, states, moves, a.value_sims, a.worlds, seed)
        crit = value_moves_per_world(agent.mcts, states, moves, a.critic_sims, a.worlds, seed)
        with gzip.open(a.out, "at") as f:
            for r, st, rr, ms, v, c in zip(batch, states, runs, moves, vals, crit):
                choices = [x["choice"] for x in rr]
                best = max(set(choices), key=lambda x: (choices.count(x), -choices.index(x)))
                out = {"schema": SCHEMA, "id": r["id"], "moves": ms,
                       "names": {str(m): ActionEncoder.get_action_name(st, m) for m in ms},
                       "reference": {"runs": rr, "action": best, "agreement": choices.count(best) / len(choices)},
                       "values": {str(m): [None if x is None else round(x, 5) for x in v[m]] for m in ms},
                       "critic": {str(m): [None if x is None else round(x, 5) for x in c[m]] for m in ms}}
                f.write(json.dumps(out, separators=(",", ":")) + "\n")
        print(f"{lo + len(batch)}/{len(todo)} positions, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    return 0


def _my_rows(a: argparse.Namespace) -> List[Dict[str, Any]]:
    k, n = (int(x) for x in a.part.split("/"))
    rows = sorted(read_rows([a.bank]), key=lambda r: r["id"])
    return [r for i, r in enumerate(rows) if i % n == k - 1]


def oracle(a: argparse.Namespace) -> int:

    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 1))))
    rows = _my_rows(a)
    budgets = parse_budgets(a.budgets)
    value = value_side(a.model, a.value)
    with gzip.open(a.out, "wt") as f:
        for label, sims, kk in budgets:
            agent: Any = load_agent(gumbel_spec(a.model, f"{sims}:{kk}", value), device="cpu")
            todo = []
            for r in rows:
                order = sorted(range(len(r["legal"])), key=lambda i: -r["logits"][i])
                top = [r["legal"][i] for i in order[:kk]]
                if r["target"] in top or len(top) < 2:
                    continue
                todo.append((r, top[:-1] + [r["target"]]))
            for lo in range(0, len(todo), a.chunk):
                batch = todo[lo:lo + a.chunk]
                states = [state_from_token(r["pos"]) for r, _ in batch]
                picks: List[List[int]] = [[] for _ in batch]
                for j in range(a.seeds):
                    agent.reseed(1000 + j)
                    got = agent.mcts._gumbel.choose(states, candidates=[c for _, c in batch])
                    for i, c in enumerate(got):
                        picks[i].append(int(c))
                for (r, cands), pk in zip(batch, picks):
                    f.write(json.dumps({"schema": SCHEMA, "id": r["id"], "label": label, "target": r["target"],
                                        "candidates": cands, "choices": pk}, separators=(",", ":")) + "\n")
            print(f"{label}: {len(todo)} positions", file=sys.stderr, flush=True)
    return 0


def playouts(a: argparse.Namespace) -> int:
    # A row with one move to play has nothing to compare (confirm-select's rows the screen cleared).
    rows = [r for r in _my_rows(a) if len(r["pmoves"]) >= 2]
    # The raw network, greedy: the --onnx export when one is named, else the .pt itself.
    logits_fn, feats = load_policy(a.onnx or a.model)

    def act(obs: Any, masks: Any) -> Any:
        return np.asarray(logits_fn(obs, masks)).argmax(axis=1).astype(np.int32)

    k = int(a.part.split("/")[0])
    searcher: Any = None
    if a.continue_with:
        searcher = load_agent(gumbel_spec(a.model, a.continue_with, value_side(a.model, a.value)), device="cpu")
    t0 = time.time()
    # A row's pairs are seeded from its id alone, so a part cut short can be finished: --resume keeps
    # the rows already written and plays only the rest, appending.
    written = {r["id"] for r in read_rows([a.out])} if a.resume and os.path.exists(a.out) else set()
    if written:
        rows = [r for r in rows if r["id"] not in written]
        print(f"resuming: {len(written)} rows already in {a.out}, {len(rows)} to play", file=sys.stderr, flush=True)
    with gzip.open(a.out, "at" if a.resume else "wt") as f:
        for lo in range(0, len(rows), a.chunk):
            batch = rows[lo:lo + a.chunk]
            positions = [(state_from_token(r["pos"]), [int(m) for m in r["pmoves"]]) for r in batch]
            if searcher is not None:
                searcher.reseed(a.seed + 100_003 * k + lo)
            # One seed per position, from its id: a row's pairs do not depend on its part or batch.
            scores = compare(positions, act, a.pairs, [position_seed(str(r["id"]), a.seed) for r in batch],
                             select=searcher.select_actions_batch if searcher is not None else None,
                             features=feats)
            for r, sc in zip(batch, scores):
                f.write(json.dumps({"schema": SCHEMA, "id": r["id"], "pairs": a.pairs,
                                    "continue_with": a.continue_with or "raw",
                                    "scores": {str(m): v for m, v in sc.items()}}, separators=(",", ":")) + "\n")
            print(f"{lo + len(batch)}/{len(rows)} positions, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    return 0


def line_name(st: ts.GameState, key: str) -> str:
    """A line as a reader says it: the card, then its mode."""
    return ": ".join(move_name(st, int(a)) for a in key.split("+"))


def regret_stage(a: argparse.Namespace) -> int:
    """P64 K2 (module docstring, `regret`): the regret rows of --model (and --player) at the bank's late
    positions, appended to --out batch by batch, then the tables."""
    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 1))))
    rows = read_bank(a.bank, "late")
    if a.per_side:
        rows = [r for side in ("US", "USSR") for r in [x for x in rows if x["side"] == side][:a.per_side]]
    logits_fn, feats = load_policy(a.model)

    def act(obs: Any, masks: Any) -> Any:
        return np.asarray(logits_fn(obs, masks)).argmax(axis=1).astype(np.int32)

    choosers: Dict[str, Chooser] = {"raw": greedy_chooser(logits_fn, feats)}
    player: Any = None
    if a.player:
        head, _, rest = a.player.partition(":")
        player = load_agent(f"{head}:{a.model}" + (f":{rest}" if rest else ""), device=a.device)
        choosers["player"] = getattr(player, "select_actions_batch")
    written = ({r["id"] for r in read_rows([a.out])} if a.resume and os.path.exists(a.out) else set())
    todo = [r for r in rows if r["id"] not in written]
    print(f"{len(rows)} positions, {len(todo)} to play", file=sys.stderr, flush=True)
    t0 = time.time()
    with gzip.open(a.out, "at" if a.resume else "wt") as f:
        for lo in range(0, len(todo), a.batch):
            batch = todo[lo:lo + a.batch]
            states = bank_states(batch, seat=feats)
            own = {}
            cands = {}
            for label, choose in choosers.items():
                if label == "player":
                    player.reseed(position_seed(batch[0]["id"], a.seed))
                    # A rollout root's candidates at each step (`root.last_stats`); another searcher has none.
                    root = getattr(player, "root", None)
                    seen = (None if root is None else
                            (lambda root=root: [list(x["candidates"]) for x in root.last_stats]))
                    own[label], cs = own_lines_and_candidates(states, choose, seen)
                    if seen is not None:
                        cands[label] = cs
                else:
                    own[label] = own_lines(states, choose)
            got = position_regrets(states, own, act, a.pairs, a.confirm_pairs,
                                   [position_seed(r["id"], a.seed) for r in batch],
                                   [position_seed(r["id"], a.seed + 1) for r in batch], features=feats, chunk=a.chunk)
            for i, (r, st, g) in enumerate(zip(batch, states, got)):
                f.write(json.dumps({"schema": SCHEMA, "id": r["id"], "game": r["game"], "turn": r["turn"],
                                    "ar": r["ar"], "side": r["side"], "model": os.path.basename(a.model),
                                    "player": a.player or None, "pairs": a.pairs, "confirm_pairs": a.confirm_pairs,
                                    **g, "candidates": {lb: c[i] for lb, c in cands.items()},
                                    "names": {k: line_name(st, k) for k in g["lines"]}},
                                   separators=(",", ":")) + "\n")
            f.flush()
            print(f"{lo + len(batch)}/{len(todo)} positions, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    done = [r for r in read_rows([a.out]) if r["id"] in {x["id"] for x in rows}]
    labels = list(choosers)
    md = format_summary(done, labels, f"Last-turn regret: {os.path.basename(a.model)}"
                        + (f", player {a.player}" if a.player else ""))
    open(a.out + ".md", "w").write(md)
    json.dump({"model": a.model, "player": a.player, "pairs": a.pairs, "confirm_pairs": a.confirm_pairs,
               "summary": {lb: {f"{side or 'both'}/{ar or 'all'}": summarise(done, lb, side, ar=ar)
                                for side in ("US", "USSR", None) for ar in (None, 5, 6, 7)}
                           for lb in labels}}, open(a.out + ".json", "w"), indent=1)
    print(md)
    return 0


EVENT = ActionEncoder.PLAY_MODE_OFFSET
SPACE = ActionEncoder.PLAY_MODE_OFFSET + 1
OPS_MODES = (EVENT + 2, EVENT + 3, EVENT + 4)


def card_relation(card_side: str, mover: str) -> str:
    """Whose event a card is, seen from the side playing it: "own", "opponent" or "neutral"."""
    s = card_side.lower()
    return "neutral" if s == "neutral" else ("own" if s == mover.lower() else "opponent")


def event_moves(r: Dict[str, Any], relation: str) -> List[int]:
    """The moves an event-decision row plays out, the event first: the event (on an opponent's card,
    event-first), then the raw network's most probable alternative (on an opponent's card, its most
    probable Ops-first mode), and on an opponent's card Space as well when it is legal -- the only
    play that keeps the opponent's event from firing. The raw argmax is always among them."""
    lg = dict(zip(r["legal"], r["logits"]))
    alts = [a for a in (OPS_MODES if relation == "opponent" else (SPACE,) + OPS_MODES) if a in lg]
    out = [EVENT, max(alts, key=lambda a: lg[a])]
    if relation == "opponent" and SPACE in lg:
        out.append(SPACE)
    return out


def is_event_decision(r: Dict[str, Any]) -> bool:
    """An action-round play-mode decision whose event is legal beside some other play. Headlines are
    left out: they have no Ops alternative, the choice there is which event to fire."""
    if r["decision_type"] != "SELECT_PLAY_MODE" or r["phase"] != "ACTION_ROUND" or EVENT not in r["legal"]:
        return False
    return any(a in r["legal"] for a in (SPACE,) + OPS_MODES)


def event_select(rows: Iterable[Dict[str, Any]], cards: Dict[int, Dict[str, Any]], cap: int,
                 seed: int) -> List[Dict[str, Any]]:
    """The event-decision bank: every event decision in `rows` grouped by (card, side), at most `cap`
    drawn at random from each, each weighted by its group's population over its sample; each row
    carries its card's `relation` to the mover and the `pmoves` the playouts stage plays."""
    rng = random.Random(seed)
    groups: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    for r in rows:
        if is_event_decision(r):
            groups.setdefault((int(r["card"]), str(r["side"])), []).append(r)
    out: List[Dict[str, Any]] = []
    for card, side in sorted(groups):
        g = sorted(groups[(card, side)], key=lambda r: r["id"])
        pick = rng.sample(g, min(cap, len(g)))
        rel = card_relation(str(cards[card]["side"]), side)
        for r in pick:
            out.append(dict(r, stratum=f"{card}/{side}", relation=rel, weight=round(len(g) / len(pick), 4),
                            pmoves=event_moves(r, rel)))
    return out


def iter_annotated(paths: Sequence[str], keep: Callable[[Dict[str, Any]], bool]) -> Iterator[Dict[str, Any]]:
    """Annotated rows one at a time, those `keep` accepts (the annotated files are too large to hold)."""
    for p in paths:
        with gzip.open(p, "rt") as f:
            for line in f:
                r = json.loads(line)
                if r.get("schema") != SCHEMA:
                    raise ValueError(f"{p}: schema {r.get('schema')} is not {SCHEMA}")
                if keep(r):
                    yield r


def event_verdict(b: Dict[str, Any], scores: Dict[str, List[float]]) -> Dict[str, Any]:
    """One event-decision row's playout verdict, in points of win probability for the mover.

    `gain` is the event's lead over the alternative on all pairs, `gain_se` its paired SE. The best
    move is picked on the even pairs and raw's `regret` measured on the odd ones, so choosing the
    largest of several noisy means does not inflate it; `kind` says whether that regret is a missed
    event, a wrong event, or another departure (on an opponent's card, Space against Ops)."""
    sc = {int(m): v for m, v in scores.items()}
    alt, raw = int(b["pmoves"][1]), int(b["raw"])
    d = [100 * (x - y) for x, y in zip(sc[EVENT], sc[alt])]
    n = len(d)
    gain = sum(d) / n
    se = math.sqrt(sum((x - gain) ** 2 for x in d) / (n - 1) / n) if n > 1 else math.nan
    pick = max(sc, key=lambda m: sum(sc[m][0::2]))
    odd = [100 * (x - y) for x, y in zip(sc[pick][1::2], sc[raw][1::2])] if raw in sc else []
    regret = 0.0 if pick == raw or not odd else sum(odd) / len(odd)
    kind = ("none" if pick == raw else "missed_event" if pick == EVENT else
            "wrong_event" if raw == EVENT else "other")
    return {"gain": gain, "gain_se": se, "regret": regret, "kind": kind, "raw_event": raw == EVENT,
            "pick": pick}


def ar_event_rates(holdings: Sequence[Any]) -> Dict[Tuple[int, str], Tuple[int, int]]:
    """(card, side) -> (holdings spent in an action round, of them evented), from event_play_census
    holdings (only the owner's for a side's card, either side's for a neutral one)."""
    out: Dict[Tuple[int, str], List[int]] = collections.defaultdict(lambda: [0, 0])
    for h in holdings:
        if h.legal and h.outcome in ("event", "ops", "space"):
            k = (int(h.card), "US" if h.side == int(ts.Player.US) else "USSR")
            out[k][0] += 1
            out[k][1] += h.outcome == "event"
    return {k: (v[0], v[1]) for k, v in out.items()}


Verdicts = Sequence[Tuple[Dict[str, Any], Dict[str, Any]]]


def is_subs_decision(r: Dict[str, Any]) -> bool:
    """A US action-round play-mode decision for Nuclear Subs with the event legal."""
    return (r["decision_type"] == "SELECT_PLAY_MODE" and r["phase"] == "ACTION_ROUND" and r["side"] == "US"
            and int(r["card"]) == NUCLEAR_SUBS and EVENT in r["legal"] and len(r["legal"]) > 1)


def subs_select(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Every Subs decision in `rows`, each with `alt`: the raw network's most probable non-event play."""
    out = []
    for r in rows:
        lg = {a: x for a, x in zip(r["legal"], r["logits"]) if a != EVENT}
        out.append(dict(r, alt=max(lg, key=lambda a: lg[a])))
    return sorted(out, key=lambda r: r["id"])


def subs_stage(a: argparse.Namespace) -> int:
    rows = _my_rows(a)
    agent = OnnxAgent(a.onnx or (os.path.splitext(a.model)[0] + ".onnx"))

    def act(obs: Any, masks: Any) -> Any:
        return agent.act_batch(obs, masks, 0.0, True)

    k = int(a.part.split("/")[0])
    t0 = time.time()
    with gzip.open(a.out, "wt") as f:
        for lo in range(0, len(rows), a.chunk):
            batch = rows[lo:lo + a.chunk]
            res = subs_branches([state_from_token(r["pos"]) for r in batch], [int(r["alt"]) for r in batch],
                                act, a.pairs, a.seed + 100_003 * k + lo, features=agent.obs_features)
            for r, x in zip(batch, res):
                f.write(json.dumps({"schema": SCHEMA, "id": r["id"], "pairs": a.pairs, "alt": r["alt"],
                                    "branches": x}, separators=(",", ":")) + "\n")
            print(f"{lo + len(batch)}/{len(rows)} positions, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    return 0


def subs_analysis(bank: Sequence[Dict[str, Any]], rows: Sequence[Dict[str, Any]],
                  per_game: float) -> Tuple[str, Dict[str, Any]]:
    """The Subs tables: coups after the event, each branch against `alt`, and a split-sample best
    branch (chosen on even pairs, measured on odd), overall and by DEFCON."""
    by_id = {r["id"]: r for r in bank}
    pos: List[Dict[str, Any]] = []
    for x in rows:
        b = by_id[x["id"]]
        st = state_from_token(b["pos"])
        br = x["branches"]
        alt = np.asarray(br["alt"]["score"])
        d = {k: np.asarray(br[k]["score"]) - alt for k in BRANCHES if k != "alt"}
        ev, od = slice(0, None, 2), slice(1, None, 2)
        pick = max(BRANCHES, key=lambda k: float(np.mean(np.asarray(br[k]["score"])[ev])))
        pos.append({"id": x["id"], "turn": b["turn"], "ar": b["ar"], "defcon": int(st.defcon),
                    "raw_event": b["raw"] == EVENT, "alt": b["alt"],
                    "lead": {k: (100 * float(v.mean()), 100 * float(v.std(ddof=1) / math.sqrt(len(v))))
                             for k, v in d.items()},
                    "pick": pick,
                    "regret": 100 * float(np.mean(np.asarray(br[pick]["score"])[od] - alt[od])),
                    "counts": {k: {c: float(np.mean(br[k][c])) for c in COUNTS} for k in BRANCHES},
                    "any_forced": float(np.mean(np.asarray(br["next"]["forced"]) > 0))})

    def mse(v: Sequence[float]) -> Tuple[float, float]:
        a_ = np.asarray(v, dtype=float)
        return (float(a_.mean()), float(a_.std(ddof=1) / math.sqrt(len(a_)))) if len(a_) > 1 else (float(a_.mean()), math.nan)

    groups = [("all", pos), ("DEFCON 2", [p for p in pos if p["defcon"] == 2]),
              ("DEFCON 3+", [p for p in pos if p["defcon"] > 2]),
              ("DEFCON 2, AR 1-3", [p for p in pos if p["defcon"] == 2 and p["ar"] <= 3]),
              ("DEFCON 2, AR 4+", [p for p in pos if p["defcon"] == 2 and p["ar"] > 3])]
    num: Dict[str, Any] = {"per_game": per_game, "positions": pos, "groups": {}}
    md = [f"# Nuclear Subs and its follow-up: {len(pos)} US positions", "",
          "US action-round play-mode decisions for Nuclear Subs (event legal) from the raw network's "
          "self-play, each played out in paired branches by the raw network: `alt` its own choice "
          "there; `event` Subs for its event, the model playing on; `next` the event, then a "
          "battleground coup at the US's first later play-mode decision of the turn where one is "
          "possible (card the model's, target its most probable battleground); `all` the same at every "
          "such decision left in the turn. Leads are points of win probability for the US over `alt`, "
          "the SE across positions. **Best branch**: chosen on the even pairs, measured against `alt` "
          "on the odd ones. Coups are the US's, for the rest of the turn, per pair; `alt`'s include a "
          "coup it makes itself.", "",
          "## Leads over the raw network's play", "",
          "| group | n | a game | raw events | event | event + next | event + all | best branch (split) | loss a game |",
          "|:---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, g in groups:
        if not g:
            continue
        row = {k: mse([p["lead"][k][0] for p in g]) for k in ("event", "next", "all")}
        rg = mse([p["regret"] for p in g])
        n_g = len(g) * per_game
        num["groups"][name] = {"n": len(g), "per_game": n_g, "lead": row, "regret": rg}
        md.append(f"| {name} | {len(g)} | {n_g:.2f} | {sum(p['raw_event'] for p in g) / len(g):.0%} | "
                  + " | ".join(f"{row[k][0]:+.2f} ± {row[k][1]:.2f}" for k in ("event", "next", "all"))
                  + f" | {rg[0]:+.2f} ± {rg[1]:.2f} | {rg[0] * n_g:+.2f} ± {rg[1] * n_g:.2f} |")
    md += ["", "## The US's coups for the rest of the turn, per pair", "",
           "| group | branch | coups | in battlegrounds | battleground at DEFCON 2 under Subs | scripted |",
           "|:---|:---|---:|---:|---:|---:|"]
    for name, g in groups:
        if not g:
            continue
        for k in BRANCHES:
            c = {cc: float(np.mean([p["counts"][k][cc] for p in g])) for cc in COUNTS}
            num["groups"][name].setdefault("counts", {})[k] = c
            md.append(f"| {name} | {k} | {c['coups']:.2f} | {c['bg_coups']:.2f} | {c['bg_coups_d2_subs']:.2f} | "
                      f"{c['forced']:.2f} |")
    md += ["", "Share of pairs where the scripted coup found a battleground (the `next` branch): "
           f"{np.mean([p['any_forced'] for p in pos]):.0%}.", "",
           "## Every position", "",
           "| turn | AR | DEFCON | raw | event | event + next | event + all | best (even pairs) |",
           "|---:|---:|---:|---:|---:|---:|---:|:---|"]
    for p in sorted(pos, key=lambda p: (p["defcon"], p["turn"], p["ar"])):
        md.append(f"| {p['turn']} | {p['ar']} | {p['defcon']} | {'event' if p['raw_event'] else p['alt']} | "
                  + " | ".join(f"{p['lead'][k][0]:+.1f} ± {p['lead'][k][1]:.1f}" for k in ("event", "next", "all"))
                  + f" | {p['pick']} |")
    return "\n".join(md), num


CHINA = ts.FLAT_CARD + card_id("The China Card") - 1   # the flat SELECT_CARD action of the China Card


def is_china_decision(r: Dict[str, Any]) -> bool:
    """An action-round card choice with the China Card playable beside some other card."""
    return (r["decision_type"] == "SELECT_CARD" and r["phase"] == "ACTION_ROUND" and CHINA in r["legal"]
            and any(a < 110 and a != CHINA for a in r["legal"]))


def china_stratum(r: Dict[str, Any]) -> str:
    """side / action round / cards in hand (the China Card included) / whether raw plays it."""
    ar = int(r["ar"])
    hand = sum(1 for a in r["legal"] if a < 110)
    return "/".join([str(r["side"]), "AR1" if ar <= 1 else "AR2-3" if ar <= 3 else "AR4-5" if ar <= 5 else "AR6+",
                     "2 cards" if hand <= 2 else "3-4 cards" if hand <= 4 else "5+ cards",
                     "raw China" if int(r["raw"]) == CHINA else "raw other"])


def china_select(rows: Iterable[Dict[str, Any]], cap: int, seed: int) -> List[Dict[str, Any]]:
    """The China Card bank: China Card decisions grouped by `china_stratum`, at most `cap` drawn at
    random from each, each weighted by its group's population over its sample. `pmoves` is the
    alternative -- raw's choice, or where raw plays the China Card its most probable other play --
    and the China Card."""
    rng = random.Random(seed)
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        if is_china_decision(r):
            groups.setdefault(china_stratum(r), []).append(r)
    out: List[Dict[str, Any]] = []
    for k in sorted(groups):
        g = sorted(groups[k], key=lambda r: r["id"])
        pick = rng.sample(g, min(cap, len(g)))
        for r in pick:
            lg = {a: x for a, x in zip(r["legal"], r["logits"]) if a != CHINA}
            alt = int(r["raw"]) if int(r["raw"]) != CHINA else max(lg, key=lambda a: lg[a])
            out.append(dict(r, stratum=k, alt=alt, weight=round(len(g) / len(pick), 4), pmoves=[alt, CHINA]))
    return out


def china_verdict(b: Dict[str, Any], scores: Dict[str, List[float]]) -> Dict[str, Any]:
    """The China Card's lead over the alternative (points, all pairs, with its paired SE), and raw's
    regret: the better of the two picked on the even pairs, its lead over raw's move on the odd."""
    sc = {int(m): v for m, v in scores.items()}
    alt, raw = int(b["alt"]), int(b["raw"])
    d = [100 * (x - y) for x, y in zip(sc[CHINA], sc[alt])]
    n = len(d)
    gain = sum(d) / n
    se = math.sqrt(sum((x - gain) ** 2 for x in d) / (n - 1) / n) if n > 1 else math.nan
    pick = CHINA if sum(sc[CHINA][0::2]) > sum(sc[alt][0::2]) else alt
    odd = [100 * (x - y) for x, y in zip(sc[pick][1::2], sc[raw][1::2])]
    regret = 0.0 if pick == raw else sum(odd) / len(odd)
    return {"gain": gain, "gain_se": se, "regret": regret, "raw_china": raw == CHINA, "pick_china": pick == CHINA,
            "kind": "none" if pick == raw else ("too passive" if pick == CHINA else "too eager")}


def china_analysis(bank_rows: Sequence[Dict[str, Any]], runs: Sequence[Tuple[str, Sequence[Dict[str, Any]]]],
                   per_game: float) -> Tuple[str, Dict[str, Any]]:
    """Per group and per continuation: how often raw plays the China Card, the China Card's lead over
    the alternative, and raw's split-sample regret a game, split into too passive (the China Card
    was better and raw played another card) and too eager (the reverse)."""
    out: List[str] = [f"# China Card bank: {len(bank_rows)} positions", "",
                      "Points of win probability for the mover. *China lead* is the China Card over the "
                      "alternative (raw's card, or where raw plays the China Card its most probable other card), "
                      "averaged over the population; *loss a game* is raw's split-sample regret, as too passive "
                      "(the China Card was better) and too eager (the alternative was).", ""]
    num: Dict[str, Any] = {}
    groupings: List[Tuple[str, Callable[[Dict[str, Any]], str]]] = [
        ("all", lambda b: "all"), ("side", lambda b: str(b["side"])),
        ("action round", lambda b: b["stratum"].split("/")[1]),
        ("cards in hand", lambda b: b["stratum"].split("/")[2]),
        ("era", lambda b: era(int(b["turn"]))),
        ("raw's choice", lambda b: b["stratum"].split("/")[3]),
        ("side x action round", lambda b: "/".join(b["stratum"].split("/")[:2])),
    ]
    for label, sc in runs:
        pl = {p["id"]: p["scores"] for p in sc}
        rs: Verdicts = [(b, china_verdict(b, pl[b["id"]])) for b in bank_rows if b["id"] in pl]
        out += [f"## Continuation: {label} ({len(rs)} positions)", ""]
        for title, key in groupings:
            groups: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = collections.defaultdict(list)
            for b, v in rs:
                groups[key(b)].append((b, v))
            out += [f"### By {title}", "",
                    "| group | n | a game | raw plays China | best is China | China lead (pts) | loss a game (pts) | too passive | too eager |",
                    "|:---|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for k in sorted(groups):
                g = groups[k]
                pop = sum(b["weight"] for b, _ in g)
                share = lambda f, g=g, pop=pop: sum(b["weight"] * f(v) for b, v in g) / pop
                gain, gse = _wmean_se(g, lambda v: v["gain"])
                rg, rse = _wmean_se(g, lambda v: v["regret"])
                games = pop * per_game
                passive = share(lambda v: v["regret"] * (v["kind"] == "too passive")) * games
                eager = share(lambda v: v["regret"] * (v["kind"] == "too eager")) * games
                out.append(f"| {k} | {len(g)} | {games:.1f} | {100 * share(lambda v: v['raw_china']):.1f}% | "
                           f"{100 * share(lambda v: v['pick_china']):.1f}% | {gain:+.2f} ± {gse:.2f} | "
                           f"{rg * games:+.2f} ± {rse * games:.2f} | {passive:+.2f} | {eager:+.2f} |")
                num[f"{label}|{title}|{k}"] = {"n": len(g), "per_game": games, "gain": gain, "gain_se": gse,
                                                 "loss": rg * games, "loss_se": rse * games,
                                                 "passive": passive, "eager": eager}
            out.append("")
    return "\n".join(out), num


def _wmean_se(rs: Verdicts, f: Callable[[Dict[str, Any]], float]) -> Tuple[float, float]:
    """Weighted mean over positions and its SE between positions (each one's playout noise is in it)."""
    w = [b["weight"] for b, _ in rs]
    x = [float(f(v)) for _, v in rs]
    tw = sum(w)
    mu = sum(wi * xi for wi, xi in zip(w, x)) / tw
    if len(x) < 2:
        return mu, math.nan
    var = sum((wi / tw) ** 2 * (xi - mu) ** 2 for wi, xi in zip(w, x)) * len(x) / (len(x) - 1)
    return mu, math.sqrt(var)


def event_summary(rs: Verdicts, per_game: float) -> Dict[str, float]:
    """A group's figures; `per_game` turns a row's weight into decisions a game."""
    pop = sum(b["weight"] for b, _ in rs)

    def share(f: Callable[[Dict[str, Any]], float]) -> float:
        return sum(b["weight"] * f(v) for b, v in rs) / pop

    g, gse = _wmean_se(rs, lambda v: v["gain"])
    rg, rse = _wmean_se(rs, lambda v: v["regret"])
    games = pop * per_game
    return {"n": len(rs), "per_game": games, "raw_event": share(lambda v: v["raw_event"]),
            "best_event": share(lambda v: v["pick"] == EVENT), "gain": g, "gain_se": gse,
            "regret": rg, "regret_se": rse, "loss": rg * games, "loss_se": rse * games,
            **{k: share(lambda v, k=k: v["regret"] * (v["kind"] == k)) * games
               for k in ("missed_event", "wrong_event", "other")}}


def event_analysis(bank_rows: Sequence[Dict[str, Any]], pl_rows: Sequence[Dict[str, Any]],
                   cards: Dict[int, Dict[str, Any]], per_game: float,
                   human: Optional[Dict[Tuple[int, str], Tuple[int, int]]] = None,
                   bot: Optional[Dict[Tuple[int, str], Tuple[int, int]]] = None) -> Tuple[str, Dict[str, Any]]:
    """The event-decision tables. `per_game` = annotate's --sample over its game count."""
    pl = {r["id"]: r["scores"] for r in pl_rows}
    rows = [(b, event_verdict(b, pl[b["id"]])) for b in bank_rows if b["id"] in pl]
    out = [f"# Event decisions: {len(rows)} positions", "",
           "Action-round play-mode decisions where the event is legal beside another play, from the raw network's "
           "self-play: up to a fixed number per (card, side), reweighted to how often each comes up. At each, the "
           "event and the raw network's most probable alternative (on an opponent's card: event-first against its "
           "most probable Ops-first mode, and Space) are played out in pairs by the raw network. Points are win "
           "probability for the side deciding. **Event lead**: the event over the alternative, all pairs. "
           "**Regret**: the best move's lead over raw's, the best picked on the even pairs and measured on the odd "
           "ones. **Loss a game**: regret times how often the decision comes up, split into missed events, wrong "
           "events and other departures. The playouts are the raw network's continuation, a lower bound on a move "
           "whose payoff needs a follow-up it does not find.", ""]

    def table(head: Sequence[str], body: Sequence[Sequence[Any]]) -> None:
        out.append("| " + " | ".join(head) + " |")
        out.append("|" + "|".join([":---"] + ["---:"] * (len(head) - 1)) + "|")
        out.extend("| " + " | ".join(str(x) for x in r) + " |" for r in body)
        out.append("")

    def fmt(s: Dict[str, float]) -> List[str]:
        return [str(s["n"]), f"{s['per_game']:.2f}", f"{100 * s['raw_event']:.0f}%", f"{100 * s['best_event']:.0f}%",
                f"{s['gain']:+.2f} ± {s['gain_se']:.2f}", f"{s['regret']:+.2f} ± {s['regret_se']:.2f}",
                f"{s['loss']:+.2f} ± {s['loss_se']:.2f}", f"{s['missed_event']:+.2f}", f"{s['wrong_event']:+.2f}",
                f"{s['other']:+.2f}"]

    def grouped(key: Callable[[Dict[str, Any]], Any]) -> Dict[Any, List[Tuple[Dict[str, Any], Dict[str, Any]]]]:
        g: Dict[Any, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = collections.defaultdict(list)
        for b, v in rows:
            g[key(b)].append((b, v))
        return dict(sorted(g.items()))

    head = ["n", "a game", "raw events", "best is event", "event lead (pts)", "regret (pts)", "loss a game (pts)",
            "missed event", "wrong event", "other"]
    tot = event_summary(rows, per_game)
    num: Dict[str, Any] = {"positions": len(rows), "all": tot}
    out += [f"Over all of them: {tot['per_game']:.1f} such decisions a game; raw events {100 * tot['raw_event']:.0f}% "
            f"of them, the playouts' best is the event in {100 * tot['best_event']:.0f}%. Raw's loss: "
            f"**{tot['loss']:+.1f} ± {tot['loss_se']:.1f} points a game** (missed events {tot['missed_event']:+.1f}, "
            f"wrong events {tot['wrong_event']:+.1f}, other {tot['other']:+.1f}).", ""]
    for title, key in (("By side and whose event the card is", lambda b: f"{b['side']} / {b['relation']}"),
                       ("By whose event and era", lambda b: f"{b['relation']} / {era(int(b['turn']))}")):
        g = grouped(key)
        num[title] = {k: event_summary(v, per_game) for k, v in g.items()}
        out += [f"## {title}", ""]
        table(["group"] + head, [[k] + fmt(num[title][k]) for k in g])

    by_card = grouped(lambda b: (int(b["card"]), str(b["side"])))
    per_card = {k: event_summary(v, per_game) for k, v in by_card.items()}
    num["by_card"] = {f"{cards[c]['name']}/{s}": x for (c, s), x in per_card.items()}

    def rate(src: Optional[Dict[Tuple[int, str], Tuple[int, int]]], k: Tuple[int, str]) -> str:
        if src is None or src.get(k, (0, 0))[0] == 0:
            return "—"
        n, e = src[k]
        return f"{100 * e / n:.0f}% ({n:,})"

    card_head = ["card", "side", "whose", "n", "a game", "raw events", "bot AR event rate", "human AR event rate",
                 "event lead (pts)", "regret (pts)", "loss a game (pts)", "missed", "wrong", "other"]

    def card_row(k: Tuple[int, str]) -> List[str]:
        f = fmt(per_card[k])
        return [str(cards[k[0]]["name"]), k[1], card_relation(str(cards[k[0]]["side"]), k[1]), f[0], f[1], f[2],
                rate(bot, k), rate(human, k)] + f[4:]

    out += ["## Cards by raw's loss a game", "",
            "The AR event rates are per holding spent in an action round (evented / evented + Ops + Space) from "
            "tools/scripts/event_play_census.py: the same model's greedy self-play, and the human corpus. Neither "
            "counts an opponent's card, whose event fires unless it goes to Space.", ""]
    table(card_head, [card_row(k) for k in sorted(per_card, key=lambda k: -per_card[k]["loss"])[:30]])
    for title, key in (("missed events", "missed_event"), ("wrong events", "wrong_event")):
        out += [f"## Largest {title} (loss a game)", ""]
        table(card_head, [card_row(k) for k in sorted(per_card, key=lambda k: -per_card[k][key])[:15]
                          if per_card[k][key] > 0])
    clear = []
    for k, rs in by_card.items():
        better = [v for _, v in rs if v["gain"] > 2 * v["gain_se"]]
        worse = [v for _, v in rs if v["gain"] < -2 * v["gain_se"]]
        miss = sum(not v["raw_event"] for v in better)
        wrong = sum(v["raw_event"] for v in worse)
        if miss + wrong:
            clear.append((k, len(rs), len(better), miss, len(worse), wrong))
    clear.sort(key=lambda t: (-(t[3] + t[5]), t[0]))
    out += ["## Positions where the playouts are clear (event lead beyond 2 SE either way)", "",
            "Unweighted counts of bank positions, cards with at least one clear raw error.", ""]
    table(["card", "side", "n", "event clearly better", "raw did not event", "event clearly worse", "raw evented"],
          [[cards[k[0]]["name"], k[1], n, b, m, w, wr] for k, n, b, m, w, wr in clear[:30]])
    out += ["## Every card", ""]
    table(card_head, [card_row(k) for k in sorted(per_card, key=lambda k: (str(cards[k[0]]["name"]), k[1]))])
    return "\n".join(out), num


def _paired(a: Sequence[Optional[float]], b: Sequence[Optional[float]], idx: Sequence[int]) -> Tuple[float, float, int]:
    """Mean and SE of a - b over the worlds in `idx` where both are defined."""
    d = [a[i] - b[i] for i in idx if a[i] is not None and b[i] is not None]   # type: ignore[operator]
    if not d:
        return math.nan, math.nan, 0
    mu = sum(d) / len(d)
    se = math.sqrt(sum((x - mu) ** 2 for x in d) / (len(d) - 1) / len(d)) if len(d) > 1 else math.nan
    return mu, se, len(d)


def _mean(v: Sequence[Optional[float]], idx: Sequence[int]) -> float:
    xs = [v[i] for i in idx if v[i] is not None]
    return sum(xs) / len(xs) if xs else -math.inf     # type: ignore[arg-type]


def solve(bank: Dict[str, Any], ref: Dict[str, Any]) -> Dict[str, Any]:
    """One position's verdict from its equal-budget move values.

    The best move is chosen on the even worlds and every move's regret measured on the odd ones,
    so choosing the best of several noisy values does not inflate the regret (the winner's curse);
    `best` and its `lead` over the runner-up (paired, all worlds) say how sure the verdict is."""
    vals = {int(m): v for m, v in ref["values"].items()}
    nw = len(next(iter(vals.values())))
    even, odd, every = list(range(0, nw, 2)), list(range(1, nw, 2)), list(range(nw))
    pick = max(vals, key=lambda m: _mean(vals[m], even))
    best = max(vals, key=lambda m: _mean(vals[m], every))
    others = [m for m in vals if m != best]
    lead, lead_se = (math.inf, 0.0) if not others else min(
        (_paired(vals[best], vals[m], every)[:2] for m in others), key=lambda t: t[0])
    regret: Dict[str, Tuple[float, float]] = {}
    who = {"raw": bank["raw"], **{lb: m["choice"] for lb, m in bank["methods"].items()},
           "ref": ref["reference"]["action"]}
    for lb, mv in who.items():
        mu, se, _ = _paired(vals[pick], vals[mv], odd) if mv in vals else (math.nan, math.nan, 0)
        regret[lb] = (0.0 if mv == pick else mu, 0.0 if mv == pick else se)
    rank = raw_rank(bank["logits"], bank["legal"], best)
    sure = lead_se > 0 and lead >= 2 * lead_se if others else True
    agree = ref["reference"]["action"] == best
    conf = "high" if (sure and agree and ref["reference"]["agreement"] >= 2 / 3) else \
        ("medium" if (sure or agree) else "low")
    crit = {int(m): _mean(v, every) for m, v in ref["critic"].items()}
    return {"best": best, "pick": pick, "lead": lead, "lead_se": lead_se, "confidence": conf,
            "rank": rank, "regret": regret, "who": who,
            "critic_best": max(crit, key=lambda m: crit[m]) if crit else None,
            "p_best": float(softmax(bank["logits"])[bank["legal"].index(best)])}


def _wq(xs: Sequence[float], ws: Sequence[float], q: float) -> float:
    pairs = sorted(zip(xs, ws))
    tot = sum(ws)
    acc = 0.0
    for x, w in pairs:
        acc += w
        if acc >= q * tot:
            return x
    return pairs[-1][0] if pairs else math.nan


@dataclass(frozen=True)
class _Comparison:
    """One raw-play decision where playouts compare a move against the raw move (`analysis`)."""
    bank: Dict[str, Any]
    verdict: Dict[str, Any]
    weight: float                  #: population weight
    playout: Tuple[float, float]   #: playout lead and its SE
    search_lead: float             #: search-valued lead


def analysis(bank_rows: Sequence[Dict[str, Any]], ref_rows: Sequence[Dict[str, Any]],
             oracle_rows: Sequence[Dict[str, Any]] = (), playout_rows: Sequence[Dict[str, Any]] = (),
             cards: Optional[Dict[int, str]] = None,
             decisions_per_game: Optional[float] = None,
             playout_incl: Optional[Dict[str, float]] = None) -> Tuple[str, Dict[str, Any]]:
    """The report (Markdown) and its numbers."""
    refs = {r["id"]: r for r in ref_rows}
    rows = [(b, refs[b["id"]], solve(b, refs[b["id"]])) for b in bank_rows if b["id"] in refs]
    methods = ["raw"] + list(bank_rows[0]["methods"]) if bank_rows else ["raw"]
    cards = cards or {}
    out: List[str] = []
    num: Dict[str, Any] = {"positions": len(rows)}
    W = sum(b["weight"] for b, _, _ in rows)

    def pct(x: float) -> str:
        return f"{100 * x:.1f}%"

    def table(head: Sequence[str], body: Sequence[Sequence[Any]]) -> None:
        out.append("| " + " | ".join(head) + " |")
        out.append("|" + "|".join(":---" if i == 0 else "---:" for i in range(len(head))) + "|")
        for line in body:
            out.append("| " + " | ".join(str(x) for x in line) + " |")
        out.append("")

    conf = collections.Counter(v["confidence"] for _, _, v in rows)
    out += [f"# Search disagreement bank: {len(rows)} positions", "",
            "Population-weighted (each bank row stands for `weight` raw-play decisions). Values and regret "
            "are in the value head's units, the mover's [-1, 1]: 0.02 is one point of win probability.", "",
            f"Confidence of the reference: high {conf['high']}, medium {conf['medium']}, low {conf['low']}.", ""]
    hi = [(b, r, v) for b, r, v in rows if v["confidence"] == "high"]

    # 1. Recall of the reference move by the raw policy's top k.
    out += ["## Reference-best recall by raw top-k (high-confidence positions)", ""]
    ks = [1, 2, 4, 8, 16]
    body = []
    for sub, name in ((hi, "all"), ([x for x in hi if x[2]["best"] != x[0]["raw"]], "raw wrong")):
        w = sum(b["weight"] for b, _, _ in sub) or 1.0
        rw = sum(b["weight"] * max(0.0, v["regret"]["raw"][0]) for b, _, v in sub) or 1.0
        line = [name, len(sub)] + [pct(sum(b["weight"] for b, _, v in sub if v["rank"] <= k) / w) for k in ks]
        line += [pct(sum(b["weight"] * max(0.0, v["regret"]["raw"][0]) for b, _, v in sub if v["rank"] > 4) / rw),
                 pct(sum(b["weight"] * max(0.0, v["regret"]["raw"][0]) for b, _, v in sub if v["rank"] > 8) / rw)]
        body.append(line)
        num[f"recall_{name}"] = {k: sum(b["weight"] for b, _, v in sub if v["rank"] <= k) / w for k in ks}
    table(["positions", "n"] + [f"top-{k}" for k in ks] + ["raw regret outside top-4", "outside top-8"], body)

    # 2. Agreement and regret per method.
    out += ["## Each method against the reference", ""]
    body = []
    for m in methods:
        sel = [(b, v) for b, _, v in rows if not math.isnan(v["regret"][m][0])]
        w = sum(b["weight"] for b, _ in sel) or 1.0
        agree_ref = sum(b["weight"] for b, v in sel if v["who"][m] == v["best"]) / w
        agree_raw = sum(b["weight"] for b, v in sel if v["who"][m] == b["raw"]) / w
        mean_reg = sum(b["weight"] * v["regret"][m][0] for b, v in sel) / w
        regs = [v["regret"][m][0] for _, v in sel]
        ws = [b["weight"] for b, _ in sel]
        body.append([m, pct(agree_ref), pct(agree_raw), f"{mean_reg:.4f}"] +
                    [f"{_wq(regs, ws, q):.4f}" for q in (0.5, 0.9, 0.95, 0.99)])
        num[f"mean_regret_{m}"] = mean_reg
    table(["method", "= reference", "= raw", "mean regret", "median", "p90", "p95", "p99"], body)

    if decisions_per_game:
        per_game = {m: num[f"mean_regret_{m}"] * decisions_per_game / 2 for m in methods}
        num["regret_per_game_points"] = per_game
        out += ["**Calibration.** Over the decisions a raw game makes "
                f"({decisions_per_game:.0f} with two or more legal moves), the measured regret adds up to "
                + ", ".join(f"{m} {100 * per_game[m]:.1f}" for m in methods)
                + " points of win probability a game. A tournament measured Gumbel k=8 @256 at about +9 "
                "points over the raw network; a total far from that says the regret measures search's opinion "
                "of itself more than strength.", ""]

    # 3. Concentration: the share of raw regret held by the worst positions.
    sel = sorted(((max(0.0, v["regret"]["raw"][0]), b["weight"]) for b, _, v in rows), reverse=True)
    tot_r = sum(r * w for r, w in sel) or 1.0
    tot_w = sum(w for _, w in sel) or 1.0
    out += ["## Concentration of raw regret (positive part)", ""]
    body = []
    acc_r = acc_w = 0.0
    marks = [0.001, 0.01, 0.05, 0.1, 0.2, 0.5]
    mi = 0
    for r, w in sel:
        acc_r += r * w
        acc_w += w
        while mi < len(marks) and acc_w / tot_w >= marks[mi]:
            body.append([pct(marks[mi]), pct(acc_r / tot_r)])
            num[f"regret_share_top_{marks[mi]}"] = acc_r / tot_r
            mi += 1
    table(["worst share of decisions", "share of raw regret"], body)

    # 4. Breakdowns of raw regret.
    def breakdown(title: str, key: Any) -> None:
        g: Dict[Any, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
        for b, _, v in rows:
            g.setdefault(key(b, v), []).append((b, v))
        body = []
        for k_, sub in sorted(g.items(), key=lambda kv: str(kv[0])):
            w = sum(b["weight"] for b, _ in sub) or 1.0
            share = sum(b["weight"] for b, _ in sub) / W if W else 0.0
            body.append([k_, len(sub), pct(share)] +
                        [f"{sum(b['weight'] * v['regret'][m][0] for b, v in sub) / w:.4f}" for m in methods] +
                        [pct(sum(b["weight"] for b, v in sub if v["best"] != b["raw"]) / w)])
        out.extend([f"## Raw regret by {title}", ""])
        table([title, "n", "of decisions"] + [f"regret {m}" for m in methods] + ["raw ≠ best"], body)

    breakdown("turn", lambda b, v: int(b["turn"]))
    breakdown("action round", lambda b, v: int(b["ar"]))
    breakdown("decision", lambda b, v: decision_group(b))
    breakdown("raw rank of the best move", lambda b, v: min(v["rank"], 9) if v["rank"] < 9 else "9+")
    breakdown("confidence", lambda b, v: v["confidence"])
    breakdown("agreement", lambda b, v: b.get("stratum", "/").split("/")[0])
    breakdown("card", lambda b, v: cards.get(int(b["card"]), "-") if b["card"] else "-")

    # 5. Decomposition of raw's errors.
    out += ["## Why raw is wrong (high-confidence positions where raw is not the best)", ""]
    err = [(b, v) for b, _, v in hi if v["best"] != b["raw"]]
    w = sum(b["weight"] for b, _ in err) or 1.0
    rw = sum(b["weight"] * max(0.0, v["regret"]["raw"][0]) for b, v in err) or 1.0
    body = []
    for m in (methods[1:] if err else []):
        inside = [(b, v) for b, v in err if v["best"] in b["methods"][m]["candidates"]]
        wi = sum(b["weight"] for b, _ in inside) or 1.0
        body.append([m, pct(1 - sum(b["weight"] for b, _ in inside) / w),
                     pct(1 - sum(b["weight"] * max(0.0, v["regret"]["raw"][0]) for b, v in inside) / rw),
                     pct(sum(b["weight"] for b, v in inside if b["methods"][m]["choice"] == v["best"]) / wi),
                     pct(sum(b["weight"] for b, v in inside if v["critic_best"] == v["best"]) / wi)])
    table(["searcher", "best outside its candidates (errors)", "(regret)", "picks best when inside",
           "bare critic ranks best first when inside"], body)

    if oracle_rows:
        out += ["## Oracle candidates: the best move forced into the candidate set", ""]
        body = []
        for lb in sorted({o["label"] for o in oracle_rows}):
            sub = [o for o in oracle_rows if o["label"] == lb]
            hits = sum(c == o["target"] for o in sub for c in o["choices"])
            runs = sum(len(o["choices"]) for o in sub) or 1
            body.append([lb, len(sub), pct(hits / runs)])
            num[f"oracle_{lb}"] = hits / runs
        table(["searcher", "positions", "picks the forced best move"], body)

    if playout_rows:
        # Each playout row stands for weight / inclusion raw-play decisions: the bank's weight, over
        # the chance the playout sample took the row (playout input's `pl_incl`, 1 if not given).
        out += ["## Playout check: outcomes, independent of the value head", ""]
        pl = {p["id"]: p for p in playout_rows}
        incl = playout_incl or {}

        def diff(p: Dict[str, Any], x: int, y: int) -> Optional[Tuple[float, float]]:
            if x == y:
                return 0.0, 0.0
            if str(x) not in p["scores"] or str(y) not in p["scores"]:
                return None
            d = [u - w for u, w in zip(p["scores"][str(x)], p["scores"][str(y)])]
            mu = sum(d) / len(d)
            return mu, math.sqrt(sum((t - mu) ** 2 for t in d) / max(1, len(d) - 1) / len(d))

        vs_best: List[_Comparison] = []
        vs_g256: List[_Comparison] = []
        for b, _, v in rows:
            p = pl.get(b["id"])
            if p is None:
                continue
            w = b["weight"] / incl.get(b["id"], 1.0)
            db = diff(p, v["best"], b["raw"])
            if db is not None:
                vs_best.append(_Comparison(b, v, w, db, v["regret"]["raw"][0]))
            if "g256" in b["methods"]:
                dg = diff(p, b["methods"]["g256"]["choice"], b["raw"])
                if dg is not None:
                    vs_g256.append(_Comparison(b, v, w, dg, v["regret"]["raw"][0] - v["regret"]["g256"][0]))
        for name, sel in (("the reference best", vs_best), ("Gumbel k=8 @256's move", vs_g256)):
            sw = sum(g.weight for g in sel) or 1.0
            pl_gain = sum(g.weight * g.playout[0] for g in sel) / sw
            se = math.sqrt(sum((g.weight * g.playout[1]) ** 2 for g in sel)) / sw
            sv_gain = sum(g.weight * g.search_lead for g in sel) / sw / 2
            line = (f"**{name} over the raw move**, per raw-play decision: playouts {100 * pl_gain:+.3f} "
                    f"± {100 * se:.3f} points of win probability; search-valued {100 * sv_gain:+.3f}.")
            if decisions_per_game:
                line += (f" Per game ({decisions_per_game:.0f} decisions): playouts "
                         f"{100 * pl_gain * decisions_per_game:+.1f} ± {100 * se * decisions_per_game:.1f}, "
                         f"search-valued {100 * sv_gain * decisions_per_game:+.1f}.")
                num[f"playout_gain_per_game[{name}]"] = pl_gain * decisions_per_game
                num[f"playout_gain_per_game_se[{name}]"] = se * decisions_per_game
                num[f"search_gain_per_game[{name}]"] = sv_gain * decisions_per_game
            out += [line, ""]
        body = []
        for lo, hi_, lab in ((-9.0, 0.01, "< 1 point"), (0.01, 0.04, "1-2 points"),
                             (0.04, 0.1, "2-5 points"), (0.1, 9.0, "5+ points")):
            bucket = [g for g in vs_best if g.verdict["best"] != g.bank["raw"] and lo <= g.search_lead < hi_]
            if not bucket:
                continue
            m = sum(g.playout[0] for g in bucket) / len(bucket)
            se = math.sqrt(sum(g.playout[1] ** 2 for g in bucket)) / len(bucket)
            body.append([lab, len(bucket), f"{100 * sum(g.search_lead for g in bucket) / len(bucket) / 2:+.2f}",
                         f"{100 * m:+.2f} ± {100 * se:.2f}", pct(sum(g.playout[0] > 0 for g in bucket) / len(bucket))])
        out += ["Where the reference best differs from raw, by the search-valued regret (unweighted):", ""]
        table(["search-valued regret", "positions", "search says (points)", "playouts say (points)",
               "playouts favour best"], body)

    # 6. The worst raw decisions.
    out += ["## Highest-regret raw decisions", ""]
    worst = sorted(hi, key=lambda x: -x[2]["regret"]["raw"][0])[:25]
    table(["id", "turn/AR", "side", "decision", "card", "raw", "best (raw rank)", "regret ± SE"],
          [[b["id"], f"T{b['turn']} AR{b['ar']}", b["side"], b["decision_type"],
            cards.get(int(b["card"]), "-") if b["card"] else "-", r["names"].get(str(b["raw"]), b["raw"]),
            f"{r['names'].get(str(v['best']), v['best'])} ({v['rank']})",
            f"{v['regret']['raw'][0]:.3f} ± {v['regret']['raw'][1]:.3f}"] for b, r, v in worst])
    return "\n".join(out), num


#: Search-valued raw regret at or above which a position is "large" (2 points of win probability on
#: the [-1, 1] value scale); the playout sample takes every such position.
LARGE_REGRET = 0.04


def playout_select(bank_rows: Sequence[Dict[str, Any]], ref_rows: Sequence[Dict[str, Any]],
                   rest: int, control: int, seed: int,
                   large: float = LARGE_REGRET) -> List[Dict[str, Any]]:
    """The playout sample, three classes of bank position by the reference's verdict (`solve`):

    * `big` -- raw's search-valued regret is `large` or more: every one, `pl_incl` 1;
    * `ctrl` -- raw's move is the reference best and k=8 @256 plays it too: `control` of them at
      random, raw's move against raw's second most probable move;
    * `rest` -- everything else: `rest` of them at random.

    `big` and `rest` rows play raw's move, the best move and k=8 @256's move (`pmoves`, raw first),
    and, where the bank studies a searched player (`net`, annotate's `--player`), the network's argmax.
    `pl_incl` is the chance the sample took the row, so a playout figure divides the row's bank
    weight by it to stand for the population. Each row also carries the verdict it was chosen by:
    `regret` (raw's), `best`, `conf`."""
    refs = {r["id"]: r for r in ref_rows}
    classes: Dict[str, List[Dict[str, Any]]] = {"big": [], "rest": [], "ctrl": []}
    for b in bank_rows:
        if b["id"] not in refs:
            continue
        v = solve(b, refs[b["id"]])
        raw, best = int(b["raw"]), int(v["best"])
        g256 = b["methods"].get("g256", {}).get("choice")
        regret = float(v["regret"]["raw"][0])
        if regret >= large:
            cls = "big"
        elif best == raw and (g256 is None or int(g256) == raw):
            cls = "ctrl"
        else:
            cls = "rest"
        if cls == "ctrl":
            order = [b["legal"][i] for i in np.argsort(-np.asarray(b["logits"]), kind="stable")]
            moves = [raw] + [int(m) for m in order if int(m) != raw][:1]
        else:
            net = b.get("net")
            moves = list(dict.fromkeys([raw] + [int(m) for m in (best, g256, net) if m is not None]))
        classes[cls].append(dict(b, regret=regret, best=best, conf=v["confidence"], pl_class=cls,
                                 pmoves=moves))
    rng = random.Random(seed)
    out: List[Dict[str, Any]] = []
    for cls, want in (("big", None), ("rest", rest), ("ctrl", control)):
        pool = sorted(classes[cls], key=lambda r: r["id"])
        take = pool if want is None or want >= len(pool) else rng.sample(pool, want)
        incl = 1.0 if not pool else len(take) / len(pool)
        out += [dict(r, pl_incl=incl) for r in take]
    return out


def screen_select(bank_rows: Sequence[Dict[str, Any]], top: int = 6, decision: Optional[str] = None,
                  phase: Optional[str] = None) -> List[Dict[str, Any]]:
    """Every bank row with its screen candidates (`pmoves`, raw first): raw's move, the network's
    `top` most probable and k=8 @256's. One playout class, `pl_incl` 1: the bank's weights stand.
    With `decision` / `phase` only the rows of that decision type and phase are screened; the rest
    keep raw's move alone (`pmoves` [raw], not played out), so the census measures that kind only."""
    out: List[Dict[str, Any]] = []
    for b in bank_rows:
        if (decision is not None and b["decision_type"] != decision) or (phase is not None and b["phase"] != phase):
            out.append(dict(b, pmoves=[int(b["raw"])], pl_class="screen", pl_incl=1.0))
            continue
        order = [int(b["legal"][i]) for i in np.argsort(-np.asarray(b["logits"]), kind="stable")]
        g256 = b["methods"].get("g256", {}).get("choice")
        moves = list(dict.fromkeys([int(b["raw"])] + order[:top] + ([] if g256 is None else [int(g256)])))
        out.append(dict(b, pmoves=moves, pl_class="screen", pl_incl=1.0))
    return out


def confirm_select(screen_rows: Sequence[Dict[str, Any]], runs: Sequence[Dict[str, Dict[str, Any]]],
                   z: float = 1.5, floor: float = 0.01) -> List[Dict[str, Any]]:
    """Per screened row, the best move on the screen's pairs and its paired lead over raw's; where
    the lead is at least `floor` (win probability) and `z` standard errors the row is `escalated`:
    `pmoves` raw's move and the best, to be played again on fresh pairs. Elsewhere `best` is raw's
    move and `pmoves` raw's alone (the playouts stage skips it). `regret` is the screen's lead in
    value units (twice the win probability), for the tables' grouping only: it is the selected
    maximum, inflated by construction, and no gain is read from it."""
    out: List[Dict[str, Any]] = []
    for b in screen_rows:
        sc: Dict[str, List[float]] = {}
        for run in runs:
            got = run.get(b["id"])
            if got is not None:
                for m, xs in got["scores"].items():
                    sc.setdefault(m, []).extend(xs)
        raw = int(b["raw"])
        if not sc and len(b["pmoves"]) < 2:  # not screened: raw's move stands
            out.append(dict(b, best=raw, regret=0.0, conf="-", escalated=False, screen_best=raw, pmoves=[raw]))
            continue
        if not sc:
            raise ValueError(f"row {b['id']} has no screen playouts")
        best = max((int(m) for m in sc), key=lambda m: (sum(sc[str(m)]) / len(sc[str(m)]), m == raw))
        lead, var = _paired_scores(sc, best, raw)
        up = best != raw and lead >= floor and lead >= z * math.sqrt(var)
        out.append(dict(b, best=best if up else raw, regret=2 * lead, conf=f"z{lead / math.sqrt(var):.2f}" if var else "-",
                        escalated=up, screen_best=best, pmoves=[raw, best] if up else [raw]))
    return out


def _paired_scores(scores: Dict[str, List[float]], x: Optional[int], y: int) -> Tuple[float, float]:
    """Mean paired difference of move x's playout scores over move y's, and its variance (of the
    mean); 0 where x is y or was not played out."""
    if x is None or x == y or str(x) not in scores:
        return 0.0, 0.0
    d = [u - w for u, w in zip(scores[str(x)], scores[str(y)])]
    m = sum(d) / len(d)
    return m, (sum((t - m) ** 2 for t in d) / (len(d) - 1) / len(d) if len(d) > 1 else 0.0)


def _pooled(runs: Sequence[Dict[str, Dict[str, Any]]], rid: str) -> Dict[str, List[float]]:
    sc: Dict[str, List[float]] = {}
    for run in runs:
        got = run.get(rid)
        if got is None:
            continue
        for m, xs in got["scores"].items():
            sc.setdefault(m, []).extend(xs)
    return sc


def leak_rows(inputs: Sequence[Dict[str, Any]], runs: Sequence[Dict[str, Dict[str, Any]]],
              cards: Dict[int, Dict[str, Any]], countries: Dict[int, Dict[str, Any]],
              screen: Optional[Sequence[Dict[str, Dict[str, Any]]]] = None) -> List[Dict[str, Any]]:
    """Per playout row: its population weight (bank weight / `pl_incl`), raw's search-valued regret,
    the decision kind and a finer label, and the paired playout gain over raw's move of the best move
    (`gain`) and of k=8 @256's move (`g256`), the runs' pairs pooled. `runs` are playout outputs
    keyed by row id. With `screen` (confirm-select's rows as `inputs`) k=8 @256's gain is read from
    the screen's pairs -- it was not chosen on them -- and a row the screen did not escalate counts
    with no gain."""
    modes = {EVENT: "EVENT", SPACE: "SPACE", EVENT + 2: "INFL", EVENT + 3: "COUP", EVENT + 4: "REALIGN"}

    def rel(a: int, side: str) -> str:
        if a >= 110:
            return "pass"
        c = cards[a + 1]
        if int(c["id"]) == 6:
            return "China"
        if int(c["ops"]) == 0:
            return "scoring"
        return card_relation(str(c["side"]), side).replace("opponent", "opp")

    def ops(a: int) -> str:
        return f" {cards[a + 1]['ops']}" if a < 110 else ""

    def card_name(a: int) -> str:
        return str(cards[a + 1]["name"]) if a < 110 else "pass"

    out: List[Dict[str, Any]] = []
    for b in inputs:
        sc = _pooled(runs, b["id"])
        raw, best, side = int(b["raw"]), int(b["best"]), str(b["side"])
        if not sc and not (screen is not None and best == raw):
            continue
        g256 = b["methods"].get("g256", {}).get("choice")
        gsc = sc if screen is None else _pooled(screen, b["id"])
        st = state_from_token(b["pos"])
        for m in (raw, best):  # a screen's best can lie outside every searcher's candidates
            b["names"].setdefault(str(m), ActionEncoder.get_action_name(st, m))
        dt = b["decision_type"]
        r: Dict[str, Any] = {"id": b["id"], "b": b, "w": float(b["weight"]) / float(b.get("pl_incl", 1.0)),
                             "regret": float(b["regret"]), "side": side, "turn": int(b["turn"]),
                             "defcon": int(st.defcon), "gain": _paired_scores(sc, best, raw),
                             "g256": _paired_scores(gsc, None if g256 is None else int(g256), raw),
                             "sub": "", "raw_card": "", "best_card": ""}
        if dt == "SELECT_CARD":
            r["kind"] = "headline" if b["phase"] == "HEADLINE" else "AR card choice"
            r["sub"] = f"{rel(raw, side)}{ops(raw)} -> {rel(best, side)}{ops(best)}"
            r["raw_card"], r["best_card"] = card_name(raw), card_name(best)
        elif dt == "SELECT_PLAY_MODE":
            r["kind"] = "play mode"
            cid = int(b.get("card") or 0)
            r["sub"] = (f"{rel(cid - 1, side) if cid else '?'} card: "
                        f"{modes.get(raw, str(raw))} -> {modes.get(best, str(best))}")
            r["raw_card"] = r["best_card"] = str(cards[cid]["name"]) if cid else "?"
        elif dt == "SELECT_OP_MODE":
            r["kind"] = "op mode"
            r["sub"] = f"{modes.get(raw, str(raw))} -> {modes.get(best, str(best))}"
        elif dt == "POINT_NODE":
            r["kind"] = f"target ({str(st.ctx().op_mode).split('.')[-1].lower()})"

            def region(a: int) -> str:
                c = countries.get(a - ActionEncoder.NODE_OFFSET)
                return str(c["region"]) if c else str(a)
            r["sub"] = f"{region(raw)} -> {region(best)}"
        else:
            r["kind"] = dt.lower()
        out.append(r)
    return out


def kind_bootstrap(rows: Sequence[Dict[str, Any]], scale: float, resamples: int = 2000,
                   seed: int = 0) -> Dict[str, Dict[str, float]]:
    """Each decision kind's leak (`scale` x the weighted gain of the best move over raw's) and what
    k=8 @256 recovers, with standard errors from a stratified bootstrap: positions resampled within
    their (bank stratum, playout class) cell, so the sampling of positions and their playout noise
    both count. `largest` is the share of resamples in which the kind leaks the most."""
    cells: Dict[Tuple[str, str], List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        cells[(str(r["b"].get("stratum", "")), str(r["b"].get("pl_class", "")))].append(r)
    kinds = sorted({str(r["kind"]) for r in rows}) + ["all"]

    def totals(rs: Iterable[Dict[str, Any]]) -> Dict[str, Tuple[float, float]]:
        t = {k: [0.0, 0.0] for k in kinds}
        for r in rs:
            for k in (str(r["kind"]), "all"):
                t[k][0] += scale * r["w"] * r["gain"][0]
                t[k][1] += scale * r["w"] * r["g256"][0]
        return {k: (v[0], v[1]) for k, v in t.items()}

    point = totals(rows)
    rng = random.Random(seed)
    draws: Dict[str, List[Tuple[float, float]]] = {k: [] for k in kinds}
    largest = {k: 0 for k in kinds}
    for _ in range(resamples):
        t = totals(r for cell in cells.values() for r in rng.choices(cell, k=len(cell)))
        for k in kinds:
            draws[k].append(t[k])
        largest[max((k for k in kinds if k != "all"), key=lambda k: t[k][0])] += 1

    def sd(xs: Sequence[float]) -> float:
        m = sum(xs) / len(xs)
        return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))

    return {k: {"leak": point[k][0], "leak_se": sd([d[0] for d in draws[k]]),
                "g256": point[k][1], "g256_se": sd([d[1] for d in draws[k]]),
                "largest": largest[k] / resamples} for k in kinds}


#: Version of the leak stage's `<out>.json`, which `tools/scripts/checkpoint_report.py --leak` reads.
LEAK_SCHEMA = 1


def leak_summary(rows: Sequence[Dict[str, Any]], bank_weight: float, decisions_per_game: float,
                 large: float = LARGE_REGRET, bs: Optional[Dict[str, Dict[str, float]]] = None,
                 meta: Optional[Dict[str, Any]] = None, top: int = 20) -> Dict[str, Any]:
    """The leak stage's headline numbers for a report to read: the census's checkpoint and player
    (annotate's `.meta.json`, `meta`), the share of decisions where a better move was found (escalated,
    for a screened census; large regret otherwise), each decision kind's leak a game with its
    stratified-bootstrap SE (`bs`, kind_bootstrap's; without it the playout noise alone) and the share
    of resamples in which it leaks the most, and the `top` positions that cost the most a game."""
    scale = 100.0 * decisions_per_game / bank_weight
    big = [r for r in rows if large <= 0 or r["regret"] >= large]
    found = [r for r in rows if r["b"].get("escalated")] if large <= 0 else big
    if bs is None:
        bs = {}
        for k in sorted({str(r["kind"]) for r in big}) + ["all"]:
            rs = [r for r in big if k in ("all", r["kind"])]
            bs[k] = {"leak": scale * sum(r["w"] * r["gain"][0] for r in rs),
                     "leak_se": scale * math.sqrt(sum(r["w"] ** 2 * r["gain"][1] for r in rs))}
    total = bs.get("all", {}).get("leak", 0.0)
    kinds = [{"kind": k, "leak": v["leak"], "se": v["leak_se"],
              "share": v["leak"] / total if total else None, "largest": v.get("largest")}
             for k, v in sorted(bs.items(), key=lambda kv: -kv[1]["leak"]) if k != "all"]
    worst = []
    for r in sorted(big, key=lambda r: -r["w"] * r["gain"][0])[:top]:
        b, nm = r["b"], r["b"]["names"]
        worst.append({"turn": int(b["turn"]), "ar": int(b["ar"]), "side": r["side"], "defcon": r["defcon"],
                      "kind": r["kind"], "played": nm.get(str(b["raw"]), str(b["raw"])),
                      "best": nm.get(str(b["best"]), str(b["best"])), "gain": 100 * r["gain"][0],
                      "gain_se": 100 * math.sqrt(r["gain"][1]), "a_game": scale * r["w"] * r["gain"][0]})
    m = meta or {}
    return {"schema": LEAK_SCHEMA, "census": "screened" if large <= 0 else "large regret",
            "model": m.get("model"), "model_sha256": m.get("model_sha256"), "player": m.get("player"),
            "games": m.get("games"), "decisions_per_game": decisions_per_game, "positions": len(rows),
            "found_share": sum(r["w"] for r in found) / bank_weight,
            "bootstrap": bool(bs) and "largest" in bs.get("all", {}),
            "total": {"leak": total, "se": bs.get("all", {}).get("leak_se", 0.0)},
            "kinds": kinds, "top": worst}


def leak_analysis(rows: Sequence[Dict[str, Any]], bank_weight: float, decisions_per_game: float,
                  large: float = LARGE_REGRET, resamples: int = 2000,
                  bs: Optional[Dict[str, Dict[str, float]]] = None) -> str:
    """Where raw play loses, in points of win probability a game (both sides' decisions summed): each
    playout row's paired gain of the best move over raw's, weighted back to the population, grouped
    by the decision's kind and by finer labels, beside what k=8 @256 recovers there. `large` <= 0
    is the playout-screened census (confirm-select): every row is read, none is screened out by a
    search-valued regret. `bs` is kind_bootstrap's result when the caller already has it."""
    scope = "large regret" if large > 0 else "all positions"
    scale = 100.0 * decisions_per_game / bank_weight
    out: List[str] = []

    def total(rs: Sequence[Dict[str, Any]], f: str) -> Tuple[float, float]:
        return (scale * sum(r["w"] * r[f][0] for r in rs),
                scale * math.sqrt(sum(r["w"] ** 2 * r[f][1] for r in rs)))

    def tab(title: str, key: Callable[[Dict[str, Any]], Optional[str]], rs: Sequence[Dict[str, Any]],
            top: int = 12, min_n: int = 1) -> None:
        g: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for r in rs:
            k = key(r)
            if k is not None:
                g[k].append(r)
        ranked = sorted(((total(v, "gain"), k, v) for k, v in g.items() if len(v) >= min_n),
                        key=lambda x: -x[0][0])
        out.extend([f"## {title}", "", "| group | n | share of decisions | best over raw | k=8 @256 over raw |",
                    "|:---|---:|---:|---:|---:|"])
        for (m, s), k, v in ranked[:top]:
            gm, gs = total(v, "g256")
            out.append(f"| {k} | {len(v)} | {100 * sum(r['w'] for r in v) / bank_weight:.2f}% | "
                       f"{m:+.1f} ± {s:.1f} | {gm:+.1f} ± {gs:.1f} |")
        out.append("")

    big = [r for r in rows if large <= 0 or r["regret"] >= large]
    out += ["# Where raw play loses: paired playouts by decision kind", "",
            f"Points of win probability a game, both sides' decisions summed ({decisions_per_game:.1f} decisions "
            "with two or more legal moves a game): each playout row's paired gain of the best move over raw's, "
            "weighted back to the decisions raw play meets. 'k=8 @256 over raw' is what that searcher's own "
            "move recovers." + (" 'Large' is a search-valued raw regret of 2+ points, where the gain is "
                                "(research/log/E7_search_disagreement_bank.md on the fork's exp/search-bank branch); "
                                "the rest sits at its noise."
                                if large > 0 else ""), ""]
    if large > 0:
        tab("total", lambda r: "large regret (2+ points)" if r["regret"] >= large else "the rest", rows)
    else:
        out += ["Screened census: the best move is chosen on the screen's pairs, and its gain measured on "
                "fresh pairs where the screen's lead held (escalated); other rows count as no loss, so the "
                "total is a lower bound. 'raw' is the move under study (annotate --player: the player's).", ""]
        tab("total", lambda r: "escalated" if r["b"].get("escalated") else "not escalated", rows)
    if resamples > 0 and big:
        bs = bs if bs is not None else kind_bootstrap(big, scale, resamples)
        out += [f"## {scope}: decision kind, stratified bootstrap ({resamples} resamples)", "",
                "Positions resampled within their (bank stratum, playout class) cell: the ± counts the "
                "sampling of positions as well as the playout noise the tables below print alone.", "",
                "| kind | best over raw | share | k=8 @256 over raw | leaks the most in |",
                "|:---|---:|---:|---:|---:|"]
        for k, v in sorted(bs.items(), key=lambda kv: (kv[0] == "all", -kv[1]["leak"])):
            share = f"{100 * v['leak'] / bs['all']['leak']:.0f}%" if k != "all" and bs["all"]["leak"] else ""
            most = f"{100 * v['largest']:.0f}%" if k != "all" else ""
            out.append(f"| {k} | {v['leak']:+.1f} ± {v['leak_se']:.1f} | {share} | "
                       f"{v['g256']:+.1f} ± {v['g256_se']:.1f} | {most} |")
        out.append("")
    tab(f"{scope}: decision kind", lambda r: r["kind"], big)
    tab(f"{scope}: side x kind", lambda r: f"{r['side']} {r['kind']}", big, top=10)
    tab(f"{scope}: era x kind", lambda r: f"{era_label(r['turn'])} {r['kind']}", big, top=12)
    tab(f"{scope}: DEFCON x kind",
        lambda r: f"D{min(r['defcon'], 4)}{'+' if r['defcon'] >= 4 else ''} "
                  f"{r['kind'] if r['kind'] in ('AR card choice', 'play mode') else 'other'}", big, top=10)
    cc = [r for r in big if r["kind"] == "AR card choice"]
    tab(f"{scope}, AR card choice: raw's card -> the best card (kind, Ops)", lambda r: r["sub"], cc, min_n=5)
    tab(f"{scope}, AR card choice: the card raw plays instead (n >= 4)", lambda r: r["raw_card"], cc, min_n=4)
    tab(f"{scope}, AR card choice: the card the best move plays (n >= 4)", lambda r: r["best_card"], cc, min_n=4)
    tab(f"{scope}, play mode: raw -> best", lambda r: r["sub"], [r for r in big if r["kind"] == "play mode"],
        top=10, min_n=4)
    tab(f"{scope}, play mode: the card (n >= 4)", lambda r: r["raw_card"],
        [r for r in big if r["kind"] == "play mode"], top=10, min_n=4)
    tab(f"{scope}, op mode: raw -> best", lambda r: r["sub"], [r for r in big if r["kind"] == "op mode"], top=6)
    tab(f"{scope}, influence targets: raw's region -> the best region", lambda r: r["sub"],
        [r for r in big if r["kind"] == "target (influence)"], top=10, min_n=4)
    tab(f"{scope}, headline: raw's card -> the best card (kind, Ops)", lambda r: r["sub"],
        [r for r in big if r["kind"] == "headline"], top=8, min_n=4)
    out += [f"## The 20 positions that cost raw the most a game ({scope})", "",
            "| turn/AR | side | DEFCON | kind | raw | best | gain a decision | a game |", "|:---|:---|---:|:---|:---|:---|---:|---:|"]
    for r in sorted(big, key=lambda r: -r["w"] * r["gain"][0])[:20]:
        b, nm = r["b"], r["b"]["names"]
        out.append(f"| T{b['turn']} AR{b['ar']} | {r['side']} | {r['defcon']} | {r['kind']} | "
                   f"{nm.get(str(b['raw']), b['raw'])} | {nm.get(str(b['best']), b['best'])} | "
                   f"{100 * r['gain'][0]:+.1f} ± {100 * math.sqrt(r['gain'][1]):.1f} | "
                   f"{scale * r['w'] * r['gain'][0]:+.2f} |")
    return "\n".join(out) + "\n"


def era_label(turn: int) -> str:
    return "T1-3" if turn <= 3 else ("T4-7" if turn <= 7 else "T8-10")


def read_all(paths: Sequence[str]) -> List[Dict[str, Any]]:
    """Every row of the files, duplicates kept (oracle rows repeat an id once per searcher)."""
    out: List[Dict[str, Any]] = []
    for p in paths:
        with gzip.open(p, "rt") as f:
            out += [json.loads(line) for line in f]
    return out


def read_rows(paths: Sequence[str]) -> List[Dict[str, Any]]:
    """Rows of one or more bank files, deduplicated by id (first wins)."""
    seen: Dict[str, Dict[str, Any]] = {}
    for p in paths:
        with gzip.open(p, "rt") as f:
            for line in f:
                r = json.loads(line)
                if r.get("schema") != SCHEMA:
                    raise ValueError(f"{p}: schema {r.get('schema')} is not {SCHEMA}")
                seen.setdefault(r["id"], r)
    return list(seen.values())


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    an = sub.add_parser("annotate", help="raw self-play positions, each put to the raw network and Gumbel")
    an.add_argument("--model", required=True, help="a .pt checkpoint (onnx_to_checkpoint.py for an export)")
    an.add_argument("--games", type=int, required=True, help="games over all parts")
    an.add_argument("--part", default="1/1")
    an.add_argument("--seed", type=int, default=700_000, help="game g is played from seed + g")
    an.add_argument("--sample", type=int, default=8, help="keep one decision in this many")
    an.add_argument("--temperature", type=float, default=0.1)
    an.add_argument("--player", default=None,
                    help="a searched player plays instead, e.g. rollout:4:32:4:z2 (on --model); rows study its move")
    an.add_argument("--budgets", nargs="+", default=list(DEFAULT_BUDGETS), help="label=sims:k")
    an.add_argument("--chunk", type=int, default=64, help="positions per search call")
    an.add_argument("--device", default="cpu", help="where the player and searchers run the network (cpu, cuda)")
    an.add_argument("--out", required=True)
    an.add_argument("--resume", action="store_true")
    an.add_argument("--games-at-once", type=int, default=1,
                    help="games played together, so a searched --player decides all their positions in one batch "
                         "(each game from the deal its one-game run starts from; the player's draws differ)")
    se = sub.add_parser("select", help="the stratified bank from annotated positions")
    se.add_argument("--annotated", nargs="+", required=True)
    se.add_argument("--size", type=int, default=8000)
    se.add_argument("--control", type=int, default=2000, help="agreement positions among --size")
    se.add_argument("--seed", type=int, default=0)
    se.add_argument("--out", required=True)
    rf = sub.add_parser("reference", help="high-budget reference solves and equal-budget move values")
    rf.add_argument("--model", required=True)
    rf.add_argument("--bank", required=True)
    rf.add_argument("--part", default="1/1")
    rf.add_argument("--ref-sims", type=int, default=1024)
    rf.add_argument("--ref-k", type=int, default=16)
    rf.add_argument("--ref-seeds", type=int, default=3)
    rf.add_argument("--value-sims", type=int, default=256)
    rf.add_argument("--critic-sims", type=int, default=1)
    rf.add_argument("--worlds", type=int, default=64)
    rf.add_argument("--top", type=int, default=4, help="also value the raw network's top moves")
    rf.add_argument("--chunk", type=int, default=4, help="positions per search call (memory)")
    rf.add_argument("--out", required=True)
    rf.add_argument("--resume", action="store_true")
    orc = sub.add_parser("oracle", help="searchers rerun with the reference move forced into their candidates")
    orc.add_argument("--model", required=True)
    orc.add_argument("--bank", required=True, help="rows with a `target` move")
    orc.add_argument("--part", default="1/1")
    orc.add_argument("--budgets", nargs="+", default=["g64=64:4", "g256=256:8"])
    orc.add_argument("--seeds", type=int, default=3)
    orc.add_argument("--chunk", type=int, default=64)
    orc.add_argument("--out", required=True)
    pl = sub.add_parser("playouts", help="paired playouts of each row's `pmoves` by the raw network")
    pl.add_argument("--model", required=True, help="the .pt; its .onnx beside it plays (or --onnx)")
    pl.add_argument("--onnx", default=None)
    pl.add_argument("--bank", required=True, help="rows with `pmoves`")
    pl.add_argument("--part", default="1/1")
    pl.add_argument("--pairs", type=int, default=64)
    pl.add_argument("--seed", type=int, default=0)
    pl.add_argument("--chunk", type=int, default=16)
    pl.add_argument("--continue-with", default=None, metavar="SIMS:K",
                    help="play both sides on with Gumbel search of --model at SIMS evaluations and "
                         "K candidates (e.g. 16:4) instead of the raw network")
    pl.add_argument("--out", required=True)
    pl.add_argument("--resume", action="store_true", help="skip the rows already in --out and append the rest")
    for p in (an, rf, orc, pl):
        p.add_argument("--value", choices=("auto", "mover", "searcher"), default="auto",
                       help="the Gumbel trees' value_side: auto (the default) is searcher on a per-side network "
                            "(A39 / A40, which refuses mover) and mover on any other")
    cs = sub.add_parser("china-select", help="the China Card bank: card choices with the China Card playable")
    cs.add_argument("--annotated", nargs="+", required=True)
    cs.add_argument("--cap", type=int, default=30, help="positions per stratum at most")
    cs.add_argument("--seed", type=int, default=0)
    cs.add_argument("--out", required=True)
    cr = sub.add_parser("china-report", help="the China Card bank's verdicts, per continuation")
    cr.add_argument("--bank", required=True)
    cr.add_argument("--playouts", nargs="+", required=True, metavar="LABEL=PATH",
                    help="a playouts stage's output, labelled by its continuation (e.g. raw=..., g16=...)")
    cr.add_argument("--games", type=int, required=True, help="annotate's game count")
    cr.add_argument("--sample", type=int, default=8, help="annotate's --sample")
    cr.add_argument("--out", required=True, help="Markdown; the numbers go to <out>.json")
    es = sub.add_parser("event-select", help="the event-decision bank: play-mode decisions by card and side")
    es.add_argument("--annotated", nargs="+", required=True)
    es.add_argument("--cap", type=int, default=30, help="positions per (card, side) at most")
    es.add_argument("--seed", type=int, default=0)
    es.add_argument("--out", required=True)
    er = sub.add_parser("event-report", help="the event-decision tables, from its bank and playouts")
    er.add_argument("--bank", required=True)
    er.add_argument("--playouts", nargs="+", required=True)
    er.add_argument("--games", type=int, required=True, help="annotate's game count")
    er.add_argument("--sample", type=int, default=8, help="annotate's --sample")
    er.add_argument("--human-holdings", default=None, help="event_play_census --dump of the human corpus")
    er.add_argument("--bot-holdings", default=None, help="event_play_census --dump of the model's self-play")
    er.add_argument("--out", required=True, help="Markdown; the numbers go to <out>.json")
    ss = sub.add_parser("subs-select", help="every US Nuclear Subs play-mode decision in the annotated positions")
    ss.add_argument("--annotated", nargs="+", required=True)
    ss.add_argument("--out", required=True)
    sb = sub.add_parser("subs", help="Nuclear Subs: the event with and without a scripted battleground coup")
    sb.add_argument("--model", required=True, help="the .pt; its .onnx beside it plays (or --onnx)")
    sb.add_argument("--onnx", default=None)
    sb.add_argument("--bank", required=True, help="subs-select rows")
    sb.add_argument("--part", default="1/1")
    sb.add_argument("--pairs", type=int, default=256)
    sb.add_argument("--seed", type=int, default=0)
    sb.add_argument("--chunk", type=int, default=4)
    sb.add_argument("--out", required=True)
    sr = sub.add_parser("subs-report", help="the Nuclear Subs tables")
    sr.add_argument("--bank", required=True)
    sr.add_argument("--subs", nargs="+", required=True)
    sr.add_argument("--games", type=int, required=True, help="annotate's game count")
    sr.add_argument("--sample", type=int, default=8, help="annotate's --sample")
    sr.add_argument("--out", required=True, help="Markdown; the numbers go to <out>.json")
    ps = sub.add_parser("playout-select", help="the playout sample from the bank and its reference")
    ps.add_argument("--bank", required=True)
    ps.add_argument("--reference", nargs="+", required=True)
    ps.add_argument("--rest", type=int, default=771, help="positions taken from the 'rest' class")
    ps.add_argument("--control", type=int, default=300, help="positions taken from the agreement controls")
    ps.add_argument("--seed", type=int, default=0)
    ps.add_argument("--out", required=True, help="bank.jsonl.gz rows with `pmoves` and `pl_incl`")
    ss = sub.add_parser("screen-select", help="every bank row with its screen candidates, to play out")
    ss.add_argument("--bank", required=True)
    ss.add_argument("--top", type=int, default=6, help="the network's most probable moves among the candidates")
    ss.add_argument("--decision", default=None, help="screen only this decision type (e.g. SELECT_CARD)")
    ss.add_argument("--phase", default=None, help="screen only this phase (e.g. ACTION_ROUND)")
    ss.add_argument("--out", required=True)
    cf = sub.add_parser("confirm-select", help="the screen's best per row, escalated where its lead holds")
    cf.add_argument("--screen-input", required=True, help="screen-select's output")
    cf.add_argument("--playouts", nargs="+", required=True, help="the screen's playouts")
    cf.add_argument("--z", type=float, default=1.5)
    cf.add_argument("--floor", type=float, default=0.01, help="least lead escalated (win probability)")
    cf.add_argument("--out", required=True)
    lk = sub.add_parser("leak", help="where raw play loses, by decision kind, from paired playouts")
    lk.add_argument("--bank", required=True, help="the whole bank (its weights are the population)")
    lk.add_argument("--playouts-input", required=True, help="playout-select's output")
    lk.add_argument("--playouts", nargs="+", required=True,
                    help="playouts outputs of the same input, raw continuation; their pairs are pooled")
    lk.add_argument("--decisions-per-game", type=float, required=True,
                    help="decisions with 2+ legal moves in a raw game (annotate keeps 1 in --sample)")
    lk.add_argument("--resamples", type=int, default=2000,
                    help="stratified bootstrap resamples for the per-kind standard errors (0: none)")
    lk.add_argument("--screen", nargs="*", default=None,
                    help="the screen's playouts (a confirm-select census: k=8 @256's gain read from them)")
    lk.add_argument("--large", type=float, default=LARGE_REGRET,
                    help="search-valued regret of the 'large' rows; 0 for a confirm-select census")
    lk.add_argument("--annotate-meta", default=None,
                    help="annotate's .meta.json (the pooled artifact's annotate.meta.json): the census's checkpoint, "
                         "its sha256 and the player, carried into <out>.json for checkpoint_report.py --leak")
    lk.add_argument("--out", required=True, help="Markdown; the headline numbers go to <out>.json")
    rg = sub.add_parser("regret", help="P64 K2: every legal card x mode at turn 10's late card choices, played out")
    rg.add_argument("--bank", required=True, help="a start bank (tournament.py --write-start-bank); its late rows")
    rg.add_argument("--model", required=True, help="the network: the raw player, and the playouts on both sides")
    rg.add_argument("--player", default=None,
                    help="also a searched player on --model, a spec without its checkpoint, e.g. "
                         "rollout:4:64:4:z2:earlier:own:keyed:aligned:box4")
    rg.add_argument("--per-side", type=int, default=0, help="the bank's first N positions of each side (0: all)")
    rg.add_argument("--pairs", type=int, default=32, help="screen pairs: every line")
    rg.add_argument("--confirm-pairs", type=int, default=64, help="fresh pairs: the best against each own line")
    rg.add_argument("--seed", type=int, default=0)
    rg.add_argument("--batch", type=int, default=64, help="positions per call")
    rg.add_argument("--chunk", type=int, default=4096, help="playouts per engine batch")
    rg.add_argument("--device", default="cpu", help="where --player runs the network")
    rg.add_argument("--out", required=True, help="rows (.jsonl.gz); the tables to <out>.md and <out>.json")
    rg.add_argument("--resume", action="store_true", help="skip the positions already in --out and append")
    rp = sub.add_parser("report", help="the tables, from the bank and the later stages' outputs")
    rp.add_argument("--bank", required=True)
    rp.add_argument("--reference", nargs="+", required=True)
    rp.add_argument("--oracle", nargs="*", default=[])
    rp.add_argument("--playouts", nargs="*", default=[])
    rp.add_argument("--playouts-input", default=None,
                    help="the playout stage's input bank, for each row's inclusion probability (pl_incl)")
    rp.add_argument("--decisions-per-game", type=float, default=None,
                    help="decisions with 2+ legal moves in a raw game (annotate keeps 1 in --sample)")
    rp.add_argument("--out", required=True, help="Markdown; the numbers go to <out>.json")
    a = ap.parse_args(argv)
    require_fresh()
    if a.cmd == "playout-select":
        rows = playout_select(read_rows([a.bank]), read_rows(a.reference), a.rest, a.control, a.seed)
        with gzip.open(a.out, "wt") as f:
            for r in rows:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        got = collections.Counter(r["pl_class"] for r in rows)
        print(f"{len(rows)} positions ({dict(got)}), {sum(len(r['pmoves']) for r in rows)} moves to play out "
              f"-> {a.out}", file=sys.stderr)
        return 0
    if a.cmd in ("screen-select", "confirm-select"):
        if a.cmd == "screen-select":
            rows = screen_select(read_rows([a.bank]), a.top, a.decision, a.phase)
        else:
            rows = confirm_select(read_rows([a.screen_input]), [{r["id"]: r for r in read_rows([p])} for p in a.playouts],
                                  a.z, a.floor)
        with gzip.open(a.out, "wt") as f:
            for r in rows:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        print(f"{len(rows)} positions, {sum(1 for r in rows if len(r['pmoves']) >= 2)} to play out, "
              f"{sum(len(r['pmoves']) for r in rows if len(r['pmoves']) >= 2)} moves -> {a.out}", file=sys.stderr)
        return 0
    if a.cmd == "leak":
        cards = {int(c["id"]): c for c in json.load(open("rules/cards.json"))}
        countries = {int(c["id"]): c for c in json.load(open("rules/map.json"))["countries"]}
        runs = [{r["id"]: r for r in read_rows([p])} for p in a.playouts]
        screen = None if a.screen is None else [{r["id"]: r for r in read_rows([p])} for p in a.screen]
        rows = leak_rows(read_rows([a.playouts_input]), runs, cards, countries, screen=screen)
        weight = sum(float(b["weight"]) for b in read_rows([a.bank]))
        big = [r for r in rows if a.large <= 0 or r["regret"] >= a.large]
        bs = (kind_bootstrap(big, 100.0 * a.decisions_per_game / weight, a.resamples)
              if a.resamples > 0 and big else None)
        open(a.out, "w").write(leak_analysis(rows, weight, a.decisions_per_game, large=a.large,
                                             resamples=a.resamples, bs=bs))
        meta = json.load(open(a.annotate_meta)) if a.annotate_meta else None
        json.dump(leak_summary(rows, weight, a.decisions_per_game, large=a.large, bs=bs, meta=meta),
                  open(a.out + ".json", "w"), indent=1)
        print(f"leak tables over {len(rows)} positions -> {a.out} (+ .json)", file=sys.stderr)
        return 0
    if a.cmd == "report":
        cards = {int(c["id"]): str(c["name"]) for c in json.load(open("rules/cards.json"))}
        md, num = analysis(read_rows([a.bank]), read_rows(a.reference), read_all(a.oracle) if a.oracle else [],
                           read_rows(a.playouts) if a.playouts else [], cards, a.decisions_per_game,
                           {r["id"]: float(r.get("pl_incl", 1.0)) for r in read_rows([a.playouts_input])}
                           if a.playouts_input else None)
        open(a.out, "w").write(md + "\n")
        json.dump(num, open(a.out + ".json", "w"), indent=1, default=str)
        print(f"report -> {a.out}", file=sys.stderr)
        return 0
    if a.cmd == "event-select":
        cards = {int(c["id"]): c for c in json.load(open("rules/cards.json"))}
        bank = event_select(iter_annotated(a.annotated, is_event_decision), cards, a.cap, a.seed)
        with gzip.open(a.out, "wt") as f:
            for r in bank:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        groups = collections.Counter(r["stratum"] for r in bank)
        print(f"{len(bank)} positions in {len(groups)} (card, side) groups, "
              f"{sum(len(r['pmoves']) for r in bank)} moves to play out -> {a.out}", file=sys.stderr)
        return 0
    if a.cmd == "event-report":
        def rates(path: Optional[str]) -> Optional[Dict[Tuple[int, str], Tuple[int, int]]]:
            return ar_event_rates([load_holding(r) for r in json.load(open(path))["holdings"]]) if path else None

        cards = {int(c["id"]): c for c in json.load(open("rules/cards.json"))}
        md, num = event_analysis(read_rows([a.bank]), read_rows(a.playouts), cards, a.sample / a.games,
                                 rates(a.human_holdings), rates(a.bot_holdings))
        open(a.out, "w").write(md + "\n")
        json.dump(num, open(a.out + ".json", "w"), indent=1, default=str)
        print(f"event report -> {a.out}", file=sys.stderr)
        return 0
    if a.cmd == "china-select":
        bank = china_select(iter_annotated(a.annotated, is_china_decision), a.cap, a.seed)
        with gzip.open(a.out, "wt") as f:
            for r in bank:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        groups = collections.Counter(r["stratum"] for r in bank)
        print(f"{len(bank)} positions in {len(groups)} strata -> {a.out}", file=sys.stderr)
        return 0
    if a.cmd == "china-report":
        runs = [(spec.split("=", 1)[0], read_rows([spec.split("=", 1)[1]])) for spec in a.playouts]
        md, num = china_analysis(read_rows([a.bank]), runs, a.sample / a.games)
        open(a.out, "w").write(md + "\n")
        json.dump(num, open(a.out + ".json", "w"), indent=1, default=str)
        print(f"china report -> {a.out}", file=sys.stderr)
        return 0
    if a.cmd == "subs-select":
        bank = subs_select(iter_annotated(a.annotated, is_subs_decision))
        with gzip.open(a.out, "wt") as f:
            for r in bank:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        print(f"{len(bank)} Subs positions -> {a.out}", file=sys.stderr)
        return 0
    if a.cmd == "subs":
        return subs_stage(a)
    if a.cmd == "subs-report":
        md, num = subs_analysis(read_rows([a.bank]), read_rows(a.subs), a.sample / a.games)
        open(a.out, "w").write(md + "\n")
        json.dump(num, open(a.out + ".json", "w"), indent=1, default=str)
        print(f"subs report -> {a.out}", file=sys.stderr)
        return 0
    if a.cmd == "oracle":
        return oracle(a)
    if a.cmd == "playouts":
        return playouts(a)
    if a.cmd == "annotate":
        return annotate(a)
    if a.cmd == "regret":
        return regret_stage(a)
    if a.cmd == "select":
        bank = select(read_rows(a.annotated), a.size, a.control, a.seed)
        with gzip.open(a.out, "wt") as f:
            for r in bank:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        strata = collections.Counter(r["stratum"] for r in bank)
        print(f"{len(bank)} positions in {len(strata)} strata -> {a.out}", file=sys.stderr)
        return 0
    if a.cmd == "reference":
        return reference(a)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
