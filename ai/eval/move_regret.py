"""Move regret by playouts: every legal move at a position against the player's own, to the end of the game.

P64's K2 (research/plans/P64_europe_and_late_war.md), the last-turn regret: at a card choice of turn 10's
action rounds 5-7 (tools/lib/start_bank.py's `late` rows), every legal move -- each card with each mode
the action space then offers (`expand_lines`: the card, then the play-mode decision that follows it) --
is played out to the end by the network on both sides, on common futures (ai/eval/paired_playouts.py:
pair k redeals the cards the mover cannot see and fixes the dice, the same for every move). It is the
leak census's paired playouts (tools/search_bank.py screen-select / confirm-select / leak) with every
candidate instead of the census's screen of a few.

Per position:

1. **Screen.** Every line on `pairs` pairs; the best is the line of the highest mean score.
2. **Confirm.** The best and each player's own line again on `confirm_pairs` fresh pairs; a player's
   regret is the best's mean score there less its own line's (win probability; the tables print points,
   x100). Choosing the best of a dozen noisy means on the pairs that also measure it would read the
   maximum's noise as regret; on fresh pairs the best's lead is an honest estimate for the line chosen,
   so the regret is a lower bound on the gap to the true best, and can come out below zero. Where a
   player's own line is the screen's best its regret is 0.

A player is a `Chooser` (states -> one flat action each): the raw network greedy (`greedy_chooser`), or
a searcher's `select_actions_batch` (the rollout root of the leaderboard's searched players), asked again
for the mode after its card (`own_lines`).

**What a regret means.** Each line is valued by how this network plays on from it (paired_playouts'
caveat): a line whose payoff needs a follow-up the network does not find reads worse than it is.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, TypedDict

import numpy as np
import ts_engine as ts

from ai.eval.paired_playouts import Line, PolicyFn, apply_move, compare_lines, decider
from bindings.action_encoder import ActionEncoder

#: states -> one flat action per state
Chooser = Callable[[List[ts.GameState]], List[int]]
#: regret above this (win probability) counts in the tables' share
LARGE = 0.05


def legal(st: ts.GameState) -> List[int]:
    return [int(a) for a in np.flatnonzero(np.asarray(ActionEncoder.get_legal_mask(st)))]


def line_key(line: Line) -> str:
    return "+".join(str(a) for a in line)


def key_line(key: str) -> Line:
    return tuple(int(a) for a in key.split("+"))


def follows_mode(before: ts.GameState, after: ts.GameState) -> bool:
    """`after` (one move past `before`) asks the same player for the mode of the card just chosen."""
    return (not ts.Engine.is_terminal(after) and decider(after) == decider(before)
            and after.ctx().decision_type == ts.DecisionType.SELECT_PLAY_MODE)


def expand_lines(st: ts.GameState) -> List[Line]:
    """Every legal move at `st`; at a card choice each card with each mode the action space then offers
    (a card with no mode decision after it -- a scoring card -- is a line of one action)."""
    out: List[Line] = []
    for a in legal(st):
        nxt = apply_move(st, a)
        if st.ctx().decision_type == ts.DecisionType.SELECT_CARD and follows_mode(st, nxt):
            out += [(a, m) for m in legal(nxt)]
        else:
            out.append((a,))
    return out


def own_lines(states: Sequence[ts.GameState], choose: Chooser) -> List[Line]:
    """The player's line at each position: its move, then -- where a card choice is followed by the card's
    mode -- its mode."""
    return own_lines_and_candidates(states, choose)[0]


def own_lines_and_candidates(states: Sequence[ts.GameState], choose: Chooser,
                             candidates: Optional[Callable[[], List[List[int]]]] = None
                             ) -> Tuple[List[Line], List[List[Optional[List[int]]]]]:
    """`own_lines`, and with `candidates` -- called after each `choose`, the moves the player considered at
    each position it was just given (a rollout root's `last_stats` candidates) -- per position the candidates
    of each step of its line ([card step, mode step or None]; empty lists without `candidates`)."""
    firsts = [int(a) for a in choose(list(states))]
    first_c = candidates() if candidates is not None else [[] for _ in states]
    afters = [apply_move(st, a) for st, a in zip(states, firsts)]
    ask = [i for i, (st, nxt) in enumerate(zip(states, afters))
           if st.ctx().decision_type == ts.DecisionType.SELECT_CARD and follows_mode(st, nxt)]
    modes: Dict[int, int] = {}
    mode_c: Dict[int, List[int]] = {}
    if ask:
        modes = dict(zip(ask, (int(m) for m in choose([afters[i] for i in ask]))))
        if candidates is not None:
            mode_c = dict(zip(ask, candidates()))
    lines: List[Line] = [(firsts[i], modes[i]) if i in modes else (firsts[i],) for i in range(len(states))]
    cands: List[List[Optional[List[int]]]] = [
        [[int(a) for a in first_c[i]], [int(a) for a in mode_c[i]] if i in mode_c else None]
        for i in range(len(states))]
    return lines, cands


def outside_candidates(best: Line, own: Line, cands: Sequence[Optional[Sequence[int]]]) -> bool:
    """Whether the best line is a move the player never read: its card outside the card step's candidates,
    or -- the player's own card -- its mode outside the mode step's. (A best card among the candidates but
    not the one chosen counts as read: its modes were never put to the player.)"""
    card_c = cands[0] if cands else None
    if card_c is not None and best[0] not in card_c:
        return True
    mode_c = cands[1] if len(cands) > 1 else None
    return best[0] == own[0] and len(best) > 1 and mode_c is not None and best[1] not in mode_c


def greedy_chooser(logits_fn: Callable[[np.ndarray, np.ndarray], np.ndarray], features: int) -> Chooser:
    """The network's most probable legal move, each position observed from its decider's side in `features`."""
    def choose(states: List[ts.GameState]) -> List[int]:
        if not states:
            return []
        obs = np.stack([np.asarray(ts.extract_observation_features(s, decider(s), features), dtype=np.float32)
                        for s in states])
        masks = np.stack([np.asarray(ActionEncoder.get_legal_mask(s), dtype=np.uint8) for s in states])
        lg = np.asarray(logits_fn(obs, masks), dtype=np.float64)
        lg = np.where(masks > 0, lg, -np.inf)
        return [int(a) for a in lg.argmax(axis=1)]
    return choose


class Regret(TypedDict):
    lines: List[str]
    screen: Dict[str, float]
    best: str
    own: Dict[str, str]
    regret: Dict[str, float]
    regret_se: Dict[str, float]


def _mean(xs: Sequence[float]) -> float:
    return float(sum(xs) / len(xs))


def _paired(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if len(d) < 2:
        return float(d.mean()), math.nan
    return float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))


def position_regrets(states: Sequence[ts.GameState], own: Mapping[str, Sequence[Line]], act: PolicyFn,
                     pairs: int, confirm_pairs: int, seeds: Sequence[int], confirm_seeds: Sequence[int],
                     *, features: int, chunk: int = 4096) -> List[Regret]:
    """Per position, the screen of every line, its best, and each player's (`own`: label -> its line per
    position) regret against the best on fresh pairs. `act` plays the playouts, reading `features`."""
    lines = [expand_lines(st) for st in states]
    for label, ls in own.items():
        for i, ln in enumerate(ls):
            if ln not in lines[i]:
                raise ValueError(f"{label}'s line {ln} at position {i} is not among its legal lines {lines[i]}")
    screen = compare_lines(list(zip(states, lines)), act, pairs, seeds, chunk=chunk, features=features)
    first = next(iter(own.values())) if own else None
    bests: List[Line] = []
    for i, sc in enumerate(screen):
        prefer = first[i] if first is not None else None
        bests.append(max(sc, key=lambda ln: (_mean(sc[ln]), ln == prefer)))
    to_confirm = [[bests[i]] + sorted({own[lb][i] for lb in own} - {bests[i]}) for i in range(len(states))]
    todo = [i for i in range(len(states)) if len(to_confirm[i]) > 1]
    conf: Dict[int, Dict[Line, List[float]]] = {}
    if todo:
        got = compare_lines([(states[i], to_confirm[i]) for i in todo], act, confirm_pairs,
                            [confirm_seeds[i] for i in todo], chunk=chunk, features=features)
        conf = dict(zip(todo, got))
    out: List[Regret] = []
    for i in range(len(states)):
        best = bests[i]
        reg: Dict[str, float] = {}
        se: Dict[str, float] = {}
        for lb, ls in own.items():
            if ls[i] == best:
                reg[lb], se[lb] = 0.0, 0.0
            else:
                reg[lb], se[lb] = _paired(conf[i][best], conf[i][ls[i]])
        out.append({"lines": [line_key(ln) for ln in lines[i]],
                    "screen": {line_key(ln): round(_mean(v), 5) for ln, v in screen[i].items()},
                    "best": line_key(best), "own": {lb: line_key(ls[i]) for lb, ls in own.items()},
                    "regret": reg, "regret_se": se})
    return out


class SideSummary(TypedDict):
    n: int
    mean: float
    se: float
    share_large: float
    agree: float
    outside: float
    lines: float


def summarise(rows: Sequence[Dict[str, Any]], label: str, side: Optional[str] = None,
              large: float = LARGE, ar: Optional[int] = None) -> SideSummary:
    """One player's regret over the rows (one side's, or all; one action round's, or all): positions, the mean
    regret and its standard error over positions, the share above `large`, how often its line was the
    screen's best, how often the best was outside the player's candidates (`outside_candidates`; NaN for a
    player without them, the raw network), and the mean number of legal lines."""
    rs = [r for r in rows if (side is None or r["side"] == side) and (ar is None or int(r["ar"]) == ar)]
    x = np.asarray([float(r["regret"][label]) for r in rs], dtype=float)
    n = len(x)
    have = [r for r in rs if label in r.get("candidates", {})]
    return {"n": n, "mean": float(x.mean()) if n else math.nan,
            "se": float(x.std(ddof=1) / math.sqrt(n)) if n > 1 else math.nan,
            "share_large": float((x > large).mean()) if n else math.nan,
            "agree": float(np.mean([r["own"][label] == r["best"] for r in rs])) if n else math.nan,
            "outside": float(np.mean([outside_candidates(key_line(r["best"]), key_line(r["own"][label]),
                                                         r["candidates"][label]) for r in have]))
            if have else math.nan,
            "lines": float(np.mean([len(r["lines"]) for r in rs])) if n else math.nan}


def format_summary(rows: Sequence[Dict[str, Any]], labels: Sequence[str], title: str) -> str:
    out = [f"## {title}", "",
           "| player | side | AR | positions | mean regret (points) | share > 5 points | own line = best "
           "| best outside its candidates | lines |",
           "|:---|:---|:---|---:|---:|---:|---:|---:|---:|"]
    ars = sorted({int(r["ar"]) for r in rows})
    for lb in labels:
        for side in ("US", "USSR", None):
            for ar in [None] + ars:
                s = summarise(rows, lb, side, ar=ar)
                if not s["n"]:
                    continue
                out.append(f"| {lb} | {side or 'both'} | {ar or 'all'} | {s['n']:,} | {100 * s['mean']:.2f} +- "
                           f"{100 * s['se']:.2f} | {100 * s['share_large']:.1f}% | {100 * s['agree']:.1f}% | "
                           + ("-" if math.isnan(s["outside"]) else f"{100 * s['outside']:.1f}%")
                           + f" | {s['lines']:.1f} |")
    return "\n".join(out) + "\n"
