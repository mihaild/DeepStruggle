"""What knowing, or guessing, the opponent's hand is worth to the search -- against people and in self-play.

The rollout root deals its worlds at random over the cards it cannot see. Two arms change only that: `oracle`
keeps the opponent's true hand in every world (the ceiling on what any inference about the hand can give this
search), and `belief` deals the hands from the network's reading of the opponent's moves this turn
(`ai.search.belief`). A match prices both in self-play, where the opponent plays as the belief supposes. People do
not, and no match against people can be run here, so this probe asks it position by position: at decisions of
recorded human games (the ts-replayer corpus, hands known) every arm picks a move, and the picks are played out
from the *true* position -- the opponent holding the hand the person really held -- by the network on both sides.
The same measurement on the network's own games ties the scale to the matches.

`belief_choices` conditions on card and play-mode choices only: the corpus writes a play's influence points in an
order of its own, so the point-by-point likelihood of `belief` partly scores the log's order there.

    PYTHONPATH=.:build/release python -m ai.eval.hand_knowledge_probe run --checkpoint swa.pt --source human \\
        --every 40 --part 1/20 --out part-1.jsonl.gz
    PYTHONPATH=.:build/release python -m ai.eval.hand_knowledge_probe report human/*.jsonl.gz selfplay/*.jsonl.gz

What it does not show: anything a person does after the position (the playouts are the network's), so the value of a
hand read is counted only as far as the network's own play turns it into wins.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

import ts_engine as ts
from ai.eval.loading import load_for_eval
from ai.eval.paired_playouts import apply_move, ar_key, play_safe
from ai.search.belief import TRANSIENT, BeliefTracker, Decision, Now, card_locations, side
from ai.search.pimcts import acting_player
from ai.search.rollout_root import RolloutRoot, rollout_spec_config
from bindings.action_encoder import ActionEncoder
from bindings.ts_env import model_obs_features, seat_decider
from tools.lib.corpus_driver import feed_corpus_game, selfplay_seeded
from tools.lib.corpus_paths import distinct_corpus_files, missing_corpus_reason

#: The site's search (leaderboard: R185's keyedev player).
SEARCH = "4:64:4:z2:earlier:own:keyedev:aligned:box4:race16"
ARMS = ("plain", "belief", "belief_choices", "oracle")
#: The arms that guess, and whether each conditions on every decision or on card and play-mode choices.
GUESSES = {"belief": True, "belief_choices": False}


@dataclass
class Sampled:
    """One searched position: its game, the game's decisions up to it, and where it stands in them."""
    game: int
    index: int
    decision: Decision


class _Log:
    """A game's decisions, as `corpus_driver` feeds them (`selfplay_seeded`, `feed_corpus_game`)."""

    def __init__(self) -> None:
        self.decisions: List[Decision] = []

    def observe(self, state: ts.GameState, action: int) -> None:
        p = int(state.ctx().decision_player)
        if p != 0:
            self.decisions.append(Decision(state.clone(), side(p), int(action), card_locations(state)))


def human_games(paths: Sequence[str]) -> List[List[Decision]]:
    """Each replay's decisions, up to the first turn whose hands the converter does not vouch for."""
    logs = [_Log() for _ in paths]
    for path, log in zip(paths, logs):
        feed_corpus_game(path, log)
    return [g.decisions for g in logs if g.decisions]


def selfplay_games(model: Any, device: torch.device, seeds: Sequence[int]) -> List[List[Decision]]:
    """The network's own greedy games."""
    def logits(obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return model(torch.from_numpy(np.asarray(obs, dtype=np.float32)).to(device),
                         torch.from_numpy(np.asarray(masks)).to(device))[0].float().cpu().numpy()
    logs = selfplay_seeded(logits, model_obs_features(model), seeds, 0.0, [_Log] * len(seeds))
    return [g.decisions for g in logs]


def sample(games: Sequence[List[Decision]], every: int, rng: np.random.Generator) -> List[Sampled]:
    """One decision in `every`, over the decisions with a choice."""
    return [Sampled(g, i, d) for g, decs in enumerate(games) for i, d in enumerate(decs)
            if rng.random() < 1.0 / every and int(np.count_nonzero(ActionEncoder.get_legal_mask(d.state))) >= 2]


def guess_hands(tracker: BeliefTracker, games: Sequence[List[Decision]], wanted: Sequence[Sampled], worlds: int,
                auto_advanced: bool) -> Tuple[List[Optional[np.ndarray]], List[Optional[np.ndarray]]]:
    """For each wanted position the arm's opposing hands (worlds x 110) and the guess itself (each card's
    probability of being in the opponent's unseen hand); None where there is nothing to guess."""
    tracker.new_games(auto_advanced)
    at = {(s.game, s.index): k for k, s in enumerate(wanted)}
    hands: List[Optional[np.ndarray]] = [None] * len(wanted)
    guess: List[Optional[np.ndarray]] = [None] * len(wanted)
    for g, decs in enumerate(games):
        for i, d in enumerate(decs):
            k = at.get((g, i))
            if k is not None:
                hands[k] = tracker.worlds([g], [d.state], worlds)[0]
                if hands[k] is not None:
                    particles = np.asarray(tracker.tracker.hands(0), dtype=np.float64)
                    guess[k] = np.asarray(tracker.tracker.mixture(0), dtype=np.float64) @ particles
            tracker.observe([g], [d.state], [d.action], [1 if d.decider == 1 else -1])
    return hands, guess


def true_start(state: ts.GameState, seed: int) -> ts.GameState:
    """The true position with its own dice and deck order: every card stays where it is."""
    st = state.clone()
    st.set_forced_deal(ts.Player.US, [])
    st.set_forced_deal(ts.Player.USSR, [])
    st.rng_state = seed
    return st


def play_out(act: Any, features: int, state: ts.GameState, moves: Sequence[int], pairs: int, seed: int) -> Dict[int, List[float]]:
    """Every move's score for the mover in each pair, from the true position; a pair's moves share the dice seed."""
    rng = np.random.default_rng(seed)
    starts: List[ts.GameState] = []
    for s in rng.integers(1, 2**63 - 1, size=pairs):
        base = true_start(state, int(s))
        starts += [apply_move(base, a) for a in moves]
    n = len(starts)
    scores = play_safe(starts, [acting_player(state)] * n, [ar_key(state)] * n, act, seed & 0x7FFFFFFF, features=features)
    return {a: scores[k::len(moves)] for k, a in enumerate(moves)}


def run(a: argparse.Namespace) -> int:
    part, parts = (int(x) for x in a.part.split("/"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_for_eval(a.checkpoint, str(device), merged_ok=False).model
    features = int(model_obs_features(model))
    rng = np.random.default_rng([a.seed, part])
    clock = time.monotonic()
    if a.source == "human":
        reason = missing_corpus_reason()
        if reason is not None:
            raise SystemExit(reason)
        paths = [str(p) for p in distinct_corpus_files()[0]][part - 1::parts]
        games = human_games(paths)
    else:
        games = selfplay_games(model, device, [a.seed * 1_000_003 + i for i in range(a.games)][part - 1::parts])
    decisions = sum(len(g) for g in games)
    wanted = [s for s in sample(games, a.every, rng) if not np.isin(s.decision.locs, TRANSIENT).any()]
    print(f"{len(games)} {a.source} games, {decisions:,} decisions, {len(wanted):,} positions "
          f"({time.monotonic() - clock:.0f} s)", flush=True)

    _, cfg, _ = rollout_spec_config(f"rollout:-:{SEARCH}")
    picks: Dict[str, List[int]] = {}
    guesses: Dict[str, List[Optional[np.ndarray]]] = {}
    for arm in ARMS:
        clock = time.monotonic()
        dealt: Optional[List[Optional[np.ndarray]]] = None
        if arm in GUESSES:
            tracker = BeliefTracker(model, device, particles=a.particles, all_decisions=GUESSES[arm], seed=a.seed,
                                    reveal=cfg.box4)
            dealt, guesses[arm] = guess_hands(tracker, games, wanted, cfg.worlds, a.source == "selfplay")
            print(f"{arm}: guessed in {time.monotonic() - clock:.0f} s, {int(tracker.stats['exhausted'])} positions "
                  f"with no consistent hand", flush=True)
        root = RolloutRoot(model, rollout_spec_config(f"rollout:-:{SEARCH}" + (":oracle" if arm == "oracle" else ""))[1],
                           device=device)
        got: List[int] = []
        for lo in range(0, len(wanted), a.batch):
            states = [s.decision.state.clone() for s in wanted[lo:lo + a.batch]]
            for st in states:
                seat_decider(st, features)
            root.reseed(a.seed * 1_000_003 + part * 10_007 + lo)     # every arm the same chance
            got += root.choose(states, None if dealt is None else dealt[lo:lo + a.batch])
        picks[arm] = got
        print(f"{arm}: picked in {time.monotonic() - clock:.0f} s", flush=True)

    def act(obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            lg = model(torch.from_numpy(np.asarray(obs, dtype=np.float32)).to(device),
                       torch.from_numpy(np.asarray(masks)).to(device))[0].float()
            return lg.masked_fill(torch.from_numpy(np.asarray(masks)).to(device) == 0, float("-inf")).argmax(-1).cpu().numpy()

    clock = time.monotonic()
    played = 0
    with gzip.open(a.out, "wt", encoding="utf-8") as out:
        for k, s in enumerate(wanted):
            d = s.decision
            now = Now.of(d.state, d.decider, reveal=cfg.box4)
            moves = sorted({picks[arm][k] for arm in ARMS})
            row: Dict[str, Any] = {
                "source": a.source, "game": f"{part}/{s.game}", "side": "US" if d.decider == 1 else "USSR",
                "turn": int(d.state.turn), "pick": {arm: picks[arm][k] for arm in ARMS},
                "played": d.action, "per_game": decisions / max(len(games), 1),
                "guess": hand_scores(now, {arm: g[k] for arm, g in guesses.items()}, d.locs)}
            if len(moves) > 1:
                played += 1
                got_scores = play_out(act, features, d.state, moves, a.pairs, a.seed * 7919 + part * 100_003 + k)
                base = np.asarray(got_scores[picks["plain"][k]])
                row["gain"] = {arm: [float((np.asarray(got_scores[picks[arm][k]]) - base).mean()),
                                     float((np.asarray(got_scores[picks[arm][k]]) - base).std(ddof=1) / math.sqrt(a.pairs))]
                               for arm in ARMS[1:]}
            out.write(json.dumps(row) + "\n")
    print(f"{played:,} positions played out, {a.pairs} pairs each ({time.monotonic() - clock:.0f} s)", flush=True)
    return 0


def hand_scores(now: Now, guess: Dict[str, Optional[np.ndarray]], locs: np.ndarray) -> Dict[str, List[float]]:
    """Each guess against the truth over the cards the decider cannot place: [cards, the prior's summed log loss, the
    guess's, the prior's expected cards right, the guess's, the opponent's unseen cards]."""
    out: Dict[str, List[float]] = {}
    pool, unseen = np.flatnonzero(now.pool), now.hand
    if not unseen or unseen == len(pool):
        return out
    truth = locs[pool] == int(ts.CardLocation.HAND_USSR_UNKNOWN if now.me == 1 else
                              ts.CardLocation.HAND_US_UNKNOWN)
    prior = np.full(len(pool), unseen / len(pool))
    for arm, g in guess.items():
        if g is None:
            continue
        p = g[pool]
        out[arm] = [float(len(pool)), *(float(-np.log(np.where(truth, q, 1 - q)).sum()) for q in
                                        (prior, np.clip(p, 1e-4, 1 - 1e-4))),
                    float(prior[truth].sum()), float(p[truth].sum()), float(unseen)]
    return out


def read(paths: Iterable[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for p in paths:
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            rows += [json.loads(line) for line in fh]
    return rows


def per_game(rows: Sequence[Dict[str, Any]], arm: str, decisions: float, boot: int = 2000, seed: int = 0) -> Tuple[float, float]:
    """The arm's gain over the plain search in points of win probability a game for one side, with a bootstrap over
    games: the mean gain of a decision times the decisions one side makes."""
    by: Dict[str, List[float]] = {}
    for r in rows:
        by.setdefault(r["game"], []).append(100.0 * r["gain"][arm][0] if "gain" in r else 0.0)
    total = np.asarray([sum(v) for v in by.values()])
    count = np.asarray([len(v) for v in by.values()], dtype=float)
    pick = np.random.default_rng(seed).integers(0, len(total), size=(boot, len(total)))
    means = total[pick].sum(1) / count[pick].sum(1)
    return float(total.sum() / count.sum() * decisions / 2), float(means.std(ddof=1) * decisions / 2)


def report(a: argparse.Namespace) -> int:
    rows = read(a.parts)
    for source in ("selfplay", "human"):
        rs = [r for r in rows if r["source"] == source]
        if not rs:
            continue
        print(f"\n### {source}: {len(rs):,} positions from {len({r['game'] for r in rs}):,} games\n")
        print("| the search's worlds | another pick than the plain search | points a game | the guess: log loss against the "
              "prior | expected share of the hidden hand right |\n|:---|---:|---:|---:|---:|")
        for arm in ARMS[1:]:
            other = 100 * np.mean([r["pick"][arm] != r["pick"]["plain"] for r in rs])
            gain, se = per_game(rs, arm, a.decisions)
            g = np.asarray([r["guess"][arm] for r in rs if arm in r["guess"]], dtype=float).sum(0) if arm in GUESSES else None
            cells = ("— | —" if g is None else f"{100 * (g[1] - g[2]) / g[1]:+.1f}% | {100 * g[3] / g[5]:.1f}% -> {100 * g[4] / g[5]:.1f}%")
            print(f"| {arm} | {other:.1f}% | {gain:+.1f} ± {se:.1f} | {cells} |")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--checkpoint", required=True)
    r.add_argument("--source", choices=["human", "selfplay"], required=True)
    r.add_argument("--games", type=int, default=400, help="--source selfplay: games over all parts")
    r.add_argument("--every", type=int, default=40, help="search one decision in this many")
    r.add_argument("--pairs", type=int, default=128, help="playouts of each pick, paired")
    r.add_argument("--particles", type=int, default=2048, help="hands a belief weighs (the deployed root's 2,048)")
    r.add_argument("--batch", type=int, default=32, help="positions searched together")
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--part", default="1/1")
    r.add_argument("--out", required=True)
    p = sub.add_parser("report")
    p.add_argument("parts", nargs="+")
    p.add_argument("--decisions", type=float, default=440.0, help="decisions of a whole game, both sides")
    a = ap.parse_args(argv)
    return run(a) if a.command == "run" else report(a)


if __name__ == "__main__":
    raise SystemExit(main())
