"""Banks of start states: positions from one network's own greedy games, kept to be played on from.

P64's measuring kit (research/plans/P64_europe_and_late_war.md) reads two things from such a bank:

* **K1, late-start matches** (`tools/tournament.py --start-bank`): every `start` row -- the state at
  the first headline decision of turn `start_turn` (8) -- played out by two networks in each seat on
  the same futures.
* **K2, last-turn regret** (`tools/search_bank.py regret`): every `late` row -- the first decision
  (the card choice) of action rounds 5-7 of turn 10, the phasing player's -- every legal card x mode
  played out to the end on common futures.

One self-play pass writes both kinds (`collect_bank`), so the late rows come from the games whose
turn-8 positions are the start rows. A game that ends before `start_turn` gives no row; games are
played until `positions` start rows are in hand, and the bank keeps exactly that many, with the late
rows of those games only.

A row (`SCHEMA` 1), one JSON object per line of a .jsonl.gz:

    kind        "start" or "late"
    id          sha1 of the position token, 16 hex
    game        the game's seed (`selfplay_seeded`: the deal a one-game run of that seed starts from)
    turn, ar, side, phase    where the position is, and who decides
    pos         the workbench's pos= token (tools/lib/corpus_driver.position_token): the save JSON,
                which carries the rng, so the position's future dice and draws travel with it (not
                the seats' rule bits: `bank_states(seat=...)`)
    played      the move the network made there (greedy)

and a sidecar `<bank>.meta.json`: the network, its sha256 and observation feature set, the seed, the
games played, the counts and the engine fingerprint the games were played on. `read_bank` refuses a
bank from another engine: its positions are another engine's games.

    PYTHONPATH=.:build/release python tools/tournament.py --write-start-bank data/datasets/p64/bank.jsonl.gz \\
        --models base.pt --bank-positions 2000
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, TypedDict, cast

import ts_engine as ts

from bindings.ts_env import seat_tree
from tools.lib.corpus_driver import LogitsFn, position_token, selfplay_seeded, state_from_token
from tools.lib.engine_fingerprint import fingerprint
from tools.lib.jsonl import read_jsonl, sha256_file, write_jsonl

SCHEMA = 1
START_TURN = 8
LATE_TURN = 10
LATE_ARS = (5, 6, 7)
KINDS = ("start", "late")


class BankRow(TypedDict):
    schema: int
    kind: str
    id: str
    game: int
    turn: int
    ar: int
    side: str
    phase: str
    pos: str
    played: int


def decider(st: ts.GameState) -> ts.Player:
    ctx = st.ctx()
    return ctx.decision_player if ctx.decision_player != ts.Player.NONE else st.phasing_player


def _side(p: ts.Player) -> str:
    return "US" if p == ts.Player.US else "USSR"


def is_start(st: ts.GameState, turn: int = START_TURN) -> bool:
    """A headline decision of `turn` (the collector keeps the game's first)."""
    return int(st.turn) == turn and st.current_phase == ts.Phase.HEADLINE


def is_late(st: ts.GameState, turn: int = LATE_TURN, ars: Sequence[int] = LATE_ARS) -> bool:
    """A card choice of the phasing player in action rounds `ars` of `turn` (the collector keeps the
    first of each action round: the round's own card, not one an event asks for later)."""
    return (int(st.turn) == turn and st.current_phase == ts.Phase.ACTION_ROUND
            and int(st.action_round) in ars
            and st.ctx().decision_type == ts.DecisionType.SELECT_CARD
            and decider(st) == st.phasing_player)


def make_row(kind: str, game: int, st: ts.GameState, played: int) -> BankRow:
    pos = position_token(st)
    return {"schema": SCHEMA, "kind": kind, "id": hashlib.sha1(pos.encode()).hexdigest()[:16],
            "game": int(game), "turn": int(st.turn), "ar": int(st.action_round), "side": _side(decider(st)),
            "phase": str(st.current_phase).split(".")[-1], "pos": pos, "played": int(played)}


class BankCollector:
    """Watches one self-play game (`observe(state, action)` at every decision) and keeps its start
    position and its late positions."""

    def __init__(self, game: int, start_turn: int = START_TURN, late_turn: int = LATE_TURN,
                 late_ars: Sequence[int] = LATE_ARS) -> None:
        self.game = game
        self.start_turn, self.late_turn, self.late_ars = start_turn, late_turn, tuple(late_ars)
        self.start: Optional[BankRow] = None
        self.late: List[BankRow] = []
        self._rounds: Set[Tuple[int, int]] = set()

    def observe(self, st: ts.GameState, a: int) -> None:
        if self.start is None and is_start(st, self.start_turn):
            self.start = make_row("start", self.game, st, a)
        elif self.start is not None and is_late(st, self.late_turn, self.late_ars):
            key = (int(st.action_round), int(st.phasing_player))
            if key not in self._rounds:
                self._rounds.add(key)
                self.late.append(make_row("late", self.game, st, a))


def collect_bank(logits_fn: LogitsFn, features: int, positions: int, seed: int, batch: int = 256,
                 start_turn: int = START_TURN, late_turn: int = LATE_TURN) -> Tuple[List[BankRow], int]:
    """Greedy self-play of the network from seeds `seed`, `seed + 1`, ... until `positions` games
    reach the first headline of `start_turn`; the first `positions` such games' start rows and their
    late rows (`late_turn`), and the number of games played."""
    rows: List[BankRow] = []
    starts = 0
    g = 0
    while starts < positions:
        seeds = list(range(seed + g, seed + g + batch))
        got = selfplay_seeded(logits_fn, features, seeds, 0.0,
                              [lambda s=s: BankCollector(s, start_turn, late_turn) for s in seeds])
        g += batch
        for c in got:
            if c.start is None or starts >= positions:
                continue
            starts += 1
            rows.append(c.start)
            rows.extend(c.late)
    return rows, g


def write_bank(path: str, rows: Sequence[BankRow], meta: Dict[str, Any]) -> None:
    write_jsonl(path, [dict(r) for r in rows])
    with open(path + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(dict(meta, schema=SCHEMA, engine=fingerprint(),
                       counts={k: sum(1 for r in rows if r["kind"] == k) for k in KINDS}), f, indent=1)


def bank_meta(model: str, features: int, seed: int, games: int, start_turn: int = START_TURN,
              late_turn: int = LATE_TURN) -> Dict[str, Any]:
    return {"model": os.path.abspath(model), "model_sha256": sha256_file(model), "obs_features": int(features),
            "seed": int(seed), "games_played": int(games), "start_turn": int(start_turn),
            "late_turn": int(late_turn), "late_ars": list(LATE_ARS), "temperature": 0.0}


def read_meta(path: str) -> Dict[str, Any]:
    with open(path + ".meta.json", encoding="utf-8") as f:
        meta: Dict[str, Any] = json.load(f)
    return meta


def read_bank(path: str, kind: str) -> List[BankRow]:
    """The bank's rows of one kind, in file order. Refuses a bank another engine's games made."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    meta = read_meta(path)
    if meta.get("schema") != SCHEMA:
        raise ValueError(f"{path}: bank schema {meta.get('schema')}, this reader is {SCHEMA}")
    if meta.get("engine") != fingerprint():
        raise ValueError(f"{path} was played on engine {str(meta.get('engine'))[:12]}, this is "
                         f"{fingerprint()[:12]}: its positions are another engine's games; write the bank again")
    out: List[BankRow] = []
    for r in read_jsonl([path]):
        if r["kind"] == kind:
            out.append(cast(BankRow, r))
    return out


def bank_states(rows: Sequence[BankRow], seat: Optional[int] = None) -> List[ts.GameState]:
    """The rows' positions. A save does not carry the rules each seat plays (`GameState.seat_obs_features`),
    so a position reloads with neither side seated; `seat`, a network's observation feature set, seats both
    sides with its rule bits, as a network playing both sides from it plays (`bindings.ts_env.seat_tree`).
    A match seats each side itself (the batch runner's `set_obs_features`)."""
    states = [state_from_token(r["pos"]) for r in rows]
    if seat is not None:
        for st in states:
            seat_tree(st, seat)
    return states
