"""P65 step 3: the rows of the offline history comparison, rebuilt from a (seed, actions) dataset.

The dataset is R226's self-play at temperature 1 (`tools/generate_dataset.py --temperature 1`), stored as each game's
seed and flat actions. Every row is rebuilt by replaying the games on `ts.VectorizedBatchRunner` -- one game per env,
a finished env refilled with the next game at once, so the games in flight sit at every stage -- in the superset
observation `FEATURES_ALL` (R226's set + LAST_PLAY + TURN_RECORD; the blocks are appended, so every candidate reads its
own slice: `candidate_columns`). Three kinds of row, each seen from one side with only what that side sees:

* `KIND_OWN` -- every decision, from its decider's side: the decider's move (R226's, the own-move check), its legal
  mask, the opponent's hand;
* `KIND_OPP_CARD` -- every card-play opening of the opponent (a headline choice, or the phasing side's card choice on
  the round's own frame: `get_opponent_targets_into`'s `choices`), from the side NOT deciding: the card it plays
  (110: a pass), its hand;
* `KIND_OPP_USE` -- every SELECT_PLAY_MODE of the opponent, from the side not deciding: how it uses the card (EVENT,
  SPACE, OPS_INFLUENCE, OPS_COUP, OPS_REALIGN, or declined), its hand.

The non-deciding side's observation is the engine's own. HONEST_CONTEXT's ALLOW_EARLY_STOP (global 86) is the
decider's alone since 2026-12-15 (the stop gate; `leaky_stop`, bit 18, the old view, is never in these sets): before
it, a non-decider read the decider's mask there, and whether the mover may pass turns on its hidden hand.
`tests/training/test_history_rows.py` checks that a non-mover row is unchanged when the observer's unseen cards are
redealt, and that global 86 reads 0 in it.

Labels: the game's outcome from the observer's side (+1 win, -1 loss, 0 draw); the opponent's hand (110 bits: for an
own row the runner's `get_opponent_targets_into`, for a non-mover row the decider's MY_HAND slots), scored on the
observer's hidden pool only (card slot 0); the opponent's card and use; the decider's move and mask.

Bounded memory (invariant 8): a worker keeps its shard of the dataset as (seed, outcome, int16 actions) -- about 1 KB
a game -- and rows exist only in fixed shared-memory slabs and the caller's shuffle buffer; nothing holds more than
those. `WarmupDataset.stream_history_rows` is the entry point.
"""

from __future__ import annotations

import gzip
import json
import multiprocessing as mp
import os
import queue
import shutil
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, cast

import numpy as np
import torch

import ts_engine as ts
from bindings.ts_env import observe
from tools.lib.data_root import data_path

#: R226's observation set (E9-A48: headline_reveal, opp_event_gated, uncapped_deficit, honest_context,
#: relative_effects, own_known) -- the set every candidate reads, so (i) is R226's own function class and input.
FEATURES_A48 = (int(ts.OBS_FEATURE_HEADLINE_REVEAL) | int(ts.OBS_FEATURE_OPP_EVENT_GATED)
                | int(ts.OBS_FEATURE_UNCAPPED_DEFICIT) | int(ts.OBS_FEATURE_HONEST_CONTEXT)
                | int(ts.OBS_FEATURE_RELATIVE_EFFECTS) | int(ts.OBS_FEATURE_OWN_KNOWN))
LAST_PLAY = int(ts.OBS_FEATURE_LAST_PLAY)
TURN_RECORD = int(ts.OBS_FEATURE_TURN_RECORD)
#: The rows' observation: every block any candidate reads, in the engine's order (base, LAST_PLAY, TURN_RECORD).
FEATURES_ALL = FEATURES_A48 | LAST_PLAY | TURN_RECORD
BASE_WIDTH = int(ts.OBS_SIZE_V23)
LAST_PLAY_WIDTH = int(ts.OBS_LAST_PLAY_WIDTH)
RECORD_WIDTH = int(ts.OBS_TURN_RECORD_WIDTH)
WIDTH_ALL = int(ts.obs_size_for(FEATURES_ALL))
GLOBAL_OFFSET = int(ts.OBS_GLOBAL_OFFSET)
#: Global 86, ctx_slots::ALLOW_EARLY_STOP (engine/include/ts/game_state.hpp: the context's BASE + 14).
ALLOW_EARLY_STOP = GLOBAL_OFFSET + int(ts.OBS_GLOBAL_CONTEXT) + 14
DECISION_TYPE = GLOBAL_OFFSET + int(ts.OBS_GLOBAL_CONTEXT)
CARD_OFFSET = 84 * int(ts.OBS_BOARD_FEATURES)
CARD_FEATURES = int(ts.OBS_CARD_FEATURES)
#: card_slots: DECK_OR_HIDDEN (the observer's hidden pool) and MY_HAND.
SLOT_POOL = 0
SLOT_MY_HAND = int(ts.OBS_CARD_MY_HAND)
RECORD_OFFSET = BASE_WIDTH + LAST_PLAY_WIDTH
RECORD_COUNT = RECORD_OFFSET + RECORD_WIDTH - 2

KIND_OWN, KIND_OPP_CARD, KIND_OPP_USE = 0, 1, 2
KINDS = ("own", "opp_card", "opp_use")
#: The opponent's card class of a pass (CONFIRM_DONE at a card choice).
PASS = 110
#: The flat play-mode block: EVENT, SPACE, OPS_INFLUENCE, OPS_COUP, OPS_REALIGN; a play-mode decision can also be
#: declined (CONFIRM_DONE: Grain Sales' drawn card returned, ...), the use class `DECLINE`, or answered by playing UN
#: Intervention with the card (its card slot), the class `UN_INTERVENTION`.
PLAY_MODE_OFFSET = 110
PLAY_MODES = 5
CONFIRM_DONE = 208
DECLINE = PLAY_MODES
#: UN Intervention is card 32 (engine/include/ts/constants.hpp card_ids); flat card slots are card id - 1.
UN_INTERVENTION_CARD = 32
UN_INTERVENTION_ACTION = UN_INTERVENTION_CARD - 1
UN_INTERVENTION = PLAY_MODES + 1
USES = PLAY_MODES + 2
ACTIONS = 220
SELECT_CARD = int(ts.DecisionType.SELECT_CARD)
SELECT_PLAY_MODE = int(ts.DecisionType.SELECT_PLAY_MODE)
HEADLINE = int(ts.Phase.HEADLINE)

SPLITS = ("train", "dev", "test")


def split_of(seed: int) -> str:
    """A game's split by its seed: SplitMix64's finaliser, mod 100 -- 85 train, 5 dev (the learning-rate grid only),
    10 test. A function of the seed alone, so every reader agrees without a file."""
    z = (int(seed) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z ^= z >> 31
    r = z % 100
    return "train" if r < 85 else ("dev" if r < 90 else "test")


def candidate_columns(features: int) -> np.ndarray:
    """The columns of a `FEATURES_ALL` row that make the observation in `features` (a subset: the base set, optionally
    LAST_PLAY and TURN_RECORD), in the engine's order."""
    if features & ~FEATURES_ALL:
        raise ValueError(f"features {features:#x} are not a subset of the rows' {FEATURES_ALL:#x}")
    if (features & ~(LAST_PLAY | TURN_RECORD)) != FEATURES_A48:
        raise ValueError("every candidate reads R226's base set; only LAST_PLAY and TURN_RECORD may differ")
    cols = [np.arange(BASE_WIDTH)]
    if features & LAST_PLAY:
        cols.append(np.arange(BASE_WIDTH, BASE_WIDTH + LAST_PLAY_WIDTH))
    if features & TURN_RECORD:
        cols.append(np.arange(RECORD_OFFSET, RECORD_OFFSET + RECORD_WIDTH))
    out = np.concatenate(cols)
    assert out.size == int(ts.obs_size_for(features))
    return out


@dataclass
class Game:
    """One dataset game, compactly: its index in the file, seed, US outcome (+1 / -1 / 0) and flat actions."""
    index: int
    seed: int
    outcome_us: int
    actions: np.ndarray


def read_games(path: str, split: Optional[str], shard: int = 0, shards: int = 1,
               limit: Optional[int] = None) -> List[Game]:
    """The games of `split` (None: all) whose file index is `shard` mod `shards`, at most `limit`. Refuses a game
    whose seats played rule bits other than the rows' (the replay would be another game)."""
    out: List[Game] = []
    rules = int(ts.OBS_FEATURES_RULES)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx % shards != shard:
                continue
            g = json.loads(line)
            if split is not None and split_of(int(g["seed"])) != split:
                continue
            for key in ("us_obs_features", "ussr_obs_features"):
                if int(g.get(key, 0)) & rules != FEATURES_ALL & rules:
                    raise ValueError(f"game {idx}: {key} {int(g.get(key, 0)):#x} plays other rule bits than the rows")
            if g.get("us_merged_influence") or g.get("ussr_merged_influence"):
                raise ValueError(f"game {idx} was played in the merged-influence view; the rows replay E4")
            w = g.get("winner", "DRAW")
            out.append(Game(idx, int(g["seed"]), 1 if w == "US" else (-1 if w == "USSR" else 0),
                            np.asarray([int(a["flat_action"]) for a in g["actions"]], dtype=np.int16)))
            if limit is not None and len(out) >= limit:
                break
    return out


#: Per-row label fields: name -> (dtype, width).
LABELS: Dict[str, Tuple[Any, int]] = {
    "game": (np.int64, 1), "step": (np.int32, 1), "kind": (np.int8, 1), "us": (np.int8, 1),
    "win": (np.float32, 1), "action": (np.int16, 1), "card": (np.int16, 1), "use": (np.int16, 1),
    "turn": (np.int8, 1), "ar": (np.int8, 1), "phase": (np.int8, 1), "dt": (np.int8, 1),
    "count": (np.int16, 1), "hand": (np.uint8, 110), "mask": (np.uint8, ACTIONS),
}


def _empty(n: int) -> Dict[str, np.ndarray]:
    out = {k: np.zeros((n,) if w == 1 else (n, w), dtype=dt) for k, (dt, w) in LABELS.items()}
    out["obs"] = np.zeros((n, WIDTH_ALL), dtype=np.float32)
    return out


def _round(x: np.ndarray) -> np.ndarray:
    return np.rint(x).astype(np.int64)


class ReplayError(RuntimeError):
    """A recorded game that does not replay on this engine: never trained on (invariant 13)."""


def replay_rows(games: Sequence[Game], envs: int = 256) -> Iterator[Dict[str, np.ndarray]]:
    """Every row of `games`, a runner step at a time (a dict of arrays, `LABELS` plus `obs`), replayed `envs` games
    at a time. Raises `ReplayError` on any recorded action outside the mask, a game that ends before its record does,
    or one still running after it."""
    n = max(1, min(int(envs), len(games)))
    runner = ts.VectorizedBatchRunner(n, 1)
    runner.set_obs_features([FEATURES_ALL] * n, [FEATURES_ALL] * n)
    slot: List[Optional[Game]] = [None] * n
    pos = np.zeros(n, dtype=np.int64)
    nxt = 0

    def load(i: int) -> None:
        nonlocal nxt
        if nxt < len(games):
            g = games[nxt]
            nxt += 1
            runner.reset_game(i, g.seed)
            slot[i] = g
            pos[i] = 0
            if bool(runner.get_terminals()[i]) and len(g.actions):
                raise ReplayError(f"game {g.index} (seed {g.seed}) is over before its first recorded action")
        else:
            slot[i] = None

    for i in range(n):
        load(i)
    choices = np.zeros(n, dtype=np.uint8)
    hands = np.zeros((n, 110), dtype=np.uint8)
    while any(s is not None for s in slot):
        obs = np.asarray(runner.get_observations())
        masks = np.asarray(runner.get_action_masks())
        players = np.asarray(runner.get_decision_players())
        runner.get_opponent_targets_into(choices, hands)
        active = np.asarray([s is not None for s in slot])
        idx = np.flatnonzero(active)
        acts = np.zeros(n, dtype=np.int64)
        for i in idx:
            g = slot[i]
            assert g is not None
            if pos[i] >= len(g.actions):
                raise ReplayError(f"game {g.index} (seed {g.seed}) is still running after its {len(g.actions)} "
                                  "recorded actions: the engine is not the one that generated it")
            a = int(g.actions[pos[i]])
            if players[i] == 0 or not (0 <= a < ACTIONS) or masks[i, a] == 0:
                raise ReplayError(f"game {g.index} (seed {g.seed}) desynchronised at decision {int(pos[i])}: "
                                  f"action {a} is not legal on replay")
            acts[i] = a
        dt = np.argmax(obs[idx, DECISION_TYPE:DECISION_TYPE + 8], axis=1)
        g_turn = _round(obs[idx, GLOBAL_OFFSET + 6] * 10)
        g_ar = _round(obs[idx, GLOBAL_OFFSET + 7] * 8)
        g_phase = _round(obs[idx, GLOBAL_OFFSET + 9] * 6)
        count = _round(obs[idx, RECORD_COUNT] * 192)
        us = (players[idx] == 1).astype(np.int8)
        outcome = np.asarray([slot[i].outcome_us for i in idx], dtype=np.float32)  # type: ignore[union-attr]
        sign = np.where(us == 1, 1.0, -1.0).astype(np.float32)
        own = _empty(len(idx))
        own["obs"][:] = obs[idx, :WIDTH_ALL]
        own["game"][:] = [slot[i].index for i in idx]  # type: ignore[union-attr]
        own["step"][:] = pos[idx]
        own["kind"][:] = KIND_OWN
        own["us"][:] = us
        own["win"][:] = outcome * sign
        own["action"][:] = acts[idx]
        own["card"][:] = -1
        own["use"][:] = -1
        own["turn"][:], own["ar"][:], own["phase"][:], own["dt"][:] = g_turn, g_ar, g_phase, dt
        own["count"][:] = count
        own["hand"][:] = hands[idx]
        own["mask"][:] = masks[idx, :ACTIONS]
        parts = [own]
        opp_j = [j for j, i in enumerate(idx) if choices[i] or dt[j] == SELECT_PLAY_MODE]
        if opp_j:
            opp = _empty(len(opp_j))
            for r, j in enumerate(opp_j):
                i = int(idx[j])
                st = runner.get_state(i)
                other = ts.Player.USSR if players[i] == 1 else ts.Player.US
                opp["obs"][r] = observe(st, other, FEATURES_ALL)
                a = int(acts[i])
                if choices[i]:
                    opp["kind"][r] = KIND_OPP_CARD
                    opp["card"][r] = a if a < 110 else PASS
                    opp["use"][r] = -1
                else:
                    if PLAY_MODE_OFFSET <= a < PLAY_MODE_OFFSET + PLAY_MODES:
                        use = a - PLAY_MODE_OFFSET
                    elif a == CONFIRM_DONE:
                        use = DECLINE
                    elif a == UN_INTERVENTION_ACTION:
                        use = UN_INTERVENTION
                    else:
                        raise ReplayError(f"play-mode decision answered by flat action {a}")
                    opp["kind"][r] = KIND_OPP_USE
                    opp["card"][r] = -1
                    opp["use"][r] = use
                opp["hand"][r] = obs[i, CARD_OFFSET + SLOT_MY_HAND:CARD_OFFSET + 110 * CARD_FEATURES:CARD_FEATURES] > 0.5
            sel = np.asarray(opp_j)
            opp["game"][:] = own["game"][sel]
            opp["step"][:] = own["step"][sel]
            opp["us"][:] = 1 - us[sel]
            opp["win"][:] = -own["win"][sel]
            opp["action"][:] = acts[idx[sel]]
            opp["turn"][:], opp["ar"][:], opp["phase"][:], opp["dt"][:] = (g_turn[sel], g_ar[sel], g_phase[sel],
                                                                            dt[sel])
            opp["count"][:] = count[sel]
            parts.append(opp)
        yield parts[0] if len(parts) == 1 else {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        res = runner.step_flat_all(acts.tolist())
        terms = runner.get_terminals()
        for i in idx:
            g = slot[i]
            assert g is not None
            if not res[i]:
                raise ReplayError(f"game {g.index}: the engine refused action {int(acts[i])} its own mask offered")
            pos[i] += 1
            if terms[i]:
                if pos[i] != len(g.actions):
                    raise ReplayError(f"game {g.index} (seed {g.seed}) ended after {int(pos[i])} of its "
                                      f"{len(g.actions)} recorded actions")
                load(int(i))


# ----------------------------------------------------------------------------------------------- the parallel stream

#: A slab field: (file, numpy dtype name, shape (slabs, rows, ...)). The slabs are memory-mapped files (the page
#: cache), not /dev/shm, which a container may keep at 64 MB.
SlabSpec = Dict[str, Tuple[str, str, Tuple[int, ...]]]


def _open_slabs(spec: SlabSpec, mode: str) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for k, (f, dt, shape) in spec.items():
        out[k] = cast(np.ndarray, np.memmap(f, dtype=np.dtype(dt), mode=cast(Any, mode), shape=shape))
    return out


def _worker(path: str, split: Optional[str], shard: int, shards: int, limit: Optional[int], envs: int,
            epochs: int, seed: int, spec: SlabSpec, free_q: Any, full_q: Any) -> None:
    """One worker: its shard's games replayed epoch after epoch (shuffled per epoch by `seed`), rows written into the
    shared slabs; (slab, rows) on `full_q` per filled slab, None at the end, ("error", text) on failure."""
    try:
        torch.set_num_threads(1)
        games = read_games(path, split, shard, shards, None if limit is None else max(1, limit // shards))
        rng = np.random.default_rng([max(0, seed), shard])
        views = _open_slabs(spec, "r+")
        rows_per = int(views["obs"].shape[1])
        cur: Optional[int] = None
        fill = 0
        for _ in range(int(epochs)):
            order = [games[i] for i in rng.permutation(len(games))] if seed >= 0 else games
            for chunk in replay_rows(order, envs):
                at = 0
                m = len(chunk["kind"])
                while at < m:
                    if cur is None:
                        cur = int(free_q.get())
                        fill = 0
                    k = min(m - at, rows_per - fill)
                    for name, v in views.items():
                        v[cur, fill:fill + k] = chunk[name][at:at + k]
                    fill += k
                    at += k
                    if fill == rows_per:
                        full_q.put((cur, fill))
                        cur = None
        if cur is not None and fill:
            full_q.put((cur, fill))
        full_q.put(None)
    except Exception as e:   # noqa: BLE001 -- carried to the parent, which raises it
        full_q.put(("error", f"worker {shard}: {type(e).__name__}: {e}"))


class HistoryRowStream:
    """Rows from `workers` processes (each a shard of the games, `envs` in flight), in slabs of `slab_rows`.

    `batches(batch, buffer_rows)` draws shuffled batches from a buffer of `buffer_rows` rows: every row is drawn
    exactly once, the slots it frees refilled from the workers (`seed` >= 0 also shuffles each worker's games per
    epoch). `chunks()` yields the rows as they come, for evaluation (the order is the workers' interleaving; every
    row exactly once)."""

    def __init__(self, path: str, split: Optional[str], *, workers: int = 4, envs: int = 256,
                 epochs: int = 1, seed: int = 0, limit: Optional[int] = None, slab_rows: int = 2048,
                 slabs_per_worker: int = 3) -> None:
        self.path, self.split = path, split
        self.workers, self.envs, self.epochs, self.seed, self.limit = int(workers), int(envs), int(epochs), int(seed), limit
        self.slab_rows = int(slab_rows)
        self.n_slabs = max(2, int(slabs_per_worker)) * max(1, self.workers)

    def _slabs(self, folder: str) -> SlabSpec:
        spec: SlabSpec = {"obs": (os.path.join(folder, "obs.f32"), "float32", (self.n_slabs, self.slab_rows, WIDTH_ALL))}
        for k, (dt, w) in LABELS.items():
            shape = (self.n_slabs, self.slab_rows) if w == 1 else (self.n_slabs, self.slab_rows, w)
            spec[k] = (os.path.join(folder, f"{k}.bin"), np.dtype(dt).name, shape)
        for f, dt, shape in spec.values():
            cast(Any, np.memmap(f, dtype=np.dtype(dt), mode="w+", shape=shape)).flush()
        return spec

    def chunks(self) -> Iterator[Dict[str, np.ndarray]]:
        if self.workers <= 0:
            games = read_games(self.path, self.split, 0, 1, self.limit)
            yield from replay_rows(games, self.envs)
            return
        folder = tempfile.mkdtemp(prefix="history_slabs_", dir=_slab_root())
        spec = self._slabs(folder)
        slabs = _open_slabs(spec, "r+")
        ctx = mp.get_context("spawn")
        free_q, full_q = ctx.Queue(), ctx.Queue()
        for s in range(self.n_slabs):
            free_q.put(s)
        procs = [ctx.Process(target=_worker, daemon=True,
                             args=(self.path, self.split, w, self.workers, self.limit, self.envs, self.epochs,
                                   self.seed, spec, free_q, full_q)) for w in range(self.workers)]
        for p in procs:
            p.start()
        done = 0
        try:
            while done < self.workers:
                try:
                    item = full_q.get(timeout=600)
                except queue.Empty:
                    raise RuntimeError("history rows: no slab from any worker in 600 s") from None
                if item is None:
                    done += 1
                    continue
                if isinstance(item[0], str):
                    raise ReplayError(str(item[1]))
                s, m = item
                out = {k: np.array(v[s, :m]) for k, v in slabs.items()}
                free_q.put(s)
                yield out
        finally:
            for p in procs:
                if p.is_alive():
                    p.terminate()
                p.join(timeout=10)
            del slabs
            shutil.rmtree(folder, ignore_errors=True)

    def batches(self, batch: int, buffer_rows: int, rng_seed: int = 0) -> Iterator[Dict[str, torch.Tensor]]:
        """Shuffled batches of `batch` rows (CPU tensors), from a buffer of `buffer_rows` rows: filled first, then each
        drawn batch's slots refilled from the stream; the buffer's remainder is drained at the end."""
        if buffer_rows < batch:
            raise ValueError(f"the shuffle buffer ({buffer_rows}) must hold at least a batch ({batch})")
        rng = np.random.default_rng(rng_seed)
        buf: Dict[str, np.ndarray] = {}
        filled = 0
        source = self.chunks()

        def take(rows: Dict[str, np.ndarray], at: np.ndarray) -> None:
            for k, v in rows.items():
                if k not in buf:
                    buf[k] = np.zeros((buffer_rows,) + v.shape[1:], dtype=v.dtype)
                buf[k][at] = v

        pending: Optional[Dict[str, np.ndarray]] = None
        for chunk in source:
            m = len(chunk["kind"])
            if filled < buffer_rows:
                k = min(m, buffer_rows - filled)
                take({n: v[:k] for n, v in chunk.items()}, np.arange(filled, filled + k))
                filled += k
                if k == m:
                    continue
                chunk = {n: v[k:] for n, v in chunk.items()}
                m = len(chunk["kind"])
            pending = chunk if pending is None else {n: np.concatenate([pending[n], chunk[n]]) for n in chunk}
            while len(pending["kind"]) >= batch:
                pick = rng.choice(buffer_rows, size=batch, replace=False)
                yield {n: torch.from_numpy(v[pick]) for n, v in buf.items()}
                take({n: v[:batch] for n, v in pending.items()}, pick)
                pending = {n: v[batch:] for n, v in pending.items()}
        # The end: the buffer's rows and any still pending, each drawn once, in batches of `batch` (the last smaller).
        rest = {n: v[:filled] for n, v in buf.items()}
        if pending is not None and len(pending["kind"]):
            rest = {n: np.concatenate([rest[n], pending[n]]) for n in rest}
        order = rng.permutation(len(rest["kind"])) if rest else np.zeros(0, dtype=np.int64)
        for lo in range(0, len(order), batch):
            pick = order[lo:lo + batch]
            yield {n: torch.from_numpy(v[pick]) for n, v in rest.items()}


def _slab_root() -> str:
    """The slabs' folder: the shared data tree's cache (large files live only under data/)."""
    root = data_path("cache", "history_slabs")
    os.makedirs(root, exist_ok=True)
    return root


def env_threads() -> int:
    """The CPU threads a stream may use: `TS_HISTORY_WORKERS`, else 4 (the fits run beside other jobs)."""
    return int(os.environ.get("TS_HISTORY_WORKERS", "4"))
