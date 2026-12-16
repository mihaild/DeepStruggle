"""A rollout root: the network's top moves, each played out in many sampled worlds, then a cautious choice.

The Ataraxos recipe for Stratego (Sokota et al., 2025) at test time: sample possible worlds, run
depth-limited rollouts by the network from each candidate move, average, and move the policy only as
far as the evidence carries it. Here, at one decision:

1. **Candidates.** The network's `k` most probable legal moves (the search bank found the better
   move inside the top 4 for ~92% of the network's errors).
2. **Worlds.** `worlds` independent draws of the mover's unseen cards and of the dice. Every
   candidate is played in every world, so two candidates' values in one world share the cards and
   the dice: differences are paired.
3. **Rollouts.** After the candidate, the network plays both sides greedily through `horizon`
   action-round boundaries (0: none -- the critic reads the position the move leads to), then the
   critic reads the leaf from the mover's side; a finished game counts its result. A rollout move
   that ends the game against its own player on the spot is replaced by that player's next-best
   move, so a candidate is not credited with an opponent's blind suicide.
4. **Choice** (`rule`): `argmax` -- the best mean value; `z<x>` -- the best mean value only if its
   paired lead over the network's own move is at least x standard errors, else the network's move;
   `kl<t>` -- argmax of log pi(a) + Q(a) / t over the candidates, one mirror-descent step from the
   network's policy (Q the mover's value in [-1, 1]).

The defaults are the measured player, `rollout:<ckpt>:4:16:4:z2`
(research/log/E7_search_depth_and_value.md section 4). The budget is network rows: k x worlds x
(1 + rollout steps) plus the root. Honest: candidates come from the real position, values only from
sampled worlds. A world where a candidate is illegal (The Cambridge Five can change the legal set)
is dropped for every candidate of that position.

Racing (`race`, off by default): every candidate is played on the first `race` worlds; a challenger
whose paired lead over the network's move is then below 0 leaves the race, and the other
`worlds - race` worlds are played only by the network's move and the challengers left. The choice reads
those over all the worlds. Offline, racing 16 of 32 gained as much over the network's move as every
candidate on all 32 (-0.002 +- 0.002 x100 a decision on held-out worlds, departing as often) at ~83%
of the playouts; in games, `4:64:...:race16` plays as 4:64 for ~1.5x the time of 4:32
(research/log/E7_rollout_race.md). A survivor's statistics include the worlds that kept it in the race,
so its lead reads a little high; a rollout teacher, whose targets read them, is never raced.

Everything but the network calls is C++ shared with the browser (bindings/rollout_batch.hpp):
`ts.rollout_candidates` picks step 1 from the root's logits, `ts.RolloutBatch` is steps 2 and 3,
and `ts.rollout_decide` is step 4 with the statistics it reports. This file is the loop that feeds
the network's logits and values in -- the same loop web/ui/src/analysis/rollout.ts runs with
onnxruntime -- so the two searchers cannot drift apart in anything but the network's arithmetic.

On a GPU the plies and leaf reads go through `_ExactPlies` (2026-12-09): coded observations, the side split on the
host and CUDA graphs at the eager batch sizes, a ply's chunks pipelined -- the eager forward's rows bit for bit. With
the C++ side's own savings (bindings/AGENTS.md, RolloutBatch), the 4:64 race16 root played a 64-game match 2.6x
faster (281 -> 109 s) and searched 6.6x the positions a second in a 512-game one (53 -> 347), the same games either
way (`:eager` in a spec plays the plain forward). `cuda_graphs` (`:graphs`) is the older, padded and inexact option.
One process with every game is the fastest way to play a match now: each process starts its own graphs and OpenMP
teams, and splitting a match over `--part`s made it slower.
"""
from __future__ import annotations

import os
import random
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

import ts_engine as ts
from ai.models.head_registry import is_side_split
from ai.models.ladder_net import I_AM_US_GLOBAL, SIDE_ROW_FNS, LadderNet, play_obs
from ai.search.belief import BeliefTracker
from ai.search.gumbel_root import sigma_completed
from ai.search.pimcts import acting_player
from bindings.action_encoder import ActionEncoder
from bindings.ts_env import legal_mask, model_obs_features, observe, seat_decider, seat_tree

#: A playout that has not met its horizon in this many plies is an error, not a leaf: reading an
#: unfinished rollout where it stands would value it silently at a depth nobody asked for.
_MAX_ROLLOUT_STEPS = 400
#: Rows per network call.
_ROWS = 4096


#: Where a playout stops (the engine's `rollout::Stop`): after `horizon` action-round boundaries (the
#: measured root), at the end of the decision's turn, or at the later or the earlier of the two.
STOPS = ("boundaries", "turn", "later", "earlier", "predeal", "earlier_predeal")

#: Whose side a leaf's critic is read from (the engine's `rollout::Leaf`): the root mover's at every leaf
#: (the measured root), or the leaf's decider's -- the side the critic is trained on -- negated into the
#: mover's frame where that is the opponent (P33, research/log/P33_diagnostics.md), or -- `own` -- played on
#: past the stop to the root mover's next decision and read there from its side.
#:
#: Per-side networks (--ladder-side-nets / --ladder-side-heads; owner, 2026-11-26): every playout ply is played by
#: the network of the side that moves there (each row is observed from its decider's side, which routes it to that
#: side's network), and "mover" and "own" read every leaf with the root mover's own critic from its own side -- the
#: search never reads the other side's critic. "decider" does: a leaf the opponent decides is the opponent's critic,
#: negated into the mover's frame, so it is refused for such a network (`check_leaf_side`); "own" is its per-side
#: counterpart (the leaf on the critic's training distribution, read by the mover's own critic).
LEAF_SIDES = ("mover", "decider", "own")


def check_leaf_side(model: Any, leaf_side: str) -> None:
    """Refuse `leaf_side="decider"` for a per-side network: it would value the mover's candidates with the other
    side's critic wherever the other side decides at the leaf."""
    if leaf_side == "decider" and model is not None and is_side_split(model):
        raise ValueError("leaf=decider reads a leaf the opponent decides with the opponent's critic, negated; this "
                         "network has one critic per side (--ladder-side-nets / --ladder-side-heads), whose values "
                         "are never compared across sides -- read the leaves with leaf=own (or mover)")


@dataclass
class RolloutConfig:
    k: int = 4
    worlds: int = 16
    horizon: int = 4            # action-round boundaries (read by every stop but "turn")
    rule: str = "z2"
    seed: int = 0
    stop: str = "boundaries"    # one of STOPS
    leaf_side: str = "mover"    # one of LEAF_SIDES
    #: Play the playouts' forwards (every ply, and the leaf reads) through CUDA graphs. Opt-in: a
    #: graph's batch is padded, and a row's value can move by ~1e-7 with the batch size (the Gumbel
    #: searcher's measurement), so the search is not bit-identical to the eager one. What it buys is
    #: the time to launch ~20 small kernels per ply on the one thread every ply waits for.
    cuda_graphs: bool = False
    #: Keyed chance (bindings/keyed_chance.hpp): each world's dice and deals tied to the situation they
    #: are drawn in, so its candidates draw alike wherever they reach the same one -- a tighter paired
    #: lead for the same worlds. The measured root shares one dice stream per world instead.
    keyed: bool = False
    #: Keyed chance with the situation's player fields narrowed to a byte (bindings/keyed_chance.hpp's
    #: keyed2); implies keyed. `keyed` alone keeps the original packing, in which a USSR side hides
    #: the turn from the key, so every keyed player measured before keyed2 stays what it was.
    keyed2: bool = False
    #: Keyed chance with any side in a player field packed as all ones (bindings/keyed_chance.hpp's
    #: keyedsym): keyed's USSR accident on both sides -- neither side's draws see the turn or action
    #: round, so a coup now and a coup later roll alike -- the sides keyed apart by their own word.
    #: Implies keyed; exclusive with keyed2.
    keyedsym: bool = False
    #: keyedev (bindings/keyed_chance.hpp's `ev`): each chance event keyed by itself -- a die by its kind,
    #: target, roller, turn and occurrence this turn (not the card, Ops or action round), a random pick by card
    #: priority, a deal by card priority per deal epoch -- so candidates meet the same dice and cards wherever
    #: the event is the same. Implies keyed; exclusive with keyed2 and keyedsym.
    keyedev: bool = False
    #: The oracle's worlds: the opponent's true hand kept, only the draw deck reshuffled. Not a
    #: deployable player -- the ceiling on what a belief over the opponent's hand could give the root.
    oracle: bool = False
    #: P35 3b: the worlds dealt from the policy-likelihood belief over the opponent's hand
    #: (ai/search/belief.py) with this many importance-sampled hands; 0 = uniform redeals. Needs the
    #: tournament's game hooks (`RolloutRootAgent.observe`), since the belief reads the opponent's moves.
    belief: int = 0
    #: Count every candidate's horizon from the end of the mover's own action round
    #: (rollout_batch.hpp's Config::aligned). Off: a candidate that leaves choices inside the round
    #: counts the round's end and is read an action round before one that ends it (2026-10-19); the
    #: headline is one boundary however its events resolve.
    aligned: bool = False
    #: Space Race box 4 (rollout_batch.hpp's Config::box4): at the headline choice of the side holding Man
    #: in Space alone, the opponent's headline -- chosen first and revealed -- stays in every world (and
    #: in every belief hand). Off: the world forgets it and asks it again.
    box4: bool = False
    #: Race the worlds: every candidate on the first `race`, then the rest for the network's move and the
    #: challengers whose paired lead over it is not below 0 (RolloutBatch.race). 0: every candidate on
    #: every world, as every rollout player measured before it.
    race: int = 0
    #: P64 (owner, 2026-12-08): at a headline card choice (`is_headline_choice`) play a card sampled from the
    #: network's own policy at temperature 1 instead of the root's pick. The root still runs there -- its pick is
    #: logged beside the sample (RolloutRootAgent.headline_log) and its generator advances as it would without the
    #: option -- so every other decision is the root's exactly. The draw is keyed by the game's own rng_state, the
    #: turn and the side (`headline_sample_draw`), so a game replays the same draw however it is batched or sharded.
    headline_sample: bool = False
    #: Play the playouts' plies through the plain eager forward (`RolloutRoot._net`) instead of `_ExactPlies` -- the
    #: same rows bit for bit, several times slower; spec field `eager`. For a comparison, or a GPU where a captured
    #: graph ever differed from the eager forward (_ExactPlies raises then).
    eager: bool = False


@dataclass(frozen=True)
class _CapturedGraph:
    """One captured batch size: the graph, its input buffers and its output tensors."""
    graph: Any                        # torch.cuda.CUDAGraph
    obs: torch.Tensor
    masks: torch.Tensor
    logits: torch.Tensor
    values: torch.Tensor


class _GraphedForward:
    """A network's logits and values as CUDA graphs, one per padded batch size, in one memory pool --
    the rollout root's playout plies and leaf reads, which are many small forwards on one thread.
    Batch sizes are padded to a power of two from 64 (to multiples of 1,024 above 4,096), so a game's
    worth of plies captures a handful of graphs. Rows are independent in these networks: the padding
    rows do not touch the real ones."""

    def __init__(self, model: Any, device: torch.device) -> None:
        self.model = model
        self.device = device
        self.pool: Optional[Any] = None
        self.graphs: Dict[int, _CapturedGraph] = {}

    @staticmethod
    def bucket(k: int) -> int:
        if k <= 4096:
            n = 64
            while n < k:
                n *= 2
            return n
        return -(-k // 1024) * 1024

    def _capture(self, n: int, width: int) -> _CapturedGraph:
        obs = torch.zeros((n, width), dtype=torch.float32, device=self.device)
        masks = torch.zeros((n, ActionEncoder.FLAT_ACTION_SIZE), dtype=torch.uint8, device=self.device)
        masks[:, 0] = 1                       # a padding row never has an empty mask
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(2):                # warm-up outside the capture, as CUDA graphs require
                self.model(obs, masks)
        torch.cuda.current_stream(self.device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool), torch.no_grad():
            lg, v, _ = self.model(obs, masks)
            logits = lg.float()
            values = v.float().reshape(-1)
        if self.pool is None:
            self.pool = graph.pool()
        entry = _CapturedGraph(graph, obs, masks, logits, values)
        self.graphs[n] = entry
        return entry

    def __call__(self, obs: np.ndarray, masks: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        k = int(obs.shape[0])
        n = self.bucket(k)
        g = self.graphs.get(n) or self._capture(n, int(obs.shape[1]))
        g.obs[:k].copy_(torch.from_numpy(obs))
        g.masks[:k].copy_(torch.from_numpy(masks))
        g.graph.replay()
        return g.logits[:k].cpu().numpy(), g.values[:k].cpu().numpy()


#: _ExactPlies' graph cap per network (each ~0.5-0.7 MB of device memory) and the free device memory it leaves.
_MAX_GRAPHS = 3000
_MIN_FREE_BYTES = 2 << 30


class _ExactPlies:
    """The playout plies' network calls, bit for bit the eager `RolloutRoot._net`'s, at a fraction of its cost.

    Where the time went (a 64-game match of the 4:64 race16 root, ~1,000 rows a ply): uploading each ply's float
    observations from pageable memory (~15 KB a row), launching the side-split network's ~180 small kernels one by one
    from Python, and the routing's host sync. Here:

    * the rows' observations come from C++ as one-byte codes (`RolloutBatch.fill_live_codes`, `ts.ObsCodebook`: the
      observation takes a few dozen distinct values), into pinned buffers, a quarter of the bytes, and are decoded on
      the GPU by a table lookup -- exactly the floats fill_live writes;
    * the side split is the host's: C++ lists each chunk of `_ROWS` rows US first, then USSR, each in order --
      `LadderNet._routed`'s own index_select order -- so no nonzero() sync, and each side's network runs at exactly
      the batch size it runs at eagerly;
    * each (side, batch size) is captured as a CUDA graph at that exact size, from its second occurrence on. A
      graph at the eager batch size launches the same kernels on the same shapes: its rows are the eager rows bit for
      bit (checked at every capture against an eager run of the same rows, which raises on any difference). A size
      seen once runs eagerly. Padding to fewer sizes would not be exact: the kernels cuBLAS picks change with the
      batch size, and a row's logits with them (~1e-5). A graph holds ~0.5-0.7 MB of device memory, so at most
      `_MAX_GRAPHS` are kept, for the most used sizes, and none is captured below `_MIN_FREE_BYTES` of free device
      memory (a 512-game match uses ~6,500 sizes a side; 3,000 graphs a side run it ~3% slower than all of them).

    Networks with per-side heads only (--ladder-side-heads) split inside the trunk's output on the device, so they
    keep the codes and the host split but run eagerly; so does any network that is not a LadderNet.
    """

    def __init__(self, model: Any, device: torch.device, width: int, max_graphs: int = _MAX_GRAPHS,
                 capture_at: int = 2, min_free_bytes: int = _MIN_FREE_BYTES) -> None:
        self.model = model
        #: The graphs kept, for the most used sizes (`_admit`). A graph costs ~0.5-0.7 MB of device memory of its own
        #: (its executable's kernel nodes, outside torch's allocator); a 512-game match sees ~6,500 sizes a side.
        self.max_graphs = max_graphs
        #: No capture while the device has less free memory than this: the size then runs eagerly (and the cap
        #: drops to the graphs held), so a searcher sharing the GPU with a trainer never takes its last memory.
        self.min_free_bytes = min_free_bytes
        self.memory_capped = False
        self.device = device
        self.width = width
        self.capture_at = capture_at
        self.split = isinstance(model, LadderNet) and model.ussr_net is not None and model.ussr_heads is None
        self.graphable = isinstance(model, LadderNet) and model.ussr_heads is None
        #: The side slot (I_AM_US) the C++ listing is checked against; -1 for a network that does not split.
        self.side_slot = int(model.GLOBAL_OFFSET + I_AM_US_GLOBAL) if self.split else -1
        #: The codes of the current ply (or leaf read). A fresh book every call: a book holds 256 values, and the
        #: observations' values grow over a long match (the uncapped deficit slots, counts) -- a 64-game match sees
        #: ~120 -- while one ply's rows hold far fewer. A ply that ever held more raises, never codes wrongly.
        self.book = ts.ObsCodebook()
        #: The most values one call's book held: how far from the 256 limit the plies run.
        self.book_peak = 0
        self.table = torch.zeros(256, dtype=torch.float32, device=device)
        self.table_size = 0
        self.cap = 0
        self.h_codes = self.h_masks = self.h_logits = self.h_values = torch.zeros(0)
        parts = 2 if self.split else 1
        self.d_codes = [torch.zeros((_ROWS, width), dtype=torch.uint8, device=device) for _ in range(parts)]
        self.d_masks = [torch.zeros((_ROWS, ActionEncoder.FLAT_ACTION_SIZE), dtype=torch.uint8, device=device)
                        for _ in range(parts)]
        #: Each part's logits, written by its graphs (a graph keeps no outputs of its own, so it holds no memory
        #: between replays but its intermediates', which the pool shares among all of them).
        self.d_logits = [torch.zeros((_ROWS, ActionEncoder.FLAT_ACTION_SIZE), dtype=torch.float32, device=device)
                         for _ in range(parts)]
        self.graphs: Dict[Tuple[int, int], Any] = {}      # (part, rows) -> torch.cuda.CUDAGraph
        #: Calls per (part, rows), graphed or not: what the cap keeps graphs for.
        self.seen: Dict[Tuple[int, int], int] = {}
        self._victim: Optional[Tuple[int, int]] = None
        self.evictions = 0
        self.pool: Optional[Any] = None
        #: Every capture on this one stream: the caching allocator reuses a freed block only on the stream it was
        #: allocated on, so a stream per capture would keep every graph's intermediates apart (out of memory).
        self.capture_stream = torch.cuda.Stream(device=device)
        #: Every other call on this searcher's own stream, not the default one: the two searchers of a tournament
        #: (one thread each) then overlap on the GPU -- one's copies beside the other's kernels -- instead of queueing
        #: behind each other on the default stream.
        self.stream = torch.cuda.Stream(device=device)
        self.warm: set[int] = set()
        #: Chunks whose values overflowed a codebook and went through the float path (exact, slower).
        self.overflows = 0
        self.captures = self.replays = self.eager = 0

    def _grow(self, n: int) -> None:
        if n <= self.cap:
            return
        cap = max(n, 2 * self.cap, 1024)
        self.h_codes = torch.zeros((cap, self.width), dtype=torch.uint8).pin_memory()
        self.h_masks = torch.zeros((cap, ActionEncoder.FLAT_ACTION_SIZE), dtype=torch.uint8).pin_memory()
        self.h_logits = torch.zeros((cap, ActionEncoder.FLAT_ACTION_SIZE), dtype=torch.float32).pin_memory()
        self.h_values = torch.zeros(cap, dtype=torch.float32).pin_memory()
        self.cap = cap

    def _part_forward(self, part: int, m: int, floats: Optional[torch.Tensor] = None
                      ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Part `part`'s network (its side's under a side split, else the whole network) on rows [0, m) of its
        device buffers -- the computation the eager forward runs on those rows at batch size m. `floats`: the rows'
        observations as floats on the device, in place of the coded buffer (a chunk whose values overflowed)."""
        net = self.model
        if floats is None:
            codes = self.d_codes[part][:m]
            # The decode is a gather from the 256-entry table: exactly the floats C++ coded. int32 indices: half the
            # bytes of the int64 that plain indexing would widen every code to.
            obs = play_obs(net, self.table.index_select(0, codes.reshape(-1).int()).view(m, self.width))
        else:
            obs = play_obs(net, floats)
        masks = self.d_masks[part][:m]
        if self.split:
            lg, v, _ = net.side_forward(part, SIDE_ROW_FNS["forward"], obs, masks)
        else:
            lg, v, _ = net(obs, masks)
        return lg.float(), v.float().reshape(-1)

    def _capture(self, part: int, m: int) -> Any:
        """A CUDA graph of `_part_forward(part, m)` writing its logits into `d_logits[part][:m]` -- verified against
        the eager forward of the same rows before it is used."""
        cur = torch.cuda.current_stream(self.device)
        side = self.capture_stream
        side.wait_stream(cur)
        if part not in self.warm:
            with torch.cuda.stream(side), torch.no_grad():
                self._part_forward(part, m)           # warm-up outside a capture, as CUDA graphs require
            self.warm.add(part)
        graph = torch.cuda.CUDAGraph()
        # thread_local: the other searcher of a tournament keeps running eagerly on its own thread meanwhile.
        with torch.cuda.stream(side), torch.no_grad():
            graph.capture_begin(pool=self.pool, capture_error_mode="thread_local")
            try:
                self.d_logits[part][:m].copy_(self._part_forward(part, m)[0])
            finally:
                graph.capture_end()
        cur.wait_stream(side)
        if self.pool is None:
            self.pool = graph.pool()
        # Proof, at every capture: the graph's rows are the eager forward's, bit for bit.
        graph.replay()
        with torch.no_grad():
            eager = self._part_forward(part, m)[0]
        if not torch.equal(self.d_logits[part][:m], eager):
            raise RuntimeError(f"rollout root: a CUDA graph of part {part} at batch size {m} computes other logits than "
                               "the eager forward; play this root with :eager")
        self.captures += 1
        return graph

    def _admit(self, key: Tuple[int, int]) -> bool:
        """Whether size `key` may be captured now. Under the cap, yes -- unless the device is short of memory, which
        drops the cap to the graphs held (`memory_capped`). At the cap the least used graph is evicted for a size
        used more than twice as often (so the graphs settle on the frequent sizes instead of churning); else no, and
        the size runs eagerly."""
        if len(self.graphs) < self.max_graphs:
            if torch.cuda.mem_get_info(self.device)[0] >= self.min_free_bytes:
                return True
            self.max_graphs = len(self.graphs)
            self.memory_capped = True
        if not self.graphs:
            return False
        victim = self._victim
        if victim is None or victim not in self.graphs:
            victim = min(self.graphs, key=self.seen.__getitem__)
            self._victim = victim
        if self.seen[key] <= 2 * self.seen[victim]:
            return False
        del self.graphs[victim]
        self._victim = None
        self.evictions += 1
        if not self.graphs:
            self.pool = None           # a pool no graph holds any more is gone: the next capture starts its own
        return True

    def _run(self, part: int, m: int, out: torch.Tensor) -> None:
        """Rows [0, m) of part `part`'s device buffers through its network, logits copied into `out` (pinned)."""
        key = (part, m)
        if self.graphable:
            seen = self.seen.get(key, 0) + 1
            self.seen[key] = seen
            g = self.graphs.get(key)
            if g is not None:
                g.replay()
                self.replays += 1
                out.copy_(self.d_logits[part][:m], non_blocking=True)
                return
            if seen >= self.capture_at and self._admit(key):
                self.graphs[key] = self._capture(part, m)
                out.copy_(self.d_logits[part][:m], non_blocking=True)
                return
        with torch.no_grad():
            lg, _v = self._part_forward(part, m)
        self.eager += 1
        out.copy_(lg, non_blocking=True)

    def _new_book(self) -> None:
        self.book_peak = max(self.book_peak, int(self.book.size()))
        self.book = ts.ObsCodebook()
        self.table_size = 0

    def _parts(self, n: int, us_rows: Sequence[int]) -> List[Tuple[int, int, int]]:
        """(part, first row, rows) of each network call over a listing of n rows -- the eager forward's: per chunk
        of _ROWS rows, the US rows and then the USSR rows under a side split, else the chunk whole."""
        if not self.split:
            return [(0, lo, min(_ROWS, n - lo)) for lo in range(0, n, _ROWS)]
        parts = []
        for c, u in enumerate(us_rows):
            lo, hi = c * _ROWS, min(n, (c + 1) * _ROWS)
            parts += [(0, lo, int(u)), (1, lo + int(u), hi - lo - int(u))]
        return [p for p in parts if p[2]]

    def _upload(self, part: int, lo: int, m: int) -> None:
        size = int(self.book.size())
        if size != self.table_size:
            # Pinned and asynchronous, so a chunk's new values do not wait for the chunk before it on the GPU (the
            # host allocator keeps the pinned block until the copy has run).
            self.table[:size].copy_(torch.from_numpy(np.asarray(self.book.values())).pin_memory(), non_blocking=True)
            self.table_size = size
        self.d_codes[part][:m].copy_(self.h_codes[lo:lo + m], non_blocking=True)
        self.d_masks[part][:m].copy_(self.h_masks[lo:lo + m], non_blocking=True)

    def play_ply(self, batch: Any) -> None:
        """One ply: the live rows listed by C++ (`list_live`) and stepped by the network's logits, a chunk of _ROWS
        rows at a time and pipelined -- chunk c's rows coded on the CPU while chunk c - 1 is on the GPU, then chunk
        c - 1 stepped while chunk c is -- so that with many rows the engine work hides the network's. The network
        calls are the eager forward's (`_parts`), and the rows are independent, so stepping them chunk by chunk is
        stepping them all at once."""
        self._grow(int(batch.live()))
        chunk = _ROWS if self.split else 0
        self._new_book()
        n, us_rows = batch.list_live(chunk)
        parts = self._parts(n, us_rows)
        pending: List[Tuple[Any, int, int]] = []          # (event, lo, hi) of chunks on the GPU
        for lo in range(0, n, _ROWS):
            hi = min(n, lo + _ROWS)
            if not self._fill_codes(batch, lo, hi, chunk, us_rows):
                self._float_chunk(batch, lo, hi, parts)
                pending.append((None, lo, hi))
                if len(pending) > 1:
                    self._step_chunk(batch, *pending.pop(0))
                continue
            with torch.cuda.stream(self.stream):
                for part, plo, m in parts:
                    if lo <= plo < hi:
                        self._upload(part, plo, m)
                        self._run(part, m, self.h_logits[plo:plo + m])
                done = torch.cuda.Event()
                done.record(self.stream)
            pending.append((done, lo, hi))
            if len(pending) > 1:
                self._step_chunk(batch, *pending.pop(0))
        for p in pending:
            self._step_chunk(batch, *p)
        batch.finish_step()

    def _fill_codes(self, batch: Any, lo: int, hi: int, chunk: int, us_rows: Sequence[int]) -> bool:
        """Listed rows [lo, hi) coded into the pinned buffers; False when they hold more values than a book does (its
        256), the codes then unusable."""
        try:
            batch.fill_listed_codes(self.book, self.h_codes.numpy(), self.h_masks.numpy(), lo, hi, chunk, us_rows,
                                    self.side_slot)
            return True
        except RuntimeError:
            if int(self.book.size()) < 256:
                raise
            return False

    def _float_chunk(self, batch: Any, lo: int, hi: int, parts: Sequence[Tuple[int, int, int]]) -> None:
        """A chunk whose values overflowed the book: its rows' float observations (`fill_listed`, fill_live's) through
        the eager forward, uploaded and run before the next chunk is filled. Exact, only slower; counted in
        `overflows`. The next chunk starts a fresh book."""
        self.overflows += 1
        obs = np.zeros((hi - lo, self.width), dtype=np.float32)
        masks = np.zeros((hi - lo, ActionEncoder.FLAT_ACTION_SIZE), dtype=np.uint8)
        batch.fill_listed(obs, masks, lo, hi)
        with torch.cuda.stream(self.stream), torch.no_grad():
            for part, plo, m in parts:
                if lo <= plo < hi:
                    rows = torch.from_numpy(obs[plo - lo:plo - lo + m]).to(self.device)
                    self.d_masks[part][:m].copy_(torch.from_numpy(masks[plo - lo:plo - lo + m]))
                    lg, _v = self._part_forward(part, m, floats=rows)
                    self.h_logits[plo:plo + m].copy_(lg)
        self.stream.synchronize()
        self._new_book()

    def _step_chunk(self, batch: Any, done: Any, lo: int, hi: int) -> None:
        if done is not None:
            done.synchronize()
        batch.step_range(self.h_logits[lo:hi].numpy(), lo)

    def leaves(self, batch: Any) -> Optional[np.ndarray]:
        """The leaves' values (the eager forward's, in fill_leaves_codes' listing: what `set_leaf_values` reads). Two
        calls a decision at sizes that rarely repeat, so they run eagerly, from the coded rows and the host's split.
        None when the leaves hold more values than a codebook (counted in `overflows`): the caller reads them with
        the plain eager forward."""
        self._grow(int(batch.leaves_pending()))
        self._new_book()
        try:
            n, us_rows = batch.fill_leaves_codes(self.book, self.h_codes.numpy(), self.h_masks.numpy(),
                                                 chunk=_ROWS if self.split else 0, side_slot=self.side_slot)
        except RuntimeError:
            if int(self.book.size()) < 256:
                raise
            self.overflows += 1
            self._new_book()
            return None
        values = self.h_values
        with torch.cuda.stream(self.stream), torch.no_grad():
            for part, lo, m in self._parts(n, us_rows):
                self._upload(part, lo, m)
                _lg, v = self._part_forward(part, m)
                values[lo:lo + m].copy_(v, non_blocking=True)
        self.stream.synchronize()
        return np.ascontiguousarray(values[:n].numpy())


def _stop_kw(cfg: RolloutConfig) -> Dict[str, Any]:
    """The batch's `stop` and `leaf` arguments, each passed only when it is not the default -- so an
    engine build from before they existed still runs the measured root."""
    kw: Dict[str, Any] = {} if cfg.stop == "boundaries" else {"stop": cfg.stop}
    if cfg.leaf_side != "mover":
        kw["leaf"] = cfg.leaf_side
    if cfg.keyed:
        kw["keyed"] = True
    if cfg.keyed2:
        kw["keyed2"] = True
    if cfg.keyedsym:
        kw["keyedsym"] = True
    if cfg.keyedev:
        kw["keyedev"] = True
    if cfg.oracle:
        kw["oracle"] = True
    if cfg.aligned:
        kw["aligned"] = True
    if cfg.box4:
        kw["box4"] = True
    return kw


def parse_rule(rule: str) -> Tuple[str, float]:
    """(kind, parameter) of a rule -- argmax, z<x> or kl<t>; ValueError otherwise. The grammar is
    the engine's (`ts.rollout_parse_rule`), so a spec means the same thing here and in the page."""
    return ts.rollout_parse_rule(rule)


class RolloutRoot:
    def __init__(self, model: Any, config: RolloutConfig, device: Any = "cpu", leaf_model: Any = None) -> None:
        """`leaf_model` (P33a): another network's critic reads the leaves, while `model` still chooses
        the candidates and plays the playouts -- the two channels a network reaches the search by,
        separated. It must read the same observation (the same feature blocks)."""
        self.model = model
        self.leaf_model = leaf_model
        self.cfg = config
        self.device = torch.device(device) if isinstance(device, str) else device
        self.rule, self.param = parse_rule(config.rule)
        if config.stop not in STOPS:
            raise ValueError(f"stop must be one of {STOPS}, got {config.stop!r}")
        if config.leaf_side not in LEAF_SIDES:
            raise ValueError(f"leaf_side must be one of {LEAF_SIDES}, got {config.leaf_side!r}")
        if config.race and not 0 < config.race < config.worlds:
            raise ValueError(f"race must be above 0 and below the worlds ({config.worlds}), got {config.race}")
        check_leaf_side(model, config.leaf_side)
        check_leaf_side(leaf_model, config.leaf_side)
        self.features = model_obs_features(model)
        use_graphs = bool(config.cuda_graphs) and self.device.type == "cuda"
        self._graphed: Dict[int, _GraphedForward] = {}
        if use_graphs:
            for net in (model, leaf_model):
                if net is not None and id(net) not in self._graphed:
                    self._graphed[id(net)] = _GraphedForward(net, self.device)
        #: The plies' exact fast path (on a GPU, unless the padded graphs or the eager forward are asked for).
        self._exact: Optional[_ExactPlies] = (
            _ExactPlies(model, self.device, int(ts.obs_size_for(self.features)))
            if self.device.type == "cuda" and not use_graphs and not config.eager else None)
        self._exact_leaf: Optional[_ExactPlies] = (
            self._exact if self._exact is None or leaf_model is None
            else _ExactPlies(leaf_model, self.device, int(ts.obs_size_for(self.features))))
        if leaf_model is not None and model_obs_features(leaf_model) != self.features:
            raise ValueError(f"the leaf network reads observation features {model_obs_features(leaf_model)!r}, "
                             f"the root's network {self.features!r}: their leaves would not be the same rows")
        self._rng = random.Random(config.seed)
        #: Per position of the last `choose`: the candidates, each one's mean value and paired lead
        #: over the network's move with its standard error, and the worlds used.
        self.last_stats: List[Dict[str, Any]] = []
        #: Network rows of the last `choose`: the root plus every playout ply and leaf.
        self.rows = 0
        #: Since construction, over every leaf this root valued: [leaves, read from a side that is not the leaf's
        #: decider, of those whose global 86 the decider reads as 1] (RolloutBatch.leaf_stop_counts) -- the leaves
        #: whose observation the engine's gate on global 86 changes (2026-12-15; obs_features LEAKY_STOP), counted
        #: the same whichever view this root reads.
        self.leaf_stop: List[int] = [0, 0, 0]
        #: The root forward of the last `choose` -- logits, masks, each position's value for its
        #: mover -- so a caller that needs the network's own reading (RolloutTeacher's targets) reuses
        #: it rather than running the same batch through the network twice.
        self.last_forward: Tuple[np.ndarray, np.ndarray, np.ndarray] = (
            np.zeros((0, ActionEncoder.FLAT_ACTION_SIZE), dtype=np.float32),
            np.zeros((0, ActionEncoder.FLAT_ACTION_SIZE), dtype=np.uint8), np.zeros(0, dtype=np.float32))

    def reseed(self, seed: int) -> None:
        self._rng = random.Random(seed)

    def _net(self, obs: np.ndarray, masks: np.ndarray, model: Any = None) -> Tuple[np.ndarray, np.ndarray]:
        """Logits and values for observation rows already built, in chunks of _ROWS (`model`, else the
        root's own network)."""
        net = self.model if model is None else model
        graphed = self._graphed.get(id(net))
        if graphed is not None and obs.shape[0]:
            lg_np, v_np = graphed(np.ascontiguousarray(obs, dtype=np.float32), np.ascontiguousarray(masks, dtype=np.uint8))
            self.rows += int(obs.shape[0])
            return lg_np, v_np
        lgs, vs = [], []
        for lo in range(0, obs.shape[0], _ROWS):
            with torch.no_grad():
                # P64: a network whose value heads read a temperature pair is read at its recorded play pair -- the
                # run's sharp pair -- given explicitly here (the graphed path above reads the same pair as the
                # network's default for rows given without it).
                lg, v, _ = net(play_obs(net, torch.from_numpy(obs[lo:lo + _ROWS]).to(self.device)),
                               torch.from_numpy(masks[lo:lo + _ROWS]).to(self.device))
            lgs.append(lg.float().cpu().numpy())
            vs.append(v.float().reshape(-1).cpu().numpy())
        self.rows += int(obs.shape[0])
        if not lgs:
            return np.zeros((0, ActionEncoder.FLAT_ACTION_SIZE), dtype=np.float32), np.zeros(0, dtype=np.float32)
        return np.concatenate(lgs), np.concatenate(vs)

    def _forward(self, states: Sequence[ts.GameState]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Logits, masks and each position's value for its own acting player. RolloutBatch.add seats both
        sides of every root with the network's rule bits, so the network reads each position seated so and
        its mask is the moves legal under those rules AND under the caller's own seats -- a candidate is
        then legal in the batch and for whoever really decides (audit S-9.1, 2026-11-22: a mask from the
        caller's seats alone could hold a move the batch refused)."""
        seated = []
        for s in states:
            c = s.clone()
            seat_tree(c, self.features)
            seated.append(c)
        obs = np.stack([observe(s, acting_player(s), self.features) for s in seated])
        masks = np.stack([np.asarray(ActionEncoder.get_legal_mask(s), dtype=np.uint8)
                          & np.asarray(ActionEncoder.get_legal_mask(c), dtype=np.uint8)
                          for s, c in zip(states, seated)])
        lg, v = self._net(obs, masks)
        return lg, masks, v

    def _playouts(self, batch: Any) -> None:
        """Drive the batch to its leaves and read them with the critic."""
        for _ in range(_MAX_ROLLOUT_STEPS):
            if batch.all_done():
                break
            if self._exact is not None:
                rows = int(batch.live())
                self._exact.play_ply(batch)
                self.rows += rows
                continue
            obs, masks = batch.fill_live()
            lg, _v = self._net(np.ascontiguousarray(obs), np.ascontiguousarray(masks))
            batch.step(np.ascontiguousarray(lg, dtype=np.float32))
        else:
            raise RuntimeError(f"{batch.live()} playouts still running after {_MAX_ROLLOUT_STEPS} plies")
        if batch.refused():
            raise RuntimeError(f"the engine refused a playout action in {batch.refused()} rows")
        if self._exact_leaf is not None and batch.leaves_pending():
            rows = int(batch.leaves_pending())
            values = self._exact_leaf.leaves(batch)
            if values is not None:
                batch.set_leaf_values(values)
                self.rows += rows
                return
        obs, masks = batch.fill_leaves()
        if obs.shape[0]:
            _lg, v = self._net(np.ascontiguousarray(obs), np.ascontiguousarray(masks), self.leaf_model)
            batch.set_leaf_values(np.ascontiguousarray(v, dtype=np.float32))

    def choose(self, states: Sequence[ts.GameState], hands: Optional[Sequence[Optional[np.ndarray]]] = None) -> List[int]:
        """The root's move at each position; `hands[i]`, when given and not None, is position i's
        worlds' opposing hands (worlds x 110 uint8, a belief's) instead of uniform redeals."""
        states = list(states)
        self.rows = 0
        lg, masks, v = self._forward(states)
        lg = np.ascontiguousarray(lg, dtype=np.float32)
        self.last_forward = (lg, masks, v)
        cands: List[List[int]] = [ts.rollout_candidates(lg[i], masks[i], self.cfg.k) for i in range(len(states))]
        for i, c in enumerate(cands):
            if not c:
                raise RuntimeError(
                    f"rollout root: position {i} has no legal action (terminal="
                    f"{ts.Engine.is_terminal(states[i])}, decision_type="
                    f"{int(states[i].ctx().decision_type)}); a searcher is never handed one")
        batch = ts.RolloutBatch(horizon=self.cfg.horizon, shared_dice=True, guard=True,
                                features=self.features, seed=self._rng.getrandbits(64), **_stop_kw(self.cfg))
        position_of: Dict[int, int] = {}
        first = self.cfg.race or self.cfg.worlds
        for i, st in enumerate(states):
            if len(cands[i]) >= 2 and not ts.Engine.is_terminal(st):
                position_of[i] = batch.positions()
                h = None if hands is None else hands[i]
                if h is not None:
                    batch.add(st, cands[i], first, hands=np.ascontiguousarray(h[:first]))
                else:
                    batch.add(st, cands[i], first)
        if batch.rows():
            self._playouts(batch)
        if self.cfg.race and position_of:
            for i, p in position_of.items():
                h = None if hands is None else hands[i]
                if h is not None:
                    batch.race(p, self.cfg.worlds - first, hands=np.ascontiguousarray(h[first:]))
                else:
                    batch.race(p, self.cfg.worlds - first)
            self._playouts(batch)
        picks: List[int] = []
        self.last_stats = []
        for i in range(len(states)):
            raw = cands[i][0]
            p = position_of.get(i)
            if p is None:
                picks.append(raw)
                self.last_stats.append({"candidates": cands[i], "worlds": 0})
                continue
            d = ts.rollout_decide(batch, p, cands[i], lg[i], masks[i], self.cfg.rule)
            if d["worlds"] == 0:
                picks.append(raw)
                self.last_stats.append({"candidates": cands[i], "worlds": 0})
                continue
            picks.append(int(d["pick"]))
            stats: Dict[str, Any] = {
                "candidates": cands[i], "worlds": int(d["worlds"]),
                "q": {a: float(q) for a, q in zip(cands[i], d["q"])},
                "lead": {a: [float(m), float(se)] for a, m, se in zip(cands[i], d["lead"], d["lead_se"])},
            }
            if self.cfg.race:
                stats["dropped"] = [a for c, a in enumerate(cands[i]) if not batch.in_race(p, c)]
            self.last_stats.append(stats)
        self._count_leaf_stop(batch)
        return picks

    def _count_leaf_stop(self, batch: Any) -> None:
        for k, c in enumerate(batch.leaf_stop_counts()):
            self.leaf_stop[k] += int(c)


class ContinuationValues:
    """R49 (P33): value targets from the rollout root's own leaves. At a searched decision the position
    is played on greedily -- from the network's own move, both sides the network -- through the root's
    horizon in its sampled worlds, and the critic read at the stop (a finished game is its result); the
    target is the mean, from the mover's side. One candidate, so a quarter of the root's k = 4 cost.

    The interface of the trainer's searchers (`should_search`, `improved_policies`), with no policy
    target: `improved_policies` returns none and leaves each position's value in `last_values` (NaN
    where nothing was played out), which the trainer blends into v_win's target (`--search-value-beta`).
    The network is meant to be the learner's own frozen snapshot -- the trainer passes pi_ref, refreshed
    in place -- since the target is "greedy play from here", which any snapshot of the line gives."""

    def __init__(self, model: Any, config: RolloutConfig, device: Any = "cpu", subsample: float = 1.0,
                 node_filter: str = "all", seed: int = 97531) -> None:
        if node_filter not in ("all", "card_playmode"):
            raise ValueError(f"unknown node_filter {node_filter!r}")
        self.root = RolloutRoot(model, config, device=device)
        self.root.reseed(seed + 1)
        self.subsample = float(subsample)
        self.node_filter = node_filter
        self._rng = random.Random(seed)
        self.model = model
        self.last_values: List[float] = []

    def should_search(self, state: ts.GameState) -> bool:
        if self.node_filter == "card_playmode" and int(state.ctx().decision_type) not in (
                int(ts.DecisionType.SELECT_CARD), int(ts.DecisionType.SELECT_PLAY_MODE)):
            return False
        return self.subsample >= 1.0 or self._rng.random() < self.subsample

    def values(self, states: Sequence[ts.GameState]) -> List[float]:
        """Each position's greedy-continuation value from its mover's side, in [-1, 1]; NaN where no
        world was kept (or the position has no legal move)."""
        states = list(states)
        root = self.root
        lg, masks, _ = root._forward(states)
        lg = np.ascontiguousarray(lg, dtype=np.float32)
        batch = ts.RolloutBatch(horizon=root.cfg.horizon, shared_dice=True, guard=True,
                                features=root.features, seed=root._rng.getrandbits(64), **_stop_kw(root.cfg))
        cand: Dict[int, List[int]] = {}
        position_of: Dict[int, int] = {}
        for i, st in enumerate(states):
            if ts.Engine.is_terminal(st) or not masks[i].any():
                continue
            cand[i] = [int(np.argmax(np.where(masks[i].astype(bool), lg[i], -np.inf)))]
            position_of[i] = batch.positions()
            batch.add(st, cand[i], root.cfg.worlds)
        if batch.rows():
            root._playouts(batch)
        out = [float("nan")] * len(states)
        for i, p in position_of.items():
            d = ts.rollout_decide(batch, p, cand[i], lg[i], masks[i], "argmax")
            if int(d["worlds"]) > 0:
                out[i] = float(d["q"][0])
        return out

    def improved_policies(self, states: Sequence[ts.GameState]) -> List[Tuple[List[int], np.ndarray]]:
        self.last_values = self.values(states)
        return [([], np.zeros(0)) for _ in self.last_values]


class RolloutTeacher:
    """Training targets from a rollout root: R32's online improved-policy targets (P32 T1) with the
    rollout root in place of the Gumbel root. At a searched decision the target over every legal move
    is softmax(logit + sigma(completed Q)) -- the formula R32's Gumbel targets used
    (`ai.search.gumbel_root.sigma_completed`) -- with Q each candidate's mean rollout value, n its
    worlds, and the unsearched moves at the mixed value. The same interface as `BatchedMCTS`
    (`should_search`, `improved_policies`), so the trainer's search-CE path takes either.

    Not raced (RolloutConfig.race): a race leaves a dropped candidate's Q on the first worlds only and
    a survivor's on the worlds that selected it, and the targets read every candidate's Q over every
    world."""

    def __init__(self, model: Any, config: RolloutConfig, device: Any = "cpu", subsample: float = 1.0,
                 node_filter: str = "all", seed: int = 86420) -> None:
        if node_filter not in ("all", "card_playmode"):
            raise ValueError(f"unknown node_filter {node_filter!r}")
        if config.race:
            raise ValueError(f"a rollout teacher is not raced (race={config.race}): its targets read every "
                             "candidate over every world")
        self.root = RolloutRoot(model, config, device=device)
        self.subsample = float(subsample)
        self.node_filter = node_filter
        self._rng = random.Random(seed)
        self.model = model
        self.root.reseed(seed + 1)

    def should_search(self, state: ts.GameState) -> bool:
        if self.node_filter == "card_playmode" and int(state.ctx().decision_type) not in (
                int(ts.DecisionType.SELECT_CARD), int(ts.DecisionType.SELECT_PLAY_MODE)):
            return False
        return self.subsample >= 1.0 or self._rng.random() < self.subsample

    def improved_policies(self, states: Sequence[ts.GameState]) -> List[Tuple[List[int], np.ndarray]]:
        return self.decide(states)[1]

    def decide(self, states: Sequence[ts.GameState]) -> Tuple[List[int], List[Tuple[List[int], np.ndarray]]]:
        """The root's move at each position and its improved policy over the legal moves (P36's active
        search plays the first and trains toward the second)."""
        states = list(states)
        picks = self.root.choose(states)          # fills last_stats (candidates, worlds, Q) and last_forward
        lg, masks, v = self.root.last_forward
        out: List[Tuple[List[int], np.ndarray]] = []
        for i, st in enumerate(self.root.last_stats):
            acts = [int(a) for a in np.flatnonzero(masks[i])]
            if not acts:
                out.append(([], np.zeros(0)))
                continue
            logits = {a: float(lg[i][a]) for a in acts}
            if st["worlds"] > 0:
                q = {int(a): float(x) for a, x in st["q"].items()}
                n = {a: float(st["worlds"]) for a in q}
                sig = sigma_completed(logits, float(v[i]), n, q)
            else:                                   # nothing searched: the teacher's own policy
                sig = {a: 0.0 for a in acts}
            z = np.array([logits[a] + sig[a] for a in acts], dtype=np.float64)
            z = np.exp(z - z.max())
            out.append((acts, z / z.sum()))
        return picks, out


class RolloutRootAgent:
    """A tournament entrant (`select_actions_batch`, the state-based batch hook)."""

    #: Safe to decide beside another searcher in its own thread (tools/lib/batch_tournament._choose_all):
    #: RolloutBatch's engine calls release the GIL, and every draw comes from this agent's own generators.
    concurrent_decisions = True

    def __init__(self, model: Any, name: str, config: RolloutConfig, device: Any = "cpu", leaf_model: Any = None) -> None:
        self.model = model
        self.name = name
        self.root = RolloutRoot(model, config, device=device, leaf_model=leaf_model)
        #: The feature set its seat is observed and ruled in (bindings.ts_env.agent_view): its network's.
        self.obs_features = self.root.features
        self.belief: Optional[BeliefTracker] = (
            BeliefTracker(model, self.root.device, particles=config.belief, seed=config.seed, reveal=config.box4)
            if config.belief else None)
        #: config.headline_sample: one record per headline choice -- the game (its runner row, when the harness
        #: gives it), turn, side, the root's pick and the sampled card, with their policy probabilities.
        self.headline_log: List[Dict[str, Any]] = []

    def reseed(self, seed: int) -> None:
        self.root.reseed(seed)
        if self.belief is not None:
            self.belief.reseed(seed)

    def _sample_headlines(self, games: Optional[Sequence[int]], states: List[ts.GameState],
                          picks: List[int]) -> List[int]:
        """config.headline_sample: replace the root's pick at every headline choice by a card drawn from the network's
        policy at temperature 1 (the root's own forward of this batch, `last_forward`), and log both."""
        if not self.root.cfg.headline_sample:
            return picks
        lg, masks, _v = self.root.last_forward
        out = list(picks)
        for i, st in enumerate(states):
            if not is_headline_choice(st):
                continue
            probs = policy_probs(lg[i], masks[i])
            a = sample_index(probs, headline_sample_draw(st))
            self.headline_log.append({
                "game": None if games is None else int(games[i]), "turn": int(st.turn),
                "side": "USSR" if acting_player(st) == ts.Player.USSR else "US",
                "root": int(picks[i]), "sampled": a,
                "root_name": ActionEncoder.get_action_name(st, int(picks[i])),
                "sampled_name": ActionEncoder.get_action_name(st, a),
                "p_root": float(probs[picks[i]]), "p_sampled": float(probs[a]), "p_max": float(probs.max())})
            out[i] = a
        return out

    def headline_summary(self) -> Dict[str, Any]:
        """How often the sampled headline differed from the root's pick, overall and by turn."""
        log = self.headline_log
        by_turn: Dict[int, List[int]] = {}
        for r in log:
            by_turn.setdefault(r["turn"], [0, 0])
            by_turn[r["turn"]][0] += 1
            by_turn[r["turn"]][1] += int(r["root"] != r["sampled"])
        return {"headlines": len(log), "differed": sum(int(r["root"] != r["sampled"]) for r in log),
                "by_turn": {str(t): {"headlines": n, "differed": d} for t, (n, d) in sorted(by_turn.items())}}

    # The tournament's game hooks (tools/lib/batch_tournament.py), for the belief's record.
    def new_games(self, auto_advance: bool) -> None:
        if self.belief is not None:
            self.belief.new_games(auto_advance)

    @property
    def reads_opponent_actions(self) -> bool:
        """Whether it reads the opponent's flat actions as E4 actions (a belief's hypothesis masks are the E4
        view's): the harness refuses an opponent deciding in another view."""
        return self.belief is not None

    def observe(self, games: Sequence[int], states: Sequence[ts.GameState], actions: Sequence[int],
                players: Sequence[int]) -> None:
        if self.belief is not None:
            self.belief.observe(games, states, actions, players)

    def select_actions_games(self, games: Sequence[int], states: Sequence[ts.GameState]) -> List[int]:
        """`select_actions_batch` with each position's game, which the belief keys its record by."""
        states = list(states)
        for st in states:   # it decides every root, under its own rules
            seat_decider(st, self.root.features)
        hands = None if self.belief is None else self.belief.worlds(list(games), states, self.root.cfg.worlds)
        return self._checked(states, self._sample_headlines(games, states, self.root.choose(states, hands)))

    def select_actions_batch(self, states: Sequence[ts.GameState]) -> List[int]:
        if self.belief is not None:
            raise RuntimeError("a belief root needs its games: call select_actions_games (the tournament's hook)")
        states = list(states)
        for st in states:   # it decides every root, under its own rules
            seat_decider(st, self.root.features)
        return self._checked(states, self._sample_headlines(None, states, self.root.choose(states)))

    def _checked(self, states: List[ts.GameState], picks: List[int]) -> List[int]:
        for i, (st, a) in enumerate(zip(states, picks)):
            if not np.asarray(ActionEncoder.get_legal_mask(st))[a]:
                raise RuntimeError(f"rollout root returned an illegal action {a}")
        return picks

    def select_action(self, state: ts.GameState, *_: Any, **__: Any) -> int:
        return self.select_actions_batch([state])[0]


class TeacherPolicyTargets:
    """The control for the rollout teacher: at a searched decision the target is the frozen teacher's
    own policy over the legal moves, with no search -- R39's mechanics with the rollout root taken out.
    The same interface as `RolloutTeacher` (`should_search`, `improved_policies`)."""

    def __init__(self, model: Any, device: Any = "cpu", subsample: float = 1.0, node_filter: str = "all",
                 seed: int = 97531) -> None:
        if node_filter not in ("all", "card_playmode"):
            raise ValueError(f"unknown node_filter {node_filter!r}")
        self.model = model
        self.device = torch.device(device) if isinstance(device, str) else device
        self.features = model_obs_features(model)
        self.subsample = float(subsample)
        self.node_filter = node_filter
        self._rng = random.Random(seed)

    def should_search(self, state: ts.GameState) -> bool:
        if self.node_filter == "card_playmode" and int(state.ctx().decision_type) not in (
                int(ts.DecisionType.SELECT_CARD), int(ts.DecisionType.SELECT_PLAY_MODE)):
            return False
        return self.subsample >= 1.0 or self._rng.random() < self.subsample

    def improved_policies(self, states: Sequence[ts.GameState]) -> List[Tuple[List[int], np.ndarray]]:
        # The teacher's seat, on copies: the caller's states keep their own seats (nash_pg reads the real
        # state's mask afterwards, and an opponent row may be ruled in another feature set).
        states = [s.clone() for s in states]
        if not states:
            return []
        masks = np.stack([legal_mask(s, False, self.features) for s in states])
        obs = np.stack([observe(s, acting_player(s), self.features) for s in states])
        with torch.no_grad():
            lg, _v, _ = self.model(torch.from_numpy(obs).to(self.device), torch.from_numpy(masks).to(self.device))
        lg_np = lg.float().cpu().numpy()
        out: List[Tuple[List[int], np.ndarray]] = []
        for i in range(len(states)):
            acts = [int(a) for a in np.flatnonzero(masks[i])]
            if not acts:
                out.append(([], np.zeros(0)))
                continue
            z = np.array([lg_np[i][a] for a in acts], dtype=np.float64)
            z = np.exp(z - z.max())
            out.append((acts, z / z.sum()))
        return out


#: Mixed into a headline draw's seed, so it never coincides with another generator keyed by the same game state.
_HEADLINE_SALT = 0x48454144


def is_headline_choice(st: ts.GameState) -> bool:
    """A headline card choice: the headline phase's choosing stage, a SELECT_CARD outside any event."""
    ctx = st.ctx()
    return (st.current_phase == ts.Phase.HEADLINE and int(st.headline_stage) == 0
            and int(ctx.decision_type) == int(ts.DecisionType.SELECT_CARD) and int(ctx.resolving_card) == 0)


def policy_probs(logits: np.ndarray, mask: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """The network's policy over the legal moves at `temperature`: softmax(logits / t) on the mask, 0 off it."""
    legal = np.asarray(mask).astype(bool)
    if not legal.any():
        raise ValueError("no legal move to sample")
    z = np.where(legal, np.asarray(logits, dtype=np.float64) / float(temperature), -np.inf)
    p = np.exp(z - z[legal].max())
    return p / p.sum()


def headline_sample_draw(st: ts.GameState) -> float:
    """A uniform draw in [0, 1) for a headline choice, keyed by the game's rng_state, the turn and the deciding side:
    the same game reaches the same draw whatever shares its batch, and the two sides' headlines draw apart. Reads
    the game's generator, never advances it."""
    seq = np.random.SeedSequence([int(st.rng_state), int(st.turn), int(acting_player(st) == ts.Player.USSR),
                             _HEADLINE_SALT])
    return float(np.random.default_rng(seq).random())


def sample_index(probs: np.ndarray, u: float) -> int:
    """The move whose cumulative probability first exceeds `u` (inverse CDF); never an illegal (0) move."""
    cdf = np.cumsum(probs)
    a = int(np.searchsorted(cdf, u * cdf[-1], side="right"))
    nz = np.flatnonzero(probs > 0)
    return a if a < len(probs) and probs[a] > 0 else int(nz[-1])


def is_entry_decision(st: ts.GameState) -> bool:
    """A headline card choice, or an action round's own card play (not a card chosen inside an event)."""
    ctx = st.ctx()
    if int(ctx.decision_type) != int(ts.DecisionType.SELECT_CARD) or int(ctx.resolving_card) != 0:
        return False
    if st.current_phase == ts.Phase.HEADLINE:
        return int(st.headline_stage) == 0
    return st.current_phase == ts.Phase.ACTION_ROUND


class _InnerRolloutAgent:
    """What a wrapper around a `RolloutRootAgent` shows the harness: the inner agent's network, feature
    set and game hooks, so its seat plays the network's rule bits (bindings.ts_env.agent_view) and a belief
    inside sees every decision. Audit S-9.2 (2026-11-22): without them `entry:` / `sparse:` seated an E8.1
    network with feature set 0 -- its unsearched moves played under E8's rules -- and a belief crashed."""

    inner: RolloutRootAgent
    searched: int
    decisions: int

    @property
    def model(self) -> Any:
        return self.inner.model

    @property
    def obs_features(self) -> int:
        return self.inner.obs_features

    def reseed(self, seed: int) -> None:
        self.inner.reseed(seed)

    def new_games(self, auto_advance: bool) -> None:
        self.inner.new_games(auto_advance)

    @property
    def reads_opponent_actions(self) -> bool:
        return self.inner.reads_opponent_actions

    def observe(self, games: Sequence[int], states: Sequence[ts.GameState], actions: Sequence[int],
                players: Sequence[int]) -> None:
        self.inner.observe(games, states, actions, players)

    def _chosen(self, states: List[ts.GameState]) -> List[int]:
        raise NotImplementedError

    def _decide(self, games: Optional[Sequence[int]], states: Sequence[ts.GameState]) -> List[int]:
        """The network's greedy move (in its own rules: RolloutRoot._forward) everywhere, the inner root's at
        the positions `_chosen` picks -- through the game hook when the games are known."""
        states = list(states)
        lg, masks, _ = self.inner.root._forward(states)
        if not masks.any(axis=1).all():
            raise RuntimeError(f"{self.inner.name}: asked to move at a position with no legal action")
        picks = [int(np.argmax(np.where(masks[i].astype(bool), lg[i], -np.inf))) for i in range(len(states))]
        chosen = self._chosen(states)
        if chosen:
            sub = [states[i] for i in chosen]
            got = (self.inner.select_actions_games([games[i] for i in chosen], sub) if games is not None
                   else self.inner.select_actions_batch(sub))
            for i, a in zip(chosen, got):
                picks[i] = a
        self.decisions += len(states)
        self.searched += len(chosen)
        return picks

    def select_actions_games(self, games: Sequence[int], states: Sequence[ts.GameState]) -> List[int]:
        return self._decide(games, states)

    def select_actions_batch(self, states: Sequence[ts.GameState]) -> List[int]:
        return self._decide(None, states)

    def select_action(self, state: ts.GameState, *_: Any, **__: Any) -> int:
        return self.select_actions_batch([state])[0]


class EntryRolloutAgent(_InnerRolloutAgent):
    """A rollout root applied only at entry decisions (`is_entry_decision`: a headline card choice or an
    action round's card play), the network's greedy move everywhere else -- what P36's active search and
    P40 Arm S's searched opponent search, where `rollout:` alone searches every decision with two or more
    legal moves. `entry:rollout:...` in tournament specs."""

    def __init__(self, inner: RolloutRootAgent) -> None:
        self.inner = inner
        self.name = f"{inner.name}@entry"
        self.searched = 0
        self.decisions = 0

    def _chosen(self, states: List[ts.GameState]) -> List[int]:
        return [i for i in range(len(states)) if is_entry_decision(states[i])]


class SparseRolloutAgent(_InnerRolloutAgent):
    """A rollout root applied at a random `frac` of decisions, the network's greedy move at the rest -- to
    measure whether its corrections help one at a time (the network following up) or only in sequence (the
    search following up). `sparse:<frac>:rollout:...` in tournament specs."""

    def __init__(self, inner: RolloutRootAgent, frac: float, seed: int = 24601) -> None:
        if not 0.0 < frac <= 1.0:
            raise ValueError("sparse: the searched fraction must be in (0, 1]")
        self.inner = inner
        self.frac = float(frac)
        self.name = f"{inner.name}@{frac:g}"
        self._rng = random.Random(seed)
        self.searched = 0
        self.decisions = 0

    def reseed(self, seed: int) -> None:
        self.inner.reseed(seed)
        self._rng = random.Random(seed + 1)

    def _chosen(self, states: List[ts.GameState]) -> List[int]:
        return [i for i in range(len(states)) if self._rng.random() < self.frac]


def _spec_tail(spec: str) -> Tuple[str, Optional[str], bool]:
    """(stop, leaf checkpoint, CUDA graphs) of rollout:<ckpt>:k:worlds:horizon:rule[:stop][:graphs][:leaf].
    The trailing fields are told apart by value: a stop word, the word `graphs`, a flag
    `rollout_spec_config` reads, or the leaf -- a checkpoint path (ending in .pt or naming a directory;
    a sixth field that is a path is the leaf, the form before the others existed). Anything else is a
    misspelt flag and is refused: read as a leaf path it would only fail later, as a missing file, or
    -- worse -- not at all if the word happened to name one."""
    parts = spec.split(":")
    stop, leaf, graphs = "boundaries", None, False
    for p in parts[6:]:
        if not p:
            continue
        if p in STOPS:
            stop = p
        elif p in LEAF_SIDES:
            continue                                   # rollout_spec_config reads the leaf side
        elif p == "graphs":
            graphs = True
        elif p in ("keyed", "keyed2", "keyedsym", "keyedev", "oracle", "aligned", "box4", "hlsample", "eager") or \
                re.fullmatch(r"belief\d*|race\d+", p):
            continue                                   # rollout_spec_config reads them
        elif p.endswith(".pt") or os.sep in p:
            if leaf is not None:
                raise ValueError(f"two leaf checkpoints ({leaf!r}, {p!r}) in rollout spec {spec!r}")
            leaf = p
        else:
            raise ValueError(f"unknown field {p!r} in rollout spec {spec!r}: expected a stop "
                             f"({', '.join(STOPS)}), a leaf side ({', '.join(LEAF_SIDES)}), graphs, keyed, "
                             f"keyed2, keyedsym, keyedev, oracle, aligned, box4, hlsample, eager, belief<n>, race<n>, or a leaf "
                             f"checkpoint path")
    return stop, leaf, graphs


def _belief_particles(tail: Sequence[str]) -> int:
    """`belief` (2,048 hands) or `belief<n>` in a rollout spec's tail -> the particle count, else 0."""
    for p in tail:
        m = re.fullmatch(r"belief(\d*)", p)
        if m:
            return int(m.group(1) or 2048)
    return 0


def _race_worlds(tail: Sequence[str]) -> int:
    """`race<n>` in a rollout spec's tail -> n (RolloutConfig.race), else 0."""
    for p in tail:
        m = re.fullmatch(r"race(\d+)", p)
        if m:
            return int(m.group(1))
    return 0


def rollout_spec_leaf(spec: str) -> Optional[str]:
    """The leaf checkpoint of rollout:<checkpoint>:k:worlds:horizon:rule[:stop]:<leaf checkpoint> (P33a),
    or None: the root's own network reads its leaves."""
    return _spec_tail(spec)[1]


def rollout_spec_config(spec: str) -> Tuple[str, RolloutConfig, str]:
    """rollout:<checkpoint>[:k[:worlds[:horizon[:rule[:stop][:decider|own][:keyed|keyed2|keyedsym|keyedev][:aligned][:box4][:oracle][:race<n>][:hlsample][:graphs][:leaf checkpoint]]]]] ->
    (checkpoint, config, label); an omitted field is the measured player's (4, 16, 4, z2, boundaries,
    the mover's side), the stop one of STOPS, `decider` reads each leaf from its decider's side, `own`
    plays on to the mover's next decision, `keyed` ties each draw to its situation (`keyed2` with the
    player fields narrowed, RolloutConfig.keyed2; `keyedsym` with both sides packed alike,
    RolloutConfig.keyedsym; `keyedev` each chance event keyed by itself, RolloutConfig.keyedev), `aligned` counts every candidate's horizon from the end of the mover's
    own action round (the headline one boundary), `box4` keeps the opponent's headline revealed by Space Race box 4,
    `oracle` keeps the opponent's true hand in every world, `race<n>` races the worlds from the first n
    (RolloutConfig.race), `hlsample` samples every headline card from the network's policy at temperature 1
    (RolloutConfig.headline_sample), and the
    leaf checkpoint is `rollout_spec_leaf`'s."""
    parts = spec.split(":")
    if parts[0].lower() != "rollout" or len(parts) < 2:
        raise ValueError(f"not a rollout spec: {spec!r}")

    def field(i: int) -> Optional[str]:
        return parts[i] if len(parts) > i and parts[i] else None

    d = RolloutConfig()
    stop, _leaf, graphs = _spec_tail(spec)
    side = next((p for p in parts[6:] if p in LEAF_SIDES), "mover")
    cfg = RolloutConfig(k=int(field(2) or d.k), worlds=int(field(3) or d.worlds),
                        horizon=int(field(4) or d.horizon), rule=field(5) or d.rule, stop=stop, cuda_graphs=graphs,
                        leaf_side=side, keyed="keyed" in parts[6:], keyed2="keyed2" in parts[6:],
                        keyedsym="keyedsym" in parts[6:], keyedev="keyedev" in parts[6:],
                        oracle="oracle" in parts[6:],
                        aligned="aligned" in parts[6:], box4="box4" in parts[6:],
                        belief=_belief_particles(parts[6:]), race=_race_worlds(parts[6:]),
                        headline_sample="hlsample" in parts[6:], eager="eager" in parts[6:])
    if cfg.horizon < 0:
        raise ValueError(f"horizon must be >= 0 in {spec!r}")
    if sum((cfg.keyed2, cfg.keyedsym, cfg.keyedev)) > 1:
        raise ValueError(f"keyed2, keyedsym and keyedev are exclusive in {spec!r}")
    if cfg.race and not 0 < cfg.race < cfg.worlds:
        raise ValueError(f"race must be above 0 and below the worlds ({cfg.worlds}) in {spec!r}")
    parse_rule(cfg.rule)
    stop_label = {"boundaries": "", "turn": "-turnend", "later": "-orturnend", "earlier": "-untilturnend",
                  "predeal": "-predeal", "earlier_predeal": "-untilpredeal"}[cfg.stop]
    horizon = "" if cfg.stop in ("turn", "predeal") else f"-h{cfg.horizon}"
    side_label = {"mover": "", "decider": "-dleaf", "own": "-ownleaf"}[cfg.leaf_side]
    keyed = ("-keyed2" if cfg.keyed2 else "-keyedsym" if cfg.keyedsym else "-keyedev" if cfg.keyedev else
             "-keyed" if cfg.keyed else "") + ("-aligned" if cfg.aligned else "") + ("-box4" if cfg.box4 else "") + ("-oracle" if cfg.oracle else "") + (
        f"-belief{cfg.belief}" if cfg.belief else "") + (f"-race{cfg.race}" if cfg.race else "") + (
        "-hlsample" if cfg.headline_sample else "")
    return parts[1], cfg, f"rollout-k{cfg.k}-w{cfg.worlds}{horizon}{stop_label}{side_label}{keyed}-{cfg.rule}"
