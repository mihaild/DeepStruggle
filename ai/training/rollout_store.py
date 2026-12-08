"""--rollouts-per-update K > 1 (P61, owner 2026-12-01): the rows of K consecutive rollouts held on the host between
their collection and the one update that reads them all, and the loader that brings them to the device a chunk at a
time.

The device's rollout buffer stays one rollout long: each rollout is collected into it as with K = 1 (its returns and
advantages computed there, bootstrapped at its own end), then copied here. Only the advantages' normalisation waits
for the K rollouts, and is then taken over all their rows at once, as a single rollout's is over its own. The update
reads each optimiser step's K x --batch-size rows as K chunks of --batch-size (`ChunkLoader`), so the device holds
one minibatch's rows, as with K = 1, whatever K is."""

from __future__ import annotations

import concurrent.futures
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import torch

from .rollout_buffer import RolloutBuffer

#: The fields of a rollout the store keeps, each (K T, N, ...) as in the device buffer.
STEP_FIELDS = ("obs", "masks", "actions", "log_probs", "advantages", "returns_win", "returns_vp", "defcon_risk_target",
               "learner", "players", "values_win")

#: One request of `ChunkLoader`: per field (a host tensor, the row indices of it to bring, rows to leave free after
#: them in the device tensor).
Fields = Sequence[Tuple[torch.Tensor, torch.Tensor, int]]


class GrowRows:
    """Rows appended rollout by rollout into host tensors that keep their capacity across updates (grown by half when
    full), so joining the K rollouts' rows costs no second copy of them each update."""

    def __init__(self) -> None:
        self.n = 0
        self._t: Dict[str, torch.Tensor] = {}

    def reset(self) -> None:
        self.n = 0

    def append(self, **cols: torch.Tensor) -> None:
        m = int(next(iter(cols.values())).shape[0])
        for name, x in cols.items():
            x = x.detach()
            buf = self._t.get(name)
            if buf is None or buf.shape[0] < self.n + m or buf.dtype != x.dtype or buf.shape[1:] != x.shape[1:]:
                grown = torch.empty((max(self.n + m, int(1.5 * (0 if buf is None else buf.shape[0]))), *x.shape[1:]),
                                    dtype=x.dtype)
                if buf is not None and self.n:
                    grown[:self.n].copy_(buf[:self.n])
                self._t[name] = buf = grown
            buf[self.n:self.n + m].copy_(x)
        self.n += m

    def get(self, name: str) -> Optional[torch.Tensor]:
        """The rows appended so far of a column (a view), or None if there are none."""
        t = self._t.get(name)
        return None if t is None or self.n == 0 else t[:self.n]


class RolloutStore(RolloutBuffer):
    """The rows of K rollouts of `buffer_size` steps x `num_envs` games on the host: rollout k at time rows
    [k T, (k + 1) T), so a row's flat index is (k T + t) N + e, as in a RolloutBuffer K T steps long. Only what the
    update reads is kept (no search targets, RNG states or held rows: --rollouts-per-update refuses the options that
    use them), plus per row pi_ref's log-probabilities (`ref_log_p`, filled once per update) and, under --update-bf16,
    the old log-probabilities of the update's own forward (`old_log_p_amp`). The last rollout's observations -- most of
    a row's bytes -- are not copied: they stay in the device buffer (`dev_obs`) until the next collection, so the host
    holds K - 1 rollouts' and each chunk brings only its rows of those across the link (`split_rows`).

    It is a RolloutBuffer for the methods that do not depend on how the rows were collected --
    `normalise_advantages`, `diagnostics`, `priority_indices`, `batch_index_parts` -- so the K rollouts' advantages are
    normalised and described by exactly the code that does it for one; `add`, `compute_gae` and `get_batches` belong
    to the collection and the K = 1 update and are not available here. Pinned (`pin`) on a CUDA run, so each rollout's
    copy from the device runs at the link's full rate."""

    def __init__(self, rollouts: int, buffer_size: int, num_envs: int, obs_dim: int, action_dim: int,
                 pin: bool = False, old_log_p: bool = False) -> None:
        # RolloutBuffer.__init__ is not called: it allocates one rollout's every field on the device.
        if rollouts < 2:
            raise ValueError(f"a RolloutStore holds K >= 2 rollouts, got {rollouts}")
        self.rollouts = int(rollouts)
        self.rollout_size = int(buffer_size)
        self.buffer_size = self.rollouts * self.rollout_size
        self.num_envs = int(num_envs)
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.device = torch.device("cpu")
        self.per_seat_adv_norm = False
        self.adv_norm_learner_only = False
        self.side_independent = False
        self.adv_stat_rows: Optional[torch.Tensor] = None   # P64 3c's rows (--policy-temp1-only, refused with K > 1)
        self.adv_norm_floor = 0.0
        self.uses_hold = False
        self.diag_learner_only = False
        self.defer_normalise = False
        self.side_advantage: Dict[str, Dict[str, float]] = {}
        self.side_advantage_learner: Dict[str, Dict[str, float]] = {}
        self.raw_advantage_std = 0.0
        self.held = torch.zeros((self.buffer_size, self.num_envs), dtype=torch.bool)
        t, n = self.buffer_size, self.num_envs

        def z(shape: Tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, pin_memory=pin)

        #: The first K - 1 rollouts' observations; the last rollout's are the device buffer's (`dev_obs`).
        self.obs = z(((self.rollouts - 1) * self.rollout_size, n, self.obs_dim), torch.float32)
        self.dev_obs: Optional[torch.Tensor] = None
        #: Rows (flat indices) below this have their observation on the host, the rest in `dev_obs` at row - host_rows.
        self.host_rows = (self.rollouts - 1) * self.rollout_size * n
        self.masks = z((t, n, self.action_dim), torch.uint8)
        self.actions = z((t, n), torch.long)
        self.log_probs = z((t, n), torch.float32)
        self.advantages = z((t, n), torch.float32)
        self.returns_win = z((t, n), torch.float32)
        self.returns_vp = z((t, n), torch.float32)
        self.defcon_risk_target = z((t, n), torch.float32)
        self.learner = z((t, n), torch.float32)
        self.players = z((t, n), torch.int8)
        self.values_win = z((t, n), torch.float32)
        #: pi_ref's log-probabilities of every row, written by the update's pass over the rows.
        self.ref_log_p = torch.zeros((t * n, self.action_dim), dtype=torch.float32)
        #: --update-bf16: the old log-probabilities from the update's own (bf16) forward, written by the same pass.
        self.old_log_p_amp: Optional[torch.Tensor] = torch.zeros(t * n, dtype=torch.float32) if old_log_p else None
        self._pd = GrowRows()
        self._as = GrowRows()
        #: The pre-deal rows of the K rollouts (obs, target, and under --side-independent-update whether a row is the
        #: US network's), in rollout order; None when there are none.
        self.pd_obs: Optional[torch.Tensor] = None
        self.pd_tgt: Optional[torch.Tensor] = None
        self.pd_us: Optional[torch.Tensor] = None
        #: The afterstate rows likewise, with each row's kind.
        self.as_obs: Optional[torch.Tensor] = None
        self.as_tgt: Optional[torch.Tensor] = None
        self.as_kind: Optional[torch.Tensor] = None
        self.as_us: Optional[torch.Tensor] = None
        self.filled = 0

    @property
    def rows(self) -> int:
        return self.buffer_size * self.num_envs

    def flat(self, name: str) -> torch.Tensor:
        """A per-step field (`STEP_FIELDS`) as (rows, ...): a view (for "obs", the host's `host_rows` rows)."""
        if name not in STEP_FIELDS:
            raise KeyError(f"{name} is not one of the store's per-step fields {STEP_FIELDS}")
        x = getattr(self, name)
        return x.view(-1, *x.shape[2:])

    def split_rows(self, idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Row indices `idx` reordered with the rows whose observation is on the host first; those host rows; and the
        others' rows of the device buffer (`dev_obs`). A chunk's rows are a set: their order within it is free."""
        on_host = idx < self.host_rows
        idx_h, idx_d = idx[on_host], idx[~on_host]
        return torch.cat([idx_h, idx_d]), idx_h, idx_d - self.host_rows

    def all_obs(self) -> torch.Tensor:
        """Every row's observation, on the host (a copy; for checks, not the update)."""
        assert self.dev_obs is not None
        return torch.cat([self.flat("obs"), self.dev_obs.cpu()])

    def clear(self) -> None:
        self._pd.reset()
        self._as.reset()
        self.pd_obs = self.pd_tgt = self.pd_us = None
        self.as_obs = self.as_tgt = self.as_kind = self.as_us = None
        self.dev_obs = None
        self.filled = 0

    def put(self, k: int, buf: RolloutBuffer,
            pd: Optional[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = None,
            after: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]] = None) -> None:
        """Copy rollout `k` from the device buffer `buf` (its returns and raw advantages computed) with its pre-deal
        rows `pd` (obs, target, is-US) and afterstate rows `after` (obs, target, kind, is-US)."""
        if k != self.filled or k >= self.rollouts:
            raise RuntimeError(f"rollout {k} stored out of order (expected {self.filled} of {self.rollouts})")
        if buf.buffer_size != self.rollout_size or buf.num_envs != self.num_envs or buf.obs_dim != self.obs_dim:
            raise ValueError("a rollout of another shape than the store's")
        sl = slice(k * self.rollout_size, (k + 1) * self.rollout_size)
        for name in STEP_FIELDS:
            if name == "obs" and k == self.rollouts - 1:
                # Left in the device buffer, which the next collection overwrites only after the update.
                self.dev_obs = buf.obs.view(-1, self.obs_dim)
                continue
            getattr(self, name)[sl].copy_(getattr(buf, name))
        if pd is not None:
            self._pd.append(obs=pd[0], tgt=pd[1].float(), **({} if pd[2] is None else {"us": pd[2]}))
        if after is not None:
            self._as.append(obs=after[0], tgt=after[1].float(), kind=after[2].long(),
                            **({} if after[3] is None else {"us": after[3]}))
        self.filled += 1

    def finalize(self) -> None:
        """After the K-th rollout: the extra rows joined, and the advantages normalised over every row at once."""
        if self.filled != self.rollouts:
            raise RuntimeError(f"{self.filled} of {self.rollouts} rollouts stored")
        self.pd_obs, self.pd_tgt, self.pd_us = self._pd.get("obs"), self._pd.get("tgt"), self._pd.get("us")
        self.as_obs, self.as_tgt = self._as.get("obs"), self._as.get("tgt")
        self.as_kind, self.as_us = self._as.get("kind"), self._as.get("us")
        self.normalise_advantages()

    def add(self, *args: object, **kwargs: object) -> None:          # type: ignore[override]
        raise NotImplementedError("a RolloutStore is filled from whole rollouts (put), not step by step")

    def compute_gae(self, *args: object, **kwargs: object) -> None:  # type: ignore[override]
        raise NotImplementedError("each rollout's GAE is computed in the device buffer before it is stored")

    def get_batches(self, *args: object,  # type: ignore[override]
                    **kwargs: object) -> Iterator[Tuple[torch.Tensor, ...]]:
        raise NotImplementedError("the update reads a RolloutStore through ChunkLoader")


class ChunkLoader:
    """Brings chunks of rows of host tensors to `device`, one request ahead of the consumer.

    Each request is a list of (host tensor, row indices, free rows); `iterate` yields, per request, the selected rows
    of each tensor on the device, in order, each in a tensor with that many more rows left unwritten after them. On
    CUDA a worker thread gathers the next request's rows into pinned staging buffers and copies them on a stream of its
    own while the consumer computes on the current one -- the copy and the gather overlap the update's kernels; the
    consumer's stream waits for a chunk's copy before reading it, and two staging slots alternate, each reused only
    after its last copy has finished. On the CPU the rows are gathered in place, synchronously."""

    def __init__(self, device: torch.device) -> None:
        self.device = torch.device(device)
        self._cuda = self.device.type == "cuda"
        self._pool: Optional[concurrent.futures.ThreadPoolExecutor] = (
            concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="rollout-store")
            if self._cuda else None)
        self._stream: Optional[torch.cuda.Stream] = torch.cuda.Stream(self.device) if self._cuda else None
        self._staging: Dict[Tuple[int, int], torch.Tensor] = {}
        self._slot_event: List[Optional[torch.cuda.Event]] = [None, None]

    def _stage(self, slot: int, j: int, src: torch.Tensor, n: int) -> torch.Tensor:
        tail = tuple(src.shape[1:])
        buf = self._staging.get((slot, j))
        if buf is None or buf.dtype != src.dtype or tuple(buf.shape[1:]) != tail or buf.shape[0] < n:
            cap = max(n, 0 if buf is None or tuple(buf.shape[1:]) != tail else int(buf.shape[0]))
            buf = torch.empty((cap, *tail), dtype=src.dtype, pin_memory=True)
            self._staging[(slot, j)] = buf
        return buf[:n]

    def _fetch(self, fields: Fields, slot: int) -> Tuple[List[torch.Tensor], Optional[torch.cuda.Event]]:
        if not self._cuda:
            out_cpu: List[torch.Tensor] = []
            for src, idx, free in fields:
                got = src.index_select(0, idx)
                if free:
                    got = torch.cat([got, got.new_empty((free, *got.shape[1:]))])
                out_cpu.append(got.to(self.device))
            return out_cpu, None
        assert self._stream is not None
        prev = self._slot_event[slot]
        if prev is not None:
            prev.synchronize()                 # the slot's staging buffers are free again
        out: List[torch.Tensor] = []
        with torch.cuda.device(self.device), torch.cuda.stream(self._stream):
            for j, (src, idx, free) in enumerate(fields):
                n = int(idx.numel())
                st = self._stage(slot, j, src, n)
                torch.index_select(src, 0, idx, out=st)
                if free:
                    dev = torch.empty((n + free, *src.shape[1:]), dtype=src.dtype, device=self.device)
                    dev[:n].copy_(st, non_blocking=True)
                    out.append(dev)
                else:
                    out.append(st.to(self.device, non_blocking=True))
            ev = torch.cuda.Event()
            ev.record(self._stream)
        self._slot_event[slot] = ev
        return out, ev

    def iterate(self, requests: Iterable[Fields]) -> Iterator[List[torch.Tensor]]:
        it = iter(requests)
        if not self._cuda:
            for fields in it:
                yield self._fetch(fields, 0)[0]
            return
        assert self._pool is not None
        first = next(it, None)
        if first is None:
            return
        slot = 0
        fut: Optional[concurrent.futures.Future] = self._pool.submit(self._fetch, first, slot)
        while fut is not None:
            out, ev = fut.result()
            nxt = next(it, None)
            slot = 1 - slot
            fut = self._pool.submit(self._fetch, nxt, slot) if nxt is not None else None
            cur = torch.cuda.current_stream(self.device)
            assert ev is not None
            cur.wait_event(ev)
            for t in out:
                t.record_stream(cur)
            yield out
