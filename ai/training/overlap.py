"""--overlap-rollout (B1; owner, 2026-12-14): the next rollout collected while the update trains on the last one.

The update is GPU-bound and the rollout CPU- and sync-bound (research/log/E7_training_throughput_profile.md, the
2026-12-11 profile of the base recipe), so run side by side an iteration costs about the longer of the two instead of
their sum. The price is staleness: the update of iteration k trains on the rollout collected during iteration k-1, by
the weights from before update k-1 -- data exactly one update old.

**Who does what.** The MAIN thread collects (the engine's parallel loops keep the one OpenMP pool the process shares
with torch, bindings/AGENTS.md); ONE persistent worker thread runs every update (`train_step`), also the first, which
runs alone so `torch.compile` and its autotuning time an idle GPU. Per iteration k:

1. the actor (a frozen copy of the learner's network) takes the learner's weights, theta_{k-1};
2. the worker starts update k on the ready rollout (collected by theta_{k-2});
3. the main thread collects rollout k+1 with the actor, on its own high-priority CUDA stream, drawing its moves from its
   own torch.Generator;
4. both join, the device is synchronised, and rollout k+1 becomes the ready one: its buffer copied for the update
   (`snapshot_buffer`) and its afterstate / pre-deal rows moved out of the trainer.

**What keeps the two threads apart.**

* Trainer state: the update reads the rollout's buffer and its afterstate / pre-deal rows from the trainer, and the
  rollout reads `active_net`. Those four attributes are `PhaseScoped`: a thread may hold its own value of each (the
  worker its rollout's copy, the main thread the actor) while every other thread sees the trainer's own. Everything
  else either thread touches is listed as safe in `SAFE` at the base recipe's value (or reviewed in
  fast_host_allowlist.REVIEWED); any other configuration is refused (`blockers`), since an option that hands data
  between rollout and update outside these four would race silently.
* Randomness: the rollout samples from its own generator (seeded once from torch's global stream), the update from the
  global one, so neither thread's draws depend on the other's timing: the run is as deterministic as a serial one.
* CUDA: no graph capture is allowed while both run (graphed_forward.forbid_captures) -- the root cause of the first
  attempt's intermittent failures (see below); every graph the rollout replays is captured in the serial first
  rollout. The rollout runs on its own non-blocking stream; the update on the worker's (the legacy default) stream.
  Tensors cross between the two only through the hand-off, whose every tensor stays referenced until the window it is
  read in has closed and the device has been synchronised, so the caching allocator never hands a block one stream
  still reads to the other (no record_stream needed).

**The first attempt's race** (branch `wip/overlap-rollout`, 104d464, "capture/reset errors"): it alternated two
`RolloutBuffer`s, the second a deepcopy made before any rollout. `RolloutBuffer.compute_gae` replays its backward
recursion as a CUDA graph captured on first use (`_gae_backward_graphed`), so the second buffer captured its graph the
first time it was filled -- in the rollout thread, while the first update ran on the main thread. That capture used
the default "global" capture mode (only the network graphs had been switched to "thread_local"), in which every unsafe
call of any other thread during the capture -- the update's `.item()` syncs, the caching allocator's `cudaMalloc` --
fails with "operation not permitted when stream is capturing" and invalidates the capture, whose end and the graph's
`reset()` then fail in the rollout thread. Whether it struck depended on whether the update's tail overlapped that one
capture: intermittent, once per process. Here only one buffer ever computes GAE (the update reads a copy), its graph is
captured in the serial first rollout, and any capture inside the window raises instead of racing.
"""

from __future__ import annotations

import copy
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Generic, Iterator, List, Optional, TypeVar, overload

import numpy as np
import torch
import torch.nn as nn

from ai.training import fast_host_allowlist
from ai.training.rollout_buffer import RolloutBuffer

T = TypeVar("T")


class PhaseScoped(Generic[T]):
    """A trainer attribute of which a thread may hold its own value while the overlapped iteration runs.

    The value lives in the instance's `__dict__` under the attribute's own name, so with --overlap-rollout off (the
    trainer's `_overlap` is None) a read or a write is the plain attribute's, and `vars(trainer)` is unchanged. With it
    on, a thread inside `OverlapState.scope(name=value)` reads and writes its own value instead."""

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    @overload
    def __get__(self, obj: None, objtype: Optional[type] = None) -> "PhaseScoped[T]": ...

    @overload
    def __get__(self, obj: object, objtype: Optional[type] = None) -> T: ...

    def __get__(self, obj: Optional[object], objtype: Optional[type] = None) -> Any:
        if obj is None:
            return self
        d = obj.__dict__
        ov = d.get("_overlap")
        if ov is not None:
            mine = getattr(ov.local, "values", None)
            if mine is not None and self.name in mine:
                return mine[self.name]
        try:
            return d[self.name]
        except KeyError:
            raise AttributeError(self.name) from None

    def __set__(self, obj: object, value: T) -> None:
        d = obj.__dict__
        ov = d.get("_overlap")
        if ov is not None:
            mine = getattr(ov.local, "values", None)
            if mine is not None and self.name in mine:
                mine[self.name] = value
                return
        d[self.name] = value


#: Every option the overlapped iteration is checked at, with that value (the base recipe's, E9-A48-R219-S45 / R226):
#: the fast host path's rollout features (each is also something the rollout writes and the update reads, or a
#: per-rollout controller), less the overlap's own flag, and the update's options that read the rollout's state or
#: change with it. Read with getattr, so a name a trainer does not have counts as its safe value.
SAFE: Dict[str, Any] = {
    **fast_host_allowlist.SAFE,
    # The update recomputes the old log-probabilities from the current network (one update past the behaviour policy).
    "update_bf16": False,
    # The KL stop measures against the stored behaviour log-probabilities, one update old.
    "target_kl": 0.0,
    # Per-rollout controllers the rollout moves and the update reads (entropy coefficients, the WoLF seat weight).
    "entropy_ceiling": 0.0, "setup_entropy_floor": 0.0, "wolf_seat_weight": False,
    # Per-row records the rollout writes beside the buffer and the update reads.
    "update_learner_rows_only": False, "_learner_seat_rows": None, "_row_temp": None, "_behaviour_w": None,
    "_value_rows": None, "_prior_beta_rows": None, "_cf_adv": None,
    # Data the update takes from elsewhere during the update.
    "teacher_net": None, "_sg": None, "searched_games_workers": 0, "_store": None,
    # Two phases under two locks is the serial schedule.
    "phase_lock_path": None,
}


def blockers(trainer: Any) -> List[str]:
    """Why `trainer` may not overlap its rollout with its update ([] if it may): each `SAFE` option off its checked
    value, a buffer with held rows, and any attribute not reviewed (fast_host_allowlist.REVIEWED)."""
    out: List[str] = []
    for name, safe in SAFE.items():
        v = getattr(trainer, name, safe)
        ok = (not v) if name == "phase_lock_path" else (v is None) if safe is None else \
            (isinstance(v, (bool, int, float)) and v == safe)
        if not ok:
            out.append(f"{name}={v!r}")
    buf = trainer.__dict__.get("buffer")
    if buf is not None and bool(getattr(buf, "uses_hold", False)):
        out.append("buffer.uses_hold=True")
    unknown = sorted(set(vars(trainer)) - fast_host_allowlist.REVIEWED)
    if unknown:
        out.append("unreviewed attributes: " + ", ".join(unknown))
    return out


def snapshot_buffer(buf: RolloutBuffer) -> RolloutBuffer:
    """A copy of a filled rollout buffer for the update to read while the rollout refills `buf`: every tensor cloned
    (on the current stream), every array and container copied, the GAE graph and its static tensors left behind (the
    copy never computes GAE). The same values, so the update reads exactly what it would have read from `buf`."""
    snap = copy.copy(buf)
    for k, v in vars(buf).items():
        if k in ("_gae_graph", "_gae_static"):
            continue
        if isinstance(v, torch.Tensor):
            setattr(snap, k, v.clone())
        elif isinstance(v, np.ndarray):
            setattr(snap, k, v.copy())
        elif isinstance(v, (dict, list)):
            setattr(snap, k, copy.deepcopy(v))
    snap._gae_graph = None
    snap._gae_graph_key = None
    snap._gae_static = {}
    return snap


def tensors_in(obj: Any, out: List[torch.Tensor], depth: int = 3) -> List[torch.Tensor]:
    """Every tensor reachable from `obj` (an object's attributes, lists, tuples, dicts), `depth` levels down."""
    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif depth > 0:
        if isinstance(obj, (list, tuple)):
            for x in obj:
                tensors_in(x, out, depth - 1)
        elif isinstance(obj, dict):
            for x in obj.values():
                tensors_in(x, out, depth - 1)
        elif hasattr(obj, "__dict__") and not isinstance(obj, (nn.Module, type)):
            for x in vars(obj).values():
                tensors_in(x, out, depth - 1)
    return out


@dataclass
class Handoff:
    """A collected rollout waiting for its update."""
    buffer: RolloutBuffer                 # the update's copy of the rollout buffer (`snapshot_buffer`)
    as_rows: List[Any]                    # the rollout's afterstate rows
    predeal_rows: List[Any]               # and its pre-deal rows
    steps: int                            # env steps it collected: counted when the update takes it
    metrics: Dict[str, Any]               # collect_rollouts' metrics, reported with the update that trains on it
    version: int                          # updates the learner had made when the actor took its weights
    #: Every tensor the rows hold: they were made on the rollout's stream and are read on the update's, so they are
    #: released only once the window that reads them has closed and the device is synchronised.
    keep: List[torch.Tensor] = field(default_factory=list)


class OverlapState:
    """The overlapped iteration's own state: the actor, the worker, the rollout's stream and generator, the rollout
    waiting for its update, and each thread's `PhaseScoped` values (`local`)."""

    def __init__(self, learner: nn.Module, device: torch.device) -> None:
        self.device = device
        self.local = threading.local()
        self.actor: nn.Module = copy.deepcopy(learner).eval()
        for p in self.actor.parameters():
            p.requires_grad_(False)
        self.cuda = device.type == "cuda"
        #: The rollout's stream: non-blocking (no implicit order with the legacy stream the update runs on) and of
        #: high priority -- its kernels are few and latency-bound, the update's many and throughput-bound.
        self.stream: Optional[torch.cuda.Stream] = (torch.cuda.Stream(device=device, priority=-1)
                                                    if self.cuda else None)
        #: The rollout's sampling stream, seeded from torch's global CPU stream (restored by a resume).
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(int(torch.randint(0, 2 ** 62, (1,), dtype=torch.int64).item()))
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nashpg-update",
                                           initializer=self._init_worker,
                                           initargs=(torch.get_num_threads(), self._device_index()))
        self.ready: Optional[Handoff] = None
        #: Whether the first update has run (alone: compile and autotuning see an idle GPU).
        self.warm = False
        #: Updates finished; the actor's weights are the learner's as of `actor_version` of them.
        self.updates = 0
        self.actor_version = -1
        #: Recorded on the main thread's stream right after the actor's weights were copied: the rollout's stream waits
        #: for it (and so for everything issued before, such as the last hand-off's copy of the buffer it refills), not
        #: for whatever the update thread has issued on that stream since.
        self.actor_synced: Optional[torch.cuda.Event] = None

    def _device_index(self) -> Optional[int]:
        """The CUDA device's index -- the trainer's device is usually plain "cuda", which `torch.cuda.set_device`
        refuses -- read on the main thread (the current device is per thread); None on the CPU."""
        if not self.cuda:
            return None
        return self.device.index if self.device.index is not None else torch.cuda.current_device()

    def _init_worker(self, threads: int, device_index: Optional[int]) -> None:
        # The worker's own thread-local settings, as the main thread's: torch's intra-op threads, the device.
        torch.set_num_threads(threads)
        if device_index is not None:
            torch.cuda.set_device(device_index)

    @contextmanager
    def scope(self, **values: Any) -> Iterator[None]:
        """Within, on this thread only: the trainer's `PhaseScoped` attributes named here read and write these."""
        prev = getattr(self.local, "values", None)
        self.local.values = dict(values)
        try:
            yield
        finally:
            self.local.values = prev

    @contextmanager
    def on_rollout_stream(self) -> Iterator[None]:
        """The rollout's CUDA work on its own stream, ordered after the actor's weights were copied (`actor_synced`).
        The caller orders anything after it that reads its results (`after_rollout`, or `quiesce`)."""
        if self.stream is None:
            yield
            return
        if self.actor_synced is None:
            raise RuntimeError("--overlap-rollout: a rollout before the actor took the learner's weights")
        self.stream.wait_event(self.actor_synced)
        with torch.cuda.stream(self.stream):
            yield

    def after_rollout(self) -> None:
        """The current stream ordered after all the rollout's work (its buffer is about to be copied)."""
        if self.stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self.stream)

    def sync_actor(self, learner: nn.Module) -> None:
        """The actor takes the learner's current weights, in place (its CUDA graph keeps reading the same storage), on
        the current stream -- ahead of any update kernel issued after."""
        src = learner.state_dict()
        dst = self.actor.state_dict()
        if src.keys() != dst.keys():
            raise RuntimeError("--overlap-rollout: the learner's state no longer matches the actor copied from it")
        with torch.no_grad():
            for k, v in dst.items():
                v.copy_(src[k])
        self.actor_version = self.updates
        if self.cuda:
            self.actor_synced = torch.cuda.Event()
            self.actor_synced.record()

    def submit(self, fn: Any, *args: Any) -> "Future[Any]":
        return self.executor.submit(fn, *args)

    def quiesce(self) -> None:
        """Every CUDA stream of the device drained (both threads' work): after it, any tensor may be freed or reused."""
        if self.cuda:
            torch.cuda.synchronize(self.device)
