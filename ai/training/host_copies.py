"""The rollout's per-step host <-> device traffic without a host sync (2026-12-11, the trainer profile's A1 / A3 / A4).

The rollout loop used to move its per-step host data with ~13 small pageable copies and two `.cpu()` reads a step, and
each pageable copy blocks the host until the stream has drained up to it. Here the same bytes move:

* `PinnedHostArrays`: the runner's own observation and mask buffers page-locked in place (`cudaHostRegister`), so a
  copy from them is a true asynchronous DMA -- the trainer issues the next step's copy right after `env.step`;
* `StagedCopy`: several small host arrays packed into one pinned buffer and sent in one non-blocking copy (A4);
* `PinnedGather`: rows of a host array gathered straight into a pinned buffer, then one non-blocking copy (A3);
* `ReadBack`: several device tensors read back in one copy (actions and the critic's values: one read a step).

Every helper moves the bytes it is given unchanged, so the tensors that arrive are the old path's bit for bit
(`tests/training/test_host_copies.py`). A pinned host buffer is reused only after the copy that last read it is known
done (an event per slot); a device result is a fresh allocation, valid for as long as it is referenced.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

#: Byte alignment of each array packed into a staging buffer (so every slice can be viewed as its dtype).
_ALIGN = 16


def _aligned(n: int) -> int:
    return -(-n // _ALIGN) * _ALIGN


def _cudart() -> Any:
    """torch's CUDA runtime bindings (cudaHostRegister / cudaHostUnregister)."""
    rt = torch.cuda.cudart()
    if rt is None:
        raise RuntimeError("no CUDA runtime")
    return rt


def torch_dtype(dt: np.dtype) -> torch.dtype:
    """The torch dtype of a numpy dtype (as `torch.from_numpy` maps it)."""
    return torch.from_numpy(np.empty(0, dtype=dt)).dtype


class PinnedHostArrays:
    """Numpy arrays whose memory is page-locked in place (`cudaHostRegister`), keyed by address.

    `tensor(a)` registers `a`'s memory the first time it is seen and returns `torch.from_numpy(a)`, which torch then
    copies to the device asynchronously under `non_blocking=True`. The caller owns the hazard any asynchronous copy
    has: the host memory must not change until the copy has run (the rollout's next write to the runner's buffers is
    the next `env.step`, after the step's read back, which follows every copy on the stream).

    Registered memory must stay allocated until it is unregistered, and the runner's buffers are freed or moved with
    no notice to their numpy views (a new feature set reallocates them; a dropped runner frees them). So the owner of
    the runner releases the registration first: `TsVectorizedEnv.host_pins` is this object, and the env calls
    `release()` before set_obs_features, before replacing its runner, and at its end. The next `tensor()` registers
    the buffer where it then is.
    """

    def __init__(self) -> None:
        self._reg: Dict[int, int] = {}

    def tensor(self, a: np.ndarray) -> torch.Tensor:
        if not a.flags["C_CONTIGUOUS"]:
            raise ValueError("PinnedHostArrays needs a C-contiguous array")
        ptr, nbytes = int(a.ctypes.data), int(a.nbytes)
        if self._reg.get(ptr) != nbytes:
            if ptr in self._reg:
                _cudart().cudaHostUnregister(ptr)
            rc = int(_cudart().cudaHostRegister(ptr, nbytes, 0))
            if rc != 0:
                raise RuntimeError(f"cudaHostRegister failed ({rc}) for {nbytes} bytes at {ptr:#x}")
            self._reg[ptr] = nbytes
        return torch.from_numpy(a)

    def release(self) -> None:
        for ptr in list(self._reg):
            _cudart().cudaHostUnregister(ptr)
        self._reg.clear()

    def __len__(self) -> int:
        return len(self._reg)

    def __del__(self) -> None:
        if self._reg and torch.cuda.is_available():
            self.release()


class _Slots:
    """A ring of pinned host buffers, each reused only once the copy that last read or wrote it is done."""

    def __init__(self, slots: int) -> None:
        self._bufs: List[Optional[torch.Tensor]] = [None] * slots
        self._events: List[Optional[torch.cuda.Event]] = [None] * slots
        self._k = 0

    def take(self, nbytes: int) -> Tuple[int, torch.Tensor]:
        k = self._k
        self._k = (k + 1) % len(self._bufs)
        ev = self._events[k]
        if ev is not None:
            ev.synchronize()
        buf = self._bufs[k]
        if buf is None or buf.numel() < nbytes:
            buf = torch.empty(max(nbytes, 2 * (0 if buf is None else buf.numel())), dtype=torch.uint8).pin_memory()
            self._bufs[k] = buf
        return k, buf

    def done(self, k: int) -> None:
        ev = torch.cuda.Event()
        ev.record()
        self._events[k] = ev


class StagedCopy:
    """Small host arrays to the device in ONE pinned, non-blocking copy: `copy([a, b, ...])` returns their device
    tensors (each array's own dtype and shape, the same bytes)."""

    def __init__(self, device: torch.device, slots: int = 2) -> None:
        self.device = device
        self._slots = _Slots(slots)

    def copy(self, arrays: Sequence[np.ndarray]) -> List[torch.Tensor]:
        arrs = [np.ascontiguousarray(a) for a in arrays]
        offs: List[int] = []
        total = 0
        for a in arrs:
            offs.append(total)
            total += _aligned(int(a.nbytes))
        k, buf = self._slots.take(max(total, _ALIGN))
        hb = buf.numpy()
        for a, o in zip(arrs, offs):
            hb[o:o + a.nbytes] = a.reshape(-1).view(np.uint8)
        dev = torch.empty(max(total, _ALIGN), dtype=torch.uint8, device=self.device)
        dev.copy_(buf[:dev.numel()], non_blocking=True)
        self._slots.done(k)
        return [dev[o:o + a.nbytes].view(torch_dtype(a.dtype)).view(a.shape) for a, o in zip(arrs, offs)]


class PinnedGather:
    """`a[rows, :width]` to the device through a pinned buffer: the rows are gathered on the host straight into the
    pinned buffer (no intermediate array) and copied without blocking. The same bytes as
    `torch.from_numpy(np.array(a[rows, :width])).to(device)`."""

    def __init__(self, device: torch.device, slots: int = 2) -> None:
        self.device = device
        self._slots = _Slots(slots)

    def copy(self, a: np.ndarray, rows: np.ndarray, width: int) -> torch.Tensor:
        src = a[:, :width]
        n = int(len(rows))
        shape = (n, int(src.shape[1]))
        nbytes = n * shape[1] * a.itemsize
        k, buf = self._slots.take(max(nbytes, _ALIGN))
        view = buf[:nbytes].numpy().view(a.dtype).reshape(shape)
        np.take(src, rows, axis=0, out=view)
        dev = torch.empty(shape, dtype=torch_dtype(a.dtype), device=self.device)
        dev.copy_(torch.from_numpy(view), non_blocking=True)
        self._slots.done(k)
        return dev


class ReadBack:
    """Several device tensors read back in ONE copy into pinned memory (their bytes packed on the device), then a wait
    for that copy alone: `read([actions, values])` returns numpy arrays equal to `[t.cpu().numpy() for t in ...]`."""

    def __init__(self, slots: int = 2) -> None:
        self._slots = _Slots(slots)

    def read(self, tensors: Sequence[torch.Tensor]) -> List[np.ndarray]:
        ts = [t.detach().contiguous() for t in tensors]
        sizes = [t.numel() * t.element_size() for t in ts]
        packed = torch.cat([t.reshape(-1).view(torch.uint8) for t in ts])
        k, buf = self._slots.take(max(int(packed.numel()), _ALIGN))
        host = buf[:packed.numel()]
        host.copy_(packed, non_blocking=True)
        self._slots.done(k)
        ev = self._slots._events[k]
        assert ev is not None
        ev.synchronize()
        hb = host.numpy()
        out: List[np.ndarray] = []
        o = 0
        for t, n in zip(ts, sizes):
            np_dt = torch.empty(0, dtype=t.dtype).numpy().dtype
            out.append(hb[o:o + n].copy().view(np_dt).reshape(tuple(t.shape)))
            o += n
        return out
