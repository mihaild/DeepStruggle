"""--overlap-rollout on the GPU (ai/training/overlap.py). Part of the acceptance of the flag, and of any later change to
the rollout, the update thread or the capture guard; skipped without a GPU (the routine suite hides CUDA). Run alone on
an idle GPU, one pytest at a time:

    PYTHONPATH=.:build/release .venv/bin/python -m pytest -q -s tests/training/test_overlap_rollout_gpu.py

What it shows:

* the first attempt's failure, reduced to its mechanism: a CUDA-graph capture in the default "global" mode on one
  thread, while another thread syncs, fails (in a subprocess: the errors must not reach this process's context);
  the same capture in "thread_local" mode does not stop the other thread; and the guard refuses a capture in the
  window before any CUDA call;
* overlapped rollouts are the serial schedule's bit for bit on CUDA -- graphs on, the update compiled, the fast host
  copies off and on -- with the update's kernels genuinely running beside the rollout (lr 0, so the network stays put
  and every rollout can be compared exactly; the update still runs every kernel);
* a run with a moving network keeps the actor at the learner's weights from before each update, finite losses, and no
  CUDA error, over many windows.
"""

from __future__ import annotations

import math
import subprocess
import sys
import textwrap
from typing import Any, Dict, List

import pytest
import torch

from ai.training.graphed_forward import GraphedForward, forbid_captures
from ai.models.ladder_net import create_ladder_net
from tests.training.test_overlap_rollout import (CFG, ENVS, ITERS, STEPS, _interleaved, _Record, _serial, _same,
                                                 _trainer, _weights)

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

_RACE = textwrap.dedent('''
    import sys, threading, torch
    mode = sys.argv[1]
    dev = torch.device("cuda")
    x = torch.randn(1 << 16, device=dev)
    torch.cuda.synchronize()
    capturing, synced = threading.Event(), threading.Event()
    errors = {}
    def capture():
        g = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g, capture_error_mode=mode):   # RolloutBuffer's GAE graph: the default, "global"
                y = x * 2.0
                capturing.set()
                synced.wait(30)
                y = y + 1.0
        except Exception as e:
            errors["capture"] = repr(e)
    th = threading.Thread(target=capture)
    th.start()
    assert capturing.wait(30)
    try:
        float(x.sum().item())          # what the update does thousands of times an update: a device read
    except Exception as e:
        errors["other thread"] = repr(e)
    synced.set()
    th.join()
    print("ERRORS", errors)
''')


def _race(mode: str) -> str:
    out = subprocess.run([sys.executable, "-c", _RACE, mode], capture_output=True, text=True, timeout=300)
    return out.stdout + out.stderr


@needs_gpu
def test_the_first_attempts_failure_a_global_capture_beside_a_syncing_thread() -> None:
    got = _race("global")
    print(got)
    line = [ln for ln in got.splitlines() if ln.startswith("ERRORS")]
    assert line and line[0] != "ERRORS {}", got
    assert "capturing" in got or "capture" in got


@needs_gpu
def test_a_thread_local_capture_leaves_the_other_thread_alone() -> None:
    got = _race("thread_local")
    print(got)
    assert "ERRORS {}" in got, got


@needs_gpu
def test_the_guard_refuses_a_capture_in_the_window_before_any_cuda_call() -> None:
    net = create_ladder_net(torch.device("cuda"), **CFG).eval()
    with forbid_captures("a test window"):
        with pytest.raises(RuntimeError, match="forbidden while a test window"):
            GraphedForward(net, 8, 3824, 220, torch.device("cuda"))


def _gpu(**kw: Any) -> Dict[str, Any]:
    return dict(device=torch.device("cuda"), cuda_graphs=True, **kw)


@needs_gpu
@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("compile_update", ["off", "max-autotune"])
def test_overlapped_rollouts_are_the_serial_schedules_bit_for_bit(fast: bool, compile_update: str) -> None:
    """lr 0: the network never moves, so every rollout -- the threaded run's, collected beside a running update, and
    the serial schedule's (each update after its rollout, on one thread, on the plain host path) -- must be equal bit
    for bit. With `fast` the threaded run takes the fast host copies."""
    t = _trainer(**_gpu(lr=0.0, compile_update=compile_update))
    t.fast_host_copies = fast
    forced = _interleaved(t)
    threaded = _Record(t).iterate(ITERS)
    assert forced["windows"] == ITERS - 1
    assert t._fast_host_path() is fast
    twin = _serial("rollout", **_gpu(lr=0.0, compile_update=compile_update))
    twin.fast_host_copies = False
    serial = _Record(twin).iterate(ITERS)
    assert serial.handoffs == threaded.handoffs
    for a, b in zip(threaded.iters, serial.iters):
        assert a["net"] == b["net"]
        for k in ("loss", "val_loss", "kl_div"):
            assert math.isclose(a["metrics"][k], b["metrics"][k], rel_tol=1e-4, abs_tol=1e-6), k


@needs_gpu
def test_many_windows_with_a_moving_network() -> None:
    t = _trainer(**_gpu(lr=1e-3, compile_update="max-autotune"))
    ok: List[bool] = []
    take = type(t)._overlap_take

    def check(self: Any, ov: Any, metrics: Dict[str, Any], steps: int) -> Any:
        ok.append(_same(_weights(ov.actor), before))
        return take(self, ov, metrics, steps)
    t.__class__ = type("Checked", (type(t),), {"_overlap_take": check})
    for _ in range(40):
        before = _weights(t.active_net)
        m = t.train_iteration()
        assert all(math.isfinite(float(m[k])) for k in ("loss", "val_loss", "kl_div"))
    torch.cuda.synchronize()
    assert len(ok) == 41 and all(ok)
    assert t.total_env_steps == 40 * ENVS * STEPS
