"""The rollout's host traffic without host syncs (ai/training/host_copies.py): the bytes that arrive are the plain
path's, and a rollout on the fast path stores every row the plain path stores, bit for bit.

**These tests are part of the acceptance of ANY change to the rollout (NashPGTrainer.collect_rollouts and what it
calls) or to the runner (bindings/ts_env.py, the batch runner).** Most of them need a GPU, so the routine suite --
run with CUDA hidden (CUDA_VISIBLE_DEVICES="") -- skips them, and a green routine run says nothing about the fast path.
Run them on the GPU, one pytest at a time:

    PYTHONPATH=. .venv/bin/python -m pytest -q tests/training/test_host_copies.py
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pytest
import torch

from ai.models.ladder_net import create_ladder_net
from ai.training import fast_host_allowlist
from ai.training.host_copies import PinnedGather, PinnedHostArrays, ReadBack, StagedCopy
from ai.training.nash_pg import NashPGTrainer
from bindings.ts_env import TsVectorizedEnv

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

CFG: Dict[str, Any] = dict(input_mode="grouped", aggregation="flatten", branch_head=True, play_mode_head=True,
                           entity_dim=16, entity_proj_dim=32, per_entity_heads=16, head_context=True,
                           head_static=True, head_entities="country", head_center=True, identity_dim=0,
                           drop_static=True, hidden_dim=64, num_res_blocks=0, num_attn_heads=4, card_lookup=False,
                           card_lookup_heads=0, card_lookup_dim=0, card_lookup_identity_dim=0,
                           categorical_value=False, side_nets=True,
                           card_self_attention=False, cross_attention=False)


def _trainer(fast: bool, envs: int = 32) -> NashPGTrainer:
    # Every stream the rollout draws from, seeded alike (the afterstate capture seeds itself from numpy's global one).
    torch.manual_seed(3)
    np.random.seed(3)
    dev = torch.device("cuda")
    t = NashPGTrainer(active_net=create_ladder_net(dev, **CFG), env=TsVectorizedEnv(num_envs=envs, base_seed=21),
                      num_envs=envs, buffer_size=48, lr=3e-4, eta=0.1, ref_update_freq=500, device=dev,
                      afterstate_value_coef=1.0, afterstate_frac=1.0, afterstate_advantage=True, per_player_gae=True,
                      predeal_value_coef=1.0, gae_lambda=0.96)
    t.fast_host_copies = fast
    return t


def _rows(t: NashPGTrainer) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for k, v in vars(t.buffer).items():
        if isinstance(v, torch.Tensor):
            out["buffer." + k] = v.detach().cpu().numpy()
    for i, r in enumerate(t._as_rows):
        for k, v in vars(r).items():
            if isinstance(v, torch.Tensor):
                out[f"as{i}.{k}"] = v.detach().cpu().numpy()
            elif isinstance(v, np.ndarray):
                out[f"as{i}.{k}"] = v
    for i, r in enumerate(t._predeal_rows):
        out[f"pd{i}.us"] = r.us.cpu().numpy()
        out[f"pd{i}.ussr"] = r.ussr.cpu().numpy()
        out[f"pd{i}.envs"] = np.asarray(r.envs)
    return out


def _cpu_trainer(**kw: Any) -> NashPGTrainer:
    args: Dict[str, Any] = dict(active_net=create_ladder_net(torch.device("cpu"), **CFG),
                                env=TsVectorizedEnv(num_envs=4), num_envs=4, buffer_size=8, lr=3e-4, eta=0.1,
                                ref_update_freq=500, cuda_graphs=False, device=torch.device("cpu"),
                                afterstate_value_coef=1.0, afterstate_frac=1.0, afterstate_advantage=True,
                                per_player_gae=True, predeal_value_coef=1.0, gae_lambda=0.96)
    args.update(kw)
    return NashPGTrainer(**args)


def test_the_fast_path_is_off_on_the_cpu() -> None:
    assert not _cpu_trainer()._fast_host_path()


def test_the_base_recipes_features_are_on_the_allow_list() -> None:
    """A trainer with the base recipe's rollout features has nothing blocking the fast path (on CUDA it takes it)."""
    assert fast_host_allowlist.blockers(_cpu_trainer()) == []


def test_a_feature_off_its_checked_value_takes_the_plain_path() -> None:
    t = _cpu_trainer()
    t.setup_explore_frac = 0.1
    assert fast_host_allowlist.blockers(t) == ["setup_explore_frac=0.1"]
    t = _cpu_trainer()
    t.restart_pool = object()
    assert [b.split("=")[0] for b in fast_host_allowlist.blockers(t)] == ["restart_pool"]


def test_an_attribute_nobody_reviewed_takes_the_plain_path() -> None:
    """A feature added to the trainer later is not on the allow-list until someone checks it: the plain path."""
    t = _cpu_trainer()
    setattr(t, "some_new_feature", 0)           # what a new __init__ line would add
    assert fast_host_allowlist.blockers(t) == ["unreviewed attributes: some_new_feature"]


def test_every_checked_feature_is_a_reviewed_attribute() -> None:
    assert not set(fast_host_allowlist.SAFE) - fast_host_allowlist.REVIEWED


@needs_gpu
def test_a_staged_copy_brings_each_array_unchanged() -> None:
    rng = np.random.default_rng(0)
    arrays = [rng.random(1000).astype(np.float32), rng.integers(-1, 2, 1000).astype(np.int8),
              rng.random(1000) < 0.5, rng.integers(0, 10, (7, 3)).astype(np.int64), np.zeros(0, dtype=np.float32),
              rng.random(5)]
    st = StagedCopy(torch.device("cuda"))
    for _ in range(3):            # the slots are reused
        got = st.copy(arrays)
        for a, g in zip(arrays, got):
            plain = torch.from_numpy(a).to("cuda")
            assert g.dtype == plain.dtype and g.shape == plain.shape and torch.equal(g, plain)


@needs_gpu
def test_a_pinned_gather_equals_the_fancy_index_copy() -> None:
    rng = np.random.default_rng(1)
    a = rng.random((64, 40)).astype(np.float32)
    g = PinnedGather(torch.device("cuda"))
    for rows in (np.array([3, 1, 60, 3]), np.arange(64), np.array([], dtype=np.int64)):
        got = g.copy(a, rows, 33)
        assert torch.equal(got, torch.from_numpy(np.array(a[rows, :33])).to("cuda"))


@needs_gpu
def test_one_read_back_equals_each_cpu_read() -> None:
    a = torch.randint(0, 300, (1024,), device="cuda")
    v = torch.randn(1024, device="cuda")
    m = torch.rand(3, 5, device="cuda") > 0.5
    rb = ReadBack()
    for _ in range(3):
        got = rb.read([a, v, m])
        for g, t in zip(got, (a, v, m)):
            ref = t.cpu().numpy()
            assert g.dtype == ref.dtype and g.shape == ref.shape and np.array_equal(g, ref)


@needs_gpu
def test_registered_host_memory_copies_without_blocking_and_unchanged() -> None:
    a = np.random.default_rng(2).random((256, 100)).astype(np.float32)
    pins = PinnedHostArrays()
    try:
        t = pins.tensor(a)
        assert t.is_pinned()
        got = t.to("cuda", torch.float32, non_blocking=True)
        torch.cuda.synchronize()
        assert torch.equal(got, torch.from_numpy(a).to("cuda"))
        pins.tensor(a)
        assert len(pins) == 1                     # registered once per address
    finally:
        pins.release()


@needs_gpu
def test_a_fast_rollout_stores_the_plain_rollouts_rows_bit_for_bit() -> None:
    got = {}
    for fast in (False, True):
        t = _trainer(fast)
        assert t._fast_host_path() is fast
        torch.manual_seed(11)
        t.collect_rollouts()
        torch.cuda.synchronize()
        got[fast] = _rows(t)
        if t._pins is not None:
            t._pins.release()
    assert got[False].keys() == got[True].keys()
    assert any(k.startswith("pd") for k in got[False]) and any(k.startswith("as") for k in got[False])
    # Every stored tensor exactly -- roll faces, die averages, advantages and returns included (the roll faces are
    # reproducible since the chance-outcome dedup compares member bytes only, eb5107c). NaN where both have NaN.
    differ = [k for k in got[False] if not np.array_equal(got[False][k], got[True][k], equal_nan=True)]
    assert not differ, differ[:10]
