"""One side's network of an A39 (--ladder-side-nets) state taken out alone and put back (tools/lib/side_nets.py; owner,
2026-11-26: a seat-locked run trains that side's network alone, the other side not built, run or kept in the
optimizer).

Held to: the round trip is the identity, bit for bit, and the side left out is the base's exactly; the network taken
out computes what the A39 network computes on its side's rows; a resume state taken out restores that side's weights,
pi_ref and Adam moments into a plain network; a launch resuming it must be seat-locked to it; and a locked run on it,
put back, leaves the other side bit-identical."""

from __future__ import annotations

import copy
import os
from typing import Any, Dict

import pytest
import torch

from ai.models import ladder_net as ln
from ai.models.ladder_net import LadderNet, create_ladder_net
from ai.training.generic_trainer import check_side_only, load_resume_state, save_resume_state
from ai.training.nash_pg import NashPGTrainer
from ai.training.opponent_pool import OpponentPool
from bindings.ts_env import TsVectorizedEnv
from tests.training.test_side_split import CFG, _batch
from tools.lib.side_nets import USSR_PREFIX, combine, combine_resume, combine_sides, extract, side_state


def _a39(seed: int = 0) -> LadderNet:
    torch.manual_seed(seed)
    return create_ladder_net("cpu", **{**CFG, "side_nets": True})


def _plain(seed: int = 1) -> LadderNet:
    torch.manual_seed(seed)
    return create_ladder_net("cpu", **CFG)


def _trainer(net: torch.nn.Module, **kw: Any) -> NashPGTrainer:
    args: Dict[str, Any] = dict(active_net=net, env=TsVectorizedEnv(num_envs=8, base_seed=5), num_envs=8,
                                buffer_size=48, batch_size=96, lr=3e-4, eta=0.1, ref_update_freq=500,
                                cuda_graphs=False, device=torch.device("cpu"), per_player_gae=True,
                                afterstate_value_coef=1.0, afterstate_frac=1.0, predeal_value_coef=1.0,
                                adv_norm_learner_only=True, update_learner_rows_only=True)
    args.update(kw)
    return NashPGTrainer(**args)


@pytest.mark.parametrize("side", ["us", "ussr"])
def test_the_round_trip_is_the_identity_and_keeps_the_other_side_bit_for_bit(side: str) -> None:
    base = _a39().state_dict()
    assert all(torch.equal(a, b) for a, b in zip(combine(extract(base, side), base, side).values(), base.values()))
    other = _plain(7).state_dict()                     # another network in the side's place
    if "obs_features" in base:
        other["obs_features"] = base["obs_features"].clone()
    out = combine(other, base, side)
    assert list(out) == list(base)
    for k, v in out.items():
        mine = k.startswith(USSR_PREFIX) == (side == "ussr")
        name = k[len(USSR_PREFIX):] if k.startswith(USSR_PREFIX) else k
        assert torch.equal(v, other[name] if mine else base[k]), k


@pytest.mark.parametrize("side", ["us", "ussr"])
def test_the_network_taken_out_computes_what_its_side_did(side: str) -> None:
    a39 = _a39().eval()
    one = _plain().eval()
    one.load_state_dict(side_state(a39.state_dict(), side))
    obs, masks = _batch(64)
    us = obs[:, ln.ColdWarNetV2.GLOBAL_OFFSET + ln.I_AM_US_GLOBAL] > 0.5
    rows = us if side == "us" else ~us
    with torch.no_grad():
        a, b = a39(obs[rows], masks[rows]), one(obs[rows], masks[rows])
    for x, y in zip(a, b):
        assert torch.equal(x, y)


def test_combine_refuses_what_does_not_fit() -> None:
    base = _a39().state_dict()
    with pytest.raises(ValueError, match="itself a --ladder-side-nets"):
        combine(base, base, "ussr")
    small = create_ladder_net("cpu", **{**CFG, "hidden_dim": 32}).state_dict()
    with pytest.raises(ValueError, match="shape"):
        combine(small, base, "ussr")


def test_a_resume_state_taken_out_restores_that_sides_weights_reference_and_moments(tmp_path: Any) -> None:
    t = _trainer(_a39())
    t.collect_rollouts()
    t.train_step()
    path = os.path.join(tmp_path, "resume_1000steps.pt")
    save_resume_state(path, t.active_net, t, 3, 1000, 1.0, seed=45)
    blob = torch.load(path, weights_only=False)
    side = extract(blob, "ussr", source=path)
    assert side["side_only"] == "ussr" and side["total_env_steps"] == 1000
    out = os.path.join(tmp_path, "side-ussr_resume_1000steps.pt")
    torch.save(side, out)
    t2 = _trainer(_plain())
    state = load_resume_state(out, t2.active_net, t2, seed=45)
    assert state["side_only"] == "ussr" and state["total_env_steps"] == 1000
    a39 = dict(t.active_net.named_parameters())
    ref = t.reference_net.state_dict()
    moved = 0
    for n, p in t2.active_net.named_parameters():
        assert torch.equal(p, a39[USSR_PREFIX + n]), n
        old = t.optimizer.state.get(a39[USSR_PREFIX + n], {})
        new = t2.optimizer.state.get(p, {})
        assert ("exp_avg" in old) == ("exp_avg" in new), n          # a parameter no loss reached has no moments
        if "exp_avg" in old:
            assert torch.equal(new["exp_avg"], old["exp_avg"]) and torch.equal(new["exp_avg_sq"], old["exp_avg_sq"]), n
            moved += 1
    assert moved > 10
    for k, v in t2.reference_net.state_dict().items():
        assert torch.equal(v, ref[USSR_PREFIX + k]), k
    with pytest.raises(ValueError, match="already the ussr network"):
        extract(side, "ussr")


@pytest.mark.parametrize("kw, needle", [
    (dict(opponent_lock_side="us"), "--opponent-lock-side ussr"),
    (dict(opponent_frac=0.5), "--opponent-frac 1.0"),
    (dict(update_learner_rows_only=False), "--update-learner-rows-only"),
])
def test_a_side_only_state_must_be_played_seat_locked(kw: Dict[str, Any], needle: str) -> None:
    good: Dict[str, Any] = dict(opponent_lock_side="ussr", opponent_frac=1.0, update_learner_rows_only=True)
    check_side_only("ussr", _plain(), **good)
    with pytest.raises(ValueError, match=needle):
        check_side_only("ussr", _plain(), **{**good, **kw})


def test_a_side_only_state_is_not_loaded_into_a_side_split_network() -> None:
    with pytest.raises(ValueError, match="without --ladder-side-nets"):
        check_side_only("ussr", _a39(), "ussr", 1.0, True)
    check_side_only(None, _a39(), None, 0.0, False)


def test_a_locked_run_on_the_side_alone_leaves_the_other_side_bit_identical() -> None:
    """The exploiter route: the USSR network alone trains against the frozen A39 base in the US seat, and put back it
    is the base on the US side exactly."""
    base = _a39()
    base_sd = {k: v.clone() for k, v in base.state_dict().items()}
    one = _plain()
    one.load_state_dict(side_state(base_sd, "ussr"))
    t = _trainer(one)
    t.opponent_pool = OpponentPool([copy.deepcopy(base).eval()], num_envs=8, frac=1.0, seed=3, lock_learner_side=-1)
    t.collect_rollouts()
    t.train_step()
    out = combine(one.state_dict(), base_sd, "ussr")
    assert all(torch.equal(out[k], base_sd[k]) for k in base_sd if not k.startswith(USSR_PREFIX))
    assert any(not torch.equal(out[k], base_sd[k]) for k in base_sd if k.startswith(USSR_PREFIX))


def _apart(net: LadderNet, seed: int) -> LadderNet:
    """`net` moved off its weights, so a row read by the wrong side's network shows."""
    with torch.no_grad():
        g = torch.Generator().manual_seed(seed)
        for p in net.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g))
    return net


def test_two_specialists_combined_compute_each_sides_outputs_bit_for_bit() -> None:
    """Owner, 2026-12-10: each side's network trained alone, put together as one A39 network with nothing of the base
    left -- every output of each seat's rows that side's network's, alone and in a batch of both seats."""
    base = _a39().state_dict()
    us = _apart(_plain(), 11).eval()
    ussr = _apart(_plain(), 12).eval()
    for one in (us, ussr):
        if "obs_features" in base:                     # a network built with a feature set records it
            one.get_buffer("obs_features").copy_(base["obs_features"])
    a39 = _a39(3).eval()
    a39.load_state_dict(combine_sides(us.state_dict(), ussr.state_dict(), base))
    obs, masks = _batch(64)
    seat_us = obs[:, ln.ColdWarNetV2.GLOBAL_OFFSET + ln.I_AM_US_GLOBAL] > 0.5
    with torch.no_grad():
        mixed = a39(obs, masks)
        for one, rows in ((us, seat_us), (ussr, ~seat_us)):
            want, got = one(obs[rows], masks[rows]), a39(obs[rows], masks[rows])
            for a, b, c in zip(want, got, mixed):
                assert torch.equal(a, b) and torch.equal(a, c[rows])
    out = combine_sides(us.state_dict(), ussr.state_dict(), base)
    assert list(out) == list(base)
    assert not any(out[k] is v for k, v in base.items() if k != "obs_features")


def _side_run(base: torch.nn.Module, blob: Dict[str, Any], side: str, tmp_path: Any) -> Dict[str, Any]:
    """`side`'s network taken out of `blob` and trained one update alone in its seat against the frozen base, as a
    seat-locked exploiter is: its resume state."""
    path = os.path.join(tmp_path, f"side-{side}_resume_1000steps.pt")
    torch.save(extract(blob, side, source="base"), path)
    t = _trainer(_plain())
    state = load_resume_state(path, t.active_net, t, seed=45)
    t.side_only = state["side_only"]
    t.opponent_pool = OpponentPool([copy.deepcopy(base).eval()], num_envs=8, frac=1.0, seed=3,
                                   lock_learner_side=1 if side == "us" else -1)
    t.collect_rollouts()
    t.train_step()
    out = os.path.join(tmp_path, f"{side}_resume_2000steps.pt")
    save_resume_state(out, t.active_net, t, 4, 2000, 2.0, seed=45)
    return torch.load(out, weights_only=False)


def test_two_side_runs_combine_into_one_resume_state(tmp_path: Any) -> None:
    """The two specialists' resume states joined: the A39 run resumed from it holds each side's weights, pi_ref and
    Adam moments (and step counts) as that side's own run left them, updates its sides apart, and carries no pool."""
    t = _trainer(_a39())
    t.collect_rollouts()
    t.train_step()
    base_path = os.path.join(tmp_path, "resume_1000steps.pt")
    save_resume_state(base_path, t.active_net, t, 3, 1000, 1.0, seed=45)
    base_blob = torch.load(base_path, weights_only=False)
    sides = {s: _side_run(t.active_net, base_blob, s, tmp_path) for s in ("us", "ussr")}
    out = combine_resume(sides["us"], sides["ussr"], base_blob, sources={"us": "a", "ussr": "b"})
    assert out["side_only"] is None and out["side_independent_update"] is True and out["opponent_pool"] is None
    assert out["total_env_steps"] == 2000 and out["combined_from"]["ussr"]["source"] == "b"
    path = os.path.join(tmp_path, "sides_resume_2000steps.pt")
    torch.save(out, path)
    t3 = _trainer(_a39(9), side_independent_update=True)
    state = load_resume_state(path, t3.active_net, t3, seed=45)
    assert state["side_only"] is None and state["total_env_steps"] == 2000
    params = dict(t3.active_net.named_parameters())
    moved = 0
    for side, blob in sides.items():
        prefix = USSR_PREFIX if side == "ussr" else ""
        names = blob["optimizer_param_names"]
        flat = [i for g in blob["optimizer_state_dict"]["param_groups"] for i in g["params"]]
        saved = {n: blob["optimizer_state_dict"]["state"].get(i) for i, n in zip(flat, names)}
        for n, v in blob["model_state_dict"].items():
            assert torch.equal(t3.active_net.state_dict()[prefix + n], v), n
        for n, v in blob["reference_state_dict"].items():
            assert torch.equal(t3.reference_net.state_dict()[prefix + n], v), n
        for n in names:
            new = t3.optimizer.state.get(params[prefix + n], {})
            old = saved[n]
            assert (old is None) == ("exp_avg" not in new), n
            if old is not None:
                assert all(torch.equal(new[k], old[k]) for k in ("step", "exp_avg", "exp_avg_sq")), n
                moved += 1
    assert moved > 20
    t3.collect_rollouts()
    t3.train_step()                                         # it trains as one run of both sides


def test_combine_resume_refuses_what_is_not_two_sides(tmp_path: Any) -> None:
    t = _trainer(_a39())
    path = os.path.join(tmp_path, "resume_1000steps.pt")
    save_resume_state(path, t.active_net, t, 3, 1000, 1.0, seed=45)
    blob = torch.load(path, weights_only=False)
    us, ussr = extract(blob, "us"), extract(blob, "ussr")
    with pytest.raises(ValueError, match="not the us network alone"):
        combine_resume(ussr, ussr, blob)
    with pytest.raises(ValueError, match="different seeds"):
        combine_resume(us, {**ussr, "seeds": {**ussr["seeds"], "seed_env": 7}}, blob)
    with pytest.raises(ValueError, match="--ladder-side-nets resume state"):
        combine_resume(us, ussr, us)
    assert combine_resume(us, ussr, blob)["total_env_steps"] == 1000
