"""--resume-attach-level1 (P67): level 1 added in front of a trained plain network's resume state.

* The network and pi_ref play what they did (float64, on real rows, both sides), and hold one and the same level 1.
* Every saved Adam moment stays with its parameter, by name; level 1's start fresh, in groups of their own.
* --level1-warmup-steps counts from the branch point, and a continuation in place carries the ramp on, attaching nothing.
* What it is not defined for is refused; the flag is recorded, and names the branch rather than a recipe.
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest
import torch

import ai.training.generic_trainer as gt
from ai.models.ladder_net import LadderNet, create_ladder_net, level1_kept
from ai.training.fast_host_allowlist import blockers
from ai.training.generic_trainer import LEVEL1_PREFIXES, load_resume_state
from ai.training.nash_pg import make_optimizer
from ai.training.train import build_parser
from tests.training.test_grow import _batch, _blob, _max_rel_diff
from tests.training.test_two_level import SMALL, SMALL_L1, _apart
from tools.scripts import launch_flags, run_codes


def _plain(seed: int) -> LadderNet:
    torch.manual_seed(seed)
    return _apart(create_ladder_net("cpu", **SMALL), seed=seed + 5)


def _with_level1(seed: int) -> LadderNet:
    torch.manual_seed(seed)
    return create_ladder_net("cpu", **SMALL, level1=SMALL_L1)


def _is_level1(name: str) -> bool:
    return name.startswith(LEVEL1_PREFIXES)


def _target(apart: bool = True) -> Any:
    """A model with level 1 and a stub of the trainer the state is loaded into."""
    net, ref = _with_level1(21), _with_level1(22)
    l1 = [n for n, _ in net.named_parameters() if _is_level1(n)]
    opt = make_optimizer(net, 1e-3, 0.1, lr_mults={n: 0.25 for n in l1}, apart=l1 if apart else None)
    return net, SimpleNamespace(device=torch.device("cpu"), optimizer=opt, reference_net=ref)


def _read(net: LadderNet, obs: torch.Tensor, masks: torch.Tensor) -> List[torch.Tensor]:
    """The logits, values and DEFCON risk of `net`, a network with level 1 reading its own output, just computed."""
    net = net.double()
    x = obs.double()
    with torch.no_grad():
        if net.level1 is not None:
            kept = level1_kept(net, x)
            x = torch.cat([x, kept, x.new_zeros(x.shape[0], net.level1.input_width - kept.shape[1])], dim=1)
        return [t for t in net.forward_with_risk(x, masks) if isinstance(t, torch.Tensor)]


def test_the_network_and_pi_ref_play_what_they_did(tmp_path: Any) -> None:
    old, ref = _plain(1), _plain(2)
    path, _ = _blob(tmp_path, old, ref, ema=False)
    steps = int(torch.load(path, weights_only=False)["total_env_steps"])
    net, trainer = _target()
    got = load_resume_state(path, net, trainer, attach_level1=True)
    assert got["level1_warmup_start"] == steps
    mine, theirs = net.state_dict(), trainer.reference_net.state_dict()
    level1 = [k for k in mine if _is_level1(k)]
    assert any(k.startswith("ussr_net.") for k in level1) and any(k.startswith("level1.") for k in level1)
    assert all(torch.equal(mine[k], theirs[k]) for k in level1)
    assert not any(bool(mine[k].any()) for k in level1 if ".readin_" in k)
    assert all(torch.equal(v, mine[k]) for k, v in old.state_dict().items())
    assert all(torch.equal(v, theirs[k]) for k, v in ref.state_dict().items())
    obs, masks = _batch()
    with torch.no_grad():
        assert not bool(level1_kept(net, obs).any())                     # what level 1 keeps goes through its read-ins
    assert _max_rel_diff(_read(old, obs, masks), _read(net, obs, masks)) == 0.0
    assert _max_rel_diff(_read(ref, obs, masks), _read(trainer.reference_net, obs, masks)) == 0.0


@pytest.mark.parametrize("apart", [True, False])
def test_every_saved_moment_stays_and_level_1_starts_fresh(tmp_path: Any, apart: bool) -> None:
    old = _plain(1)
    path, opt_old = _blob(tmp_path, old, _plain(2), ema=False)
    net, trainer = _target(apart)
    load_resume_state(path, net, trainer, attach_level1=True)
    before = {n: opt_old.state[p] for n, p in old.named_parameters() if p in opt_old.state}
    seen = 0
    for n, p in net.named_parameters():
        st = trainer.optimizer.state.get(p, {})
        if _is_level1(n):
            assert not st, n
        elif n in before:
            seen += 1
            for key in ("exp_avg", "exp_avg_sq", "step"):
                assert torch.equal(torch.as_tensor(st[key]), torch.as_tensor(before[n][key])), (n, key)
    assert seen == len(before) > 0
    by_id = {id(p): n for n, p in net.named_parameters()}
    for g in trainer.optimizer.param_groups:
        own = {_is_level1(by_id[id(p)]) for p in g["params"]}
        assert len(own) == 1 and g["lr_mult"] == (0.25 if own == {True} else 1.0)
        assert bool(g.get("level1", False)) == (apart and own == {True})


def test_what_it_is_not_defined_for_is_refused(tmp_path: Any) -> None:
    old = _plain(1)
    path, _ = _blob(tmp_path, old, _plain(2), ema=False)
    net, trainer = _target()
    with pytest.raises(ValueError, match="does not combine"):
        load_resume_state(path, net, trainer, attach_level1=True, rescale_from="x.pt")
    with pytest.raises(RuntimeError):
        load_resume_state(path, net, trainer)                            # without the option a missing level 1 refuses
    plain = _plain(3)
    stub = SimpleNamespace(device=torch.device("cpu"), optimizer=torch.optim.AdamW(plain.parameters()), reference_net=_plain(4))
    with pytest.raises(ValueError, match="needs a model with level 1"):
        load_resume_state(path, plain, stub, attach_level1=True)

    def edited(name: str, **change: Any) -> str:
        blob = torch.load(path, weights_only=False)
        blob.update(change)
        out = str(tmp_path / name)
        torch.save(blob, out)
        return out
    has = edited("has.pt", model_state_dict=_with_level1(5).state_dict())
    with pytest.raises(ValueError, match="already has a level 1"):
        load_resume_state(has, net, trainer, attach_level1=True)
    with pytest.raises(ValueError, match="ema"):
        load_resume_state(edited("ema.pt", ema_state_dict=old.state_dict()), net, trainer, attach_level1=True)
    with pytest.raises(ValueError, match="opponent pool"):
        load_resume_state(edited("pool.pt", opponent_pool={"members": []}), net, trainer, attach_level1=True)
    read, trainer = _target()
    with torch.no_grad():
        dict(read.named_parameters())["ussr_net.level1.readin_country.weight"].add_(1.0)
    with pytest.raises(RuntimeError, match="must start at zero"):
        load_resume_state(path, read, trainer, attach_level1=True)


# ------------------------------------------------------------------ through the pipeline


_LADDER = {**{k: v for k, v in SMALL.items() if k not in ("categorical_value", "obs_features")}, "head_norm": False}
_TINY: Dict[str, Any] = dict(arch="ladder", num_envs=2, buffer_size=8, batch_size=16, device="cpu", cuda_graphs=False,
                             tensorboard=False, eval_games_per_side=0, tf32=False, seed=1, snapshot_every_steps=64, lr=1e-3,
                             per_player_gae=True, afterstate_value_coef=1.0, afterstate_frac=1.0, side_independent_update=True)
_L1: Dict[str, Any] = dict(level1_lr_mult=0.25, level1_warmup_steps=640, token_no_decay=True)


_NAME = "E9-A54-R228-S45"            # a continuation is in place under the run's own name, in its own directory


def _train(monkeypatch: pytest.MonkeyPatch, out: Optional[str], steps: int, level1: bool, **kw: Any) -> None:
    monkeypatch.setattr(gt, "evaluate_and_log_snapshot", lambda **_: {})
    cfg = {**_LADDER, **({"level1": SMALL_L1} if level1 else {})}
    settings: Dict[str, Any] = {**_TINY, "ladder_config": cfg, "train_steps": steps, "output_dir": out, **kw}
    gt.train_pipeline(**settings)


def _state(out: str) -> Dict[str, Any]:
    return torch.load(os.path.join(out, "resume_state.pt"), weights_only=False)


def _rates(blob: Dict[str, Any]) -> Dict[bool, float]:
    return {bool(g.get("level1", False)): float(g["lr"]) for g in blob["optimizer_state_dict"]["param_groups"]}


def test_a_branch_ramps_level_1_from_its_own_start_and_a_continuation_carries_it_on(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Any, capsys: Any) -> None:
    run, arm = str(tmp_path / "run"), str(tmp_path / f"{_NAME}_20261226_120000")
    _train(monkeypatch, run, 320, level1=False)
    parent = _state(run)
    start = int(parent["total_env_steps"])
    assert parent["level1_warmup_start"] == 0

    _train(monkeypatch, arm, start + 128, level1=True, run_name=_NAME, resume=os.path.join(run, "resume_state.pt"),
           resume_attach_level1=True, **_L1)
    text = capsys.readouterr().out
    assert "[resume attach-level1] level 1 added" in text and f"counts from {start:,} steps" in text
    first = _state(arm)
    done = int(first["total_env_steps"]) - start
    assert first["level1_warmup_start"] == start and 0 < done < 640
    # The rate in the state is the last iteration's, set from the steps before it: under the ramp from the branch point,
    # where a ramp from step 0 would be near its end.
    r = _rates(first)
    assert r[False] == 1e-3
    assert 0.0 < r[True] <= 1e-3 * 0.25 * done / 640 < 1e-3 * 0.25 * start / 640
    learned = [k for k, v in first["model_state_dict"].items() if ".readin_" in k and bool(v.any())]
    assert learned                                                       # the read-ins leave zero

    _train(monkeypatch, None, start + 256, level1=True, run_name=_NAME, resume=arm, resume_attach_level1=True, **_L1)
    text = capsys.readouterr().out
    assert "not attached again" in text and "level 1 added" not in text
    second = _state(arm)
    done = int(second["total_env_steps"]) - start
    r2 = _rates(second)
    assert second["level1_warmup_start"] == start
    assert r[True] < r2[True] <= 1e-3 * 0.25 * done / 640

    # The record: the flag beside the run, and no part of its recipe code.
    assert launch_flags.launch_settings(arm)["resume_attach_level1"] is True
    assert launch_flags.recorded(run)["resume_attach_level1"] is False
    with open(os.path.join(run, "metadata.json"), encoding="utf-8") as f:
        assert "resume_attach_level1" not in json.load(f)
    assert run_codes.category("resume_attach_level1") not in ("A", "R", "V")


def test_the_pipelines_refusals_and_the_flag(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    assert build_parser().parse_args([]).resume_attach_level1 is False
    with pytest.raises(ValueError, match="give --resume"):
        _train(monkeypatch, str(tmp_path / "a"), 32, level1=True, resume_attach_level1=True)
    run = str(tmp_path / f"{_NAME}_20261226_120000")
    _train(monkeypatch, run, 32, level1=True, run_name=_NAME)
    with pytest.raises(ValueError, match="did not start with it"):
        _train(monkeypatch, None, 64, level1=True, run_name=_NAME, resume=run, resume_attach_level1=True)


def test_the_ramps_start_does_not_take_a_resumed_run_off_the_fast_host_path() -> None:
    """Every resume sets it on the trainer, and an attribute the allow-list does not know sends the rollout to the plain path."""
    assert blockers(SimpleNamespace(level1_warmup_start=320)) == blockers(SimpleNamespace())
