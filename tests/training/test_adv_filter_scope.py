"""--adv-filter-scope (2026-11-30): over which rows --adv-filter-quantile's threshold is taken.

Held to: the default ("pooled") is the update as it was, bit for bit (the parameter hash after an update with the filter
on, plain and side-independent, was checked against the parent commit's when this was written: identical); "side"
takes each seat's threshold from its own learner rows, so when one seat's |A| runs ten times the other's each still
keeps about its quantile's share of its rows, where the pooled threshold keeps nearly all of one and nearly none of
the other; the per-seat kept share and kept |A| are logged whenever the quantile is > 0 (both scopes and the
side-independent update), and not at all while it is 0; an unknown scope is refused; the setting is recorded, read by
launch_flags as "pooled" when absent and is a recipe flag that drops out of the R code while the quantile is 0."""

from __future__ import annotations

import hashlib
from typing import Any, Dict

import numpy as np
import pytest
import torch

import tests.training.test_side_independent_update as tsi
from ai.models.ladder_net import create_ladder_net
from ai.training.nash_pg import NashPGTrainer
from bindings.ts_env import TsVectorizedEnv
from tests.training.test_launch_flags import _lf, _run
from tests.training.test_side_split import CFG
from tools.scripts import run_codes

_KEYS = ("adv_filter_kept_frac_us", "adv_filter_kept_frac_ussr",
         "adv_filter_kept_absadv_us", "adv_filter_kept_absadv_ussr")


def _trainer(**kw: Any) -> NashPGTrainer:
    torch.manual_seed(0)
    np.random.seed(0)
    args: Dict[str, Any] = dict(active_net=create_ladder_net("cpu", **CFG), env=TsVectorizedEnv(num_envs=8, base_seed=7),
                                num_envs=8, buffer_size=48, batch_size=96, lr=3e-4, eta=0.1, ref_update_freq=500,
                                cuda_graphs=False, device=torch.device("cpu"), per_player_gae=True,
                                afterstate_value_coef=1.0, afterstate_frac=1.0, num_epochs=1)
    args.update(kw)
    return NashPGTrainer(**args)


def _hash(t: NashPGTrainer) -> str:
    h = hashlib.sha256()
    for p in t.active_net.parameters():
        h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


def _update_hash(side_independent: bool = False, **kw: Any) -> str:
    torch.manual_seed(0)
    np.random.seed(0)
    t = tsi._trainer(**kw) if side_independent else _trainer(**kw)
    t.collect_rollouts()
    torch.manual_seed(12)
    t.train_step()
    return _hash(t)


def _skewed_update(**kw: Any) -> Dict[str, float]:
    """One update on a self-play rollout whose advantages are replaced: |A| ~ 10 |N(0,1)| on the US rows and |N(0,1)|
    on the USSR rows."""
    t = _trainer(**kw)
    t.collect_rollouts()
    g = torch.Generator().manual_seed(3)
    adv = torch.randn(t.buffer.advantages.shape, generator=g)
    scale = torch.where(t.buffer.players == 1, 10.0, 1.0)
    t.buffer.advantages.copy_(adv * scale)
    torch.manual_seed(12)
    return t.train_step()


# --- the default is the update as it was -------------------------------------------------------------------------

def test_the_default_is_pooled_bit_for_bit() -> None:
    a = _update_hash(adv_filter_quantile=0.3)
    assert a == _update_hash(adv_filter_quantile=0.3, adv_filter_scope="pooled")
    assert a != _update_hash(adv_filter_quantile=0.3, adv_filter_scope="side")
    # with the quantile at 0 the scope does nothing
    assert _update_hash() == _update_hash(adv_filter_scope="side")


def test_side_independent_update_takes_each_sides_threshold_whatever_the_scope() -> None:
    """--side-independent-update's filter was per side already: either scope gives it the same update."""
    assert (_update_hash(True, adv_filter_quantile=0.3, adv_filter_scope="pooled")
            == _update_hash(True, adv_filter_quantile=0.3, adv_filter_scope="side"))


# --- the threshold per seat --------------------------------------------------------------------------------------

def test_side_scope_keeps_each_seats_quantile_where_pooled_does_not() -> None:
    side = _skewed_update(adv_filter_quantile=0.5, adv_filter_scope="side")
    pooled = _skewed_update(adv_filter_quantile=0.5, adv_filter_scope="pooled")
    for tag in ("us", "ussr"):
        assert 0.4 <= side[f"adv_filter_kept_frac_{tag}"] <= 0.6, side
    assert pooled["adv_filter_kept_frac_us"] > 0.8, pooled
    assert pooled["adv_filter_kept_frac_ussr"] < 0.2, pooled
    # the kept rows' |A| keeps the seats' scale apart: each seat's kept rows are its own larger half
    assert side["adv_filter_kept_absadv_us"] > 5.0 * side["adv_filter_kept_absadv_ussr"]
    assert pooled["adv_filter_kept_absadv_ussr"] > side["adv_filter_kept_absadv_ussr"]


# --- metrics -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("scope", ["pooled", "side"])
def test_metrics_with_the_filter_on(scope: str) -> None:
    t = _trainer(adv_filter_quantile=0.3, adv_filter_scope=scope)
    t.collect_rollouts()
    m = t.train_step()
    for k in _KEYS:
        assert k in m and np.isfinite(m[k]), k
    for tag in ("us", "ussr"):
        assert 0.0 < m[f"adv_filter_kept_frac_{tag}"] <= 1.0


def test_metrics_under_side_independent_update_and_absent_with_the_filter_off() -> None:
    t = tsi._trainer(adv_filter_quantile=0.3)
    t.collect_rollouts()
    m = t.train_step()
    for k in _KEYS:
        assert k in m and np.isfinite(m[k]), k
    t = _trainer()
    t.collect_rollouts()
    m = t.train_step()
    assert not any(k in m for k in _KEYS)


# --- refusals and records ----------------------------------------------------------------------------------------

def test_an_unknown_scope_is_refused() -> None:
    with pytest.raises(ValueError, match="adv-filter-scope must be one of"):
        _trainer(adv_filter_scope="seat")


def test_it_is_a_recorded_recipe_flag() -> None:
    lf = _lf()
    assert lf._defaults()["adv_filter_scope"] == "pooled"
    assert run_codes.category("adv_filter_scope") == "R"
    old = _run({"run_name": "E9-A8-R169-S45"})
    assert lf.recorded(old)["adv_filter_scope"] == "pooled" and "adv_filter_scope" not in lf.non_default(old)
    new = _run({"run_name": "E9-A8-R169-S45", "adv_filter_scope": "side"})
    assert lf.non_default(new)["adv_filter_scope"] == "side"
    # gated by the quantile: a stray scope with the filter off does not make a recipe of its own
    assert any(sw == "adv_filter_quantile" and "adv_filter_scope" in gated for sw, _off, gated in run_codes._GATED)
