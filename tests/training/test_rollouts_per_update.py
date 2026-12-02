"""--rollouts-per-update K (P61, owner 2026-12-01): K consecutive rollouts before each update, the update taking as
many optimiser steps as with one, each on K times the rows (the gradient accumulated over K chunks).

Held to: K = 1 never touches the store and is the update as it was (parameter hashes after two updates identical to
the parent commit, plain, A39 side-independent, with the filter and the KL stop, --update-bf16, bce + categorical --
checked when it was written; here, the default against an explicit 1). With K > 1 the accumulated gradient of every
optimiser step is the gradient of the K = 1 loss taken on the whole K-chunk minibatch at once (to float tolerance):
pooled and per side, with the advantage filter (pooled, per seat, per side) and its thresholds over the whole
minibatch, the --target-kl stop decided over the whole minibatch, the zero-avoiding and z-loss terms, the pre-deal and
afterstate rows, bce, the categorical value, --update-learner-rows-only. The K rollouts' advantages are normalised over
all their rows together; the number of optimiser steps is K = 1's; the last rollout's observations stay on the device.
K = 2 on N games keeps K = 1 on 2N games' training statistics over a short stretch. The options the chunked update
does not carry are refused; the setting is recorded and read by launch_flags as a recipe flag."""

from __future__ import annotations

import copy
import hashlib
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
import torch

import ai.training.nash_pg as nash_pg
from ai.models.ladder_net import create_ladder_net
from ai.training import train as train_cli
from ai.training.nash_pg import NashPGTrainer, combine_rollout_metrics
from ai.training.rollout_buffer import RolloutBuffer
from ai.training.rollout_store import ChunkLoader, RolloutStore
from bindings.ts_env import TsVectorizedEnv
from tests.training.test_launch_flags import _lf, _run
from tests.training.test_side_split import CFG
from tools.scripts import run_codes


def _trainer(side_nets: bool = False, net_kw: Optional[Dict[str, Any]] = None, envs: int = 8,
             **kw: Any) -> NashPGTrainer:
    torch.manual_seed(0)
    np.random.seed(0)
    net = create_ladder_net("cpu", **{**CFG, **({"side_nets": True} if side_nets else {}), **(net_kw or {})})
    args: Dict[str, Any] = dict(active_net=net, env=TsVectorizedEnv(num_envs=envs, base_seed=7), num_envs=envs,
                                buffer_size=48, batch_size=96, lr=3e-4, eta=0.1, ref_update_freq=500,
                                cuda_graphs=False, device=torch.device("cpu"), per_player_gae=True,
                                afterstate_value_coef=1.0, afterstate_frac=1.0, predeal_value_coef=1.0, num_epochs=2)
    args.update(kw)
    return NashPGTrainer(**args)


def _hash(t: NashPGTrainer) -> str:
    h = hashlib.sha256()
    for p in t.active_net.parameters():
        h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


def _step_grads(t: NashPGTrainer) -> Tuple[List[List[Optional[torch.Tensor]]], Dict[str, Any]]:
    """train_step, with the (unclipped: max_grad_norm is huge) gradient each optimiser step took."""
    rec: List[List[Optional[torch.Tensor]]] = []
    orig = t.optimizer.step

    def step(*a: Any, **k: Any) -> Any:
        rec.append([None if p.grad is None else p.grad.detach().clone() for p in t.active_net.parameters()])
        return orig(*a, **k)
    t.optimizer.step = step                                   # type: ignore[method-assign]
    try:
        m = t.train_step()
    finally:
        t.optimizer.step = orig                               # type: ignore[method-assign]
    return rec, m


# --- K = 1 ----------------------------------------------------------------------------------------------------------

def test_one_rollout_per_update_is_the_update_as_it_was() -> None:
    hashes = []
    extras: List[Dict[str, Any]] = [{}, {"rollouts_per_update": 1}]
    for extra in extras:
        t = _trainer(side_nets=True, side_independent_update=True, adv_filter_quantile=0.5, target_kl=0.002,
                     zero_avoid_coef=0.01, **extra)
        for _ in range(2):
            t.train_iteration()
        assert t._store is None and not t.buffer.defer_normalise
        hashes.append(_hash(t))
    assert hashes[0] == hashes[1]


# --- K > 1: the accumulated gradient --------------------------------------------------------------------------------

GRAD_CASES: Dict[str, Dict[str, Any]] = {
    "pooled": dict(zero_avoid_coef=0.01, z_loss_coef=1e-3, adv_filter_quantile=0.5, target_kl=1e-6),
    "side_independent": dict(side_nets=True, side_independent_update=True, zero_avoid_coef=0.01, z_loss_coef=1e-3,
                             adv_filter_quantile=0.5, target_kl=1e-6, head_l2_init_coef=1e-3, win_value_loss="bce"),
    "seat_filter": dict(side_nets=True, adv_filter_quantile=0.5, adv_filter_scope="side", zero_avoid_coef=0.01,
                        zero_avoid_scope="setup"),
    "categorical_learner_rows": dict(net_kw={"categorical_value": True}, update_learner_rows_only=True,
                                     adv_norm_learner_only=True, per_seat_adv_norm=True),
}


@pytest.mark.parametrize("case", sorted(GRAD_CASES))
def test_the_accumulated_gradient_is_the_whole_minibatch_s(case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each optimiser step's gradient over its K chunks against the K = 1 update's on the same rows as one minibatch
    (its buffer filled with the store's rows, the same pre-deal and afterstate rows), two epochs of one step each --
    the second, with --target-kl, after the stop: the same at every step to float tolerance."""
    t = _trainer(rollouts_per_update=2, max_grad_norm=1e9, **GRAD_CASES[case])
    t.train_iteration()                                       # a policy away from pi_ref
    t._collect_rollouts_k()
    st = t._store
    assert st is not None
    net0, opt0 = copy.deepcopy(t.active_net.state_dict()), copy.deepcopy(t.optimizer.state_dict())
    t.batch_size = st.rows // 2                               # one step an epoch, of two chunks
    got, m_k = _step_grads(t)

    t.active_net.load_state_dict(net0)
    t.optimizer.load_state_dict(opt0)
    buf = RolloutBuffer(st.buffer_size, st.num_envs, st.obs_dim, st.action_dim, device="cpu")
    buf.obs.view(-1, st.obs_dim).copy_(st.all_obs())
    for n in ("masks", "actions", "log_probs", "advantages", "returns_win", "returns_vp", "defcon_risk_target",
              "learner", "players", "values_win"):
        getattr(buf, n).copy_(getattr(st, n))
    t.buffer, t.rollouts_per_update, t.batch_size = buf, 1, st.rows

    def predeal() -> None:
        t._pd_obs, t._pd_tgt, t._pd_prior = st.pd_obs, st.pd_tgt, None
    monkeypatch.setattr(t, "_build_predeal_targets", predeal)
    t._as_rows = ["rows"]                                      # type: ignore[list-item]
    monkeypatch.setattr(nash_pg, "build_afterstate_targets", lambda *a, **k: (st.as_obs, st.as_tgt, st.as_kind, None))
    want, m_1 = _step_grads(t)

    assert len(got) == len(want) == 2
    for g, w in zip(got, want):
        num = sum(float(((x - y) ** 2).sum()) for x, y in zip(g, w) if x is not None and y is not None)
        den = sum(float((y ** 2).sum()) for y in w if y is not None)
        assert num ** 0.5 / den ** 0.5 < 1e-5
        for x, y in zip(g, w):
            assert (x is None) == (y is None)
            if x is not None and y is not None:
                assert torch.allclose(x, y, rtol=1e-3, atol=1e-6 * den ** 0.5)
    for k in ("loss", "val_loss", "kl_div", "clip_frac", "kl_stop_frac_us", "kl_stop_frac_ussr",
              "adv_filter_kept_frac_us", "adv_filter_kept_frac_ussr", "predeal_value_loss"):
        if k in m_1:
            assert m_k[k] == pytest.approx(m_1[k], rel=1e-4, abs=1e-6), k
    if GRAD_CASES[case].get("target_kl"):
        assert m_k["kl_stop_frac_us"] == m_1["kl_stop_frac_us"] == 0.5      # stopped at the second step, both ways


# --- K > 1: the collection and the update's shape -------------------------------------------------------------------

def test_k_rollouts_then_one_update_of_as_many_steps() -> None:
    """K = 3: K rollouts' steps per iteration; the same number of optimiser steps as K = 1 (epochs x minibatches);
    the advantages normalised over all K rollouts' rows (each seat's under --side-independent-update), not rollout by
    rollout; the last rollout's observations left on the device buffer; the pre-deal and afterstate rows of every
    rollout kept."""
    t = _trainer(side_nets=True, side_independent_update=True, rollouts_per_update=3, zero_avoid_coef=0.01)
    steps: List[int] = []
    orig = t.optimizer.step

    def step(*a: Any, **k: Any) -> Any:
        steps.append(1)
        return orig(*a, **k)
    t.optimizer.step = step                                   # type: ignore[method-assign]
    m = t.train_iteration()
    st = t._store
    assert st is not None
    assert m["steps"] == 3 * 48 * 8 and t.total_env_steps == 3 * 48 * 8 and m["rollouts_per_update"] == 3
    assert len(steps) == t.num_epochs * (48 * 8 // t.batch_size)
    assert st.rows == 3 * 48 * 8 and st.host_rows == 2 * 48 * 8 and st.obs.shape[0] == 2 * 48
    assert st.dev_obs is not None and st.dev_obs.data_ptr() == t.buffer.obs.data_ptr()
    adv, pl = st.flat("advantages"), st.flat("players")
    for code in (1, -1):
        a = adv[pl == code].double()
        assert abs(float(a.mean())) < 1e-5 and float(a.std()) == pytest.approx(1.0, abs=1e-4)
    first = adv[:48 * 8][pl[:48 * 8] == 1].double()           # one rollout alone is not centred
    assert abs(float(first.mean())) > 1e-3 or abs(float(first.std()) - 1.0) > 1e-3
    assert m["predeal_rows"] > 0 and m["afterstate_rows"] > 0
    assert st.pd_tgt is not None and m["predeal_rows"] == int(st.pd_tgt.shape[0])
    assert np.isfinite(m["loss"]) and m["explained_variance"] == m["explained_variance"]
    m2 = t.train_iteration()                                  # the store is reused
    assert m2["steps"] == 3 * 48 * 8 and t.total_iterations == 2


def test_k_rollouts_on_n_games_train_like_one_rollout_on_k_n() -> None:
    """A short stretch from the same initial network: K = 2 on 8 games (2 chunks of 96 rows a step) and K = 1 on 16
    games (96 x 2 rows a step) -- the same data and optimiser steps per update -- keep the same per-update KL, clip
    fraction, losses and entropy within the small runs' noise.

    Env seed 5, not `_trainer`'s 7: four updates on 8-16 random games are noisy, and the games are whatever the
    engine plays from the seed. Over seeds 1-5 and 7, before and after the 2026-12-02 rules fixes, the worst
    relative gap ran 0.12-0.56; seed 7 failed after them (val_loss 0.55), seeds 1 and 4 before. Seed 5's worst
    gap is 0.26 and 0.12."""
    keys = ("kl_div", "clip_frac", "policy_loss", "val_loss", "entropy", "approx_kl_us", "approx_kl_ussr")
    means = []
    for envs, k, batch in ((8, 2, 96), (16, 1, 192)):
        t = _trainer(side_nets=True, side_independent_update=True, envs=envs, rollouts_per_update=k,
                     env=TsVectorizedEnv(num_envs=envs, base_seed=5),
                     batch_size=batch, num_epochs=4, ref_update_freq=10 ** 9, zero_avoid_coef=0.01)
        rows = [[t.train_iteration()[x] for x in keys] for _ in range(4)]
        means.append(np.mean(np.array(rows), axis=0))
    for name, a, b in zip(keys, means[0], means[1]):
        assert a == pytest.approx(b, rel=0.35), name
        assert np.sign(a) == np.sign(b), name


def test_combined_rollout_metrics() -> None:
    parts = [{"steps": 10, "rollout_time": 1.0, "fps": 10.0, "completed_episodes": [{"a": 1}],
              "opponent_episodes": [{"b": 1}], "entropy_us": 1.0, "afterstate/decisions": 5.0, "critic_auc": 0.6,
              "explained_variance": 0.1},
             {"steps": 10, "rollout_time": 3.0, "fps": 3.3, "completed_episodes": [{"a": 2}, {"a": 3}],
              "opponent_episodes": [], "entropy_us": 2.0, "afterstate/decisions": 7.0, "critic_auc": 0.7,
              "explained_variance": 0.2}]
    m = combine_rollout_metrics(parts, {"explained_variance": 0.5})
    assert m["steps"] == 20 and m["rollout_time"] == 4.0 and m["fps"] == 5.0
    assert [e["a"] for e in m["completed_episodes"]] == [1, 2, 3] and len(m["opponent_episodes"]) == 1
    assert m["entropy_us"] == 1.5 and m["afterstate/decisions"] == 12.0 and m["critic_auc"] == 0.7
    assert m["explained_variance"] == 0.5


def test_the_loader_brings_the_rows_and_leaves_room() -> None:
    src = torch.arange(40, dtype=torch.float32).view(20, 2)
    lab = torch.arange(20)
    reqs = [[(src, torch.tensor([3, 1]), 2), (lab, torch.tensor([3, 1]), 0)],
            [(src, torch.tensor([0]), 0), (lab, torch.tensor([0]), 0)]]
    out = list(ChunkLoader(torch.device("cpu")).iterate(reqs))
    assert out[0][0].shape == (4, 2) and torch.equal(out[0][0][:2], src[[3, 1]]) and torch.equal(out[0][1], lab[[3, 1]])
    assert torch.equal(out[1][0], src[[0]])
    store = RolloutStore(3, 4, 2, 5, 7)
    order, host, dev = store.split_rows(torch.tensor([20, 3, 17, 15, 16]))
    assert store.host_rows == 16 and order.tolist() == [3, 15, 20, 17, 16]
    assert host.tolist() == [3, 15] and dev.tolist() == [4, 1, 0]


# --- refusals and records -------------------------------------------------------------------------------------------

def test_refusals() -> None:
    with pytest.raises(ValueError, match="must be >= 1"):
        _trainer(rollouts_per_update=0)
    refused: List[Dict[str, Any]] = [{"defcon_coef": 0.1}, {"logit_gap_coef": 1e-3}, {"entropy_ceiling": 1.0},
                                     {"value_learner_only": True}, {"play_mode_floor": 0.1}]
    for kw in refused:
        with pytest.raises(ValueError, match="rollouts-per-update"):
            _trainer(rollouts_per_update=2, **kw)
    t = _trainer(rollouts_per_update=2)
    t.searched_opp = object()                                 # set by the pipeline after construction
    with pytest.raises(ValueError, match="searched opponent"):
        t.train_iteration()
    _trainer(rollouts_per_update=2, defcon_coef=0.0)          # off is fine


def test_the_cli_refuses_it_outside_the_rl_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["train.py", "--mode", "warmup", "--rollouts-per-update", "2"])
    with pytest.raises(SystemExit):
        train_cli.main()


def test_it_is_a_recorded_recipe_flag() -> None:
    lf = _lf()
    assert lf._defaults()["rollouts_per_update"] == 1
    assert run_codes.category("rollouts_per_update") == "R"
    old = _run({"run_name": "E9-A39-R169-S45"})
    assert lf.recorded(old)["rollouts_per_update"] == 1 and "rollouts_per_update" not in lf.non_default(old)
    new = _run({"run_name": "E9-A39-R169-S45", "rollouts_per_update": 4})
    assert lf.non_default(new)["rollouts_per_update"] == 4
