"""Branching a trained state into a zero-width observation bit (--resume-add-features, owner 2026-11-26).

uncapped_deficit writes board slots 24 and 25 without their cap and has no width, so a state trained without it
loads unchanged into a network built with it: the bit is added to the network's, pi_ref's and (for an A39 network)
the USSR copy's recorded feature set, the weights are untouched, and a resume without the flag is refused. One side's
network taken out of such a state (tools/lib/side_nets.py) carries the bit, and is put back only beside a base that
reads it too."""

from __future__ import annotations

import copy
import os
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
import torch

import ts_engine as ts

from ai.models.ladder_net import LadderNet, create_ladder_net, ladder_config_from_state_dict
from ai.training.feature_branch import swapped_columns
from ai.training.generic_trainer import (ADDABLE_OBS_FEATURES, DEFAULT_OBS_FEATURES, OBS_FEATURE_BITS, add_feature_bits,
                                         add_rule_bits_to,
                                         load_resume_state, save_resume_state)
from ai.training.nash_pg import NashPGTrainer
from bindings.ts_env import TsVectorizedEnv, model_obs_features
from tests.training.test_side_split import CFG
from tools.export_onnx import export
from tools.lib.side_nets import combine, extract

E9 = int(ts.OBS_FEATURE_HEADLINE_REVEAL) | int(ts.OBS_FEATURE_OPP_EVENT_GATED)
U = int(ts.OBS_FEATURE_UNCAPPED_DEFICIT)


def _a39(features: int, seed: int = 0) -> LadderNet:
    torch.manual_seed(seed)
    return create_ladder_net("cpu", **{**CFG, "side_nets": True, "obs_features": features})


def _trainer(net: torch.nn.Module) -> NashPGTrainer:
    args: Dict[str, Any] = dict(active_net=net, env=TsVectorizedEnv(num_envs=8, base_seed=5), num_envs=8,
                                buffer_size=48, batch_size=96, lr=3e-4, eta=0.1, ref_update_freq=500,
                                cuda_graphs=False, device=torch.device("cpu"), per_player_gae=True,
                                afterstate_value_coef=1.0, afterstate_frac=1.0, predeal_value_coef=1.0)
    return NashPGTrainer(**args)


def test_the_name_is_the_engines_bit() -> None:
    assert OBS_FEATURE_BITS["uncapped_deficit"] == U == 1 << 11
    assert ts.obs_size_for(E9 | U) == ts.OBS_SIZE


def test_own_known_is_a_zero_width_bit_a_trained_network_can_be_branched_into() -> None:
    """P60 form A (owner, 2026-11-30): own_known edits card slot 2 at no width, so it is added like uncapped_deficit."""
    ok = int(ts.OBS_FEATURE_OWN_KNOWN)
    assert OBS_FEATURE_BITS["own_known"] == ok == 1 << 15
    assert ts.obs_size_for(E9 | ok) == ts.OBS_SIZE
    net = _a39(E9)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    add_rule_bits_to(net, ok)
    assert model_obs_features(net) == E9 | ok
    for k, v in net.state_dict().items():
        assert torch.equal(v, before[k]) or (k.endswith("obs_features") and int(v) == E9 | ok)   # the weights unchanged


def test_coup_loss_slot_is_a_zero_width_bit_a_trained_network_can_be_branched_into() -> None:
    """Owner, 2026-12-09: coup_loss_slot edits board slot 7 at no width, so it is added like own_known."""
    b = int(ts.OBS_FEATURE_COUP_LOSS_SLOT)
    assert OBS_FEATURE_BITS["coup_loss_slot"] == b == 1 << 16
    assert "coup_loss_slot" in ADDABLE_OBS_FEATURES
    assert ts.obs_size_for(E9 | b) == ts.OBS_SIZE
    net = _a39(E9)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    add_rule_bits_to(net, b)
    assert model_obs_features(net) == E9 | b
    for k, v in net.state_dict().items():
        assert torch.equal(v, before[k]) or (k.endswith("obs_features") and int(v) == E9 | b)   # the weights unchanged


def test_leaky_stop_is_an_off_switch_a_run_can_continue_in_and_no_default() -> None:
    """2026-12-15: the engine gates honest_context's global 86 to the decider; leaky_stop, of no width, puts back the view
    before the gate, so a run can be continued exactly as it trained (added like own_known, the weights unchanged). No
    default names it."""
    b = int(ts.OBS_FEATURE_LEAKY_STOP)
    assert OBS_FEATURE_BITS["leaky_stop"] == b == 1 << 18 and "leaky_stop" in ADDABLE_OBS_FEATURES
    assert "leaky_stop" not in DEFAULT_OBS_FEATURES and not b & int(ts.OBS_FEATURES_RULES)
    assert ts.obs_size_for(E9 | b) == ts.OBS_SIZE
    net = _a39(E9)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    add_rule_bits_to(net, b)
    assert model_obs_features(net) == E9 | b
    for k, v in net.state_dict().items():
        assert torch.equal(v, before[k]) or (k.endswith("obs_features") and int(v) == E9 | b)


def test_a_state_branched_into_uncapped_deficit_keeps_its_weights(tmp_path: Any) -> None:
    t = _trainer(_a39(E9))
    t.collect_rollouts()
    t.train_step()
    path = os.path.join(tmp_path, "resume_1000steps.pt")
    save_resume_state(path, t.active_net, t, 3, 1000, 1.0, seed=45)

    # Without the flag, a network built for the new default refuses the state: it was trained on another view.
    with pytest.raises(ValueError, match="uncapped_deficit"):
        t_plain = _trainer(_a39(E9 | U, seed=9))
        load_resume_state(path, t_plain.active_net, t_plain, seed=45)

    t2 = _trainer(_a39(E9 | U, seed=9))
    assert t2.obs_features == E9 | U
    state = load_resume_state(path, t2.active_net, t2, seed=45, add_rules=U)
    assert state["total_env_steps"] == 1000
    assert model_obs_features(t2.active_net) == E9 | U
    sd = t2.active_net.state_dict()
    assert int(sd["obs_features"]) == E9 | U and int(sd["ussr_net.obs_features"]) == E9 | U
    assert int(t2.reference_net.state_dict()["obs_features"]) == E9 | U
    old = t.active_net.state_dict()
    for k, v in sd.items():
        if not k.endswith("obs_features"):
            assert torch.equal(v, old[k]), k
    # The bit is already there: adding it again is refused.
    path2 = os.path.join(tmp_path, "resume_2000steps.pt")
    save_resume_state(path2, t2.active_net, t2, 4, 2000, 1.0, seed=45)
    t3 = _trainer(_a39(E9 | U, seed=9))
    with pytest.raises(ValueError, match="already has"):
        load_resume_state(path2, t3.active_net, t3, seed=45, add_rules=U)

    # One side taken out carries the bit; it goes back only beside a base that reads it.
    blob = torch.load(path2, weights_only=False)
    for side in ("us", "ussr"):
        alone = extract(blob, side, source=path2)
        assert int(alone["model_state_dict"]["obs_features"]) == E9 | U
        assert int(alone["reference_state_dict"]["obs_features"]) == E9 | U
        back = combine(alone["model_state_dict"], blob["model_state_dict"], side)
        assert int(back["obs_features"]) == E9 | U and int(back["ussr_net.obs_features"]) == E9 | U
        with pytest.raises(ValueError, match="feature bits"):
            combine(alone["model_state_dict"], old, side)


def test_only_zero_width_bits_are_added() -> None:
    net = _a39(E9)
    add_rule_bits_to(net, U)
    assert model_obs_features(net) == E9 | U
    with pytest.raises(ValueError, match="can be added"):
        add_rule_bits_to(net, int(ts.OBS_FEATURE_OPS_BUDGET))


R = int(ts.OBS_FEATURE_RELATIVE_EFFECTS)
H = int(ts.OBS_FEATURE_HONEST_CONTEXT)
#: Effect bits each position gets at random: every paired bit and the four space-attempt bits.
_PAIRED = sorted({b for p in ts.OBS_RELATIVE_EFFECT_PAIRS for b in p} | {43, 44, 45, 46})


def _views(n: int, features: int, seed: int = 3) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    """`n` decision positions with random paired effect bits: their observation without and with RELATIVE_EFFECTS
    (both under `features`), their masks, and whether the decider's attempt slots read the same in the two views."""
    rng = np.random.default_rng(seed)
    runner = ts.VectorizedBatchRunner(n, 4321 + seed)
    for _ in range(30):
        masks = np.asarray(runner.get_action_masks())
        runner.step_flat_all([int(rng.choice(np.flatnonzero(m))) if m.any() else 0 for m in masks], True)
    old, new, same = [], [], []
    for i in range(n):
        st = runner.get_state(i)
        for b in _PAIRED:
            if rng.random() < 0.4:
                st.persistent_effects = int(st.persistent_effects) | (1 << b)
        p = st.ctx().decision_player
        a = np.asarray(ts.extract_observation_features(st, p, features))
        r = np.asarray(ts.extract_observation_features(st, p, features | R))
        old.append(a)
        new.append(r)
        g = 3724 + int(ts.OBS_GLOBAL_EFFECT_BITS)
        same.append(bool(a[g + 43] == r[g + 43] and a[g + 44] == r[g + 44]))
    masks_t = torch.from_numpy(np.asarray(runner.get_action_masks()))
    return (torch.from_numpy(np.stack(old)).float(), torch.from_numpy(np.stack(new)).float(), masks_t,
            np.asarray(same))


def _outputs(net: torch.nn.Module, obs: torch.Tensor, masks: torch.Tensor) -> List[torch.Tensor]:
    with torch.no_grad():
        return [o for o in net.eval()(obs, masks) if isinstance(o, torch.Tensor)]


def test_relative_effects_branch_computes_what_the_network_did() -> None:
    """An A39 network branched into relative_effects (its USSR copy's global input columns swapped pair by pair)
    gives, on the relative view, exactly its outputs on the absolute view -- wherever the decider's attempt slots read
    the same in both (always for a US decider). Where they differ (a USSR decider whose own attempts differ from the
    US's), the outputs may differ: that slot is new information, not a permutation."""
    net = _a39(E9 | U)
    old, new, masks, same = _views(96, E9 | U)
    branched = copy.deepcopy(net)
    add_rule_bits_to(branched, R)
    assert model_obs_features(branched) == E9 | U | R
    a, b = _outputs(net, old, masks), _outputs(branched, new, masks)
    us = old[:, 3724 + 61] > 0.5
    assert us.any() and (~us).any() and bool(same[~us.numpy()].any())
    rows = torch.from_numpy(same)
    for x, y in zip(a, b):
        assert torch.allclose(x[rows], y[rows], atol=1e-5, rtol=0), (x[rows] - y[rows]).abs().max()
    # The US network is untouched; the USSR network's global projection moved by the pairs only.
    sd_a, sd_b = net.state_dict(), branched.state_dict()
    for k in sd_a:
        if k.endswith("obs_features"):
            continue
        if k == "ussr_net.global_proj.0.weight":
            w, v = sd_a[k], sd_b[k]
            for i, j in swapped_columns():
                assert torch.equal(v[:, i], w[:, j]) and torch.equal(v[:, j], w[:, i])
        else:
            assert torch.equal(sd_a[k], sd_b[k]), k


def test_relative_effects_on_resume_permutes_the_network_reference_and_moments(tmp_path: Any) -> None:
    t = _trainer(_a39(E9))
    t.collect_rollouts()
    t.train_step()
    path = os.path.join(tmp_path, "resume_1000steps.pt")
    save_resume_state(path, t.active_net, t, 3, 1000, 1.0, seed=45)
    t2 = _trainer(_a39(E9 | U | H | R, seed=9))
    load_resume_state(path, t2.active_net, t2, seed=45, add_rules=U | H | R)
    # Only R's effect on the observation is compared here (U and H change values, not a permutation): the branch reads
    # the E9 view with R where the state read it without.
    old, new, masks, same = _views(64, E9)
    rows = torch.from_numpy(same)
    a = _outputs(t.active_net, old, masks)
    b = _outputs(t2.active_net, new, masks)
    for x, y in zip(a, b):
        assert torch.allclose(x[rows], y[rows], atol=1e-5, rtol=0)
    ref_a, ref_b = t.reference_net.state_dict(), t2.reference_net.state_dict()
    k = "ussr_net.global_proj.0.weight"
    for i, j in swapped_columns():
        assert torch.equal(ref_b[k][:, i], ref_a[k][:, j])
    # Adam's moments moved with their columns.
    pa = dict(t.active_net.named_parameters())[k]
    pb = dict(t2.active_net.named_parameters())[k]
    ma, mb = t.optimizer.state[pa], t2.optimizer.state[pb]
    for m in ("exp_avg", "exp_avg_sq"):
        for i, j in swapped_columns():
            assert torch.equal(mb[m][:, i], ma[m][:, j]) and torch.equal(mb[m][:, j], ma[m][:, i])


def test_relative_effects_is_refused_for_a_network_reading_both_sides() -> None:
    torch.manual_seed(0)
    plain = create_ladder_net("cpu", **{**CFG, "obs_features": E9})
    with pytest.raises(ValueError, match="both sides"):
        add_rule_bits_to(plain, R)


# ----------------------------------------------------------------------------------- P59: last_play

LP = int(ts.OBS_FEATURE_LAST_PLAY)
A40 = E9 | U | H | R
#: An A40-shaped network without region attention (the last_play branch widens the country head's own inputs only).
CFG_LP: Dict[str, Any] = {**CFG, "region_attn_dim": 0}


def _a40(features: int, seed: int = 0, **over: Any) -> LadderNet:
    torch.manual_seed(seed)
    return create_ladder_net("cpu", **{**CFG_LP, "side_nets": True, "obs_features": features, **over})


def _played_views(n: int, seed: int = 5) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`n` decision positions of random games, late enough that both sides have played: their observation under A40's
    bits and under A40's with last_play, and their masks."""
    rng = np.random.default_rng(seed)
    runner = ts.VectorizedBatchRunner(n, 777 + seed)
    for _ in range(60):
        masks = np.asarray(runner.get_action_masks())
        runner.step_flat_all([int(rng.choice(np.flatnonzero(m))) if m.any() else 0 for m in masks], True)
    old, new = [], []
    for i in range(n):
        st = runner.get_state(i)
        p = st.ctx().decision_player
        old.append(np.asarray(ts.extract_observation_features(st, p, A40)))
        new.append(np.asarray(ts.extract_observation_features(st, p, A40 | LP)))
    return (torch.from_numpy(np.stack(old)).float(), torch.from_numpy(np.stack(new)).float(),
            torch.from_numpy(np.asarray(runner.get_action_masks())))


def _live(net: LadderNet) -> LadderNet:
    """Every parameter nudged, so the zero-initialised heads read their inputs too."""
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.05)
    return net


def test_last_play_is_the_engines_block() -> None:
    assert OBS_FEATURE_BITS["last_play"] == LP == 1 << 14
    assert ts.obs_size_for(A40 | LP) == ts.OBS_SIZE + 176
    net = _a40(A40 | LP)
    assert net.TOTAL_OBS_SIZE == ts.obs_size_for(A40 | LP) and net.row_features == 28
    cfg = ladder_config_from_state_dict(net.state_dict())
    assert cfg is not None and cfg["obs_features"] == A40 | LP
    rebuilt = create_ladder_net("cpu", **cfg)
    assert {k: v.shape for k, v in rebuilt.state_dict().items()} == {k: v.shape for k, v in net.state_dict().items()}


def test_the_block_reaches_the_rows_and_the_global_group() -> None:
    """With the block's inputs live, the per-country parts move a country's own row and the eight globals the global
    group; zeroing the block gives the network's output on a block of zeros."""
    for head_static in (True, False):
        net = _live(_a40(A40 | LP, head_static=head_static)).eval()
        _, new, masks = _played_views(32)
        assert bool((new[:, -176:] != 0).any())
        rows, _cards, glob = net._split_input(new)
        at = net.LAST_PLAY_OFFSET
        r = rows.view(-1, 84, 28)
        assert torch.equal(r[:, :, :26].reshape(-1, 84 * 26), new[:, :84 * 26])
        assert torch.equal(r[:, :, 26], new[:, at:at + 84]) and torch.equal(r[:, :, 27], new[:, at + 84:at + 168])
        assert torch.equal(glob[:, -8:], new[:, at + 168:at + 176]) and glob.shape[1] == net.GLOBAL_SIZE
        zeroed = new.clone()
        zeroed[:, -176:] = 0
        a, b = _outputs(net, new, masks), _outputs(net, zeroed, masks)
        assert any(not torch.allclose(x, y) for x, y in zip(a, b))       # the block is read


def test_last_play_branch_computes_what_the_network_did() -> None:
    """An A40 network grown into last_play (its input projections widened by zero columns) gives, on the view with the
    block, its outputs on the view without -- the block reaches nothing yet -- and so does a pool member grown live."""
    for head_static in (True, False):
        net = _live(_a40(A40, head_static=head_static)).eval()
        old, new, masks = _played_views(48)
        grown = add_feature_bits(copy.deepcopy(net), LP)
        assert model_obs_features(grown) == A40 | LP and grown.TOTAL_OBS_SIZE == new.shape[1]
        for x, y in zip(_outputs(net, old, masks), _outputs(grown, new, masks)):
            assert torch.allclose(x, y, atol=1e-5, rtol=0), (x - y).abs().max()


def test_last_play_on_resume_widens_the_network_reference_and_moments(tmp_path: Any) -> None:
    t = _trainer(_a40(A40))
    t.collect_rollouts()
    t.train_step()
    path = os.path.join(tmp_path, "resume_1000steps.pt")
    save_resume_state(path, t.active_net, t, 3, 1000, 1.0, seed=45)
    with pytest.raises(ValueError):                                     # the wider model refuses it without the flag
        t_plain = _trainer(_a40(A40 | LP, seed=9))
        load_resume_state(path, t_plain.active_net, t_plain, seed=45)
    t2 = _trainer(_a40(A40 | LP, seed=9))
    state = load_resume_state(path, t2.active_net, t2, seed=45, add_rules=LP)
    assert state["total_env_steps"] == 1000
    assert model_obs_features(t2.active_net) == A40 | LP
    assert int(t2.active_net.state_dict()["ussr_net.obs_features"]) == A40 | LP
    old, new, masks = _played_views(48, seed=6)
    for a_net, b_net in ((t.active_net, t2.active_net), (t.reference_net, t2.reference_net)):
        for x, y in zip(_outputs(a_net, old, masks), _outputs(b_net, new, masks)):
            assert torch.allclose(x, y, atol=1e-5, rtol=0), (x - y).abs().max()
    # Adam's moments: the old columns where they were, the block's at zero.
    for k in ("lad_board.0.weight", "ussr_net.global_proj.0.weight", "pe_country.0.weight"):
        pa = dict(t.active_net.named_parameters())[k]
        pb = dict(t2.active_net.named_parameters())[k]
        ma, mb = t.optimizer.state[pa], t2.optimizer.state[pb]
        for m in ("exp_avg", "exp_avg_sq"):
            assert mb[m].shape == pb.shape and mb[m].shape[1] > ma[m].shape[1]
            assert float(mb[m].abs().sum()) == pytest.approx(float(ma[m].abs().sum()), rel=1e-6)
    # And the branch trains on: one more step runs on the wider view.
    t2.collect_rollouts()
    t2.train_step()


def test_last_play_is_refused_where_its_columns_have_no_place() -> None:
    with pytest.raises(ValueError, match="grouped"):
        create_ladder_net("cpu", **{**CFG_LP, "input_mode": "entity", "obs_features": LP})
    with pytest.raises(ValueError, match="width"):
        add_rule_bits_to(_a40(A40), LP)
    with pytest.raises(ValueError, match="region attention"):
        torch.manual_seed(0)
        add_feature_bits(create_ladder_net("cpu", **{**CFG, "side_nets": True, "obs_features": A40}), LP)


def test_a_last_play_network_exports_for_the_page(tmp_path: Any) -> None:
    """The browser workbench's file of an A42-shaped network: export() checks it against torch on real positions, the
    regrouped rows and global group included."""
    net = _live(_a40(A40 | LP, head_static=False)).eval()
    torch.save(net.state_dict(), str(tmp_path / "net.pt"))
    meta = export(str(tmp_path / "net.pt"), str(tmp_path / "net.onnx"), positions=16)
    assert int(meta["ts.obs_features"]) == A40 | LP and int(meta["ts.obs_size"]) == ts.OBS_SIZE + 176
