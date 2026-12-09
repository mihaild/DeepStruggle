"""--temperature-pairs (P64 change 3, owner 2026-12-07): games at pairs of temperatures, the critic told the pair.

Held to: the single pair "1.0,1.0:1" is today's training bit for bit (parameter hashes after two updates; the
side-split network under the side-independent update with the afterstate advantage, the pre-deal rows, the KL stop and
the zero-avoiding term; and a plain network's pooled update), the new inputs' weights staying exactly zero; a row
stores its temperature and the log-probability at it (exactly the rollout's tempered distribution), so the update's
first ratio is 1 at every temperature to the float noise today's temperature-1 rows have; the update reads pi_ref and
the policy at the row's temperature; the value inputs are each side's (1 - own, 1 - opponent's) on the decision,
afterstate (and roll outcome) and pre-deal rows; growing the inputs onto an R219-shaped resume state leaves every logit and
value as it was (CPU, a few positions, both sides); the spec is parsed and refused as it should be (0 above all); the
options the pairs do not carry are refused; the setting is a recorded recipe flag. --zero-avoid-temp1-only
(2026-12-08): on the single (1, 1) pair the update bit for bit; with pairs the zero-avoiding term's gradient exactly 0
on every row sampled below 1 and today's per-row gradient over the temperature-1 learner rows (each side's) elsewhere;
refused without pairs or the term; a recorded recipe flag, off for R220."""

from __future__ import annotations

import hashlib
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import ts_engine as ts

import ai.training.nash_pg as nash_pg
from ai.training import train as train_cli
from ai.models.ladder_net import (LadderNet, ValueTempInputs, create_ladder_net, ladder_config_from_state_dict,
                                  play_obs, set_value_temp_play, value_temp_play, with_value_inputs)
from ai.training.generic_trainer import load_resume_state, save_resume_state
from ai.training.nash_pg import NashPGTrainer
from ai.training.temperature_pairs import TemperaturePairs, episode_pair_stats, parse_temperature_pairs
from bindings.ts_env import TsVectorizedEnv
from tests.training.test_launch_flags import _lf, _run
from tests.training.test_side_split import CFG
from tools.scripts import run_codes

#: R219's network (E9-A48-R219-S45: A48's structural flags and feature set, as ladder_config_from_state_dict reads
#: them from its resume state) at a test's width. Its real resume state lives under data/, which no test may assume
#: holds anything (CLAUDE.md): CI has no checkpoints, and reading the file in place failed there.
R219_CFG: Dict[str, Any] = dict(
    input_mode="grouped", aggregation="flatten", entity_dim=0, card_self_attention=False, cross_attention=False,
    per_entity_heads=16, head_context=True, head_static=True, head_entities="country", identity_dim=0,
    card_lookup=False, card_lookup_heads=0, card_lookup_dim=0, card_lookup_identity_dim=0, token_layers=0,
    token_dim=0, drop_static=True, hidden_dim=64, num_res_blocks=0, entity_proj_dim=32, num_attn_heads=4,
    head_center=True, categorical_value=False, aux_heads=False, card_aux=False, opp_legal_aux=False,
    branch_head=True, play_mode_head=True, side_nets=True,
    obs_features=int(ts.OBS_FEATURE_HEADLINE_REVEAL | ts.OBS_FEATURE_UNCAPPED_DEFICIT | ts.OBS_FEATURE_HONEST_CONTEXT
                     | ts.OBS_FEATURE_RELATIVE_EFFECTS | ts.OBS_FEATURE_OWN_KNOWN))


@pytest.fixture(scope="module")
def r219_state(tmp_path_factory: pytest.TempPathFactory) -> str:
    """An R219-shaped resume state, written by the trainer's own save after one update (so it carries Adam moments,
    pi_ref and everything a real one does): what a branch of R219 grows its inputs onto."""
    torch.manual_seed(45)
    np.random.seed(45)
    net = create_ladder_net("cpu", **R219_CFG)
    t = NashPGTrainer(active_net=net, env=TsVectorizedEnv(num_envs=4, base_seed=45), num_envs=4, buffer_size=16,
                      batch_size=32, cuda_graphs=False, device=torch.device("cpu"), per_player_gae=True,
                      afterstate_value_coef=1.0, afterstate_frac=1.0, side_independent_update=True)
    t.collect_rollouts()
    t.train_step()
    assert t.optimizer.state, "the state must carry Adam moments, which the growth restores"
    path = str(tmp_path_factory.mktemp("r219") / "resume_64steps.pt")
    save_resume_state(path, net, t, iteration=1, total_env_steps=64, elapsed_seconds=1.0, seed=45)
    return path
PLAN_PAIRS = "1.0,1.0:0.4 1.0,0.3:0.15 0.3,1.0:0.15 0.3,0.3:0.3"


def _trainer(pairs: Optional[str] = None, side_nets: bool = True, envs: int = 8, **kw: Any) -> NashPGTrainer:
    torch.manual_seed(0)
    np.random.seed(0)
    tp = parse_temperature_pairs(pairs)
    net = create_ladder_net("cpu", **{**CFG, **({"side_nets": True} if side_nets else {}),
                                      **({"value_temp_inputs": True} if tp is not None else {})})
    args: Dict[str, Any] = dict(active_net=net, env=TsVectorizedEnv(num_envs=envs, base_seed=7), num_envs=envs,
                                buffer_size=48, batch_size=96, lr=3e-4, eta=0.1, ref_update_freq=500,
                                cuda_graphs=False, device=torch.device("cpu"), per_player_gae=True,
                                afterstate_value_coef=1.0, afterstate_frac=1.0, afterstate_advantage=True,
                                predeal_value_coef=1.0, num_epochs=2, temperature_pairs=tp)
    if side_nets:
        args.update(side_independent_update=True)
    args.update(kw)
    return NashPGTrainer(**args)


def _hash(t: NashPGTrainer, skip: str = "value_temp.") -> str:
    h = hashlib.sha256()
    for name, p in t.active_net.named_parameters():
        if skip not in name:
            h.update(name.encode())
            h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


class _FirstLogRatio:
    """A stand-in for nash_pg's `torch` that keeps the update's first log-ratio (the argument of the clamp before
    exp()), i.e. the first epoch's first minibatch, before any optimiser step."""

    def __init__(self) -> None:
        self.first: Optional[torch.Tensor] = None

    def __getattr__(self, name: str) -> Any:
        return getattr(torch, name)

    def clamp(self, x: torch.Tensor, *a: Any, **k: Any) -> torch.Tensor:
        if a == (-20.0, 20.0) and self.first is None:
            self.first = x.detach().clone()
        return torch.clamp(x, *a, **k)


# --- the trivial set is today's ---------------------------------------------------------------------------------------

@pytest.fixture
def fixed_threads() -> Any:
    """One thread. With several, the runner's roll outcomes (the afterstate advantage's forced-dice averages) come back
    1 ulp apart from one identical rollout to the next in one process (a face probability 0.8333334 against 0.8333333,
    seen 2026-12-07 with no pair at all), which would hide what this compares; with one they are identical."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


@pytest.mark.parametrize("side_nets", [True, False])
def test_the_single_pair_one_one_is_today_bit_for_bit(side_nets: bool, fixed_threads: Any) -> None:
    kw: Dict[str, Any] = dict(zero_avoid_coef=0.01, target_kl=0.02, side_nets=side_nets)
    hashes, metrics = [], []
    for pairs in (None, "1.0,1.0:1"):
        t = _trainer(pairs, **kw)
        ms = [t.train_iteration() for _ in range(2)]
        hashes.append(_hash(t))
        metrics.append({k: v for k, v in ms[-1].items() if isinstance(v, float) and "time" not in k
                        and k not in ("fps",) and not k.startswith("tpair/") and "tempered" not in k})
        if pairs is not None:
            vt = [p for n, p in t.active_net.named_parameters() if "value_temp." in n]
            assert len(vt) == (4 if side_nets else 2)
            assert all(bool((p == 0).all()) for p in vt)          # inputs 0 at (1, 1): no gradient ever reaches them
            assert ms[-1]["tpair/1-1/rows"] > 0 and "entropy_tempered" in ms[-1]
            assert ms[-1]["entropy_tempered"] == ms[-1]["entropy"]
    assert hashes[0] == hashes[1]
    assert metrics[0] == metrics[1] and {"loss", "val_loss", "kl_div", "predeal_value_loss"} <= set(metrics[0])
    assert any(k.startswith("afterstate_value_loss_") for k in metrics[0])


# --- each row at its own temperature ----------------------------------------------------------------------------------

def test_a_row_stores_its_temperature_and_the_log_probability_at_it() -> None:
    """Re-running the rollout's forwards (eval mode, the same rows in the same batch) gives exactly the stored
    log-probability as log_softmax(logits / T) of the row's game's seat; the value inputs are (1 - own, 1 - opponent's);
    a T = 1 row's is the untempered policy's."""
    t = _trainer("0.3,0.7:0.5 1.0,1.0:0.5", side_nets=True)
    t.collect_rollouts()
    assert t._row_temp is not None and t._row_vin is not None and t._row_pair is not None
    seen = set()
    net = t.active_net
    net.eval()
    for s in range(t.buffer.buffer_size):
        obs, masks = t.buffer.obs[s], t.buffer.masks[s]
        temp, vin, pair = t._row_temp[s], t._row_vin[s], t._row_pair[s]
        with torch.no_grad():
            lg = net(with_value_inputs(obs, vin), masks)[0].float()
        lp = F.log_softmax(lg / temp.unsqueeze(1), dim=-1).gather(1, t.buffer.actions[s].unsqueeze(1)).squeeze(1)
        assert torch.equal(lp, t.buffer.log_probs[s])
        players = t.buffer.players[s]
        for e in range(t.num_envs):
            k = int(pair[e])
            own, opp = (0.3, 0.7) if k == 0 else (1.0, 1.0)
            if int(players[e]) == -1:
                own, opp = opp, own
            assert float(temp[e]) == pytest.approx(own)
            assert torch.allclose(vin[e], torch.tensor([1.0 - own, 1.0 - opp]))
            seen.add((k, int(players[e])))
    assert {(0, 1), (0, -1)} <= seen


@pytest.mark.parametrize("pairs", ["1.0,1.0:1", "0.3,0.3:1", "1.3,0.7:0.5 0.5,0.5:0.5", PLAN_PAIRS])
def test_the_first_ratio_is_one_at_every_temperature(pairs: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first epoch's first minibatch: the log-ratio is 0 up to the float noise every row has today (the update's
    forward at another batch than the rollout's, and Categorical's normalisation against log_softmax: ~1e-6 on the CPU,
    the same at T = 1 without the flag), never the gap between the policy at T and at 1 (taken here: orders larger)."""
    t = _trainer(pairs)
    t.collect_rollouts()
    probe = _FirstLogRatio()
    monkeypatch.setattr(nash_pg, "torch", probe)
    t.train_step()
    monkeypatch.undo()
    assert probe.first is not None
    assert float(probe.first.abs().max()) < 1e-5
    if pairs != "1.0,1.0:1":
        # what the ratio would start at had the rows stored the policy's temperature-1 log-probability
        assert t._row_temp is not None
        n = t.buffer.buffer_size * t.num_envs
        obs, masks = t.buffer.obs.view(n, -1), t.buffer.masks.view(n, -1)
        acts, temp = t.buffer.actions.view(n), t._row_temp.view(n)
        t.active_net.eval()
        with torch.no_grad():
            lg = t.active_net(obs, masks)[0].float()
        gap = (F.log_softmax(lg / temp.unsqueeze(1), -1) - F.log_softmax(lg, -1)).gather(1, acts.unsqueeze(1))
        assert float(gap.abs().max()) > 1e-2


def test_no_pairs_ratio_noise_is_the_same_size() -> None:
    """The control for the bound above: without the flag the first log-ratio is not exactly 0 either on the CPU."""
    t = _trainer(None)
    t.collect_rollouts()
    probe = _FirstLogRatio()
    orig = nash_pg.torch
    nash_pg.torch = probe                                         # type: ignore[assignment]
    try:
        t.train_step()
    finally:
        nash_pg.torch = orig
    assert probe.first is not None and float(probe.first.abs().max()) < 1e-5


def _kl(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((F.softmax(a, -1) * (F.log_softmax(a, -1) - F.log_softmax(b, -1))).sum(-1).mean())


def test_the_update_reads_pi_ref_and_the_policy_at_the_row_s_temperature() -> None:
    """kl_div is KL(pi_T || pi_ref,T), each row at its own temperature: with the network away from pi_ref, the update's
    one minibatch (one epoch, every row) reports the tempered KL computed here, not the temperature-1 one."""
    t = _trainer("0.3,0.3:0.5 1.0,1.0:0.5", num_epochs=1, batch_size=48 * 8)
    for _ in range(3):
        t.collect_rollouts()
        t.train_step()
    t.collect_rollouts()
    n = t.buffer.buffer_size * t.num_envs
    obs, masks = t.buffer.obs.view(n, -1), t.buffer.masks.view(n, -1)
    assert t._row_temp is not None
    temp = t._row_temp.view(n, 1)
    with torch.no_grad():
        lg = t.active_net(obs, masks)[0].float()
        lr = t.reference_net(obs, masks)[0].float()
    tempered, plain = _kl(lg / temp, lr / temp), _kl(lg, lr)
    assert abs(tempered - plain) > 1e-3 * tempered
    m = t.train_step()
    assert m["kl_div"] == pytest.approx(tempered, rel=1e-4)


def test_the_value_inputs_on_the_afterstate_and_pre_deal_rows() -> None:
    """Every afterstate row and roll outcome, and both sides' pre-deal views, carry their side's inputs in their env's
    game after the observation; the value read at rollout time is the network's at those inputs."""
    t = _trainer("0.3,0.7:0.5 1.0,1.0:0.5", side_nets=True, envs=16, buffer_size=128)
    rows_seen: List[Any] = []
    pd_seen: List[Any] = []
    orig_build = t._build_predeal_targets

    def spy() -> None:
        pd_seen.extend(t._predeal_rows)
        orig_build()
    t._build_predeal_targets = spy                               # type: ignore[method-assign]
    orig_after = nash_pg.AfterstateCapture.after

    def after(self: Any, runner: Any, step: int, dones: np.ndarray, device: Any) -> Any:
        r = orig_after(self, runner, step, dones, device)
        if r is not None:
            rows_seen.append((r, t._env_pair.copy()))
        return r
    nash_pg.AfterstateCapture.after = after                      # type: ignore[method-assign]
    try:
        t.train_iteration()
    finally:
        nash_pg.AfterstateCapture.after = orig_after             # type: ignore[method-assign]
    w = t.buffer.obs_dim
    faces = 0
    for r, env_pair in rows_seen:
        assert r.obs.shape[1] == w + 2
        for i in range(r.obs.shape[0]):
            k = int(env_pair[int(r.envs[i])])
            own, opp = (0.3, 0.7) if k == 0 else (1.0, 1.0)
            if int(r.sides[i]) == -1:
                own, opp = opp, own
            assert torch.allclose(r.obs[i, w:], torch.tensor([1.0 - own, 1.0 - opp]))
        if r.face_obs is not None and r.face_obs.shape[0]:
            faces += int(r.face_obs.shape[0])
            assert r.face_obs.shape[1] == w + 2
            assert torch.equal(r.face_obs[:, w:], r.obs[torch.from_numpy(np.asarray(r.face_row)), w:])
    assert rows_seen and faces > 0
    assert pd_seen
    for pd in pd_seen:
        assert pd.us.shape[1] == pd.ussr.shape[1] == w + 2
        assert torch.equal(pd.us[:, w:], pd.ussr[:, w:].flip(1))


def test_metrics_per_pair() -> None:
    t = _trainer(PLAN_PAIRS, envs=16, buffer_size=128)
    m = t.train_iteration()
    labels = ["1-1", "1-0.3", "0.3-1", "0.3-0.3"]
    for lab in labels:
        assert f"tpair/{lab}/games" in m
    played = [lab for lab in labels if m.get(f"tpair/{lab}/rows", 0) > 0]
    assert played
    for lab in played:
        for key in ("entropy", "entropy_tempered", "approx_kl", "kl_ref", "value_loss", "update_entropy",
                    "update_entropy_tempered"):
            assert np.isfinite(m[f"tpair/{lab}/{key}"]), (lab, key)
    if m.get("tpair/1-1/rows", 0) > 0:
        assert m["tpair/1-1/entropy"] == pytest.approx(m["tpair/1-1/entropy_tempered"])
    if m.get("tpair/0.3-0.3/rows", 0) > 0:
        assert m["tpair/0.3-0.3/entropy_tempered"] < m["tpair/0.3-0.3/entropy"]
    for tag in ("us", "ussr"):
        assert m[f"entropy_tempered_{tag}"] <= m[f"entropy_{tag}"] + 1e-6
    pairs = parse_temperature_pairs(PLAN_PAIRS)
    assert pairs is not None
    eps = [(0, {"winner": "US", "ending_reason": "vp_track"}), (0, {"winner": "USSR", "ending_reason": "defcon1_self"}),
           (3, {"winner": "USSR", "ending_reason": "vp_track"})]
    st = episode_pair_stats(pairs, eps)
    assert st["tpair/1-1/games"] == 2 and st["tpair/1-1/us_win_rate"] == 0.5
    assert st["tpair/0.3-0.3/ussr_win_rate"] == 1.0 and st["tpair/1-0.3/games"] == 0
    assert st["tpair/1-1/ending_frac_defcon1_self"] == 0.5


def test_a_game_keeps_its_pair_and_the_draw_follows_the_shares() -> None:
    """Pairs are drawn from torch's CPU stream (seeded by --seed-sampling): reproducible, by share; one pair draws
    nothing."""
    pairs = parse_temperature_pairs(PLAN_PAIRS)
    assert pairs is not None
    torch.manual_seed(3)
    a = pairs.draw(20000)
    torch.manual_seed(3)
    assert np.array_equal(a, pairs.draw(20000))
    freq = np.bincount(a, minlength=4) / a.size
    assert np.allclose(freq, [0.4, 0.15, 0.15, 0.3], atol=0.015)
    one = parse_temperature_pairs("1.0,1.0:1")
    assert one is not None
    state = torch.get_rng_state()
    assert not one.draw(5).any() and torch.equal(state, torch.get_rng_state())
    t = _trainer("0.3,0.3:0.5 1.0,1.0:0.5")
    t.collect_rollouts()
    assert t._row_pair is not None
    rp, dones = t._row_pair.numpy(), t.buffer.dones.numpy() > 0.5
    for e in range(t.num_envs):
        for s in range(1, rp.shape[0]):
            if not dones[s - 1, e]:
                assert rp[s, e] == rp[s - 1, e]                 # a pair changes only when a game ends


# --- the spec, refusals, records --------------------------------------------------------------------------------------

def test_the_spec() -> None:
    p = parse_temperature_pairs(PLAN_PAIRS)
    assert isinstance(p, TemperaturePairs)
    assert p.canonical() == ["1,1:0.4", "1,0.3:0.15", "0.3,1:0.15", "0.3,0.3:0.3"] and p.sharp == (0.3, 0.3)
    assert parse_temperature_pairs(["1.0,1.0:0.4", "1.0,0.3:0.15", "0.3,1.0:0.15 0.3,0.3:0.3"]) == p
    assert parse_temperature_pairs(None) is None and parse_temperature_pairs([]) is None
    with pytest.raises(ValueError, match="greedy"):
        parse_temperature_pairs("1.0,0:0.5 1.0,1.0:0.5")
    with pytest.raises(ValueError, match="greedy"):
        parse_temperature_pairs("0.0,0.0:1")
    with pytest.raises(ValueError, match="positive"):
        parse_temperature_pairs("-0.5,1.0:1")
    with pytest.raises(ValueError, match="sum"):
        parse_temperature_pairs("1.0,1.0:0.5 0.3,0.3:0.4")
    with pytest.raises(ValueError, match="twice"):
        parse_temperature_pairs("1,1:0.5 1.0,1.0:0.5")
    with pytest.raises(ValueError, match="sharp pair"):
        parse_temperature_pairs("1.0,0.3:0.5 0.3,1.0:0.5")
    with pytest.raises(ValueError, match="us,ussr:share"):
        parse_temperature_pairs("1.0:1")


def test_the_cli_refuses_a_zero_temperature(monkeypatch: pytest.MonkeyPatch) -> None:
    for spec in ("1.0,0.0:1", "0,0:1"):
        monkeypatch.setattr(sys, "argv", ["train.py", "--temperature-pairs", spec])
        with pytest.raises(SystemExit):
            train_cli.main()
    monkeypatch.setattr(sys, "argv", ["train.py", "--mode", "warmup", "--temperature-pairs", "1,1:1"])
    with pytest.raises(SystemExit):
        train_cli.main()


def test_refusals() -> None:
    with pytest.raises(ValueError, match="temperature inputs"):
        NashPGTrainer(active_net=create_ladder_net("cpu", **CFG), env=TsVectorizedEnv(num_envs=2, base_seed=7),
                      num_envs=2, buffer_size=4, batch_size=8, cuda_graphs=False, device=torch.device("cpu"),
                      temperature_pairs=parse_temperature_pairs("1,1:1"))
    with pytest.raises(ValueError, match="give --temperature-pairs"):
        NashPGTrainer(active_net=create_ladder_net("cpu", **CFG, value_temp_inputs=True),
                      env=TsVectorizedEnv(num_envs=2, base_seed=7), num_envs=2, buffer_size=4, batch_size=8,
                      cuda_graphs=False, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="categorical"):
        create_ladder_net("cpu", **{**CFG, "categorical_value": True}, value_temp_inputs=True)
    with pytest.raises(ValueError, match="side-heads"):
        create_ladder_net("cpu", **CFG, side_heads=True, value_temp_inputs=True)
    refused: List[Dict[str, Any]] = [{"rollout_temps": [1.0, 0.5, 1.0, 1.0]}, {"play_mode_temp": 0.5},
                                     {"play_mode_floor": 0.1}, {"update_bf16": True}]
    for kw in refused:
        t = _trainer("1,1:1", side_nets=False, **kw)
        with pytest.raises(ValueError, match="temperature-pairs"):
            t.collect_rollouts()
    t = _trainer("1,1:1", side_nets=False)
    t.opponent_pool = object()                                     # set by the pipeline after construction
    with pytest.raises(ValueError, match="opponent pool"):
        t.collect_rollouts()


def test_it_is_a_recorded_recipe_flag() -> None:
    lf = _lf()
    assert lf._defaults()["temperature_pairs"] is None
    assert run_codes.category("temperature_pairs") == "R"
    old = _run({"run_name": "E9-A48-R219-S45", "ladder_config": {"side_nets": True}})
    assert lf.recorded(old)["temperature_pairs"] is None and "temperature_pairs" not in lf.non_default(old)
    assert "temperature_pairs" not in lf.unrecorded(old)
    pairs = parse_temperature_pairs(PLAN_PAIRS)
    assert pairs is not None
    new = _run({"run_name": "E9-A48-R219-S45", "temperature_pairs": pairs.canonical(),
                "ladder_config": {"side_nets": True, "value_temp_inputs": True}})
    assert lf.non_default(new)["temperature_pairs"] == pairs.canonical()
    assert "ladder_value_temp_inputs" not in lf.recorded(new) and not lf.unmapped_ladder_keys(new)
    assert lf.as_flags({"temperature_pairs": pairs.canonical()}) == [f"--temperature-pairs {' '.join(pairs.canonical())}"]


# --- --zero-avoid-temp1-only: the zero-avoiding term on the temperature-1 rows only ------------------------------------

@pytest.mark.parametrize("side_nets", [True, False])
def test_the_switch_on_the_single_pair_one_one_is_today_bit_for_bit(side_nets: bool, fixed_threads: Any) -> None:
    """Every row at temperature 1: the switch multiplies the learner rows by ones, so parameters (after two updates) and
    metrics are exactly the run's without it, which is today's without pairs (the test above)."""
    kw: Dict[str, Any] = dict(zero_avoid_coef=0.01, target_kl=0.02, side_nets=side_nets)
    hashes, metrics = [], []
    for extra in ({}, {"zero_avoid_temp1_only": True}):
        t = _trainer("1.0,1.0:1", **kw, **extra)
        ms = [t.train_iteration() for _ in range(2)]
        hashes.append(_hash(t, skip="\0"))
        metrics.append({k: v for k, v in ms[-1].items() if isinstance(v, float) and "time" not in k and k != "fps"})
        assert ms[-1]["zero_avoid_kl"] > 0.0
    assert hashes[0] == hashes[1]
    assert metrics[0] == metrics[1]


def _za_grads(t: NashPGTrainer, monkeypatch: pytest.MonkeyPatch) -> List[Dict[str, Any]]:
    """One update's zero-avoiding term, minibatch by minibatch: its gradient with respect to the update's logits and
    the rows' learner flags, temperatures, masks and side masks."""
    calls: List[Dict[str, Any]] = []
    orig = t._zero_avoid_term

    def spy(logits: torch.Tensor, mask: torch.Tensor, own: torch.Tensor, obs: torch.Tensor,
            temp: Optional[torch.Tensor], sides: Any, den: Any) -> torch.Tensor:
        loss = orig(logits, mask, own, obs, temp, sides, den)
        (g,) = torch.autograd.grad(loss, logits, retain_graph=True)
        calls.append(dict(g=g, logits=logits.detach().clone(), mask=mask.clone(), own=own.clone(),
                          temp=None if temp is None else temp.clone(), sides=sides))
        return loss
    monkeypatch.setattr(t, "_zero_avoid_term", spy)
    t.collect_rollouts()
    t.train_step()
    monkeypatch.undo()
    assert calls
    return calls


@pytest.mark.parametrize("side_nets", [True, False])
def test_the_switch_zero_avoids_only_the_temperature_one_rows(side_nets: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """With pairs: the term's gradient is exactly zero on every row sampled below 1, and on a temperature-1 learner row
    it is today's per-row gradient, (softmax(z) - legal / n) / N, with N the minibatch's temperature-1 learner rows
    (each side's under the side-independent update) -- what the row feels in a run without pairs. Without the switch
    (R220) the tempered rows carry the term, the mean over all learner rows."""
    for on in (True, False):
        t = _trainer(PLAN_PAIRS, side_nets=side_nets, envs=16, zero_avoid_coef=0.01, num_epochs=1,
                     zero_avoid_temp1_only=on)
        for c in _za_grads(t, monkeypatch):
            temp = c["temp"]
            assert temp is not None
            g, own = c["g"], (c["own"] > 0.5)
            t1 = temp == 1.0
            sides = c["sides"] if side_nets else (torch.ones_like(temp),)
            assert c["sides"] is None or side_nets
            legal = c["mask"].bool()
            n = legal.sum(-1, keepdim=True).float()
            per_row = F.softmax(c["logits"].float(), -1) - legal.float() / n
            want = torch.zeros_like(g)
            for f in sides:
                rows = own & (f > 0.5) & (t1 if on else torch.ones_like(t1))
                assert bool((own & (f > 0.5) & t1).any()) and bool((own & (f > 0.5) & ~t1).any())
                want[rows] = per_row[rows] / rows.sum().clamp(min=1).float()
            if on:
                assert bool((g[~t1] == 0).all())                       # exactly nothing on a tempered row
                assert bool((g[~own] == 0).all())
            else:
                assert bool((g[own & ~t1].abs().amax(-1) > 0).all())   # R220: the tempered rows carry it
            # float noise only: the term's sums and divisions against the closed form (~1e-9 at entries of ~1e-2)
            assert torch.allclose(g, want, rtol=1e-5, atol=1e-6 * float(want.abs().max()))


def test_the_switch_is_refused_without_pairs_or_the_term(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="zero-avoid-temp1-only"):
        _trainer(None, zero_avoid_coef=0.01, zero_avoid_temp1_only=True)
    with pytest.raises(ValueError, match="zero-avoid-temp1-only"):
        _trainer(PLAN_PAIRS, zero_avoid_temp1_only=True)
    for argv in (["--zero-avoid-temp1-only", "--zero-avoid-coef", "0.01"],
                 ["--zero-avoid-temp1-only", "--temperature-pairs", "1,1:1"]):
        monkeypatch.setattr(sys, "argv", ["train.py", *argv])
        with pytest.raises(SystemExit):
            train_cli.main()


def test_the_switch_is_refused_when_no_pair_plays_at_one() -> None:
    """Pairs with no temperature 1 at all leave no row for the term: the row mask zeroed every row and the clamped
    normaliser made it silently nothing. Refused, as --policy-temp1-only refuses it; one pair at 1 for one seat is
    enough."""
    with pytest.raises(ValueError, match="no pair plays at 1"):
        _trainer("0.5,0.5:0.5 0.3,0.3:0.5", zero_avoid_coef=0.01, zero_avoid_temp1_only=True)
    _trainer("0.5,1.0:0.5 0.3,0.3:0.5", zero_avoid_coef=0.01, zero_avoid_temp1_only=True)


def test_the_switch_is_a_recorded_recipe_flag() -> None:
    lf = _lf()
    assert lf._defaults()["zero_avoid_temp1_only"] is False
    assert run_codes.category("zero_avoid_temp1_only") == "R"
    pairs = parse_temperature_pairs(PLAN_PAIRS)
    assert pairs is not None
    r220 = _run({"run_name": "E9-A48-R220-S45", "temperature_pairs": pairs.canonical(), "zero_avoid_coef": 0.01,
                 "ladder_config": {"side_nets": True, "value_temp_inputs": True}})
    assert lf.recorded(r220)["zero_avoid_temp1_only"] is False
    assert "zero_avoid_temp1_only" not in lf.non_default(r220) and "zero_avoid_temp1_only" not in lf.unrecorded(r220)
    new = _run({"run_name": "E9-A48-R220-S45", "temperature_pairs": pairs.canonical(), "zero_avoid_coef": 0.01,
                "zero_avoid_temp1_only": True, "ladder_config": {"side_nets": True, "value_temp_inputs": True}})
    assert lf.non_default(new)["zero_avoid_temp1_only"] is True
    assert lf.as_flags({"zero_avoid_temp1_only": True}) == ["--zero-avoid-temp1-only"]


# --- growing the inputs onto a trained state --------------------------------------------------------------------------

def _positions(env: TsVectorizedEnv, steps: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Observations (both sides' views of each position) and the mover's masks, from a few random games."""
    rng = np.random.default_rng(5)
    obs, masks, other = [], [], []
    o, m, _ = env.reset_all()
    for _ in range(steps):
        dp = np.asarray(env.runner.get_decision_players(), dtype=np.int8)
        obs.append(np.array(o, dtype=np.float32))
        masks.append(np.array(m, dtype=np.uint8))
        other.append(np.array(env.observations_for(-dp), dtype=np.float32))
        acts = np.array([rng.choice(np.flatnonzero(row)) for row in m])
        o, m, *_ = env.step(acts)
    return (torch.from_numpy(np.concatenate(obs)), torch.from_numpy(np.concatenate(masks)),
            torch.from_numpy(np.concatenate(other)))


def test_growing_the_inputs_onto_r219_leaves_logits_and_values_unchanged(r219_state: str) -> None:
    """--temperature-pairs on an R219-shaped resume state: the inputs grow onto the network and pi_ref through zero
    weights (every saved Adam moment restored), and on positions of both sides every logit and value is exactly the
    saved network's -- read without inputs (the sharp pair, 0.7 / 0.7), at (1, 1), and at any other pair."""
    blob = torch.load(r219_state, map_location="cpu", weights_only=False)
    cfg = ladder_config_from_state_dict(blob["model_state_dict"])
    assert cfg is not None and cfg.get("side_nets") and not cfg.get("value_temp_inputs")
    plain = create_ladder_net("cpu", **cfg)
    plain.load_state_dict(blob["model_state_dict"])
    ref = create_ladder_net("cpu", **cfg)
    ref.load_state_dict(blob["reference_state_dict"])

    pairs = parse_temperature_pairs(PLAN_PAIRS)
    grown = create_ladder_net("cpu", **{**cfg, "value_temp_inputs": True})
    t = NashPGTrainer(active_net=grown, env=TsVectorizedEnv(num_envs=4, base_seed=11), num_envs=4, buffer_size=4,
                      batch_size=16, cuda_graphs=False, device=torch.device("cpu"), per_player_gae=True,
                      afterstate_value_coef=1.0, afterstate_frac=1.0, side_independent_update=True,
                      temperature_pairs=pairs)
    rng_state = torch.get_rng_state()
    load_resume_state(r219_state, grown, t, seed=45)
    torch.set_rng_state(rng_state)
    assert value_temp_play(grown) == pytest.approx((0.3, 0.3))
    names = [n for n, _ in grown.named_parameters()]
    vt = [n for n in names if "value_temp." in n]
    assert vt == ["value_temp.win", "value_temp.vp", "ussr_net.value_temp.win", "ussr_net.value_temp.vp"]
    saved = {n: p for n, p in grown.named_parameters()}
    st = t.optimizer.state
    assert all(st.get(saved[n]) is None or not st[saved[n]] for n in vt)                  # fresh moments
    moved = [n for n in names if n not in vt and st.get(saved[n])]
    assert len(moved) == len(blob["optimizer_state_dict"]["state"])                     # every saved moment restored

    obs, masks, other = _positions(t.env, 6)
    grown.eval(), plain.eval(), ref.eval(), t.reference_net.eval()
    with torch.no_grad():
        want = plain(obs, masks)
        want_other = plain(other, None)
        want_ref = ref(obs, masks)
        n = obs.shape[0]
        for vin in (None, torch.full((n, 2), 0.7), torch.zeros(n, 2), torch.rand(n, 2)):
            x = obs if vin is None else with_value_inputs(obs, vin)
            y = other if vin is None else with_value_inputs(other, vin)
            got = grown(x, masks)
            for a, b in zip(got, want):
                assert torch.equal(a, b)
            for a, b in zip(grown(y, None), want_other):
                assert torch.equal(a, b)
            assert torch.equal(grown.forward_value(y), want_other[1])
            for a, b in zip(t.reference_net(x, masks), want_ref):
                assert torch.equal(a, b)
        assert torch.equal(grown(play_obs(grown, obs), masks)[1], want[1])
    us = grown.is_us(torch.cat([obs, other]))
    assert bool(us.any()) and bool((~us).any())                       # both sides' networks read
    # The grown weights are what the inputs then learn through: nonzero weights move the values away from the saved.
    with torch.no_grad():
        for m in grown.modules():
            if isinstance(m, ValueTempInputs):
                m.win.normal_()
        assert not torch.equal(grown(obs, masks)[1], want[1])
        assert torch.equal(grown(obs, masks)[0], want[0])
    set_value_temp_play(grown, 1.0, 1.0)
    with torch.no_grad():
        assert torch.equal(grown(obs, masks)[1], want[1])           # at (1, 1) the inputs are 0
    assert isinstance(grown, LadderNet)
