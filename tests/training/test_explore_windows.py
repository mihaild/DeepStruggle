"""--explore-windows (P64 change 3c, owner 2026-12-08): sharp play, exploration in windows, the policy taught only from
the rows where it explored.

Held to: the headline detector (observation and mask alone) agrees with the rollout root's `is_headline_choice(state)`
on every decision of random games, both sides, in the base's feature set; the pre-deal park is the turn boundary (the
step that ends a turn, before the next turn's first decision, its headline), so the turn's explorer is redrawn there;
each row's temperature and value inputs follow its turn's draw (headline card choices at 1 under "t1", the inputs the
draw's either way); the pre-deal row carries the next turn's draw; the policy terms (the surrogate, the KL to pi_ref,
the KL stop's measurement, the zero-avoiding term, the entropy bonus) have exactly zero gradient from every row sampled
below 1 while the critic still reads every row; the advantages are normalised over each side's temperature-1 rows; the
spec, the refusals and the recorded flags."""

from __future__ import annotations

import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pytest
import torch

import ai.training.nash_pg as nash_pg
from ai.models.ladder_net import (create_ladder_net, ladder_config_from_state_dict, value_temp_play,
                                  with_value_inputs)
from ai.search.rollout_root import is_headline_choice
from ai.training import train as train_cli
from ai.training.generic_trainer import load_resume_state, obs_feature_bits
from ai.training.nash_pg import NashPGTrainer
from ai.training.temperature_pairs import (EXPLORE_DRAWS, ExploreWindows, headline_choice_rows,
                                           make_explore_windows)
from bindings.ts_env import TsVectorizedEnv
from tests.training.test_launch_flags import _lf, _run
from tests.training.test_side_split import CFG
from tests.training.test_temperature_pairs import _positions, r219_state  # noqa: F401 (r219_state: a fixture)
from tools.scripts import run_codes

#: The base's (R219's) observation feature set.
BASE_FEATURES = ["headline_reveal", "opp_event_gated", "uncapped_deficit", "honest_context", "relative_effects",
                 "own_known"]
WINDOWS = make_explore_windows([0.3, 1.0], [1 / 3, 1 / 3, 1 / 3], "t1")


# --- the headline detector against the rollout root's definition ------------------------------------------------------

@pytest.mark.parametrize("features", [BASE_FEATURES, []])
def test_the_headline_detector_matches_the_rollout_root(features: List[str]) -> None:
    """Every decision of random games (both sides, a few thousand states, many headlines): the detector's verdict from
    the decider's observation and mask is `is_headline_choice` of the state, with zero mismatches."""
    n_envs, steps = 32, 400
    env = TsVectorizedEnv(num_envs=n_envs, base_seed=91)
    bits = obs_feature_bits(features)
    env.set_obs_features(bits, bits)
    obs, masks, _ = env.reset_all()
    rng = np.random.default_rng(17)
    states = heads = 0
    sides = set()
    mismatches: List[Any] = []
    for _ in range(steps):
        want = np.array([is_headline_choice(env.runner.get_state(i)) for i in range(n_envs)])
        got = headline_choice_rows(torch.from_numpy(np.array(obs, dtype=np.float32)),
                                   torch.from_numpy(np.array(masks))).numpy()
        dp = np.asarray(env.runner.get_decision_players())
        for i in np.flatnonzero(got != want):
            mismatches.append((int(env.runner.get_turns()[i]), int(dp[i]), bool(want[i])))
        states += n_envs
        heads += int(want.sum())
        sides |= {int(dp[i]) for i in np.flatnonzero(want)}
        acts = np.array([rng.choice(np.flatnonzero(m)) for m in masks])
        obs, masks, *_ = env.step(acts)
    assert not mismatches, mismatches[:10]
    assert states >= 10000 and heads >= 300 and sides == {1, -1}


# --- the turn boundary ------------------------------------------------------------------------------------------------

#: card_ids::EAGLE_BEAR_LANDED_DISCARD (engine/include/ts/constants.hpp): the resolving card of the turn-end discard
#: the Eagle / Bear Has Landed space-race holder may make, a decision in the turn's cleanup, after the park.
EAGLE_BEAR_LANDED_DISCARD = 250


def test_the_pre_deal_park_is_the_turn_boundary() -> None:
    """With the pre-deal capture on, an env parks on the step that ends its turn -- after the turn's last action round,
    before the deal -- and on no other step: from the park on, every decision is the next turn's headline card choice,
    except the turn-end Eagle / Bear Has Landed discard (decided in the cleanup after the park, before the deal), and
    the turn number moves on only after a park. So redrawing at the park draws each turn's explorer before any of its
    moves (the turn-end discard, after the park, takes the new draw). A game may also end at the park (turn 10's final
    scoring): its env starts a new game, drawn there."""
    n_envs, steps = 16, 1500
    env = TsVectorizedEnv(num_envs=n_envs, base_seed=23)
    np.random.seed(4)                                          # later deals come from the global stream; 4 has discards
    obs, masks, _ = env.reset_all()
    env.runner.set_capture_predeal(True)
    rng = np.random.default_rng(3)
    parks = discards = 0
    turns = np.asarray(env.runner.get_turns()).copy()
    parked = np.zeros(n_envs, dtype=bool)                      # parked, and the new turn's headline not reached yet
    for _ in range(steps):
        acts = np.array([rng.choice(np.flatnonzero(m)) for m in masks])
        obs, masks, _r, dones, _info = env.step(acts)
        flags = np.asarray(env.runner.get_predeal()[0]).astype(bool)
        now = np.asarray(env.runner.get_turns()).copy()
        hl = headline_choice_rows(torch.from_numpy(np.array(obs, dtype=np.float32)), torch.from_numpy(np.array(masks)))
        for i in range(n_envs):
            if dones[i] > 0.5:
                parked[i] = False                              # a new game starts in the env (turn 1, drawn there)
                continue
            assert not (flags[i] and parked[i])
            parked[i] |= flags[i]
            parks += int(flags[i])
            st = env.runner.get_state(i)
            if parked[i]:
                if int(st.ctx().resolving_card) == EAGLE_BEAR_LANDED_DISCARD:
                    assert now[i] == turns[i] and not bool(hl[i])
                    discards += 1
                    continue
                # the next turn's first decision: its headline card choice
                assert now[i] == turns[i] + 1, (i, turns[i], now[i])
                assert bool(hl[i]) and is_headline_choice(st)
                parked[i] = False
            else:
                assert now[i] == turns[i], (i, turns[i], now[i])
        turns = now
    assert parks >= 4 * n_envs and discards > 0


# --- the trainer ------------------------------------------------------------------------------------------------------

def _trainer(windows: Optional[ExploreWindows] = WINDOWS, envs: int = 8, buffer_size: int = 64,
             **kw: Any) -> NashPGTrainer:
    torch.manual_seed(0)
    np.random.seed(0)
    net = create_ladder_net("cpu", **{**CFG, "side_nets": True, "value_temp_inputs": windows is not None})
    args: Dict[str, Any] = dict(active_net=net, env=TsVectorizedEnv(num_envs=envs, base_seed=7), num_envs=envs,
                                buffer_size=buffer_size, batch_size=96, lr=3e-4, eta=0.1, ref_update_freq=500,
                                cuda_graphs=False, device=torch.device("cpu"), per_player_gae=True,
                                afterstate_value_coef=1.0, afterstate_frac=1.0, afterstate_advantage=True,
                                predeal_value_coef=1.0, num_epochs=1, side_independent_update=True,
                                explore=windows)
    args.update(kw)
    return NashPGTrainer(**args)


def _draw_temps(draw: np.ndarray, players: np.ndarray, w: ExploreWindows) -> np.ndarray:
    """Each row's own temperature from its turn's draw (0 nobody, 1 US, 2 USSR) and its decider."""
    explores = ((draw == 1) & (players == 1)) | ((draw == 2) & (players == -1))
    return np.where(explores, w.explorer, w.sharp)


@pytest.mark.parametrize("headline", ["t1", "draw"])
def test_rows_follow_the_turn_s_draw(headline: str) -> None:
    """Each decision row's temperature is its decider's in the turn's draw -- 1 on every headline card choice under
    "t1" -- and its value inputs are the draw's (1 - own, 1 - opponent's) whatever the move sampled at; the draw changes
    only at a park or a game's end, and each draw is seen."""
    w = make_explore_windows([0.3, 1.0], [1 / 3, 1 / 3, 1 / 3], headline)
    t = _trainer(w, envs=16, buffer_size=160)
    parks: List[np.ndarray] = []
    orig = t.env.runner.get_predeal

    class _Runner:
        def __getattr__(self, name: str) -> Any:
            return getattr(t_runner, name)

        def get_predeal(self) -> Any:
            out = orig()
            parks.append(np.asarray(out[0]).astype(bool).copy())
            return out
    t_runner = t.env.runner
    t.env.runner = _Runner()                                      # type: ignore[assignment]
    try:
        t.collect_rollouts()
    finally:
        t.env.runner = t_runner
    assert t._row_temp is not None and t._row_vin is not None and t._row_pair is not None
    temp, vin, draw = t._row_temp.numpy(), t._row_vin.numpy(), t._row_pair.numpy()
    players = t.buffer.players.numpy().astype(np.int64)
    dones = t.buffer.dones.numpy() > 0.5
    n = t.buffer.buffer_size * t.num_envs
    hl = headline_choice_rows(t.buffer.obs.view(n, -1), t.buffer.masks.view(n, -1)).view(temp.shape).numpy()
    own = _draw_temps(draw, players, w)
    opp = _draw_temps(draw, -players, w)
    assert np.allclose(vin[..., 0], 1.0 - own) and np.allclose(vin[..., 1], 1.0 - opp)
    want = np.where(hl, 1.0, own) if headline == "t1" else own
    assert np.allclose(temp, want)
    assert hl.any() and set(np.unique(draw)) == {0, 1, 2}
    assert len(parks) == t.buffer.buffer_size
    changes = 0
    for s in range(1, draw.shape[0]):
        moved = draw[s] != draw[s - 1]
        assert not (moved & ~parks[s - 1] & ~dones[s - 1]).any()     # a draw changes only at a park or a game's end
        changes += int(moved.sum())
    assert changes > 0


def test_the_pre_deal_row_carries_the_next_turn_s_draw() -> None:
    """Both sides' pre-deal views at a park read the draw of the turn about to start -- the one the env's next decision
    row is in -- each from its own side (the two views' inputs swapped)."""
    t = _trainer(envs=16, buffer_size=160)
    seen: List[Any] = []
    orig_build = t._build_predeal_targets

    def spy() -> None:
        seen.extend(t._predeal_rows)
        orig_build()
    t._build_predeal_targets = spy                               # type: ignore[method-assign]
    t.train_iteration()
    assert t._row_pair is not None and seen
    draw = t._row_pair.numpy()
    dones = t.buffer.dones.numpy() > 0.5
    w = t.buffer.obs_dim
    checked = 0
    for pd in seen:
        assert torch.equal(pd.us[:, w:], pd.ussr[:, w:].flip(1))
        for j, e in enumerate(pd.envs):
            if pd.step + 1 >= draw.shape[0] or dones[pd.step, e]:
                continue
            k = int(draw[pd.step + 1, e])
            u = WINDOWS.explorer if k == 1 else WINDOWS.sharp
            r = WINDOWS.explorer if k == 2 else WINDOWS.sharp
            assert torch.allclose(pd.us[j, w:], torch.tensor([1.0 - u, 1.0 - r]))
            checked += 1
    assert checked > 0


def _policy_grads(t: NashPGTrainer, monkeypatch: pytest.MonkeyPatch, perturb: bool) -> Dict[str, torch.Tensor]:
    """The update's first optimiser step's whole gradient (policy and value losses; one minibatch holds every row), with
    respect to every parameter; `perturb`: first scramble the stored log-probabilities and the (normalised) advantages
    of every row sampled below 1."""
    t.collect_rollouts()
    assert t._row_temp is not None
    if perturb:
        sharp = (t._row_temp < 1.0)
        g = torch.Generator().manual_seed(5)
        t.buffer.log_probs[sharp] = -5.0 * torch.rand(int(sharp.sum()), generator=g)
        t.buffer.advantages[sharp] = 10.0 * torch.randn(int(sharp.sum()), generator=g)
    grads: Dict[str, torch.Tensor] = {}

    def capture(*a: Any, **k: Any) -> None:
        for name, p in t.active_net.named_parameters():
            if p.grad is not None and name not in grads:
                grads[name] = p.grad.detach().clone()
    monkeypatch.setattr(t.optimizer, "step", capture)
    t.train_step()
    monkeypatch.undo()
    return grads


@pytest.fixture
def fixed_threads() -> Any:
    """One thread: with several, the runner's roll outcomes can come back 1 ulp apart between two identical rollouts in
    one process (tests/training/test_temperature_pairs.py), which would hide what the comparisons below hold exact."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def test_the_policy_terms_have_no_gradient_from_a_sharp_row(monkeypatch: pytest.MonkeyPatch,
                                                            fixed_threads: Any) -> None:
    """--policy-temp1-only: scrambling the advantages and stored log-probabilities of every row sampled below 1 leaves
    the update's whole gradient (surrogate, KL to pi_ref, zero-avoiding term and entropy bonus on, the KL stop armed)
    exactly as it was -- the critic's targets do not read them -- while without the switch it moves."""
    kw: Dict[str, Any] = dict(zero_avoid_coef=0.01, ent_coef=0.01, target_kl=10.0, batch_size=10 ** 6)
    for on in (True, False):
        g0 = _policy_grads(_trainer(policy_temp1_only=on, **kw), monkeypatch, perturb=False)
        g1 = _policy_grads(_trainer(policy_temp1_only=on, **kw), monkeypatch, perturb=True)
        assert g0.keys() == g1.keys() and g0
        same = all(torch.equal(g0[k], g1[k]) for k in g0)
        assert same == on, on


def test_the_critic_reads_every_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """--policy-temp1-only leaves the value loss over every row: scrambling the value targets of the sharp rows moves the
    gradient (and the update reports the value loss over all of them)."""
    t = _trainer(policy_temp1_only=True, batch_size=10 ** 6)
    t.collect_rollouts()
    assert t._row_temp is not None
    sharp = t._row_temp < 1.0
    assert bool(sharp.any()) and bool((~sharp).any())
    calls: List[torch.Tensor] = []
    orig = t._value_loss_sides

    def spy(v_win: torch.Tensor, *a: Any, **k: Any) -> torch.Tensor:
        loss = orig(v_win, *a, **k)
        (g,) = torch.autograd.grad(loss, v_win, retain_graph=True)
        calls.append(g)
        return loss
    monkeypatch.setattr(t, "_value_loss_sides", spy)
    t.train_step()
    monkeypatch.undo()
    assert len(calls) == 1
    # the minibatch is the whole buffer, in get_batches' order: every row's value carries a gradient
    assert bool((calls[0] != 0).all())


def test_advantages_normalised_over_each_side_s_t1_rows() -> None:
    """--policy-temp1-only: after GAE each side's advantages have mean 0 and standard deviation 1 over its rows sampled
    at temperature 1 (the rows the surrogate reads), not over all its rows."""
    t = _trainer(policy_temp1_only=True, envs=16, buffer_size=128)
    t.collect_rollouts()
    assert t._row_temp is not None
    adv, p = t.buffer.advantages, t.buffer.players
    t1 = t._row_temp == 1.0
    for code in (1, -1):
        a = adv[t1 & (p == code)]
        assert a.numel() > 10
        assert float(a.mean()) == pytest.approx(0.0, abs=1e-5)
        assert float(a.std()) == pytest.approx(1.0, abs=1e-4)
        assert abs(float(adv[(p == code)].mean())) > 1e-4 or abs(float(adv[p == code].std()) - 1.0) > 1e-4


def test_metrics_by_the_turn_s_draw() -> None:
    t = _trainer(policy_temp1_only=True, zero_avoid_coef=0.01, envs=16, buffer_size=160)
    m = t.train_iteration()
    for d in EXPLORE_DRAWS:
        assert f"tpair/explorer-{d}/games" in m
        assert f"tpair/explorer-{d}/rows" in m, d
        for key in ("entropy", "entropy_tempered", "approx_kl", "kl_ref", "value_loss", "update_entropy",
                    "update_entropy_tempered", "policy_rows_frac", "approx_kl_policy"):
            assert np.isfinite(m[f"tpair/explorer-{d}/{key}"]), (d, key)
    assert m["tpair/explorer-none/entropy_tempered"] < m["tpair/explorer-none/entropy"]
    assert m["explore_headline_rows"] > 0
    assert 0.0 < m["policy_rows_frac"] < 1.0


# --- a branch of a state without the inputs ---------------------------------------------------------------------------

def test_a_branch_of_r219_grows_the_inputs_and_plays_at_nobody_s(r219_state: str) -> None:
    """--explore-windows on an R219-shaped resume state (R221's branch, with the windows' pairs): the inputs grow onto
    the network through zero weights, the play pair is nobody's (0.3, 0.3), and every logit and value is the saved
    network's -- read without inputs and at each draw's inputs, both sides."""
    blob = torch.load(r219_state, map_location="cpu", weights_only=False)
    cfg = ladder_config_from_state_dict(blob["model_state_dict"])
    assert cfg is not None and not cfg.get("value_temp_inputs")
    plain = create_ladder_net("cpu", **cfg)
    plain.load_state_dict(blob["model_state_dict"])
    grown = create_ladder_net("cpu", **{**cfg, "value_temp_inputs": True})
    t = NashPGTrainer(active_net=grown, env=TsVectorizedEnv(num_envs=4, base_seed=11), num_envs=4, buffer_size=4,
                      batch_size=16, cuda_graphs=False, device=torch.device("cpu"), per_player_gae=True,
                      afterstate_value_coef=1.0, afterstate_frac=1.0, side_independent_update=True,
                      predeal_value_coef=1.0, explore=WINDOWS, policy_temp1_only=True)
    rng_state = torch.get_rng_state()
    load_resume_state(r219_state, grown, t, seed=45)
    torch.set_rng_state(rng_state)
    assert value_temp_play(grown) == pytest.approx((0.3, 0.3))
    obs, masks, _other = _positions(t.env, 6)
    grown.eval(), plain.eval()
    n = obs.shape[0]
    with torch.no_grad():
        want = plain(obs, masks)
        for vin in (None, torch.tensor([[0.7, 0.7]]), torch.tensor([[0.0, 0.7]]), torch.tensor([[0.7, 0.0]])):
            x = obs if vin is None else with_value_inputs(obs, vin.expand(n, 2))
            for a, b in zip(grown(x, masks), want):
                assert torch.equal(a, b)


# --- the spec, refusals, records --------------------------------------------------------------------------------------

def test_the_spec() -> None:
    w = make_explore_windows([0.3, 1.0], [0.5, 0.25, 0.25], "draw")
    p = w.pairs()
    assert p.us == (0.3, 1.0, 0.3) and p.ussr == (0.3, 0.3, 1.0) and p.sharp == (0.3, 0.3)
    assert [p.label(k) for k in range(3)] == ["explorer-none", "explorer-us", "explorer-ussr"]
    assert w.record() == {"explore_windows": True, "explore_temps": [0.3, 1.0], "explore_shares": [0.5, 0.25, 0.25],
                          "explore_headline": "draw"}
    for temps, shares, hl, match in (([0.0, 1.0], [1 / 3] * 3, "t1", "greedy"),
                                     ([1.0, 1.0], [1 / 3] * 3, "t1", "below"),
                                     ([0.3, 1.0], [0.5, 0.5, 0.0], "t1", "positive"),
                                     ([0.3, 1.0], [0.5, 0.3, 0.3], "t1", "sum"),
                                     ([0.3, 1.0], [1 / 3] * 3, "sampled", "headline")):
        with pytest.raises(ValueError, match=match):
            make_explore_windows(temps, shares, hl)


def test_refusals() -> None:
    with pytest.raises(ValueError, match="pre-deal"):
        _trainer(predeal_value_coef=0.0)
    with pytest.raises(ValueError, match="not both"):
        _trainer(temperature_pairs=WINDOWS.pairs())
    with pytest.raises(ValueError, match="policy-temp1-only"):
        _trainer(None, policy_temp1_only=True)
    with pytest.raises(ValueError, match="policy-temp1-only"):
        _trainer(make_explore_windows([0.3, 0.9], [1 / 3] * 3, "t1"), policy_temp1_only=True)
    # --zero-avoid-temp1-only needs a row sampled at 1: an explorer at 1, or the headline card choices under t1.
    with pytest.raises(ValueError, match="no pair plays at 1"):
        _trainer(make_explore_windows([0.3, 0.9], [1 / 3] * 3, "draw"), zero_avoid_coef=0.01,
                 zero_avoid_temp1_only=True)
    _trainer(zero_avoid_coef=0.01, zero_avoid_temp1_only=True)                        # explorer at 1
    _trainer(make_explore_windows([0.3, 1.0], [1 / 3] * 3, "draw"), zero_avoid_coef=0.01, zero_avoid_temp1_only=True)
    _trainer(make_explore_windows([0.3, 0.9], [1 / 3] * 3, "t1"), zero_avoid_coef=0.01, zero_avoid_temp1_only=True)
    refused: List[Dict[str, Any]] = [{"z_loss_coef": 0.01}, {"logit_gap_coef": 0.1}, {"entropy_ceiling": 1.0}]
    for kw in refused:
        with pytest.raises(ValueError, match="policy-temp1-only"):
            _trainer(policy_temp1_only=True, **kw)


def test_the_cli_refusals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train_cli, "train_pipeline", _no_launch)     # an accepted command must not train
    monkeypatch.setattr(train_cli, "run_behavioral_cloning_warmup", _no_launch)
    for argv in (["--explore-windows", "--temperature-pairs", "1,1:1"],
                 ["--explore-temps", "0.2", "1.0"],
                 ["--explore-headline", "draw"],
                 ["--explore-windows", "--explore-shares", "0.5", "0.5", "0.5"],
                 ["--explore-windows"],                                    # no --predeal-value-coef
                 ["--policy-temp1-only"],
                 ["--explore-windows", "--predeal-value-coef", "1", "--rollouts-per-update", "2"],
                 ["--mode", "warmup", "--explore-windows", "--predeal-value-coef", "1"]):
        monkeypatch.setattr(sys, "argv", ["train.py", *argv])
        with pytest.raises(SystemExit):
            train_cli.main()


def _no_launch(*a: Any, **k: Any) -> None:
    raise AssertionError("the CLI accepted the flags and launched")


def test_they_are_recorded_recipe_flags() -> None:
    lf = _lf()
    d = lf._defaults()
    assert d["explore_windows"] is False and d["policy_temp1_only"] is False
    assert d["explore_temps"] == [0.3, 1.0] and d["explore_headline"] == "t1"
    for k in ("explore_windows", "explore_temps", "explore_shares", "explore_headline", "policy_temp1_only"):
        assert run_codes.category(k) == "R"
    old = _run({"run_name": "E9-A48-R221-S45", "ladder_config": {"side_nets": True}})
    rec = lf.recorded(old)
    for k in ("explore_windows", "explore_temps", "explore_shares", "explore_headline", "policy_temp1_only"):
        assert k in rec and k not in lf.non_default(old) and k not in lf.unrecorded(old)
    new = _run({"run_name": "E9-A48-R221-S45", **make_explore_windows([0.3, 1.0], [1 / 3] * 3, "t1").record(),
                "policy_temp1_only": True, "zero_avoid_coef": 0.01, "zero_avoid_temp1_only": True,
                "ladder_config": {"side_nets": True, "value_temp_inputs": True}})
    nd = lf.non_default(new)
    assert nd["explore_windows"] is True and nd["policy_temp1_only"] is True
    assert "explore_temps" not in nd and "explore_shares" not in nd and "explore_headline" not in nd
    assert lf.as_flags({"explore_windows": True, "explore_headline": "draw"}) == ["--explore-headline draw",
                                                                                   "--explore-windows"]


def test_nash_pg_reexports() -> None:
    assert nash_pg.ExploreWindows is ExploreWindows
