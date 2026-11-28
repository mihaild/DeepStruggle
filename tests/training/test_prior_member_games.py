"""The critic prior in games against fixed seat-true members, on the absorption arm's path (owner, 2026-11-28: "when
playing against exploiters, don't forget to add prior to critic").

Every moment of a game against a member is the critic's against THAT member: the decision rows (P46), and since
2026-11-28 the afterstate moments (their values, each roll outcome before the exact average, the last-moment
bootstraps) and the afterstate / pre-deal rows of the value loss. The prior is the learner's seat's: under
--side-independent-update with --update-learner-rows-only the member's rows take none, so nothing of it reaches the
learner's other network; self-play is untouched; beta = 0 is no prior at all."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
import torch

from ai.models.ladder_net import LadderNet, create_ladder_net
from ai.training.afterstate_critic import BEFORE_ROLL, AfterstateRows
from ai.training.generic_trainer import check_critic_prior
from ai.training.nash_pg import NashPGTrainer, _value_only, prior_apply
from ai.training.opponent_pool import OpponentPool
from bindings.ts_env import TsVectorizedEnv
from tests.training.test_side_split import CFG

NUM_ENVS = 8
#: The learner's running score against each member in the US seat (self-play's US score held at 50%).
RATES = (0.2, 0.3)


@pytest.fixture(autouse=True)
def _one_thread() -> Any:
    """Bit-identity is asked of CPU reads whose threaded matmuls otherwise vary by an ulp from run to run (two
    identical rollouts' roll averages differ by ~3e-8 with the default threads, by nothing with one)."""
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def _member(seed: int) -> LadderNet:
    torch.manual_seed(seed)
    return create_ladder_net("cpu", **CFG).eval()


def _pool(prior: int, rates: Tuple[float, float] = RATES) -> OpponentPool:
    pool = OpponentPool([_member(1), _member(2)], num_envs=NUM_ENVS, frac=0.5, seed=3, lock_learner_side=1,
                        seats=[-1, -1], per_game_own=True, prior_window=prior, prior_turn_weight=(0.9, 0.5))
    if prior:
        # Held fixed through the rollout, so every row of a member's games has one known beta.
        pool.prior_alpha = 0.0
        for oid, r in zip(pool.ids, rates):
            pool.prior_rate[(oid, 1)] = r
    return pool


def _trainer(prior: bool, gain: str = "fixed", rates: Tuple[float, float] = RATES, h: float = 0.0,
             **kw: Any) -> NashPGTrainer:
    torch.manual_seed(0)
    net = create_ladder_net("cpu", **{**CFG, "side_nets": True})
    if h:
        # A learned gain that is not zero yet (the head starts at exactly 0): h(s) = h everywhere, both side copies.
        for name, p in net.named_parameters():
            if name.endswith("prior_gain_head.2.bias"):
                with torch.no_grad():
                    p.fill_(h)
    args: Dict[str, Any] = dict(active_net=net, env=TsVectorizedEnv(num_envs=NUM_ENVS, base_seed=7),
                                num_envs=NUM_ENVS, buffer_size=96, batch_size=192, lr=3e-4, eta=0.1,
                                ref_update_freq=500, cuda_graphs=False, device=torch.device("cpu"),
                                per_player_gae=True, afterstate_value_coef=1.0, afterstate_frac=1.0,
                                afterstate_advantage=True, predeal_value_coef=1.0, side_independent_update=True,
                                adv_norm_learner_only=True, update_learner_rows_only=True, zero_avoid_coef=0.01,
                                critic_prior=prior, critic_prior_gain=gain, critic_prior_gain_init="zero"
                                if gain == "learned" else "line")
    args.update(kw)
    t = NashPGTrainer(**args)
    t.opponent_pool = _pool(1000 if prior else 0, rates)
    return t


def _rollout(t: NashPGTrainer) -> Dict[str, Any]:
    """One rollout; the raw (pre-normalisation) advantages and returns, the stored values, which envs played a member
    for the whole rollout, and the rollout's afterstate rows (before the update consumes them)."""
    buf = t.buffer
    snap: Dict[str, Any] = {}
    orig = buf.normalise_advantages

    def grab() -> None:
        snap["adv"] = buf.advantages.clone()
        snap["ret"] = buf.returns_win.clone()
        orig()

    buf.normalise_advantages = grab        # type: ignore[method-assign]
    torch.manual_seed(11)
    np.random.seed(11)
    pool = t.opponent_pool
    assert pool is not None
    t.collect_rollouts()
    snap["values"] = buf.values_win.clone()
    snap["mixed"] = pool.is_mixed.copy()
    snap["as_rows"] = list(t._as_rows)
    snap["learner"] = buf.learner.clone()
    snap["players"] = buf.players.clone()
    return snap


def _logit(q: float) -> float:
    return math.log(q / (1 - q))


# ---- the refusals -----------------------------------------------------------------------------------------------

def test_the_prior_is_allowed_with_the_afterstate_and_predeal_critics_on_the_per_player_chain() -> None:
    base = dict(opponent_per_game=True, opponent_frac=0.15, afterstate_value_coef=1.0, predeal_value_coef=1.0,
                per_player_gae=True, same_perspective_bootstrap=False, value_selfplay_only=False,
                value_learner_only=False)
    check_critic_prior(**base)                                                        # type: ignore[arg-type]
    for kw, needle in ((dict(per_player_gae=False), "--afterstate-value-coef without --per-player-gae"),
                       (dict(per_player_gae=False, afterstate_value_coef=0.0), "--predeal-value-coef without"),
                       (dict(same_perspective_bootstrap=True), "--same-perspective-bootstrap"),
                       (dict(value_selfplay_only=True), "--value-selfplay-only"),
                       (dict(value_learner_only=True), "--value-learner-only"),
                       (dict(opponent_per_game=False), "--opponent-per-game"),
                       (dict(opponent_frac=0.0), "--opponent-frac")):
        with pytest.raises(ValueError, match=needle):
            check_critic_prior(**{**base, **kw})                                      # type: ignore[arg-type]


def test_side_independent_update_takes_the_prior_only_with_learner_rows_only() -> None:
    with pytest.raises(ValueError, match="--critic-prior-window without --update-learner-rows-only"):
        _trainer(True, update_learner_rows_only=False, adv_norm_learner_only=False)
    _trainer(True)


# ---- the pool ---------------------------------------------------------------------------------------------------

def test_the_seat_beta_is_the_members_and_member_rows_take_none_under_learner_rows_only() -> None:
    pool = _pool(1000)
    seat, beta = pool.prior_seat_beta()
    turns = np.full(NUM_ENVS, 4)
    for i in range(NUM_ENVS):
        if pool.is_mixed[i]:
            oid = int(pool.env_member[i])
            assert seat[i] == 1 and beta[i] == pytest.approx(_logit(RATES[pool.ids.index(oid)]), rel=1e-6)
        else:
            assert seat[i] == 0 and beta[i] == 0.0
    member = np.full(NUM_ENVS, -1)
    assert pool.prior_shift(member, turns).any()                                    # the member's rows: -w beta
    assert not pool.prior_shift(member, turns, learner_rows_only=True).any()
    assert not pool.prior_terms(member, turns, learner_rows_only=True)[0].any()
    us = np.full(NUM_ENVS, 1)
    assert np.array_equal(pool.prior_shift(us, turns), pool.prior_shift(us, turns, learner_rows_only=True))


def test_a_fixed_pool_keeps_its_prior_table_across_a_resume() -> None:
    a = _pool(1000)
    a.paths = ["/x/a.pt", "/x/b.pt"]
    a.prior_sp_us = 0.61
    blob = a.state_dict()
    b = _pool(1000, rates=(0.5, 0.5))
    b.paths = list(a.paths)
    assert b.restore_prior(blob)
    assert b.prior_rate == a.prior_rate and b.prior_sp_us == pytest.approx(0.61)
    c = _pool(1000, rates=(0.5, 0.5))
    c.paths = ["/x/b.pt", "/x/a.pt"]                    # other members under the same ids: not restored
    assert not c.restore_prior(blob) and c.prior_sp_us == 0.5


# ---- the rollout ------------------------------------------------------------------------------------------------

def _rows_with(snap: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """(the member envs, the self-play envs) of the rollout."""
    m = snap["mixed"]
    return np.flatnonzero(m), np.flatnonzero(~m)


def test_self_play_rows_are_bit_identical_with_and_without_the_prior() -> None:
    off = _rollout(_trainer(False))
    on = _rollout(_trainer(True))
    mem, sp = _rows_with(on)
    assert np.array_equal(off["mixed"], on["mixed"])
    for key in ("values", "adv", "ret"):
        assert torch.equal(off[key][:, sp], on[key][:, sp]), key
    # ... and the learner's rows in the member games are shifted.
    lrn = on["learner"][:, mem] > 0.5
    assert not torch.equal(off["values"][:, mem][lrn], on["values"][:, mem][lrn])


def test_beta_zero_is_no_prior_at_all() -> None:
    """Every member at the self-play score: the rollout, the afterstate rows and the update are bit-identical."""
    results = []
    for prior in (False, True):
        t = _trainer(prior, gain="learned", rates=(0.5, 0.5), h=0.3)
        snap = _rollout(t)
        torch.manual_seed(12)
        t.train_step()
        results.append((snap, {k: v.detach().clone() for k, v in t.active_net.named_parameters()}))
    (a, pa), (b, pb) = results
    for key in ("values", "adv", "ret"):
        assert torch.equal(a[key], b[key]), key
    assert len(a["as_rows"]) == len(b["as_rows"])
    for ra, rb in zip(a["as_rows"], b["as_rows"]):
        for x, y in ((ra.values, rb.values), (ra.avg, rb.avg)):     # NaN where a row is not read / has no die
            assert torch.equal(torch.isnan(x), torch.isnan(y)) and torch.equal(torch.nan_to_num(x), torch.nan_to_num(y))
    assert all(torch.equal(pa[k], pb[k]) for k in pa)


def _raw_values(t: NashPGTrainer, obs: torch.Tensor) -> torch.Tensor:
    t.active_net.eval()
    with torch.no_grad():
        return _value_only(t.active_net, obs).reshape(-1).float()


@pytest.mark.parametrize("gain", ["fixed", "learned"])
def test_member_game_moments_take_the_prior_and_self_play_moments_do_not(gain: str) -> None:
    """Each afterstate moment's value, and each roll outcome's before the average, is the raw critic shifted by its
    game's prior: (base + h) beta in the learner's seat of a member game, nothing on the member's side or in self-play."""
    t = _trainer(True, gain=gain, h=0.4 if gain == "learned" else 0.0)
    snap = _rollout(t)
    pool = t.opponent_pool
    assert pool is not None
    seen_shifted = seen_member_side = seen_selfplay = 0
    for r in snap["as_rows"]:
        r: AfterstateRows
        assert r.prior_beta is not None and r.prior_base is not None
        envs, sides = np.asarray(r.envs), np.asarray(r.sides)
        member_game = snap["mixed"][envs]
        expect_on = member_game & (sides == 1)
        assert np.array_equal(r.prior_beta != 0, expect_on)
        seen_shifted += int(expect_on.sum())
        seen_member_side += int((member_game & (sides == -1)).sum())
        seen_selfplay += int((~member_game).sum())
        raw = _raw_values(t, r.obs)
        g = torch.from_numpy(r.prior_base) + (0.4 if gain == "learned" else 0.0)
        b = torch.from_numpy(r.prior_beta)
        want = prior_apply(raw, g * b, b != 0)
        read = np.asarray(r.kinds) != BEFORE_ROLL if r.exact else np.ones(len(envs), dtype=bool)
        assert r.values is not None and r.avg is not None
        assert torch.allclose(r.values[read], want[read], atol=1e-5)
        if gain == "fixed" and expect_on.any():
            w = np.array([pool.prior_turn_w(int(x)) for x in t._prior_step_turn[r.step, envs]])  # type: ignore[index]
            assert np.allclose(r.prior_base[expect_on], w[expect_on])
        if r.face_obs is not None and r.face_obs.shape[0]:
            assert r.face_row is not None and r.face_prob is not None and r.face_term is not None
            fraw = _raw_values(t, r.face_obs)
            fr = np.asarray(r.face_row)
            fb = torch.from_numpy(r.prior_beta[fr])
            fg = torch.from_numpy(r.prior_base[fr]) + (0.4 if gain == "learned" else 0.0)
            fv = torch.where(torch.from_numpy(np.asarray(r.face_term)), torch.from_numpy(np.asarray(r.face_res)),
                             prior_apply(fraw, fg * fb, fb != 0))
            avg = torch.zeros(len(envs)).index_add_(0, torch.from_numpy(fr), torch.from_numpy(r.face_prob).float() * fv)
            has = np.bincount(fr, minlength=len(envs)) > 0
            assert torch.allclose(r.avg[has], avg[has], atol=1e-5)
    assert seen_shifted and seen_member_side and seen_selfplay


@pytest.mark.parametrize("gain", ["fixed", "learned"])
def test_afterstate_and_predeal_rows_in_member_games_are_shifted_in_the_value_loss(gain: str) -> None:
    t = _trainer(True, gain=gain, h=0.4 if gain == "learned" else 0.0)
    snap = _rollout(t)
    calls: List[Tuple[int, int]] = []
    orig = t._prior_on_rows

    def spy(obs: torch.Tensor, v: torch.Tensor, beta: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
        calls.append((int(beta.numel()), int((beta != 0).sum())))
        out = orig(obs, v, beta, base)
        assert torch.equal(out[beta == 0], v[beta == 0])              # rows without a prior untouched
        if bool((beta != 0).any()):
            assert not torch.allclose(out[beta != 0], v[beta != 0])
        return out

    t._prior_on_rows = spy                                               # type: ignore[method-assign]
    torch.manual_seed(12)
    t.train_step()
    assert t._as_prior is not None and t._pd_prior is not None
    for beta, _base in (t._as_prior, t._pd_prior):
        nz = beta[beta != 0]
        # The learner's US seat in a member game only: beta = logit(score) - logit(0.5), one value per member.
        allowed = torch.tensor([_logit(q) for q in RATES])
        assert nz.numel() and bool(torch.isclose(nz.unsqueeze(1), allowed.unsqueeze(0), atol=1e-5).any(1).all())
        assert bool((beta == 0).any())                                  # self-play rows are there, unshifted
    assert calls and sum(c[1] for c in calls) > 0
    del snap


def test_the_learned_gain_trains_on_member_games_and_never_the_other_network() -> None:
    def run(rates: Tuple[float, float]) -> Dict[str, torch.Tensor]:
        t = _trainer(True, gain="learned", rates=rates, h=0.2)
        _rollout(t)
        torch.manual_seed(12)
        t.train_step()
        return {k: v.detach().clone() for k, v in t.active_net.named_parameters()}

    start = {k: v.detach().clone() for k, v in _trainer(True, gain="learned", h=0.2).active_net.named_parameters()}
    with_prior = run(RATES)
    no_prior = run((0.5, 0.5))
    us_head = [k for k in start if k.startswith("prior_gain_head.")]
    ussr_head = [k for k in start if k.startswith("ussr_net.prior_gain_head.")]
    assert us_head and ussr_head
    assert any(not torch.equal(start[k], with_prior[k]) for k in us_head)
    for k in ussr_head:
        assert torch.equal(start[k], with_prior[k])
    for k in us_head + ussr_head:                       # beta = 0 everywhere: the head is never read
        assert torch.equal(start[k], no_prior[k])


def _max_diff(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor], keys: List[str]) -> float:
    return max(float((a[k] - b[k]).abs().max()) for k in keys)


def test_the_ussr_network_is_unaffected_by_the_prior() -> None:
    """The prior acts in the learner's US seat of the member games only: the learner's USSR network's update is the
    same with and without it (within CPU noise, ~3e-7, test_seat_true_members), its US network's is not."""
    out: List[Dict[str, torch.Tensor]] = []
    for prior in (False, True):
        t = _trainer(prior, gain="learned", h=0.3)
        _rollout(t)
        torch.manual_seed(12)
        t.train_step()
        out.append({k: v.detach().clone() for k, v in t.active_net.named_parameters()})
    ussr = [k for k in out[0] if k.startswith("ussr_net.")]
    us = [k for k in out[0] if not k.startswith("ussr_net.")]
    assert _max_diff(out[0], out[1], us) > 1e-4
    assert _max_diff(out[0], out[1], ussr) < 1e-5
