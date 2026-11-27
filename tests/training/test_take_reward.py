"""The take-battleground exploiter's reward (ai/rewards/take_reward.py; owner, 2026-11-27): the learner's takes of
battlegrounds the opponent held, counted from the engine's control before and after every step of its own, paid only at
the game's end."""
from __future__ import annotations

import random
from typing import Any, Callable, Dict, List, Sequence, Tuple, Union, cast

import numpy as np
import pytest
import ts_engine as ts

from ai.rewards.take_reward import (BATTLEGROUNDS, TakeCounter, TakeTargetedReward, control_from_state, read_before)
from ai.training.generic_trainer import train_pipeline
from ai.training.opponent_games import summarize_opponent_episodes
from bindings.ts_env import TsVectorizedEnv

E = ts.Engine
L = ts.CardLocation
US, USSR = ts.Player.US, ts.Player.USSR
ANGOLA, ZAIRE, SOUTH_AFRICA, EGYPT = 59, 57, 63, 29
BOTSWANA = int(ts.MapData.get_country_by_name("Botswana"))
MARSHALL_PLAN = int(ts.CardData.get_card_by_name("Marshall Plan"))         # 4 Ops, the US's own card
SADAT = int(ts.CardData.get_card_by_name("Sadat Expels Soviets"))          # US: all USSR out of Egypt, +1 US
CARD, EVENT, OPS_INFLUENCE, OPS_COUP, OPS_REALIGN = 0, 110, 112, 113, 114


def _bg(country: int) -> int:
    return int(np.flatnonzero(BATTLEGROUNDS == country)[0])


# ---- The counter on its own: credit, breaks, the farming guard ----

def _ctrl(**held: int) -> np.ndarray:
    """One env's battleground control with the named countries (by id: c59=...) held, all others nobody's."""
    c = np.zeros((1, len(BATTLEGROUNDS)), dtype=np.int8)
    for k, v in held.items():
        c[0, _bg(int(k[1:]))] = v
    return c


def _step(tc: TakeCounter, pre: np.ndarray, post: np.ndarray, mover: int, turn: int = 3,
          headline: bool = False) -> None:
    tc.before(pre, np.array([turn]), np.array([headline]))
    tc.after(post, np.array([mover]))


def test_a_take_is_the_deciders_step_turning_the_opponents_battleground_to_it() -> None:
    tc = TakeCounter(1)
    _step(tc, _ctrl(c59=-1), _ctrl(c59=1), mover=1)            # the US coups the USSR's Angola
    assert (tc.takes[1][0], tc.takes[-1][0], tc.breaks[1][0]) == (1, 0, 0)


def test_a_break_without_a_take_is_a_break_and_the_later_take_still_counts() -> None:
    tc = TakeCounter(1)
    _step(tc, _ctrl(c59=-1), _ctrl(), mover=1, turn=3)         # broken, not taken
    assert (tc.takes[1][0], tc.breaks[1][0]) == (0, 1)
    _step(tc, _ctrl(), _ctrl(), mover=-1, turn=3)              # the USSR does not repair it
    _step(tc, _ctrl(), _ctrl(c59=1), mover=1, turn=4)          # the US takes it next turn: the USSR held it last
    assert (tc.takes[1][0], tc.breaks[1][0]) == (1, 1)


def test_a_country_nobody_held_is_no_take() -> None:
    tc = TakeCounter(1)
    _step(tc, _ctrl(), _ctrl(c59=1), mover=1)
    assert tc.takes[1][0] == 0


def test_the_opponents_own_step_credits_the_learner_nothing() -> None:
    """The USSR's own step hands the US a battleground (its failed realignment, the US event it played for Ops): no
    take for anyone -- not the US, which did not decide the step, not the USSR, which did not gain it."""
    tc = TakeCounter(1)
    _step(tc, _ctrl(c29=-1), _ctrl(c29=1), mover=-1)
    assert (tc.takes[1][0], tc.takes[-1][0]) == (0, 0)
    assert tc.held[0, _bg(EGYPT)] == 1                          # but the US holds it now: a USSR retake is a take
    _step(tc, _ctrl(c29=1), _ctrl(c29=-1), mover=-1)
    assert tc.takes[-1][0] == 1


def test_the_headline_phase_credits_whichever_side_gains() -> None:
    tc = TakeCounter(1)
    _step(tc, _ctrl(c29=-1), _ctrl(c29=1), mover=-1, headline=True)    # the US headline, resolved in the USSR's step
    assert (tc.takes[1][0], tc.takes[-1][0]) == (1, 0)


def test_a_battleground_is_taken_at_most_once_a_turn() -> None:
    """The farming guard: take, lose, take again within one turn pays once; a retake in a later turn pays again."""
    tc = TakeCounter(1)
    for _ in range(3):
        _step(tc, _ctrl(c59=-1), _ctrl(c59=1), mover=1, turn=5)
        _step(tc, _ctrl(c59=1), _ctrl(c59=-1), mover=-1, turn=5)
    assert (tc.takes[1][0], tc.takes[-1][0]) == (1, 1)
    _step(tc, _ctrl(c59=-1), _ctrl(c59=1), mover=1, turn=6)
    _step(tc, _ctrl(c10=-1), _ctrl(c10=1), mover=1, turn=6)    # another battleground the same turn counts
    assert tc.takes[1][0] == 3


def test_finishing_a_game_clears_the_env_only() -> None:
    tc = TakeCounter(2)
    pre = np.concatenate([_ctrl(c59=-1), _ctrl(c59=-1)])
    post = np.concatenate([_ctrl(c59=1), _ctrl(c59=1)])
    tc.before(pre, np.array([3, 3]), np.array([False, False]))
    tc.after(post, np.array([1, 1]))
    assert tc.finish(0) == {1: (1, 0), -1: (0, 0)}
    assert tc.takes[1].tolist() == [0, 1] and tc.held[0].tolist() == [0] * len(BATTLEGROUNDS)


def test_the_observation_reads_the_engines_control_turn_and_phase() -> None:
    feats = int(ts.OBS_FEATURE_HEADLINE_REVEAL | ts.OBS_FEATURE_UNCAPPED_DEFICIT | ts.OBS_FEATURE_HONEST_CONTEXT
                | ts.OBS_FEATURE_RELATIVE_EFFECTS)
    r = ts.VectorizedBatchRunner(16, 5)
    r.set_obs_features([feats] * 16, [0] * 16)
    rng = np.random.default_rng(0)
    seen_control = headlines = 0
    for _ in range(600):
        ctrl, turn, headline = read_before(r)
        for e in range(16):
            st = r.get_state(e)
            if E.is_terminal(st):
                continue
            want = control_from_state(st)
            assert (ctrl[e] == want).all() and turn[e] == int(st.turn)
            assert bool(headline[e]) == (st.current_phase == ts.Phase.HEADLINE)
            seen_control += int((want != 0).sum())
            headlines += int(headline[e])
        masks = np.asarray(r.get_action_masks())
        r.step_flat_all([int(rng.choice(np.flatnonzero(m))) for m in masks], True)
        for e, done in enumerate(r.get_terminals()):
            if done:
                r.reset_game(e, int(rng.integers(1, 1 << 30)))
    assert seen_control > 0 and headlines > 0


# ---- Scripted positions through an attached env, as in training ----

def _reach(seed: int, want: Callable[[ts.GameState], bool]) -> ts.GameState:
    for k in range(200):
        s = ts.GameState()
        E.init_game(s, seed + k)
        rng = random.Random(seed + k)
        for _ in range(20000):
            if E.is_terminal(s):
                break
            if want(s):
                return s
            E.step_flat(s, rng.choice([i for i, v in enumerate(E.get_flat_action_mask(s)) if v]))
    raise AssertionError("no such position reached")


def _action_round(player: "ts.Player", seed: int = 3) -> ts.GameState:
    def want(s: ts.GameState) -> bool:
        return (s.current_phase == ts.Phase.ACTION_ROUND and s.ctx_stack_depth == 0
                and s.ctx().decision_type == ts.DecisionType.SELECT_CARD and s.ctx().decision_player == player
                and s.phasing_player == player and 2 <= s.turn <= 3 and s.action_round <= 5)
    return _reach(seed, want)


def _with_card(s: ts.GameState, card: int, player: "ts.Player") -> ts.GameState:
    s.set_card_location(card, L.HAND_US_UNKNOWN if player == US else L.HAND_USSR_UNKNOWN)
    s.defcon = 5
    return s


Act = Union[int, Callable[[ts.GameState], int]]


def _first_legal(s: ts.GameState) -> int:
    return int(np.flatnonzero(np.asarray(E.get_flat_action_mask(s)))[0])


def _run(start: ts.GameState, acts: Sequence[Act], side: int = 1
         ) -> Tuple[TakeTargetedReward, List[Tuple[int, Dict[int, Tuple[int, int]]]]]:
    """Plays `acts` from `start` in an env with the reward attached (learner seat `side`). Returns the reward and, per
    step, its decider and every battleground whose control the step changed (before, after), read from the states."""
    r = TakeTargetedReward(side, 5.0, 1)
    env = TsVectorizedEnv(num_envs=1, base_seed=1, reward_calculator=r, auto_reset=False)
    env.reset_all()
    env.runner.set_state(0, start)
    env.runner.refresh_all()
    log: List[Tuple[int, Dict[int, Tuple[int, int]]]] = []
    for a in acts:
        st = env.runner.get_state(0)
        act = a(st) if callable(a) else a
        assert np.asarray(env.runner.get_action_masks())[0][act], (act, st.ctx().decision_type)
        mover = int(env.runner.get_decision_players()[0])
        pre = control_from_state(st)
        env.step(np.array([act]))
        post = control_from_state(env.runner.get_state(0))
        log.append((mover, {int(BATTLEGROUNDS[i]): (int(pre[i]), int(post[i])) for i in np.flatnonzero(pre != post)}))
    return r, log


def test_an_ops_placement_through_a_break_is_one_take() -> None:
    s = _with_card(_action_round(US), MARSHALL_PLAN, US)
    s.set_country(ANGOLA, 0, 1)                  # the USSR's (stability 1)
    s.set_country(BOTSWANA, 1, 0)                # the US's access
    r, log = _run(s, [MARSHALL_PLAN - 1, OPS_INFLUENCE, 116 + ANGOLA, 116 + ANGOLA, 116 + ANGOLA])
    assert log[2] == (1, {ANGOLA: (-1, 0)}) and log[3] == (1, {ANGOLA: (0, 1)})   # 2 Ops to break, 1 to take
    assert (r.counter.takes[1][0], r.counter.breaks[1][0]) == (1, 1)


def test_a_break_alone_is_no_take() -> None:
    s = _with_card(_action_round(US), MARSHALL_PLAN, US)
    s.set_country(ANGOLA, 0, 1)
    s.set_country(BOTSWANA, 1, 0)
    r, log = _run(s, [MARSHALL_PLAN - 1, OPS_INFLUENCE, 116 + ANGOLA, 116 + BOTSWANA, 116 + BOTSWANA])
    assert log[2] == (1, {ANGOLA: (-1, 0)})
    assert (r.counter.takes[1][0], r.counter.breaks[1][0]) == (0, 1)


def test_a_coup_take() -> None:
    s = _with_card(_action_round(US), MARSHALL_PLAN, US)
    s.set_country(ANGOLA, 0, 1)                  # 4 Ops against stability 1: every roll removes it and takes over
    r, log = _run(s, [MARSHALL_PLAN - 1, OPS_COUP, 116 + ANGOLA])
    assert log[2] == (1, {ANGOLA: (-1, 1)})
    assert r.counter.takes[1][0] == 1


def test_a_realignment_take_whenever_the_roll_makes_one() -> None:
    taken = 0
    for k in range(12):
        s = _with_card(_action_round(US), MARSHALL_PLAN, US)
        s.set_country(ANGOLA, 1, 2)              # the USSR's; the US holds three of its neighbours
        s.set_country(ZAIRE, 1, 0)
        s.set_country(BOTSWANA, 2, 0)
        s.set_country(SOUTH_AFRICA, 3, 0)
        s.rng_state = 1000 + k
        r, log = _run(s, [MARSHALL_PLAN - 1, OPS_REALIGN, 116 + ANGOLA])
        took = log[2][1].get(ANGOLA) == (-1, 1)
        assert r.counter.takes[1][0] == int(took), (k, log)
        taken += int(took)
    assert 0 < taken < 12


def test_an_event_take() -> None:
    s = _with_card(_action_round(US), SADAT, US)
    s.set_country(EGYPT, 1, 3)                   # the USSR's; the event leaves the US 2 against none
    r, log = _run(s, [SADAT - 1, EVENT])
    assert log[1] == (1, {EGYPT: (-1, 1)})
    assert r.counter.takes[1][0] == 1


def test_the_opponent_playing_the_learners_event_for_ops_is_not_the_learners_take() -> None:
    s = _with_card(_action_round(USSR, seed=5), SADAT, USSR)
    s.set_country(EGYPT, 1, 3)
    r, log = _run(s, [SADAT - 1, OPS_INFLUENCE, _first_legal])
    flipped = [m for m, ch in log if ch.get(EGYPT) == (-1, 1)]
    assert flipped == [-1], log                  # the US got Egypt in a step the USSR decided
    assert (r.counter.takes[1][0], r.counter.takes[-1][0]) == (0, 0)


def test_the_learners_headline_resolved_in_the_opponents_step_is_its_take() -> None:
    def us_headlines_first(s: ts.GameState) -> bool:
        return (s.current_phase == ts.Phase.HEADLINE and s.headline_stage == 0 and s.turn >= 2
                and s.ctx().decision_player == US)
    s = _with_card(_reach(7, us_headlines_first), SADAT, US)
    s.set_country(EGYPT, 1, 3)
    r, log = _run(s, [SADAT - 1, _first_legal])
    assert log[1][0] == -1 and log[1][1].get(EGYPT) == (-1, 1)     # resolved inside the USSR's headline choice
    assert r.counter.takes[1][0] == 1


# ---- The payment: terminal only, the learner's takes only ----

@pytest.mark.parametrize("side", [1, -1])
def test_the_payment_is_terminal_and_reads_the_learners_takes_only(side: int, monkeypatch: pytest.MonkeyPatch) -> None:
    r = TakeTargetedReward(side, 4.0, 1)
    assert r.terminal_only
    win, loss = float(side), -float(side)
    assert r.payoff(win, 2) == pytest.approx(0.2 + 0.8 * 0.5)
    assert r.payoff(win, 100) == pytest.approx(0.2 + 0.8 * 2.0)            # clipped at the cap
    assert r.payoff(loss, 2) == pytest.approx(-1.0 + 0.2 * 0.5)
    assert r.payoff(0.0, 4) == pytest.approx(0.2)
    assert r.payoff(win, 0) == pytest.approx(0.2)
    # Through compute_step_rewards, the runner's reads replaced by the positions given: the learner's take and then the
    # opponent's are paid nothing when they happen; the won game's end pays one take (the opponent's is not counted),
    # as the mover's reward.
    after: List[np.ndarray] = []
    monkeypatch.setattr("ai.rewards.take_reward.read_after", lambda runner, dones, states: after.pop(0))
    r.runner = cast(Any, object())
    z = np.zeros(1)

    def step(pre: np.ndarray, post: np.ndarray, mover: int, done: bool, u: float = 0.0) -> float:
        r.counter.before(pre, np.array([3]), np.array([False]))
        after.append(post)
        return float(r.compute_step_rewards(np.array([mover]), np.array([done]), np.array([u]), z, z)[0])

    assert step(_ctrl(c59=-side), _ctrl(c59=side), side, False) == 0.0
    assert step(_ctrl(c59=side, c10=side), _ctrl(c59=side, c10=-side), -side, False) == 0.0
    last = step(_ctrl(c59=side, c10=-side), _ctrl(c59=side, c10=-side), -side, True, win)
    assert last * -side * side == pytest.approx(0.2 + 0.8 * 0.25)
    assert r.episode_stats(0) == {"takes_learner": 1.0, "takes_opponent": 1.0, "breaks_learner": 0.0,
                                  "breaks_opponent": 0.0, "takes_x": 0.25}


def test_every_win_pays_more_than_every_loss_and_bad_settings_are_refused() -> None:
    r = TakeTargetedReward(1, 4.0, 1)
    assert r.payoff(1.0, 0) > r.payoff(-1.0, 10_000)
    with pytest.raises(ValueError):
        TakeTargetedReward(1, 4.0, 1, loss_weight=0.7)       # best loss -1 + 1.4 > worst win 0.2
    with pytest.raises(ValueError):
        TakeTargetedReward(0, 4.0, 1)                        # seat-locked only
    with pytest.raises(ValueError):
        TakeTargetedReward(1, 0.0, 1)
    with pytest.raises(ValueError):
        TakeTargetedReward(1, 4.0, 1, target="country")


def test_a_whole_game_pays_only_at_the_end_and_records_both_sides_takes() -> None:
    """Random games in an auto-resetting env: every non-terminal reward is 0; a finished game pays the payoff of the
    learner's counted takes (as the mover's reward) and its episode record carries both sides' counts."""
    side = -1
    r = TakeTargetedReward(side, 3.0, 8)
    env = TsVectorizedEnv(num_envs=8, base_seed=11, reward_calculator=r)
    _, masks, _ = env.reset_all()
    rng = np.random.default_rng(4)
    finished = 0
    for _ in range(6000):
        movers = np.asarray(env.runner.get_decision_players(), dtype=np.float64)
        running = {s: r.counter.takes[s].copy() for s in (1, -1)}
        acts = np.array([int(rng.choice(np.flatnonzero(m))) for m in np.asarray(masks)])
        _, masks, rew, dones, info = env.step(acts)
        assert (rew[~np.asarray(dones, dtype=bool)] == 0.0).all()
        for ep in info["completed_episodes"]:
            e = int(ep["env_idx"])
            assert {"takes_learner", "takes_opponent", "breaks_learner", "breaks_opponent", "takes_x"} <= set(ep)
            # The game's last step can add a take; the record is at least what was counted before it.
            assert ep["takes_learner"] >= running[side][e] and ep["takes_opponent"] >= running[-side][e]
            want = r.payoff(float(ep["terminal_utility"]), int(ep["takes_learner"]))
            assert float(rew[e]) * movers[e] * side == pytest.approx(want, abs=1e-6)
            finished += 1
        if finished >= 6:
            break
    assert finished >= 6
    assert r.metrics()["takes/x_mean"] >= 0.0


# ---- Metrics and refusals ----

def test_vs_opponent_metrics_are_the_learners_counts() -> None:
    eps: List[Dict[str, Any]] = [
        {"env_idx": 0, "winner": "USSR", "ending_reason": "20vp", "victory_points": -20, "turn": 6, "learner_seat": -1,
         "takes_learner": 5.0, "takes_opponent": 1.0, "breaks_learner": 2.0, "breaks_opponent": 0.0, "takes_x": 1.0},
        {"env_idx": 1, "winner": "US", "ending_reason": "20vp", "victory_points": 20, "turn": 7, "learner_seat": -1,
         "takes_learner": 1.0, "takes_opponent": 3.0, "breaks_learner": 0.0, "breaks_opponent": 4.0, "takes_x": 0.2}]
    out = summarize_opponent_episodes(eps, seats_seen=[-1])
    assert out["vs_opp_takes"] == 3.0 and out["vs_opp_opp_takes"] == 2.0
    assert out["vs_opp_breaks_learner_ussr"] == 1.0 and out["vs_opp_opp_breaks_learner_ussr"] == 2.0
    assert out["vs_opp_takes_x"] == pytest.approx(0.6)
    assert "vs_opp_takes_learner_us" not in out
    plain = summarize_opponent_episodes([{k: v for k, v in eps[0].items() if "take" not in k and "break" not in k}])
    assert not any("take" in k or "break" in k for k in plain)


@pytest.mark.parametrize("kwargs, needle", [
    (dict(target_takes="battleground", takes_scale=8.0, opponent_frac=1.0), "--opponent-lock-side"),
    (dict(target_takes="battleground", takes_scale=8.0, opponent_lock_side="us", opponent_frac=0.5),
     "--opponent-frac 1.0"),
    (dict(target_takes="battleground", takes_scale=0.0, opponent_lock_side="us", opponent_frac=1.0), "--takes-scale"),
    (dict(target_takes="battleground", takes_scale=8.0, opponent_lock_side="us", opponent_frac=1.0,
          target_endings=["defcon"]), "one payoff"),
    (dict(target_takes="battleground", takes_scale=8.0, opponent_lock_side="us", opponent_frac=1.0,
          reward_scheme="shaped"), "--reward-scheme terminal"),
    (dict(target_takes="battleground", takes_scale=8.0, opponent_lock_side="us", opponent_frac=1.0,
          vp_potential=0.05), "--vp-potential"),
])
def test_a_take_exploiter_is_refused_outside_its_setting(kwargs: Dict[str, Any], needle: str) -> None:
    base: Dict[str, Any] = dict(train_steps=1_000_000, snapshot_every_steps=100_000)
    base.update(kwargs)
    with pytest.raises(ValueError, match=needle):
        train_pipeline(**base)
