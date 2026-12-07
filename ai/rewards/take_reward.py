"""Take-battleground exploiters (owner, 2026-11-27): an exploiter paid for taking battlegrounds its opponent held, so that a
break the opponent leaves unrepaired becomes expensive in every region. Our networks repair broken battlegrounds about
half as often as people do, and self-play never punishes it.

**What a take is.** Per game and battleground the counter remembers who controlled it last (``held``: +1 US, -1 USSR,
0 nobody yet this game; a country nobody controls keeps its last holder). A side X *takes* a battleground when a step
it is credited with ends with X controlling one whose last holder was the other side -- in the same step (a coup, an
event, the last point of an Ops placement) or after an earlier break the holder did not repair (the opponent's control
broken in one action round, the country taken in a later one). Control is the engine's own
(``Scoring::get_country_control``), read after every step, so every means counts: Ops influence, coups, realignments,
events, either side's card.

**Whose step it is.** A step is credited to the side that decided it (the env's acting player), so the learner's own
decisions count -- its Ops, its coup and realignment rolls (drained inside its step), its events' placements, also on
an opponent's card the opponent played -- and the opponent's own plays do not: an opponent's realignment that loses
its own influence, or the opponent playing the learner's automatic event (Fidel, Sadat Expels Soviets) for Ops. The one
exception is the headline phase: both headlines resolve inside the step of whoever chose second, so a step that starts
in the headline phase credits either side with what turns to its control (a headline of the opponent's that gives the
learner a battleground is the rare case this misreads).

**Farming guard.** A side is credited with at most one take of a battleground per turn. A take needs the other side's
control first, so the only loops are take / lose / take again; within a turn they pay once, and across turns a retake is
a fresh take after the opponent got the country back. The learner can arm a loop itself only by spending a card on the
opponent's event, and the clipped, win-gated payment bounds what any number of takes is worth.

**Payment, terminal only** (so --per-player-gae accepts it). With ``x = clip(takes / scale, 0, cap)`` -- ``takes`` the
learner's takes this game, ``scale`` their 90th percentile in the target's own self-play in that seat (R185's
15,060-15,140M SWA at T=1: median 7-8 takes a game, 90th percentile 12 in either seat), so a top-decile game has x = 1
and each take adds 1 / scale -- a win pays ``win_bonus + weight * x``, a loss
``-1 + loss_weight * x`` and a draw ``loss_weight * x``. The defaults (0.2, 0.8, 0.2, cap 2) are the region exploiters'
shape: a top-decile win is worth 1.0 against 0.2 for a win with no take, and every win pays more than every loss (worst win
0.2, best loss -0.6; the constructor refuses settings that break the order). Written zero-sum from the US's side, as
the other targeted rewards, so GAE's alternating signs hold (the fixed opponent does not train).

**Reading the runner.** ``TsVectorizedEnv.step`` calls ``before_step(runner)`` before it steps: the cached observation
then holds every env's position as its decider sees it, and board slots 5 / 6 are the decider's / its opponent's
control of each country (``observation.cpp``), global slots 6 and 9 the turn and the phase. After the step,
``compute_step_rewards`` reads the same slots for the envs still playing and the finished game's state for the others
(before the env resets them). Breaks -- a step credited to X that ends the other side's control without X's -- are
counted too, for the metrics only.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import ts_engine as ts

#: The battlegrounds, from the map data.
BATTLEGROUNDS: np.ndarray = np.array([c for c in range(84) if bool(ts.MapData.get_country_info(c)["battleground"])],
                                     dtype=np.int64)

#: The observation's layout (v2.3, observation.cpp): 84 country rows of 26, 110 card rows of 14, then the globals.
BOARD_WIDTH = ts.OBS_BOARD_FEATURES
GLOBAL_OFFSET = ts.OBS_GLOBAL_OFFSET
SLOT_MY_CONTROL, SLOT_OPP_CONTROL = 5, 6
GLOBAL_TURN, GLOBAL_PHASE = 6, 9
HEADLINE = int(ts.Phase.HEADLINE)

#: The metrics' targets (``--target-takes``).
TAKE_TARGETS = ("battleground",)


def control_from_obs(obs: np.ndarray, deciders: np.ndarray) -> np.ndarray:
    """Each env's battleground control (+1 US, -1 USSR, 0 none; n x len(BATTLEGROUNDS), int8) from the runner's cached
    observations, each row in the perspective of its env's decider (``deciders``: +1 US, -1 USSR)."""
    mine = obs[:, BATTLEGROUNDS * BOARD_WIDTH + SLOT_MY_CONTROL] > 0.5
    theirs = obs[:, BATTLEGROUNDS * BOARD_WIDTH + SLOT_OPP_CONTROL] > 0.5
    d = np.asarray(deciders, dtype=np.int8)[:, None]
    return (mine.astype(np.int8) - theirs.astype(np.int8)) * d


def control_from_state(state: "ts.GameState") -> np.ndarray:
    """One position's battleground control (+1 US, -1 USSR, 0 none), from the engine."""
    return np.array([int(ts.Scoring.get_country_control(state, int(c))) for c in BATTLEGROUNDS], dtype=np.int8)


def turn_and_headline_from_obs(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each env's turn and whether it is in the headline phase, from the cached observations."""
    turn = np.rint(obs[:, GLOBAL_OFFSET + GLOBAL_TURN] * 10.0).astype(np.int64)
    phase = np.rint(obs[:, GLOBAL_OFFSET + GLOBAL_PHASE] * 6.0).astype(np.int64)
    return turn, phase == HEADLINE


class TakeCounter:
    """Takes and breaks of battlegrounds, per env and side, over each env's current game (module docstring)."""

    def __init__(self, num_envs: int) -> None:
        self.num_envs = int(num_envs)
        self.reset()

    def reset(self) -> None:
        """Forget every game (a new runner, or every env reset)."""
        n, b = self.num_envs, len(BATTLEGROUNDS)
        self.held = np.zeros((n, b), dtype=np.int8)        # the last side to control each battleground this game
        #: Per side (+1 US, -1 USSR): the turn of its last counted take of each battleground (-1 none).
        self.last_take_turn = {1: np.full((n, b), -1, dtype=np.int64), -1: np.full((n, b), -1, dtype=np.int64)}
        self.takes = {1: np.zeros(n, dtype=np.int64), -1: np.zeros(n, dtype=np.int64)}
        self.breaks = {1: np.zeros(n, dtype=np.int64), -1: np.zeros(n, dtype=np.int64)}
        self.pre_ctrl = np.zeros((n, b), dtype=np.int8)
        self.pre_turn = np.zeros(n, dtype=np.int64)
        self.pre_headline = np.zeros(n, dtype=bool)
        self.primed = False

    def before(self, ctrl: np.ndarray, turn: np.ndarray, headline: np.ndarray) -> None:
        """The positions about to be stepped: their control, turn and whether they are in the headline phase."""
        self.pre_ctrl = np.asarray(ctrl, dtype=np.int8)
        self.pre_turn = np.asarray(turn, dtype=np.int64)
        self.pre_headline = np.asarray(headline, dtype=bool)
        held = self.pre_ctrl != 0
        self.held[held] = self.pre_ctrl[held]
        self.primed = True

    def after(self, ctrl: np.ndarray, acting: np.ndarray) -> None:
        """The stepped positions' control; `acting` is each env's decider of the step (+1 US, -1 USSR)."""
        if not self.primed:
            raise RuntimeError("TakeCounter.after without before: the positions before the step were never read")
        post = np.asarray(ctrl, dtype=np.int8)
        acting = np.asarray(acting, dtype=np.int64)
        # A take: control passes to the side that did not hold the country last (only the changes are examined; most
        # steps change nothing). A break: control ends with nobody's after it.
        envs, bgs = np.nonzero((post != 0) & (post == -self.held))
        for e, b in zip(envs.tolist(), bgs.tolist()):
            side = int(post[e, b])
            if not (self.pre_headline[e] or int(acting[e]) == side):
                continue
            turn = int(self.pre_turn[e])
            if self.last_take_turn[side][e, b] != turn:
                self.takes[side][e] += 1
                self.last_take_turn[side][e, b] = turn
        envs, bgs = np.nonzero((self.pre_ctrl != 0) & (post == 0))
        for e, b in zip(envs.tolist(), bgs.tolist()):
            side = -int(self.pre_ctrl[e, b])
            if self.pre_headline[e] or int(acting[e]) == side:
                self.breaks[side][e] += 1
        held = post != 0
        self.held[held] = post[held]
        self.primed = False

    def finish(self, env: int) -> Dict[int, tuple[int, int]]:
        """Env `env`'s game is over: each side's (takes, breaks), and the env's record cleared for its next game."""
        out = {s: (int(self.takes[s][env]), int(self.breaks[s][env])) for s in (1, -1)}
        self.held[env] = 0
        for s in (1, -1):
            self.last_take_turn[s][env] = -1
            self.takes[s][env] = 0
            self.breaks[s][env] = 0
        return out


def read_before(runner: "ts.VectorizedBatchRunner") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(control, turn, headline) of every env's position the runner is about to step."""
    obs = np.asarray(runner.get_observations())
    deciders = np.asarray(runner.get_decision_players(), dtype=np.int8)
    turn, headline = turn_and_headline_from_obs(obs)
    return control_from_obs(obs, deciders), turn, headline


def read_after(runner: "ts.VectorizedBatchRunner", dones: np.ndarray,
               states: Optional[List[Optional["ts.GameState"]]]) -> np.ndarray:
    """Every env's control after a step: the cached observation for a game still going, the finished state for one
    that ended (read before the env resets it)."""
    obs = np.asarray(runner.get_observations())
    ctrl = control_from_obs(obs, np.asarray(runner.get_decision_players(), dtype=np.int8))
    for e in np.flatnonzero(dones):
        st = states[int(e)] if states is not None else None
        if st is None:
            st = runner.get_state(int(e))
        ctrl[int(e)] = control_from_state(st)
    return ctrl


class TakeTargetedReward:
    """The take-battleground exploiter's reward (module docstring). Seat-locked; terminal only."""

    terminal_only: bool = True

    def __init__(self, learner_side: int, scale: float, num_envs: int, weight: float = 0.8, win_bonus: float = 0.2,
                 loss_weight: float = 0.2, cap: float = 2.0, target: str = "battleground") -> None:
        if target not in TAKE_TARGETS:
            raise ValueError(f"--target-takes must be one of {TAKE_TARGETS}, got {target!r}")
        if learner_side not in (1, -1):
            raise ValueError(f"a take exploiter is seat-locked (--opponent-lock-side us|ussr); got learner side "
                             f"{learner_side}")
        if not scale > 0.0:
            raise ValueError(f"--takes-scale must be > 0, got {scale}")
        if not cap > 0.0 or weight < 0.0 or loss_weight < 0.0:
            raise ValueError(f"--takes-cap must be > 0 and --takes-weight / --takes-loss-weight >= 0, got {cap}, "
                             f"{weight}, {loss_weight}")
        if not win_bonus > -1.0 + loss_weight * cap:
            raise ValueError(f"the worst win ({win_bonus:+.2f}) must pay more than the best loss "
                             f"({-1.0 + loss_weight * cap:+.2f}): lower --takes-loss-weight or --takes-cap, or raise "
                             f"--takes-win-bonus")
        self.target = target
        self.learner_side, self.scale, self.num_envs = int(learner_side), float(scale), int(num_envs)
        self.weight, self.win_bonus, self.loss_weight, self.cap = float(weight), float(win_bonus), float(loss_weight), \
            float(cap)
        self.counter = TakeCounter(num_envs)
        self.runner: Optional["ts.VectorizedBatchRunner"] = None
        self.sides_of: Optional[Callable[[], np.ndarray]] = None
        #: Each env's last finished game, from the learner's side: what `episode_stats` hands the env's episode record.
        self.last_game: Dict[int, Dict[str, float]] = {}
        self.finished_takes: List[int] = []

    def attach_sides(self, sides_of: Callable[[], np.ndarray]) -> None:
        """The opponent pool's per-env learner seat, checked against the locked seat at every step."""
        self.sides_of = sides_of

    def reset(self) -> None:
        self.counter.reset()
        self.last_game = {}

    def before_step(self, runner: "ts.VectorizedBatchRunner") -> None:
        """Called by TsVectorizedEnv.step before it steps: the positions about to be played."""
        self.runner = runner
        self.counter.before(*read_before(runner))

    def x(self, takes: float) -> float:
        return float(np.clip(takes / self.scale, 0.0, self.cap))

    def payoff(self, terminal_utility: float, takes: int) -> float:
        """The learner's payoff for one finished game with `takes` takes and this terminal utility (+ US)."""
        winner = 1 if terminal_utility > 0 else -1 if terminal_utility < 0 else 0
        x = self.x(float(takes))
        if winner == self.learner_side:
            return self.win_bonus + self.weight * x
        return (-1.0 if winner == -self.learner_side else 0.0) + self.loss_weight * x

    def compute_step_rewards(self, acting_players: np.ndarray, dones: np.ndarray, terminal_utilities: np.ndarray,
                             prev_victory_points: np.ndarray, curr_victory_points: np.ndarray,
                             states: Optional[List[Optional["ts.GameState"]]] = None) -> np.ndarray:
        if self.runner is None:
            raise RuntimeError("a take-targeted reward reads the runner around each step: step it through "
                               "TsVectorizedEnv, which calls before_step")
        if self.sides_of is not None:
            sides = np.asarray(self.sides_of())
            if not (sides == self.learner_side).all():
                raise RuntimeError("a take exploiter is seat-locked, but the pool put the learner in the other seat")
        dones = np.asarray(dones, dtype=bool)
        self.counter.after(read_after(self.runner, dones, states), np.asarray(acting_players, dtype=np.int64))
        rewards = np.zeros(len(dones), dtype=np.float32)
        side = self.learner_side
        for e in np.flatnonzero(dones):
            got = self.counter.finish(int(e))
            takes, breaks = got[side]
            opp_takes, opp_breaks = got[-side]
            u_learner = self.payoff(float(terminal_utilities[e]), takes)
            rewards[e] = u_learner * side * float(acting_players[e])
            self.last_game[int(e)] = {"takes_learner": float(takes), "takes_opponent": float(opp_takes),
                                      "breaks_learner": float(breaks), "breaks_opponent": float(opp_breaks),
                                      "takes_x": self.x(float(takes))}
            self.finished_takes.append(takes)
        return rewards

    def episode_stats(self, env: int) -> Dict[str, float]:
        """The finished game's take record for env `env`'s episode (TsVectorizedEnv.step, as the game ends)."""
        return self.last_game.pop(int(env), {})

    def compute_zero_sum_sign(self, curr_players: torch.Tensor, next_players: torch.Tensor) -> torch.Tensor:
        return (curr_players * next_players).float()

    def metrics(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        if self.finished_takes:
            t = np.asarray(self.finished_takes, dtype=np.float64)
            out["takes/x_mean"] = float(np.mean(np.clip(t / self.scale, 0.0, self.cap)))
            out["takes/top_decile_share"] = float(np.mean(t >= self.scale))
        self.finished_takes = []
        return out
