"""The learner's games against an opponent, summarised per learner seat (2026-11-26).

A run with an opponent pool (`--opponent-frac` > 0), a fixed exploit target (`--opponent-frac 1.0`, seat-locked or
both seats) or the searched opponent plays some or all of its games as the learner against someone else. The endgame
section (`summarize_completed_episodes`) has always read self-play games only, so a run at `--opponent-frac 1.0`
showed no win rate, no ending mix and no game length at all, and `opp_win_rate_mean` -- the learner's whole-run,
Beta-smoothed score per pool member, averaged over members, which leaves out the games T-17 cannot attribute -- was
the only result it had.

These are the learner's games, from the learner's side: in each, `learner_seat` is the seat the learner played (+1 US,
-1 USSR), recorded by NashPGTrainer as the game ended. Every metric is `vs_opp_<stem>` pooled over the learner's seats
and `vs_opp_<stem>_learner_us` / `_learner_ussr` per seat; a seat with no game this iteration is absent, never 0.

* `vs_opp_games` -- games finished this iteration;
* `vs_opp_win_rate` / `_draw_rate` / `_loss_rate` -- this iteration's games (the recent window), and
  `vs_opp_win_rate_ema` -- the same smoothed over iterations (`ResultSmoother`, about `EMA_GAMES` games' memory);
* `vs_opp_win_by_<ending>` / `vs_opp_loss_by_<ending>` -- the share of the learner's games it won / lost by that
  ending (ENDING_REASON_KEYS, plus `defcon1` for the three DEFCON endings together), so the win splits sum to the win
  rate. As everywhere, `defcon1_self` is the LOSER's own decision and `defcon1_provoked` the winner's: a learner loss
  by `defcon1_self` is the learner setting off DEFCON 1 itself; `defcon1_headline` is the loser's headlined Missile
  Envy, while it resolved (owner, 2026-12-08: not counted as the loser's own decision);
* `vs_opp_m<id>_games` / `_win_rate` / `_draw_rate` / `_mean_vp` / `_win_rate_ema` -- per pool member that played whole
  games (`--opponent-per-game`; the seat-true members of `--opponent-seat`), not split by seat;
* `vs_opp_mean_turn`, `vs_opp_mean_ply` -- game length;
* `vs_opp_mean_vp` -- final VP from the learner's side (positive: the learner ahead), `vs_opp_mean_vp_margin` its size;
* `vs_opp_target_win_rate` -- under `--target-endings`, the share of games the learner won by a target ending;
* under `--target-takes` (ai/rewards/take_reward.py), per game: `vs_opp_takes` / `vs_opp_opp_takes` -- battlegrounds the
  learner / the opponent took (the other side held it, a step of the taker's own turned it), `vs_opp_breaks` /
  `vs_opp_opp_breaks` -- the other side's control ended by the breaker's step without its own, and `vs_opp_takes_x` --
  the learner's clipped take term x. Each side's counts are its own steps' only;
* under `--target-region` (ai/rewards/region_reward.py; P57, owner 2026-11-27), per game and region (europe, asia --
  Southeast Asia included --, middle_east, africa, central_america, south_america, and `all`):
  `vs_opp_score_vp_<region>` / `vs_opp_opp_score_vp_<region>` -- the scoring VP the learner / its opponent gained there
  (every scoring of the region, whoever played the card, and final scoring's share; Europe Control's booking left out:
  it is an ending, `vs_opp_win_by_europe_control`), and `vs_opp_score_x` -- the learner's clipped region term x.
"""

from __future__ import annotations

from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from bindings.ts_env import ENDING_REASON_KEYS

#: Metric-key prefix of every learner-vs-opponent statistic, and the TensorBoard section they are charted under.
PREFIX = "vs_opp_"
TB_SECTION = "vs_opponent"

#: Per learner seat: (seat code, metric-key suffix, TensorBoard run directory). The pooled series has no suffix and is
#: written from the run's own directory, so each `vs_opponent/<stem>` chart carries three lines: pooled, the learner
#: as US, the learner as USSR -- the endgame section's sibling-run layout.
SEATS: Tuple[Tuple[int, str, str], ...] = ((1, "_learner_us", "learner_us"), (-1, "_learner_ussr", "learner_ussr"))

#: The ending family `--target-endings` names (ai.rewards.reward_calculator.TARGET_ENDINGS) of each ending key.
REASON_FAMILY: Mapping[str, str] = {
    "20vp": "20vp", "europe_control": "europe_control", "final_scoring": "final_scoring", "wargames": "wargames",
    "defcon1_self": "defcon", "defcon1_provoked": "defcon", "defcon1_headline": "defcon",
}

#: The ending splits, as metric-key stems.
ENDING_STEMS: Tuple[str, ...] = tuple(ENDING_REASON_KEYS) + ("defcon1",)

#: How many games the smoothed win rate remembers, roughly: each iteration moves it by min(1, games / EMA_GAMES) of
#: the way to that iteration's rate (an exploiter at 512 envs finishes ~300 games an iteration, so ~7 iterations).
EMA_GAMES = 2000.0

#: Under --target-takes: each per-game take statistic's stem and the episode key the take reward recorded it under
#: (TakeTargetedReward.episode_stats), all from the learner's side.
TAKE_STEMS: Tuple[Tuple[str, str], ...] = (
    ("takes", "takes_learner"), ("opp_takes", "takes_opponent"), ("breaks", "breaks_learner"),
    ("opp_breaks", "breaks_opponent"), ("takes_x", "takes_x"))

#: Under --target-region: each per-game scoring statistic's stem and the episode key the region reward recorded it
#: under (RegionTargetedReward.episode_stats), all from the learner's side.
SCORE_REGIONS: Tuple[str, ...] = ("europe", "asia", "middle_east", "africa", "central_america", "south_america", "all")
SCORE_STEMS: Tuple[Tuple[str, str], ...] = (
    tuple((f"score_vp_{r}", f"score_vp_learner_{r}") for r in SCORE_REGIONS)
    + tuple((f"opp_score_vp_{r}", f"score_vp_opponent_{r}") for r in SCORE_REGIONS)
    + (("score_x", "score_x"),))

#: Every stem a seat group carries (the pooled and per-seat keys are `vs_opp_<stem>[<suffix>]`).
STEMS: Tuple[str, ...] = (
    ("games", "win_rate", "draw_rate", "loss_rate", "win_rate_ema", "target_win_rate",
     "mean_turn", "mean_ply", "mean_vp", "mean_vp_margin")
    + tuple(stem for stem, _key in TAKE_STEMS)
    + tuple(stem for stem, _key in SCORE_STEMS)
    + tuple(f"{kind}_by_{e}" for kind in ("win", "loss") for e in ENDING_STEMS))


def tb_tag(stem: str) -> str:
    """The TensorBoard tag of a `vs_opp_<stem>` key (without its seat suffix)."""
    return f"{TB_SECTION}/{stem}"


def _learner_result(ep: Mapping[str, Any]) -> int:
    """+1 the learner won, -1 it lost, 0 a draw (the episode's signed terminal utility against its seat)."""
    seat = int(ep["learner_seat"])
    winner = str(ep.get("winner", ""))
    if winner == "US":
        return 1 if seat == 1 else -1
    if winner == "USSR":
        return 1 if seat == -1 else -1
    return 0


def _group(episodes: Sequence[Mapping[str, Any]], suffix: str,
           targets: Optional[FrozenSet[str]]) -> Dict[str, float]:
    n = len(episodes)
    out: Dict[str, float] = {f"{PREFIX}games{suffix}": float(n)}
    if n == 0:
        return out
    results = [_learner_result(ep) for ep in episodes]
    out[f"{PREFIX}win_rate{suffix}"] = sum(1 for r in results if r > 0) / n
    out[f"{PREFIX}draw_rate{suffix}"] = sum(1 for r in results if r == 0) / n
    out[f"{PREFIX}loss_rate{suffix}"] = sum(1 for r in results if r < 0) / n
    reasons = [str(ep.get("ending_reason", "")) for ep in episodes]
    for kind, sign in (("win", 1), ("loss", -1)):
        for key in ENDING_REASON_KEYS:
            out[f"{PREFIX}{kind}_by_{key}{suffix}"] = sum(
                1 for r, why in zip(results, reasons) if r == sign and why == key) / n
        out[f"{PREFIX}{kind}_by_defcon1{suffix}"] = (out[f"{PREFIX}{kind}_by_defcon1_self{suffix}"]
                                                     + out[f"{PREFIX}{kind}_by_defcon1_provoked{suffix}"]
                                                     + out[f"{PREFIX}{kind}_by_defcon1_headline{suffix}"])
    if targets:
        out[f"{PREFIX}target_win_rate{suffix}"] = sum(
            1 for r, why in zip(results, reasons) if r > 0 and REASON_FAMILY.get(why) in targets) / n
    turns = [float(ep["turn"]) for ep in episodes if "turn" in ep]
    if turns:
        out[f"{PREFIX}mean_turn{suffix}"] = float(np.mean(turns))
    plies = [float(ep["ply"]) for ep in episodes if "ply" in ep]
    if plies:
        out[f"{PREFIX}mean_ply{suffix}"] = float(np.mean(plies))
    for stem, key in TAKE_STEMS + SCORE_STEMS:
        vals = [float(ep[key]) for ep in episodes if key in ep]
        if vals:
            out[f"{PREFIX}{stem}{suffix}"] = float(np.mean(vals))
    vps = [float(ep["victory_points"]) * int(ep["learner_seat"]) for ep in episodes if "victory_points" in ep]
    if vps:
        out[f"{PREFIX}mean_vp{suffix}"] = float(np.mean(vps))
        out[f"{PREFIX}mean_vp_margin{suffix}"] = float(np.mean(np.abs(vps)))
    return out


def summarize_opponent_episodes(episodes: Sequence[Mapping[str, Any]],
                                target_endings: Optional[Sequence[str]] = None,
                                seats_seen: Optional[Sequence[int]] = None) -> Dict[str, float]:
    """One iteration's learner-vs-opponent games: pooled, and per learner seat.

    `seats_seen` are the seats the learner has played in any game so far: such a seat with no game this iteration
    reports `vs_opp_games_learner_<seat>` 0 and nothing else, and a seat it never played reports nothing at all (a
    seat-locked run has one seat's charts, not a flat zero line for the other)."""
    bad = [ep for ep in episodes if int(ep.get("learner_seat", 0)) not in (1, -1)]
    if bad:
        raise ValueError(f"{len(bad)} learner-vs-opponent episode(s) without a learner seat (+1 / -1), e.g. {bad[0]}")
    targets = frozenset(target_endings) if target_endings else None
    out = _group(episodes, "", targets)
    seen = set(int(s) for s in (seats_seen or ()))
    for seat, suffix, _run in SEATS:
        group = [ep for ep in episodes if int(ep["learner_seat"]) == seat]
        if group or seat in seen:
            out.update(_group(group, suffix, targets))
    out.update(_member_groups(episodes))
    return out


def member_key(member: int, stem: str) -> str:
    """A per-member key: `vs_opp_m<id>_<stem>` (charted as vs_opponent/m<id>_<stem>)."""
    return f"{PREFIX}m{int(member)}_{stem}"


def _member_groups(episodes: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    """Per pool member that played whole games (`opponent_member`, --opponent-per-game): games, the learner's win /
    draw rate and mean VP from its side. Seat-true members (--opponent-seat) take one seat, so no seat split."""
    out: Dict[str, float] = {}
    for m in sorted({int(ep["opponent_member"]) for ep in episodes if "opponent_member" in ep}):
        group = [ep for ep in episodes if int(ep.get("opponent_member", -1)) == m]
        results = [_learner_result(ep) for ep in group]
        out[member_key(m, "games")] = float(len(group))
        out[member_key(m, "win_rate")] = sum(1 for r in results if r > 0) / len(group)
        out[member_key(m, "draw_rate")] = sum(1 for r in results if r == 0) / len(group)
        vps = [float(ep["victory_points"]) * int(ep["learner_seat"]) for ep in group if "victory_points" in ep]
        if vps:
            out[member_key(m, "mean_vp")] = float(np.mean(vps))
    return out


class ResultSmoother:
    """The learner's win rate against the opponent, smoothed over iterations, pooled and per seat.

    Each iteration with n games moves it min(1, n / `memory_games`) of the way to that iteration's win rate, so it
    remembers about `memory_games` games however many finish per iteration; the first iteration with games sets it.
    Unlike `opp_win_rate_mean` it counts every game the learner played (none is lost to attribution), is a recent
    figure rather than the whole run's, and is split by the learner's seat. Not saved in the resume state: a resumed
    leg's first iteration sets it afresh.
    """

    def __init__(self, memory_games: float = EMA_GAMES) -> None:
        if memory_games <= 0:
            raise ValueError(f"memory_games must be positive, got {memory_games}")
        self.memory_games = float(memory_games)
        #: suffix ("" pooled, "_learner_us", "_learner_ussr") -> smoothed win rate
        self.rate: Dict[str, float] = {}
        #: The seats the learner has played in any game.
        self.seats_seen: List[int] = []

    def update(self, stats: Dict[str, float]) -> Dict[str, float]:
        """Fold one iteration's `summarize_opponent_episodes` output in; returns the `vs_opp_win_rate_ema*` keys of
        every group that has had a game."""
        out: Dict[str, float] = {}
        for suffix in ("",) + tuple(sfx for _s, sfx, _r in SEATS):
            n = float(stats.get(f"{PREFIX}games{suffix}", 0.0))
            if n > 0:
                w = float(stats[f"{PREFIX}win_rate{suffix}"])
                if suffix in self.rate:
                    a = min(1.0, n / self.memory_games)
                    self.rate[suffix] = (1.0 - a) * self.rate[suffix] + a * w
                else:
                    self.rate[suffix] = w
            if suffix in self.rate:
                out[f"{PREFIX}win_rate_ema{suffix}"] = self.rate[suffix]
        # Per pool member (vs_opp_m<id>_win_rate_ema), by the same rule.
        for key, n in stats.items():
            if not (key.startswith(f"{PREFIX}m") and key.endswith("_games")) or n <= 0:
                continue
            m = key[len(PREFIX) + 1:-len("_games")]
            if not m.isdigit():
                continue
            w = float(stats[member_key(int(m), "win_rate")])
            tag = f"m{m}"
            if tag in self.rate:
                a = min(1.0, float(n) / self.memory_games)
                self.rate[tag] = (1.0 - a) * self.rate[tag] + a * w
            else:
                self.rate[tag] = w
        for tag, rate in self.rate.items():
            if tag.startswith("m"):
                out[member_key(int(tag[1:]), "win_rate_ema")] = rate
        return out

    def observe_seats(self, episodes: Sequence[Mapping[str, Any]]) -> None:
        for ep in episodes:
            s = int(ep.get("learner_seat", 0))
            if s in (1, -1) and s not in self.seats_seen:
                self.seats_seen.append(s)


def opponent_iteration_stats(episodes: Sequence[Mapping[str, Any]], smoother: ResultSmoother,
                             target_endings: Optional[Sequence[str]] = None) -> Dict[str, float]:
    """Everything one iteration logs about the learner's games against the opponent: the window and the smoothed."""
    smoother.observe_seats(episodes)
    stats = summarize_opponent_episodes(episodes, target_endings, smoother.seats_seen)
    stats.update(smoother.update(stats))
    return stats
