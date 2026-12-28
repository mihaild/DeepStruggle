"""P67's trainer side (research/plans/P67_two_level_network.md): where level 1 runs, what each side keeps, and the
update's play-grouped minibatches.

**Level-1 points** (step 0's definition, research/log/P67_card_play_counts.md, plus the owner's headline re-encode,
2026-12-21), each read from a row's own observation and mask -- no state copy, no engine change:

* every card choice that opens a play: a SELECT_CARD decision in HEADLINE (headline_stage 0) or ACTION_ROUND with no card
  resolving or suspended (`card_choice_rows`; the engine's open_play.owner == NONE, held to it by the tests);
* a side's first setup placement: its first decision of the game, in SETUP, when it keeps nothing yet;
* once more after the headlines are revealed: a side's first decision with phase HEADLINE and headline_stage 1 or 2
  (both headlines chosen, committed face up and resolving in Ops order -- `StateMachine` sets stage 1 the moment the
  second card is chosen). That is a decision inside a headline's resolution -- the side's own headline Event's targets,
  or its answer to the opponent's (a discard, a choice the Event gives it). A side with no decision there keeps its
  headline-choice output until its first action-round card choice, which is a point anyway, and nothing extra runs.
  With headline_reveal (the box-4 holder sees the opponent's headline before choosing, which every network since E8
  reads), the box-4 holder's headline pass already saw both cards; its re-encode adds only what the first headline's
  resolution changed. The rule is the same for both sides.

**What is kept** per env and side (`KeptState`): level 1's read-in image of its global, register and country tokens
(ai/models/level1.py), until that side's next point; zeros before its first; reset when the env's game ends. The rows of
a rollout are tagged with the play they belong to (`tag`: one float after the observation, the play's index in the
rollout's play table, -1 for none); the play table holds each play's level-1 observation, so the update recomputes level
1 once a play (`PlayPartition`) and the reference reads its own.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch

import ts_engine as ts
from ai.models.ladder_net import LadderNet, level1_columns, level1_kept
from ai.models.level1 import AGE_CAP, AGE_WIDTH, Level1
from ai.training.graphed_forward import GraphCache
from ai.training.overlap import SAFE as OVERLAP_SAFE

_CARD_ROWS, _CARD_WIDTH, _GLOBALS = 110, 14, 100
_ACTIVE_SLOT = 13
_PHASE_GLOBAL, _DECISION_GLOBAL, _HEADLINE_STAGE_GLOBAL = 9, 72, 72 + 19
#: Columns after a captured or stored row's observation: its play, then its kept output's age.
TAG_WIDTH = 1 + AGE_WIDTH
#: The level-1 pass in the rollout runs on its point rows padded to a multiple of this (copies of the first): a few
#: shapes, for compiled blocks and CUDA graphs alike.
POINT_BUCKET = 64


def _g0() -> int:
    return int(ts.OBS_SIZE) - _GLOBALS


def _phase_is(obs: torch.Tensor, phase: "ts.Phase") -> torch.Tensor:
    return ((obs[:, _g0() + _PHASE_GLOBAL] * 6.0) - float(int(phase))).abs() < 0.25


def card_choice_rows(obs: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """(B,) bool: a card choice that opens a play -- SELECT_CARD in HEADLINE (stage 0) or ACTION_ROUND, no card row
    resolving or suspended (ACTIVE_CARD >= 0.6), a card among the legal moves (an action round may also offer a pass in
    the branch block: the eighth round's extra-round holder)."""
    g0 = _g0()
    c0 = g0 - _CARD_ROWS * _CARD_WIDTH
    hl = _phase_is(obs, ts.Phase.HEADLINE) & (obs[:, g0 + _HEADLINE_STAGE_GLOBAL] == 0.0)
    ar = _phase_is(obs, ts.Phase.ACTION_ROUND)
    sel = (hl | ar) & (obs[:, g0 + _DECISION_GLOBAL + int(ts.DecisionType.SELECT_CARD)] > 0.5)
    active = obs[:, c0:g0].reshape(obs.shape[0], _CARD_ROWS, _CARD_WIDTH)[:, :, _ACTIVE_SLOT]
    sel &= ~(active > 0.45).any(dim=1)
    legal = masks > 0
    card = int(ts.FLAT_CARD)
    in_cards = legal[:, card:card + _CARD_ROWS].sum(dim=1)
    return sel & (in_cards > 0)


def headline_choice_point(obs: torch.Tensor) -> torch.Tensor:
    """(B,) bool: phase HEADLINE at stage 0 -- the side choosing its headline (with `card_choice_rows`)."""
    return _phase_is(obs, ts.Phase.HEADLINE) & (obs[:, _g0() + _HEADLINE_STAGE_GLOBAL] == 0.0)


def headline_revealed_rows(obs: torch.Tensor) -> torch.Tensor:
    """(B,) bool: phase HEADLINE with headline_stage 1 or 2 -- both headlines revealed and resolving."""
    st = obs[:, _g0() + _HEADLINE_STAGE_GLOBAL] * 3.0
    return _phase_is(obs, ts.Phase.HEADLINE) & (st > 0.5) & (st < 2.5)


def setup_rows(obs: torch.Tensor) -> torch.Tensor:
    return _phase_is(obs, ts.Phase.SETUP)


def tag(obs: torch.Tensor, plays: torch.Tensor, age: torch.Tensor) -> torch.Tensor:
    """`obs` with each row's play index (-1: none) and its kept output's age (`kept_age`) after it."""
    return torch.cat([obs, plays.to(obs.dtype).unsqueeze(1), age.to(obs.dtype)], dim=1)


def untag(tagged: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(the observation, each row's play index, its age) of tagged rows."""
    w = tagged.shape[1] - TAG_WIDTH
    return tagged[:, :w], tagged[:, w].round().long(), tagged[:, w + 1:]


#: How the steps behind the age's first number are counted (owner, 2026-12-28, option b). A trainer's runner records the
#: moments after every decision (its afterstate capture), and the walk that does so applies the forced steps and dice
#: itself, which the runner's counter never sees: there one decision counts one, so the number says "the opponent has
#: decided since the pass". A runner without the capture (every match) counts the forced steps and dice too, and the same
#: network then reads 1 on about 3% more of its decisions. A network is evaluated under the count it was trained on:
#: recorded in its run's metadata.json (AGE_COUNT_KEY), carried on its level 1 (`set_age_count`), asked for by KeptPlayer.
AGE_DECISIONS = "decisions"
AGE_APPLIED = "applied_steps"
AGE_COUNTS = (AGE_DECISIONS, AGE_APPLIED)
AGE_COUNT_KEY = "level1_age_count"


def trainer_age_count(afterstate_value_coef: float, per_player_gae: bool) -> str:
    """The count a trainer with these options stores with its rows. One trainer's rows follow one definition only: with
    the capture on part of the decisions they would follow neither, so that is refused."""
    if afterstate_value_coef <= 0.0:
        return AGE_APPLIED
    if not per_player_gae:
        raise ValueError("a network with level 1 needs the afterstate capture on every decision (--per-player-gae) or on "
                         "none: on some, its age's first number counts forced steps after some decisions and not others")
    return AGE_DECISIONS


def set_age_count(net: torch.nn.Module, count: Optional[str]) -> None:
    """Mark a P67 network with the age count it was trained on (None: not recorded); nothing for another network."""
    if count is not None and count not in AGE_COUNTS:
        raise ValueError(f"unknown {AGE_COUNT_KEY} {count!r}; one of {AGE_COUNTS}")
    l1 = getattr(net, "level1", None)
    if isinstance(l1, Level1):
        l1.age_count = count


def age_count_of(net: torch.nn.Module) -> Optional[str]:
    l1 = getattr(net, "level1", None)
    return l1.age_count if isinstance(l1, Level1) else None


def recorded_age_count(checkpoint_path: str) -> Optional[str]:
    """The count the metadata.json beside a checkpoint (its run's) records; None where there is none."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(checkpoint_path)), "metadata.json"), encoding="utf-8") as f:
            count = json.load(f).get(AGE_COUNT_KEY)
    except (OSError, ValueError):
        return None
    return None if count is None else str(count)


def check_resumed_age_count(recorded: Optional[str], trainer_count: str, source: str) -> None:
    """A trained P67 state goes on under the count it was trained on, or not at all."""
    if recorded != trainer_count:
        raise ValueError(f"{source}: its network's age count is {recorded or 'not recorded'}, this trainer's rows use "
                         f"{trainer_count!r} (metadata.json {AGE_COUNT_KEY}; ai/training/two_level.py)")


def kept_age(own: torch.Tensor, opp: torch.Tensor, since: torch.Tensor) -> torch.Tensor:
    """(B, 3), the kept output's age (owner, 2026-12-21, "make it exact"): [1.0 if more steps are counted in the env since
    the side's pass than the side's own decision rows, the side's own decisions since the pass, the opponent's], the
    counts capped at AGE_CAP and divided by it. `since` is the env's counted steps since the pass, by the network's
    definition: AGE_APPLIED counts an opponent's decision, an auto-advanced forced step and a die, AGE_DECISIONS the
    decisions alone."""
    other = (since > own).float()
    cap = float(AGE_CAP)
    return torch.stack([other, own.clamp(max=AGE_CAP).float() / cap, opp.clamp(max=AGE_CAP).float() / cap], dim=1)


def side_index(players: torch.Tensor) -> torch.Tensor:
    """Player codes (+1 US, -1 USSR) as kept-state indices (0 US, 1 USSR)."""
    return (players.long() != 1).long()


class KeptState:
    """Each env's and side's kept output on the device, and the rollout's play table.

    `points` decides each row's level-1 point; `advance` runs level 1 on the point rows (padded to POINT_BUCKET), files
    their observations as new plays and returns each row's input to level 2 (the observation and its side's kept output)
    and its play. `begin_rollout` re-files every kept play at the head of the next rollout's table and recomputes its
    output with the current weights, so the behaviour policy is the current network's on every row (the 1.8% of rows
    whose play opened in the rollout before); `reset` clears an env whose game ended.

    The kept output's age is counted here, per env and side: the decisions of each side applied since that side's last
    pass (`note_applied`: every decision row of the env, whoever made it; `advance` notes its own rows), and the env's
    step count at the pass, which the caller hands in with each row (`applied`: the env's count at that row). The trainer
    hands in its runner's counter (VectorizedBatchRunner.get_applied_steps), which with the afterstate capture on counts
    decisions only (AGE_DECISIONS); the update and pi_ref read the age stored with each row; KeptPlayer hands in the
    count its network was trained on."""

    def __init__(self, num_envs: int, obs_dim: int, kept_width: int, device: torch.device) -> None:
        self.num_envs, self.obs_dim, self.kept_width, self.device = int(num_envs), int(obs_dim), int(kept_width), device
        self.kept = torch.zeros((2, num_envs, kept_width), device=device)
        self.valid = torch.zeros((2, num_envs), dtype=torch.bool, device=device)
        self.refreshed = torch.zeros((2, num_envs), dtype=torch.bool, device=device)
        self.l1_obs = torch.zeros((2, num_envs, obs_dim), device=device)
        self.play = torch.full((2, num_envs), -1, dtype=torch.long, device=device)
        #: Decisions applied since each side's pass: its own, the opponent's; and the turn of the pass.
        self.own_n = torch.zeros((2, num_envs), dtype=torch.long, device=device)
        self.opp_n = torch.zeros((2, num_envs), dtype=torch.long, device=device)
        self.pass_applied = torch.zeros((2, num_envs), dtype=torch.long, device=device)
        self._tables: List[torch.Tensor] = []
        self._kept_rows: List[torch.Tensor] = []
        self.n_plays = 0
        self.carried = 0
        #: Level-1 rows run this rollout (padding included) and point rows, for the cost report.
        self.rows_run = 0
        self.points_seen = 0

    # ------------------------------------------------------------------ the rollout

    def begin_rollout(self, net: LadderNet) -> None:
        self._tables, self._kept_rows, self.n_plays = [], [], 0
        self.rows_run = self.points_seen = 0
        self.play.fill_(-1)
        s, e = torch.nonzero(self.valid, as_tuple=True)
        #: Plays re-filed at the head of this rollout's table (opened in an earlier rollout).
        self.carried = int(s.numel())
        if s.numel():
            obs = self.l1_obs[s, e]
            kept = self._level1(net, obs)
            self.kept[s, e] = kept
            self._file(s, e, obs, kept)

    def _file(self, s: torch.Tensor, e: torch.Tensor, obs: torch.Tensor, kept: torch.Tensor) -> None:
        n = int(s.numel())
        self.play[s, e] = torch.arange(self.n_plays, self.n_plays + n, device=self.device)
        self._tables.append(obs)
        self._kept_rows.append(kept)
        self.n_plays += n

    def _level1(self, net: LadderNet, obs: torch.Tensor) -> torch.Tensor:
        n = int(obs.shape[0])
        size = max(POINT_BUCKET, -(-n // POINT_BUCKET) * POINT_BUCKET)
        if size > n:
            obs = torch.cat([obs, obs[:1].expand(size - n, -1)])
        self.rows_run += size
        with torch.no_grad():
            return level1_kept(net, obs)[:n].float()

    def _envs(self, envs: Optional[torch.Tensor]) -> torch.Tensor:
        return torch.arange(self.num_envs, device=self.device) if envs is None else envs.to(self.device).long()

    def points(self, obs: torch.Tensor, masks: torch.Tensor, players: torch.Tensor,
               envs: Optional[torch.Tensor] = None) -> torch.Tensor:
        """(B,) bool: whether each row's decision (row i of env envs[i]; every env in order by default) is its
        decider's level-1 point."""
        s = side_index(players)
        e = self._envs(envs)
        valid, refreshed = self.valid[s, e], self.refreshed[s, e]
        has_decider = players != 0
        return has_decider & (card_choice_rows(obs, masks)
                              | (setup_rows(obs) & ~valid)
                              | (headline_revealed_rows(obs) & valid & ~refreshed))

    def note_applied(self, envs: torch.Tensor, players: torch.Tensor) -> None:
        """These decisions (env envs[i] decided by players[i]) have been applied: one more of its own for the decider,
        one more of the opponent's for the other side."""
        e = envs.to(self.device).long()
        dec = players.to(self.device) != 0
        e, s = e[dec], side_index(players.to(self.device)[dec])
        self.own_n.index_put_((s, e), torch.ones_like(e), accumulate=True)
        self.opp_n.index_put_((1 - s, e), torch.ones_like(e), accumulate=True)

    def age_of(self, envs: np.ndarray, sides: np.ndarray, applied: torch.Tensor) -> torch.Tensor:
        """The kept output's age for rows captured now (afterstate and pre-deal moments) -- sides as +1 US / -1 USSR,
        `applied` each env's applied-step count now (one per env of the runner); zeros for a side keeping nothing."""
        e = torch.from_numpy(np.asarray(envs, dtype=np.int64)).to(self.device)
        s = torch.from_numpy((np.asarray(sides) != 1).astype(np.int64)).to(self.device)
        since = applied.to(self.device).long().index_select(0, e) - self.pass_applied[s, e]
        age = kept_age(self.own_n[s, e], self.opp_n[s, e], since)
        return torch.where(self.valid[s, e].unsqueeze(1), age, torch.zeros_like(age))

    def advance(self, net: LadderNet, obs: torch.Tensor, masks: torch.Tensor, players: torch.Tensor,
                applied: torch.Tensor, commit: bool = True, envs: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(level 2's input -- the observation, the decider's kept output and its age --, each row's play, its age) for
        one step of every env (or of the envs `envs`, one row each), whose decisions are then noted as applied.
        `applied` is each row's env's applied-step count at this decision (one a row).
        `commit=False` computes the point rows' output without filing it or noting anything (the bootstrap value at a
        rollout's last observation, which the next rollout files)."""
        e = self._envs(envs)
        pts = self.points(obs, masks, players, e)
        s = side_index(players)
        kept = self.kept[s, e]
        idx = torch.nonzero(pts).squeeze(1)
        if idx.numel():
            new = self._level1(net, obs.index_select(0, idx))
            kept = kept.index_copy(0, idx, new)
            if commit:
                self.points_seen += int(idx.numel())
                si, ei = s.index_select(0, idx), e.index_select(0, idx)
                self.kept[si, ei] = new
                self.valid[si, ei] = True
                self.l1_obs[si, ei] = obs.index_select(0, idx)
                hl = headline_choice_point(obs.index_select(0, idx))
                rv = headline_revealed_rows(obs.index_select(0, idx))
                # A headline choice opens the turn's re-encode; the re-encode closes it.
                self.refreshed[si, ei] = torch.where(hl, torch.zeros_like(hl), self.refreshed[si, ei] | rv)
                self._file(si, ei, obs.index_select(0, idx), new)
        plays = self.play[s, e] if commit else self.play[s, e].clone()
        if not commit and idx.numel():
            plays.index_fill_(0, idx, -1)
        has = (self.valid[s, e] | pts) & (players != 0)
        kept = torch.where(has.unsqueeze(1), kept, torch.zeros_like(kept))
        applied = applied.to(self.device).long()
        if commit and idx.numel():
            si, ei = s.index_select(0, idx), e.index_select(0, idx)
            self.own_n[si, ei] = 0
            self.opp_n[si, ei] = 0
            self.pass_applied[si, ei] = applied.index_select(0, idx)
        age = kept_age(self.own_n[s, e], self.opp_n[s, e], applied - self.pass_applied[s, e])
        age = torch.where((has & ~pts).unsqueeze(1), age, torch.zeros_like(age))     # zero at a point
        if commit:
            self.note_applied(e, players)
        plays = torch.where(has, plays, torch.full_like(plays, -1))
        return torch.cat([obs, kept, age], dim=1), plays, age

    def plays_of(self, envs: np.ndarray, sides: np.ndarray) -> torch.Tensor:
        """The current play of each (env, side) -- sides as +1 US / -1 USSR -- for rows captured now (afterstate and
        pre-deal moments)."""
        e = torch.from_numpy(np.asarray(envs, dtype=np.int64)).to(self.device)
        s = torch.from_numpy((np.asarray(sides) != 1).astype(np.int64)).to(self.device)
        return self.play[s, e]

    def reset(self, envs: np.ndarray) -> None:
        if not len(envs):
            return
        e = torch.from_numpy(np.asarray(envs, dtype=np.int64)).to(self.device)
        self.kept[:, e] = 0.0
        self.valid[:, e] = False
        self.refreshed[:, e] = False
        self.play[:, e] = -1
        self.own_n[:, e] = 0
        self.opp_n[:, e] = 0
        self.pass_applied[:, e] = 0

    def table(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """(each play's level-1 observation, its rollout-time kept output), in play order."""
        if not self._tables:
            return (torch.zeros((0, self.obs_dim), device=self.device),
                    torch.zeros((0, self.kept_width), device=self.device))
        return torch.cat(self._tables), torch.cat(self._kept_rows)


def with_kept(tagged: torch.Tensor, kept_table: torch.Tensor) -> torch.Tensor:
    """Tagged rows as level 2's input, each row's kept output read from `kept_table` by its play (zeros for none), its
    stored age after it."""
    obs, plays, age = untag(tagged)
    has = plays >= 0
    kept = kept_table.index_select(0, plays.clamp(min=0))
    kept = torch.where(has.unsqueeze(1), kept, torch.zeros_like(kept))
    return torch.cat([obs, kept.to(obs.dtype), age], dim=1)


def kept_for_plays(net: LadderNet, table: torch.Tensor, plays: torch.Tensor, chunk: int = 0) -> torch.Tensor:
    """Level 1 of `net` on the distinct plays among `plays` (every one >= 0), gathered back per entry: one pass a play.
    With gradient when enabled; its gradient is then the sum over the entries sharing a play."""
    uniq, inv = torch.unique(plays, return_inverse=True)
    out = level1_kept(net, table.index_select(0, uniq))
    return out.index_select(0, inv)


def rows_with_kept(net: LadderNet, tagged: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Tagged rows as level 2's input with `net`'s own level 1 recomputed once a play (zeros for rows with none), their
    stored age after it."""
    obs, plays, age = untag(tagged)
    has = plays >= 0
    kept = torch.zeros((obs.shape[0], int(net.level1.kept_width)) if net.level1 is not None else (0, 0),
                       device=obs.device)
    idx = torch.nonzero(has).squeeze(1)
    if idx.numel():
        kept = kept.index_copy(0, idx, kept_for_plays(net, table, plays.index_select(0, idx)).to(kept.dtype))
    return torch.cat([obs, kept.to(obs.dtype), age], dim=1)


@dataclass
class PlayPartition:
    """One epoch's minibatches as sets of whole plays: the plays shuffled (`perm`), each play's rank in it, and the rank
    boundaries cutting the decision rows into minibatches of about `batch_size` rows. The afterstate and pre-deal rows
    go to the minibatch of their play (`chunks_of`); rows with no play to a random minibatch."""
    perm: torch.Tensor
    rank: torch.Tensor
    bounds: torch.Tensor

    @property
    def n(self) -> int:
        return int(self.bounds.numel()) - 1

    def plays(self, j: int) -> torch.Tensor:
        return self.perm[int(self.bounds[j]):int(self.bounds[j + 1])]

    def chunks_of(self, plays: torch.Tensor, gen: Optional[torch.Generator] = None) -> List[torch.Tensor]:
        """Row indices of `plays` (one entry a row, -1 for none) per minibatch, each shuffled."""
        if not plays.numel():
            return [plays.new_zeros(0) for _ in range(self.n)]
        has = plays >= 0
        r = torch.where(has, self.rank.index_select(0, plays.clamp(min=0)), torch.zeros_like(plays))
        mb = torch.searchsorted(self.bounds[1:-1].contiguous(), r, right=True)
        free = torch.randint(0, self.n, (int(plays.numel()),), device=plays.device, generator=gen)
        mb = torch.where(has, mb, free)
        order = torch.randperm(int(plays.numel()), device=plays.device, generator=gen)
        mb_o = mb.index_select(0, order)
        return [order[mb_o == j] for j in range(self.n)]

    def group_bounds(self, j: int, rows: torch.Tensor, plays: torch.Tensor, groups: int) -> List[int]:
        """Minibatch `j`'s plays cut into at most `groups` runs of near-equal length (--level1-groups), as ranks: run g
        holds the plays ranked [b[g], b[g + 1]). `rows` are its decision rows, `plays` every row's play. Fewer runs where
        one would hold no decision row (a loss over no rows has no maximum to log)."""
        lo, hi = int(self.bounds[j]), int(self.bounds[j + 1])
        for g in range(min(int(groups), max(1, hi - lo)), 1, -1):
            b = [lo + (hi - lo) * i // g for i in range(g + 1)]
            if all(int(r.numel()) for r in self.group_rows(b, rows, plays)):
                return b
        return [lo, hi]

    def group_rows(self, b: List[int], rows: torch.Tensor, plays: torch.Tensor) -> List[torch.Tensor]:
        """`rows` (indices into `plays`) split by the run (`group_bounds`) their play is in, order kept; rows with no play
        dealt round the runs in turn."""
        g = len(b) - 1
        if g == 1:
            return [rows]
        p = plays.index_select(0, rows)
        cuts = torch.tensor(b[1:-1], device=p.device, dtype=self.rank.dtype)
        run = torch.searchsorted(cuts, self.rank.index_select(0, p.clamp(min=0)), right=True)
        run = torch.where(p >= 0, run, torch.arange(int(p.numel()), device=p.device) % g)
        return [rows[run == i] for i in range(g)]


def partition_plays(row_plays: torch.Tensor, n_plays: int, batch_size: int,
                    gen: Optional[torch.Generator] = None) -> PlayPartition:
    """Shuffle the plays and cut them into minibatches whose decision rows (`row_plays`, -1 for a row without a play)
    add up to about `batch_size` each, as many as a row-shuffled epoch would have."""
    dev = row_plays.device
    n_rows = int(row_plays.numel())
    n_mb = max(1, -(-n_rows // int(batch_size)))
    perm = torch.randperm(max(n_plays, 0), device=dev, generator=gen)
    rank = torch.empty_like(perm)
    rank[perm] = torch.arange(n_plays, device=dev)
    has = row_plays >= 0
    per_rank = torch.bincount(rank.index_select(0, row_plays[has]), minlength=n_plays) if n_plays else \
        torch.zeros(0, dtype=torch.long, device=dev)
    cum = torch.cumsum(per_rank, 0)
    total = int(cum[-1]) if n_plays else 0
    targets = torch.tensor([total * (j + 1) // n_mb for j in range(n_mb - 1)], device=dev, dtype=cum.dtype)
    cuts = torch.searchsorted(cum, targets, right=True) if n_plays else targets
    bounds = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), cuts.long() + 0,
                        torch.full((1,), n_plays, dtype=torch.long, device=dev)])
    bounds = torch.cummax(bounds, 0).values
    return PlayPartition(perm, rank, bounds)


def point_reference(state: "ts.GameState", kept_valid: bool, refreshed: bool) -> bool:
    """The level-1 point rule on a game state (the tests' reference for `KeptState.points`): a SELECT_CARD with no open
    play in HEADLINE or ACTION_ROUND, a SETUP decision of a side keeping nothing, or a HEADLINE decision at stage 1 or
    2 of a side not yet re-encoded this headline."""
    ctx = state.ctx()
    if ctx.decision_player == ts.Player.NONE:
        return False
    ph = state.current_phase
    if ctx.decision_type == ts.DecisionType.SELECT_CARD and state.open_play_owner == ts.Player.NONE and \
            (ph == ts.Phase.ACTION_ROUND or (ph == ts.Phase.HEADLINE and state.headline_stage == 0)):
        return True
    if ph == ts.Phase.SETUP and not kept_valid:
        return True
    return bool(ph == ts.Phase.HEADLINE and state.headline_stage in (1, 2) and kept_valid and not refreshed)


class TwoLevelRows(torch.nn.Module):
    """A P67 network over self-contained rows -- the observation, its play's level-1 observation, 1.0 where there is
    one (0.0: nothing kept), and the age -- level 1 run on each row's own level-1 observation: what the update computes
    once a play, row by row (the fixed entropy probe; the tests' reference)."""

    def __init__(self, net: LadderNet) -> None:
        super().__init__()
        self.net = net

    def forward(self, rows: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, ...]:
        w = (rows.shape[1] - 1 - AGE_WIDTH) // 2
        obs, l1, has, age = rows[:, :w], rows[:, w:2 * w], rows[:, 2 * w] > 0.5, rows[:, 2 * w + 1:]
        kept = level1_kept(self.net, l1)
        kept = torch.where(has.unsqueeze(1), kept, torch.zeros_like(kept))
        return self.net(torch.cat([obs, kept.to(obs.dtype), age], dim=1), mask)


def self_contained(obs: torch.Tensor, plays: torch.Tensor, age: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """Rows for `TwoLevelRows`: each observation, its play's level-1 observation (zeros for none), the flag, the age."""
    has = plays >= 0
    l1 = table.index_select(0, plays.clamp(min=0)) if table.shape[0] else torch.zeros_like(obs)
    l1 = torch.where(has.unsqueeze(1), l1, torch.zeros_like(l1))
    return torch.cat([obs, l1, has.to(obs.dtype).unsqueeze(1), age.to(obs.dtype)], dim=1)


#: What a two-level trainer is checked at besides the base recipe's options (ai/training/overlap.SAFE: E9-A48-R219-S45's
#: values): the trainer's level-1 bookkeeping is built for these and nothing else yet -- the update grouped by play over
#: the buffer's own rows, the rollout without an overlapped update.
TWO_LEVEL_SAFE = {"overlap_rollout": False, "search_ce_coef": 0.0, "priority_alpha": 0.0}


def two_level_blockers(trainer: object) -> List[str]:
    """Why `trainer` cannot train a P67 network ([] if it can): every overlap.SAFE option (the base recipe's) and
    TWO_LEVEL_SAFE off its checked value. Any other configuration is refused, not run on the plain path's assumptions."""
    out: List[str] = []
    for name, safe in {**OVERLAP_SAFE, **TWO_LEVEL_SAFE}.items():
        v = getattr(trainer, name, safe)
        ok = (not v) if name == "phase_lock_path" else (v is None) if safe is None else \
            (isinstance(v, (bool, int, float)) and v == safe)
        if not ok:
            out.append(f"{name}={v!r}")
    if int(getattr(trainer, "level1_groups", 1)) > 1:
        # Loss terms with no form over part of a step's rows (nash_pg.StepDen).
        out.extend(f"{name}={getattr(trainer, name)!r} with --level1-groups" for name in ("logit_gap_coef", "defcon_coef")
                   if getattr(trainer, name, 0.0))
    return out


class KeptPlayer:
    """Raw play of a P67 network outside the trainer (tournaments, the trainer's evaluations): a KeptState over a
    runner's envs, reset when an env's game starts again -- a SETUP decision of a side that had left setup -- since a
    match runner may reuse its envs. Holds no play table.

    The age's first number is counted as the network was trained (`age_count_of`; refused where that is not known):
    AGE_DECISIONS by the decisions this player sees, its own and `note_others`' (so every decision of the env must reach
    it), AGE_APPLIED by the runner's counter."""

    def __init__(self, net: LadderNet, num_envs: int, obs_dim: int, device: torch.device) -> None:
        count = age_count_of(net)
        if count is None:
            raise ValueError(f"a network with level 1 is played under the age count it was trained on, and this one's is not "
                             f"recorded: its run's metadata.json must say {AGE_COUNT_KEY}, one of {AGE_COUNTS} "
                             f"(ai/training/two_level.py)")
        self.net, self.age_count = net, count
        #: Decisions seen per env since this player was made (AGE_DECISIONS).
        self.decisions = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.state = KeptState(num_envs, obs_dim, int(net.level1.kept_width) if net.level1 is not None else 0, device)
        self.left_setup = torch.zeros((2, num_envs), dtype=torch.bool, device=device)

    def inputs(self, obs: torch.Tensor, masks: torch.Tensor, players: torch.Tensor, envs: torch.Tensor,
               runner: "ts.VectorizedBatchRunner") -> torch.Tensor:
        """Level 2's input for these rows (env envs[i] of `runner` deciding row i), level 1 run on the point rows."""
        e = envs.to(self.state.device).long()
        steps = (self.decisions if self.age_count == AGE_DECISIONS else applied_steps(runner, self.state.device))[e]
        s = side_index(players)
        setup = setup_rows(obs)
        restart = setup & self.left_setup[s, e]
        if bool(restart.any()):
            ee = e[restart].cpu().numpy()
            self.state.reset(ee)
            self.left_setup[:, torch.from_numpy(ee).to(self.state.device)] = False
        self.left_setup[s, e] = self.left_setup[s, e] | ~setup
        out, _, _ = self.state.advance(self.net, obs, masks, players, steps, envs=e)
        self.decisions[e] += 1
        self.state._tables, self.state._kept_rows, self.state.n_plays = [], [], 0   # raw play keeps no table
        return out

    def note_others(self, envs: torch.Tensor, players: torch.Tensor) -> None:
        """Decisions of these envs made by another agent this step (a match's other seat): applied, for the age."""
        if envs.numel():
            self.state.note_applied(envs, players)
            self.decisions[envs.to(self.state.device).long()] += 1

    def reset(self, envs: np.ndarray) -> None:
        """These envs' games ended (a caller that sees it says so; otherwise `inputs` notices the next one's setup)."""
        if len(envs):
            self.state.reset(envs)
            self.left_setup[:, torch.from_numpy(np.asarray(envs, dtype=np.int64)).to(self.state.device)] = False


class KeptOpponent:
    """A frozen P67 network as the rollout's opponent (--opponent-checkpoints): it plays its rows as it does in a match
    (KeptPlayer: level 1 at its points, its kept output and age read by level 2), every other decision of the step
    noted for its age. The learner's pass over the batch never reads it. One fixed member only
    (`kept_opponent_blockers`): a member seated in the middle of a game would hold no kept output for it.

    `graphs`: level 2 is replayed from CUDA graphs of its own width at the rows' bucket (GraphCache.run_rows), after
    the learner's on the same stream; level 1 runs eagerly on its point rows, as the learner's does."""

    def __init__(self, net: LadderNet, num_envs: int, obs_dim: int, action_dim: int, device: torch.device,
                 graphs: bool) -> None:
        self.net, self.device = net, device
        self.player = KeptPlayer(net, num_envs, obs_dim, device)
        self.graphs: Optional[GraphCache] = GraphCache(num_envs, obs_dim + level1_columns(net), action_dim, device) \
            if graphs else None

    def begin_rollout(self) -> None:
        if self.graphs is not None:
            self.graphs.begin_rollout()

    def fill(self, logits: torch.Tensor, obs: torch.Tensor, masks: torch.Tensor, players: np.ndarray,
             learner_rows: np.ndarray, runner: "ts.VectorizedBatchRunner") -> torch.Tensor:
        """The step's logits with the opponent's rows (`~learner_rows`) its own. Called once every step, whoever moves:
        the learner's decisions count in the age."""
        learner = np.asarray(learner_rows, dtype=bool)
        players_t = torch.from_numpy(np.asarray(players).astype(np.int64)).to(self.device)
        others = torch.from_numpy(np.flatnonzero(learner)).to(self.device)
        self.player.note_others(others, players_t.index_select(0, others))
        rows = np.flatnonzero(~learner)
        if not rows.size:
            return logits
        idx = torch.from_numpy(rows).to(self.device)
        with torch.no_grad():
            m = masks.index_select(0, idx)
            x = self.player.inputs(obs.index_select(0, idx), m, players_t.index_select(0, idx), idx, runner)
            out = self.net(x, m)[0] if self.graphs is None else self.graphs.run_rows(self.net, x, m)
        return logits.float().index_copy(0, idx, out.float())


def kept_opponent_blockers(trainer: object) -> List[str]:
    """Why `trainer`'s pool cannot seat its P67 member ([] if it can)."""
    pool = getattr(trainer, "opponent_pool", None)
    out: List[str] = []
    if len(getattr(pool, "nets", [])) != 1:
        out.append("it must be the pool's only member (a member seated in mid-game holds no kept output)")
    out.extend(f"{name} starts games in the middle" for name in ("restart_pool", "seeder")
               if getattr(trainer, name, None) is not None)
    if any(age_count_of(n) == AGE_APPLIED for n in getattr(pool, "nets", [])) and \
            float(getattr(trainer, "afterstate_value_coef", 0.0)) > 0.0:
        out.append("its age counts forced steps and dice, which this trainer's runner does not count (the afterstate "
                   "capture applies them)")
    return out


def applied_steps(runner: "ts.VectorizedBatchRunner", device: torch.device) -> torch.Tensor:
    """The runner's applied-step count per env (VectorizedBatchRunner.get_applied_steps), as int64 on `device`."""
    return torch.from_numpy(np.asarray(runner.get_applied_steps()).astype(np.int64)).to(device)
