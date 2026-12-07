"""Rules imposed on a player as a restriction of its legal mask (P58, owner 2026-11-29): training under a rule.

**repair** (the placement rule). At a decision of the player's own action round where it places influence with Ops
(``DecisionContext::is_ops_influence_play``: a POINT_NODE of an Ops influence play -- not a coup or realignment target,
not setup, not an event's placement), if some battleground it controlled at the start of the opponent's last action
round is now contested (neither side controls it) and the points it has left (``ctx.remaining_steps``, at most 3; one
Op a point, since nobody controls it) can control it again by placing there, the legal mask is restricted to those
battlegrounds of the lowest cost. The policy chooses among them. Nothing else is forced.

**repair_strong** adds the probe's stronger form ("patch 12"): at the player's play-mode choice of its action round
(SELECT_PLAY_MODE / SELECT_OP_MODE) Ops for influence is the only legal mode when the card's Ops cover such a repair,
and at its action round's card choice only cards whose Ops cover the cheapest repair are legal (when it holds one). A
card's Ops are ``Operations::get_effective_ops`` for the player (Containment, Brezhnev Doctrine, Red Scare/Purge; no
Asia bonus); a scoring card (0 printed Ops) never covers but stays playable (restricting it away lost the US 12.6% of
its games on a held scoring card in the probe). Unlike the probe, which read ``ctx.pending_ops_value`` --
0 at SELECT_PLAY_MODE, so its mode forcing fired only at a deferred SELECT_OP_MODE -- and printed Ops.

A restriction, not an override: whoever applies it hands the player the restricted mask, so the sampled move, the stored
log-probability, the stored mask and the update all see the restricted distribution (``nash_pg.collect_rollouts``
replaces the env's mask before anything reads it; ``batch_tournament`` passes the restricted mask to the agent).

**What "the start of the opponent's last action round" is.** A play is identified as the reference probe identifies it
(plans session, ``repair_rule_probe.py`` patch 3): (turn, 100 + action round, phasing side) in the action-round and
interrupt phases, (turn, phase, 0) elsewhere. When an env's play changes, the board at the start of the play just ended
becomes the "previous" board and the current board starts the new play; a play starts at the first decision presented
in it. At a decision of side X the battlegrounds it "had" are those X controlled on the previous board, when the
previous play was the opponent's action round, and none otherwise (the first action round after the headline). The
tracker reads every env's play and battleground control from the runner's cached observations at every step (the
decider's perspective: global slots 6-9 turn / action round / phasing / phase, board slots 5 / 6 control), and the
exact position (``runner.get_state``) only for the rows a candidate repair survives the observation's prefilter.
Control is the engine's: ``mine - theirs >= stability and mine >= stability``.

**Against the probe** (R185's 19,920-20,000M SWA, greedy self-play, 2,000 deals, the rule on one seat): every
placement the probe restricted is restricted to the same set; the rule also covers the Ops placements that follow an
opponent's card played event-first when the engine asks no Ops-mode question (2.5% of the US's restricted rows, none of
the USSR's), which the probe's "placing" flag -- set only at a mode decision answered with influence -- missed.

Engine and numpy only, so the trainer and the tournament import it without each other's dependencies.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import numpy.typing as npt
import ts_engine as ts

#: The named rules (``--learner-rule``, the tournament's ``rule:<name>:`` prefix).
RULES: Tuple[str, ...] = ("repair", "repair_strong")

_INFO = [ts.MapData.get_country_info(c) for c in range(84)]
#: The battlegrounds and every country's stability, from the map data.
BATTLEGROUNDS: npt.NDArray[np.int64] = np.array([c for c in range(84) if bool(_INFO[c]["battleground"])],
                                                dtype=np.int64)
STABILITY: npt.NDArray[np.int64] = np.array([int(i["stability"]) for i in _INFO], dtype=np.int64)
#: Printed Ops of each card id (index 0 unused).
CARD_OPS: npt.NDArray[np.int64] = np.array([0] + [int(ts.CardData.get_card_info(c)["ops"]) for c in range(1, 111)],
                                           dtype=np.int64)
MAX_REPAIR = 3

# Flat action slots (bindings/action_encoder.py).
CARD_OFFSET = ts.FLAT_CARD
NODE_OFFSET = ts.FLAT_NODE
INFLUENCE_SLOT = ts.FLAT_RESOLUTION + int(ts.Resolution.OPS_INFLUENCE)          # OPS_INFLUENCE: the same slot at SELECT_PLAY_MODE and SELECT_OP_MODE

# The observation's base layout (v2.3, engine/src/observation.cpp).
_BOARD_WIDTH = ts.OBS_BOARD_FEATURES
_GLOBAL = ts.OBS_GLOBAL_OFFSET
_G_TURN, _G_AR, _G_PHASING, _G_PHASE = _GLOBAL + 6, _GLOBAL + 7, _GLOBAL + 8, _GLOBAL + 9
_G_DECISION_TYPE = _GLOBAL + ts.OBS_GLOBAL_CONTEXT      # ctx_slots::DECISION_TYPE, one-hot by DecisionType value
_SLOT_MY_CONTROL, _SLOT_OPP_CONTROL = 5, 6
_AR_PHASES = (int(ts.Phase.ACTION_ROUND), int(ts.Phase.INTERRUPT))
_DT_CARD = int(ts.DecisionType.SELECT_CARD)
_DT_MODES = (int(ts.DecisionType.SELECT_PLAY_MODE), int(ts.DecisionType.SELECT_OP_MODE))
_DT_POINT = int(ts.DecisionType.POINT_NODE)
_INFLUENCE = int(ts.OpMode.INFLUENCE)


def board_of(state: "ts.GameState") -> npt.NDArray[np.int64]:
    """(84, 2) influence: US, USSR."""
    b = np.zeros((84, 2), dtype=np.int64)
    for c in range(84):
        cs = state.get_country(c)
        b[c, 0], b[c, 1] = int(cs.us_influence), int(cs.ussr_influence)
    return b


def controls(board: npt.NDArray[np.int64], side: int) -> npt.NDArray[np.bool_]:
    """Per country, whether `side` (+1 US / -1 USSR) controls it on `board` (the engine's rule)."""
    mine, theirs = (board[:, 0], board[:, 1]) if side == 1 else (board[:, 1], board[:, 0])
    return (mine - theirs >= STABILITY) & (mine >= STABILITY)


def repair_targets(state: "ts.GameState", side: int, had: npt.NDArray[np.bool_], budget: int,
                   board: Optional[npt.NDArray[np.int64]] = None) -> List[Tuple[int, int]]:
    """(cost, country) for every battleground in `had` (bool over the 84 countries) that nobody controls now and that
    `side` can control again with at most min(budget, 3) points placed there (one Op a point: nobody controls it)."""
    b = board_of(state) if board is None else board
    mine, theirs = (b[:, 0], b[:, 1]) if side == 1 else (b[:, 1], b[:, 0])
    out: List[Tuple[int, int]] = []
    contested = ~controls(b, side) & ~controls(b, -side)
    for c in BATTLEGROUNDS[(had[BATTLEGROUNDS]) & contested[BATTLEGROUNDS]]:
        c = int(c)
        cost = int(max(STABILITY[c], theirs[c] + STABILITY[c]) - mine[c])
        if cost <= min(int(budget), MAX_REPAIR):
            out.append((cost, c))
    return out


def is_ops_influence_play(ctx: Any) -> bool:
    """``DecisionContext::is_ops_influence_play``: a point decision of an Ops influence play, no event resolving."""
    return (int(ctx.decision_type) == _DT_POINT and int(ctx.op_mode) == _INFLUENCE and int(ctx.pending_op_card) != 0
            and int(ctx.resolving_card) == 0)


def restricted_mask(state: "ts.GameState", mask: npt.NDArray[Any], side: int, had: npt.NDArray[np.bool_],
                    rule: str) -> Tuple[Optional[npt.NDArray[Any]], str]:
    """The rule's mask at `state` for `side` (the decider, the phasing player of an action round), or None where the
    rule does not apply; and which part applied ("point", "mode", "card" or ""). `had`: the battlegrounds `side`
    controlled at the start of the opponent's last action round (bool over 84)."""
    if rule not in RULES:
        raise ValueError(f"unknown learner rule {rule!r}; one of {RULES}")
    ctx = state.ctx()
    dt = int(ctx.decision_type)
    if dt == _DT_POINT:
        if not is_ops_influence_play(ctx):
            return None, ""
        left = int(ctx.remaining_steps) if int(ctx.remaining_steps) > 0 else 1
        cand = [(cost, c) for cost, c in repair_targets(state, side, had, left) if mask[NODE_OFFSET + c]]
        if not cand:
            return None, ""
        best = min(cost for cost, _ in cand)
        out = np.zeros_like(mask)
        for cost, c in cand:
            if cost == best:
                out[NODE_OFFSET + c] = 1
        return out, "point"
    if rule != "repair_strong":
        return None, ""
    player = ts.Player.US if side == 1 else ts.Player.USSR
    if dt in _DT_MODES:
        # pending_ops_value is 0 until the mode is chosen; the card's Ops as this player plays them otherwise.
        ops = int(ctx.pending_ops_value) or int(ts.Operations.get_effective_ops(state, int(ctx.pending_op_card), player))
        if mask[INFLUENCE_SLOT] and repair_targets(state, side, had, ops):
            out = np.zeros_like(mask)
            out[INFLUENCE_SLOT] = 1
            return out, "mode"
        return None, ""
    if dt == _DT_CARD and int(ctx.resolving_card) == 0:
        tg = repair_targets(state, side, had, MAX_REPAIR)
        if not tg:
            return None, ""
        need = min(cost for cost, _ in tg)
        ok = [c for c in range(1, 111)
              if mask[CARD_OFFSET + c - 1] and CARD_OPS[c] > 0
              and int(ts.Operations.get_effective_ops(state, c, player)) >= need]
        if not ok:
            return None, ""
        # A scoring card stays playable: taking its slot loses games on a held scoring card (the plans session's
        # pricing of the probe's card restriction: 12.6% of the US's games).
        ok += [c for c in range(1, 111) if mask[CARD_OFFSET + c - 1] and CARD_OPS[c] == 0]
        out = np.zeros_like(mask)
        for c in ok:
            out[CARD_OFFSET + c - 1] = 1
        return out, "card"
    return None, ""


class RuleTracker:
    """The rule over a batch of envs: each env's play and the board at its start, and the restriction of the rule's
    player's masks (module docstring). One per runner; `observe` must see every step of every env."""

    def __init__(self, num_envs: int, rule: str) -> None:
        if rule not in RULES:
            raise ValueError(f"unknown learner rule {rule!r}; one of {RULES}")
        self.rule = rule
        self.num_envs = int(num_envs)
        n, b = self.num_envs, len(BATTLEGROUNDS)
        self.key = np.full((n, 3), -1, dtype=np.int64)          # -1: no play seen yet in this env's game
        self.start_ctrl = np.zeros((n, b), dtype=np.int8)        # +1 US, -1 USSR, 0 nobody, at the current play's start
        self.prev_ctrl = np.zeros((n, b), dtype=np.int8)         # at the previous play's start
        self.prev_side = np.zeros(n, dtype=np.int8)              # the previous play's phasing side (0: not an AR)
        self.counts: Dict[str, int] = {"rows": 0, "reduced": 0, "point": 0, "mode": 0, "card": 0}

    def reset(self, envs: Sequence[int] | npt.NDArray[np.int64]) -> None:
        """These envs start new games: forget their plays."""
        e = np.asarray(envs, dtype=np.int64)
        if e.size:
            self.key[e] = -1
            self.prev_side[e] = 0

    @staticmethod
    def _keys(obs: npt.NDArray[Any], deciders: npt.NDArray[Any]) -> Tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_],
                                                                        npt.NDArray[np.int8]]:
        turn = np.rint(obs[:, _G_TURN] * 10.0).astype(np.int64)
        ar = np.rint(obs[:, _G_AR] * 8.0).astype(np.int64)
        phase = np.rint(obs[:, _G_PHASE] * 6.0).astype(np.int64)
        d = np.asarray(deciders, dtype=np.int64)
        phasing = np.where(obs[:, _G_PHASING] > 0, d, -d)
        in_ar = np.isin(phase, _AR_PHASES)
        key = np.stack([turn, np.where(in_ar, 100 + ar, phase), np.where(in_ar, phasing, 0)], axis=1)
        mine = obs[:, BATTLEGROUNDS * _BOARD_WIDTH + _SLOT_MY_CONTROL] > 0.5
        theirs = obs[:, BATTLEGROUNDS * _BOARD_WIDTH + _SLOT_OPP_CONTROL] > 0.5
        ctrl = ((mine.astype(np.int8) - theirs.astype(np.int8)) * d[:, None].astype(np.int8)).astype(np.int8)
        # Whose action round it is from the decider's view: +1 when the decider is the phasing player.
        return key, in_ar & (obs[:, _G_PHASING] > 0), ctrl

    def observe(self, obs: npt.NDArray[Any], deciders: npt.NDArray[Any],
                active: Optional[npt.NDArray[np.bool_]] = None) -> Tuple[npt.NDArray[np.bool_], npt.NDArray[np.int8]]:
        """Every env's position before the step (the runner's cached observations; `deciders` +1 US / -1 USSR):
        record play changes. Returns (decider is the phasing player of an action round, battleground control)."""
        key, own_ar, ctrl = self._keys(np.asarray(obs), deciders)
        live = np.ones(self.num_envs, dtype=bool) if active is None else np.asarray(active, dtype=bool)
        live &= np.asarray(deciders) != 0
        fresh = live & (self.key[:, 0] < 0)
        moved = live & ~fresh & np.any(key != self.key, axis=1)
        self.prev_ctrl[moved] = self.start_ctrl[moved]
        self.prev_side[moved] = self.key[moved, 2].astype(np.int8)
        self.prev_side[fresh] = 0
        new = fresh | moved
        self.start_ctrl[new] = ctrl[new]
        self.key[new] = key[new]
        return own_ar, ctrl

    def had(self, env: int, side: int) -> npt.NDArray[np.bool_]:
        """The battlegrounds (bool over 84) `side` controlled at the start of the opponent's last action round in env
        `env` -- none when the previous play was not the opponent's action round."""
        out = np.zeros(84, dtype=bool)
        if int(self.prev_side[env]) == -side:
            out[BATTLEGROUNDS] = self.prev_ctrl[env] == side
        return out

    def restrict(self, obs: npt.NDArray[Any], masks: npt.NDArray[Any], deciders: npt.NDArray[Any],
                 rows: npt.NDArray[np.bool_], get_state: Callable[[int], "ts.GameState"],
                 active: Optional[npt.NDArray[np.bool_]] = None) -> Tuple[npt.NDArray[Any], npt.NDArray[np.int64]]:
        """`observe`, then the rule on the rows (bool per env) its player decides: the masks with those rows
        restricted (a copy when any is; the same array otherwise) and the restricted rows."""
        o = np.asarray(obs)
        own_ar, ctrl = self.observe(o, deciders, active)
        d = np.asarray(deciders, dtype=np.int8)
        dt = np.argmax(o[:, _G_DECISION_TYPE:_G_DECISION_TYPE + 8], axis=1)
        kinds = dt == _DT_POINT
        if self.rule == "repair_strong":
            kinds |= np.isin(dt, (_DT_CARD,) + _DT_MODES)
        # had & contested now, from the observation: the prefilter before any position is read.
        had_now = (self.prev_side == -d)[:, None] & (self.prev_ctrl == d[:, None]) & (ctrl == 0)
        cand = np.flatnonzero(np.asarray(rows, dtype=bool) & own_ar & kinds & had_now.any(axis=1))
        out = masks
        fired: List[int] = []
        for e in cand.tolist():
            side = int(d[e])
            st = get_state(e)
            m = np.asarray(masks[e])
            r, kind = restricted_mask(st, m, side, self.had(e, side), self.rule)
            if r is None:
                continue
            if out is masks:
                out = np.array(masks, copy=True)
            out[e] = r
            fired.append(e)
            self.counts["rows"] += 1
            self.counts[kind] += 1
            self.counts["reduced"] += int(np.count_nonzero(r) < np.count_nonzero(m))
        return out, np.asarray(fired, dtype=np.int64)

    def take_counts(self) -> Dict[str, int]:
        """The counts since the last call (rows restricted, of which reduced the choice, by part), then zeroed."""
        out = dict(self.counts)
        for k in self.counts:
            self.counts[k] = 0
        return out
