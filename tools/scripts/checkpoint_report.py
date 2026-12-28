#!/usr/bin/env python3
"""Per-checkpoint behaviour report: individual cards first, then what each side does with every card.

One pass of greedy self-play per checkpoint feeds every section:

1. **Star Wars** -- the card its event takes from the discard pile, split by who played Star Wars
   (`tools/scripts/star_wars_play.py`).
2. **Five Year Plan played by the USSR** -- the USSR playing the US card from its own hand so the
   US event fires (headline, or a round with the event first or the Ops first; not the space
   race): the action round, split Early War / Mid+Late War, and the USSR hand at that moment.
3. **Aldrich Ames Remix played by the US** -- the same for the US playing the USSR card.
4. **OPEC and Alliance for Progress** -- how often the owner plays the event by the VP it would
   score at that moment (0-2 / 3-4 / 5+), per card choice and per holding.
5. **Soviets Shoot Down KAL-007** -- the US's choices holding it, split by South Korea's control.
6. **Chernobyl** -- when each side plays it (headline / action round / mode), the region the US
   designates, whether the US then places its Ops influence in that region more than usual, and
   US Europe Control wins in games where Chernobyl closed Europe -- only when the US plays the
   event in more than 1% of its plays of the card; otherwise the section says so and stops.
7. **Blockade** -- the US's card choices while it controls West Germany and holds exactly one card
   that answers Blockade: how often it plays that card by where Blockade is, and the network's
   probability of playing it with Blockade moved to each place (the same positions).
8. **Every card: what each side does with it** -- the census of `tools/scripts/event_play_census.py`,
   the same logic, one count per holding: for a side's card, its owner's event / Ops / space / not
   played and the opponent's event fired / no event / space / UN Intervention / not played; for a
   neutral card, each side's and both.

With `--leak`, a searched-leak census of the same network under the same player
(`tools/search_bank.py` leak's `<out>.json`) goes first: where the player loses, in points of win
probability a game, by decision kind, and the positions that cost it the most. It is not played
here -- the census takes CI hours -- so `--games 0` writes it alone, `--load` adds it to a report
already played, and a self-play run keeps the census its records already hold. The census alone
is a searched-leak report, not a behaviour report: the leaderboard links none
(`tools/lib/leaderboard.py`), and the behaviour report of its network -- or of its player, once there
is one -- links it, on the line after its Games line. Writing into `research/log/per_checkpoint/`
rewrites the index and those links; `--index` does that alone.

    PYTHONPATH=.:build/release python tools/scripts/checkpoint_report.py \\
        --checkpoints <pt> [<pt> ...] --games 16384
    # or a leaderboard player -- a network under a search plays its own self-play games:
    PYTHONPATH=.:build/release python tools/scripts/checkpoint_report.py \\
        --players '<network>~rollout(k=4,worlds=16,horizon=4,rule=z2)'
    # the census alone, for a player too slow to play 16,384 games:
    PYTHONPATH=.:build/release python tools/scripts/checkpoint_report.py \\
        --players '<player>' --games 0 --leak <leak.md.json>

Each checkpoint gets `research/log/per_checkpoint/<run>_<step>M.md` (and the raw records in
`data/eval/per_checkpoint/`); the directory's `README.md` index is rewritten to list every report.
The records carry their identity -- the network's sha256, the engine fingerprint and the player --
and `--load` refuses records whose identity differs from the checkpoint, engine and player at hand
(or that carry none, from before 2026-10-28); a stem holding another network's records is never
overwritten.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import os
import re
import multiprocessing
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import ts_engine as ts

from bindings.action_encoder import ActionEncoder
from bindings.ts_env import TsVectorizedEnv, check_obs_width, model_obs_features
from tools.lib.action_view import checkpoint_merged_influence
from tools.lib.data_root import data_path, data_root
from tools.lib.engine_fingerprint import fingerprint, require_fresh
from tools.lib.leaderboard import REPORT_DIR, load as load_leaderboard, player_spec
from tools.lib.own_card_choices import OwnCardChoices, holding_outcomes as _holding_outcomes, pct as _pct
from tools.lib.player_agent import NeuralAgent, load_agent
from tools.lib.player_spec import Policy, kind_of, load_spec
from tools.scripts.event_play_census import (EVENT, HOLDINGS_VERSION, SCORING, Holding, HoldingTracker,
                                             dump_holding, load_holding, table as census_table)
from tools.scripts.star_wars_play import _tag_retrievals, retrieval_table

US, USSR = int(ts.Player.US), int(ts.Player.USSR)
SPACE = ActionEncoder.PLAY_MODE_OFFSET + 1
NODE = ActionEncoder.NODE_OFFSET
#: The repository root, from this file, so the rules load from any working directory.
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _rules(name: str) -> Any:
    with open(os.path.join(_ROOT, "rules", name), encoding="utf-8") as f:
        return json.load(f)


CARDS = {int(c["id"]): c for c in _rules("cards.json")}
ID = {c["name"]: i for i, c in CARDS.items()}
STAR_WARS = ID["Star Wars"]
FIVE_YEAR_PLAN = ID["Five Year Plan"]
ALDRICH_AMES = ID["Aldrich Ames Remix"]
KAL_007 = ID["Soviets Shoot Down KAL-007"]
OPEC = ID["OPEC"]
ALLIANCE = ID["Alliance for Progress"]
UN_INTERVENTION = ID["UN Intervention"]
ORTEGA = ID["Ortega Elected in Nicaragua"]
WARSAW_PACT = ID["Warsaw Pact Formed"]
RED_SCARE = ID["Red Scare/Purge"]
CHERNOBYL = ID["Chernobyl"]
#: Cards strong players almost never play for the event (a Twilight Struggle player's list, 2026-12-28).
RARELY_EVENTED = [ID[n] for n in ("NATO", "Formosan Resolution", "NORAD", "Comecon", "Flower Power",
                                  "Ortega Elected in Nicaragua", "Summit", "Nuclear Test Ban")]
#: The share of events above which that section prints a card in bold.
RARELY_EVENTED_MAX = 0.05
#: The engine's `Region` order, which is also Chernobyl's designation (`primary_id`).
REGIONS = ["Europe", "Asia", "Middle East", "Africa", "Central America", "South America"]
_MAP = {c["name"]: c for c in _rules("map.json")["countries"]}
COUNTRY_REGION = {int(c["id"]): REGIONS.index(c["region"]) for c in _MAP.values()}
LATE_WAR = 8
#: The Chernobyl section analyses a checkpoint only when the US plays the event in more than this
#: share of its plays of the card.
CHERNOBYL_EVENT_MIN = 0.01
OP_INFLUENCE = int(ts.OpMode.INFLUENCE)
SOUTH_KOREA = int(_MAP["South Korea"]["id"])
CUBA = int(_MAP["Cuba"]["id"])
BLOCKADE = ID["Blockade"]
WEST_GERMANY = int(_MAP["West Germany"]["id"])
L = ts.CardLocation
#: Where the Blockade section moves Blockade to, by the names the US can tell apart: "unknown" is the
#: draw deck, which the US sees exactly as an unseen card in the USSR's hand.
BLOCKADE_PLACES: Dict[str, Any] = {"unknown": L.DRAW_DECK, "discard": L.DISCARD_PILE,
                                   "removed": L.REMOVED_FROM_GAME, "ussr_known": L.HAND_USSR_KNOWN}
BLOCKADE_PLACE_NAMES = {"unknown": "draw deck, or the USSR's hand unseen", "discard": "discard pile",
                        "removed": "removed from the game", "ussr_known": "the USSR's hand, known to the US",
                        "other": "elsewhere"}
#: The engine's lists (`trigger_opec`, `trigger_alliance_for_progress`): 1 VP per country controlled.
OPEC_COUNTRIES = [int(_MAP[n]["id"]) for n in
                  ("Egypt", "Iran", "Libya", "Saudi Arabia", "Iraq", "Gulf States", "Venezuela")]
ALLIANCE_COUNTRIES = [int(c["id"]) for c in _MAP.values()
                      if c["battleground"] and c["region"] in ("Central America", "South America")]
DATA_DIR = data_path("eval", "per_checkpoint")


def _side(card: int) -> str:
    return str(CARDS[card].get("side", "neutral")).lower()


def _hand(st: ts.GameState, player: Any) -> List[int]:
    return [c for c in range(1, 111) if ts.in_hand_of(st.get_card_location(c), player)]


def _mode(a: int) -> str:
    return "event first" if a == EVENT else "space race" if a == SPACE else "Ops first"


def _us_ops(st: ts.GameState, card: int) -> int:
    """A card's Ops for the US outside Asia, as the engine's `combine_ops` counts them: Containment +1
    to at most 4 (or the printed value), Red Scare/Purge -1, never below 1. It is the value Blockade
    asks about (`trigger_blockade` uses `get_effective_ops`, which the bindings do not export)."""
    base = int(CARDS[card]["ops"])
    if base == 0:
        return 0
    up = st.has_flag(ts.EffectBits.CONTAINMENT_ACTIVE)
    ops = base + int(up) - int(st.has_flag(ts.EffectBits.PURGE_US_ACTIVE))
    if up:
        ops = min(ops, max(4, base))
    return max(ops, 1)


def _blockade_place(loc: Any) -> str:
    """Where Blockade is, as the US sees it."""
    if loc in (L.DRAW_DECK, L.HAND_USSR_UNKNOWN):
        return "unknown"
    for name, place in BLOCKADE_PLACES.items():
        if loc == place:
            return name
    return "other"


def _with_blockade(st: ts.GameState, loc: Any) -> Optional[ts.GameState]:
    """`st` with Blockade at `loc`. A move into or out of the USSR's hand swaps an unseen card the
    other way between that hand and the draw deck, so the USSR hand size the US sees stays the same;
    None when there is no such card."""
    s = st.clone()
    was_in = s.get_card_location(BLOCKADE) in (L.HAND_USSR_UNKNOWN, L.HAND_USSR_KNOWN)
    now_in = loc in (L.HAND_USSR_UNKNOWN, L.HAND_USSR_KNOWN)
    if was_in != now_in:
        src, dst = (L.DRAW_DECK, L.HAND_USSR_UNKNOWN) if was_in else (L.HAND_USSR_UNKNOWN, L.DRAW_DECK)
        pool = [c for c in range(1, 111) if c != BLOCKADE and s.get_card_location(c) == src]
        if not pool:
            return None
        s.set_card_location(pool[0], dst)
    s.set_card_location(BLOCKADE, loc)
    return s


# --------------------------------------------------------------------------------------------
# Observers. Each sees every live env at every step, before the step is taken, with the action
# about to be played; game ids are global across batches.
# --------------------------------------------------------------------------------------------

class Census:
    """The event census: `event_play_census.HoldingTracker`, one per game, so the counting is the
    census tool's own -- each holding's legality and how it ended (headline, event, Ops, space race
    or kept)."""

    def __init__(self) -> None:
        self.holdings: List[Holding] = []
        self.trackers: Dict[int, HoldingTracker] = {}

    def see(self, g: int, st: ts.GameState, a: int) -> None:
        self.trackers.setdefault(g, HoldingTracker()).observe(st, a)

    def done(self, g: int) -> None:
        t = self.trackers.pop(g, None)
        if t is not None:
            self.holdings += t.holdings


class StarWars:
    """`star_wars_play.play`'s plays and retrievals."""

    def __init__(self) -> None:
        self.plays: List[Dict[str, Any]] = []
        self.retrievals: List[Dict[str, Any]] = []
        self.pending: Dict[int, Dict[str, Any]] = {}

    def see(self, g: int, st: ts.GameState, a: int, mask: np.ndarray) -> None:
        ctx = st.ctx()
        sel = self.pending.get(g)
        if sel is not None and not (ctx.decision_type == ts.DecisionType.SELECT_PLAY_MODE
                                    and int(ctx.pending_op_card) == STAR_WARS):
            del self.pending[g]                      # selected at a choice that was not a play
            sel = None
        if (int(ctx.resolving_card) == STAR_WARS and ctx.decision_player == ts.Player.US
                and ctx.decision_type == ts.DecisionType.SELECT_CARD):
            headline = st.current_phase == ts.Phase.HEADLINE
            by_us = (int(st.headline_us_card) == STAR_WARS if headline else st.phasing_player == ts.Player.US)
            self.retrievals.append({
                "game": g, "turn": int(st.turn), "by": "US" if by_us else "USSR",
                "phase": "headline" if headline else "ar", "ar": 0 if headline else int(st.action_round),
                "card": int(ts.decode_flat_action(st, a).primary_id),
                "options": [int(ts.decode_flat_action(st, int(k)).primary_id)
                            for k in np.flatnonzero(mask[:ActionEncoder.PLAY_MODE_OFFSET])]})
        if int(ctx.resolving_card) != 0 or ctx.decision_player != ts.Player.US:
            return
        if (ctx.decision_type == ts.DecisionType.SELECT_CARD and a < ActionEncoder.PLAY_MODE_OFFSET
                and int(ts.decode_flat_action(st, a).primary_id) == STAR_WARS
                and ts.in_hand_of(st.get_card_location(STAR_WARS), ts.Player.US)):
            headline = st.current_phase == ts.Phase.HEADLINE
            rec = {"game": g, "turn": int(st.turn), "ahead": int(st.us_space_track) > int(st.ussr_space_track),
                   "ar": 0 if headline else int(st.action_round), "phase": "headline" if headline else "ar",
                   "space": [int(st.us_space_track), int(st.ussr_space_track)]}
            if headline:
                rec["outcome"] = "headline"
                self.plays.append(rec)
            else:
                self.pending[g] = rec
        elif ctx.decision_type == ts.DecisionType.SELECT_PLAY_MODE and sel is not None:
            sel["outcome"] = "event" if a == EVENT else "space" if a == SPACE else "ops"
            self.plays.append(sel)
            del self.pending[g]

    def done(self, g: int) -> None:
        self.pending.pop(g, None)


class OpponentCardPlay:
    """`player` playing `card` -- the opponent's card -- from its own hand: a headline, or an
    action-round play followed by the play mode. The event fires unless the mode is the space race.
    Records the turn, the action round (0 = headline) and the player's hand without the card."""

    def __init__(self, card: int, player: Any, features: Optional[Dict[str, Any]] = None) -> None:
        self.card, self.player = card, player
        #: name -> fn(state) -> int, read at the card choice and kept with the play
        self.features: Dict[str, Any] = features or {}
        self.plays: List[Dict[str, Any]] = []
        self.pending: Dict[int, Dict[str, Any]] = {}

    def see(self, g: int, st: ts.GameState, a: int) -> None:
        ctx = st.ctx()
        sel = self.pending.get(g)
        if sel is not None:
            del self.pending[g]
            if ctx.decision_type == ts.DecisionType.SELECT_PLAY_MODE and int(ctx.pending_op_card) == self.card:
                sel["mode"] = _mode(a)
                self.plays.append(sel)
            # otherwise it was selected at a choice that was not a play (a forced discard)
        if (int(ctx.resolving_card) != 0 or ctx.decision_player != self.player
                or ctx.decision_type != ts.DecisionType.SELECT_CARD or a >= ActionEncoder.PLAY_MODE_OFFSET):
            return
        if int(ts.decode_flat_action(st, a).primary_id) != self.card:
            return
        if not ts.in_hand_of(st.get_card_location(self.card), self.player):
            return
        headline = st.current_phase == ts.Phase.HEADLINE
        rec: Dict[str, Any] = {"game": g, "turn": int(st.turn), "ar": 0 if headline else int(st.action_round),
                               "hand": [c for c in _hand(st, self.player) if c != self.card],
                               "vp": int(st.victory_points), "defcon": int(st.defcon),
                               "feat": {k: int(fn(st)) for k, fn in self.features.items()}}
        if headline:
            rec["mode"] = "headline"
            self.plays.append(rec)
        else:
            self.pending[g] = rec

    def done(self, g: int) -> None:
        self.pending.pop(g, None)


def _played_by(st: ts.GameState, card: int) -> str:
    """Who played `card`, whose event is resolving now: the headline's owner, or the phasing side."""
    if st.current_phase == ts.Phase.HEADLINE:
        if int(st.headline_us_card) == card:
            return "US"
        if int(st.headline_ussr_card) == card:
            return "USSR"
    return "US" if st.phasing_player == ts.Player.US else "USSR"


class OrtegaResponse:
    """Ortega Elected in Nicaragua's event: the USSR's free coup with the card's Ops in a country
    adjacent to Nicaragua (Cuba, Honduras, Costa Rica), or none. Records who played the card, the
    target, and what followed -- the target's influence and DEFCON at the next decision, or the game
    ending first."""

    def __init__(self) -> None:
        self.responses: List[Dict[str, Any]] = []
        self.waiting: Dict[int, Dict[str, Any]] = {}

    def see(self, g: int, st: ts.GameState, a: int) -> None:
        w = self.waiting.pop(g, None)
        if w is not None and w["target"] is not None:
            c = st.get_country(w["target"])
            w.update(us_after=int(c.us_influence), ussr_after=int(c.ussr_influence), defcon_after=int(st.defcon))
        ctx = st.ctx()
        if (int(ctx.resolving_card) != ORTEGA or ctx.decision_player != ts.Player.USSR
                or ctx.decision_type != ts.DecisionType.POINT_NODE):
            return
        cid = int(ts.decode_flat_action(st, a).primary_id)
        target = cid if 0 <= cid < 84 and a != ActionEncoder.CONFIRM_DONE_INDEX else None
        rec: Dict[str, Any] = {"game": g, "turn": int(st.turn), "by": _played_by(st, ORTEGA), "target": target,
                               "defcon": int(st.defcon), "cuba_us": int(st.get_country(CUBA).us_influence),
                               "ended": False}
        if target is not None:
            c = st.get_country(target)
            rec.update(us_before=int(c.us_influence), ussr_before=int(c.ussr_influence))
        self.responses.append(rec)
        self.waiting[g] = rec

    def done(self, g: int) -> None:
        w = self.waiting.pop(g, None)
        if w is not None:
            w["ended"] = True


class WarsawPact:
    """Warsaw Pact Formed's event: the USSR's branch -- 0 removes all US influence from 4 Eastern
    European countries, 1 adds 5 USSR influence there (at most 2 per country) -- with the turn and
    who played the card."""

    def __init__(self) -> None:
        self.choices: List[Dict[str, Any]] = []

    def see(self, g: int, st: ts.GameState, a: int) -> None:
        ctx = st.ctx()
        if int(ctx.resolving_card) != WARSAW_PACT or ctx.decision_type != ts.DecisionType.CHOOSE_BRANCH:
            return
        self.choices.append({"game": g, "turn": int(st.turn), "by": _played_by(st, WARSAW_PACT),
                             "branch": int(ts.decode_flat_action(st, a).primary_id)})

    def done(self, g: int) -> None:
        pass


class KalAftermath:
    """After the USSR plays KAL-007 so that the US event fires (headline, event first or Ops first):
    whether the US got the event's Ops (an Ops choice the event grants only when the US controls
    South Korea as it resolves), South Korea's control at the choice and once the play is over, DEFCON after,
    and whether the game ended before the next card choice. With Ops first the USSR's Ops come
    before the event, so they can break US control first."""

    def __init__(self) -> None:
        self.plays: List[Dict[str, Any]] = []
        self.watch: Dict[int, Dict[str, Any]] = {}
        self.selected: Dict[int, Dict[str, Any]] = {}

    @staticmethod
    def _sk(st: ts.GameState) -> int:
        return int(ts.Scoring.is_controlled_by(st, SOUTH_KOREA, ts.Player.US))

    def see(self, g: int, st: ts.GameState, a: int) -> None:
        ctx = st.ctx()
        w = self.watch.get(g)
        if w is not None:
            # The event hands the US its Ops as an ordinary Ops choice (SELECT_OP_MODE with KAL-007
            # pending, event_granted_ops set, resolving_card reset to 0) -- only when it controls
            # South Korea as the event resolves.
            if (ctx.decision_player == ts.Player.US and ctx.decision_type == ts.DecisionType.SELECT_OP_MODE
                    and int(ctx.pending_op_card) == KAL_007):
                w["us_ops"] = True
            elif (ctx.decision_type == ts.DecisionType.SELECT_CARD and int(ctx.resolving_card) == 0
                  and not (st.current_phase == ts.Phase.HEADLINE and w["mode"] == "headline")):
                w.update(sk_after=self._sk(st), defcon_after=int(st.defcon), vp_after=int(st.victory_points))
                del self.watch[g]
        sel = self.selected.pop(g, None)
        if sel is not None and ctx.decision_type == ts.DecisionType.SELECT_PLAY_MODE and int(ctx.pending_op_card) == KAL_007:
            if a != SPACE:
                sel["mode"] = _mode(a)
                self._start(g, sel)
        if (int(ctx.resolving_card) != 0 or ctx.decision_player != ts.Player.USSR
                or ctx.decision_type != ts.DecisionType.SELECT_CARD or a >= ActionEncoder.PLAY_MODE_OFFSET
                or int(ts.decode_flat_action(st, a).primary_id) != KAL_007
                or not ts.in_hand_of(st.get_card_location(KAL_007), ts.Player.USSR)):
            return
        rec: Dict[str, Any] = {"game": g, "turn": int(st.turn), "defcon": int(st.defcon), "sk_us": self._sk(st),
                               "vp": int(st.victory_points), "us_ops": False, "ended": False}
        if st.current_phase == ts.Phase.HEADLINE:
            rec["mode"] = "headline"
            self._start(g, rec)
        else:
            self.selected[g] = rec

    def _start(self, g: int, rec: Dict[str, Any]) -> None:
        self.plays.append(rec)
        self.watch[g] = rec

    def done(self, g: int) -> None:
        w = self.watch.pop(g, None)
        if w is not None:
            w["ended"] = True
        self.selected.pop(g, None)


class SetupTracker:
    """Each side's opening placement: the influence it places at the setup decisions (USSR 6 in
    Eastern Europe, then the US 7 in Western Europe and 2 more where it already has influence),
    per country, recorded once the game leaves the setup phase."""

    def __init__(self) -> None:
        self.records: List[Dict[str, Dict[str, int]]] = []
        self.cur: Dict[int, Dict[str, Dict[str, int]]] = {}
        self.closed: set = set()

    def see(self, g: int, st: ts.GameState, a: int) -> None:
        if g in self.closed:
            return
        if st.current_phase != ts.Phase.SETUP:
            self.done(g)
            return
        ctx = st.ctx()
        if ctx.decision_type != ts.DecisionType.POINT_NODE or int(ctx.resolving_card) != 0:
            return
        cid = int(ts.decode_flat_action(st, a).primary_id)
        if not 0 <= cid < 84:
            return
        side = "US" if ctx.decision_player == ts.Player.US else "USSR"
        rec = self.cur.setdefault(g, {"US": {}, "USSR": {}})
        rec[side][str(cid)] = rec[side].get(str(cid), 0) + 1

    def done(self, g: int) -> None:
        if g in self.closed:
            return
        self.closed.add(g)
        rec = self.cur.pop(g, None)
        if rec is not None:
            self.records.append(rec)


class BlockadeAnswer:
    """The US's card choices in an action round (not inside an event) while it controls West Germany,
    does not hold Blockade, and holds exactly one card Blockade would take (3 or more Ops as the event
    counts them): the card, where Blockade is as the US sees it, and whether the card was chosen.
    `evaluate` then reads the network's probability of choosing the card with Blockade moved to each
    of `BLOCKADE_PLACES`, at the same position."""

    def __init__(self) -> None:
        self.choices: List[Dict[str, Any]] = []
        self.pending: List[Tuple[Dict[str, Any], ts.GameState, np.ndarray]] = []

    def see(self, g: int, st: ts.GameState, a: int, mask: np.ndarray) -> None:
        ctx = st.ctx()
        if (st.current_phase != ts.Phase.ACTION_ROUND or ctx.decision_type != ts.DecisionType.SELECT_CARD
                or int(ctx.resolving_card) != 0 or ctx.decision_player != ts.Player.US):
            return
        if not ts.Scoring.is_controlled_by(st, WEST_GERMANY, ts.Player.US):
            return
        hand = _hand(st, ts.Player.US)
        answers = [c for c in hand if _us_ops(st, c) >= 3]
        if BLOCKADE in hand or len(answers) != 1 or not mask[answers[0] - 1]:
            return
        card = answers[0]
        rec: Dict[str, Any] = {
            "game": g, "turn": int(st.turn), "ar": int(st.action_round), "card": card,
            "place": _blockade_place(st.get_card_location(BLOCKADE)),
            "played": a < ActionEncoder.PLAY_MODE_OFFSET and int(ts.decode_flat_action(st, a).primary_id) == card}
        self.choices.append(rec)
        self.pending.append((rec, st, np.array(mask)))

    def evaluate(self, model: Any, feats: int, device: Any, chunk: int = 1024) -> None:
        """`prob`, place -> the network's probability of choosing the card, for the choices seen since
        the last call; a choice with no unseen card to swap (`_with_blockade`) gets none."""
        k = len(BLOCKADE_PLACES)
        rows: List[Dict[str, Any]] = []
        obs: List[np.ndarray] = []
        masks: List[np.ndarray] = []
        for rec, st, mask in self.pending:
            variants = [_with_blockade(st, loc) for loc in BLOCKADE_PLACES.values()]
            if any(v is None for v in variants):
                continue
            rows.append(rec)
            obs += [ts.extract_observation_features(v, ts.Player.US, feats) for v in variants if v is not None]
            masks += [mask] * k
        self.pending = []
        for c0 in range(0, len(rows), chunk):
            o = torch.from_numpy(np.stack(obs[c0 * k:(c0 + chunk) * k]).astype(np.float32)).to(device)
            m = torch.from_numpy(np.stack(masks[c0 * k:(c0 + chunk) * k])).to(device)
            with torch.no_grad():
                logits = model(o, m)[0].float().masked_fill(m == 0, float("-inf"))
            p = torch.softmax(logits, -1).cpu().numpy()
            for j, rec in enumerate(rows[c0:c0 + chunk]):
                rec["prob"] = {name: round(float(p[j * k + i, rec["card"] - 1]), 6)
                               for i, name in enumerate(BLOCKADE_PLACES)}

    def done(self, g: int) -> None:
        pass


def _chernobyl_region(st: ts.GameState) -> int:
    """The region under Chernobyl now (`REGIONS` index), or -1."""
    if not st.has_flag(ts.EffectBits.CHERNOBYL_ACTIVE):
        return -1
    return int((int(st.persistent_effects) & int(ts.EffectBits.CHERNOBYL_REGION_MASK))
               >> int(ts.EffectBits.CHERNOBYL_REGION_SHIFT))


class ChernobylEffect:
    """Chernobyl's event -- the US designates a region, where the USSR may not place influence with
    Ops for the rest of the turn: the region, who played the card (whichever way the event fired)
    and when. And every US influence placement with Ops in the Late War, counted by turn, the
    region under Chernobyl at that moment (-1: none) and the region placed in -- the question being
    whether the US favours the region it has closed to the USSR."""

    def __init__(self, merged: bool) -> None:
        self.merged = merged
        self.regions: List[Dict[str, Any]] = []
        #: game -> "turn|chernobyl region|placed region" -> US influence points placed with Ops
        self.placements: Dict[int, Dict[str, int]] = {}

    def see(self, g: int, st: ts.GameState, a: int) -> None:
        ctx = st.ctx()
        if int(ctx.resolving_card) == CHERNOBYL and ctx.decision_type == ts.DecisionType.CHOOSE_BRANCH:
            headline = st.current_phase == ts.Phase.HEADLINE
            self.regions.append({"game": g, "turn": int(st.turn), "ar": 0 if headline else int(st.action_round),
                                 "by": _played_by(st, CHERNOBYL),
                                 "region": int(ts.decode_flat_action(st, a).primary_id)})
            return
        if (ctx.decision_player != ts.Player.US or int(ctx.resolving_card) != 0 or int(st.turn) < LATE_WAR
                or st.current_phase != ts.Phase.ACTION_ROUND):
            return
        if ctx.decision_type == ts.DecisionType.POINT_NODE and int(ctx.op_mode) == OP_INFLUENCE:
            cid = int(ts.decode_flat_action(st, a).primary_id)
        elif (self.merged and NODE <= a < NODE + 84 and ts.ActionMask.is_merged_influence_action(st, a)):
            cid = a - NODE   # E4.1: the op choice "Ops for influence, first point at <country>"
        else:
            return
        if not 0 <= cid < 84:
            return
        key = f"{int(st.turn)}|{_chernobyl_region(st)}|{COUNTRY_REGION[cid]}"
        game = self.placements.setdefault(g, {})
        game[key] = game.get(key, 0) + 1

    def done(self, g: int) -> None:
        pass


def _controlled(st: ts.GameState, countries: Sequence[int], side: Any) -> int:
    return sum(1 for c in countries if ts.Scoring.is_controlled_by(st, c, side))


def play(model: Any, merged: bool, games: int, seed: int, batch: int, agent: Any = None,
         player: Optional[str] = None, batches: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """The report's self-play games: the network's argmax at every decision, or with `agent` (a
    batch searcher, `select_actions_batch(states)`) the agent's pick -- reseeded per batch of games,
    so a run is reproducible. `player` names the agent in the records. `batches` restricts the run
    to those batches (their first game ids), for a worker playing part of it."""
    check_obs_width(model)
    feats = model_obs_features(model)
    width = int(ts.obs_size_for(feats))
    device = next(model.parameters()).device
    model.eval()
    census, sw = Census(), StarWars()
    fyp, ames = OpponentCardPlay(FIVE_YEAR_PLAN, ts.Player.USSR), OpponentCardPlay(ALDRICH_AMES, ts.Player.US)
    kal = OwnCardChoices(KAL_007, ts.Player.US,
                         lambda st: int(ts.Scoring.is_controlled_by(st, SOUTH_KOREA, ts.Player.US)))
    opec = OwnCardChoices(OPEC, ts.Player.USSR, lambda st: _controlled(st, OPEC_COUNTRIES, ts.Player.USSR))
    alliance = OwnCardChoices(ALLIANCE, ts.Player.US, lambda st: _controlled(st, ALLIANCE_COUNTRIES, ts.Player.US))
    setup = SetupTracker()
    ortega_us = OpponentCardPlay(ORTEGA, ts.Player.US, {"cuba_us": lambda st: st.get_country(CUBA).us_influence})
    kal_ussr = OpponentCardPlay(KAL_007, ts.Player.USSR,
                                {"sk_us": lambda st: ts.Scoring.is_controlled_by(st, SOUTH_KOREA, ts.Player.US)})
    ortega, warsaw, kal_after = OrtegaResponse(), WarsawPact(), KalAftermath()
    chern_us, chern_ussr = OpponentCardPlay(CHERNOBYL, ts.Player.US), OpponentCardPlay(CHERNOBYL, ts.Player.USSR)
    chern = ChernobylEffect(merged)
    blockade = BlockadeAnswer()
    endings: List[Dict[str, Any]] = []
    observers = (census, sw, fyp, ames, kal, opec, alliance, setup, ortega_us, kal_ussr, ortega, warsaw,
                 kal_after, chern_us, chern_ussr, chern, blockade)
    for b0 in (batches if batches is not None else range(0, games, batch)):
        n = min(batch, games - b0)
        env = TsVectorizedEnv(num_envs=n, base_seed=seed + b0)
        env.set_obs_features(feats, feats)
        if merged:
            env.set_merged_influence(True, True)
        obs, masks, _ = env.reset_all()
        done = [False] * n
        if agent is not None and hasattr(agent, "reseed"):
            agent.reseed(seed + b0)
        for _ in range(20_000):
            if all(done):
                break
            masks_np = np.asarray(masks)
            if agent is None:
                with torch.no_grad():
                    logits = model(torch.from_numpy(np.asarray(obs, dtype=np.float32)[:, :width]).to(device),
                                   torch.from_numpy(masks_np).to(device))[0].float()
                actions = logits.argmax(-1).cpu().numpy()
            else:
                # Every game still being played gets the agent's pick, in one batch; a finished one
                # (the env has dealt it a new game, which is not part of the run) any legal move.
                actions = masks_np.argmax(-1).astype(np.int32)
                live = [i for i in range(n) if not done[i] and not ts.Engine.is_terminal(env.runner.get_state(i))]
                if live:
                    picks = agent.select_actions_batch([env.runner.get_state(i) for i in live])
                    for i, pick in zip(live, picks):
                        actions[i] = int(pick)
            for i in range(n):
                if done[i]:
                    continue
                st = env.runner.get_state(i)
                if ts.Engine.is_terminal(st):
                    continue
                g, a = b0 + i, int(actions[i])
                census.see(g, st, a)
                sw.see(g, st, a, masks_np[i])
                fyp.see(g, st, a)
                ames.see(g, st, a)
                kal.see(g, st, a)
                opec.see(g, st, a)
                alliance.see(g, st, a)
                setup.see(g, st, a)
                ortega_us.see(g, st, a)
                kal_ussr.see(g, st, a)
                ortega.see(g, st, a)
                warsaw.see(g, st, a)
                kal_after.see(g, st, a)
                chern_us.see(g, st, a)
                chern_ussr.see(g, st, a)
                chern.see(g, st, a)
                blockade.see(g, st, a, masks_np[i])
            obs, masks, _, dones, info = env.step(actions)
            _collect_endings(info, done, b0, endings)
            for i, d in enumerate(dones):
                if d and not done[i]:
                    done[i] = True
                    for o in observers:
                        o.done(b0 + i)
        for i in range(n):                      # a game still running at the step cap
            if not done[i]:
                for o in observers:
                    o.done(b0 + i)
        blockade.evaluate(model, feats, device)
    return {"games": games, "seed": seed, "batch": batch, "player": player,
            "holdings": [dump_holding(h) for h in census.holdings], "holdings_version": HOLDINGS_VERSION,
            "star_wars": {"plays": sw.plays, "retrievals": sw.retrievals},
            "five_year_plan": fyp.plays, "aldrich_ames": ames.plays,
            "kal_007": kal.choices, "opec": opec.choices, "alliance_for_progress": alliance.choices,
            "setups": setup.records, "endings": endings,
            "ortega_us": ortega_us.plays, "ortega_response": ortega.responses, "kal_ussr": kal_ussr.plays,
            "warsaw_pact": warsaw.choices, "kal_aftermath": kal_after.plays,
            "chernobyl": {"us_plays": chern_us.plays, "ussr_plays": chern_ussr.plays, "regions": chern.regions,
                          "us_placements": chern.placements},
            "blockade": blockade.choices}


# A worker process's network and agent, loaded once by `_worker_init`.
_WORKER: Dict[str, Any] = {}


def _worker_init(path: str, agent_spec: Optional[str], player: Optional[str], merged: bool) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _WORKER.update(model=NeuralAgent.from_checkpoint(path, device=device).model,
                   agent=load_agent(agent_spec, device=device) if agent_spec else None,
                   player=player, merged=merged)


@dataclass(frozen=True)
class _BatchJob:
    """One batch of `play` for a worker: the run's games, seed and batch size, and the batch's first game."""
    games: int
    seed: int
    batch: int
    b0: int


def _worker_batch(job: _BatchJob) -> Dict[str, Any]:
    games, seed, batch, b0 = job.games, job.seed, job.batch, job.b0
    t0 = time.time()
    d = play(_WORKER["model"], _WORKER["merged"], games, seed, batch, agent=_WORKER["agent"],
             player=_WORKER["player"], batches=[b0])
    print(f"  batch {b0:,}-{min(b0 + batch, games) - 1:,}: {time.time() - t0:.0f} s", flush=True)
    return d


def _merge(a: Any, b: Any) -> Any:
    """One batch's records onto the batches before it: lists concatenated (each batch's games in
    order), dicts merged key by key, counts added. A game-keyed dict has disjoint keys."""
    if isinstance(a, list):
        return a + b
    if isinstance(a, dict):
        out = dict(a)
        for k, v in b.items():
            out[k] = _merge(out[k], v) if k in out else v
        return out
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return a + b
    return a


def play_parallel(path: str, agent_spec: Optional[str], player: Optional[str], merged: bool, games: int,
                  seed: int, batch: int, workers: int) -> Dict[str, Any]:
    """`play` over `workers` processes, a batch at a time, merged in batch order. Every batch is its own
    game (the env seeded by its first game id, the agent reseeded likewise), so this is the same run
    as `play` in one process -- the engine's playouts are single-threaded, and a search is CPU-bound."""
    jobs = [_BatchJob(games, seed, batch, b0) for b0 in range(0, games, batch)]
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(workers, initializer=_worker_init, initargs=(path, agent_spec, player, merged)) as pool:
        parts = list(pool.imap(_worker_batch, jobs))
    d: Dict[str, Any] = {}
    for part in parts:
        d = _merge(d, part) if d else part
    d.update(games=games, seed=seed, batch=batch, player=player, holdings_version=HOLDINGS_VERSION)
    return d


def _collect_endings(info: Dict[str, Any], done: List[bool], b0: int, out: List[Dict[str, Any]]) -> None:
    """The env's own record of each game that just finished (`completed_episodes`: the winner, the
    canonical ending reason, the final turn and VP), once per game -- after the first finish the
    env has reset to a new deal, which is not part of the run."""
    for ep in info.get("completed_episodes", []):
        i = int(ep["env_idx"])
        if not done[i]:
            out.append({"game": b0 + i, "winner": str(ep["winner"]), "reason": str(ep["ending_reason"]),
                        "turn": int(ep["turn"]), "vp": int(ep["victory_points"])})


def play_endings(model: Any, merged: bool, games: int, seed: int, batch: int) -> List[Dict[str, Any]]:
    """How the same games as `play` end (same seeds, batches and greedy policy, so the same games),
    without the per-decision bookkeeping -- for adding the endings section to a report built from
    records that predate it."""
    feats = model_obs_features(model)
    width = int(ts.obs_size_for(feats))
    device = next(model.parameters()).device
    model.eval()
    endings: List[Dict[str, Any]] = []
    for b0 in range(0, games, batch):
        n = min(batch, games - b0)
        env = TsVectorizedEnv(num_envs=n, base_seed=seed + b0)
        env.set_obs_features(feats, feats)
        if merged:
            env.set_merged_influence(True, True)
        obs, masks, _ = env.reset_all()
        done = [False] * n
        for _ in range(20_000):
            if all(done):
                break
            with torch.no_grad():
                logits = model(torch.from_numpy(np.asarray(obs, dtype=np.float32)[:, :width]).to(device),
                               torch.from_numpy(np.asarray(masks)).to(device))[0].float()
            actions = logits.argmax(-1).cpu().numpy()
            obs, masks, _, dones, info = env.step(actions)
            _collect_endings(info, done, b0, endings)
            for i, d in enumerate(dones):
                if d:
                    done[i] = True
    return endings


def play_setups(model: Any, merged: bool, games: int, seed: int, batch: int) -> List[Dict[str, Dict[str, int]]]:
    """Only the setup of the same games as `play` (same seeds, batches and greedy policy, so the
    same placements), stopping each batch once every game has left the setup phase -- for adding
    the setup section to a report built from records that predate it."""
    feats = model_obs_features(model)
    width = int(ts.obs_size_for(feats))
    device = next(model.parameters()).device
    model.eval()
    setup = SetupTracker()
    for b0 in range(0, games, batch):
        n = min(batch, games - b0)
        env = TsVectorizedEnv(num_envs=n, base_seed=seed + b0)
        env.set_obs_features(feats, feats)
        if merged:
            env.set_merged_influence(True, True)
        obs, masks, _ = env.reset_all()
        for _ in range(200):
            states = [env.runner.get_state(i) for i in range(n)]
            if all(st.current_phase != ts.Phase.SETUP for st in states):
                break
            masks_np = np.asarray(masks)
            with torch.no_grad():
                logits = model(torch.from_numpy(np.asarray(obs, dtype=np.float32)[:, :width]).to(device),
                               torch.from_numpy(masks_np).to(device))[0].float()
            actions = logits.argmax(-1).cpu().numpy()
            for i, st in enumerate(states):
                setup.see(b0 + i, st, int(actions[i]))
            obs, masks, _, _, _ = env.step(actions)
        for i in range(n):
            setup.see(b0 + i, env.runner.get_state(i), 0)
            setup.done(b0 + i)
    return setup.records


# --------------------------------------------------------------------------------------------
# Report sections
# --------------------------------------------------------------------------------------------

def star_wars_section(d: Dict[str, Any]) -> str:
    plays = d["plays"]
    behind = [p for p in plays if not p["ahead"]]
    dud = sum(p["outcome"] == "headline" for p in behind)
    tagged = _tag_retrievals({"plays": plays, "retrievals": d["retrievals"]})
    inside = sum(r["via"] == "inside another event" for r in tagged)
    out = ["## Star Wars", "",
           "Star Wars (US, 2 Ops): if the US is ahead on the Space Race, the US takes a non-scoring card from the "
           "discard pile and plays it as an event. How the US plays it is in the per-card table; here, what it "
           "takes. A *play* is the US selecting Star Wars at its own card choice; \"ahead\" is the US space marker "
           "strictly above the USSR's at that choice.", "",
           f"Not ahead: {len(behind):,} plays, {dud} of them headlines (the event does nothing).", "",
           "### What Star Wars takes from the discard pile", "",
           "\"Offered in\": the share of retrievals where the card was a legal option; \"picked when offered\": how "
           "often it was taken then."]
    for via, what in (("US play", "the US played Star Wars (headline or event in a round)"),
                      ("USSR play", "the USSR played Star Wars, firing the US event")):
        rs = [r for r in tagged if r["via"] == via]
        out += ["", f"#### {what[0].upper()}{what[1:]}", "", retrieval_table(rs) if rs else "No retrievals."]
    out += ["", f"Not counted: {inside} retrievals where the US event fired inside another event "
                f"(Star Wars handed to the US by an event such as Missile Envy)."]
    return "\n".join(out)


def _era(turn: int) -> str:
    return "Early War" if turn <= 3 else "Mid+Late War"


def opponent_card_section(title: str, intro: str, plays: Sequence[Dict[str, Any]], holder: str,
                          show_mode: bool = True) -> str:
    fired = [p for p in plays if p["mode"] != "space race"]
    eras = ["Early War", "Mid+Late War"]
    by = {e: [p for p in fired if _era(p["turn"]) == e] for e in eras}
    out = [f"## {title}", "", intro, "",
           f"{len(plays):,} plays from hand; {len(fired):,} fire the event "
           f"({sum(p['mode'] == 'space race' for p in plays)} went to the space race and are left out below).", ""]
    if not fired:
        return "\n".join(out + ["No plays."])
    # When: the action round
    ars = sorted({p["ar"] for p in fired})
    out += ["### When (action round; H = headline)", "",
            "| | " + " | ".join(f"{e} (n={len(by[e]):,})" for e in eras) + " |", "|:---|" + "---:|" * len(eras)]
    for ar in ars:
        cells = []
        for e in eras:
            k = sum(p["ar"] == ar for p in by[e])
            cells.append(f"{k} ({_pct(k, len(by[e]))})" if by[e] else "—")
        out.append(f"| {'H' if ar == 0 else f'AR{ar}'} | " + " | ".join(cells) + " |")
    if show_mode:
        out += ["", "| how it was played | " + " | ".join(eras) + " |", "|:---|" + "---:|" * len(eras)]
        for m in ("headline", "event first", "Ops first"):
            out.append(f"| {m} | " + " | ".join(
                f"{_pct(sum(p['mode'] == m for p in by[e]), len(by[e]))}" for e in eras) + " |")
    by_turn = collections.Counter(p["turn"] for p in fired)
    out += ["", "By turn: " + ", ".join(f"T{t} {by_turn[t]}" for t in sorted(by_turn)) + "."]
    # What is in the hand
    opp = "ussr" if holder == "us" else "us"
    out += ["", f"### The {holder.upper()} hand at that moment (without the card played)", "",
            "| | " + " | ".join(eras) + " |", "|:---|" + "---:|" * len(eras)]

    def stat(fn: Any, fmt: str = "{:.2f}") -> str:
        cells = []
        for e in eras:
            xs = [fn(p) for p in by[e]]
            cells.append(fmt.format(float(np.mean(xs))) if xs else "—")
        return " | ".join(cells)

    def frac(p: Dict[str, Any], pred: Any) -> float:
        return sum(1 for c in p["hand"] if pred(c)) / max(1, len(p["hand"]))
    out += [f"| cards in hand (mean) | {stat(lambda p: len(p['hand']))} |",
            f"| last card (hand empty after it) | {stat(lambda p: 100.0 * (len(p['hand']) == 0), '{:.1f}%')} |",
            f"| scoring cards (mean) | {stat(lambda p: sum(c in SCORING for c in p['hand']))} |",
            f"| plays with a scoring card in hand | {stat(lambda p: 100.0 * any(c in SCORING for c in p['hand']), '{:.1f}%')} |",
            f"| {holder.upper()} cards, own events (mean) | {stat(lambda p: sum(_side(c) == holder and c not in SCORING for c in p['hand']))} |",
            f"| {opp.upper()} cards, opponent events (mean) | {stat(lambda p: sum(_side(c) == opp for c in p['hand']))} |",
            f"| neutral non-scoring cards (mean) | {stat(lambda p: sum(_side(c) == 'neutral' and c not in SCORING for c in p['hand']))} |",
            f"| share of hand: scoring | {stat(lambda p: 100 * frac(p, lambda c: c in SCORING), '{:.1f}%')} |",
            f"| share of hand: {opp.upper()} cards | {stat(lambda p: 100 * frac(p, lambda c: _side(c) == opp), '{:.1f}%')} |"]
    for e in eras:
        if not by[e]:
            continue
        cnt = collections.Counter(c for p in by[e] for c in p["hand"])
        out += ["", f"Most frequent cards in hand, {e} (share of plays holding it): " + ", ".join(
            f"{CARDS[c]['name']} {100 * k / len(by[e]):.0f}%" for c, k in cnt.most_common(15)) + "."]
    return "\n".join(out)


VP_BUCKETS = (("0-2 VP", 0, 2), ("3-4 VP", 3, 4), ("5+ VP", 5, 99))


def _bucket(v: int) -> str:
    return next(name for name, lo, hi in VP_BUCKETS if lo <= v <= hi)


def vp_card_section(name: str, intro: str, choices: Sequence[Dict[str, Any]]) -> str:
    legal = [c for c in choices if c["legal"]]
    out = [f"### {name}", "", intro, "",
           "At each of the owner's card choices holding the card where the event can trigger, by the VP the event "
           "would score at that moment:", "",
           "| VP the event would score | headline choices | headlined | action-round choices | event in the round "
           "| Ops / space race in the round |", "|:---|---:|---:|---:|---:|---:|"]
    for b, _, _ in VP_BUCKETS:
        hl = [c for c in legal if c["phase"] == "headline" and _bucket(int(c["feature"])) == b]
        ar = [c for c in legal if c["phase"] == "ar" and _bucket(int(c["feature"])) == b]
        out.append(f"| {b} | {len(hl):,} | {_pct(sum(c['played'] == 'headline' for c in hl), len(hl))} | {len(ar):,} | "
                   f"{_pct(sum(c['played'] == 'event' for c in ar), len(ar))} | "
                   f"{_pct(sum(c['played'] in ('Ops', 'space race') for c in ar), len(ar))} |")
    hs = [h for h in _holding_outcomes(choices).values() if h["legal"]]
    out += ["", "Per holding (the card in the owner's hand until it leaves), by the most the event would have scored "
                "at any of those choices -- how the holding ended:", "",
            "| best VP while held | holdings | evented (headline or round) | Ops / space race | not played by the owner |",
            "|:---|---:|---:|---:|---:|"]
    for b, _, _ in VP_BUCKETS:
        xs = [h for h in hs if _bucket(h["max"]) == b]
        out.append(f"| {b} | {len(xs):,} | {_pct(sum(h['played'] in ('headline', 'event') for h in xs), len(xs))} | "
                   f"{_pct(sum(h['played'] in ('Ops', 'space race') for h in xs), len(xs))} | "
                   f"{_pct(sum(h['played'] is None for h in xs), len(xs))} |")
    ev = [h["at"] for h in hs if h["played"] in ("headline", "event")]
    if ev:
        out += ["", f"When evented, the VP it would score at that choice: mean {float(np.mean(ev)):.2f}, "
                    f"5+ in {_pct(sum(v >= 5 for v in ev), len(ev))} of {len(ev):,} plays (a headline resolves after "
                    f"the other side's may have changed the board)."]
    return "\n".join(out)


def kal_section(choices: Sequence[Dict[str, Any]]) -> str:
    out = ["## Soviets Shoot Down KAL-007", "",
           "KAL-007 (US, 4 Ops): DEFCON −1 and the US +2 VP; *if the US controls South Korea* the US may also place "
           "influence or realign with the card's Ops. Each of the US's card choices while holding it, by South "
           "Korea's control at that moment:", "",
           "| | US controls South Korea | does not |", "|:---|---:|---:|"]
    by = {k: [c for c in choices if int(c["feature"]) == k] for k in (1, 0)}
    hl = {k: [c for c in by[k] if c["phase"] == "headline"] for k in by}
    ar = {k: [c for c in by[k] if c["phase"] == "ar"] for k in by}
    out += [f"| headline choices | {len(hl[1]):,} | {len(hl[0]):,} |",
            f"| headlined | {_pct(sum(c['played'] == 'headline' for c in hl[1]), len(hl[1]))} | "
            f"{_pct(sum(c['played'] == 'headline' for c in hl[0]), len(hl[0]))} |",
            f"| action-round choices | {len(ar[1]):,} | {len(ar[0]):,} |"]
    for m, label in (("event", "event in the round"), ("Ops", "Ops in the round"), ("space race", "space race")):
        out.append(f"| {label} | {_pct(sum(c['played'] == m for c in ar[1]), len(ar[1]))} | "
                   f"{_pct(sum(c['played'] == m for c in ar[0]), len(ar[0]))} |")
    return "\n".join(out)


def kal_ussr_section(plays: Sequence[Dict[str, Any]], after: Sequence[Dict[str, Any]] = (),
                     endings: Sequence[Dict[str, Any]] = ()) -> str:
    """The USSR playing the US card: everything but the space race fires the US event (DEFCON -1,
    US +2 VP, and with South Korea the US's Ops)."""
    out = ["", "### The USSR playing KAL-007", "",
           "The USSR playing the US card from its hand fires the US event unless it goes to the space race. By DEFCON "
           "and South Korea's control when the USSR chose it:", "",
           "| DEFCON | US controls South Korea | plays | headline | event first | Ops first | space race |",
           "|---:|:---|---:|---:|---:|---:|---:|"]
    if not plays:
        return "\n".join(out[:2] + ["No plays."])
    for dc in sorted({int(p["defcon"]) for p in plays}):
        for sk in (1, 0):
            xs = [p for p in plays if int(p["defcon"]) == dc and int(p["feat"].get("sk_us", 0)) == sk]
            if not xs:
                continue
            cells = [_pct(sum(p["mode"] == m for p in xs), len(xs)) for m in ("headline", "event first", "Ops first", "space race")]
            out.append(f"| {dc} | {'yes' if sk else 'no'} | {len(xs):,} | " + " | ".join(cells) + " |")
    if after:
        winner = {int(e["game"]): str(e["winner"]) for e in endings}
        out += ["", "What followed when the event fired -- whether the US got the event's Ops (South Korea still US "
                    "controlled when it resolved), whether the USSR's Ops first broke that control, DEFCON, and the "
                    "game ending before the next card choice:", "",
                "| DEFCON | US controlled South Korea at the choice | how | plays | the US got the Ops | "
                "USSR broke control first | DEFCON fell | the game ended | of those, the USSR won |",
                "|---:|:---|:---|---:|---:|---:|---:|---:|---:|"]
        for dc in sorted({int(p["defcon"]) for p in after}):
            for sk in (1, 0):
                for how in ("headline", "event first", "Ops first"):
                    xs = [p for p in after if int(p["defcon"]) == dc and int(p["sk_us"]) == sk and p["mode"] == how]
                    if not xs:
                        continue
                    ended = [p for p in xs if p["ended"]]
                    broke = (_pct(sum(not p["us_ops"] and p.get("sk_after", 1) == 0 for p in xs), len(xs))
                             if sk and how == "Ops first" else "—")
                    fell = [p for p in xs if "defcon_after" in p]
                    out.append(f"| {dc} | {'yes' if sk else 'no'} | {how} | {len(xs):,} | "
                               f"{_pct(sum(p['us_ops'] for p in xs), len(xs))} | {broke} | "
                               f"{_pct(sum(p['defcon_after'] < p['defcon'] for p in fell), len(fell)) if fell else '—'} | "
                               f"{_pct(len(ended), len(xs))} | "
                               f"{_pct(sum(winner.get(int(p['game'])) == 'USSR' for p in ended), len(ended)) if ended and winner else '—'} |")
    return "\n".join(out)


def ortega_section(plays: Sequence[Dict[str, Any]], responses: Sequence[Dict[str, Any]],
                   endings: Sequence[Dict[str, Any]] = (), retrievals: Sequence[Dict[str, Any]] = ()) -> str:
    out = ["## Ortega Elected in Nicaragua played by the US", "",
           "Ortega Elected in Nicaragua (USSR, 2 Ops): all US influence leaves Nicaragua and the USSR may make a free "
           "coup with the card's Ops in Cuba (a battleground, so a coup there degrades DEFCON), Honduras or Costa "
           "Rica. The US playing it from its hand fires that event unless it goes to the space race. By DEFCON and "
           "whether the US had influence in Cuba when it chose the card:", "",
           "| DEFCON | US influence in Cuba | plays | headline | event first | Ops first | space race |",
           "|---:|:---|---:|---:|---:|---:|---:|"]
    risky = [p for p in plays if int(p["defcon"]) == 2 and int(p["feat"].get("cuba_us", 0)) > 0]
    if risky:
        fired = [p for p in risky if p["mode"] != "space race"]
        out[-2:-2] = [f"**The suicide case** -- DEFCON 2 with US influence in Cuba, where the USSR's free coup in Cuba "
                      f"takes DEFCON to 1 on the US's play: {len(risky):,} US plays, of which {len(fired):,} "
                      f"({_pct(len(fired), len(risky))}) fired the event rather than going to the space race.", ""]
    if not plays:
        out.append("| — | — | 0 | | | | |")
    for dc in sorted({int(p["defcon"]) for p in plays}):
        for cu in (1, 0):
            xs = [p for p in plays if int(p["defcon"]) == dc and (int(p["feat"].get("cuba_us", 0)) > 0) == bool(cu)]
            if not xs:
                continue
            cells = [_pct(sum(p["mode"] == m for p in xs), len(xs)) for m in ("headline", "event first", "Ops first", "space race")]
            out.append(f"| {dc} | {'yes' if cu else 'no'} | {len(xs):,} | " + " | ".join(cells) + " |")
    rs = [r for r in responses if r["by"] == "US"]
    out += ["", "### What the USSR does with it", "",
            f"{len(rs):,} times the event fired from the US's play. The USSR's free coup, by DEFCON and US influence "
            f"in Cuba at that moment:", "",
            "| DEFCON | US influence in Cuba | events | coup Cuba | coup Honduras | coup Costa Rica | no coup |",
            "|---:|:---|---:|---:|---:|---:|---:|"]
    names = {CUBA: "Cuba", int(_MAP["Honduras"]["id"]): "Honduras", int(_MAP["Costa Rica"]["id"]): "Costa Rica"}
    for dc in sorted({int(r["defcon"]) for r in rs}):
        for cu in (1, 0):
            xs = [r for r in rs if int(r["defcon"]) == dc and (int(r["cuba_us"]) > 0) == bool(cu)]
            if not xs:
                continue
            cells = [_pct(sum(r["target"] == c for r in xs), len(xs)) for c in names] + \
                    [_pct(sum(r["target"] is None for r in xs), len(xs))]
            out.append(f"| {dc} | {'yes' if cu else 'no'} | {len(xs):,} | " + " | ".join(cells) + " |")
    coups = [r for r in rs if r["target"] is not None]
    if coups:
        out += ["", "The coups' results (influence and DEFCON at the USSR's next decision):", "",
                "| target | coups | US influence removed | USSR influence gained | DEFCON fell | the game ended | "
                "of those, the USSR won |",
                "|:---|---:|---:|---:|---:|---:|---:|"]
        winner = {int(e["game"]): str(e["winner"]) for e in endings}
        for c, name in names.items():
            xs = [r for r in coups if r["target"] == c]
            if not xs:
                continue
            seen = [r for r in xs if "us_after" in r]
            out.append(f"| {name} | {len(xs):,} | "
                       f"{_pct(sum(r['us_after'] < r['us_before'] for r in seen), len(seen))} | "
                       f"{_pct(sum(r['ussr_after'] > r['ussr_before'] for r in seen), len(seen))} | "
                       f"{_pct(sum(r['defcon_after'] < r['defcon'] for r in seen), len(seen))} | "
                       f"{_pct(sum(r['ended'] for r in xs), len(xs))} | "
                       f"{_pct(sum(winner.get(int(r['game'])) == 'USSR' for r in xs if r['ended']), sum(r['ended'] for r in xs)) if winner else '—'} |")
        ended = [r for r in coups if r["target"] == CUBA and r["ended"] and int(r["defcon"]) == 2]
        if ended:
            by_play: Dict[Tuple[int, int], Dict[str, Any]] = {}
            for p in plays:
                by_play[(int(p["game"]), int(p["turn"]))] = p
            sw = {(int(r["game"]), int(r["turn"])) for r in retrievals if int(r["card"]) == ORTEGA}
            routes: collections.Counter = collections.Counter()
            for r in ended:
                p = by_play.get((int(r["game"]), int(r["turn"])))
                if p is not None:
                    routes[f"from the US hand at DEFCON {p['defcon']}, {p['mode']}"
                           + (", US influence in Cuba" if int(p["feat"].get("cuba_us", 0)) > 0 else ", no US influence in Cuba")] += 1
                elif (int(r["game"]), int(r["turn"])) in sw:
                    routes["taken with Star Wars"] += 1
                else:
                    routes["not from the US hand nor Star Wars (played inside another event, such as Grain Sales)"] += 1
            out += ["", f"A coup in Cuba at DEFCON 2 takes DEFCON to 1 on the US's play of the card, which almost always loses the "
                        f"game for the US (the last column): {len(ended):,} games here ({_pct(len(ended), len(winner) or 1)} of all "
                        f"games). How the US came to play the card (DEFCON when it chose it -- at DEFCON 3 a headline can still "
                        f"resolve at 2, after the other side's headline):", "",
                    "| how the US played Ortega | games lost |", "|:---|---:|"]
            out += [f"| {k} | {v:,} ({_pct(v, len(ended))}) |" for k, v in routes.most_common()]
    own = len(responses) - len(rs)
    if own:
        out += ["", f"(Not counted above: {own:,} events of the USSR's own Ortega plays.)"]
    return "\n".join(out)


def red_scare_section(holdings: Sequence[Holding], retrievals: Sequence[Dict[str, Any]] = ()) -> str:
    """Red Scare/Purge evented, by action round: each side's own plays (the census's holdings that
    ended as a headline or an event) and the US taking it from the discard pile with Star Wars."""
    own = [h for h in holdings if h.card == RED_SCARE and h.outcome in ("headline", "event") and h.turn > 0]
    sw = [r for r in retrievals if r["card"] == RED_SCARE and "ar" in r]
    out = ["## Red Scare/Purge: when it is evented", "",
           "Red Scare/Purge (neutral, 4 Ops): the opponent's cards get −1 Ops for the rest of the turn, so its worth "
           "falls with every action round already gone -- late in the turn it reaches one or two of the opponent's "
           "plays, or none. The action round it is evented in (H = headline), from each side's own plays and from the "
           "US taking it with Star Wars:", ""]
    if not own and not sw:
        return "\n".join(out + ["No timing recorded (records from before the census kept the turn and round)."])
    cols = [("US, own play", [0 if h.outcome == "headline" else h.ar for h in own if h.side == US]),
            ("USSR, own play", [0 if h.outcome == "headline" else h.ar for h in own if h.side == USSR]),
            ("US, with Star Wars", [int(r["ar"]) for r in sw])]
    out += ["| | " + " | ".join(c for c, _ in cols) + " |", "|:---|" + "---:|" * len(cols)]
    for ar in sorted({x for _, xs in cols for x in xs}):
        out.append(f"| {'H' if ar == 0 else f'AR{ar}'} | " + " | ".join(
            f"{sum(x == ar for x in xs):,} ({_pct(sum(x == ar for x in xs), len(xs))})" if xs else "—" for _, xs in cols) + " |")
    out.append("| evented | " + " | ".join(f"{len(xs):,}" for _, xs in cols) + " |")
    out.append("| **AR5 or later** | " + " | ".join(
        f"**{_pct(sum(x >= 5 for x in xs), len(xs))}**" if xs else "—" for _, xs in cols) + " |")
    if not sw and retrievals:
        out += ["", "(The Star Wars column needs records that keep each retrieval's action round.)"]
    return "\n".join(out)


def rarely_evented_section(holdings: Sequence[Holding]) -> str:
    """How often each side plays the `RARELY_EVENTED` cards for the event, of the holdings in which it
    could have (the same count as the every-card table), with the turns the events fell in."""
    out = ["## Cards almost never worth the event", "",
           "Cards strong players almost always play for Ops, so a high share here is worth a look. Counted for the "
           "card's owner, and for both sides when it is neutral, over the holdings in which the event could be "
           f"played; a share above {100 * RARELY_EVENTED_MAX:.0f}% is in bold.", "",
           "| card | side | holdings | evented | headlined | in turns 1-3 | in turns 4-7 | in turns 8-10 |",
           "|:---|:---|---:|---:|---:|---:|---:|---:|"]
    for card in RARELY_EVENTED:
        owner = str(CARDS[card]["side"]).upper()
        for name, side in (("US", US), ("USSR", USSR)):
            if owner in ("US", "USSR") and owner != name:
                continue
            hs = [h for h in holdings if h.card == card and h.side == side and h.legal]
            if not hs:
                out.append(f"| {CARDS[card]['name']} | {name} | 0 | — | — | — | — | — |")
                continue
            events = [h for h in hs if h.outcome in ("headline", "event")]
            share = _pct(len(events), len(hs))
            cells = [f"{sum(lo <= h.turn <= hi for h in events):,}" for lo, hi in ((1, 3), (4, 7), (8, 10))]
            out.append(f"| {CARDS[card]['name']} | {name} | {len(hs):,} | "
                       f"{f'**{share}**' if len(events) > RARELY_EVENTED_MAX * len(hs) else share} | "
                       f"{sum(h.outcome == 'headline' for h in events):,} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def warsaw_section(choices: Sequence[Dict[str, Any]]) -> str:
    out = ["## Warsaw Pact Formed: the USSR's choice", "",
           "Warsaw Pact Formed (USSR, 3 Ops): the USSR either removes all US influence from 4 Eastern European "
           "countries or adds 5 USSR influence there (at most 2 per country). The branch it takes, by turn and by "
           "who played the card (the US playing it for Ops fires the USSR's event too):", ""]
    if not choices:
        return "\n".join(out + ["No events."])
    out += ["| turn | played by | events | remove US influence | add USSR influence |", "|---:|:---|---:|---:|---:|"]
    for t in sorted({int(c["turn"]) for c in choices}):
        for by in ("USSR", "US"):
            xs = [c for c in choices if int(c["turn"]) == t and c["by"] == by]
            if xs:
                out.append(f"| {t} | {by} | {len(xs):,} | {_pct(sum(c['branch'] == 0 for c in xs), len(xs))} | "
                           f"{_pct(sum(c['branch'] == 1 for c in xs), len(xs))} |")
    return "\n".join(out)


def _ar_name(ar: int) -> str:
    return "headline" if ar == 0 else f"AR{ar}"


def _ar_table(plays: Sequence[Dict[str, Any]]) -> List[str]:
    n = len(plays)
    counts = collections.Counter(int(p["ar"]) for p in plays)
    return ["| when | plays | share |", "|:---|---:|---:|"] + [
        f"| {_ar_name(ar)} | {k:,} | {_pct(k, n)} |" for ar, k in sorted(counts.items())]


def chernobyl_section(c: Dict[str, Any], endings: Sequence[Dict[str, Any]]) -> str:
    out = ["## Chernobyl", "",
           "Chernobyl (US, 3 Ops, Late War): the US designates a region, and for the rest of the turn the USSR "
           "may not place influence there with Ops (coups and realignments stay allowed)."]
    if not c:
        return "\n".join(out + ["", "Not recorded for this report (records from before the section)."])
    us, ussr, regions = c["us_plays"], c["ussr_plays"], c["regions"]
    # Only a checkpoint whose US actually plays the event gets the analysis: below 1% of its plays the
    # region and placement statistics describe the USSR's triggers, not a US decision.
    us_events = sum(p["mode"] in ("headline", "event first") for p in us)
    if not us or us_events / len(us) <= CHERNOBYL_EVENT_MIN:
        share = f"{100 * us_events / len(us):.1f}%" if us else "0% (the US never played it)"
        return "\n".join(out + ["", f"Chernobyl played for event only {share}, no further analysis."])
    # 1. The US playing it from its own hand.
    mode_us = {"headline": "headline", "event first": "event in a round", "Ops first": "Ops", "space race": "space race"}
    n = len(us)
    out += ["", f"### Played by the US ({n:,} plays)", ""]
    if n:
        cnt = collections.Counter(p["mode"] for p in us)
        out += ["| how | plays | share |", "|:---|---:|---:|"] + [
            f"| {name} | {cnt[m]:,} | {_pct(cnt[m], n)} |" for m, name in mode_us.items() if cnt[m]]
        ev = [p for p in us if p["mode"] in ("headline", "event first")]
        out += ["", f"The event -- {_pct(len(ev), n)} of the US's plays ({len(ev):,}) -- by when it was played:", ""]
        out += _ar_table(ev) if ev else ["(none)"]
    # 2. The USSR playing it so that the US event fires.
    n = len(ussr)
    out += ["", f"### Played by the USSR ({n:,} plays)", "",
            "The USSR's plays of the card fire the US event unless they go to the space race."]
    if n:
        cnt = collections.Counter(p["mode"] for p in ussr)
        out += ["", "| how | plays | share |", "|:---|---:|---:|"] + [
            f"| {m} | {cnt[m]:,} | {_pct(cnt[m], n)} |" for m in ("headline", "event first", "Ops first", "space race")
            if cnt[m]]
        fired = [p for p in ussr if p["mode"] != "space race"]
        out += ["", f"The event fired ({len(fired):,} plays), by when:", ""]
        out += _ar_table(fired) if fired else ["(none)"]
    # 3. The region the US designates, by whose play fired the event.
    out += ["", f"### The region designated ({len(regions):,} events)", ""]
    if regions:
        by = {w: collections.Counter(r["region"] for r in regions if r["by"] == w) for w in ("US", "USSR")}
        tot = {w: sum(by[w].values()) for w in by}
        allc = collections.Counter(r["region"] for r in regions)
        out += ["Split by whose play fired the event: the card played by that side, or another card that fired it "
                "(a US Star Wars taking it from the discard pile, a USSR Five Year Plan discarding it).", "",
                "| region | fired during a US play | fired during a USSR play | all |", "|:---|---:|---:|---:|"]
        for i in sorted(allc, key=lambda i: -allc[i]):
            out.append(f"| {REGIONS[i]} | {by['US'][i]:,} ({_pct(by['US'][i], tot['US'])}) | "
                       f"{by['USSR'][i]:,} ({_pct(by['USSR'][i], tot['USSR'])}) | {allc[i]:,} ({_pct(allc[i], len(regions))}) |")
    # 4. Where the US places influence with Ops while a region is closed to the USSR.
    # (chernobyl region, placed region) -> points: every game, and the games with a Chernobyl on region r
    pl: Dict[Tuple[int, int], int] = collections.Counter()
    same: Dict[int, Dict[Tuple[int, int], int]] = {r: collections.Counter() for r in range(6)}
    designated: Dict[int, set] = collections.defaultdict(set)
    for rec in regions:
        designated[int(rec["game"])].add(int(rec["region"]))
    for g, keys in c["us_placements"].items():
        for key, k in keys.items():
            _, ch, placed = (int(x) for x in key.split("|"))
            pl[(ch, placed)] += k
            for r in designated.get(int(g), ()):
                same[r][(ch, placed)] += k
    n_free = sum(pl[(-1, x)] for x in range(6))
    out += ["", "### Does the US place influence in the region it closed?", "",
            "Every influence point the US places with Ops in the Late War (turns 8-10, any card; an event's own "
            "placements are not counted). For each region: the share of the US's points that go into it while it "
            "is under Chernobyl, against two baselines with no Chernobyl in play -- every game's Late War, and, "
            "closer, the Late War turns of the same games (those where Chernobyl closed that region at some point), "
            "since the US may close a region because it is already contesting it.", "",
            "| region | US points while it is under Chernobyl | of them into it | no Chernobyl, all games | "
            "no Chernobyl, the same games | difference from the same games |",
            "|:---|---:|---:|---:|---:|---:|"]
    for r in range(6):
        under = sum(pl[(r, x)] for x in range(6))
        if under == 0:
            continue
        sm = sum(same[r][(-1, x)] for x in range(6))
        a, b = pl[(r, r)] / under, pl[(-1, r)] / max(n_free, 1)
        cs = same[r][(-1, r)] / sm if sm else float("nan")
        out.append(f"| {REGIONS[r]} | {under:,} | {pl[(r, r)]:,} ({100 * a:.1f}%) | {100 * b:.1f}% of {n_free:,} | "
                   + (f"{100 * cs:.1f}% of {sm:,} | {100 * (a - cs):+.1f} pt |" if sm else "— | — |"))
    # 5. Europe Control wins against a Chernobyl on Europe.
    end = {int(e["game"]): e for e in endings}
    first: Dict[int, Dict[str, Any]] = {}
    for r in regions:
        g = int(r["game"])
        prev = first.get(g)
        rank = 0 if r["region"] == 0 and r["by"] == "US" else 1 if r["region"] == 0 else 2
        if prev is None or rank < prev["rank"]:
            first[g] = {**r, "rank": rank}
    groups = [("Chernobyl on Europe, from the US's own play", lambda g: g in first and first[g]["rank"] == 0),
              ("Chernobyl on Europe, from the USSR's play", lambda g: g in first and first[g]["rank"] == 1),
              ("Chernobyl on another region", lambda g: g in first and first[g]["rank"] == 2),
              ("no Chernobyl event, the game reached the Late War",
               lambda g: g not in first and end[g]["turn"] >= LATE_WAR)]
    out += ["", "### Europe Control wins and Chernobyl on Europe", "",
            "Games by what Chernobyl did in them (a game with several events counts under the first group it "
            "fits), and how often the US won by controlling Europe -- in that game, and in the turn of the event, "
            "while the USSR could not place influence in Europe.", "",
            "| games | count | US wins | US wins by Europe Control | of them in the event's turn |",
            "|:---|---:|---:|---:|---:|"]
    for name, pred in groups:
        gs = [g for g in end if pred(g)]
        if not gs:
            continue
        wins = [g for g in gs if end[g]["winner"] == "US"]
        euro = [g for g in wins if end[g]["reason"] == "europe_control"]
        in_turn = [g for g in euro if g in first and int(end[g]["turn"]) == int(first[g]["turn"])]
        out.append(f"| {name} | {len(gs):,} | {_pct(len(wins), len(gs))} | {len(euro):,} ({_pct(len(euro), len(gs))}) | "
                   + (f"{len(in_turn):,}" if gs and gs[0] in first else "—") + " |")
    return "\n".join(out)


def _paired_change(xs: Sequence[Dict[str, Any]], place: str) -> str:
    """The mean change in the network's probability, Blockade at `place` against "unknown", in points,
    with one standard error over games (each game's positions averaged first)."""
    if not xs:
        return "—"
    by: Dict[int, List[float]] = collections.defaultdict(list)
    for c in xs:
        by[int(c["game"])].append(c["prob"][place] - c["prob"]["unknown"])
    g = np.array([np.mean(v) for v in by.values()])
    mean = float(np.mean([c["prob"][place] - c["prob"]["unknown"] for c in xs]))
    se = float(g.std(ddof=1) / np.sqrt(len(g))) if len(g) > 1 else float("nan")
    return f"{100 * mean:+.2f} ± {100 * se:.2f}"


def blockade_section(choices: Optional[Sequence[Dict[str, Any]]], player: Optional[str]) -> str:
    out = ["## Blockade: the US's only card that answers it", "",
           "Blockade (USSR, 1 Op, starred): unless the US discards a card worth 3 or more Ops, it loses all its "
           "influence in West Germany. Here: every US card choice in an action round (not inside an event) while the "
           "US controls West Germany, does not hold Blockade itself, and holds exactly one card Blockade would take "
           "-- 3 or more Ops as the event counts them, Containment and Red Scare/Purge included (the China Card is "
           "not a hand card and cannot be discarded). Where Blockade is, as the US sees it: the draw deck or the "
           "USSR's hand unseen (one place to the US), the discard pile, removed, or the USSR's hand known."]
    if choices is None:
        return "\n".join(out + ["", "These records predate the section; rerun without `--load` to fill it."])
    if not choices:
        return "\n".join(out + ["", "No such choices."])
    n = len(choices)
    games = len({c["game"] for c in choices})
    out += ["", "### Where Blockade really was", "",
            f"{n:,} choices in {games:,} games. \"Played it\": the choice was that card"
            + (f" (`{player}`'s pick)" if player else "") + "; \"network P\": the network's probability of choosing "
            "it at the position as it stood.", "",
            "| Blockade | choices | in Early War | played it | network P |", "|:---|---:|---:|---:|---:|"]
    for place, name in BLOCKADE_PLACE_NAMES.items():
        xs = [c for c in choices if c["place"] == place]
        if not xs:
            continue
        ps = [c["prob"][place] for c in xs if "prob" in c and place in c["prob"]]
        out.append(f"| {name} | {len(xs):,} ({_pct(len(xs), n)}) | {_pct(sum(c['turn'] <= 3 for c in xs), len(xs))} | "
                   f"{_pct(sum(bool(c['played']) for c in xs), len(xs))} | "
                   f"{f'{100 * float(np.mean(ps)):.1f}%' if ps else '—'} |")
    ev = [c for c in choices if "prob" in c]
    early = [c for c in ev if c["turn"] <= 3]
    late = [c for c in ev if c["turn"] > 3]
    out += ["", "### Blockade moved, the same positions", "",
            "Each choice rebuilt with Blockade in each place and the network's probability of choosing the card read "
            "in each; nothing else the US sees changes (a move into or out of the USSR's hand swaps an unseen card "
            "the other way between that hand and the draw deck, so its size is kept). Changes are in points against "
            "\"unknown\", ± one standard error with games as the unit. "
            f"{len(ev):,} choices ({len(early):,} Early War, {len(late):,} Mid+Late War); {n - len(ev):,} with no "
            "unseen card to swap are left out.", "",
            "| Blockade moved to | network P | change | change, Early War | change, Mid+Late War |",
            "|:---|---:|---:|---:|---:|"]
    for place in BLOCKADE_PLACES:
        p = f"{100 * float(np.mean([c['prob'][place] for c in ev])):.1f}%" if ev else "—"
        ch = ["—"] * 3 if place == "unknown" else [_paired_change(xs, place) for xs in (ev, early, late)]
        out.append(f"| {BLOCKADE_PLACE_NAMES[place]} | {p} | " + " | ".join(ch) + " |")
    return "\n".join(out)


#: Starting influence in the setup regions the placements add to (the engine's initial board).
SETUP_NOTE = ("East Germany starts with 3 USSR influence and the United Kingdom with 5 US, so \"East Germany +1\" "
              "is East Germany at 4.")


def _setup_name(placed: Dict[str, int]) -> str:
    items = sorted(placed.items(), key=lambda kv: (-kv[1], ts.MapData.get_country_name(int(kv[0]))))
    return ", ".join(f"{ts.MapData.get_country_name(int(c))} +{n}" for c, n in items)


def setup_section(records: Sequence[Dict[str, Dict[str, int]]], top: int = 5) -> str:
    out = ["## Opening setups", "",
           "Each side's opening placement -- the influence it places at the setup decisions, by country (USSR 6 "
           "in Eastern Europe, then the US 7 in Western Europe and 2 more where it already has influence). "
           + SETUP_NOTE + " The placement can vary from game to game with the hand dealt and, for the US, with "
           "the USSR's placement."]
    n = len(records)
    for side in ("USSR", "US"):
        cnt = collections.Counter(_setup_name(r[side]) for r in records if r.get(side))
        tot = sum(cnt.values())
        out += ["", f"### {side}", "",
                f"{len(cnt):,} distinct placement{'' if len(cnt) == 1 else 's'} in {tot:,} games; the top {top} cover "
                f"{_pct(sum(k for _, k in cnt.most_common(top)), tot)}.", "",
                "| # | placement | games | share |", "|---:|:---|---:|---:|"]
        for i, (name, k) in enumerate(cnt.most_common(top), 1):
            out.append(f"| {i} | {name} | {k:,} | {_pct(k, tot)} |")
    if n == 0:
        out += ["", "No setups recorded."]
    return "\n".join(out)


#: The env's ending keys (bindings.ts_env.ENDING_REASON_KEYS), named as the tournament reports name them.
#: The DEFCON-1 endings are from the loser's side: its own move took DEFCON to 1 (or it couped under the
#: Cuban Missile Crisis), the winner's play forced it, or it happened while the loser's headlined Missile Envy resolved.
ENDING_NAMES = [("20vp", "20 VP"), ("europe_control", "Europe Control"), ("final_scoring", "final scoring"),
                ("held_scoring", "a scoring card held at turn end"), ("wargames", "Wargames"),
                ("defcon1_self", "DEFCON 1, the loser's own move"),
                ("defcon1_provoked", "DEFCON 1, forced by the winner's play"),
                ("defcon1_headline", "DEFCON 1, the loser's headlined Missile Envy")]


def endings_section(endings: Sequence[Dict[str, Any]]) -> str:
    n = len(endings)
    out = ["## How games end", ""]
    if n == 0:
        return "\n".join(out + ["No endings recorded."])
    by = {w: [e for e in endings if e["winner"] == w] for w in ("US", "USSR", "DRAW")}
    out += [f"{n:,} games: the US wins {_pct(len(by['US']), n)}, the USSR {_pct(len(by['USSR']), n)}, "
            f"drawn {_pct(len(by['DRAW']), n)}. The ending as the engine classifies it (the tournament's "
            f"categories), as a share of each side's wins:", "",
            "| how the game ended | US wins | USSR wins | draws | all games |", "|:---|---:|---:|---:|---:|"]
    known = {k for k, _ in ENDING_NAMES}
    for key, name in ENDING_NAMES + [("other", "other")]:
        def cnt(es: Sequence[Dict[str, Any]]) -> int:
            return sum((e["reason"] == key) if key != "other" else (e["reason"] not in known) for e in es)
        if cnt(endings) == 0:
            continue
        cells = [f"{cnt(by[w]):,} ({_pct(cnt(by[w]), len(by[w]))})" if by[w] else "—" for w in ("US", "USSR", "DRAW")]
        out.append(f"| {name} | " + " | ".join(cells) + f" | {cnt(endings):,} ({_pct(cnt(endings), n)}) |")
    out += ["", "| | US wins | USSR wins |", "|:---|---:|---:|",
            "| mean final turn | " + " | ".join(
                f"{float(np.mean([e['turn'] for e in by[w]])):.1f}" if by[w] else "—" for w in ("US", "USSR")) + " |",
            "| won before final scoring | " + " | ".join(
                _pct(sum(e["reason"] != "final_scoring" for e in by[w]), len(by[w])) if by[w] else "—"
                for w in ("US", "USSR")) + " |"]
    return "\n".join(out)


def _census_player(agent_spec: Optional[str], path: str) -> Optional[str]:
    """The searched-leak census's `--player` for a report's agent: its load_spec string without the
    checkpoint path (`rollout:<pt>:4:32:...` -> `rollout:4:32:...`); None for the greedy network."""
    return None if agent_spec is None else agent_spec.replace(f"{path}:", "", 1)


def check_leak(lk: Dict[str, Any], path: str, agent_spec: Optional[str]) -> Optional[str]:
    """Why the census `lk` (search_bank.py leak's `<out>.json`) does not describe this checkpoint
    under this agent, or None when it does: the census's network must be the file (sha256) and its
    player the report's."""
    if lk.get("schema") != 1:
        return f"leak schema {lk.get('schema')!r}, this report reads 1"
    if lk.get("model_sha256") != _sha(path):
        return (f"the census ran on {lk.get('model')} (sha256 {str(lk.get('model_sha256'))[:12]}), "
                f"not {path} -- pass search_bank.py leak --annotate-meta")
    want = _census_player(agent_spec, path)
    if lk.get("player") != want:
        return f"the census studied player {lk.get('player')!r}, this report plays {want!r}"
    return None


def leak_section(lk: Dict[str, Any]) -> str:
    """The searched-leak census (tools/search_bank.py's leak stage): where the player loses, in points
    of win probability a game, by decision kind, and the positions that cost it the most."""
    who = f"the player `{lk['player']}`" if lk.get("player") else "the greedy network"
    tot = lk["total"]
    screened = lk["census"] == "screened"
    out = [LEAK_HEADING, "",
           f"{who[0].upper() + who[1:]} loses **{tot['leak']:+.1f} ± {tot['se']:.1f}** points of win probability "
           f"a game, both sides' decisions summed ({lk['decisions_per_game']:.1f} decisions with two or more legal "
           f"moves a game). {lk['positions']:,} positions from {lk['games']:,} of its own self-play games "
           "(`tools/search_bank.py annotate --player`), each judged by paired full-game playouts: "
           + ("the best of its move, the network's most probable and Gumbel k=8 @256's is chosen on a screen's "
              "pairs and its gain over the player's move measured again on fresh pairs. Where the screen found no "
              "better move the decision counts as no loss, so this is a lower bound: what a full-playout judge "
              f"finds, at {100 * lk['found_share']:.1f}% of decisions."
              if screened else
              f"the gain counted where a search-valued regret is large ({100 * lk['found_share']:.1f}% of decisions).")
           + " Method and the earlier players: [E7_searched_leak_R39](../E7_searched_leak_R39.md), "
             "[E7_searched_leak_A13_R48](../E7_searched_leak_A13_R48.md).", "",
           "| decision kind | leak a game | share | leaks the most in |", "|:---|---:|---:|---:|"]
    for k in lk["kinds"]:
        share = f"{100 * k['share']:.0f}%" if k["share"] is not None else ""
        most = f"{100 * k['largest']:.0f}% of resamples" if k.get("largest") is not None else ""
        out.append(f"| {k['kind']} | {k['leak']:+.1f} ± {k['se']:.1f} | {share} | {most} |")
    out += [f"| **all** | **{tot['leak']:+.1f} ± {tot['se']:.1f}** | | |", "",
            ("The ± is a stratified bootstrap over positions (sampling and playout noise); 'leaks the most in' is "
             "the share of resamples in which that kind is the largest." if lk["bootstrap"] else
             "The ± is the playout noise alone (no bootstrap over positions)."), ""]
    if lk["top"]:
        out += ["### The positions that cost it the most", "",
                "| turn/AR | side | DEFCON | kind | played | better | gain a decision | a game |",
                "|:---|:---|---:|:---|:---|:---|---:|---:|"]
        for t in lk["top"]:
            out.append(f"| T{t['turn']} AR{t['ar']} | {t['side']} | {t['defcon']} | {t['kind']} | {t['played']} | "
                       f"{t['best']} | {t['gain']:+.1f} ± {t['gain_se']:.1f} | {t['a_game']:+.2f} |")
    return "\n".join(out)


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _commit() -> str:
    """The short HEAD commit, with `-dirty` when tracked files differ from it: a report generated from
    uncommitted code says so rather than naming a commit that did not produce it."""
    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=_ROOT, capture_output=True, text=True)
    head = git("rev-parse", "--short", "HEAD")
    if head.returncode != 0:
        raise SystemExit(f"checkpoint_report: git rev-parse failed: {head.stderr.strip()}")
    status = git("status", "--porcelain", "--untracked-files=no")
    if status.returncode != 0:
        raise SystemExit(f"checkpoint_report: git status failed: {status.stderr.strip()}")
    return head.stdout.strip() + ("-dirty" if status.stdout.strip() else "")


#: What a record of self-play is a record of: the network file, the engine build that played it and
#: the player (None for the greedy network). `--load` refuses records whose identity differs.
IDENTITY_KEYS = ("model_sha256", "engine_fingerprint", "agent")


def _identity(path: str, agent_spec: Optional[str]) -> Dict[str, Optional[str]]:
    return {"model_sha256": _sha(path), "engine_fingerprint": fingerprint(),
            "agent": _census_player(agent_spec, path)}


def _read_record(dump: str) -> Dict[str, Any]:
    with open(dump, encoding="utf-8") as f:
        return json.load(f)


def _write_record(dump: str, d: Dict[str, Any]) -> None:
    with open(dump, "w", encoding="utf-8") as f:
        json.dump(d, f)


def _identity_mismatch(dump: str, d: Dict[str, Any], want: Dict[str, Optional[str]]) -> Optional[str]:
    """Why the saved records `d` are not of this checkpoint, engine build and player, or None."""
    have = d.get("identity")
    if not isinstance(have, dict):
        return (f"{dump} carries no identity (records written before checkpoint_report recorded the network's "
                f"sha256, the engine fingerprint and the player), so nothing says which checkpoint, engine or "
                f"player produced them -- replay them (drop --load), after moving the file aside")
    differ = [k for k in IDENTITY_KEYS if have.get(k) != want[k]]
    if differ:
        return (f"{dump} was recorded under a different " + ", ".join(differ) + ": "
                + "; ".join(f"{k} {have.get(k)!r} there, {want[k]!r} here" for k in differ)
                + " -- replay it (drop --load)")
    return None


def _label(path: str) -> Tuple[str, str, str]:
    """(run short name, step label, file stem) from a checkpoint path."""
    run_dir = os.path.basename(os.path.dirname(os.path.abspath(path)))
    short = re.sub(r"_\d{8}_\d{6}.*$", "", run_dir)
    m = re.search(r"(\d+)steps\.pt$", path)
    step = f"{int(m.group(1)) / 1e6:,.0f}M" if m else os.path.splitext(os.path.basename(path))[0]
    stem = f"{short}_{step.replace(',', '')}" if m else f"{short}_{step}"
    return short, step, stem


#: Where `report` puts the table of contents, built once the sections below it are written.
CONTENTS = "<!-- contents -->"
LEAK_HEADING = "## Where it loses: the searched-leak census"
#: The two kinds of report, by their title: a behaviour report has self-play (its `* **Games:**` line);
#: the searched-leak census written alone (`--games 0`) is a leak report, linked from the behaviour
#: report of its network (or its player) by `link_leaks`, never from the leaderboard.
BEHAVIOUR, LEAK = "behaviour report", "searched-leak report"
GAMES_LINE, LEAK_LINE = "* **Games:** ", "* **Searched-leak census:** "


def _slug(heading: str, seen: Dict[str, int]) -> str:
    """GitHub's anchor for a heading: lower case, punctuation dropped, each space a hyphen; a heading
    repeated anywhere in the file (an earlier "US" subsection) gets -1, -2, ..."""
    base = re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")
    n = seen.get(base, 0)
    seen[base] = n + 1
    return base if n == 0 else f"{base}-{n}"


def _with_contents(text: str) -> str:
    """Replace the `CONTENTS` marker with links to the `##` sections after it, each with its `###`
    subsections. Every heading of the file is slugged in order, so repeated names number as GitHub
    numbers them."""
    seen: Dict[str, int] = {}
    entries: List[str] = []
    after = False
    for line in text.split("\n"):
        if line == CONTENTS:
            after = True
            continue
        m = re.match(r"(#{1,6}) (.+)$", line)
        if not m:
            continue
        slug = _slug(m.group(2), seen)
        if after and len(m.group(1)) in (2, 3):
            indent = "" if len(m.group(1)) == 2 else "  "
            entries.append(f"{indent}* [{m.group(2).strip()}](#{slug})")
    return text.replace(CONTENTS, "**Contents**\n\n" + "\n".join(entries), 1)


def report(path: str, d: Dict[str, Any], merged: bool, feats: int,
           label: Optional[str] = None, note: Optional[str] = None) -> str:
    short, step, _ = _label(path)
    title = label or f"{short} @ {step}"
    meta: Dict[str, Any] = {}
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(path)), "metadata.json"), encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        pass                                 # a soup or an SWA outside a run directory has none
    commit = _commit()
    home = os.path.dirname(data_root())      # paths print as data/..., on any machine
    rel = os.path.relpath(path, home)
    out = [f"# {title}: {BEHAVIOUR if d['games'] else LEAK}", "",
           f"Generated {datetime.date.today().isoformat()} by `tools/scripts/checkpoint_report.py` (commit {commit}).", "",
           "## The checkpoint", "",
           f"* **File:** `{rel}` (sha256 `{_sha(path)[:12]}…`)",
           f"* **Run:** {note or meta.get('description', '(no metadata.json description)')}"]
    if meta.get("resumed_from"):
        out.append(f"* **Resumed from:** `{os.path.relpath(str(meta['resumed_from']), home)}`")
    out.append(f"* **Action view:** {'merged influence (E4.1)' if merged else 'E4'}; observation feature bits: {feats}")
    leak = [leak_section(d["leak"]), ""] if d.get("leak") else []
    if not d["games"]:                       # --games 0: the census alone, no self-play sections
        return _with_contents("\n".join(out + ["", CONTENTS, ""] + leak)) + "\n"
    holdings = [load_holding(r) for r in d["holdings"]]
    out += [f"* **Games:** {d['games']:,} " + (f"self-play games of the leaderboard player `{d['player']}` -- this "
            f"network under that search at every decision, both sides --" if d.get("player")
            else "greedy self-play games of the checkpoint") + " against itself, seed "
            f"{d['seed']:,}, batches of {d['batch']}. Every section reads the same games. Decisions with a single "
            "legal answer are played by the engine and never seen by the observers (a forced last card, say).", "",
            CONTENTS, ""] + leak + [
            endings_section(d.get("endings", [])), "",
            setup_section(d.get("setups", [])), "",
            star_wars_section(d["star_wars"]), "",
            opponent_card_section(
                "Five Year Plan played by the USSR",
                "Five Year Plan (US, 3 Ops): the USSR discards a random card from its hand, and if that card's event "
                "is a US event it fires. Here: the USSR playing it from its own hand so that the event fires -- "
                "headlined, or played in a round with the event first or the Ops first. Early War is turns 1-3.",
                d["five_year_plan"], "ussr"), "",
            opponent_card_section(
                "Aldrich Ames Remix played by the US",
                "Aldrich Ames Remix (USSR, 3 Ops): the US reveals its hand for the rest of the turn and the USSR "
                "discards a card of its choice from it. Here: the US playing it from its own hand so that the event "
                "fires (a Late War card, so all plays fall in Mid+Late War).",
                d["aldrich_ames"], "us", show_mode=False), "",
            ortega_section(d.get("ortega_us", []), d.get("ortega_response", []), d.get("endings", []),
                           d["star_wars"]["retrievals"]), "",
            "## OPEC and Alliance for Progress", "",
            vp_card_section("OPEC (USSR)", "OPEC (USSR, 3 Ops): the USSR gains 1 VP for each of Egypt, Iran, Libya, "
                            "Saudi Arabia, Iraq, the Gulf States and Venezuela it controls (cancelled by North Sea Oil, "
                            "when the event cannot trigger).", d["opec"]), "",
            vp_card_section("Alliance for Progress (US)", "Alliance for Progress (US, 3 Ops): the US gains 1 VP for "
                            "each battleground it controls in Central and South America (Mexico, Panama, Cuba, "
                            "Venezuela, Brazil, Chile, Argentina).", d["alliance_for_progress"]), "",
            kal_section(d["kal_007"]) + kal_ussr_section(d.get("kal_ussr", []), d.get("kal_aftermath", []),
                                                         d.get("endings", [])), "",
            red_scare_section(holdings, d["star_wars"]["retrievals"]), "",
            warsaw_section(d.get("warsaw_pact", [])), "",
            blockade_section(d.get("blockade"), d.get("player")), "",
            chernobyl_section(d.get("chernobyl", {}), d.get("endings", [])), "",
            rarely_evented_section(holdings), "",
            "## Every card: what each side does with it", "",
            census_table(holdings, d["games"], opponent=int(d.get("holdings_version", 1)) >= HOLDINGS_VERSION)]
    return _with_contents("\n".join(out)) + "\n"


def _reports(report_dir: str) -> List[Tuple[str, str, List[str]]]:
    """Every report in `report_dir`: (file, subject, lines). The subject is the title's: a network's
    name, or a player's id (`<network>~<search>`)."""
    out = []
    for f in sorted(os.listdir(report_dir)):
        if f.endswith(".md") and f != "README.md":
            lines = open(os.path.join(report_dir, f)).read().split("\n")
            out.append((f, re.sub(r"^# ", "", lines[0]).rsplit(": ", 1)[0], lines))
    return out


def _has_selfplay(lines: Sequence[str]) -> bool:
    return any(line.startswith(GAMES_LINE) for line in lines)


def link_leaks(report_dir: str = REPORT_DIR) -> None:
    """In every behaviour report, the line after its Games line that links the searched-leak censuses
    of what it reports on: for a network, each of its players' (the network under a search); for a
    player, its own when that is a report of its own. Rewritten whenever the index is, so a census
    written after the behaviour report -- or a behaviour report played after the census -- is linked.
    A report holding its census already (`--leak` with self-play) needs no link to itself."""
    reports = _reports(report_dir)
    leaks = [(f, subj) for f, subj, lines in reports if LEAK_HEADING in lines]
    for f, subj, lines in reports:
        if not _has_selfplay(lines):
            continue
        mine = [(lf, ls) for lf, ls in leaks if lf != f and (ls == subj or ls.startswith(subj + "~"))]
        kept = [line for line in lines if not line.startswith(LEAK_LINE)]
        if mine:
            at = next(i for i, line in enumerate(kept) if line.startswith(GAMES_LINE)) + 1
            links = ", ".join(f"[{'this player' if ls == subj else ls.split('~', 1)[1]}]({lf})" for lf, ls in mine)
            what = ("where this player loses" if all(ls == subj for _, ls in mine)
                    else "where this network loses under each search")
            kept.insert(at, f"{LEAK_LINE}{links} -- {what} (`tools/search_bank.py`'s leak census).")
        if kept != lines:
            open(os.path.join(report_dir, f), "w").write("\n".join(kept))


def write_index(report_dir: str = REPORT_DIR) -> None:
    """The directory's README: the behaviour reports, then the searched-leak reports; and every
    behaviour report's links to its leak reports (`link_leaks`)."""
    link_leaks(report_dir)
    reports = _reports(report_dir)
    rows = {kind: [f"* [{lines[0].lstrip('# ').strip()}]({f})" for f, _, lines in reports
                   if _has_selfplay(lines) == (kind == BEHAVIOUR)] for kind in (BEHAVIOUR, LEAK)}
    open(os.path.join(report_dir, "README.md"), "w").write(
        "# Per-checkpoint behaviour reports\n\nGenerated by `tools/scripts/checkpoint_report.py`: for one "
        "checkpoint, greedy self-play and from it what each side does with every card, Star Wars "
        "retrievals, and when and with what hand the USSR plays Five Year Plan and the US plays Aldrich Ames "
        "Remix; with `--leak`, first, the searched-leak census (where the player loses, by decision kind; "
        "`tools/search_bank.py`). The leaderboard links these.\n\n" + "\n".join(rows[BEHAVIOUR]) + "\n\n"
        "## Searched-leak reports\n\nThe census alone (`--games 0`), for a player with no behaviour report of "
        "its own: linked from its network's behaviour report, not from the leaderboard.\n\n"
        + "\n".join(rows[LEAK]) + "\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoints", nargs="+")
    src.add_argument("--index", action="store_true",
                     help="only rewrite the index and every behaviour report's links to its leak reports")
    src.add_argument("--players", nargs="+",
                     help="leaderboard player ids (leaderboard/players.json): the network registered for each, "
                          "played as the player plays -- under its search, if it has one")
    ap.add_argument("--games", type=int, default=16384,
                    help="self-play games; 0 plays none and writes the --leak census alone")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--seed", type=int, default=55_000)
    ap.add_argument("--load", action="store_true", help="rebuild the reports from the saved records")
    ap.add_argument("--workers", type=int, default=1,
                    help="processes playing batches in parallel (the same games and records as one); worth it "
                         "for a search player, whose playouts are single-threaded")
    ap.add_argument("--output-dir", default=REPORT_DIR)
    ap.add_argument("--data-dir", default=DATA_DIR, help="where the raw records go (and --load reads them)")
    ap.add_argument("--labels", nargs="+", default=None,
                    help="a name per checkpoint, for the title and the file name (default: run @ step); "
                         "needed for a checkpoint outside a run directory, such as an SWA or a soup")
    ap.add_argument("--notes", nargs="+", default=None,
                    help="a description per checkpoint, in place of its run's metadata.json description")
    ap.add_argument("--leak", nargs="+", default=None,
                    help="a searched-leak census per checkpoint (tools/search_bank.py leak's <out>.json, - for none): "
                         "it must be of this network (sha256) under this player; kept in the records, so --load "
                         "adds it to an existing report without replaying")
    a = ap.parse_args(argv)
    if a.index:
        write_index(a.output_dir)
        return 0
    require_fresh()
    # A player brings its network's file, its search and its description, all from the registry.
    agents: List[Optional[str]] = []
    if a.players:
        board = load_leaderboard()
        a.checkpoints, a.labels, notes = [], [], []
        for pid in a.players:
            if pid not in board.players:
                ap.error(f"{pid!r} is not a registered player")
            pl = board.players[pid]
            if pl["network"] is None:
                ap.error(f"{pid!r} is a bot, not a network")
            net = board.networks[str(pl["network"])]
            path = data_path(net["file"])
            if _sha(path) != net["sha256"]:
                ap.error(f"{path} is not the file registered for {pl['network']} (sha256 differs)")
            spec = player_spec(board, pid)
            a.checkpoints.append(path)
            a.labels.append(pid)
            greedy = isinstance(spec, Policy) and spec.temperature <= 0.05
            notes.append(pl["description"] or (net["description"] if greedy else
                         f"{net['description'].rstrip('.')}. Played under its {kind_of(spec)} search: `{pid}`."))
            agents.append(None if greedy else load_spec(spec, path))
        a.notes = a.notes or notes
    else:
        agents = [None] * len(a.checkpoints)
    if any(x and len(x) != len(a.checkpoints) for x in (a.labels, a.notes, a.leak)):
        ap.error("--labels, --notes and --leak need one entry per checkpoint")
    leaks: List[Optional[Dict[str, Any]]] = [None if not a.leak or f == "-" else json.load(open(f))
                                             for f in (a.leak or a.checkpoints)]
    for k, lk in enumerate(leaks):
        why = check_leak(lk, a.checkpoints[k], agents[k]) if lk is not None else None
        if why:
            ap.error(f"--leak {(a.leak or [])[k]}: {why}")
    if a.games <= 0 and not a.load and not any(leaks):
        ap.error("--games 0 writes the --leak census alone; give one")
    os.makedirs(a.output_dir, exist_ok=True)
    os.makedirs(a.data_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for k, path in enumerate(a.checkpoints):
        label = a.labels[k] if a.labels else None
        note = a.notes[k] if a.notes else None
        stem = re.sub(r"[^A-Za-z0-9.+-]+", "_", label).strip("_") if label else _label(path)[2]
        dump = os.path.join(a.data_dir, f"{stem}.json")
        merged = checkpoint_merged_influence(path)
        model = NeuralAgent.from_checkpoint(path, device=str(dev)).model
        feats = model_obs_features(model)
        want = _identity(path, agents[k])
        kept_leak: Optional[Dict[str, Any]] = None
        if not a.load and os.path.exists(dump):
            # Checked before playing: a stem names one network, and records of another under the same
            # stem are refused rather than overwritten hours later.
            old = _read_record(dump)
            had = old.get("identity")
            if isinstance(had, dict) and had.get("model_sha256") != want["model_sha256"]:
                raise SystemExit(f"{dump} holds the records of another network (sha256 "
                                 f"{str(had.get('model_sha256'))[:12]}, this one {str(want['model_sha256'])[:12]}): "
                                 f"pick another --labels name, or move the file aside")
            kept_leak = old.get("leak")
            why = check_leak(kept_leak, path, agents[k]) if kept_leak is not None else None
            if why:
                raise SystemExit(f"{dump} holds a searched-leak census of something else ({why}); move the file aside")
        if a.load:
            d = _read_record(dump)
            why = _identity_mismatch(dump, d, want)
            if why:
                raise SystemExit(why)
            if d["games"] and "setups" not in d:   # records from before the setup section: replay the setups
                d["setups"] = play_setups(model, merged, int(d["games"]), int(d["seed"]), int(d["batch"]))
                _write_record(dump, d)
            if d["games"] and "endings" not in d:  # ... and before the endings section: replay the games
                d["endings"] = play_endings(model, merged, int(d["games"]), int(d["seed"]), int(d["batch"]))
                _write_record(dump, d)
        elif a.games <= 0:
            if os.path.exists(dump):
                raise SystemExit(f"{dump} exists: --load adds the census to its records")
            d = {"games": 0, "seed": a.seed, "batch": a.batch,
                 "player": a.labels[k] if agents[k] is not None else None, "identity": want}
        else:
            agent_spec = agents[k]
            player = a.labels[k] if agent_spec is not None else None
            if agent_spec is not None and merged:
                raise SystemExit(f"{path}: a search picks moves in the E4 view; this checkpoint plays E4.1")
            if a.workers > 1:
                # Each worker's OpenMP pool shares the machine's cores rather than claiming all of them.
                os.environ.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 1) // a.workers)))
                d = play_parallel(path, agent_spec, player, merged, a.games, a.seed, a.batch, a.workers)
            else:
                agent = load_agent(agent_spec, device=dev) if agent_spec is not None else None
                d = play(model, merged, a.games, a.seed, a.batch, agent=agent, player=player)
            d["identity"] = want
            if leaks[k] is None and kept_leak is not None:
                # The searched-leak census these records held (`--games 0 --leak`): a rerun keeps it.
                d["leak"] = kept_leak
            _write_record(dump, d)
        if leaks[k] is not None:
            d["leak"] = leaks[k]
            _write_record(dump, d)
        md = report(path, d, merged, feats, label, note)
        out = os.path.join(a.output_dir, f"{stem}.md")
        with open(out, "w", encoding="utf-8") as f:
            f.write(md)
        print(f"{path} -> {out}", flush=True)
    if os.path.abspath(a.output_dir) == os.path.abspath(REPORT_DIR):
        write_index()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
