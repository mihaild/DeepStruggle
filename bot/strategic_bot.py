"""StrategicBot: High-level realistic strategic agent maintaining DEFCON-2 containment, realignments, and coups."""

import random
from typing import Dict, Any, Optional, Tuple, List
import os
import sys

try:
    import ts_engine
except ImportError:
    _root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _build = os.path.join(_root, "build")
    if os.path.exists(_build) and _build not in sys.path:
        sys.path.insert(0, _build)
    import ts_engine

from bot.base_bot import BaseBot


def _card_ids(*names: str) -> List[int]:
    """Card ids by name, read from the engine; an unknown name raises at import. The lists below were once
    bare ids from another numbering, so the US headlined the USSR's Blockade, Warsaw Pact and Suez Crisis."""
    by_name = {str(ts_engine.CardData.get_card_info(c)["name"]): c for c in range(1, 111)}
    return [by_name[n] for n in names]


#: Each side's preferred headlines, best first: its own Events (or neutral ones it gains from).
HEADLINE_PREFERENCE: Dict[str, List[int]] = {
    "USSR": _card_ids("Red Scare/Purge", "Socialist Governments", "Warsaw Pact Formed", "Vietnam Revolts",
                      "Southeast Asia Scoring", "Comecon", "Korean War", "Nasser", "Decolonization",
                      "Brezhnev Doctrine"),
    "US": _card_ids("Defectors", "NORAD", "Marshall Plan", "US/Japan Mutual Defense Pact", "Containment",
                    "Truman Doctrine", "Independent Reds", "John Paul II Elected Pope", "Tear Down this Wall"),
}

#: At DEFCON 2, cards whose Event lowers DEFCON when played (whoever's card it is, an opponent's card's Event
#: fires too), so playing one loses the game: Duck and Cover, “We Will Bury You” and KAL-007 lower it
#: outright, and Olympic Games lets the opponent boycott, which lowers it.
DEFCON_SUICIDE_CARDS: List[int] = _card_ids("Duck and Cover", "“We Will Bury You”",
                                            "Soviets Shoot Down KAL-007", "Olympic Games")


class StrategicBot(BaseBot):
    """High-level strategic agent prioritizing DEFCON-2 containment, coups, realignments, and Space Race safety."""

    def __init__(self, role: str, rng_seed: Optional[int] = None, name: Optional[str] = None):
        super().__init__(role, name=name)
        self.opp_role = "USSR" if self.role == "US" else "US"
        self.rng = random.Random(rng_seed)
        self.last_strategy: str = ""
        self.last_commentary: str = ""

    def _pick_op_mode(self, available: List[int], pending_ops: int,
                      mil_ops: int, defcon: int, ar: int) -> Tuple[int, str, str]:
        """Which Ops mode to spend a card on: 0 INFLUENCE, 1 COUP, 2 REALIGN.

        P17 asks for this at two different nodes -- the resolution node, for an ops-first play,
        and the deferred SELECT_OP_MODE that follows an event-first event -- so the choice lives
        here rather than at either of them. `available` is the list of Ops modes the mask allows,
        already translated out of whichever encoding the calling node uses.

        The realignment draw is taken only when realignment is actually on offer, so a card play
        consumes the same number of rng values as it did before the merge.
        """
        if 1 in available and mil_ops < defcon and ar == 1 and defcon >= 3:
            return (1,
                    "AR1 Coup: Fulfilling MilOps requirement and dropping DEFCON to 2.",
                    "Launching early Action Round Coup to secure MilOps and restrict DEFCON.")
        if 2 in available and self.rng.random() < 0.4:
            return (2,
                    f"Strategic Realignment: Using {pending_ops} Ops for Realignment rolls.",
                    "Initiating targeted realignment maneuvers to purge enemy influence.")
        if 0 in available:
            return (0,
                    f"Influence Placement: Deploying {pending_ops} Influence.",
                    f"Strengthening political networks with {pending_ops} Influence.")
        if not available:
            raise ValueError("_pick_op_mode called with no Ops mode on offer")
        chosen = available[0]
        return chosen, f"Mode {chosen}", "Executing mode."

    def select_action(self, state: Dict[str, Any], legal_actions: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        action_dict, strat, comm = self.choose_action(state, legal_actions)
        self.last_strategy = strat
        self.last_commentary = comm
        return action_dict

    def choose_action(self, state_dict: Dict[str, Any], legal_actions: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], str, str]:
        d_type = legal_actions.get("decision_type", 0)
        valid_ids = legal_actions.get("valid_ids", [])
        allow_early_stop = legal_actions.get("allow_early_stop", False)
        ctx = state_dict.get("decision_context", {})
        self.require_player_decision(d_type)

        if not valid_ids:
            # The engine guarantees CONFIRM_DONE is legal whenever no other action is (its own
            # anti-deadlock fallback), regardless of allow_early_stop. This used to answer an
            # empty SELECT_CARD with card 0 and no flag, an illegal action.
            return self.confirm_done(d_type), "Confirm Done", "Passing."

        phase = state_dict.get("phase", state_dict.get("current_phase", 0))
        ar = state_dict.get("action_round", 0)
        defcon = state_dict.get("defcon", 5)
        vp = state_dict.get("victory_points", 0)
        mil_ops = state_dict.get("mil_ops", {}).get(self.role, 0)
        space_used = state_dict.get("space_turns_used", {}).get(self.role, 0)

        # 1. SELECT_CARD
        if d_type == 1:
            res_card = ctx.get("resolving_card", 0)

            # Event sub-decisions (e.g. Blockade discard, Eagle/Bear Has Landed)
            if res_card > 0:
                if res_card == 250:  # Eagle/Bear Has Landed (Box 6) turn-end discard
                    opp_cards = [
                        cid
                        for cid in valid_ids
                        if cid > 0 and ts_engine.CardData.get_card_info(cid).get("side") == self.opp_role
                    ]
                    if opp_cards:
                        chosen = opp_cards[0]
                        c_name = ts_engine.CardData.get_card_name(chosen)
                        strat = f"Eagle/Bear Has Landed Privilege (Box 6): Discarding enemy card #{chosen} '{c_name}' at turn end."
                        comm = f"Utilizing our Eagle/Bear Has Landed advantage to safely discard enemy card '{c_name}'."
                        return {"decision_type": d_type, "primary_id": chosen, "secondary_id": 0, "flags": 0}, strat, comm
                    elif allow_early_stop:
                        strat = "Eagle/Bear Has Landed Privilege (Box 6): Retaining current hand (passing discard)."
                        comm = "Our hand is strategically solid; no discard necessary."
                        return {"decision_type": d_type, "primary_id": 0, "secondary_id": 0, "flags": 128}, strat, comm

                if res_card == 10:  # Blockade
                    three_ops = [
                        cid
                        for cid in valid_ids
                        if cid > 0 and ts_engine.CardData.get_card_info(cid).get("ops", 0) >= 3
                    ]
                    if three_ops:
                        chosen = three_ops[0]
                        c_name = ts_engine.CardData.get_card_name(chosen)
                        strat = f"Blockade Defense: Discarding #{chosen} '{c_name}' (3 Ops) to preserve West Germany."
                        comm = f"Berlin is the frontier of liberty. We sacrifice '{c_name}' to break the blockade."
                        return {"decision_type": d_type, "primary_id": chosen, "secondary_id": 0, "flags": 0}, strat, comm
                    elif allow_early_stop:
                        strat = "Blockade Concession: Refusing / unable to discard 3-Ops card; allowing influence removal."
                        comm = "We cannot afford the operational sacrifice at this time."
                        return {"decision_type": d_type, "primary_id": 0, "secondary_id": 0, "flags": 128}, strat, comm

                chosen = valid_ids[0]
                return {"decision_type": d_type, "primary_id": chosen, "secondary_id": 0, "flags": 0}, f"Event Sub-selection #{chosen}", "Resolving event card requirements."

            # Setup phase
            if phase == 0:
                chosen = valid_ids[0]
                strat = f"Setup: Placing initial influence card #{chosen}."
                comm = "Fortifying our historical ideological bastions."
                return {"decision_type": d_type, "primary_id": chosen, "secondary_id": 0, "flags": 0}, strat, comm

            # Headline phase
            if phase == 1:
                scoring_cards = [
                    cid
                    for cid in valid_ids
                    if 1 <= cid <= 110 and ts_engine.CardData.get_card_info(cid).get("is_scoring", False)
                ]
                preferred = [cid for cid in HEADLINE_PREFERENCE.get(self.role, []) if cid in valid_ids]
                if preferred:
                    chosen = preferred[0]
                    c_name = ts_engine.CardData.get_card_name(chosen)
                    strat = f"Headline Strategy: Deploying '{c_name}' (#{chosen}) for maximum initiative."
                    comm = f"Broadcasting our doctrine to the world: '{c_name}'."
                elif scoring_cards and ((self.role == "USSR" and vp < 0) or (self.role == "US" and vp > 0)):
                    chosen = scoring_cards[0]
                    c_name = ts_engine.CardData.get_card_name(chosen)
                    strat = f"Headline Scoring: Resolving '{c_name}' while we maintain regional lead."
                    comm = f"Harvesting victory points before the enemy can respond: '{c_name}'."
                else:
                    friendly = [
                        cid
                        for cid in valid_ids
                        if 1 <= cid <= 110 and ts_engine.CardData.get_card_info(cid).get("side") == self.role
                    ]
                    chosen = friendly[0] if friendly else valid_ids[0]
                    c_name = ts_engine.CardData.get_card_name(chosen) if 1 <= chosen <= 110 else f"#{chosen}"
                    strat = f"Headline Card: Playing #{chosen} '{c_name}'."
                    comm = f"Opening the turn with '{c_name}'."

                return {"decision_type": d_type, "primary_id": chosen, "secondary_id": 0, "flags": 0}, strat, comm

            # Action Round Selection - Avoid DEFCON suicide cards when DEFCON == 2
            suicide_cards = DEFCON_SUICIDE_CARDS if defcon == 2 else []

            safe_cards = [cid for cid in valid_ids if cid not in suicide_cards]
            pool = safe_cards if safe_cards else valid_ids

            scoring = [
                cid
                for cid in pool
                if 1 <= cid <= 110 and ts_engine.CardData.get_card_info(cid).get("is_scoring", False)
            ]
            if scoring:
                chosen = scoring[0]
                c_name = ts_engine.CardData.get_card_name(chosen)
                strat = f"Scoring Round: Auditing regional dominance with #{chosen} '{c_name}'."
                comm = f"Executing regional scoring card '{c_name}'."
                return {"decision_type": d_type, "primary_id": chosen, "secondary_id": 0, "flags": 0}, strat, comm

            best_card = pool[0]
            best_score = -999
            for cid in pool:
                info = ts_engine.CardData.get_card_info(cid) if 1 <= cid <= 110 else {}
                ops = info.get("ops", 1)
                side = info.get("side", "neutral")
                score = ops * 10
                if side == self.role:
                    score += 15
                elif side == "neutral":
                    score += 5
                else:
                    if space_used == 0:
                        score += 8
                    else:
                        score -= 15
                if score > best_score:
                    best_score = score
                    best_card = cid

            c_name = ts_engine.CardData.get_card_name(best_card) if 1 <= best_card <= 110 else f"#{best_card}"
            strat = f"Action Round {ar}: Selected card #{best_card} '{c_name}'."
            comm = f"Playing '{c_name}' to advance our strategic objectives."
            return {"decision_type": d_type, "primary_id": best_card, "secondary_id": 0, "flags": 0}, strat, comm

        # 2. SELECT_PLAY_MODE
        elif d_type == 2:
            card_id = ctx.get("pending_op_card", 0)
            card_info = ts_engine.CardData.get_card_info(card_id) if 1 <= card_id <= 110 else {}
            card_side = card_info.get("side", "neutral")
            card_ops = int(card_info.get("ops", 1))
            is_scoring = card_info.get("is_scoring", False)
            card_name = card_info.get("name", f"Card #{card_id}")

            if is_scoring:
                return {"decision_type": d_type, "primary_id": 0, "secondary_id": 0, "flags": 0}, f"Scoring Event '{card_name}'", "Resolving scoring event."

            # Hostile card -> send to Space if available (P17: SPACE moved from 2 to 1)
            if card_side == self.opp_role and 1 in valid_ids:
                strat = f"Space Race Disposal: Discarding hostile card '{card_name}' to space track."
                comm = f"Neutralizing enemy card '{card_name}' into our space program."
                # No die in the action: the engine rolls the Space Race from its own RNG.
                return {"decision_type": d_type, "primary_id": 1, "secondary_id": 0, "flags": 0}, strat, comm

            # Friendly powerful permanent event
            if 0 in valid_ids and card_side == self.role and (card_info.get("one_time", False) or card_ops >= 3):
                strat = f"Event Play: Triggering '{card_name}'."
                comm = f"Activating historical event: '{card_name}'!"
                return {"decision_type": d_type, "primary_id": 0, "secondary_id": 0, "flags": 0}, strat, comm

            # P17 folded the Ops mode into this node, so the mode is chosen here for an
            # ops-first play. Picking an OPS_* resolution on an opponent card is the ops-first
            # branch this bot used to choose at the retired CHOOSE_TIMING_BRANCH.
            ops_modes = [r - 2 for r in (2, 3, 4) if r in valid_ids]
            if not ops_modes:
                # No Ops resolution on offer (only the Event or the Space Race): the first legal one.
                chosen = valid_ids[0]
                return ({"decision_type": d_type, "primary_id": chosen, "secondary_id": 0, "flags": 0},
                        f"Play mode {chosen}", f"Resolving '{card_name}'.")
            mode, strat, comm = self._pick_op_mode(
                ops_modes, card_ops, mil_ops, defcon, ar)
            return {"decision_type": d_type, "primary_id": 2 + mode, "secondary_id": 0, "flags": 0}, strat, comm

        # 4. SELECT_OP_MODE -- now only the deferred node that follows an event-first event.
        elif d_type == 4:
            mode, strat, comm = self._pick_op_mode(
                valid_ids, ctx.get("pending_ops_value", 0), mil_ops, defcon, ar)
            return {"decision_type": d_type, "primary_id": mode, "secondary_id": 0, "flags": 0}, strat, comm

        # 5. POINT_NODE
        elif d_type == 5:
            # Setup priorities
            if phase == 0:
                if self.role == "USSR":
                    for nid in valid_ids:
                        c_name = ts_engine.MapData.get_country_name(nid)
                        if c_name in ("East Germany", "Poland"):
                            return {"decision_type": d_type, "primary_id": nid, "secondary_id": 0, "flags": 0}, f"Setup {c_name}", f"Fortifying {c_name}."
                elif self.role == "US":
                    for nid in valid_ids:
                        c_name = ts_engine.MapData.get_country_name(nid)
                        if c_name in ("West Germany", "Italy"):
                            return {"decision_type": d_type, "primary_id": nid, "secondary_id": 0, "flags": 0}, f"Setup {c_name}", f"Fortifying {c_name}."

            best_id = valid_ids[0]
            best_val = -999
            for nid in valid_ids:
                if nid >= 84:
                    continue
                c_info = ts_engine.MapData.get_country_info(nid)
                stab = c_info.get("stability", 1)
                is_bg = c_info.get("battleground", False)
                val = (100 if is_bg else 30) - stab * 5
                if val > best_val:
                    best_val = val
                    best_id = nid

            c_name = ts_engine.MapData.get_country_name(best_id) if best_id < 84 else f"#{best_id}"
            strat = f"Strategic Target: Targeting {c_name} (ID {best_id})."
            comm = f"Concentrating resources on {c_name}."
            return {"decision_type": d_type, "primary_id": best_id, "secondary_id": 0, "flags": 0}, strat, comm

        # 6. CHOOSE_BRANCH, the one player decision left.
        chosen = valid_ids[0]
        return {"decision_type": d_type, "primary_id": chosen, "secondary_id": 0, "flags": 0}, f"Branch {chosen}", "Choosing branch."
