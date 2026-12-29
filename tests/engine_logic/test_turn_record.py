"""P65 (owner, 2026-12-14, "Level 1"): the turn record holds the turn's public engine micro-actions, in order.

Checked against the decision stream itself on random games stepped one micro-action at a time (no auto-advance,
every die its own step): each step's entry as the engine applied it -- the headline's two cards only at the
reveal, the dice realized in their forced form, the three handler draws after their step -- with the raw facts
(both sides' influence before and after in the country it points at; DEFCON and VP after); nothing for the setup
or the turn's cleanup; cleared at each turn's start. Plus overflow, the save round trip, and the observation
block (opt-in: without the bit the observation is unchanged).
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
import ts_engine as ts

SELECT_CARD, POINT_NODE, ROLL_DIE = 1, 5, 7
COUP, REALIGN, WAR, OLYMPICS, SUMMIT, CLEANUP = 1, 2, 4, 5, 6, 8
FIVE_YEAR_PLAN, GRAIN_SALES, TERRORISM = 5, 67, 92
DRAWERS = {FIVE_YEAR_PLAN, GRAIN_SALES, TERRORISM}
EAGLE_BEAR_LANDED_DISCARD = 250   # card_ids: the turn-end discard's resolving id, not a card
EUROPE_SCORING, DUCK_AND_COVER = 2, 4
HANDS = {"US": (2, 3), "USSR": (4, 5)}
Entry = Tuple[int, ...]


def _who(p: ts.Player) -> int:
    return int(p)


def _dice(post: Dict[str, Any]) -> Tuple[int, int, int]:
    """The rolled die in its forced form, and the roller."""
    r = post["last_roll"]
    d1, d2 = int(r["roll1"]), int(r["roll2"])
    if int(r["type"]) == REALIGN and int(r["roller"]) == int(ts.Player.USSR):
        d1, d2 = d2, d1
    return d1, d2, int(r["roller"])


def _expected(pre: ts.GameState, pre_d: Dict[str, Any], ma: Any, post: ts.GameState,
              post_d: Dict[str, Any]) -> Optional[List[Entry]]:
    """The entries a step must write (None: the record was cleared or the step writes nothing by rule)."""
    c = pre.ctx()
    chance = c.decision_player == ts.Player.NONE and c.decision_type == ts.DecisionType.ROLL_DIE
    if pre.current_phase == ts.Phase.SETUP or int(post.turn) != int(pre.turn) or \
            (chance and int(c.pending_roll_type) == CLEANUP) or \
            int(c.resolving_card) == EAGLE_BEAR_LANDED_DISCARD:
        return None
    card = int(c.resolving_card) or int(c.pending_op_card)
    tail = (int(post.defcon), int(post.victory_points))

    def facts(country: int) -> Tuple[int, ...]:
        if country < 0:
            return (-1, 0, 0, 0, 0)
        return (country, pre_d["us_influence"][country], pre_d["ussr_influence"][country],
                post_d["us_influence"][country], post_d["ussr_influence"][country])

    if (pre.current_phase == ts.Phase.HEADLINE and int(pre.headline_stage) == 0 and card == 0
            and c.decision_type == ts.DecisionType.SELECT_CARD):
        if post.current_phase == ts.Phase.HEADLINE and int(post.headline_stage) == 0:
            return []
        first = ts.Player.US if c.decision_player == ts.Player.USSR else ts.Player.USSR
        first_card = int(pre.headline_us_card if first == ts.Player.US else pre.headline_ussr_card)
        return [(SELECT_CARD, first_card, 0, 0, _who(first), 0) + facts(-1) + tail,
                (SELECT_CARD, int(ma.primary_id), int(ma.secondary_id), int(ma.flags) & 0xE0,
                 _who(c.decision_player), 0) + facts(-1) + tail]
    if chance:
        d1, d2, roller = _dice(post_d)
        country = int(c.roll_target) if int(c.pending_roll_type) in (COUP, REALIGN, WAR) and int(c.roll_target) < 84 \
            else -1
        return [(ROLL_DIE, d1, d2, 0, roller, card) + facts(country) + tail]
    country = int(ma.primary_id) if (c.decision_type == ts.DecisionType.POINT_NODE and
                                     int(ma.decision_type) == POINT_NODE and int(ma.primary_id) < 84) else -1
    return [(int(ma.decision_type), int(ma.primary_id), int(ma.secondary_id), int(ma.flags) & 0xE0,
             _who(c.decision_player), card) + facts(country) + tail]


def _random_game(seed: int, stats: Dict[str, int], max_steps: int = 4000) -> None:
    rng = random.Random(seed)
    s = ts.GameState()
    ts.Engine.init_game(s, seed)
    for _ in range(max_steps):
        if ts.Engine.is_terminal(s):
            return
        c = s.ctx()
        pre, pre_d = s.clone(), s.to_save_dict()
        before = list(s.turn_record())
        if c.decision_player == ts.Player.NONE and c.decision_type == ts.DecisionType.ROLL_DIE:
            ma = ts.MicroAction(ts.DecisionType.ROLL_DIE, 0, 0, 0)
            assert ts.Engine.try_step(s, ma, False)
        else:
            legal = np.flatnonzero(np.asarray(ts.Engine.get_flat_action_mask(s, False, False)))
            flat = int(legal[rng.randrange(len(legal))])
            ma = ts.decode_flat_action(s, flat)
            assert ts.Engine.try_step_flat(s, flat, False)
        post_d = s.to_save_dict()
        after = list(s.turn_record())
        # The record stores influence in 7 bits, capped: no game may reach the cap (so it is never met silently).
        assert max(post_d["us_influence"] + post_d["ussr_influence"]) < ts.TURN_RECORD_INFLUENCE_CAP, seed
        want = _expected(pre, pre_d, ma, s, post_d)
        if want is None:
            assert after == [] or after == before, "a step that ends the turn writes nothing"
            if int(s.turn) != int(pre.turn) and int(s.turn) <= 10:
                assert after == [] and not s.turn_record_overflow, "cleared at the turn's start"
            continue
        assert after[:len(before)] == before, "entries are only appended"
        new = after[len(before):]
        assert new[:len(want)] == want, (seed, int(s.turn), new[:len(want)], want)
        for e in new[len(want):]:                       # the handler's draws, as card choices
            assert e[0] == SELECT_CARD and e[5] in DRAWERS and e[6] == -1, e
            loc_pre, loc_post = pre_d["card_locations"][e[1]], post_d["card_locations"][e[1]]
            assert loc_pre in HANDS["US"] + HANDS["USSR"] and loc_post != loc_pre, e
            stats["draws"] += 1
        stats["entries"] += len(new)
        if want and want[0][0] == ROLL_DIE and want[0][6] >= 0:
            r = post_d["last_roll"]
            if int(r["type"]) == COUP and not r["success"]:
                stats["failed coups"] += 1
            if int(r["type"]) == REALIGN and want[0][7:9] == want[0][9:11]:
                stats["realignments that moved nothing"] += 1


def test_the_record_is_the_public_decision_stream() -> None:
    stats: Dict[str, int] = {"entries": 0, "draws": 0, "failed coups": 0, "realignments that moved nothing": 0}
    for seed in range(1, 151):
        _random_game(seed, stats)
    assert stats["entries"] > 20000 and stats["draws"] > 0, stats
    assert stats["failed coups"] > 0 and stats["realignments that moved nothing"] > 0, stats


def _to_headline(seed: int) -> ts.GameState:
    s = ts.GameState()
    ts.Engine.init_game(s, seed)
    while s.current_phase == ts.Phase.SETUP:
        legal = np.flatnonzero(np.asarray(ts.Engine.get_flat_action_mask(s, False, False)))
        ts.Engine.step_flat(s, int(legal[0]))
    assert s.current_phase == ts.Phase.HEADLINE
    return s


def test_the_headline_is_written_only_at_the_reveal() -> None:
    s = _to_headline(3)
    assert s.turn_record() == [], "the setup is not recorded"
    first = s.ctx().decision_player
    legal = np.flatnonzero(np.asarray(ts.Engine.get_flat_action_mask(s, False, False)))
    a = int(legal[0])
    first_card = int(ts.decode_flat_action(s, a).primary_id)
    ts.Engine.step_flat(s, a)
    assert s.turn_record() == [], "the first choice is not public"
    second = s.ctx().decision_player
    legal = np.flatnonzero(np.asarray(ts.Engine.get_flat_action_mask(s, False, False)))
    b = int(legal[-1])
    second_card = int(ts.decode_flat_action(s, b).primary_id)
    ts.Engine.step_flat(s, b)
    rec = s.turn_record()
    assert [(e[0], e[1], e[4]) for e in rec[:2]] == [(SELECT_CARD, first_card, int(first)),
                                                    (SELECT_CARD, second_card, int(second))]


def test_a_failed_coup_and_a_failed_realignment_carry_their_dice() -> None:
    """Forced dice: a coup on a country it cannot break and a realignment that moves nothing are still entries,
    on the die, with the country's influence unchanged."""
    for seed in range(1, 200):
        s = _to_headline(seed)
        rng = random.Random(seed)
        found: Dict[int, Entry] = {}
        for _ in range(3000):
            if ts.Engine.is_terminal(s) or int(s.turn) > 3:
                break
            c = s.ctx()
            if c.decision_player == ts.Player.NONE and c.decision_type == ts.DecisionType.ROLL_DIE:
                roll = int(c.pending_roll_type)
                if roll == COUP:
                    ts.Engine.step(s, ts.MicroAction(ts.DecisionType.ROLL_DIE, 1, 0, 0))   # a 1 breaks nothing big
                elif roll == REALIGN:
                    ts.Engine.step(s, ts.MicroAction(ts.DecisionType.ROLL_DIE, 1, 6, 0))   # the opponent's 6 wins
                else:
                    ts.Engine.step(s, ts.MicroAction(ts.DecisionType.ROLL_DIE, 0, 0, 0))
                if roll in (COUP, REALIGN) and s.turn_record():
                    e = s.turn_record()[-1]
                    if e[0] == ROLL_DIE and e[7:9] == e[9:11]:
                        found.setdefault(roll, e)
                continue
            legal = np.flatnonzero(np.asarray(ts.Engine.get_flat_action_mask(s, False, False)))
            ts.Engine.step_flat(s, int(legal[rng.randrange(len(legal))]))
        if len(found) == 2:
            coup, realign = found[COUP], found[REALIGN]
            assert coup[1] == 1 and coup[6] >= 0
            assert realign[6] >= 0 and 1 <= realign[1] <= 6 and 1 <= realign[2] <= 6
            return
    raise AssertionError("no seed in 1..199 has both")


def _entry_bytes(primary: int, country: int, defcon: int, vp: int) -> List[int]:
    """A US SELECT_CARD entry's 9 bytes (TurnRecordEntry's layout)."""
    payload = primary | ((country & 0x7F) << 46) | ((defcon & 0x7) << 53) | ((vp & 0x3F) << 56)
    return [SELECT_CARD | (1 << 3)] + [(payload >> (8 * k)) & 0xFF for k in range(8)]


def _full_record_save(s: ts.GameState) -> Dict[str, Any]:
    d = s.to_save_dict()
    row = _entry_bytes(1, 127, int(s.defcon), int(s.victory_points))
    d["turn_record"] = {"entries": [row] * int(ts.TURN_RECORD_CAPACITY), "overflow": 0}
    return d


def test_a_saved_entry_decodes_field_by_field() -> None:
    s = _to_headline(5)
    d = s.to_save_dict()
    d["turn_record"] = {"entries": [_entry_bytes(23, 7, 3, -5)], "overflow": 0}
    rec = ts.state_from_save_dict(d).turn_record()
    assert rec == [(SELECT_CARD, 23, 0, 0, int(ts.Player.US), 0, 7, 0, 0, 0, 0, 3, -5)]


def test_a_full_record_stops_for_the_turn_and_says_so() -> None:
    s = _to_headline(5)
    full = ts.state_from_save_dict(_full_record_save(s))
    assert len(full.turn_record()) == ts.TURN_RECORD_CAPACITY and not full.turn_record_overflow
    drops = ts.turn_record_overflow_drops()
    legal = np.flatnonzero(np.asarray(ts.Engine.get_flat_action_mask(full, False, False)))
    ts.Engine.step_flat(full, int(legal[0]))
    ts.Engine.step_flat(full, int(np.flatnonzero(np.asarray(ts.Engine.get_flat_action_mask(full, False, False)))[0]))
    assert full.turn_record_overflow, "the reveal's two entries do not fit"
    assert len(full.turn_record()) == ts.TURN_RECORD_CAPACITY
    assert ts.turn_record_overflow_drops() >= drops + 2
    feat = int(ts.OBS_FEATURE_TURN_RECORD)
    o = np.asarray(ts.extract_observation_features(full, ts.Player.US, feat))
    assert o[-1] == 1.0 and o[-2] == 1.0, "the observation shows the overflow and a full count"


def test_the_record_round_trips_through_a_save() -> None:
    s = _to_headline(7)
    rng = random.Random(7)
    while len(s.turn_record()) < 20:
        legal = np.flatnonzero(np.asarray(ts.Engine.get_flat_action_mask(s, False, False)))
        if s.ctx().decision_player == ts.Player.NONE:
            ts.Engine.step(s, ts.MicroAction(ts.DecisionType.ROLL_DIE, 0, 0, 0))
        else:
            ts.Engine.step_flat(s, int(legal[rng.randrange(len(legal))]))
        assert not ts.Engine.is_terminal(s)
    back = ts.state_from_save_json(s.to_save_json())
    assert back.turn_record() == s.turn_record()
    assert back.raw_bytes() == s.raw_bytes() or back.to_save_json() == s.to_save_json()


def _at_the_landed_discard(holder: ts.Player) -> ts.GameState:
    """`holder`, alone on box 6, asked to discard at the turn's end while it holds a scoring card."""
    s = _to_headline(7)
    rng = random.Random(7)
    while s.current_phase != ts.Phase.ACTION_ROUND or len(s.turn_record()) < 20:
        legal = np.flatnonzero(np.asarray(ts.Engine.get_flat_action_mask(s, False, False)))
        ts.Engine.step_flat(s, int(legal[rng.randrange(len(legal))]))
        assert not ts.Engine.is_terminal(s)
    for c in range(1, 111):
        if s.get_card_location(c) in (ts.hand_of(ts.Player.US), ts.hand_of(ts.Player.USSR)):
            s.set_card_location(c, ts.CardLocation.DISCARD_PILE)
    s.set_card_location(EUROPE_SCORING, ts.hand_of(holder))
    s.set_card_location(DUCK_AND_COVER, ts.hand_of(holder))
    s.us_space_track, s.ussr_space_track = (6, 5) if holder == ts.Player.US else (5, 6)
    c = s.ctx()
    c.decision_player = holder
    c.decision_type = ts.DecisionType.SELECT_CARD
    c.resolving_card = EAGLE_BEAR_LANDED_DISCARD
    c.allow_early_stop = 1
    return s


@pytest.mark.parametrize("holder", [ts.Player.US, ts.Player.USSR])
@pytest.mark.parametrize("discards", [True, False])
def test_a_game_lost_on_the_landed_discard_saves_and_loads(holder: ts.Player, discards: bool) -> None:
    """The turn does not advance when the held scoring card loses the game, so nothing clears the record: the discard
    was written with resolving card 250, kept in 7 bits as 122, and the loader refused the save (2026-12-29)."""
    s = _at_the_landed_discard(holder)
    before = s.turn_record()
    assert before
    ts.Engine.step(s, ts.MicroAction(ts.DecisionType.SELECT_CARD, DUCK_AND_COVER, 0, 0) if discards
                   else ts.MicroAction(ts.DecisionType.SELECT_CARD, 0, 0, ts.ACTION_FLAG_CONFIRM_DONE))
    assert ts.Engine.is_terminal(s) and int(s.victory_points) == (-20 if holder == ts.Player.US else 20)
    assert s.turn_record() == before, "the Eagle/Bear Landed discard is not written"
    assert ts.state_from_save_json(s.to_save_json()).to_save_json() == s.to_save_json()


def test_every_position_of_a_random_game_saves_and_loads() -> None:
    """Every position, the final one included. A move that ends the game by DEFCON is passed over while another is
    legal, so the games reach the late turns; the three listed seeds ended on the Eagle/Bear Landed discard with a
    scoring card held, whose save the loader refused (2026-12-29)."""
    for seed in [*range(60), 355, 804, 860]:
        rng = random.Random(seed)
        s = ts.GameState()
        ts.Engine.init_game(s, seed + 1)
        while True:
            saved = s.to_save_json()
            assert ts.state_from_save_json(saved).to_save_json() == saved, (seed, int(s.turn))
            if ts.Engine.is_terminal(s):
                break
            legal = [int(i) for i in np.flatnonzero(np.asarray(ts.Engine.get_flat_action_mask(s)))]
            rng.shuffle(legal)
            after = s
            for flat in legal:
                after = s.clone()
                ts.Engine.step_flat(after, flat)
                if not (ts.Engine.is_terminal(after) and int(after.defcon) == 1):
                    break
            s = after


def test_the_block_is_opt_in_and_reads_the_record() -> None:
    s = _to_headline(9)
    for _ in range(30):
        legal = np.flatnonzero(np.asarray(ts.Engine.get_flat_action_mask(s, False, False)))
        if s.ctx().decision_player == ts.Player.NONE:
            ts.Engine.step(s, ts.MicroAction(ts.DecisionType.ROLL_DIE, 0, 0, 0))
        else:
            ts.Engine.step_flat(s, int(legal[0]))
    rec = s.turn_record()
    assert rec
    bit = int(ts.OBS_FEATURE_TURN_RECORD)
    for p in (ts.Player.US, ts.Player.USSR):
        base = np.asarray(ts.extract_observation_features(s, p, 0))
        with_bit = np.asarray(ts.extract_observation_features(s, p, bit))
        assert len(with_bit) == len(base) + ts.OBS_TURN_RECORD_WIDTH == ts.obs_size_for(bit)
        assert np.array_equal(with_bit[:len(base)], base), "the base is unchanged"
        block = with_bit[len(base):]
        f = int(ts.OBS_TURN_RECORD_FIELDS)
        rows = block[:192 * f].reshape(192, f)
        assert rows[:len(rec), 0].tolist() == [1.0] * len(rec) and not rows[len(rec):].any()
        sign = 1 if p == ts.Player.US else -1
        for row, e in zip(rows, rec):
            assert row[1] == (0 if e[4] == 0 else (1 if e[4] == int(p) else -1))
            assert row[2:7].tolist() == [e[0], e[1], e[2], e[3], e[5]]
            assert row[7] == e[6]
            mine = (e[7], e[8], e[9], e[10]) if sign == 1 else (e[8], e[7], e[10], e[9])
            assert row[8:12].tolist() == pytest.approx([v / 10 for v in mine])
            assert row[12] == pytest.approx(e[11] / 5) and row[13] == pytest.approx(sign * e[12] / 20)
        assert block[-2] == pytest.approx(len(rec) / 192) and block[-1] == 0.0
