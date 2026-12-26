"""keyedev: each chance event keyed by itself (bindings/keyed_chance.hpp, namespace `ev`; the owner, 2026-12-16).

A die is keyed by (world key, roll kind, the event's own fields, turn, occurrence this turn) -- never the card or
Ops of a coup, the steps left or the action round; every random pick (Five Year Plan, Terrorism, Grain Sales, Our
Man in Tehran, Ask Not) takes the candidate of lowest priority hash(world key, event, turn, occurrence, card),
named through the engine's pick hook (engine/include/ts/chance.hpp); a deal deals the top cards of each deck
segment by one priority per (world, deal epoch, card) and splits them by a second. The hook's own guards -- set
only around one keyed step on its thread, cleared on every exit, never seen by plain steps beside it, the draw
still advancing rng_state as before -- are held here too. The tests hold it to what the owner asked:
no two distinct events of a game share a key, every die / pick / deal has exactly the law of the plain stream
across world keys, the same card is taken whenever both continuations hold it, and a single continuation plays
the plain game distribution.
"""
from __future__ import annotations

import collections
import copy
import itertools
import math
import random
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pytest
import ts_engine as ts

from bindings.ts_env import legal_mask

M64 = (1 << 64) - 1
GRAIN_SALES, FIVE_YEAR_PLAN, TERRORISM = 67, 5, 92
PICK_EVENTS = (FIVE_YEAR_PLAN, TERRORISM, GRAIN_SALES)
HAND = {ts.Player.US: (ts.CardLocation.HAND_US_KNOWN, ts.CardLocation.HAND_US_UNKNOWN),
        ts.Player.USSR: (ts.CardLocation.HAND_USSR_KNOWN, ts.CardLocation.HAND_USSR_UNKNOWN)}


def _splitmix(state: int) -> int:
    z = (state + 0x9E3779B97F4A7C15) & M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
    return z ^ (z >> 31)


def _chi2_p(observed: np.ndarray, expected: np.ndarray, df: Optional[int] = None) -> float:
    """Upper tail of Pearson's chi-square (Wilson-Hilferty), enough to tell uniform from not."""
    stat = float(((observed - expected) ** 2 / expected).sum())
    k = observed.size - 1 if df is None else df
    z = ((stat / k) ** (1 / 3) - (1 - 2 / (9 * k))) / math.sqrt(2 / (9 * k))
    return 0.5 * math.erfc(z / math.sqrt(2))


def _hand(s: ts.GameState, side: Any) -> Set[int]:
    return {c for c in range(1, 111) if s.get_card_location(c) in HAND[side]}


class _Game:
    """A random-play game under keyedev, every step logged: the dice (event and key) and the picks."""

    def __init__(self, seed: int, world: int) -> None:
        self.s = ts.GameState()
        ts.Engine.init_game(self.s, seed)
        self.rnd = random.Random(seed)
        self.world = world
        self.dice: List[Tuple[Any, ...]] = []
        self.dice_keys: List[int] = []
        self.picks: List[Tuple[int, int, int]] = []

    def _step(self, action: int) -> bool:
        s = self.s
        ev = ts.keyedev_dice_event(s)
        if ev is not None:
            self.dice.append(ev)
            self.dice_keys.append(int(ts.keyedev_dice_key(s, self.world)))
        n0, turn = len(s.turn_record()), int(s.turn)
        occ = {e: int(ts.keyedev_pick_occurrence(s, e)) for e in PICK_EVENTS}
        took = ts.keyed_step(s, self.world, action, keyedev=True)
        if took and int(s.turn) == turn:
            seen: Set[int] = set()
            for e in s.turn_record()[n0 + 1:]:
                if e[0] == int(ts.DecisionType.SELECT_CARD) and e[5] in PICK_EVENTS and e[5] not in seen:
                    seen.add(e[5])           # one key per pick event and step (a second card is its next)
                    self.picks.append((e[5], turn, occ[e[5]]))
        return took

    def play(self, max_plies: int = 5000) -> "_Game":
        for _ in range(max_plies):
            if ts.Engine.is_terminal(self.s):
                break
            if self._step(-1):
                continue
            m = legal_mask(self.s, False, 0)
            assert self._step(int(self.rnd.choice(np.flatnonzero(m).tolist())))
        return self


def test_keyedev_is_exclusive_with_the_situation_packings() -> None:
    s = ts.GameState()
    ts.Engine.init_game(s, 1)
    with pytest.raises(ValueError, match="exclusive"):
        ts.keyed_step(s, 1, -1, keyed2=True, keyedev=True)
    with pytest.raises(ValueError, match="exclusive"):
        ts.RolloutBatch(keyedsym=True, keyedev=True)


@pytest.mark.parametrize("keyed2,keyedsym", [(False, False), (True, False), (False, True)])
def test_keyed_step_under_a_situation_packing_is_keyed_key_then_the_step(keyed2: bool, keyedsym: bool) -> None:
    """The situation modes are untouched: keyed_step is the old keyed_key followed by the step, bit for bit."""
    rnd = random.Random(5)
    a, b = ts.GameState(), ts.GameState()
    ts.Engine.init_game(a, 9)
    ts.Engine.init_game(b, 9)
    for _ in range(3000):
        if ts.Engine.is_terminal(a):
            break
        b = ts.keyed_key(b, 77, keyed2, keyedsym)
        if ts.keyed_step(a, 77, -1, keyed2=keyed2, keyedsym=keyedsym):
            assert ts.Engine.auto_advance_step(b, 1) == 1
        else:
            assert ts.Engine.auto_advance_step(b, 1) == 0
            act = int(rnd.choice(np.flatnonzero(legal_mask(a, False, 0)).tolist()))
            b = ts.keyed_key(b, 77, keyed2, keyedsym)
            assert ts.keyed_step(a, 77, act, keyed2=keyed2, keyedsym=keyedsym)
            assert ts.Engine.try_step_flat(b, act, False)
        assert bytes(a.raw_bytes()) == bytes(b.raw_bytes())


def test_no_two_chance_events_of_a_game_share_a_key() -> None:
    """Over 1,500 fuzzed games: every die's event (kind, roller, target, card, turn, occurrence) and key, and every
    pick's (event, turn, occurrence), is new within its game -- and every pick and deal was realised as planned."""
    ts.keyedev_reset_stats()
    collisions = repeats = 0
    for g in range(1500):
        game = _Game(g + 1, 1000 + g).play()
        collisions += len(game.dice) - len(set(game.dice)) + len(game.dice_keys) - len(set(game.dice_keys))
        collisions += len(game.picks) - len(set(game.picks))
        repeats += sum(1 for e in game.dice if e[5] > 0)
    st = ts.keyedev_stats()
    assert collisions == 0
    assert repeats > 100                     # events repeated within a turn do occur, and are told apart
    assert st["picks"] > 100 and st["deals"] > 1000
    assert st["stream_draws"] == 0 and st["deal_misses"] == 0


def _rolling(kind: Any, target: int, roller: Any, card: int = 0, ops: int = 3) -> ts.GameState:
    """A position about to roll a die: `kind` at `target` by `roller` (turn 4, AR 2)."""
    s = ts.GameState()
    ts.Engine.init_game(s, 3)
    saved: Dict[str, Any] = s.to_save_dict()
    saved.update(turn=4, action_round=2, phasing_player=int(roller), current_phase=int(ts.Phase.ACTION_ROUND))
    saved["ctx_stack"][0].update(decision_player=0, decision_type=int(ts.DecisionType.ROLL_DIE),
                                pending_roll=int(kind), roll_actor=int(roller), roll_target=target,
                                resolving_card=card, pending_op_card=card or 30, pending_ops_value=ops)
    return ts.state_from_save_dict(saved)


def test_an_overflowed_record_keys_by_every_member_and_no_padding() -> None:
    """With the turn record overflowed the key hashes the state: every member's bytes, never the padding between them
    (whatever the memory held before, so two equal states drew apart), nor the stream. The offsets are GameState's
    layout; a member added there does not compile in `state_hash` until it is named, and moves them here."""
    frame, overflow = 512, 3010
    padding = {87, 182, 183, 303, *range(472, 512), 3011, *range(3866, 3872), *range(3880, 3904)}
    for f in range(6):
        at = frame + 128 * f
        padding |= {*range(at + 10, at + 16), at + 81, *range(at + 84, at + 128)}
    stream = set(range(3872, 3880))
    s = _rolling(ts.RollType.SPACE_RACE, 255, ts.Player.US)
    raw = bytearray(bytes(s.raw_bytes()))
    assert len(raw) == 3904 and raw[overflow] == 0
    raw[overflow] = 1

    def key(b: bytearray) -> int:
        return int(ts.keyedev_dice_key(ts.state_from_raw_bytes(bytes(b)), 7))

    base = key(raw)
    unread = set()
    for i in range(len(raw)):
        if i == overflow:
            continue
        other = bytearray(raw)
        other[i] ^= 1
        if key(other) == base:
            unread.add(i)
    assert unread == padding | stream


def test_a_coup_keys_by_its_event_not_by_its_card_or_ops_and_a_repeat_rolls_afresh() -> None:
    iran = next(i for i in range(84) if ts.MapData.get_country_info(i)["name"] == "Iran")
    four = _rolling(ts.RollType.COUP, iran, ts.Player.US, ops=4)
    three = copy.deepcopy(four.to_save_dict())
    three["ctx_stack"][0].update(pending_ops_value=3, pending_op_card=12)
    three["action_round"] = 5
    three_s = ts.state_from_save_dict(three)
    assert ts.keyedev_dice_key(four, 7) == ts.keyedev_dice_key(three_s, 7)
    assert ts.keyedev_dice_key(four, 7) != ts.keyedev_dice_key(four, 8)
    # the coup rolled, its record entry written; the same coup again this turn is occurrence 1, a new key
    again = four.clone()
    assert ts.keyed_step(again, 7, -1, keyedev=True)
    c = again.ctx()
    c.decision_player, c.decision_type = ts.Player.NONE, ts.DecisionType.ROLL_DIE
    c.pending_roll_type, c.roll_actor, c.roll_target = ts.RollType.COUP, ts.Player.US, iran
    ev0, ev1 = ts.keyedev_dice_event(four), ts.keyedev_dice_event(again)
    assert ev0 is not None and ev1 is not None
    assert ev0[5] == 0 and ev1[5] == 1 and ev0[:5] == ev1[:5]
    assert ts.keyedev_dice_key(four, 7) != ts.keyedev_dice_key(again, 7)
    # a realignment there by the same side is another event: its own count, its own key
    c.pending_roll_type = ts.RollType.REALIGNMENT
    ev2 = ts.keyedev_dice_event(again)
    assert ev2 is not None and ev2[5] == 0


def test_a_repeated_coup_in_one_turn_rolls_afresh_in_play() -> None:
    """In fuzzed play: a die whose event repeats in the turn (occurrence > 0) never reuses the earlier one's key."""
    found = 0
    for g in range(400):
        game = _Game(g + 7, 50 + g).play()
        by_event: Dict[Tuple[Any, ...], List[int]] = collections.defaultdict(list)
        for e, k in zip(game.dice, game.dice_keys):
            if e[0] == int(ts.RollType.COUP):
                by_event[e[:5]].append(k)
        for keys in by_event.values():
            found += int(len(keys) > 1)
            assert len(set(keys)) == len(keys)
    assert found > 0


def test_each_die_is_uniform_across_worlds_and_independent_between_events() -> None:
    iran = next(i for i in range(84) if ts.MapData.get_country_info(i)["name"] == "Iran")
    a = _rolling(ts.RollType.COUP, iran, ts.Player.US)
    b = _rolling(ts.RollType.REALIGNMENT, iran, ts.Player.USSR)
    worlds = 20_000
    joint = np.zeros((6, 6))
    second = np.zeros(6)
    for w in range(worlds):
        ka, kb = int(ts.keyedev_dice_key(a, w)), int(ts.keyedev_dice_key(b, w))
        da, db = _splitmix(ka) % 6, _splitmix(kb) % 6
        joint[da, db] += 1
        second[_splitmix((kb + 0x9E3779B97F4A7C15) & M64) % 6] += 1    # the realignment's second die
    assert _chi2_p(joint.sum(1), np.full(6, worlds / 6)) > 1e-3
    assert _chi2_p(joint.sum(0), np.full(6, worlds / 6)) > 1e-3
    assert _chi2_p(second, np.full(6, worlds / 6)) > 1e-3
    expected = np.outer(joint.sum(1), joint.sum(0)) / worlds
    assert _chi2_p(joint.ravel(), expected.ravel(), df=25) > 1e-3
    # and the engine rolls what the key says
    for w in range(50):
        x = a.clone()
        assert ts.keyed_step(x, w, -1, keyedev=True)
        assert int(ts.state_to_dict(x)["last_die_roll"]) == 1 + _splitmix(int(ts.keyedev_dice_key(a, w))) % 6


def _harvest_pick(event: int, seed0: int = 1) -> Tuple[ts.GameState, int]:
    """A fuzzed position and the action whose step makes `event`'s random pick."""
    for g in range(seed0, seed0 + 20000):
        s = ts.GameState()
        ts.Engine.init_game(s, g)
        rnd = random.Random(g)
        for _ in range(5000):
            if ts.Engine.is_terminal(s):
                break
            pre, n0 = s.clone(), len(s.turn_record())
            if ts.keyed_step(s, g, -1, keyedev=True):
                act = -1
            else:
                act = int(rnd.choice(np.flatnonzero(legal_mask(s, False, 0)).tolist()))
                pre, n0 = s.clone(), len(s.turn_record())
                assert ts.keyed_step(s, g, act, keyedev=True)
            if int(s.turn) != int(pre.turn):
                continue
            new = s.turn_record()[n0 + 1:]
            picks = [e for e in new if e[0] == int(ts.DecisionType.SELECT_CARD) and e[5] in PICK_EVENTS]
            if len(picks) == 1 and picks[0][5] == event and len(_hand(pre, ts.Player.USSR)) >= 6:
                return pre, act
    raise AssertionError(f"no pick of {event}")


@pytest.mark.parametrize("event", [GRAIN_SALES, FIVE_YEAR_PLAN])
def test_a_random_pick_is_the_top_priority_card_and_uniform_across_worlds(event: int) -> None:
    """Grain Sales' draw (Five Year Plan's discard) against one fixed USSR hand, over 20,000 world keys: the card
    taken is always the candidate of lowest priority, and each candidate is taken at the uniform rate."""
    pre, act = _harvest_pick(event)
    n0, turn = len(pre.turn_record()), int(pre.turn)
    occ = int(ts.keyedev_pick_occurrence(pre, event))
    counts: Dict[int, int] = collections.Counter()
    worlds = 20_000
    taken: List[int] = []
    for w in range(worlds):
        x = pre.clone()
        assert ts.keyed_step(x, w, act, keyedev=True)
        card = next(e[1] for e in x.turn_record()[n0 + 1:]
                    if e[0] == int(ts.DecisionType.SELECT_CARD) and e[5] == event)
        counts[card] += 1
        taken.append(card)
    cands = sorted(counts)       # every candidate is taken somewhere in 20,000 worlds
    assert set(cands) <= _hand(pre, ts.Player.USSR) and len(cands) >= len(_hand(pre, ts.Player.USSR)) - 2
    for w in range(1000):
        pr = {c: int(ts.keyedev_pick_priority(w, event, turn, occ, c)) for c in cands}
        assert taken[w] == min(cands, key=lambda c: pr[c])
    observed = np.array([counts[c] for c in cands], float)
    assert _chi2_p(observed, np.full(len(observed), worlds / len(observed))) > 1e-3


def test_two_occurrences_of_a_pick_are_independent() -> None:
    """Within one world the priorities of occurrence 0 and 1 of an event are independent: over 20,000 worlds the
    joint law of the two top cards of a fixed 8-card hand is the product of two uniforms."""
    hand = [3, 11, 17, 26, 40, 52, 61, 99]
    joint = np.zeros((8, 8))
    for w in range(20_000):
        tops = [min(range(8), key=lambda j, o=o: int(ts.keyedev_pick_priority(w, GRAIN_SALES, 5, o, hand[j])))
                for o in (0, 1)]
        joint[tops[0], tops[1]] += 1
    assert _chi2_p(joint.ravel(), np.full(64, 20_000 / 64)) > 1e-3


def test_a_pick_is_the_same_card_in_two_continuations_that_both_hold_it() -> None:
    """Card stability: a candidate list that loses one card (not the top) picks the same card."""
    hand = [3, 11, 17, 26, 40, 52, 61, 99]
    same = 0
    for w in range(2000):
        pr = {c: int(ts.keyedev_pick_priority(w, FIVE_YEAR_PLAN, 3, 0, c)) for c in hand}
        top = min(hand, key=lambda c: pr[c])
        other = [c for c in hand if c != (hand[0] if top != hand[0] else hand[1])]
        same += int(min(other, key=lambda c: pr[c]) == top)
    assert same == 2000


def _deal_law(pre: ts.GameState) -> Tuple[List[int], List[int], List[int], int, int, int]:
    """The plain law of the deal `pre`'s cleanup makes: the deck and pile segments and the USSR's draws in each."""
    nxt = int(pre.turn) + 1
    era = {4: 1, 8: 2}.get(nxt)
    deck, pile = [], []
    have = {0: 0, 1: 0}
    for c in range(1, 111):
        loc = pre.get_card_location(c)
        joins = era is not None and c != 6 and ts.CardData.get_card_info(c)["era"] == era
        if joins or loc == ts.CardLocation.DRAW_DECK:
            deck.append(c)
        elif loc == ts.CardLocation.DISCARD_PILE and c != 6:
            pile.append(c)
        elif loc in HAND[ts.Player.USSR]:
            have[0] += 1
        elif loc in HAND[ts.Player.US]:
            have[1] += 1
    target = 8 if nxt <= 3 else 9
    who: List[int] = []
    cnt = dict(have)
    while cnt[0] < target or cnt[1] < target:
        for k in (0, 1):
            if cnt[k] < target:
                who.append(k)
                cnt[k] += 1
    n1 = min(len(who), len(deck))
    n2 = min(len(who) - n1, len(pile))
    return deck, pile, who, n1, n2, target


def _harvest_cleanup(reshuffle: bool) -> ts.GameState:
    for g in range(1, 5000):
        s = ts.GameState()
        ts.Engine.init_game(s, g)
        rnd = random.Random(g)
        for _ in range(5000):
            if ts.Engine.is_terminal(s):
                break
            c = s.ctx()
            if (c.decision_player == ts.Player.NONE and c.decision_type == ts.DecisionType.ROLL_DIE
                    and c.pending_roll_type == ts.RollType.TURN_CLEANUP and int(s.turn) < 10):
                deck, pile, who, n1, n2, _t = _deal_law(s)
                probe = s.clone()
                ts.Engine.auto_advance_step(probe, 1)
                dealt = int(probe.turn) == int(s.turn) + 1
                if dealt and (n2 > 0) == reshuffle and n1 >= 6:
                    return s
            if ts.keyed_step(s, g, -1, keyedev=True):
                continue
            assert ts.keyed_step(s, g, int(rnd.choice(np.flatnonzero(legal_mask(s, False, 0)).tolist())), keyedev=True)
    raise AssertionError("no cleanup")


@pytest.mark.parametrize("reshuffle", [False, True], ids=["deck", "mid-deal reshuffle"])
def test_a_deal_has_the_uniform_shuffles_law(reshuffle: bool) -> None:
    """Over 20,000 world keys: every card reaches each hand at the uniform shuffle's rate, and pairs of cards the
    two hands at its pairwise rates (within 4.5 standard errors), the reshuffled pile its own segment."""
    pre = _harvest_cleanup(reshuffle)
    deck, pile, who, n1, n2, _t = _deal_law(pre)
    before = {0: _hand(pre, ts.Player.USSR), 1: _hand(pre, ts.Player.US)}
    worlds = 20_000
    to: Dict[Tuple[int, int], int] = collections.Counter()
    pairs: Dict[Tuple[int, int, int], int] = collections.Counter()
    seg_cards = deck[:12] + pile[:6]
    for w in range(worlds):
        x = pre.clone()
        assert ts.keyed_step(x, 9000 + w, -1, keyedev=True)
        assert int(x.turn) == int(pre.turn) + 1
        got = {0: _hand(x, ts.Player.USSR) - before[0], 1: _hand(x, ts.Player.US) - before[1]}
        for side in (0, 1):
            for c in got[side]:
                to[(c, side)] += 1
        for c1, c2 in itertools.combinations(seg_cards, 2):
            if c1 in got[0] and c2 in got[0]:
                pairs[(c1, c2, 0)] += 1
            if c1 in got[0] and c2 in got[1]:
                pairs[(c1, c2, 1)] += 1
    seg = [(deck, 0, n1), (pile, n1, n2)]
    worst = 0.0
    for cards, first, n in seg:
        if n == 0:
            continue
        m = len(cards)
        u = sum(1 for k in who[first:first + n] if k == 0)
        rate = {0: u / m, 1: (n - u) / m}
        for c in cards:
            for side in (0, 1):
                p = rate[side]
                se = math.sqrt(max(p * (1 - p), 1e-9) / worlds)
                worst = max(worst, abs(to[(c, side)] / worlds - p) / se)
        both = u * (u - 1) / (m * (m - 1)) if m > 1 else 0.0
        split = u * (n - u) / (m * (m - 1)) if m > 1 else 0.0
        for c1, c2 in itertools.combinations([c for c in seg_cards if c in cards], 2):
            for kind, p in ((0, both), (1, split)):
                se = math.sqrt(max(p * (1 - p), 1e-9) / worlds)
                worst = max(worst, abs(pairs[(c1, c2, kind)] / worlds - p) / se)
    assert worst < 4.5


def test_a_deal_changes_one_card_for_one_missing_card() -> None:
    """Stability: the same world's deal from a deck missing one card it would have dealt replaces just that card."""
    pre = _harvest_cleanup(False)
    deck, _pile, _who, n1, _n2, _t = _deal_law(pre)
    before = _hand(pre, ts.Player.USSR) | _hand(pre, ts.Player.US)
    changed = 0
    for w in range(200):
        x = pre.clone()
        assert ts.keyed_step(x, w, -1, keyedev=True)
        dealt = (_hand(x, ts.Player.USSR) | _hand(x, ts.Player.US)) - before
        gone = sorted(dealt)[0]
        y = ts.state_from_save_dict(pre.to_save_dict())
        y.set_card_location(gone, ts.CardLocation.REMOVED_FROM_GAME)
        assert ts.keyed_step(y, w, -1, keyedev=True)
        dealt_y = (_hand(y, ts.Player.USSR) | _hand(y, ts.Player.US)) - before
        changed += len(dealt - dealt_y)
        assert len(dealt_y - dealt) == 1 and dealt - dealt_y == {gone}
    assert changed == 200


def test_a_single_continuation_plays_the_plain_game_distribution() -> None:
    """Random play, 3,000 games each: keyedev's results (who wins, the VP, the length, how it ends) are the plain
    stream's within noise -- each world is still a fresh random stream."""
    def outcomes(keyedev: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
        res, vp, turns, ends = [], [], [], collections.Counter()
        for g in range(3000):
            s = ts.GameState()
            ts.Engine.init_game(s, 500_000 + g)
            rnd = random.Random(g)
            for _ in range(5000):
                if ts.Engine.is_terminal(s):
                    break
                if keyedev:
                    if ts.keyed_step(s, 77 * g + 1, -1, keyedev=True):
                        continue
                elif ts.Engine.auto_advance_step(s, 1):
                    continue
                act = int(rnd.choice(np.flatnonzero(legal_mask(s, False, 0)).tolist()))
                assert ts.keyed_step(s, 77 * g + 1, act, keyedev=True) if keyedev else ts.Engine.try_step_flat(s, act, False)
            u = ts.Engine.get_terminal_utility(s)
            res.append(np.sign(u))
            vp.append(int(s.victory_points))
            turns.append(int(s.turn))
            ends[ts.game_ending_reason(s)] += 1
        return np.array(res), np.array(vp, float), np.array(turns, float), ends

    r0, v0, t0, e0 = outcomes(False)
    r1, v1, t1, e1 = outcomes(True)
    for a, b in ((r0, r1), (v0, v1), (t0, t1)):
        se = math.sqrt(a.var() / len(a) + b.var() / len(b))
        assert abs(a.mean() - b.mean()) < 4 * se
    keys = sorted(set(e0) | set(e1))
    table = np.array([[e0.get(k, 0) for k in keys], [e1.get(k, 0) for k in keys]], float)
    exp = np.outer(table.sum(1), table.sum(0)) / table.sum()
    keep = exp.min(0) >= 5
    assert _chi2_p(table[:, keep].ravel(), exp[:, keep].ravel(), df=int(keep.sum()) - 1) > 1e-3


OMIT, ASK_NOT = 108, 77


def test_the_pick_hook_is_set_only_inside_its_guard_and_cleared_on_a_throw() -> None:
    assert not ts.chance_hook_set()
    assert ts.chance_guard_throw_selftest() == (True, False)
    assert not ts.chance_hook_set()


def test_plain_envs_stepped_beside_keyed_ones_in_the_parallel_loop_never_see_a_hook() -> None:
    """Keyed and plain random games interleaved in the pool's parallel loop: no plain step sees a hook, and every
    plain game is exactly the game played alone with no keyed env anywhere."""
    seen, mismatches, picks, after = ts.chance_parallel_selftest(400, 31)
    assert (seen, mismatches, after) == (0, 0, False)
    assert picks > 20


def _harvest(pred: Any, seed0: int = 1, tries: int = 40000, keyed: bool = True) -> Tuple[ts.GameState, int]:
    """A fuzzed position and its action (-1: an auto step) whose step satisfies pred(pre, post, n0)."""
    for g in range(seed0, seed0 + tries):
        s = ts.GameState()
        ts.Engine.init_game(s, g)
        rnd = random.Random(g)
        for _ in range(5000):
            if ts.Engine.is_terminal(s):
                break
            pre, n0 = s.clone(), len(s.turn_record())
            if ts.keyed_step(s, g, -1, keyedev=True):
                act = -1
            else:
                act = int(rnd.choice(np.flatnonzero(legal_mask(s, False, 0)).tolist()))
                assert ts.keyed_step(s, g, act, keyedev=True)
            if pred(pre, s, n0):
                return pre, act
    raise AssertionError("no such step")


def test_a_hook_names_the_card_and_leaves_the_draws_as_they_were() -> None:
    """At Grain Sales' draw a hook can take any candidate, and the stream after the step is the plain step's."""
    def gs(pre: ts.GameState, post: ts.GameState, n0: int) -> bool:
        return int(post.turn) == int(pre.turn) and len(_hand(pre, ts.Player.USSR)) >= 5 and any(
            e[0] == 1 and e[5] == GRAIN_SALES for e in post.turn_record()[n0 + 1:])
    pre, act = _harvest(gs)
    plain = pre.clone()
    assert ts.keyed_step(plain, 0, act) if False else (ts.Engine.try_step_flat(plain, act, False) if act >= 0
                                                       else ts.Engine.auto_advance_step(plain, 1) == 1)
    n0 = len(pre.turn_record())
    taken = set()
    for index in range(8):
        x = ts.chance_step_with_index(pre, act, index)
        assert x.rng_state == plain.rng_state
        taken.add(next(e[1] for e in x.turn_record()[n0 + 1:] if e[0] == 1 and e[5] == GRAIN_SALES))
    assert len(taken) >= 5


def _moved(pre: ts.GameState, post: ts.GameState, frm: Any, to: Tuple[Any, ...]) -> Set[int]:
    return {c for c in range(1, 111) if pre.get_card_location(c) == frm and post.get_card_location(c) in to}


def _subset_law(pre: ts.GameState, act: int, frm: Any, to: Tuple[Any, ...], worlds: int = 20_000) -> None:
    """Over `worlds` keys the cards drawn are a uniform subset: each at rate k/n, each pair at k(k-1)/(n(n-1))."""
    pool = sorted(c for c in range(1, 111) if pre.get_card_location(c) == frm)
    n = len(pool)
    inc: Dict[int, int] = collections.Counter()
    pair: Dict[Tuple[int, int], int] = collections.Counter()
    k = None
    for w in range(worlds):
        x = pre.clone()
        assert ts.keyed_step(x, 5000 + w, act, keyedev=True)
        got = _moved(pre, x, frm, to)
        k = len(got) if k is None else k
        assert len(got) == k
        for c in got:
            inc[c] += 1
        for c1, c2 in itertools.combinations(sorted(got), 2):
            pair[(c1, c2)] += 1
    assert k is not None and 1 <= k < n
    worst = 0.0
    p1, p2 = k / n, k * (k - 1) / (n * (n - 1))
    for c in pool:
        worst = max(worst, abs(inc[c] / worlds - p1) / math.sqrt(p1 * (1 - p1) / worlds))
    if k >= 2:
        for c1, c2 in itertools.combinations(pool[:14], 2):
            worst = max(worst, abs(pair[(c1, c2)] / worlds - p2) / math.sqrt(p2 * (1 - p2) / worlds))
    assert worst < 4.5


def test_our_man_in_tehrans_five_cards_are_a_uniform_subset_of_the_deck() -> None:
    def omit(pre: ts.GameState, post: ts.GameState, n0: int) -> bool:
        deck = sum(1 for c in range(1, 111) if pre.get_card_location(c) == ts.CardLocation.DRAW_DECK)
        return deck >= 8 and len(_moved(pre, post, ts.CardLocation.DRAW_DECK, (ts.CardLocation.PEEKED_TEMP,))) == 5
    pre, act = _harvest(omit)
    _subset_law(pre, act, ts.CardLocation.DRAW_DECK, (ts.CardLocation.PEEKED_TEMP,))


def test_ask_nots_replacements_are_a_uniform_subset_of_the_deck() -> None:
    us = (ts.CardLocation.HAND_US_KNOWN, ts.CardLocation.HAND_US_UNKNOWN)

    def ask_not(pre: ts.GameState, post: ts.GameState, n0: int) -> bool:
        deck = sum(1 for c in range(1, 111) if pre.get_card_location(c) == ts.CardLocation.DRAW_DECK)
        return (int(pre.ctx().resolving_card) == ASK_NOT and deck >= 6 and int(post.turn) == int(pre.turn)
                and len(_moved(pre, post, ts.CardLocation.DRAW_DECK, us)) >= 2)
    pre, act = _harvest(ask_not)
    _subset_law(pre, act, ts.CardLocation.DRAW_DECK, us)


def test_a_pick_fired_inside_another_picks_step_is_keyed_and_uniform() -> None:
    """Five Year Plan discarding Grain Sales, whose draw follows in the same step: over the worlds where the
    discard is Grain Sales, its draw is uniform over what is left of the USSR hand, and is the lowest priority."""
    def fyp(pre: ts.GameState, post: ts.GameState, n0: int) -> bool:
        return int(post.turn) == int(pre.turn) and len(_hand(pre, ts.Player.USSR)) >= 6 and any(
            e[0] == 1 and e[5] == FIVE_YEAR_PLAN for e in post.turn_record()[n0 + 1:])
    pre, act = _harvest(fyp)
    pre = pre.clone()
    if GRAIN_SALES not in _hand(pre, ts.Player.USSR):
        pre.set_card_location(GRAIN_SALES, ts.CardLocation.HAND_USSR_UNKNOWN)
    n0, turn = len(pre.turn_record()), int(pre.turn)
    occ = int(ts.keyedev_pick_occurrence(pre, GRAIN_SALES))
    counts: Dict[int, int] = collections.Counter()
    nested = 0
    for w in range(40_000):
        x = pre.clone()
        assert ts.keyed_step(x, w, act, keyedev=True)
        new = [e for e in x.turn_record()[n0 + 1:] if e[0] == 1 and e[5] in PICK_EVENTS]
        if not new or new[0][5] != FIVE_YEAR_PLAN or new[0][1] != GRAIN_SALES:
            continue
        gs = [e[1] for e in new if e[5] == GRAIN_SALES]
        assert len(gs) == 1
        nested += 1
        counts[gs[0]] += 1
        cands = _hand(x, ts.Player.USSR) | {gs[0]}
        if nested <= 300:
            pr = {c: int(ts.keyedev_pick_priority(w, GRAIN_SALES, turn, occ, c)) for c in cands}
            assert gs[0] == min(cands, key=lambda c: pr[c])
    assert nested > 2000
    observed = np.array([counts[c] for c in sorted(counts)], float)
    assert len(observed) >= 4
    assert _chi2_p(observed, np.full(len(observed), nested / len(observed))) > 1e-3
    assert ts.keyedev_stats()["stream_draws"] == 0


#: Situation fields keyedev's die key must NOT read (how the die was reached), and the event fields it must.
_NOT_KEYED = [("action_round", 6, False), ("phasing_player", None, False), ("pending_ops_value", 1, True),
              ("pending_op_card", 77, True), ("remaining_steps", 3, True)]


@pytest.mark.parametrize("kind", [ts.RollType.COUP, ts.RollType.REALIGNMENT, ts.RollType.WAR_EVENT,
                                  ts.RollType.SPACE_RACE, ts.RollType.TRAP_ESCAPE, ts.RollType.OLYMPIC_GAMES])
def test_keyedev_keys_the_same_fields_for_both_sides(kind: Any) -> None:
    """The audit's S-5 asymmetry is keyed's: there a USSR player field (-1, widened) hides the turn, action round,
    decision and staged roll, so a USSR die can repeat across turns. Under keyedev, mirrored US <-> USSR, the same
    fields enter the key for both sides -- the turn, the target, the war card -- and the same ones stay out -- the
    action round, the phasing side, the card's Ops, the card played, the steps left -- and the two sides' dice differ."""
    iran = next(i for i in range(84) if ts.MapData.get_country_info(i)["name"] == "Iran")
    war_card = 13 if kind == ts.RollType.WAR_EVENT else 0
    keys = {}
    for side in (ts.Player.US, ts.Player.USSR):
        base = _rolling(kind, iran, side, card=war_card)
        k0 = int(ts.keyedev_dice_key(base, 99))
        keys[int(side)] = k0
        saved = base.to_save_dict()
        for field, value, ctx in _NOT_KEYED:
            other = copy.deepcopy(saved)
            v = -int(side) if field == "phasing_player" else value
            (other["ctx_stack"][0] if ctx else other)[field] = v
            assert int(ts.keyedev_dice_key(ts.state_from_save_dict(other), 99)) == k0, (int(side), field)
        changed = [("turn", 7, False)]
        if kind in (ts.RollType.COUP, ts.RollType.REALIGNMENT, ts.RollType.WAR_EVENT):
            changed.append(("roll_target", iran + 1, True))
        if kind == ts.RollType.WAR_EVENT:
            changed.append(("resolving_card", 39, True))
        for field, value, ctx in changed:
            other = copy.deepcopy(saved)
            (other["ctx_stack"][0] if ctx else other)[field] = value
            assert int(ts.keyedev_dice_key(ts.state_from_save_dict(other), 99)) != k0, (int(side), field)
    assert keys[int(ts.Player.US)] != keys[int(ts.Player.USSR)]


def test_keyed_drops_the_turn_for_the_ussr_only_and_keyedev_for_neither() -> None:
    """The contrast: keyed's die at a USSR coup is the same at turn 4 and turn 7 (the audit's S-5), its US coup's is
    not; keyedev's differs for both."""
    iran = next(i for i in range(84) if ts.MapData.get_country_info(i)["name"] == "Iran")
    for side, keyed_repeats in ((ts.Player.USSR, True), (ts.Player.US, False)):
        a = _rolling(ts.RollType.COUP, iran, side)
        saved = a.to_save_dict()
        saved["turn"] = 7
        b = ts.state_from_save_dict(saved)
        assert (ts.keyed_key(a, 5).rng_state == ts.keyed_key(b, 5).rng_state) == keyed_repeats
        assert ts.keyedev_dice_key(a, 5) != ts.keyedev_dice_key(b, 5)
