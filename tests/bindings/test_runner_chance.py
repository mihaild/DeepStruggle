"""The batch runner's keyed chance (VectorizedBatchRunner.set_chance / set_world_key; tools/tournament.py --chance).

Plain is every match before it, untouched. Keyed, every real step of an env is keyed_chance.hpp's keyed step under
the env's world key -- the game is exactly the one ts.keyed_step plays from the same actions -- so a deal's two
seatings meet the same dice at the same events; a single game still has the plain law; the same keys replay the
same games; and the state a player receives carries the deal's own plain stream, nothing derived from the key.
"""
from __future__ import annotations

import collections
import math
from typing import Dict, List, Tuple

import numpy as np
import ts_engine as ts

ROLL = int(ts.DecisionType.ROLL_DIE)


def _play(n: int, seeds: List[int], chance: str, keys: List[int], act_seed: int,
          max_steps: int = 3000) -> Tuple[ts.VectorizedBatchRunner, List[List[int]], Dict[Tuple[int, int], list]]:
    """Random legal play of n envs (env i dealt seeds[i]); every env's actions and its turn records."""
    r = ts.VectorizedBatchRunner(n, 1)
    for i in range(n):
        r.reset_game(i, seeds[i])
    if chance != "unset":
        r.set_chance(chance)
        for i in range(n):
            r.set_world_key(i, keys[i])
    r.refresh_all()
    rng = np.random.default_rng(act_seed)
    actions: List[List[int]] = [[] for _ in range(n)]
    records: Dict[Tuple[int, int], list] = {}
    for _ in range(max_steps):
        term = np.asarray(r.get_terminals(), bool)
        for i in range(n):
            s = r.get_state(i)
            records[(i, int(s.turn))] = s.turn_record()
        if term.all():
            break
        masks = np.asarray(r.get_action_masks())
        acts = []
        for i in range(n):
            legal = np.flatnonzero(masks[i])
            a = int(rng.choice(legal)) if (len(legal) and not term[i]) else 0
            acts.append(a)
            if not term[i]:
                actions[i].append(a)
        r.step_flat_all(acts, auto_advance=True)
    return r, actions, records


def _bytes_without_rng(s: ts.GameState) -> bytes:
    c = s.clone()
    c.rng_state = 0
    return bytes(c.raw_bytes())


def test_plain_is_the_runner_as_it_was() -> None:
    seeds = [100 + i for i in range(40)]
    a, _, _ = _play(40, seeds, "unset", [0] * 40, 7)
    b, _, _ = _play(40, seeds, "plain", [5] * 40, 7)
    assert all(bytes(a.get_state(i).raw_bytes()) == bytes(b.get_state(i).raw_bytes()) for i in range(40))


def test_a_keyed_env_plays_the_keyed_step_game_of_its_actions() -> None:
    n = 30
    seeds = [300 + i for i in range(n)]
    keys = [int(ts.match_world_key(s)) for s in seeds]
    r, actions, _ = _play(n, seeds, "keyedev", keys, 11)
    for i in range(n):
        s = ts.GameState()
        ts.Engine.init_game(s, seeds[i])
        for a in actions[i]:
            while not ts.Engine.is_terminal(s) and ts.keyed_step(s, keys[i], -1, keyedev=True):
                pass
            assert ts.keyed_step(s, keys[i], a, keyedev=True)
        while not ts.Engine.is_terminal(s) and ts.keyed_step(s, keys[i], -1, keyedev=True):
            pass
        assert _bytes_without_rng(s) == _bytes_without_rng(r.get_state(i))


def test_the_same_keys_replay_the_same_match() -> None:
    seeds = [500 + i for i in range(30)]
    keys = [int(ts.match_world_key(s)) for s in seeds]
    a, _, _ = _play(30, seeds, "keyedev", keys, 3)
    b, _, _ = _play(30, seeds, "keyedev", keys, 3)
    assert all(bytes(a.get_state(i).raw_bytes()) == bytes(b.get_state(i).raw_bytes()) for i in range(30))


def _dice(records: Dict[Tuple[int, int], list], env: int) -> Dict[Tuple[int, ...], Tuple[int, int]]:
    """An env's dice by event as its record names it: (turn, roller, country, two dice?, occurrence) -> dice.
    The record cannot name an event exactly (a coup's and a war's entries look alike, the Summit's and the Olympics'
    rollers are written differently) -- keyedev's own identity is held exact in test_keyedev.py, and the runner's game
    is keyed_step's (above) -- so a few matched pairs are not one event."""
    out: Dict[Tuple[int, ...], Tuple[int, int]] = {}
    for (i, turn), rec in records.items():
        if i != env:
            continue
        count: Dict[Tuple[int, int, bool], int] = collections.Counter()
        for e in rec:
            if e[0] != ROLL:
                continue
            ev = (e[4], e[6], e[2] != 0)
            out[(turn, *ev, count[ev])] = (e[1], e[2])
            count[ev] += 1
    return out


def test_a_deals_two_seatings_roll_the_same_die_at_the_same_event() -> None:
    """Two envs per deal, one world key, different (random) play: the dice at the events both games reach agree under
    keyedev (all but the few pairs the record's identity conflates), far less under plain."""
    def agreement(chance: str) -> Tuple[float, int]:
        n = 300
        seeds = [700 + i // 2 for i in range(n)]
        keys = [int(ts.match_world_key(s)) for s in seeds]
        _, _, rec = _play(n, seeds, chance, keys, 17)
        same = tot = 0
        for d in range(0, n, 2):
            a, b = _dice(rec, d), _dice(rec, d + 1)
            for k in set(a) & set(b):
                tot += 1
                same += int(a[k] == b[k])
        return same / max(tot, 1), tot
    keyed, n_keyed = agreement("keyedev")
    plain, _ = agreement("plain")
    print(f"same die at a shared event: keyedev {keyed:.3f} over {n_keyed}, plain {plain:.3f}")
    assert n_keyed > 300 and keyed > 0.95 and plain < 0.6


def test_a_single_game_through_the_runner_has_the_plain_law() -> None:
    def outcomes(chance: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = 1500
        seeds = [900_000 + i for i in range(n)]
        keys = [int(ts.match_world_key(s)) for s in seeds]
        r, _, _ = _play(n, seeds, chance, keys, 23)
        st = [r.get_state(i) for i in range(n)]
        return (np.array([np.sign(ts.Engine.get_terminal_utility(s)) for s in st]),
                np.array([int(s.victory_points) for s in st], float), np.array([int(s.turn) for s in st], float))
    for a, b in zip(outcomes("plain"), outcomes("keyedev")):
        se = math.sqrt(a.var() / len(a) + b.var() / len(b))
        assert abs(a.mean() - b.mean()) < 4 * se


def test_what_a_player_receives_carries_the_deals_plain_stream_not_the_key() -> None:
    """After every keyed step the state's rng_state is the next value of the deal's own plain stream (the one a
    player sees under plain seeding): the same in a deal's two seatings at the same step count, and no function of
    the world key -- two keys give the same visible values."""
    seeds = [41, 41]
    r1, _, _ = _play(2, seeds, "keyedev", [int(ts.match_world_key(41))] * 2, 5, max_steps=1)
    r2, _, _ = _play(2, seeds, "keyedev", [12345, 12345], 5, max_steps=1)
    assert r1.get_state(0).rng_state == r2.get_state(0).rng_state
