"""tools/lib/tsn.py: a twilightstruggle.app game in TSN, re-driven here and checked against its own notation.

The fixture is a real export from the site (game 38, 2026-12-10, the player names replaced): a game
between people, its seed and every decision with the RNG key it was played with. It must replay on
this engine and agree with every line; if an engine change makes it stop, that is the finding.
"""
from __future__ import annotations

import os
import pathlib
from typing import List

import pytest

import ts_engine as ts
from tools.lib.game_step import drain_chance
from tools.lib.tsn import (CARD_CODES, COUNTRY_CODES, CURRENT_ENVY, Conversion, TsnError, check, convert, game_id,
                           parse_play, parse_tsn, redrive, to_replay)
from web.server.replay_types import DieRollDict

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "tsn" / "game38.txt"


@pytest.fixture(scope="module")
def text() -> str:
    return FIXTURE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def conversion(text: str) -> Conversion:
    return convert(parse_tsn(text))


def test_codes_cover_the_engine() -> None:
    """Every card and every country of the engine has its TSN code, and no two share one."""
    names = set(ts.state_to_dict(ts.GameState())["countries"])
    assert names <= set(COUNTRY_CODES)
    assert len(set(COUNTRY_CODES.values())) == len(COUNTRY_CODES)
    assert sorted(CARD_CODES) == list(range(1, 111))
    assert len(set(CARD_CODES.values())) == 110


def test_a_play_is_read_token_by_token() -> None:
    p = parse_play("USSR", "OMT/AO3:2 AO3:1@ >SAL >FLO >SOC ([^OAS NIX])", "t")
    assert p is not None and p.card == 108
    assert p.rolls == ["AO3:2", "AO3:1"] and p.chain == [43, 59, 7]
    assert [(d.side, d.back, d.cards) for d in p.draws] == [("US", True, (70, 71))]
    q = parse_play("US", "SOC@(FR- UK- DE-) =+2 D4", "t")
    assert q is not None and q.card == 7 and q.vp == 2 and q.defcon == 4
    assert q.influence == {"FR": (0, -1), "UK": (0, -1), "DE": (0, -1)}
    # The coup's country is left out of the influence, as the site writes it.
    r = parse_play("USSR", "CHE&#CR1 CL CU@", "t")
    assert r is not None and r.rolls == ["#CR1"] and r.influence == {"CL": (0, 1), "CU": (0, 1)}
    assert parse_play("US", "—", "t") is None
    with pytest.raises(TsnError):
        parse_play("US", "NTB&FR4 %%", "t")
    with pytest.raises(TsnError):
        parse_play("US", "NTB&QQ", "t")


def test_game_38_replays_and_agrees_with_its_notation(conversion: Conversion) -> None:
    run = conversion.run
    assert conversion.tried == []   # this engine's own person rules
    assert ts.Engine.is_terminal(run.state)
    assert (int(run.state.victory_points), int(run.state.turn), ts.game_ending_reason(run.state)) == \
        (2, 11, "final scoring")
    assert len(run.steps) == len(conversion.game.moves) == 603
    assert sorted(run.deals) == list(range(1, 11))
    assert game_id(conversion.game, "x") == "tsn_twilightstruggle.app_play_game_38"


@pytest.mark.parametrize("was, now", [
    ("1.1   WPF#IR3+1 D4", "1.1   WPF#IR4+1 D4"),                     # a die
    ("TRU#UY6+4", "TRU#UY6+3"),                                       # a coup's result
    ("1.2   SOC@(FR- UK- DE-)", "1.2   DGL@(FR- UK- DE-)"),           # the card
    ("NTB&FR4", "NTB&FR3"),                                           # the player's influence
    ("SOC@(FR- UK- DE-)", "SOC@(FR- UK-2 DE-)"),                      # the other side's
    ("CNS@ =+2", "CNS@ =+3"),                                         # VP
    ("FID#IR2 D3", "FID#IR2 D2"),                                     # DEFCON
    ("[SOC FID BLO WPF DGL CON EEU SPR]", "[SOC FID BLO WPF DGL CON EEU SAS]"),   # a hand
    ("[PAN GRA CHE]", "[PAN GRA CNB]"),                               # a draw
    ("([^OAS NIX])", "([^OAS NOR])"),                                 # a card seen and put back
    ("JUN@/CL5:3", "JUN@/CL5:4"),                                     # a realignment
    ("3.E   =-2 D3", "3.E   =-1 D3"),                                 # the turn's end
    ("1.S   DD PL4 YU", "1.S   DD PL3 YU2"),                          # the setup
    ("9.7   TER@ >SOL ; —", "9.7   TER@ >SOL ; NOR"),                 # a play nobody made
    ("VP 2, turn 11", "VP 3, turn 11"),                               # the result
])
def test_every_line_is_checked(conversion: Conversion, text: str, was: str, now: str) -> None:
    """A notation that differs from the re-driven game in any one detail fails the check."""
    assert text.count(was) == 1
    assert check(parse_tsn(text.replace(was, now)), conversion.run)


def test_a_wrong_key_is_another_game(text: str) -> None:
    """The keys are the dice: without them the moves no longer play the game the notation tells."""
    game = parse_tsn(text)
    game.moves = [m.__class__(m.decision_type, m.primary_id, m.secondary_id, m.flags, None) for m in game.moves]
    try:
        run = redrive(game, int(ts.OBS_FEATURES_PERSON_RULES), CURRENT_ENVY, "test")
    except Exception:
        return   # refused outright: as good
    assert check(game, run)


def test_no_replay_block_is_refused(text: str) -> None:
    plays_only = "\n".join(line for line in text.splitlines() if not line.startswith("{"))
    with pytest.raises(TsnError, match="no replay block"):
        convert(parse_tsn(plays_only))


def test_the_replay_redrives_from_its_keys(conversion: Conversion, tmp_path: pathlib.Path) -> None:
    """The written replay: each step's snapshot is the game re-driven from its flat actions and rng_keys."""
    path = to_replay(conversion, "tsn_test").save(os.fspath(tmp_path / "tsn_test.tslog.json"))
    run = conversion.run
    log = to_replay(conversion, "tsn_test").to_dict()
    assert os.path.exists(path)
    assert log["metadata"]["result"] == {"winner": "US", "margin": 2, "end_turn": 11, "reason": "final scoring"}
    state = ts.GameState()
    ts.Engine.init_game(state, int(log["metadata"]["seed"]))
    person = int(ts.OBS_FEATURES_PERSON_RULES)
    state.seat_obs_features(ts.Player.US, person)
    state.seat_obs_features(ts.Player.USSR, person)
    drain_chance(state)
    rolled: List[DieRollDict] = []
    for step in log["steps"]:
        action = step["action"]
        if "rng_key" in action:
            state.rng_state = action["rng_key"]
        assert ts.Engine.try_step_flat(state, action["flat_action_idx"], False)
        drain_chance(state)
        snap = step["state_snapshot"]
        assert (snap["victory_points"], snap["defcon"], snap["turn"]) == \
            (int(state.victory_points), int(state.defcon), int(state.turn))
        rolled.extend(step.get("rolls", []))
    assert ts.Engine.is_terminal(state)
    assert len(run.steps) == len(log["steps"])
    assert sum(len(f.rolls) for f in run.places) == len(rolled) > 0
