"""P59: the positions the converter hands out carry each side's last card play, as the people saw it.

The engine records each side's last completed card play (GameState::last_play) as the board's change across it. The
converter decides every entry from the log's previous board and checks the play against the log's next one, so a
recorded play is the log's own change across its entry -- and where a listed invalid play's board is put back from the
log, the record is put back with it (`_last_play_to_log`). Two places differ from the log's change by design: a Cuban
Missile Crisis payoff at the head of a round comes before the round's card choice, so it is not the play's; and a play
that ends the game never completes, so it leaves the play before it in place.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import ts_engine as ts

from tests.replay_corpus import ReplayCorpus
from tools.lib.ts_replayer_convert import card_id, convert_game
from tools.lib.ts_replayer_parse import Entry, country_id, parse_entry

LP = int(ts.OBS_FEATURE_LAST_PLAY)
BASE = int(ts.OBS_SIZE)
_WG = next(c for c in range(84) if str(ts.MapData.get_country_info(c)["name"]) == "West Germany")
_TURKEY = next(c for c in range(84) if str(ts.MapData.get_country_info(c)["name"]) == "Turkey")


def _board(raw: Dict[str, Any]) -> Dict[int, Tuple[int, int]]:
    out: Dict[int, Tuple[int, int]] = {}
    for key, c in (raw.get("countries") or {}).items():
        cid = country_id(key)
        if cid is not None:
            out[cid] = (int(c["inflUS"]), int(c["inflUSSR"]))
    return out


def _side(e: Entry) -> Optional["ts.Player"]:
    return {"US": ts.Player.US, "USSR": ts.Player.USSR}.get(e.player or "")


def _ar_plays(corpus: ReplayCorpus, replay_id: int) -> Tuple[Any, List[Tuple[Entry, Dict[str, Any], Dict, Dict]]]:
    """Convert a replay; for every action-round entry whose own card play completed in it: the entry, the player's
    record after it, and the log's boards before and after it."""
    raws = corpus.turns(replay_id)
    seen: List[Tuple[Entry, Any]] = []
    conv = convert_game(corpus.game(replay_id), on_entry=lambda st, e: seen.append((e, st)))
    keyed = [(parse_entry(r), _board(r)) for r in raws]
    out = []
    j = 0
    prev: Optional[Dict] = None
    for e, st in seen:
        while j < len(keyed) and (keyed[j][0].turn, keyed[j][0].phase, keyed[j][0].player,
                                  keyed[j][0].card) != (e.turn, e.phase, e.player, e.card):
            prev = keyed[j][1]
            j += 1
        assert j < len(keyed)
        after = keyed[j][1]
        p = _side(e)
        if p is not None and (e.phase or "").startswith("AR") and e.card and prev:
            r = dict(st.last_play_record(p))
            if r["turn"] == e.turn and r["card"] == card_id(e.card):
                out.append((e, r, prev, after))
        prev = after
        j += 1
    return conv, out


def _log_change(p: "ts.Player", before: Dict, after: Dict) -> Dict[int, Tuple[int, int]]:
    """The log's change across an entry in `p`'s frame: country -> (p's own, the other side's)."""
    out = {}
    for c in after:
        if c not in before:
            continue
        du, dr = after[c][0] - before[c][0], after[c][1] - before[c][1]
        out[c] = (du, dr) if p == ts.Player.US else (dr, du)
    return out


def _differences(r: Dict[str, Any], change: Dict[int, Tuple[int, int]]) -> Dict[int, Tuple[int, int]]:
    return {c: (change[c][0] - r["own_delta"][c], change[c][1] - r["other_delta"][c]) for c in change
            if (r["own_delta"][c], r["other_delta"][c]) != change[c]}


def test_every_completed_play_is_the_logs_change_across_its_entry(corpus: ReplayCorpus) -> None:
    plays = 0
    for replay_id in (16, 60, 92, 105, 137, 158):
        conv, rows = _ar_plays(corpus, replay_id)
        assert conv.failure is None
        for e, r, before, after in rows:
            p = _side(e)
            assert p is not None
            assert _differences(r, _log_change(p, before, after)) == {}, (replay_id, e.turn, e.phase)
            plays += 1
    assert plays > 400


def test_a_cuban_missile_crisis_payoff_before_the_card_is_not_the_play(corpus: ReplayCorpus) -> None:
    """Replay 102, turn 4 AR5: the US pays 2 Influence out of West Germany or Turkey to end the crisis, then plays
    NATO. The log's change across the entry has the payoff; the US's record is NATO's play alone."""
    _, rows = _ar_plays(corpus, 102)
    (e, r, before, after), = [row for row in rows if (row[0].turn, row[0].phase, row[0].player) == (4, "AR5", "US")]
    diff = _differences(r, _log_change(ts.Player.US, before, after))
    assert list(diff.values()) == [(-2, 0)] and set(diff) <= {_WG, _TURKEY}


def test_a_listed_invalid_play_is_recorded_on_the_logs_board(corpus: ReplayCorpus) -> None:
    """Replay 59, turn 8's headline: Five Year Plan, taken by Missile Envy, cannot go to the space race as the log has
    it, so the engine plays it another way and the board is put back from the log -- and the two headline records
    with it: at the USSR's first card choice after it, the two records together are the log's change across the
    headline. (on_entry sees the entry before the board is put back.)"""
    raws = corpus.turns(59)
    keyed = [(parse_entry(r), _board(r)) for r in raws]
    i = next(k for k, (e, _) in enumerate(keyed) if (e.turn, e.phase) == (8, "Headline"))
    before, after = keyed[i - 1][1], keyed[i][1]
    seen: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

    def on_decision(st: Any, mover: Any, entry: Entry, chosen: int) -> None:
        if int(st.turn) == 8 and st.current_phase == ts.Phase.ACTION_ROUND and not seen:
            seen.append((dict(st.last_play_record(ts.Player.US)), dict(st.last_play_record(ts.Player.USSR))))

    conv = convert_game(corpus.game(59), on_decision=on_decision)
    assert conv.invalid_board_resyncs == 1 and conv.last_play_corrections >= 1
    assert seen
    us, ussr = seen[0]
    assert us["turn"] == ussr["turn"] == 8
    for c in after:
        if c in before:
            assert us["own_delta"][c] + ussr["other_delta"][c] == after[c][0] - before[c][0], c
            assert us["other_delta"][c] + ussr["own_delta"][c] == after[c][1] - before[c][1], c


def test_each_decision_shows_the_opponents_last_play(corpus: ReplayCorpus) -> None:
    """At every decision the converter hands out, the LAST_PLAY block is the opponent's record seen from the mover; at
    a card choice in an action round the opponent has played this turn (its headline at least)."""
    choices = 0

    def on_decision(st: Any, mover: Any, e: Entry, chosen: int) -> None:
        nonlocal choices
        opp = ts.Player.USSR if mover == ts.Player.US else ts.Player.US
        r = st.last_play_record(opp)
        block = np.asarray(ts.extract_observation_features(st, mover, LP))[BASE:]
        assert np.array_equal(block[:84], np.asarray(r["own_delta"], dtype=np.float32) / 4.0)
        assert np.array_equal(block[84:168], np.asarray(r["other_delta"], dtype=np.float32) / 4.0)
        c = st.ctx()
        if (st.current_phase == ts.Phase.ACTION_ROUND and c.decision_type == ts.DecisionType.SELECT_CARD
                and c.resolving_card == 0 and st.ctx_stack_depth == 0 and c.decision_player == st.phasing_player):
            assert r["card"] != 0 and r["turn"] == st.turn and block[175] == 1.0
            choices += 1

    conv = convert_game(corpus.game(92), on_decision=on_decision)
    assert conv.failure is None and choices > 50
