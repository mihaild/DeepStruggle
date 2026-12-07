"""P64's measuring kit: the start bank (tools/lib/start_bank.py), matches from it (tools/tournament.py
--start-bank, K1) and the last-turn regret's paired playouts of every card x mode (ai/eval/move_regret.py,
tools/search_bank.py regret, K2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest
import torch

import ts_engine as ts
from ai.eval.move_regret import (expand_lines, greedy_chooser, key_line, line_key, outside_candidates, own_lines,
                                 own_lines_and_candidates, position_regrets, summarise)
from ai.eval.paired_playouts import apply_line, compare, compare_lines
from ai.models.coldwar_net_v2 import create_coldwar_net_v2
from bindings.action_encoder import ActionEncoder
from tools.lib.batch_tournament import BatchMatchRunner
from tools.lib.corpus_driver import load_policy
from tools.lib.player_agent import NeuralAgent
from tools.lib.start_bank import (LATE_ARS, bank_meta, bank_states, collect_bank, decider, read_bank, read_meta,
                                  write_bank)
from tools.tournament import position_score, run_massive_tournament

START, LATE = 2, 3      # turns small enough for a random network's games to reach


def _checkpoint(tmp_path: Path) -> str:
    torch.manual_seed(0)
    path = tmp_path / "m.pt"
    torch.save(create_coldwar_net_v2("cpu").state_dict(), str(path))
    return str(path)


@pytest.fixture(scope="module")
def bank(tmp_path_factory: pytest.TempPathFactory) -> Tuple[str, str]:
    tmp = tmp_path_factory.mktemp("bank")
    ckpt = _checkpoint(tmp)
    fn, feats = load_policy(ckpt)
    rows, games = collect_bank(fn, feats, 6, 5000, batch=8, start_turn=START, late_turn=LATE)
    path = str(tmp / "bank.jsonl.gz")
    write_bank(path, rows, bank_meta(ckpt, feats, 5000, games, START, LATE))
    return path, ckpt


def test_the_bank_keeps_each_games_first_headline_and_its_late_card_choices(bank: Tuple[str, str]) -> None:
    path, _ = bank
    starts, lates = read_bank(path, "start"), read_bank(path, "late")
    assert len(starts) == 6 and read_meta(path)["counts"] == {"start": 6, "late": len(lates)}
    assert len({r["game"] for r in starts}) == 6
    for st in bank_states(starts):
        assert int(st.turn) == START and st.current_phase == ts.Phase.HEADLINE
    assert lates, "no late positions: the fixture's games did not reach the late turn"
    assert {r["game"] for r in lates} <= {r["game"] for r in starts}
    seen = set()
    for r, st in zip(lates, bank_states(lates)):
        assert int(st.turn) == LATE and int(st.action_round) in LATE_ARS
        assert st.ctx().decision_type == ts.DecisionType.SELECT_CARD and decider(st) == st.phasing_player
        key = (r["game"], r["ar"], r["side"])
        assert key not in seen, "one card choice per game, action round and side"
        seen.add(key)


def test_a_bank_position_reloads_as_the_same_state_its_rng_included(bank: Tuple[str, str]) -> None:
    path, ckpt = bank
    fn, feats = load_policy(ckpt)
    rows = read_bank(path, "start")
    # The games are deterministic (greedy), so playing the first game again reaches the same position.
    again, _ = collect_bank(fn, feats, 1, rows[0]["game"], batch=1, start_turn=START, late_turn=LATE)
    assert again[0]["pos"] == rows[0]["pos"]
    st = bank_states(rows[:1])[0]
    assert st.to_save_json() == ts.state_from_save_json(st.to_save_json()).to_save_json()
    assert int(st.rng_state) == int(json.loads(st.to_save_json())["rng_state"])


def test_a_bank_from_another_engine_is_refused(bank: Tuple[str, str], tmp_path: Path) -> None:
    path, _ = bank
    other = str(tmp_path / "other.jsonl.gz")
    Path(other).write_bytes(Path(path).read_bytes())
    meta = read_meta(path)
    meta["engine"] = "0" * 64
    Path(other + ".meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="another engine"):
        read_bank(other, "start")


def _agent(seed: int) -> NeuralAgent:
    torch.manual_seed(seed)
    return NeuralAgent(model=create_coldwar_net_v2("cpu"), name=f"n{seed}", device="cpu")


def test_a_match_from_the_bank_plays_each_position_from_both_seats_on_the_same_futures(
        bank: Tuple[str, str]) -> None:
    path, _ = bank
    states = bank_states(read_bank(path, "start"))
    a, b = _agent(1), _agent(2)
    res = BatchMatchRunner.play_parallel_matchup(a, b, start_states=states, device="cpu", temperature=0.0)
    assert res["total_games"] == 2 * len(states) and len(res["pair_scores"]) == len(states)
    assert all(s in (0.0, 0.25, 0.5, 0.75, 1.0) for s in res["pair_scores"])
    assert sum(res["pair_scores"]) * 2 == res["a_wins"] + 0.5 * res["draws"]
    # One greedy network against a copy of itself: the game with A as the US is the game with B as the US
    # only if both start from the same state and draw the same futures -- every position then scores 0.5.
    twin = _agent(1)
    twin.name = "twin"
    same = BatchMatchRunner.play_parallel_matchup(a, twin, start_states=states, device="cpu", temperature=0.0)
    assert same["pair_scores"] == [0.5] * len(states)


def test_position_score_is_the_mean_and_its_standard_error_over_positions() -> None:
    m, se = position_score([1.0, 0.5, 0.5, 0.0])
    assert m == pytest.approx(0.5) and se == pytest.approx(np.std([1.0, 0.5, 0.5, 0.0], ddof=1) / 2)


def _late_states(path: str) -> List[ts.GameState]:
    return bank_states(read_bank(path, "late"), seat=0)


def test_a_reloaded_position_plays_no_seats_rules_until_seated(bank: Tuple[str, str]) -> None:
    path, _ = bank
    gated = int(ts.OBS_FEATURE_OPP_EVENT_GATED)
    rows = read_bank(path, "late")[:1]
    plain, seated = bank_states(rows)[0], bank_states(rows, seat=gated)[0]
    for p in (ts.Player.US, ts.Player.USSR):
        assert not plain.seat_plays_rule(p, gated) and seated.seat_plays_rule(p, gated)


def test_every_card_comes_with_each_mode_the_action_space_offers_after_it(bank: Tuple[str, str]) -> None:
    path, ckpt = bank
    fn, feats = load_policy(ckpt)
    for st in _late_states(path)[:4]:
        lines = expand_lines(st)
        cards = {ln[0] for ln in lines}
        assert cards == {int(a) for a in np.flatnonzero(np.asarray(ActionEncoder.get_legal_mask(st)))}
        assert any(len(ln) == 2 for ln in lines), "a card choice is followed by the card's mode"
        for ln in lines:
            assert key_line(line_key(ln)) == ln
            apply_line(st, ln)              # each line is legal, action after action
            if len(ln) == 2:
                assert ln[1] >= ActionEncoder.PLAY_MODE_OFFSET
        mine = own_lines([st], greedy_chooser(fn, feats))[0]
        assert mine in lines


def test_lines_of_one_pair_share_their_future_and_single_actions_match_compare(bank: Tuple[str, str]) -> None:
    path, ckpt = bank
    fn, feats = load_policy(ckpt)

    def act(obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
        return np.asarray(fn(obs, masks)).argmax(axis=1).astype(np.int32)

    st = _late_states(path)[0]
    lines = expand_lines(st)
    got = compare_lines([(st, lines), (st, lines)], act, 4, [7, 7], features=feats)
    assert got[0] == got[1], "a position's pairs depend on its seed alone"
    firsts = sorted({ln[0] for ln in lines})
    assert compare([(st, firsts)], act, 4, [7], features=feats)[0] == \
        {ln[0]: v for ln, v in compare_lines([(st, [(a,) for a in firsts])], act, 4, [7], features=feats)[0].items()}


def test_regret_is_zero_on_the_best_line_and_read_on_fresh_pairs_elsewhere(bank: Tuple[str, str]) -> None:
    path, ckpt = bank
    fn, feats = load_policy(ckpt)

    def act(obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
        return np.asarray(fn(obs, masks)).argmax(axis=1).astype(np.int32)

    states = _late_states(path)[:3]
    first = own_lines(states, greedy_chooser(fn, feats))
    rows = position_regrets(states, {"raw": first}, act, 4, 6, [1, 2, 3], [11, 12, 13], features=feats)
    for st, r in zip(states, rows):
        assert r["best"] in r["lines"] and set(r["screen"]) == set(r["lines"])
        assert r["best"] == max(r["lines"], key=lambda k: (r["screen"][k], k == r["own"]["raw"]))
    # A player whose line is the screen's best has no regret; one on another line is read on the fresh pairs.
    best = [key_line(r["best"]) for r in rows]
    other = [next((ln for ln in expand_lines(st) if ln != b), b) for st, b in zip(states, best)]
    again = position_regrets(states, {"best": best, "other": other}, act, 4, 6, [1, 2, 3], [11, 12, 13],
                             features=feats)
    for i, (r, b, o, st) in enumerate(zip(again, best, other, states)):
        assert r["regret"]["best"] == 0.0 and r["best"] == line_key(b)
        if o != b:
            conf = compare_lines([(st, [b, o])], act, 6, [11 + i], features=feats)[0]
            assert r["regret"]["other"] == pytest.approx(np.mean(conf[b]) - np.mean(conf[o]))
    rows_out = [dict(r, side=str(decider(st)).split(".")[-1]) for r, st in zip(again, states)]
    s = summarise(rows_out, "best")
    assert s["n"] == 3 and s["mean"] == 0.0 and s["agree"] == 1.0


def test_the_tournament_reports_a_start_banks_score_per_position(bank: Tuple[str, str], tmp_path: Path) -> None:
    path, _ = bank
    specs = []
    for seed, name in ((3, "a.pt"), (4, "b.pt")):
        torch.manual_seed(seed)
        torch.save(create_coldwar_net_v2("cpu").state_dict(), str(tmp_path / name))
        specs.append(str(tmp_path / name))
    states = bank_states(read_bank(path, "start"))
    out = run_massive_tournament(specs, temperature=0.0, device="cpu", start_states=states,
                                 output_report=str(tmp_path / "r.md"))
    assert out["matchup"]["games_per_side"] == len(states)
    mean, se = position_score(out["matchup"]["pair_scores"])
    assert out["position_score"] == {"mean": mean, "se": se}
    assert "From a start bank" in (tmp_path / "r.md").read_text()
    with pytest.raises(ValueError, match="exactly two models"):
        run_massive_tournament(specs + specs[:1], device="cpu", start_states=states)


def test_a_players_candidates_are_recorded_per_step_and_the_best_outside_them_is_counted(
        bank: Tuple[str, str]) -> None:
    path, _ = bank
    states = _late_states(path)[:3]
    asked: List[List[ts.GameState]] = []

    def first_legal(sts: List[ts.GameState]) -> List[int]:
        asked.append(sts)
        return [int(np.flatnonzero(np.asarray(ActionEncoder.get_legal_mask(s)))[0]) for s in sts]

    def two_legal() -> List[List[int]]:     # "considered": the first two legal moves of each position just asked
        return [[int(a) for a in np.flatnonzero(np.asarray(ActionEncoder.get_legal_mask(s)))[:2]] for s in asked[-1]]

    lines, cands = own_lines_and_candidates(states, first_legal, two_legal)
    assert lines == own_lines(states, first_legal)
    for st, ln, c in zip(states, lines, cands):
        assert c[0] is not None and ln[0] in c[0]
        assert (c[1] is not None) == (len(ln) == 2)
    assert outside_candidates((9, 111), (1, 110), [[1, 2], [110, 111]])          # a card never read
    assert not outside_candidates((2, 113), (1, 110), [[1, 2], [110, 111]])      # read, its modes not asked
    assert outside_candidates((1, 113), (1, 110), [[1, 2], [110, 111]])          # its own card, a mode not read
    assert not outside_candidates((1, 111), (1, 110), [[1, 2], [110, 111]])
