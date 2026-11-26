"""tools/tournament.py --seat (owner, 2026-11-26): the first model plays one seat only, every deal once -- for one
side's network trained alone (tools/scripts/extract_side_net.py), which has never played the other seat and is read
without being recombined. Its games are the paired matchup's games in that seat, deal for deal, for deterministic
agents; nothing is played in the other seat."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import pytest

from tests.training.test_packed_tournament import _net
from tools.lib.batch_tournament import BatchMatchRunner
from tools.tournament import run_massive_tournament

SEAT_KEYS = ("wins_as_{s}", "losses_as_{s}", "draws_as_{s}")


def _log(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@pytest.mark.parametrize("seat", ["ussr", "us"])
def test_one_seat_plays_the_paired_matchups_games_in_that_seat(seat: str, tmp_path: Any) -> None:
    a, b = _net(1, "net-a"), _net(2, "net-b")
    kw: Dict[str, Any] = dict(games_per_side=5, device="cpu", temperature=0.0, batch_chunk_size=4)
    both_log, one_log = os.path.join(tmp_path, "both.jsonl"), os.path.join(tmp_path, "one.jsonl")
    both: Dict[str, Any] = dict(BatchMatchRunner.play_parallel_matchup(a, b, log_games_file=both_log, **kw))
    one: Dict[str, Any] = dict(BatchMatchRunner.play_parallel_matchup(a, b, log_games_file=one_log, seat_a=seat, **kw))
    other = "us" if seat == "ussr" else "ussr"
    assert one["seat_a"] == seat and "seat_a" not in both
    assert one["total_games"] == one["games_per_side"] == 5
    for k in SEAT_KEYS:
        assert one["a_" + k.format(s=seat)] == both["a_" + k.format(s=seat)], k
        assert one["a_" + k.format(s=other)] == 0, k
    assert one["causes_loss_" + seat] == both["causes_loss_" + seat]
    assert one["a_wins"] + one["b_wins"] + one["draws"] == 5
    # Game for game: the same deals, A in the seat every time, the same outcomes.
    games = _log(one_log)
    assert len(games) == 5
    agent_key = f"{seat}_agent"
    assert all(g[agent_key] == "net-a" for g in games)
    fields = ("seed", "winner", "victory_points", "turn", "ply", "cause")
    paired = sorted(tuple(g[f] for f in fields) for g in _log(both_log) if g[agent_key] == "net-a")
    assert sorted(tuple(g[f] for f in fields) for g in games) == paired


def test_one_seat_takes_exactly_two_models() -> None:
    with pytest.raises(ValueError, match="exactly two models"):
        run_massive_tournament(["random", "heuristic", "random#2"], games_per_side=1, device="cpu", seat_a="ussr")


def test_an_unknown_seat_is_refused() -> None:
    a, b = _net(1, "net-a"), _net(2, "net-b")
    with pytest.raises(ValueError, match="seat_a"):
        BatchMatchRunner.play_parallel_matchup(a, b, games_per_side=1, device="cpu", seat_a="both")


def test_the_cli_reports_one_seat(tmp_path: Any) -> None:
    """The head-to-head report and JSON of a one-seat read: every game in the seat, none in the other."""
    out = os.path.join(tmp_path, "r.json")
    res = run_massive_tournament(["heuristic", "random"], games_per_side=2, device="cpu", temperature=0.0,
                                 output_json=out, seat_a="ussr")
    m = res["matchup"]
    assert m["seat_a"] == "ussr" and m["total_games"] == 2
    assert m["a_wins_as_us"] + m["a_losses_as_us"] + m["a_draws_as_us"] == 0
    assert m["a_wins_as_ussr"] + m["a_losses_as_ussr"] + m["a_draws_as_ussr"] == 2
    with open(out, encoding="utf-8") as f:
        assert json.load(f)["matchup"]["seat_a"] == "ussr"
