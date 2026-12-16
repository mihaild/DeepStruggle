"""tools/tournament.py --chance through the match runner (BatchMatchRunner): the chance is recorded, the same seed
replays the same match, an agent against itself scores 50%, and the score carries both errors -- the per-deal
(paired) one and the independent-games one."""
from __future__ import annotations

from typing import Any, Dict

import pytest

from tools.lib.batch_tournament import BatchMatchRunner, score_summary
from tools.lib.parallel_tournament import seed_shard
from tools.lib.player_agent import load_agent


def _match(chance: str, a: str = "heuristic", b: str = "random", deals: int = 12) -> Dict[str, Any]:
    agents = (load_agent(a, device="cpu"), load_agent(b, device="cpu"))
    seed_shard(4242, agents)        # a sampling agent's draws seeded, as a tournament's worker seeds its shard
    res = BatchMatchRunner.play_parallel_matchup(agents[0], agents[1], games_per_side=deals, temperature=0.0, device="cpu",
                                                 base_seed=4242, chance=chance)
    return dict(res)


@pytest.mark.parametrize("chance", ["plain", "keyedev"])
def test_a_match_records_its_chance_and_both_errors_and_replays_by_seed(chance: str) -> None:
    one, two = _match(chance), _match(chance)
    for k in ("a_wins", "b_wins", "draws", "a_wins_as_us", "a_wins_as_ussr", "deal_scores", "score", "avg_steps"):
        assert one[k] == two[k], k
    assert one["chance"] == chance
    assert len(one["deal_scores"]) == 12
    assert one["score"]["mean"] == pytest.approx((one["a_wins"] + 0.5 * one["draws"]) / one["total_games"])


def test_keyedev_plays_other_games_than_plain() -> None:
    assert _match("keyedev")["deal_scores"] != _match("plain")["deal_scores"] or \
        _match("keyedev")["avg_steps"] != _match("plain")["avg_steps"]


def test_a_deterministic_agent_against_itself_scores_one_half_per_deal_under_any_chance() -> None:
    for chance in ("plain", "keyedev"):
        res = _match(chance, "heuristic", "heuristic", deals=6)
        assert all(u + v == 1.0 for _k, u, v in res["deal_scores"])
        assert res["score"]["mean"] == 0.5 and res["score"]["se_deals"] == 0.0


def test_the_paired_error_is_the_deals_and_the_games_error_assumes_independence() -> None:
    s = score_summary([[0, 1.0, 0.0], [1, 1.0, 0.0], [2, 0.0, 1.0], [3, 1.0, 1.0]])
    assert s is not None
    assert s["mean"] == pytest.approx(5 / 8)
    assert s["se_deals"] == pytest.approx(0.125)           # the deal means .5, .5, .5, 1: sd .25 / 2
    assert s["se_games"] == pytest.approx(0.1830, abs=1e-4)
    assert s["rho_seats"] is not None and s["rho_seats"] < 0
