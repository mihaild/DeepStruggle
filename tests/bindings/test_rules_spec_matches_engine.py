"""rules/cards.json, rules/map.json and rules/rules.json's Space Race track say what the engine plays.

The page bundles cards.json and map.json (web/ui/src/metadata.ts) and reads card sides, regions and
neighbours from them, and the docs cite all three; the engine holds its own tables (card_data.cpp,
map_data.cpp, space_race.cpp). Nothing tied the copies together: map.json named Africa Scoring #78
and South America Scoring #39 (the engine's 79 and 81), and tests/web only checked the files were
complete.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List

import pytest

import ts_engine as ts

RULES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "rules")


def _load(name: str) -> Any:
    with open(os.path.join(RULES, name), encoding="utf-8") as f:
        return json.load(f)


SIDE = {"neutral": "NONE", "us": "US", "ussr": "USSR"}
ERA = {"early war": 0, "middle war": 1, "late war": 2}
REGION = {"Europe": "EUROPE", "Asia": "ASIA", "Middle East": "MIDDLE_EAST", "Africa": "AFRICA",
          "Central America": "CENTRAL_AMERICA", "South America": "SOUTH_AMERICA"}
SUPERPOWER = {"USA": "US", "USSR": "USSR", None: "NONE"}


def _enum_name(v: Any) -> str:
    return str(v).split(".")[-1]


def test_every_card_matches_the_engine() -> None:
    cards: List[Dict[str, Any]] = _load("cards.json")
    assert sorted(c["id"] for c in cards) == list(range(1, 111))
    for c in cards:
        e = ts.CardData.get_card_info(c["id"])
        got = (c["name"], c["ops"], c["one_time"], SIDE[c["side"].lower()], ERA[c["age"]])
        want = (e["name"], e["ops"], e["one_time"], e["side"], e["era"])
        assert got == want, c["id"]


def test_every_country_matches_the_engine() -> None:
    countries: List[Dict[str, Any]] = _load("map.json")["countries"]
    assert sorted(c["id"] for c in countries) == list(range(84))
    by_name = {ts.MapData.get_country_info(i)["name"]: i for i in range(84)}
    for c in countries:
        e = ts.MapData.get_country_info(c["id"])
        assert (c["name"], c["stability"], c["battleground"]) == (e["name"], e["stability"], e["battleground"]), c
        assert REGION[c["region"]] == _enum_name(e["region"]), c["name"]
        assert SUPERPOWER[c.get("superpower_adjacent")] == _enum_name(e["superpower_adjacent"]), c["name"]
        assert sorted(by_name[n] for n in c["neighbours"] if n in by_name) == \
            sorted(int(n) for n in e["neighbors"] if 0 <= int(n) < 84), c["name"]
        engine_sub = {"Western Europe": e["in_western_europe"], "Eastern Europe": e["in_eastern_europe"],
                      "Southeast Asia": e["in_southeast_asia"]}
        for label, member in engine_sub.items():
            assert bool(member) == (label in c.get("subregions", [])), (c["name"], label)


def test_every_region_names_its_battlegrounds_and_scoring_cards() -> None:
    regions: Dict[str, Dict[str, Any]] = _load("map.json")["regions"]
    assert set(regions) == set(REGION)
    for name, r in regions.items():
        bgs = sorted(ts.MapData.get_country_info(i)["name"] for i in range(84)
                     if ts.MapData.get_country_info(i)["battleground"]
                     and _enum_name(ts.MapData.get_country_info(i)["region"]) == REGION[name])
        assert sorted(r["battlegrounds"]) == bgs, name
        cited = re.findall(r"([^&()]+?) \(#(\d+)\)", r["scoring_card"])
        assert cited, name
        for card_name, cid in cited:
            info = ts.CardData.get_card_info(int(cid))
            assert info["is_scoring"] and info["name"] == card_name.strip(), (name, card_name, cid)


@pytest.mark.parametrize("box", range(1, 9))
def test_the_space_race_track_matches_the_engine(box: int) -> None:
    track = {b["box_index"]: b for b in _load("rules.json")["space_race_track"]}
    spec, e = track[box], ts.space_box_info(box)
    assert spec["min_ops"] == e["min_ops"]
    assert spec["success_range"] == list(range(1, e["max_roll"] + 1))
    assert (spec["vp_first"], spec["vp_second"]) == (e["vp_first"], e["vp_second"])
