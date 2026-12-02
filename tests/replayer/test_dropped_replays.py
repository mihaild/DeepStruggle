"""A replay is dropped from the corpus only for a move the engine's rules refuse, and stays dropped only
while they do.

Each entry of `DROPPED_REPLAYS` is still downloaded and still on disk; it is left out of `corpus_files`
(the dataset, the dedup, `ReplayCorpus`), not deleted. Converting it directly must stop at the move its
reason names: when a rules change makes that move legal again, this fails and the game comes back.
"""
from __future__ import annotations

import gzip
import json

from tools.lib.corpus_paths import DROPPED_REPLAYS, corpus_files, corpus_path, replay_id_of
from tools.lib.ts_replayer_convert import convert_game
from tests.replay_corpus import ReplayCorpus


def test_the_dropped_replays_are_on_disk_but_not_in_the_corpus(corpus: ReplayCorpus) -> None:
    listed = {replay_id_of(p) for p in corpus_files()}
    for replay_id in DROPPED_REPLAYS:
        assert corpus_path(replay_id).exists(), f"replay {replay_id} is not downloaded"
        assert replay_id not in listed
        assert replay_id not in {replay_id_of(p) for p in corpus.files()}


def test_replay_154_stops_at_the_china_card_that_strands_a_scoring_card() -> None:
    """Turn 10 AR7: the US holds South America Scoring and plays the China Card (owner, 2026-12-02)."""
    with gzip.open(corpus_path(154), "rt") as fh:
        game = json.load(fh)
    assert "South America Scoring" in game["hands"]["10"]["us"]
    failure = convert_game(game).failure
    assert failure is not None
    assert (failure.turn, failure.phase, failure.player, failure.card, failure.kind) == \
        (10, "AR7", "US", "The China Card", "card not selectable")
