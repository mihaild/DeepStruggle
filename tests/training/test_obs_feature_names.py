"""The training names of the observation features cover the engine's bits, and the rule bits agree.

OBS_FEATURE_BITS once kept the engine's bit numbers by hand and only three were checked; it now reads them
from the engine, and this holds the two lists of names together: a bit added to the engine must be given a
training name here, or named as one no network plays.
"""

from __future__ import annotations

import ts_engine as ts
from ai.training.generic_trainer import OBS_FEATURE_BITS, RULE_FEATURES, VIEW_RULE_FEATURES

#: Rule bits a person plays and no network does (engine/AGENTS.md §22): no training name.
PERSON_ONLY = {"own_event_gated", "always_ask_discard"}


def _engine_bits() -> dict:
    return {name[len("OBS_FEATURE_"):].lower(): int(getattr(ts, name)) for name in dir(ts)
            if name.startswith("OBS_FEATURE_") and isinstance(getattr(ts, name), int)}


def test_every_engine_feature_has_a_training_name_or_is_a_persons() -> None:
    engine = _engine_bits()
    assert set(OBS_FEATURE_BITS) | PERSON_ONLY == set(engine)
    for name, bit in OBS_FEATURE_BITS.items():
        assert bit == engine[name] and bit & (bit - 1) == 0, name
    assert sum(OBS_FEATURE_BITS.values()) | sum(engine[n] for n in PERSON_ONLY) == ts.OBS_FEATURES_ALL


def test_the_rule_bits_are_the_engines() -> None:
    rules = sum(OBS_FEATURE_BITS[n] for n in RULE_FEATURES)
    person = sum(_engine_bits()[n] for n in PERSON_ONLY)
    assert rules | person == ts.OBS_FEATURES_RULES
    assert set(VIEW_RULE_FEATURES) <= set(RULE_FEATURES)
