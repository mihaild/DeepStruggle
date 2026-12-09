"""Board slot 7, "a coup here loses the game", and the COUP_LOSS_SLOT bit.

The base slot marks every legal battleground coup at DEFCON 2, Nuclear Subs or not, the Cuban Missile Crisis ignored:
what every network trained before 2026-12-07 read. a3ca5c9 made the base slot read Nuclear Subs in place, which changed
the observation of every existing checkpoint at the same width; the owner moved the correction into an observation bit
(2026-12-09): `coup_loss_slot` (ts.OBS_FEATURE_COUP_LOSS_SLOT), a default of new runs, under which the slot is 1 exactly
where the coup would end the game in the couper's loss (Operations::coup_loses_game) -- an unpaid crisis or DEFCON 1.
Without it the slot is the pre-a3ca5c9 value bit for bit (engine tests: ObservationFeatures.CoupLossSlot*).
"""

from __future__ import annotations

import numpy as np
import pytest

import ts_engine as ts

BOARD_FEATURES = int(ts.OBS_BOARD_FEATURES)
COUP_LOSES = 7
LOSS_SLOT = int(ts.OBS_FEATURE_COUP_LOSS_SLOT)
#: E9's default view bits before 2026-12-09, which the bit is added to in new runs.
E9_VIEW = int(ts.OBS_FEATURE_HEADLINE_REVEAL | ts.OBS_FEATURE_OPP_EVENT_GATED | ts.OBS_FEATURE_UNCAPPED_DEFICIT
              | ts.OBS_FEATURE_HONEST_CONTEXT | ts.OBS_FEATURE_RELATIVE_EFFECTS)
SLOT7 = np.zeros(int(ts.OBS_SIZE), dtype=bool)
SLOT7[[c * BOARD_FEATURES + COUP_LOSES for c in range(84)]] = True


def _obs(state: ts.GameState, player: "ts.Player", features: int) -> np.ndarray:
    return np.asarray(ts.extract_observation_features(state, player, features))


def _slot(state: ts.GameState, country: int, player: "ts.Player", features: int = 0) -> float:
    return float(_obs(state, player, features)[country * BOARD_FEATURES + COUP_LOSES])


def _country(name: str) -> int:
    return next(i for i in range(84) if ts.MapData.get_country_info(i)["name"] == name)


def _defcon2(subs: bool) -> ts.GameState:
    st = ts.GameState()
    ts.Engine.init_game(st, 3)
    for c in ("Nigeria", "Somalia"):
        st.set_country(_country(c), 1, 1)
    st.defcon = 2
    if subs:
        st.set_flag(ts.EffectBits.NUCLEAR_SUBS_ACTIVE)
    return st


def _only_slot7_moves(st: ts.GameState, player: "ts.Player", features: int) -> bool:
    """The observation with the bit is the one without it off slot 7; True if slot 7 moved."""
    a, b = _obs(st, player, features & ~LOSS_SLOT), _obs(st, player, features | LOSS_SLOT)
    assert np.array_equal(a[~SLOT7], b[~SLOT7])
    return not np.array_equal(a, b)


def test_the_bit_has_no_width_and_is_no_rule() -> None:
    assert LOSS_SLOT == 1 << 16
    assert ts.obs_size_for(LOSS_SLOT) == ts.OBS_SIZE
    assert ts.obs_size_for(E9_VIEW | LOSS_SLOT) == ts.obs_size_for(E9_VIEW)
    assert not LOSS_SLOT & int(ts.OBS_FEATURES_RULES) and LOSS_SLOT & int(ts.OBS_FEATURES_ALL)


@pytest.mark.parametrize("subs", [False, True])
def test_without_the_bit_the_slot_ignores_nuclear_subs(subs: bool) -> None:
    st = _defcon2(subs)
    ng, so = _country("Nigeria"), _country("Somalia")
    assert ts.MapData.get_country_info(ng)["battleground"] and not ts.MapData.get_country_info(so)["battleground"]
    for features in (0, E9_VIEW):
        assert _slot(st, ng, ts.Player.US, features) == 1.0
        assert _slot(st, ng, ts.Player.USSR, features) == 1.0
        assert _slot(st, so, ts.Player.US, features) == 0.0


@pytest.mark.parametrize("subs", [False, True])
def test_with_the_bit_nuclear_subs_spares_only_the_us(subs: bool) -> None:
    st = _defcon2(subs)
    ng = _country("Nigeria")
    for features in (LOSS_SLOT, E9_VIEW | LOSS_SLOT):
        assert _slot(st, ng, ts.Player.US, features) == (0.0 if subs else 1.0)
        assert _slot(st, ng, ts.Player.USSR, features) == 1.0
        assert _only_slot7_moves(st, ts.Player.US, features) == subs
        assert not _only_slot7_moves(st, ts.Player.USSR, features)


def test_with_the_bit_an_unpaid_crisis_marks_every_coup() -> None:
    """The USSR played Cuban Missile Crisis and the US has no 2 in West Germany or Turkey: any US coup loses, Nuclear
    Subs or not, at any DEFCON. Once the US can pay, Nuclear Subs keeps DEFCON at 2 and nothing is marked."""
    st = _defcon2(True)
    st.set_flag(ts.EffectBits.CMC_ACTIVE_USSR)
    ng, so, wg, tu = _country("Nigeria"), _country("Somalia"), _country("West Germany"), _country("Turkey")
    assert st.get_country(wg).us_influence < 2 and st.get_country(tu).us_influence < 2
    assert _slot(st, ng, ts.Player.US, LOSS_SLOT) == 1.0 and _slot(st, so, ts.Player.US, LOSS_SLOT) == 1.0
    assert _slot(st, so, ts.Player.US, 0) == 0.0
    assert _only_slot7_moves(st, ts.Player.US, E9_VIEW)
    st.set_country(wg, 2, int(st.get_country(wg).ussr_influence))
    assert _slot(st, ng, ts.Player.US, LOSS_SLOT) == 0.0 and _slot(st, so, ts.Player.US, LOSS_SLOT) == 0.0


def test_no_coup_loses_above_defcon_two_without_a_crisis() -> None:
    st = _defcon2(True)
    st.defcon = 3
    ng = _country("Nigeria")
    for features in (0, LOSS_SLOT):
        assert _slot(st, ng, ts.Player.US, features) == 0.0 and _slot(st, ng, ts.Player.USSR, features) == 0.0


def test_with_the_bit_an_events_coup_marks_only_its_targets() -> None:
    """At Che's coup choice (non-battlegrounds of Central / South America and Africa) the slot never marks a country Che
    does not offer, though the USSR could coup it with Ops; under a crisis it cannot pay, it marks exactly Che's targets.
    The base slot keeps marking the coupable battlegrounds, as every earlier network read it."""
    st = ts.GameState()
    ts.Engine.init_game(st, 5)
    st.current_phase = ts.Phase.ACTION_ROUND
    st.turn = 5
    st.defcon = 2
    co, ve = _country("Colombia"), _country("Venezuela")
    for c in (co, ve):
        st.set_country(c, 2, 0)
    assert not ts.CardHandlers.trigger_event(st, 107, ts.Player.USSR)       # Che
    assert st.ctx().decision_type == ts.DecisionType.POINT_NODE and st.ctx().decision_player == ts.Player.USSR
    offered = np.asarray(ts.get_flat_action_mask(st))[ts.FLAT_NODE:ts.FLAT_NODE + 84].astype(bool)
    assert offered[co] and not offered[ve]
    assert _slot(st, ve, ts.Player.USSR, 0) == 1.0 and _slot(st, ve, ts.Player.USSR, LOSS_SLOT) == 0.0
    st.set_flag(ts.EffectBits.CMC_ACTIVE_US)
    marked = _obs(st, ts.Player.USSR, LOSS_SLOT)[SLOT7] == 1.0
    assert np.array_equal(marked, offered) and marked[co]
