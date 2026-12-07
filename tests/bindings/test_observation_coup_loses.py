"""Board slot 7, "a coup here would take DEFCON to 1 and lose the game", reads the engine's own rule.

It once marked every legal battleground coup at DEFCON 2, Nuclear Subs or not, so under Nuclear Subs
the US was told its battleground coups were suicide on exactly the turn they were safe; the coup was
then made and DEFCON stayed at 2 (Operations::coup_lowers_defcon now states the rule once).
"""

from __future__ import annotations

import pytest

import ts_engine as ts

BOARD_FEATURES = 26
COUP_LOSES = 7


def _slot(state: ts.GameState, country: int, player: "ts.Player") -> float:
    return float(ts.extract_observation(state, player)[country * BOARD_FEATURES + COUP_LOSES])


def _nigeria() -> int:
    return next(i for i in range(84) if ts.MapData.get_country_info(i)["name"] == "Nigeria")


@pytest.mark.parametrize("subs", [False, True])
def test_nuclear_subs_spares_only_the_us(subs: bool) -> None:
    st = ts.GameState()
    ts.Engine.init_game(st, 3)
    ng = _nigeria()
    assert ts.MapData.get_country_info(ng)["battleground"]
    st.set_country(ng, 1, 1)
    st.defcon = 2
    if subs:
        st.set_flag(ts.EffectBits.NUCLEAR_SUBS_ACTIVE)
    assert _slot(st, ng, ts.Player.US) == (0.0 if subs else 1.0)
    assert _slot(st, ng, ts.Player.USSR) == 1.0


def test_no_coup_loses_above_defcon_two() -> None:
    st = ts.GameState()
    ts.Engine.init_game(st, 3)
    ng = _nigeria()
    st.set_country(ng, 1, 1)
    st.defcon = 3
    assert _slot(st, ng, ts.Player.US) == 0.0 and _slot(st, ng, ts.Player.USSR) == 0.0
