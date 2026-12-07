"""StrategicBot's card lists hold the cards they say they do.

They were bare ids from another numbering: the US headlined the USSR's Blockade, Warsaw Pact Formed and
Suez Crisis, the USSR the US's Containment, and the DEFCON-2 "suicide" lists held CIA Created and Lone
Gunman while missing "We Will Bury You" for its own side.
"""

from __future__ import annotations

import ts_engine as ts
from bot.strategic_bot import DEFCON_SUICIDE_CARDS, HEADLINE_PREFERENCE


def test_a_side_headlines_only_its_own_or_neutral_cards() -> None:
    for side, cards in HEADLINE_PREFERENCE.items():
        assert cards, side
        for c in cards:
            assert ts.CardData.get_card_info(c)["side"] in (side, "NONE"), (side, c)


def test_the_defcon_suicide_cards_are_the_ones_that_lower_defcon() -> None:
    # The published card numbers, a source independent of the names the list is built from: Duck and Cover #4,
    # Olympic Games #20, "We Will Bury You" #50, Soviets Shoot Down KAL-007 #89.
    assert sorted(DEFCON_SUICIDE_CARDS) == [4, 20, 50, 89]
    # And the headline lists hold none of them: a headline that lowers DEFCON is the same risk at DEFCON 2.
    assert not set(DEFCON_SUICIDE_CARDS) & {c for cards in HEADLINE_PREFERENCE.values() for c in cards}
