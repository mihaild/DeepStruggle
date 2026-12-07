"""Card and country ids by name, read from the engine, for Python code that names a specific card or country.

A bare id copied into a module (`DUCK_AND_COVER = 4`) is a second copy of the engine's table that nothing
checks; several such copies came from another numbering and named the wrong cards (StrategicBot's headlines,
the retired card_mappings fallbacks). The engine's own lookups answer an unknown name with an id (card 0,
country 255) rather than an error, so these raise instead: a misspelt name fails at import, not mid-game.
"""

from __future__ import annotations

from typing import Dict

import ts_engine as ts


def card_id(name: str) -> int:
    """The id (1..110) of the card named exactly `name`, as the engine names it."""
    cid = int(ts.CardData.get_card_by_name(name))
    if not 1 <= cid <= 110:
        raise KeyError(f"no card named {name!r}")
    return cid


def country_id(name: str) -> int:
    """The id (0..83) of the country named exactly `name`, as the engine names it."""
    i = int(ts.MapData.get_country_by_name(name))
    if not 0 <= i < 84:
        raise KeyError(f"no country named {name!r}")
    return i


#: Each regional scoring card by the region it scores, from the engine's card names ("Asia Scoring", ...): the
#: one Python statement of a table several modules kept as bare ids. Southeast Asia Scoring stands apart: it
#: scores a set of countries, not a `Region`.
#: In card-id order.
REGION_SCORING_CARD: Dict["ts.Region", int] = dict(sorted(
    ((r, card_id(f"{r.name.replace('_', ' ').title()} Scoring"))
     for r in (ts.Region.EUROPE, ts.Region.ASIA, ts.Region.MIDDLE_EAST, ts.Region.AFRICA, ts.Region.CENTRAL_AMERICA,
               ts.Region.SOUTH_AMERICA)), key=lambda rc: rc[1]))
SOUTHEAST_ASIA_SCORING: int = card_id("Southeast Asia Scoring")
