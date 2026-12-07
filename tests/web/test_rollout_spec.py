"""The workbench's search grammar (web/ui/src/analysis/rollout_spec.ts): one spelling per search."""
import json
from pathlib import Path

import ts_engine as ts

from tests.web.js_runner import run_ts


def test_keyed2_is_one_search_however_it_is_spelled(tmp_path: Path) -> None:
    assert run_ts("rollout_spec.ts", str(tmp_path)) == {"canonical": True}


#: Rollout rules on both sides of the engine's grammar (rollout::parse_rule: argmax, or z / kl and a number above 0 as
#: C's strtod reads all of the rest, or nothing for the default). None may hold ":", which separates a spec's fields.
RULES = [
    "argmax", "argmax2", "Argmax", "z", "z2", "z0", "z-1", "z-0", "z+0", "z.5", "z2.", "z1e2", "z1E2", "z1e", "z1e+",
    "z.e5", "z1.e5", "z0x10", "z0X1p3", "z0x1p", "z0x", "z0x.", "z0x.8", "z0x0", "z0x1p-2000", "z0x1p2000", "zinf",
    "zINF", "zinfinity", "zinfin", "z-inf", "znan", "znan(abc)", "z 2", "z\t2", "z2 ", "z +2", "z+2", "zabc",
    "z1e-400", "z1e-320", "z1e400", "z00", "z0.0", "z0.0001", "z.", "z..", "z1..2", "z1e2.5", "Z2", "kl", "kl0",
    "kl0.05", "kl1e2", "kl-0.1", "kl.", "klinf", "klz2", "zkl2", "KL1", "x2",
]


def test_the_page_takes_the_rules_the_engine_takes(tmp_path: Path) -> None:
    def engine_takes(rule: str) -> bool:
        try:
            ts.rollout_parse_rule(rule)
            return True
        except ValueError:
            return False

    page = run_ts("rollout_rules.ts", str(tmp_path), json.dumps(RULES))
    engine = {r: engine_takes(r) for r in RULES}
    assert page == engine, {r: (page[r], engine[r]) for r in RULES if page[r] != engine[r]}
    # The cases the page and the engine once disagreed on.
    assert not engine["z0"] and not engine["kl0"]
    assert engine["z.5"] and engine["z2."] and engine["kl1e2"]
