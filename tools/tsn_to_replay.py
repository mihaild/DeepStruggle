#!/usr/bin/env python3
"""A twilightstruggle.app game in TSN (its exported .txt) to a DeepStruggle .tslog.json replay.

    tools/scripts/check_engine_fresh.sh && PYTHONPATH=.:build/release .venv/bin/python \\
        tools/tsn_to_replay.py data/twilight-struggle-game-38.txt

The game is re-driven from the file's own seed and decisions (each after the RNG key the site
played it with), both seats playing the person rules, and every line of the notation is checked
against it -- the hands, each side's card, the dice, the influence, the draws, VP and DEFCON, the
result (tools/lib/tsn.py). A difference is a failure: nothing is written. The replay goes flat into
data/replays/ (TS_REPLAYS_DIR overrides) as tsn_<site>.tslog.json unless --output names a file.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Optional, Sequence

import ts_engine as ts  # noqa: F401  (imported first: require_fresh checks this module)
from tools.lib.engine_fingerprint import require_fresh
from tools.lib.tsn import TsnError, TsnMismatch, convert, game_id, parse_tsn, summary_lines, to_replay
from web.server.replay import replays_dir


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tsn", nargs="+", help="TSN files exported by twilightstruggle.app")
    p.add_argument("--output", help="the replay's path (one input only); default <replays dir>/<game id>.tslog.json")
    p.add_argument("--game-id", help="the replay's game id (one input only); default tsn_<Site tag>")
    p.add_argument("--check-only", action="store_true", help="re-drive and check, write nothing")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    require_fresh()
    if (a.output or a.game_id) and len(a.tsn) > 1:
        raise SystemExit("--output and --game-id name one replay: give one TSN file")
    failed = 0
    for path in a.tsn:
        try:
            with open(path, encoding="utf-8") as f:
                game = parse_tsn(f.read())
            conv = convert(game)
        except (TsnError, TsnMismatch) as e:
            print(f"FAILED {path}: {e}", file=sys.stderr)
            failed += 1
            continue
        stem = os.path.splitext(os.path.basename(path))[0]
        gid = a.game_id or game_id(game, f"tsn_{stem}")
        print(f"ok {path}: the notation and the re-driven game agree")
        for line in summary_lines(conv):
            print(line)
        if not a.check_only:
            out = a.output or os.path.join(replays_dir(), f"{gid}.tslog.json")
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            print(f"  wrote {to_replay(conv, gid).save(out)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
