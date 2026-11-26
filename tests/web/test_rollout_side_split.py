"""The page's rollout root on a per-side network (ts.side_split): leaf=decider, which would read the opponent's
critic, is refused, as ai/search/rollout_root.check_leaf_side refuses it in Python; the per-side leaves run."""
from pathlib import Path

from tests.web.js_runner import PUBLIC, run_ts


def test_a_per_side_model_refuses_the_deciders_leaf(tmp_path: Path) -> None:
    assert run_ts("side_split_rollout.ts", str(tmp_path), Path(PUBLIC).as_uri() + "/") == {"refused": True}
