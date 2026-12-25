"""Which steps a weight average covers, read from its name, and the standard window of a run's SWA.

Standard library only: tools/leaderboard.py imports it, and CI builds the leaderboard page with plain python3.
"""

from __future__ import annotations

import os
import re
from typing import Optional, Tuple

#: The steps (in millions) an average covers, from its file name or label: `swa_30000-30400M` or `...@30000..30400M`.
_WINDOW_RE = re.compile(r"(?:^swa_(\d+)-(\d+)M|@(\d+)\.\.(\d+)M)$")
#: The standard window of a run's SWA, in M steps (owner, 2026-12-25; 80 before): every read and "the final SWA".
SWA_WINDOW_M = 400


def average_window(path: str) -> Optional[Tuple[int, int]]:
    """(from, to) in M steps of the average at `path` (.pt or .onnx, or a label), None for anything else."""
    m = _WINDOW_RE.search(re.sub(r"\.(pt|onnx)$", "", os.path.basename(path)))
    return None if m is None else (int(m.group(1) or m.group(3)), int(m.group(2) or m.group(4)))
