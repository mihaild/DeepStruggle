"""P64 change 3 (owner, 2026-12-07): games at pairs of temperatures (`--temperature-pairs`).

Each game draws a (US, USSR) pair of sampling temperatures when it starts, from a small weighted set, and keeps it to
the end. A seat samples its moves from softmax(masked logits / its temperature), and the rollout row stores that
temperature and the log-probability at it: a move sampled at temperature t is on-policy for the policy at t, so the
update takes each row at its own temperature (the PPO surrogate, the KL stop and the KL to pi_ref, pi_ref tempered
alike), while the zero-avoiding term stays on the temperature-1 distribution -- on every learner row, or under
`--zero-avoid-temp1-only` (2026-12-08) on the rows sampled at temperature 1 only, its mean over them. The critic is told the pair: two inputs to
the win and VP heads, (1 - own temperature, 1 - the opponent's) (`ai/models/ladder_net.py`, `ValueTempInputs`), on the
decision, pre-deal and afterstate rows. At play the policy is read greedily as before and the value heads at the run's
**sharp pair** (`TemperaturePairs.sharp`): the lowest temperature each seat plays at among the pairs, which must itself
be one of the pairs -- for the plan's set, (0.3, 0.3), inputs (0.7, 0.7).

research/plans/P64_europe_and_late_war.md, "Games at pairs of temperatures".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

#: The shares of a spec must sum to 1 within this.
SHARE_TOLERANCE = 1e-6


@dataclass(frozen=True)
class TemperaturePairs:
    """The run's pairs: per pair the US's and the USSR's temperature and the share of games that draw it."""

    us: Tuple[float, ...]
    ussr: Tuple[float, ...]
    shares: Tuple[float, ...]

    def __len__(self) -> int:
        return len(self.shares)

    def canonical(self) -> List[str]:
        """The spec as recorded (metadata, run codes): one "us,ussr:share" string per pair, in the given order."""
        return [f"{u:g},{s:g}:{w:g}" for u, s, w in zip(self.us, self.ussr, self.shares)]

    def label(self, k: int) -> str:
        """Pair k's name in the metrics: "<us>-<ussr>" (tpair/1-0.3/...)."""
        return f"{self.us[k]:g}-{self.ussr[k]:g}"

    @property
    def sharp(self) -> Tuple[float, float]:
        """The pair the value heads are read at in play: each seat's lowest temperature (one of the pairs)."""
        return min(self.us), min(self.ussr)

    @property
    def trivial(self) -> bool:
        """One pair, (1, 1): every game samples at the policy, as without the flag."""
        return len(self) == 1 and self.us[0] == 1.0 and self.ussr[0] == 1.0

    def table(self) -> torch.Tensor:
        """(pairs, 2) float32: each pair's (US, USSR) temperature."""
        return torch.tensor(list(zip(self.us, self.ussr)), dtype=torch.float32)

    def draw(self, n: int) -> np.ndarray:
        """`n` games' pair indices, drawn by share from the run's sampling stream (torch's CPU generator, which
        --seed-sampling seeds and the resume state restores). One pair draws nothing, so the stream is untouched."""
        if n <= 0:
            return np.zeros(0, dtype=np.int64)
        if len(self) == 1:
            return np.zeros(n, dtype=np.int64)
        u = torch.rand(n, dtype=torch.float64).numpy()
        cum = np.cumsum(np.asarray(self.shares, dtype=np.float64))
        cum[-1] = 1.0 + 1e-12
        return np.searchsorted(cum, u, side="right").astype(np.int64)


def parse_temperature_pairs(spec: Sequence[str] | str | None) -> TemperaturePairs | None:
    """`--temperature-pairs`: "us,ussr:share" items (whitespace-separated, in one or several arguments), e.g.
    "1.0,1.0:0.4 1.0,0.3:0.15 0.3,1.0:0.15 0.3,0.3:0.3". None or empty is no pairs. Refuses a temperature that is not
    positive (exactly 0 is greedy: a deterministic move carries no policy gradient), a share that is not positive,
    shares that do not sum to 1, a pair given twice, and a set whose sharp pair (each seat's lowest temperature) is not
    one of its pairs (the value heads are read there in play, so it must be trained)."""
    if spec is None:
        return None
    items = spec.split() if isinstance(spec, str) else [t for s in spec for t in str(s).split()]
    if not items:
        return None
    us: List[float] = []
    ussr: List[float] = []
    shares: List[float] = []
    for item in items:
        try:
            temps, share = item.split(":")
            t_us, t_ussr = temps.split(",")
            u, s, w = float(t_us), float(t_ussr), float(share)
        except ValueError:
            raise ValueError(f"--temperature-pairs: {item!r} is not 'us,ussr:share' (e.g. 1.0,0.3:0.15)") from None
        if not (np.isfinite(u) and np.isfinite(s)) or u <= 0.0 or s <= 0.0:
            raise ValueError(f"--temperature-pairs: {item!r} -- every temperature must be positive; 0 (greedy) is "
                             "refused: a deterministic move carries no policy gradient")
        if not np.isfinite(w) or w <= 0.0:
            raise ValueError(f"--temperature-pairs: {item!r} -- every share must be positive")
        if (u, s) in zip(us, ussr):
            raise ValueError(f"--temperature-pairs: the pair ({u:g}, {s:g}) is given twice")
        us.append(u)
        ussr.append(s)
        shares.append(w)
    if abs(sum(shares) - 1.0) > SHARE_TOLERANCE:
        raise ValueError(f"--temperature-pairs: the shares sum to {sum(shares):g}, not 1")
    pairs = TemperaturePairs(tuple(us), tuple(ussr), tuple(shares))
    if pairs.sharp not in set(zip(us, ussr)):
        raise ValueError(f"--temperature-pairs: the sharp pair {pairs.sharp} (each seat's lowest temperature), at which "
                         "the value heads are read in play, is not one of the pairs, so its inputs would never be "
                         "trained; add it")
    return pairs


def episode_pair_stats(pairs: TemperaturePairs, episodes: Sequence[Tuple[int, Dict[str, Any]]]) -> Dict[str, float]:
    """Per pair, the games finished this iteration (`episodes`: (pair index, the episode record)): their count, each
    seat's win rate (over decided games), and the share of each ending reason seen (tpair/<us>-<ussr>/...)."""
    out: Dict[str, float] = {}
    for k in range(len(pairs)):
        group = [e for j, e in episodes if j == k]
        pre = f"tpair/{pairs.label(k)}/"
        out[pre + "games"] = float(len(group))
        if not group:
            continue
        winners = [str(e.get("winner", "")) for e in group]
        decided = [w for w in winners if w in ("US", "USSR")]
        if decided:
            out[pre + "us_win_rate"] = sum(w == "US" for w in decided) / len(decided)
            out[pre + "ussr_win_rate"] = sum(w == "USSR" for w in decided) / len(decided)
        reasons = [str(e.get("ending_reason", "")) for e in group]
        counted = [r for r in reasons if r]
        for r in sorted(set(counted)):
            out[pre + f"ending_frac_{r}"] = sum(x == r for x in counted) / len(counted)
    return out
