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
import ts_engine as ts

#: The shares of a spec must sum to 1 within this.
SHARE_TOLERANCE = 1e-6


@dataclass(frozen=True)
class TemperaturePairs:
    """The run's pairs: per pair the US's and the USSR's temperature and the share of games that draw it."""

    us: Tuple[float, ...]
    ussr: Tuple[float, ...]
    shares: Tuple[float, ...]
    #: Each pair's name in the metrics, in place of "<us>-<ussr>" (--explore-windows: the turn's explorer); () none.
    names: Tuple[str, ...] = ()

    def __len__(self) -> int:
        return len(self.shares)

    def canonical(self) -> List[str]:
        """The spec as recorded (metadata, run codes): one "us,ussr:share" string per pair, in the given order."""
        return [f"{u:g},{s:g}:{w:g}" for u, s, w in zip(self.us, self.ussr, self.shares)]

    def label(self, k: int) -> str:
        """Pair k's name in the metrics: "<us>-<ussr>" (tpair/1-0.3/...), or its given name (`names`)."""
        if self.names:
            return self.names[k]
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


# --- P64 change 3c (owner, 2026-12-08): exploring windows -------------------------------------------------------------

#: --explore-headline: "t1" samples every headline card choice at temperature 1 for both seats in every turn; "draw"
#: gives a headline choice its turn's temperatures like any other row.
EXPLORE_HEADLINE_MODES = ("t1", "draw")
#: The turn's draw, in pair order: nobody explores, the US does, the USSR does (the metrics' tpair/explorer-<draw>/).
EXPLORE_DRAWS = ("none", "us", "ussr")


@dataclass(frozen=True)
class ExploreWindows:
    """--explore-windows: every move is sampled at `sharp`, except that each turn draws its explorer -- nobody, the US or
    the USSR, by `shares` (in that order), independently of every earlier draw -- whose moves that turn are sampled at
    `explorer`; headline card choices at temperature 1 for both seats (`headline` "t1") or at the turn's temperatures
    ("draw"). Carried by the pairs' plumbing (`pairs()`): pair k is draw k, (sharp, sharp), (explorer, sharp) and
    (sharp, explorer), redrawn at each turn's pre-deal park instead of once a game, so the value heads' inputs (1 - own,
    1 - opponent's) say who explores this turn -- (0.7, 0.7) nobody, (0, 0.7) I do, (0.7, 0) the opponent does, at the
    default temperatures -- and the play pair is the sharp pair, nobody's."""

    sharp: float
    explorer: float
    shares: Tuple[float, float, float]
    headline: str

    def pairs(self) -> TemperaturePairs:
        s, e = self.sharp, self.explorer
        return TemperaturePairs(us=(s, e, s), ussr=(s, s, e), shares=self.shares,
                                names=tuple(f"explorer-{d}" for d in EXPLORE_DRAWS))

    def record(self) -> Dict[str, Any]:
        """The settings as recorded in metadata, under the CLI's own names (launch_flags rebuilds the command)."""
        return {"explore_windows": True, "explore_temps": [self.sharp, self.explorer],
                "explore_shares": list(self.shares), "explore_headline": self.headline}


def make_explore_windows(temps: Sequence[float], shares: Sequence[float], headline: str) -> ExploreWindows:
    """--explore-temps SHARP EXPLORER, --explore-shares NOBODY US USSR and --explore-headline. Refuses a temperature that
    is not positive (0 is greedy: no policy gradient), a sharp temperature not below the explorer's, shares that are not
    positive or do not sum to 1, and an unknown headline mode."""
    if len(temps) != 2 or len(shares) != 3:
        raise ValueError("--explore-temps takes SHARP EXPLORER and --explore-shares NOBODY US USSR")
    sharp, explorer = float(temps[0]), float(temps[1])
    if not (np.isfinite(sharp) and np.isfinite(explorer)) or sharp <= 0.0 or explorer <= 0.0:
        raise ValueError(f"--explore-temps {sharp:g} {explorer:g}: both temperatures must be positive; 0 (greedy) is "
                         "refused: a deterministic move carries no policy gradient")
    if not sharp < explorer:
        raise ValueError(f"--explore-temps {sharp:g} {explorer:g}: the sharp temperature must be below the explorer's")
    w = tuple(float(x) for x in shares)
    if any(not np.isfinite(x) or x <= 0.0 for x in w):
        raise ValueError(f"--explore-shares {' '.join(f'{x:g}' for x in w)}: every share must be positive")
    if abs(sum(w) - 1.0) > SHARE_TOLERANCE:
        raise ValueError(f"--explore-shares: the shares sum to {sum(w):g}, not 1")
    if headline not in EXPLORE_HEADLINE_MODES:
        raise ValueError(f"--explore-headline must be one of {EXPLORE_HEADLINE_MODES}, got {headline!r}")
    return ExploreWindows(sharp, explorer, (w[0], w[1], w[2]), str(headline))


#: The observation's layout the headline detector reads (engine/src/observation.cpp; v2.3): the card block's 110 rows
#: of 14 floats just before the 100 globals, which end the base observation (optional blocks come after it).
_CARD_ROWS, _CARD_WIDTH, _GLOBALS = 110, 14, 100
#: Card slot 13 (card_slots::ACTIVE_CARD): 1.0 for a card resolving now (or my own committed headline pick), 0.6 for a
#: suspended one, 0.3 for the second headline committed while the first resolves (and box 4's revealed headline).
_ACTIVE_SLOT = 13
#: Globals: 9 is current_phase / 6; 72 + t the decision type's one-hot; 72 + 19 headline_stage / 3.
_PHASE_GLOBAL, _DECISION_GLOBAL, _HEADLINE_STAGE_GLOBAL = 9, 72, 72 + 19


def headline_choice_rows(obs: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """(B,) bool: the rows that are a headline card choice, read from each row's observation (the decider's, any
    feature set: only the base's slots are read) and mask alone -- the rollout root's `is_headline_choice(state)`
    (phase HEADLINE, headline_stage 0, a SELECT_CARD decision, no card resolving) without a per-env state copy: the
    phase slot at HEADLINE, the stage slot at 0, the SELECT_CARD one-hot, no card row marked resolving or suspended
    (ACTIVE_CARD at 0.6 or more), and every legal move a SELECT_CARD slot. Held to the reference on random games of
    both sides by tests/training/test_explore_windows.py."""
    g0 = int(ts.OBS_SIZE) - _GLOBALS
    c0 = g0 - _CARD_ROWS * _CARD_WIDTH
    phase = obs[:, g0 + _PHASE_GLOBAL] * 6.0
    hl = (phase - float(int(ts.Phase.HEADLINE))).abs() < 0.25
    hl &= obs[:, g0 + _HEADLINE_STAGE_GLOBAL] == 0.0
    hl &= obs[:, g0 + _DECISION_GLOBAL + int(ts.DecisionType.SELECT_CARD)] > 0.5
    active = obs[:, c0:g0].reshape(obs.shape[0], _CARD_ROWS, _CARD_WIDTH)[:, :, _ACTIVE_SLOT]
    hl &= ~(active > 0.45).any(dim=1)
    legal = masks > 0
    card = int(ts.FLAT_CARD)
    in_cards = legal[:, card:card + _CARD_ROWS].sum(dim=1)
    hl &= (in_cards > 0) & (in_cards == legal.sum(dim=1))
    return hl
