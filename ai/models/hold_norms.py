"""The normalised layers held at one size while they train (`--hold-norms`).

A Linear directly followed by its LayerNorm computes the same function at any size of (weight, bias) together
(ai/models/rescale.py), and its loss gradient has no component along that size. Adam's step has about one size per
element whatever the weight's, so it always lengthens the weight, and the angle it turns the layer by goes as
lr / ||W||: a run whose schedule holds the rate constant still takes ever smaller turns, a decay nobody set
(research/log/E9_weight_norms_and_effective_step.md). Held, the norm stays where it was when the option was switched
on, and the learning rate alone sets the turn.

* **Which layers**: `ai.models.rescale.normed_linears`, every side's network alike. The layers with no LayerNorm after them
  -- the heads' output layers, the per-country head, the branch and play-mode heads -- are not held: their size is part of
  the function (the logits' scale). They keep their own growth and the implicit decay that comes with it.
* **How**: after every optimiser step -- the update's and every auxiliary fit's, which share the optimiser -- weight and
  bias are multiplied by target / ||weight|| (Frobenius, the weight alone, as the rescale measures it). The function is
  unchanged at every step, up to the LayerNorm's epsilon.
* **Adam's moments are left alone**: one step lengthens a layer by about 1e-7 of its norm (the wide run at 2,400M: a step of
  3e-4 to 4.5e-4 of the norm, at right angles to it), so their scale is the weight's throughout. That is also float32's own
  resolution, so a single projection is mostly rounding; each measures the norm afresh against the same target, so the
  rounding does not add up.
* **Weight decay is off on the held layers** (`make_optimizer`'s `held`): decay only shrinks the weight, which the
  projection undoes, so on them it would do nothing but add rounding.
* **The rate** (`--hold-norms-rate STEPS:MULT ...`): a multiplier of the scheduled rate on the held layers alone, linear in
  log(multiplier) against log(steps) between the points and constant outside them, so two points are a power law. It exists
  to write the implicit decay down: a free run's relative step is lr(t) / N(t), the held one's lr(t) m(t) / N0, equal at
  m(t) = N0 / N(t). It must not reach the layers that are not held, which still decay on their own.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ai.models.rescale import normed_linears, turn_degrees

#: The held layers' turn is measured over intervals of this many environment steps.
TURN_EVERY = 10_000_000


def held_parameters(model: nn.Module) -> List[str]:
    """The parameter names `--hold-norms` holds: weight and bias of every Linear a LayerNorm follows."""
    layers = normed_linears(model)
    if not layers:
        raise ValueError("--hold-norms: no Linear of this network is followed by a LayerNorm, there is nothing to hold")
    names = {n for n, _ in model.named_parameters()}
    return [p for n in layers for p in (f"{n}.weight", f"{n}.bias") if p in names]


def parse_rate(points: Sequence[str]) -> List[Tuple[float, float]]:
    """`STEPS:MULT` points, sorted by steps; both positive, no step twice."""
    out: List[Tuple[float, float]] = []
    for p in points:
        a, sep, b = str(p).partition(":")
        try:
            steps, mult = float(a), float(b)
        except ValueError:
            raise ValueError(f"--hold-norms-rate takes STEPS:MULT points, got {p!r}") from None
        if not sep or not (math.isfinite(steps) and math.isfinite(mult) and steps > 0.0 and mult > 0.0):
            raise ValueError(f"--hold-norms-rate: steps and multiplier must be positive, got {p!r}")
        out.append((steps, mult))
    out.sort()
    if len({s for s, _ in out}) != len(out):
        raise ValueError("--hold-norms-rate gives one step count twice")
    return out


def rate_multiplier(steps: float, points: Sequence[Tuple[float, float]]) -> float:
    """The held layers' multiplier at `steps` (1 with no points)."""
    if not points:
        return 1.0
    if steps <= points[0][0]:
        return points[0][1]
    for (s0, m0), (s1, m1) in zip(points, points[1:]):
        if steps <= s1:
            w = math.log(steps / s0) / math.log(s1 / s0)
            return m0 * (m1 / m0) ** w
    return points[-1][1]


class NormHold:
    """Holds a model's normalised layers at their target norms after every step of the optimiser it is attached to."""

    def __init__(self, model: nn.Module, targets: Optional[Mapping[str, float]] = None) -> None:
        held_parameters(model)                      # refuses a network with nothing to hold
        self.layers = normed_linears(model)
        params = dict(model.named_parameters())
        self.weights = [params[f"{n}.weight"] for n in self.layers]
        #: Each layer's weight and bias, and the layer each belongs to.
        self._scaled: List[torch.Tensor] = []
        self._layer_of: List[int] = []
        for i, n in enumerate(self.layers):
            for p in (f"{n}.weight", f"{n}.bias"):
                if p in params:
                    self._scaled.append(params[p])
                    self._layer_of.append(i)
        now = [float(x) for x in self._norms()]
        if targets is not None and set(targets) != set(self.layers):
            raise ValueError(f"the held norms are of {sorted(targets)}, this network's normalised layers are "
                             f"{sorted(self.layers)}")
        want = now if targets is None else [float(targets[n]) for n in self.layers]
        if not all(math.isfinite(x) and x > 0.0 for x in (*now, *want)):
            raise ValueError("--hold-norms: a layer's norm is zero or not finite")
        self.targets: Dict[str, float] = dict(zip(self.layers, want))
        self._target = torch.tensor(want, dtype=self.weights[0].dtype, device=self.weights[0].device)
        self._mark: List[torch.Tensor] = []
        self._mark_steps = 0

    def _norms(self) -> List[torch.Tensor]:
        return list(torch._foreach_norm([w.detach() for w in self.weights]))

    @torch.no_grad()
    def project(self) -> None:
        """Every held layer back to its target norm, weight and bias together. A layer the step did not touch has a factor
        of exactly 1 and keeps its bits."""
        factors = (self._target / torch.stack(self._norms())).unbind()
        torch._foreach_mul_(self._scaled, [factors[i] for i in self._layer_of])

    def attach(self, opt: torch.optim.Optimizer) -> None:
        """Project after every step `opt` takes; `opt` must train every held layer."""
        mine = {id(p) for g in opt.param_groups for p in g["params"]}
        if any(id(p) not in mine for p in self._scaled):
            raise ValueError("--hold-norms: the optimiser does not train every held layer")

        def _project(_opt: torch.optim.Optimizer, _args: Any, _kwargs: Any) -> None:
            self.project()

        opt.register_step_post_hook(_project)

    def mark(self, steps: int) -> None:
        """Measure the next turns from here."""
        self._mark = [w.detach().clone() for w in self.weights]
        self._mark_steps = int(steps)

    def turns(self, steps: int, every: int = TURN_EVERY) -> Optional[Dict[str, float]]:
        """Each held layer's turn (degrees) since the last mark once `steps` crosses a multiple of `every`, and the steps it
        spans; None in between. The stretch from a start or a resume to the first multiple is shorter than an interval and is
        not reported."""
        if int(steps) // every == self._mark_steps // every:
            return None
        whole = int(steps) - self._mark_steps >= 0.9 * every
        out = {n: turn_degrees(a, w.detach()) for n, a, w in zip(self.layers, self._mark, self.weights)}
        out["span_steps"] = float(int(steps) - self._mark_steps)
        self.mark(steps)
        return out if whole else None


def split_side(layer: str) -> Tuple[str, str]:
    """(side, layer) of a held layer's name: "ussr" for a --ladder-side-nets USSR copy, "us" for everything else (a shared
    network's layers too)."""
    return ("ussr", layer[len("ussr_net."):]) if layer.startswith("ussr_net.") else ("us", layer)
