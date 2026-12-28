"""Normalised layers scaled back to an earlier size on resume (P68, `--resume-rescale-norms-from`).

A Linear whose output goes straight into a LayerNorm computes the same function at any size of (weight, bias) together:
LN((f W) x + f b) = LN(W x + b), up to the LayerNorm's epsilon. What its size does set is how far a step turns it:
Adam's step has about one size per element whatever the weight's, so the angle a step turns the layer by goes as
1 / ||W||. The base's such layers grew 4-6x between 600M and 30,400M steps
(research/log/E9_weight_norms_and_effective_step.md). Scaling them back gives a trained network a young one's turn per
step without changing what it plays.

* **Which layers**: every Linear directly followed by its LayerNorm inside an `nn.Sequential`, found from the model's own
  modules (`normed_linears`), every side's network alike. Everything else is left alone. --ladder-head-norm's
  LayerNorms sit outside their heads' Sequentials, so a network with them is refused rather than half rescaled. So is
  one with a module that adds to such a layer's output before its LayerNorm (`ADDS_BEFORE_NORM`): LN(f (W x + b) + e) is
  not LN(W x + b + e), the addend would count 1 / f times as much.
* **The factor**: f = ||W in the snapshot|| / ||W in the state||, Frobenius, on the weight alone, one factor per layer,
  applied to its weight and bias. pi_ref and an --ema-weights average take the network's factors, so they keep their
  relation to it.
* **Adam**: the loss is unchanged, so a gradient in the scaled weight is 1 / f of the old one: the first moment is divided
  by f and the second by f^2. The step count stays. Decoupled weight decay is proportional to the weight and
  needs nothing.
* **Not exact, in two small ways**: the LayerNorm divides by sqrt(var + eps), and after scaling the same eps weighs as
  eps / f^2 did; and f W is rounded to float32.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import torch
import torch.nn as nn


#: LadderNet's modules whose output is added between a normalised Linear and its LayerNorm: level 1's read-in (P67) and the
#: turn record's readers (P65) into the fusion layer, the temperature inputs (P64) into the value heads' first layers.
ADDS_BEFORE_NORM: Dict[str, str] = {
    "level1": "--ladder-level1-layers", "value_temp": "--temperature-pairs / --explore-windows",
    **{f"rec_{r}_out": "a turn-record reader" for r in ("trunk", "scatter", "gru")}}


def normed_linears(model: nn.Module) -> List[str]:
    """The module names of every Linear directly followed by a LayerNorm over its output in an nn.Sequential. Refuses a
    network where the size of such a layer is part of the function, so every caller may scale the layers it is given."""
    adds = sorted({leaf for n, _ in model.named_modules() for leaf in (n.rpartition(".")[2],) if leaf in ADDS_BEFORE_NORM})
    if adds:
        raise ValueError(f"the normalised layers cannot be scaled in a network with {adds[0]} ({ADDS_BEFORE_NORM[adds[0]]}): "
                         "it adds to such a layer's output before the LayerNorm, so the layer's size is part of the function")
    if any(".head_norms." in f".{n}." for n, _ in model.named_modules()):
        raise ValueError("rescaling the normalised layers is not defined under --ladder-head-norm: its LayerNorms sit "
                         "outside the heads they follow")
    out: List[str] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Sequential):
            continue
        kids = list(mod.named_children())
        for (leaf, a), (_, b) in zip(kids, kids[1:]):
            if isinstance(a, nn.Linear) and isinstance(b, nn.LayerNorm):
                if tuple(b.normalized_shape) != (a.out_features,):
                    raise ValueError(f"{name}.{leaf}: the LayerNorm after it is not over its output")
                out.append(f"{name}.{leaf}" if name else leaf)
    return out


def other_matrices(sd: Mapping[str, torch.Tensor], layers: Sequence[str]) -> List[str]:
    """The names of every weight matrix the rescale leaves alone."""
    done = {f"{n}.weight" for n in layers}
    return [n for n, t in sd.items() if t.dim() == 2 and t.is_floating_point() and n not in done]


def rescale_factors(sd: Mapping[str, torch.Tensor], snapshot: Mapping[str, torch.Tensor],
                    layers: Sequence[str]) -> Dict[str, float]:
    """{layer: f}, f taking the layer's weight to its Frobenius norm in `snapshot`."""
    if not layers:
        raise ValueError("no Linear of this network is followed by a LayerNorm: there is nothing to rescale")
    out: Dict[str, float] = {}
    for n in layers:
        key = f"{n}.weight"
        if key not in sd or key not in snapshot:
            raise ValueError(f"{key} is missing from the {'resume state' if key not in sd else 'snapshot'}")
        a, b = sd[key], snapshot[key]
        if a.shape != b.shape:
            raise ValueError(f"{key} is {tuple(a.shape)} in the resume state and {tuple(b.shape)} in the snapshot: the "
                             "target norms must come from the same network")
        now, then = float(a.double().norm()), float(b.double().norm())
        if not (now > 0.0 and then > 0.0):
            raise ValueError(f"{key}: norm {now} in the resume state, {then} in the snapshot")
        out[n] = then / now
    return out


def _factor_of(name: str, factors: Mapping[str, float]) -> float:
    mod, _, leaf = name.rpartition(".")
    return factors.get(mod, 1.0) if leaf in ("weight", "bias") else 1.0


def rescale_state_dict(sd: Mapping[str, torch.Tensor], factors: Mapping[str, float]) -> Dict[str, torch.Tensor]:
    """`sd` with each layer's weight and bias multiplied by its factor (in float64, stored in the tensor's dtype)."""
    out: Dict[str, torch.Tensor] = {}
    for name, t in sd.items():
        f = _factor_of(name, factors)
        out[name] = t.clone() if f == 1.0 else (t.double() * f).to(t.dtype)
    return out


def rescale_optimizer_state(saved: Dict[str, Any], names: Sequence[str], factors: Mapping[str, float]) -> Dict[str, Any]:
    """An Adam state for the rescaled network; `names` are the parameters' names in the order the state indexes."""
    state: Dict[Any, Any] = {}
    for idx, st in saved["state"].items():
        f = _factor_of(names[int(idx)], factors)
        new = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in st.items()}
        unknown = set(st) - {"step", "exp_avg", "exp_avg_sq"}
        if unknown:
            raise ValueError(f"the optimiser state holds {sorted(unknown)}, whose rescaling is not defined")
        if f != 1.0:
            for key, power in (("exp_avg", 1), ("exp_avg_sq", 2)):
                if key in st:
                    new[key] = (st[key].double() / f ** power).to(st[key].dtype)
        state[idx] = new
    return {"state": state, "param_groups": [dict(g) for g in saved["param_groups"]]}


def turn_degrees(a: torch.Tensor, b: torch.Tensor) -> float:
    """The angle between two weight matrices as vectors, in float64 (float32's rounding reads as ~0.03 degrees)."""
    x, y = a.double().flatten(), b.double().flatten()
    x, y = x / x.norm(), y / y.norm()
    return float(torch.rad2deg(2.0 * torch.atan2((x - y).norm(), (x + y).norm())))


def factor_lines(sd: Mapping[str, torch.Tensor], factors: Mapping[str, float]) -> Tuple[List[str], List[str]]:
    """(one line per scaled layer with its norms and factor, the names of the matrices left alone); `sd` the parameters."""
    scaled = [f"{n}: {float(sd[f'{n}.weight'].double().norm()):.2f} -> "
              f"{float(sd[f'{n}.weight'].double().norm()) * f:.2f} (x{f:.4f})" for n, f in factors.items()]
    return scaled, other_matrices(sd, list(factors))
