"""Branching a trained network into RELATIVE_EFFECTS without changing what it computes (owner, 2026-11-26).

RELATIVE_EFFECTS (`relative_effects`, ts.OBS_FEATURE_RELATIVE_EFFECTS) puts the persistent-effect bits (globals 12-56)
in the observer's frame: a USSR observer's mirrored pairs (ts.OBS_RELATIVE_EFFECT_PAIRS) are swapped, and the two
space-attempt slots (bits 43/44) read the observer's own attempts. A US observer's view is unchanged.

A network that reads only USSR rows -- an A39 (--ladder-side-nets) network's USSR copy, or the USSR network taken out
alone -- is branched by swapping the columns of each pair in every input layer that reads the global block raw
(`GLOBAL_INPUT_WEIGHTS`), and in their Adam moments: W' v' = W P P v = W v, so it computes exactly what it did wherever
the information is the same. The attempt slots are not a permutation (a USSR observer read the US's attempts and now
reads its own; both are also in globals 59/60, its own and the opponent's space turns used), so their columns stay.
A network that reads both sides through one set of weights (A8, A38's shared trunk) cannot be branched this way --
the swap would be right for its USSR rows and wrong for its US rows -- and is refused."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Tuple, cast

import torch
from torch import nn

import ts_engine as ts

from ai.models.coldwar_net_v2 import STATIC_BOARD_SLOTS

RELATIVE_EFFECTS = int(ts.OBS_FEATURE_RELATIVE_EFFECTS)
#: Input layers that read the 100-float global block raw, by parameter name (without a side prefix): the grouped and
#: entity trunks' global projection, and the token path's global token.
GLOBAL_INPUT_WEIGHTS = ("global_proj.0.weight", "tok_global_in.weight")
#: Input layers that read the whole observation raw: a network with one cannot be branched (refused).
_WHOLE_INPUT_WEIGHTS = ("lad_in.0.weight", "mlp_in.0.weight")
USSR_PREFIX = "ussr_net."


def swapped_columns() -> List[Tuple[int, int]]:
    """The global-block columns RELATIVE_EFFECTS swaps for a USSR observer: (the US's effect, the USSR's)."""
    g = int(ts.OBS_GLOBAL_EFFECT_BITS)
    return [(g + int(a), g + int(b)) for a, b in ts.OBS_RELATIVE_EFFECT_PAIRS]


def ussr_prefixes(keys: List[str], side_only: Optional[str]) -> List[str]:
    """The key prefixes of the networks in a state that read USSR rows only. Raises for a network reading both."""
    if any(k.startswith(USSR_PREFIX) for k in keys):
        return [USSR_PREFIX]
    if side_only == "ussr":
        return [""]
    if side_only == "us":
        return []
    raise ValueError("relative_effects can be added on resume only to a --ladder-side-nets (A39) state or one side's "
                     "network taken out of one: a network reading both sides through one set of weights cannot be "
                     "permuted to compute what it did (the swap is right for its USSR rows and wrong for its US rows)")


def _swap_(t: torch.Tensor, cols: List[Tuple[int, int]]) -> torch.Tensor:
    out = t.clone()
    for a, b in cols:
        out[:, a], out[:, b] = t[:, b], t[:, a]
    return out


def _input_keys(keys: List[str], prefixes: List[str]) -> List[str]:
    for p in prefixes:
        bad = [p + n for n in _WHOLE_INPUT_WEIGHTS if p + n in keys]
        if bad:
            raise ValueError(f"relative_effects cannot be added to a network reading the whole observation through "
                             f"one layer ({', '.join(bad)}): only the global block's own projections are permuted")
    return [p + n for p in prefixes for n in GLOBAL_INPUT_WEIGHTS if p + n in keys]


def permute_state_dict_(sd: MutableMapping[str, Any], prefixes: List[str]) -> List[str]:
    """Swap the pair columns of every global input layer under `prefixes`, in place; returns the keys permuted."""
    keys = _input_keys(list(sd), prefixes)
    cols = swapped_columns()
    for k in keys:
        sd[k] = _swap_(sd[k], cols)
    return keys


def permute_optimizer_(opt: Mapping[str, Any], names: List[str], keys: List[str]) -> int:
    """Swap the same columns of those parameters' Adam moments (indexed by `optimizer_param_names`); returns how
    many parameters had moments."""
    cols = swapped_columns()
    flat = [int(i) for g in opt["param_groups"] for i in g["params"]]
    done = 0
    for k in keys:
        if k not in names:
            continue
        st = opt["state"].get(flat[names.index(k)])
        if not st:
            continue
        for m in ("exp_avg", "exp_avg_sq"):
            if m in st:
                st[m] = _swap_(st[m], cols)
        done += 1
    return done


@torch.no_grad()
def permute_module_(net: nn.Module) -> List[str]:
    """`permute_state_dict_` on a live network's parameters (a restored pool member): its USSR copy's global input
    layers. Refuses a network reading both sides through one set of weights."""
    params = dict(net.named_parameters())
    prefixes = ussr_prefixes(list(params), getattr(net, "side_only", None))
    keys = _input_keys(list(params), prefixes)
    cols = swapped_columns()
    for k in keys:
        params[k].copy_(_swap_(params[k].detach(), cols))
    return keys


def branch_resume_blob_(blob: Dict[str, Any]) -> List[str]:
    """Permute a resume state for RELATIVE_EFFECTS: the network, pi_ref, any weight average and the Adam moments.
    Returns the keys permuted in the network."""
    side_only = blob.get("side_only")
    sd = blob["model_state_dict"]
    prefixes = ussr_prefixes(list(sd), side_only)
    keys = permute_state_dict_(sd, prefixes)
    for other in ("reference_state_dict", "ema_state_dict"):
        if blob.get(other) is not None:
            permute_state_dict_(blob[other], prefixes)
    if blob.get("optimizer_state_dict") is not None and keys:
        names = blob.get("optimizer_param_names")
        if names is None:
            raise ValueError("relative_effects on resume needs the state's optimizer_param_names to permute the Adam "
                             "moments; pass --resume-fresh-optimizer to drop them")
        permute_optimizer_(blob["optimizer_state_dict"], list(names), keys)
    for refused in ("head_init_state",):
        if blob.get(refused):
            raise ValueError(f"relative_effects on resume does not permute {refused}")
    return keys


# --------------------------------------------------------------------------------------------- P59: LAST_PLAY

LAST_PLAY = int(ts.OBS_FEATURE_LAST_PLAY)
#: The layers a LAST_PLAY network reads its new inputs through (ai/models/ladder_net.py, `_split_input`): the grouped
#: board projection and the token path's country tokens read the rows (26 -> 28 slots), the per-country heads read a
#: country's row beside its token and the trunk context, the global projection reads the global group (8 floats more).
LAST_PLAY_INPUT_WEIGHTS = ("lad_board.0.weight", "global_proj.0.weight", "pe_country.0.weight", "pe_macro.0.weight",
                           "tok_country_in.weight", "tok_global_in.weight")


def _row_sources(width_old: int, width_new: int) -> torch.Tensor:
    """For the grouped board projection: each new input column's old column, -1 for a new one. The columns are the
    kept slots of 84 rows (26 slots before, 28 after), in order; the two new slots of every row are new."""
    static = len(STATIC_BOARD_SLOTS)
    if (width_old, width_new) == (84 * 26, 84 * 28):
        old_slots, new_slots = list(range(26)), list(range(28))
    elif (width_old, width_new) == (84 * (26 - static), 84 * (28 - static)):
        old_slots = [s for s in range(26) if s not in STATIC_BOARD_SLOTS]
        new_slots = [s for s in range(28) if s not in STATIC_BOARD_SLOTS]
    else:
        raise ValueError(f"last_play: a board projection reading {width_old} inputs is not one this branch knows")
    old_at = {(c, s): c * len(old_slots) + i for c in range(84) for i, s in enumerate(old_slots)}
    return torch.tensor([old_at.get((c, s), -1) for c in range(84) for s in new_slots], dtype=torch.long)


def _insert_sources(width_old: int, at: int, n: int) -> torch.Tensor:
    return torch.tensor(list(range(at)) + [-1] * n + list(range(at, width_old)), dtype=torch.long)


def last_play_sources(key: str, old: torch.Tensor, new: torch.Tensor, saved: Mapping[str, Any]) -> torch.Tensor:
    """Which old input column each of a LAST_PLAY network's input columns of `key` reads (-1: one of the block's, new).
    Raises for a layer this branch does not know, rather than widening it some way that might not compute the same."""
    name = next((n for n in LAST_PLAY_INPUT_WEIGHTS if key.endswith(n)), None)
    if name is None or old.dim() != 2 or new.dim() != 2 or old.shape[0] != new.shape[0]:
        raise ValueError(f"last_play cannot be added to a network whose {key} changes shape "
                         f"{tuple(old.shape)} -> {tuple(new.shape)}: only its input projections are widened")
    prefix = key[:-len(name)]
    w_old, w_new = int(old.shape[1]), int(new.shape[1])
    if name == "lad_board.0.weight":
        return _row_sources(w_old, w_new)
    if name in ("global_proj.0.weight", "tok_global_in.weight"):
        if w_new - w_old != 8:
            raise ValueError(f"last_play: {key} grows {w_old} -> {w_new}, not by the block's 8 globals")
        return _insert_sources(w_old, w_old, 8)          # the block's globals follow every earlier global
    if name == "tok_country_in.weight":
        if (w_old, w_new) != (26, 28):
            raise ValueError(f"last_play: {key} reads {w_old} slots, not a country row's 26")
        return _insert_sources(w_old, w_old, 2)
    # A per-country head: [token | the row's slots | trunk context]; the two new slots end the row part.
    if w_new - w_old != 2:
        raise ValueError(f"last_play: {key} grows {w_old} -> {w_new}, not by a row's 2 slots")
    trunk = saved.get(prefix + "pe_trunk.weight")
    ctx_w = int(trunk.shape[0]) if isinstance(trunk, torch.Tensor) else 0
    return _insert_sources(w_old, w_old - ctx_w, 2)


def _widen_cols(t: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    out = t.new_zeros((t.shape[0], int(src.numel())))
    have = src >= 0
    out[:, have.to(t.device)] = t[:, src[have].to(t.device)]
    return out


def grow_last_play_state_dict(saved: Mapping[str, Any], target: Mapping[str, Any]
                              ) -> Tuple[Dict[str, Any], Dict[str, torch.Tensor]]:
    """`saved` with every input layer widened to `target`'s shape for LAST_PLAY: the old columns where they were, the
    block's columns zero, so the network computes exactly what it did (the block's inputs reach nothing yet). Returns
    the new state dict and, for each widened key, its column sources (for the Adam moments)."""
    if any("region_attn." in k for k in saved):
        raise ValueError("last_play cannot be added to a network with region attention: its inputs are the country "
                         "head's, which this branch does not widen")
    out = dict(saved)
    sources: Dict[str, torch.Tensor] = {}
    for k, t in target.items():
        s = saved.get(k)
        if not isinstance(s, torch.Tensor) or not isinstance(t, torch.Tensor) or s.shape == t.shape:
            continue
        src = last_play_sources(k, s, t, saved)
        if int(src.numel()) != int(t.shape[1]):
            raise ValueError(f"last_play: {k} would be {int(src.numel())} wide, the model's is {int(t.shape[1])}")
        out[k] = _widen_cols(s, src)
        sources[k] = src
    if not sources:
        raise ValueError("last_play: no input layer of the saved network differs from the model's -- is the model "
                         "built with last_play in --obs-features?")
    return out, sources


def grow_last_play_optimizer_(opt: Mapping[str, Any], names: List[str], sources: Mapping[str, torch.Tensor]) -> int:
    """Widen the Adam moments of the widened parameters the same way, the block's columns starting at zero (indexed by
    `optimizer_param_names`); returns how many parameters had moments."""
    flat = [int(i) for g in opt["param_groups"] for i in g["params"]]
    done = 0
    for k, src in sources.items():
        if k not in names:
            continue
        st = opt["state"].get(flat[names.index(k)])
        if not st:
            continue
        for m in ("exp_avg", "exp_avg_sq"):
            if m in st:
                st[m] = _widen_cols(st[m], src)
        done += 1
    return done


def grow_last_play_blob_(blob: Dict[str, Any], target: Mapping[str, Any]) -> List[str]:
    """Widen a resume state for LAST_PLAY to the model's shapes (`target`, its state dict): the network, pi_ref, any
    weight average and the Adam moments. Returns the keys widened in the network."""
    blob["model_state_dict"], sources = grow_last_play_state_dict(blob["model_state_dict"], target)
    for other in ("reference_state_dict", "ema_state_dict"):
        if blob.get(other) is not None:
            blob[other], _ = grow_last_play_state_dict(blob[other], target)
    if blob.get("optimizer_state_dict") is not None:
        names = blob.get("optimizer_param_names")
        if names is None:
            raise ValueError("last_play on resume needs the state's optimizer_param_names to widen the Adam moments; "
                             "pass --resume-fresh-optimizer to drop them")
        grow_last_play_optimizer_(blob["optimizer_state_dict"], list(names), sources)
    for refused in ("head_init_state",):
        if blob.get(refused):
            raise ValueError(f"last_play on resume does not widen {refused}")
    return sorted(sources)


@torch.no_grad()
def grow_last_play_module(net: nn.Module, bits: int) -> nn.Module:
    """A copy of `net` (a restored pool member) that reads the feature set `bits` added to its own, LAST_PLAY among
    them: built at the wider shape, with the saved weights widened by zero columns, so it plays what it did."""
    if not callable(getattr(net, "ladder_config", None)):
        raise ValueError("last_play can be added only to a LadderNet")
    config: Dict[str, Any] = dict(cast(Any, net).ladder_config())
    had = int(getattr(net, "obs_feature_bits", 0) or 0)
    grown = type(net)(**{**config, "obs_features": had | int(bits)})
    p = next(net.parameters())
    grown = grown.to(device=p.device)
    sd, _ = grow_last_play_state_dict(net.state_dict(), grown.state_dict())
    for k in [k for k in sd if k.endswith("obs_features")]:
        sd[k] = torch.tensor(had | int(bits), dtype=torch.int64)
    grown.load_state_dict(sd)
    for attr in ("side_only",):
        if hasattr(net, attr):
            setattr(grown, attr, getattr(net, attr))
    grown.train(net.training)
    return grown
