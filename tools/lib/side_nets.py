"""One side's network of a --ladder-side-nets (A39) state, taken out alone, and put back (owner, 2026-11-26).

An A39 LadderNet is two complete networks: its own modules play the US, `ussr_net.*` the USSR. A seat-locked run
(an exploiter of one seat) trains one of them only, so it is trained as that network alone -- a plain LadderNet with
the same structural flags (A8 for T1's), nothing of the other side built, run or kept in the optimizer -- and put back
beside the base's other side for anything that plays both seats (reads, the leaderboard).

`extract` takes a plain checkpoint (a state dict: a snapshot or an SWA) or a resume state. From a resume state it
keeps everything a branch needs: the side's weights, its pi_ref, its Adam moments mapped by parameter name, the step
counters and every RNG stream; it records `side_only`, which makes every launch resuming it seat-locked
(generic_trainer.check_side_only). `combine` is the inverse for plain checkpoints: the other side's keys are the
base's, bit for bit.

`combine_sides` and `combine_resume` put two such networks -- each side's specialist, trained alone from one base
state -- back together as one A39 network with nothing of the base left (owner, 2026-12-10: "with per-seat networks,
we can train single network with 'specialists' on both sides (and should be able to combine current ones into one)").
The base gives only the A39 layout: its key order and its parameter order. `combine_resume` also joins the two Adam
states by parameter name, each moment and step count the side's own, so the pair continues as one run."""

from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, List, Mapping, Optional

import torch

#: The key prefix of the USSR side's network in an A39 state dict; the US side's keys have none.
USSR_PREFIX = "ussr_net."
SIDES = ("us", "ussr")

#: Resume-state entries that hold no weights and are carried as they are.
_CARRIED = ("total_env_steps", "total_iterations", "iteration", "elapsed_seconds", "torch_rng_state",
            "torch_cuda_rng_state", "numpy_rng_state", "python_rng_state", "steps_since_ref_update",
            "env_game_rng_state", "seed", "seeds", "wolf_sp_ussr", "adv_std_ema", "adv_std_ema_steps", "ent_coef_seat",
            "setup_ent_coef", "level1_warmup_start")
#: The entries split by side.
_WEIGHTS = ("model_state_dict", "reference_state_dict", "optimizer_state_dict", "optimizer_param_names", "side_only",
            "extracted_from")
#: Entries that describe the pair of networks and mean nothing for one alone: left out (--side-independent-update: a
#: single network's update has no other side to keep apart).
_DROPPED = ("side_independent_update", "combined_from")
#: Entries a single-side branch cannot carry: refused rather than dropped when present.
_REFUSED = ("opponent_pool", "ema_state_dict", "active_search", "searched_opponent", "head_init_state", "held_norms")


def is_side_nets(sd: Mapping[str, Any]) -> bool:
    return any(k.startswith(USSR_PREFIX) for k in sd)


def side_state(sd: Mapping[str, Any], side: str) -> Dict[str, Any]:
    """The `side`'s network out of an A39 state dict, under a plain LadderNet's keys, in the state's order."""
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    if not is_side_nets(sd):
        raise ValueError("not a --ladder-side-nets state: it has no ussr_net.* keys")
    if side == "us":
        return {k: v for k, v in sd.items() if not k.startswith(USSR_PREFIX)}
    return {k[len(USSR_PREFIX):]: v for k, v in sd.items() if k.startswith(USSR_PREFIX)}


def _side_name(name: str, side: str) -> str | None:
    """A parameter name of the A39 network as the side's network names it, or None for the other side's."""
    if side == "us":
        return None if name.startswith(USSR_PREFIX) else name
    return name[len(USSR_PREFIX):] if name.startswith(USSR_PREFIX) else None


def side_optimizer_state(opt: Mapping[str, Any], names: List[str], model_sd: Mapping[str, Any],
                         side: str) -> tuple[Dict[str, Any], List[str]]:
    """The side's Adam moments, one group indexed in the side network's parameter order, and those parameters' names.

    `names` is the saved optimizer's parameter behind each index (`optimizer_param_names`); the groups' hyperparameters
    are the launch's on load (generic_trainer._load_optimizer_state maps one group onto its groups)."""
    flat = [int(i) for g in opt["param_groups"] for i in g["params"]]
    if len(flat) != len(names):
        raise ValueError("the optimizer's parameter names do not cover its groups")
    by_name = {n: flat[k] for k, n in enumerate(names)}
    order = [k for k in model_sd if k in by_name and _side_name(k, side) is not None]
    state = opt["state"]
    new_state = {i: state[by_name[k]] for i, k in enumerate(order) if by_name[k] in state}
    group = {key: v for key, v in opt["param_groups"][0].items() if key not in ("params", "lr_mult")}
    group["params"] = list(range(len(order)))
    return {"state": new_state, "param_groups": [group]}, [str(_side_name(k, side)) for k in order]


def extract(blob: Mapping[str, Any], side: str, source: str = "") -> Dict[str, Any]:
    """`side`'s network out of an A39 checkpoint (a state dict) or resume state (see the module docstring)."""
    if "model_state_dict" not in blob:
        return side_state(blob, side)
    unknown = sorted(set(blob) - set(_CARRIED) - set(_REFUSED) - set(_WEIGHTS) - set(_DROPPED))
    if unknown:
        raise ValueError(f"the resume state has entries extract does not know how to split: {unknown}")
    bad = [k for k in _REFUSED if blob.get(k) is not None]
    if bad:
        raise ValueError(f"the resume state carries {', '.join(bad)}, which a single-side branch cannot take")
    if blob.get("side_only") is not None:
        raise ValueError(f"the resume state is already the {blob['side_only']} network alone")
    names = blob.get("optimizer_param_names")
    if names is None:
        raise ValueError("the resume state has no optimizer_param_names; its moments cannot be mapped by name")
    sd = blob["model_state_dict"]
    opt, opt_names = side_optimizer_state(blob["optimizer_state_dict"], list(names), sd, side)
    out: Dict[str, Any] = {k: blob[k] for k in _CARRIED if k in blob}
    out.update({
        "model_state_dict": side_state(sd, side),
        "reference_state_dict": side_state(blob["reference_state_dict"], side),
        "optimizer_state_dict": opt,
        "optimizer_param_names": opt_names,
        "opponent_pool": None,
        "ema_state_dict": None,
        "side_only": side,
        "extracted_from": source,
    })
    return out


def combine(side_sd: Mapping[str, Any], base_sd: Mapping[str, Any], side: str) -> Dict[str, Any]:
    """An A39 state dict: `side`'s network from `side_sd` (a plain LadderNet state), the other side's from `base_sd`
    (an A39 state) exactly as it is there, in the base's key order."""
    if is_side_nets(side_sd):
        raise ValueError("the side network is itself a --ladder-side-nets state")
    if "model_state_dict" in side_sd or "model_state_dict" in base_sd:
        raise ValueError("combine takes plain checkpoints (state dicts), not resume states")
    own = side_state(base_sd, side)
    if set(own) != set(side_sd):
        raise ValueError(f"the side network's keys are not the base's {side} network's: "
                         f"{sorted(set(own) ^ set(side_sd))[:6]}")
    for k, v in own.items():
        w = side_sd[k]
        if isinstance(v, torch.Tensor) and (not isinstance(w, torch.Tensor) or tuple(v.shape) != tuple(w.shape)):
            raise ValueError(f"{k}: the side network's shape {getattr(w, 'shape', None)} is not the base's "
                             f"{tuple(v.shape)}")
    if "obs_features" in own and int(own["obs_features"]) != int(side_sd["obs_features"]):
        raise ValueError(f"the side network plays feature bits {int(side_sd['obs_features'])}, the base "
                         f"{int(own['obs_features'])}")
    out: Dict[str, Any] = {}
    for k, v in base_sd.items():
        name = _side_name(k, side)
        out[k] = side_sd[name] if name is not None else v
    return out


def side_only_of(checkpoint: str) -> Optional[str]:
    """"us" / "ussr" when `checkpoint` is one side's network trained alone -- a snapshot or SWA of a run resumed from an
    `extract`ed state (a seat-locked branch, generic_trainer.check_side_only) -- else None.

    The weights do not say so (a plain LadderNet's); the run does: its resume states carry `side_only`, and so does the
    state it was resumed from (metadata.json's `resumed_from`). Read with mmap, so no tensor is loaded. A file outside
    a run directory has nothing to say and is taken as a network of both sides.

    Such a network has only ever played its own seat: whatever plays the other seat with it -- a search modelling the
    opponent's moves by it, a match in the other seat -- runs it on positions it was never trained on. Put it back
    beside the base's other side first (tools/scripts/recombine_side_nets.py)."""
    run = os.path.dirname(os.path.abspath(checkpoint))
    found = sorted(glob.glob(os.path.join(run, "resume_*.pt")), key=os.path.getmtime, reverse=True)
    meta = os.path.join(run, "metadata.json")
    if os.path.exists(meta):
        with open(meta) as f:
            parent = json.load(f).get("resumed_from")
        if isinstance(parent, str) and os.path.exists(parent):
            found.append(parent)
    for path in found:
        try:
            blob = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        except (RuntimeError, OSError, EOFError, ValueError):
            continue                       # a file being written, or not a zip: the next one says the same
        if isinstance(blob, Mapping) and "model_state_dict" in blob:
            side = blob.get("side_only")
            return str(side) if side is not None else None
    return None


def refuse_side_only(checkpoint: str, what: str) -> None:
    """Refuse one side's network alone (`side_only_of`) where `what` plays it in both seats."""
    side = side_only_of(checkpoint)
    if side is not None:
        raise ValueError(f"{checkpoint} is the {side} network of a --ladder-side-nets run trained alone; {what} would "
                         f"play the other side with it too. Put it back beside its base's other side "
                         f"(tools/scripts/recombine_side_nets.py) and use the recombined network")


def combine_sides(us_sd: Mapping[str, Any], ussr_sd: Mapping[str, Any], base_sd: Mapping[str, Any]) -> Dict[str, Any]:
    """An A39 state dict whose US network is `us_sd` and USSR network `ussr_sd` (plain LadderNet states, each one side's
    network alone), in the key order of `base_sd` (an A39 state of the same shape). Every key is one of the two sides',
    so nothing of the base is left; the shapes and the feature bits are checked against it (`combine`)."""
    out = combine(us_sd, combine(ussr_sd, base_sd, "ussr"), "us")
    for k, v in out.items():
        src = ussr_sd[k[len(USSR_PREFIX):]] if k.startswith(USSR_PREFIX) else us_sd[k]
        if v is not src:
            raise AssertionError(f"{k} is not taken from its side's network")
    return out


def _named_state(opt: Mapping[str, Any], names: List[str]) -> Dict[str, Any]:
    """A saved optimizer's per-parameter state keyed by parameter name (a parameter no loss reached has none)."""
    flat = [int(i) for g in opt["param_groups"] for i in g["params"]]
    if len(flat) != len(names):
        raise ValueError("the optimizer's parameter names do not cover its groups")
    return {n: opt["state"][i] for i, n in zip(flat, names) if i in opt["state"]}


def combine_optimizer_states(us: Mapping[str, Any], us_names: List[str], ussr: Mapping[str, Any],
                             ussr_names: List[str], names: List[str]) -> Dict[str, Any]:
    """One Adam state over the A39 parameters `names` (in that order) from the two sides' own: each parameter's moments
    and step count are its side's, by name. One group, with the US side's hyperparameters (a launch sets its own on
    load, generic_trainer._load_optimizer_state)."""
    by_side = {"us": (_named_state(us, us_names), set(us_names)),
               "ussr": (_named_state(ussr, ussr_names), set(ussr_names))}
    seen: Dict[str, List[str]] = {"us": [], "ussr": []}
    state: Dict[int, Any] = {}
    for i, n in enumerate(names):
        side = "ussr" if n.startswith(USSR_PREFIX) else "us"
        own = n[len(USSR_PREFIX):] if side == "ussr" else n
        moments, known = by_side[side]
        if own not in known:
            raise ValueError(f"{n}: the {side} network's optimizer has no parameter {own}")
        seen[side].append(own)
        if own in moments:
            state[i] = moments[own]
    for side, side_names in (("us", us_names), ("ussr", ussr_names)):
        if sorted(seen[side]) != sorted(side_names):
            raise ValueError(f"the {side} network's optimizer holds parameters the A39 layout does not: "
                             f"{sorted(set(side_names) - set(seen[side]))[:6]}")
    group = {key: v for key, v in us["param_groups"][0].items() if key not in ("params", "lr_mult")}
    group["params"] = list(range(len(names)))
    return {"state": state, "param_groups": [group]}


def combine_resume(us: Mapping[str, Any], ussr: Mapping[str, Any], base: Mapping[str, Any],
                   sources: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """One A39 resume state from the two sides' own (each an `extract`ed network's continuation, `side_only` its side):
    the weights, pi_ref and Adam moments of each side its own run's; `base` (an A39 resume state, the one they were
    taken out of) gives only the layout -- its key and parameter order.

    The clocks: each side's run counted the same steps when both trained the same budget from one state; where they
    differ the larger is taken (the learning-rate schedule and pi_ref's refresh go by it) and both are recorded in
    `combined_from`. pi_ref's clock is the larger of the two (its older side refreshes no later). Each seat's entropy
    coefficient is its side's; the RNG streams, seeds and every other carried entry are the US run's. No opponent pool
    is carried: a fixed opponent is rebuilt from the launch's --opponent-checkpoints, and a self-pool from snapshots,
    which a combined state has none of."""
    for what, blob, side in (("US", us, "us"), ("USSR", ussr, "ussr")):
        if blob.get("side_only") != side:
            raise ValueError(f"the {what} resume state is not the {side} network alone (side_only "
                             f"{blob.get('side_only')!r})")
        unknown = sorted(set(blob) - set(_CARRIED) - set(_REFUSED) - set(_WEIGHTS) - set(_DROPPED) - {"opponent_pool"})
        if unknown:
            raise ValueError(f"the {what} resume state has entries combine_resume does not know how to join: {unknown}")
        bad = [k for k in _REFUSED if k != "opponent_pool" and blob.get(k) is not None]
        if bad:
            raise ValueError(f"the {what} resume state carries {', '.join(bad)}, which a combined state cannot take")
        if blob.get("optimizer_param_names") is None:
            raise ValueError(f"the {what} resume state has no optimizer_param_names; its moments cannot be mapped")
    if "model_state_dict" not in base or not is_side_nets(base["model_state_dict"]):
        raise ValueError("the base must be a --ladder-side-nets resume state (it gives the layout)")
    if base.get("optimizer_param_names") is None:
        raise ValueError("the base resume state has no optimizer_param_names; the parameter order is not known")
    if us.get("seeds") != ussr.get("seeds") or us.get("seed") != ussr.get("seed"):
        raise ValueError(f"the two runs ran under different seeds ({us.get('seeds')} / {ussr.get('seeds')}); "
                         "a combined state restores one set of streams")
    base_sd = base["model_state_dict"]
    out: Dict[str, Any] = {k: us[k] for k in _CARRIED if k in us}
    out["total_env_steps"] = max(int(us["total_env_steps"]), int(ussr["total_env_steps"]))
    for k in ("total_iterations", "iteration", "elapsed_seconds", "steps_since_ref_update"):
        vals = [float(v) for v in (us.get(k), ussr.get(k)) if v is not None]
        if vals:
            out[k] = max(vals) if k == "elapsed_seconds" else int(max(vals))
    seat = {1: (us.get("ent_coef_seat") or {}).get(1), -1: (ussr.get("ent_coef_seat") or {}).get(-1)}
    if all(v is not None for v in seat.values()):
        out["ent_coef_seat"] = seat
    out.update({
        "model_state_dict": combine_sides(us["model_state_dict"], ussr["model_state_dict"], base_sd),
        "reference_state_dict": combine_sides(us["reference_state_dict"], ussr["reference_state_dict"],
                                              base["reference_state_dict"]),
        "optimizer_state_dict": combine_optimizer_states(
            us["optimizer_state_dict"], list(us["optimizer_param_names"]), ussr["optimizer_state_dict"],
            list(ussr["optimizer_param_names"]), list(base["optimizer_param_names"])),
        "optimizer_param_names": list(base["optimizer_param_names"]),
        "opponent_pool": None,
        "ema_state_dict": None,
        "active_search": None,
        "searched_opponent": None,
        "head_init_state": None,
        "side_only": None,
        # Two independent side networks: the update keeps them apart, as the base's did (--side-independent-update).
        "side_independent_update": True,
        "combined_from": {side: {"source": (sources or {}).get(side, ""), "total_env_steps": int(b["total_env_steps"]),
                                 "iteration": int(b.get("iteration", 0))}
                          for side, b in (("us", us), ("ussr", ussr))},
    })
    return out
