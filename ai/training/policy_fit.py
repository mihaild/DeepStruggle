"""P36c: fit a student's policy to the rollout root's improved policy -- signal or capacity?

`tools/distill_targets.py` writes the targets: on the network's own entry decisions, the keyed root's
improved policy (R32's form) at several world counts, held out by game, the held-out rows searched twice.
This trains a student on one world count's targets by cross-entropy, on the policy heads only (the value
heads frozen), **to convergence**: the stop is the training fit no longer rising, not the held-out loss --
the question is whether the student *can* fit the targets, which an early-stopped fit never answers (the
earlier offline rounds' two epochs at 1e-4 underfit by design). Students, after the plan: the current
network fine-tuned (`init`'s weights); the same shape from scratch (`reinit`); a larger shape (`reinit`
with `arch`).

Three numbers per evaluation, the plan's cell readings:

1. **training fit** -- on a fixed sample of training positions where the teacher departs (its target's top
   move is not the network's argmax), the share where the student's argmax is the teacher's top move;
2. **held-out agreement** -- the same on held-out games' departures (and on all held-out positions);
3. **the teacher's self-agreement** on those held-out positions -- its second seed's top move against its
   first, on the same departures: the ceiling (2) can reach.

The z2 picks are read alike (`*_pick`): where the root's own decision departs from the network's move.

**Per side** (P62, owner 2026-12-01): a --ladder-side-nets network (A39 / A40) is two independent models, so each
side's copy is fitted on its own side's rows only (routed by I_AM_US, as the network routes them), with its own
optimizer, schedule, gradient clip and convergence (a lane per side), the value heads of both copies frozen; every
reading is also written per side (`*_us`, `*_ussr`), and the best held-out state is kept per side. A
--ladder-side-heads network (a shared trunk) is refused. Every student trains with plain AdamW at one rate: the
init run's muP or policy-head rate multipliers are not applied (recorded in metadata.json, `optimizer`).

**Grown students** (P62 S1 / S2 / S4): `grow_token_layers` grows A18's token attention, `grow_card_head` the per-card
head (a `--ladder-head-entities country` network grown to `both`, with `grow_identity_dim` identity embeddings so it
can tell cards of one static signature apart), together or alone, and `grow_region_attn_dim` A14's region attention
alone, onto the init network at identity (`grow_student`, per side copy); the fit checks that the grown network's
logits and values equal the original's on the data before it starts and records the check (`grown`).
"""

from __future__ import annotations

import copy
import json
import math
import os
import pathlib
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from bindings.action_encoder import ActionEncoder
import torch.nn.functional as F

import ts_engine as ts
from ai.models.coldwar_net_v2 import set_on_every_copy
from ai.models.grow import grow_heads_state_dict
from ai.models.head_registry import HEAD_NORMS, POLICY_HEADS, SIDE_NET_COPY, VALUE_HEADS, head_of
from ai.models.hyperspherical import register_sphere_projection
from ai.models.ladder_net import LadderNet, create_ladder_net, ladder_config_from_state_dict
from ai.training.generic_trainer import _obs_feature_names, _resolve_run_dir
from ai.training.npz_mmap import load_npz_mmap
from ai.training.value_fit import Codes, _git
from tools.lib.engine_fingerprint import check_raw_states

ACTIONS = ActionEncoder.BASE_ACTION_SIZE


@dataclass
class PolicyFitConfig:
    dataset: str                    # a tools/distill_targets.py .npz
    worlds: int                     # which world count's targets (P36c's teachers, named by world count)
    init: str                       # an RL checkpoint: its weights (fine-tune) or its shape (reinit)
    reinit: bool = False
    #: Changes to the init network's ladder config (LadderNet keyword -> value), with reinit only.
    arch: Optional[Dict[str, Any]] = None
    batch: int = 4096
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 200
    max_epochs: float = 60.0
    eval_every: int = 200
    patience: int = 10              # evaluations without the training fit rising by min_gain
    min_gain: float = 0.002
    fit_sample: int = 20000         # training positions the fit is read on
    #: The share of the training games used (whole games, the lowest game ids): the data-scaling cells.
    train_fraction: float = 1.0
    #: Freeze the whole network and train only a correction head on its trunk features, added to its logits
    #: (zero at the start): the corrections as a residual that cannot damage the policy.
    head_only: bool = False
    #: Weight of KL(the initial network's policy || the student's) on every position: a fine-tune held near
    #: the policy it started from.
    kl_anchor: float = 0.0
    #: Which teacher's targets by name (`tools/distill_targets.py --teacher NAME=...`); None = `worlds`.
    target: Optional[str] = None
    #: Re-initialise the policy heads (the trunk kept): plasticity -- can fresh heads on the trained trunk read
    #: the corrections the fine-tuned ones do not?
    reinit_heads: bool = False
    #: P62 S1: grow this many token-attention layers (A18's form, width `grow_token_dim`) onto the init network at
    #: identity before the fit (`grow_student`); 0 = off.
    grow_token_layers: int = 0
    grow_token_dim: int = 128
    #: Rows per token-path pass (--ladder-token-chunk; memory only), for a student with a token path.
    token_chunk: int = 0
    #: Region attention on the per-country head (A14's form) grown at identity before the fit; 0 = off. Alone.
    grow_region_attn_dim: int = 0
    grow_region_attn_heads: int = 4
    #: P62 S2 / S4: grow the per-card head (--ladder-head-entities country -> both) at identity before the fit, with
    #: token layers (S2) or alone (S4).
    grow_card_head: bool = False
    #: With `grow_card_head`: identity embeddings of this width (--identity-dim) grown with it; 0 = none.
    grow_identity_dim: int = 0
    seed: int = 44
    device: str = "cuda"
    bf16: bool = True


def dense_targets(acts: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """(n, 16) sparse improved policies -> (n, 220) dense rows."""
    out = np.zeros((acts.shape[0], ACTIONS), dtype=np.float32)
    rows = np.repeat(np.arange(acts.shape[0], dtype=np.int64), acts.shape[1])
    a = acts.reshape(-1).astype(np.int64)
    p = probs.reshape(-1)
    ok = a >= 0
    out[rows[ok], a[ok]] = p[ok]            # a row's moves are distinct
    return out


#: The modules that turn the trunk's features into logits (whichever of them a LadderNet has): the registry's policy
#: heads (`region_attn` feeds only the per-country head) and --ladder-head-norm's norms (fix verification V-7.1,
#: 2026-11-22: a list of its own here left out `pe_macro` and `head_norms`).
POLICY_MODULES: Tuple[str, ...] = POLICY_HEADS + (HEAD_NORMS,)


def refuse_macro(lcfg: Dict[str, Any], tool: str) -> None:
    """The fits' targets and masks are the 220-slot E4 view; a macro-view network's policy covers 304 slots (fix
    verification V-6.3, 2026-11-22)."""
    if lcfg.get("macro_influence"):
        raise SystemExit(f"{tool} reads policies in the 220-slot E4 view; this network acts in the macro view "
                         "(--macro-influence, 304 slots), which it does not support")


def reinit_policy_heads(model: nn.Module, fresh: nn.Module) -> int:
    """The policy modules' weights replaced by those of `fresh`, a newly built network of the same shape (the
    trunk and the value heads kept): a true fresh start, the layers LadderNet starts at zero zeroed again
    (`reset_parameters` would randomise them, and a centred head's final bias, which gets no gradient, would
    keep its random value). Returns the parameters reset."""
    n = 0
    for name in POLICY_MODULES:
        mod, new = getattr(model, name, None), getattr(fresh, name, None)
        if not isinstance(mod, nn.Module):
            continue
        assert isinstance(new, nn.Module), f"the fresh network has no {name}"
        mod.load_state_dict(new.state_dict(), strict=True)
        n += sum(p.numel() for p in mod.parameters())
    if n == 0:
        raise SystemExit("--policy-reinit-heads: this network has none of the policy modules " + ", ".join(POLICY_MODULES))
    return n


def masks_of(states: np.ndarray) -> np.ndarray:
    out = np.empty((states.shape[0], ACTIONS), dtype=np.uint8)
    for i in range(states.shape[0]):
        out[i] = np.asarray(ts.ActionMask.generate_flat_mask(ts.state_from_raw_bytes(states[i].tobytes())))[:ACTIONS]
    return out


def _side_keys(sd: Dict[str, torch.Tensor], s: int) -> Dict[str, torch.Tensor]:
    """One side's tensors of a --ladder-side-nets state under their plain names: the US copy's (no prefix) or the USSR
    copy's (`ussr_net.` stripped)."""
    pre = f"{SIDE_NET_COPY}."
    if s == 0:
        return {k: v for k, v in sd.items() if not k.startswith(pre)}
    return {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}


def _join_sides(us: Dict[str, torch.Tensor], ussr: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return dict(us) | {f"{SIDE_NET_COPY}.{k}": v for k, v in ussr.items()}


def grow_student(sd: Dict[str, torch.Tensor], lcfg: Dict[str, Any], dev: torch.device | str, *,
                 token_layers: int = 0, token_dim: int = 128, card_head: bool = False, identity_dim: int = 0,
                 region_attn_dim: int = 0, region_attn_heads: int = 4) -> Tuple[LadderNet, Dict[str, Any]]:
    """The network of `sd` (ladder configuration `lcfg`) with forms grown onto it at identity -- it computes exactly
    what `sd` does until it trains (P62):

    * `token_layers` -- A18's token attention beside the trunk (the token path at its fresh initialisation, read by
      the fusion layer and the per-entity heads through zero weights);
    * `card_head` -- the per-card head (`--ladder-head-entities country` grown to `both`): each card's logit corrected
      from that card's own input -- its identity and, with token layers, its token after attention, its raw row, the
      trunk context -- through an output layer that starts at zero;
    * `identity_dim` -- with `card_head`, the learned identity embeddings (`--identity-dim`) the per-entity heads read
      beside each entity's raw row, which tell apart cards of one static signature (110 cards, 46 signatures); the
      per-country head reads its countries' through zero columns;
    * `region_attn_dim` -- A14's region attention on the per-country head's inputs (its output projection starts at
      zero), alone.

    Token layers, the per-card head and identity grow together (`grow.grow_heads_state_dict`). A --ladder-side-nets
    network is grown per side copy (each copy's keys through the grower under their plain names); both copies get
    the same fresh weights, as the side split itself starts its copies alike. Returns the model and its ladder
    configuration."""
    heads = bool(token_layers) or card_head
    if heads == bool(region_attn_dim):
        raise ValueError("grow_student grows token layers and / or the per-card head, or region attention alone")
    if identity_dim and not card_head:
        raise SystemExit("growing identity embeddings is for the per-card head (--policy-grow-card-head)")
    if heads:
        if lcfg.get("region_attn_dim"):
            raise SystemExit("growing token layers or the per-card head under region attention is not defined (its "
                             "input widens too)")
        new = dict(lcfg)
        if token_layers:
            if lcfg.get("token_layers"):
                raise SystemExit("growing token layers: the network already has a token path")
            new |= {"token_layers": int(token_layers), "token_dim": int(token_dim)}
        if card_head:
            if lcfg.get("head_entities") != "country" or not lcfg.get("per_entity_heads"):
                raise SystemExit(f"growing the per-card head: it grows a --ladder-head-entities country network to "
                                 f"both; this one has head_entities={lcfg.get('head_entities')!r} and per-entity "
                                 f"heads {lcfg.get('per_entity_heads')}")
            new["head_entities"] = "both"
        if identity_dim:
            if lcfg.get("identity_dim"):
                raise SystemExit(f"growing identity embeddings: the network already has them "
                                 f"(width {lcfg.get('identity_dim')})")
            new["identity_dim"] = int(identity_dim)
        model = create_ladder_net(dev, **new)
        target = model.state_dict()
        kw = dict(token_dim=int(getattr(model, "token_dim")) if token_layers else 0, identity_dim=int(identity_dim),
                  target_identity_dim=int(getattr(model, "identity_dim")), card_head=bool(card_head))
        try:
            if lcfg.get("side_nets"):
                grown = _join_sides(*(grow_heads_state_dict(_side_keys(sd, s), _side_keys(target, s), **kw)
                                      for s in (0, 1)))
            else:
                grown = grow_heads_state_dict(sd, target, **kw)
        except ValueError as e:
            raise SystemExit(f"growing the student: {e}") from e
        model.load_state_dict(grown, strict=True)
        return model, new
    if lcfg.get("region_attn_dim"):
        raise SystemExit("growing region attention: the network already has it")
    new = {**lcfg, "region_attn_dim": int(region_attn_dim), "region_attn_heads": int(region_attn_heads)}
    model = create_ladder_net(dev, **new)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    added = {k for k in model.state_dict() if head_of(k) == "region_attn"}
    if unexpected or set(missing) != added:
        raise SystemExit(f"growing region attention: the state does not load as the network less its region "
                         f"attention (missing {sorted(set(missing) - added)[:5]}, unexpected {list(unexpected)[:5]})")
    return model, new


@torch.no_grad()
def divergence(a: nn.Module, b: nn.Module, obs: torch.Tensor, masks: torch.Tensor) -> Dict[str, float]:
    """The largest difference between two networks' outputs on the same rows, in eval mode and fp32: the logits on
    the legal moves and both value outputs, overall and per side (I_AM_US)."""
    was = a.training, b.training
    a.eval()
    b.eval()
    out_a, out_b = a(obs, masks), b(obs, masks)
    a.train(was[0])
    b.train(was[1])
    legal = masks > 0
    dl = (out_a[0].float() - out_b[0].float()).abs().masked_fill(~legal, 0.0).amax(-1)
    dv = torch.stack([(x.float() - y.float()).abs().reshape(obs.shape[0], -1).amax(-1)
                      for x, y in zip(out_a[1:], out_b[1:])]).amax(0)
    us = getattr(a, "is_us")(obs)
    res: Dict[str, float] = {}
    for name, sel in (("", torch.ones_like(us)), ("_us", us), ("_ussr", ~us)):
        res[f"max_logit_diff{name}"] = float(dl[sel].max()) if bool(sel.any()) else 0.0
        res[f"max_value_diff{name}"] = float(dv[sel].max()) if bool(sel.any()) else 0.0
    return res


def network_settings(lcfg: Dict[str, Any], obs_feature_bits: int) -> Dict[str, Any]:
    """The student network's settings that an RL run records at the top level of metadata.json, under their CLI names:
    what `tools/scripts/launch_flags.py` and `run_codes.py` read as the A code beside `ladder_config`. Above all the
    observation features (rule bits included) the network reads: before 2026-12-03 a fit recorded none, so every P62
    student read as `--obs-features` empty, a network it was not."""
    return {"arch": "ladder", "obs_features": _obs_feature_names(int(obs_feature_bits)),
            "identity_dim": int(lcfg.get("identity_dim", 0)), "drop_static": bool(lcfg.get("drop_static", False)),
            "per_entity_heads": int(lcfg.get("per_entity_heads", 0)),
            "categorical_value": bool(lcfg.get("categorical_value", False))}


def _init_run_lr_multipliers(init: str) -> Dict[str, Any]:
    """What the init network's run did to its rates per parameter (muP, the policy-head multiplier), from its run's
    metadata.json, for the record: a policy fit uses plain AdamW at one rate and applies none of them."""
    path = pathlib.Path(init).parent / "metadata.json"
    if not path.exists():
        return {"metadata": None}
    meta = json.loads(path.read_text())
    return {"metadata": str(path), "mup": meta.get("mup"), "policy_head_lr_mult": meta.get("policy_head_lr_mult"),
            "lr": meta.get("lr")}


@dataclass
class _Lane:
    """One independently trained network: the whole student, or under --ladder-side-nets one side's copy, with its own
    rows, optimizer, schedule, clipping and convergence (sides are independent models)."""
    suffix: str                     # "" (one network), "_us" or "_ussr" in the metrics' keys
    keys: Tuple[str, ...]           # its state-dict keys (the best held-out state is kept per lane)
    rows: np.ndarray                # its training rows
    params: List[nn.Parameter]
    opt: torch.optim.Optimizer
    steps_per_epoch: int
    max_steps: int
    perm: np.ndarray
    cursor: int = 0
    step: int = 0
    best_fit: float = -1.0
    best_ce: float = math.inf
    bad: int = 0
    done: bool = False
    loss: float = float("nan")


def run_policy_fit(cfg: PolicyFitConfig, run_name: Optional[str], description: Optional[str],
                   output_dir: Optional[str] = None, cli: Optional[Dict[str, Any]] = None) -> str:
    """Fit to convergence, read the three numbers, keep the last and the best held-out; returns the run dir."""
    dev = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    sd = torch.load(cfg.init, map_location="cpu", weights_only=True)
    sd.pop("keep_idx", None)
    lcfg = ladder_config_from_state_dict(sd)
    if lcfg is None:
        raise SystemExit(f"{cfg.init}: policy fit takes a LadderNet checkpoint")
    refuse_macro(lcfg, "policy fit")
    if lcfg.get("side_heads"):
        raise SystemExit("policy fit: a --ladder-side-heads network shares its trunk between the sides, so one side's "
                         "rows would train the other's policy; only --ladder-side-nets networks are fitted per side")
    side_split = bool(lcfg.get("side_nets"))
    grow = cfg.grow_token_layers > 0 or cfg.grow_region_attn_dim > 0 or cfg.grow_card_head
    if cfg.grow_region_attn_dim and (cfg.grow_token_layers or cfg.grow_card_head):
        raise SystemExit("region attention grows alone, not both it and token layers or the per-card head (their "
                         "inputs widen under it, which is not defined)")
    if cfg.grow_identity_dim and not cfg.grow_card_head:
        raise SystemExit("--identity-dim grows identity embeddings for the per-card head: it needs "
                         "--policy-grow-card-head")
    if grow and (cfg.reinit or cfg.arch or cfg.head_only or cfg.reinit_heads):
        raise SystemExit("a grown student starts as --warmup-checkpoint's network exactly and fine-tunes it: not with "
                         "--policy-reinit, --policy-arch, --policy-head-only or --policy-reinit-heads")
    if cfg.head_only and side_split:
        raise SystemExit("--policy-head-only reads the trunk features of one network; a --ladder-side-nets network "
                         "has one per side")
    if cfg.arch:
        if not cfg.reinit:
            raise SystemExit("a changed architecture (--policy-arch) trains from fresh weights: add --policy-reinit")
        unknown = sorted(set(cfg.arch) - set(lcfg))
        if unknown:
            raise SystemExit(f"--policy-arch: not ladder settings: {unknown}")
        lcfg = {**lcfg, **cfg.arch}
    original: Optional[nn.Module] = None
    if grow:
        original = create_ladder_net(dev, **lcfg)
        original.load_state_dict(sd, strict=True)
        model, lcfg = grow_student(sd, lcfg, dev, token_layers=cfg.grow_token_layers, token_dim=cfg.grow_token_dim,
                                   card_head=cfg.grow_card_head, identity_dim=cfg.grow_identity_dim,
                                   region_attn_dim=cfg.grow_region_attn_dim,
                                   region_attn_heads=cfg.grow_region_attn_heads)
        model = model.to(dev)
    else:
        model = create_ladder_net(dev, **lcfg)
        if not cfg.reinit:
            model.load_state_dict(sd, strict=True)
    if cfg.token_chunk:
        if not getattr(model, "token_layers", 0):
            raise SystemExit("--ladder-token-chunk: this student has no token path")
        set_on_every_copy(model, "token_chunk", int(cfg.token_chunk))
        if original is not None:
            set_on_every_copy(original, "token_chunk", int(cfg.token_chunk))
    # The anchor is the initial network's policy, so it is copied before any head is re-initialised.
    anchor = None
    if cfg.kl_anchor > 0:
        anchor = copy.deepcopy(model).eval()
        for p in anchor.parameters():
            p.requires_grad_(False)
    if cfg.reinit_heads:
        if cfg.reinit or cfg.head_only:
            raise SystemExit("--policy-reinit-heads keeps the trained trunk: not with --policy-reinit or --policy-head-only")
        fresh = create_ladder_net(dev, **lcfg)
        n_reset = sum(reinit_policy_heads(m, f) for m, f in zip(_copies(model), _copies(fresh)))
        print(f"policy heads re-initialised: {n_reset / 1e6:.2f}M parameters", flush=True)
    # The value path frozen, in every side copy: the student is read and trained on its policy only.
    for name, p in model.named_parameters():
        if head_of(name) in VALUE_HEADS:          # fix verification V-7.2: value_dist_head too
            p.requires_grad_(False)
    head: Optional[nn.Module] = None
    if cfg.head_only:
        for p in model.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            width = int(getattr(model, "_encode")(torch.zeros(1, model.TOTAL_OBS_SIZE, device=dev))[0].shape[1])
        head = nn.Sequential(nn.Linear(width, 512), nn.GELU(), nn.Linear(512, ACTIONS)).to(dev)
        out_layer = head[-1]
        assert isinstance(out_layer, nn.Linear)
        nn.init.zeros_(out_layer.weight)
        nn.init.zeros_(out_layer.bias)
        model.eval()
    else:
        model.train()
    n_params = sum(p.numel() for p in model.parameters()) + (sum(p.numel() for p in head.parameters()) if head is not None else 0)

    t0 = time.time()
    check_raw_states(cfg.dataset)
    d = load_npz_mmap(cfg.dataset)          # memory-mapped: members are read as they are used
    w = cfg.target or str(cfg.worlds)
    if f"acts_{w}" not in d:
        names = sorted(k[5:] for k in d if k.startswith("acts_"))
        raise SystemExit(f"{cfg.dataset} has no targets {w!r} (it has {names})")
    heldout = d["heldout"].astype(bool)
    codes = Codes(int(getattr(model, "obs_feature_bits", 0)), dev)
    x_all = codes.encode(d["states"])
    m_all = masks_of(d["states"])
    y_all = dense_targets(d[f"acts_{w}"], d[f"probs_{w}"])
    top = d[f"acts_{w}"][:, 0].astype(np.int64)                 # the target's top move (sorted by probability)
    top2 = d[f"acts2_{w}"][:, 0].astype(np.int64)
    net = d["net_argmax"].astype(np.int64)
    pick, pick2 = d[f"pick_{w}"].astype(np.int64), d[f"pick2_{w}"].astype(np.int64)
    tr, ho = np.flatnonzero(~heldout), np.flatnonzero(heldout)
    if cfg.train_fraction < 1.0:
        games = np.unique(d["game"][tr])
        keep_games = games[:max(1, int(round(cfg.train_fraction * games.size)))]
        tr = tr[np.isin(d["game"][tr], keep_games)]
    dep_tr = tr[top[tr] != net[tr]]
    fit_rows = np.sort(rng.choice(dep_tr, size=min(cfg.fit_sample, dep_tr.size), replace=False)) if dep_tr.size else dep_tr
    dep_ho = ho[top[ho] != net[ho]]
    pdep_tr = tr[pick[tr] != net[tr]]
    pdep_ho = ho[pick[ho] != net[ho]]
    pdep_sample = pdep_tr[:cfg.fit_sample]

    x_dev = torch.from_numpy(x_all).to(dev)
    m_dev = torch.from_numpy(m_all).to(dev)
    y_dev = torch.from_numpy(y_all).to(dev)
    # Each row's side, as the network routes it (I_AM_US): the lanes' rows and the per-side readings.
    with torch.no_grad():
        is_us = np.concatenate([getattr(model, "is_us")(codes.decode(x_dev[lo:lo + 65536])).cpu().numpy()
                                for lo in range(0, x_dev.shape[0], 65536)]) if x_dev.shape[0] else np.zeros(0, bool)
    groups: List[Tuple[str, Optional[np.ndarray]]] = [("", None)]
    if side_split:
        groups += [("_us", is_us), ("_ussr", ~is_us)]

    def of(rows: np.ndarray, sel: Optional[np.ndarray]) -> np.ndarray:
        return rows if sel is None else rows[sel[rows]]

    def share(hit: np.ndarray) -> float:
        return float(hit.mean()) if hit.size else float("nan")

    ceilings: Dict[str, float] = {}
    for sfx, sel in groups:
        dh, h, ph = of(dep_ho, sel), of(ho, sel), of(pdep_ho, sel)
        ceilings |= {f"ceiling_dep{sfx}": share(top2[dh] == top[dh]), f"ceiling_all{sfx}": share(top2[h] == top[h]),
                     f"ceiling_pick{sfx}": share(pick2[ph] == pick[ph])}
    ceiling, ceiling_all, ceiling_pick = ceilings["ceiling_dep"], ceilings["ceiling_all"], ceilings["ceiling_pick"]
    print(f"policy fit to {w}: {tr.size:,} train / {ho.size:,} held-out positions; teacher departures "
          f"{100 * dep_tr.size / max(1, tr.size):.1f}% / {100 * dep_ho.size / max(1, ho.size):.1f}%; the teacher's own "
          f"held-out agreement {100 * ceiling:.1f}% on departures, {100 * ceiling_all:.1f}% overall, z2 picks "
          f"{100 * ceiling_pick:.1f}%; {n_params / 1e6:.2f}M parameters; loaded in {time.time() - t0:.0f}s"
          + (f"; per side, US {int(is_us[tr].sum()):,} / USSR {int((~is_us[tr]).sum()):,} training positions"
             if side_split else ""), flush=True)

    grown_meta: Optional[Dict[str, Any]] = None
    if original is not None:
        probe = torch.from_numpy(np.concatenate([np.flatnonzero(is_us)[:1024], np.flatnonzero(~is_us)[:1024]])).to(dev)
        div = divergence(model, original, codes.decode(x_dev[probe]), m_dev[probe])
        forms = ([f"token_layers({cfg.grow_token_layers}x{cfg.grow_token_dim})"] if cfg.grow_token_layers else []) + \
            ([f"card_head(identity {cfg.grow_identity_dim})"] if cfg.grow_card_head else []) + \
            ([f"region_attn({cfg.grow_region_attn_dim})"] if cfg.grow_region_attn_dim else [])
        grown_meta = {"form": "+".join(forms),
                      "added_parameters": n_params - sum(p.numel() for p in original.parameters()),
                      "identity_rows": int(probe.numel()), **div}
        print(f"grown at identity ({grown_meta['form']}, +{grown_meta['added_parameters'] / 1e6:.3f}M parameters): "
              f"max |dlogit| {div['max_logit_diff']:.3g}, max |dvalue| {div['max_value_diff']:.3g} against the "
              f"original on {probe.numel():,} positions", flush=True)
        if div["max_logit_diff"] > 1e-4 or div["max_value_diff"] > 1e-4:
            raise SystemExit("the grown student does not start as the original network")
        del original

    def lr_at(lane: _Lane) -> float:
        if lane.step < cfg.warmup_steps:
            return cfg.lr * (lane.step + 1) / cfg.warmup_steps
        frac = (lane.step - cfg.warmup_steps) / max(1, lane.max_steps - cfg.warmup_steps)
        return cfg.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, frac))))

    def make_lane(suffix: str, rows: np.ndarray, mine: Callable[[str], bool]) -> _Lane:
        """A lane training the parameters whose names `mine` accepts (a side copy's, or every one)."""
        if head is not None:
            params = list(head.parameters())
        else:
            params = [p for n, p in model.named_parameters() if p.requires_grad and mine(n)]
        keys = tuple(k for k in model.state_dict() if mine(k))
        opt = register_sphere_projection(torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay), model)
        spe = max(1, rows.size // cfg.batch)
        return _Lane(suffix=suffix, keys=keys, rows=rows, params=params, opt=opt, steps_per_epoch=spe,
                     max_steps=int(cfg.max_epochs * spe), perm=rng.permutation(rows))

    if side_split:
        ussr_pre = f"{SIDE_NET_COPY}."
        lanes = [make_lane("_us", tr[is_us[tr]], lambda n: not n.startswith(ussr_pre)),
                 make_lane("_ussr", tr[~is_us[tr]], lambda n: n.startswith(ussr_pre))]
    else:
        lanes = [make_lane("", tr, lambda n: True)]
    for lane in lanes:
        if lane.rows.size == 0:
            lane.done = True

    def logits(rows: torch.Tensor) -> torch.Tensor:
        obs = codes.decode(x_dev[rows])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.bf16 and dev.type == "cuda"):
            if head is not None:
                with torch.no_grad():
                    base = model(obs, m_dev[rows])[0]
                    h = getattr(model, "_encode")(obs)[0]
                lg = base.float() + head(h.float()).float()
            else:
                lg = model(obs, m_dev[rows])[0]
        return lg.float().masked_fill(m_dev[rows] == 0, float("-inf"))

    def set_train(on: bool) -> None:
        if head is not None:
            head.train(on)
        else:
            model.train(on)

    @torch.no_grad()
    def argmax_of(rows: np.ndarray) -> np.ndarray:
        set_train(False)
        out = [logits(torch.from_numpy(rows[lo:lo + 8192]).to(dev)).argmax(-1).cpu().numpy()
               for lo in range(0, rows.size, 8192)]
        set_train(True)
        return np.concatenate(out) if out else np.zeros(0, np.int64)

    @torch.no_grad()
    def row_ce(rows: np.ndarray) -> np.ndarray:
        set_train(False)
        out = []
        for lo in range(0, rows.size, 8192):
            r = torch.from_numpy(rows[lo:lo + 8192]).to(dev)
            lp = torch.log_softmax(logits(r), -1).nan_to_num(neginf=0.0)
            out.append((-(y_dev[r] * lp).sum(-1)).cpu().numpy())
        set_train(True)
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def evaluate() -> Dict[str, float]:
        """The readings over every row, and under --ladder-side-nets over each side's rows (`*_us`, `*_ussr`)."""
        n_all = top.size
        amax = np.full(n_all, -1, dtype=np.int64)
        for rows in (fit_rows, ho, pdep_sample):
            if rows.size:
                amax[rows] = argmax_of(rows)
        ce = np.full(n_all, np.nan, dtype=np.float64)
        ce[ho] = row_ce(ho)
        out: Dict[str, float] = {}
        for sfx, sel in groups:
            h = of(ho, sel)
            out[f"held_ce{sfx}"] = float(ce[h].mean()) if h.size else float("nan")
            fr = of(fit_rows, sel)
            if fr.size:
                out[f"train_fit{sfx}"] = float((amax[fr] == top[fr]).mean())
            dh = of(dep_ho, sel)
            if dh.size:
                out[f"held_agree_dep{sfx}"] = float((amax[dh] == top[dh]).mean())
                out[f"held_keep_dep{sfx}"] = float((amax[dh] == net[dh]).mean())     # still the network's own move
            if h.size:
                out[f"held_agree_all{sfx}"] = float((amax[h] == top[h]).mean())
                agree_h = h[top[h] == net[h]]
                if agree_h.size:
                    out[f"held_leave_agree{sfx}"] = float((amax[agree_h] != net[agree_h]).mean())   # damage
            ph = of(pdep_ho, sel)
            if ph.size:
                out[f"held_agree_pick{sfx}"] = float((amax[ph] == pick[ph]).mean())
            ps = of(pdep_sample, sel)
            if ps.size:
                out[f"train_fit_pick{sfx}"] = float((amax[ps] == pick[ps]).mean())
        out.update(ceilings)
        return out

    run_dir = _resolve_run_dir(output_dir, run_name, "policyfit", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    meta: Dict[str, Any] = dict(cli or {})
    if not cfg.reinit:
        meta["resumed_from"] = cfg.init
    meta |= {"run_name": run_name, "mode": "policy-fit", "description": description, "seed": cfg.seed,
             "git_commit": _git("rev-parse", "HEAD"),
             "git_dirty": bool(_git("status", "--porcelain", "--", "ai", "tools", "bindings", "engine")),
             "dataset": cfg.dataset, "dataset_meta": json.loads(pathlib.Path(cfg.dataset + ".meta.json").read_text())
             if pathlib.Path(cfg.dataset + ".meta.json").exists() else None,
             "init": cfg.init, "config": asdict(cfg), "ladder_config": lcfg,
             **network_settings(lcfg, int(getattr(model, "obs_feature_bits", 0))), "parameters": n_params,
             "per_side": side_split, "grown": grown_meta,
             "optimizer": {"kind": "AdamW", "per_parameter_lr_multipliers": None,
                           "note": "plain AdamW at one rate for every trained parameter (one optimizer per side "
                                   "under --ladder-side-nets); the init run's muP / policy-head rate multipliers are "
                                   "NOT applied",
                           "init_run": _init_run_lr_multipliers(cfg.init)},
             "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (pathlib.Path(run_dir) / "metadata.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    log = open(os.path.join(run_dir, "policy_fit_metrics.jsonl"), "a", encoding="utf-8")
    first = evaluate()
    first.update(step=0, epoch=0.0)
    print("  step 0:", {k: round(v, 4) for k, v in first.items()}, flush=True)
    log.write(json.dumps(first) + "\n")
    log.flush()
    best_state: Dict[str, torch.Tensor] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    saved_best = False
    step = 0
    t_fit = time.time()
    last: Dict[str, float] = first
    while not all(lane.done for lane in lanes):
        for lane in lanes:
            if lane.done:
                continue
            if lane.cursor + cfg.batch > lane.perm.size:
                lane.perm, lane.cursor = rng.permutation(lane.rows), 0
            idx = torch.from_numpy(np.sort(lane.perm[lane.cursor:lane.cursor + cfg.batch])).to(dev)
            lane.cursor += cfg.batch
            for g in lane.opt.param_groups:
                g["lr"] = lr_at(lane)
            lp = torch.log_softmax(logits(idx), -1).nan_to_num(neginf=0.0)
            loss = -(y_dev[idx] * lp).sum(-1).mean()
            if anchor is not None:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.bf16 and dev.type == "cuda"):
                    la = anchor(codes.decode(x_dev[idx]), m_dev[idx])[0]
                pa = torch.softmax(la.float().masked_fill(m_dev[idx] == 0, float("-inf")), -1)
                kl = (pa * (torch.log(pa.clamp(min=1e-12)) - lp)).sum(-1).mean()
                loss = loss + cfg.kl_anchor * kl
            lane.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lane.params, 1.0)
            lane.opt.step()
            lane.step += 1
            lane.loss = float(loss.item())
            if lane.step >= lane.max_steps:
                lane.done = True
        step += 1
        if step % cfg.eval_every == 0 or all(lane.done for lane in lanes):
            ev = evaluate()
            ev.update(step=step, epoch=round(max(lane.step / lane.steps_per_epoch for lane in lanes), 2),
                      seconds=round(time.time() - t_fit, 1))
            for lane in lanes:
                ev |= {f"lr{lane.suffix}": lr_at(lane), f"train_ce{lane.suffix}": lane.loss,
                       f"steps{lane.suffix}": float(lane.step)}
                if lane.suffix:
                    ev[f"epoch{lane.suffix}"] = round(lane.step / lane.steps_per_epoch, 2)
            log.write(json.dumps(ev) + "\n")
            log.flush()
            last = ev
            for sfx, _sel in groups:
                if sfx == "" and side_split:
                    continue
                print(f"  step {step} epoch {ev.get('epoch' + sfx, ev['epoch'])}{' ' + sfx[1:].upper() if sfx else ''}: "
                      f"train fit {100 * ev.get('train_fit' + sfx, float('nan')):.1f}%  held-out "
                      f"{100 * ev.get('held_agree_dep' + sfx, float('nan')):.1f}% on departures (teacher "
                      f"{100 * ceilings['ceiling_dep' + sfx]:.1f}%), {100 * ev.get('held_agree_all' + sfx, float('nan')):.1f}% "
                      f"overall (teacher {100 * ceilings['ceiling_all' + sfx]:.1f}%)  held-out CE "
                      f"{ev['held_ce' + sfx]:.4f}", flush=True)
            for lane in lanes:
                if lane.rows.size == 0:
                    continue
                if ev[f"held_ce{lane.suffix}"] < lane.best_ce:
                    lane.best_ce = ev[f"held_ce{lane.suffix}"]
                    cur = model.state_dict()
                    best_state |= {k: cur[k].detach().cpu().clone() for k in lane.keys}
                    saved_best = True
                fit = ev.get(f"train_fit{lane.suffix}", 0.0)
                if lane.done:
                    continue
                if fit > lane.best_fit + cfg.min_gain:
                    lane.best_fit, lane.bad = fit, 0
                else:
                    lane.bad += 1
                    if lane.bad >= cfg.patience:
                        lane.done = True
                        print(f"  converged{' (' + lane.suffix[1:].upper() + ')' if lane.suffix else ''}: the training "
                              f"fit has not risen by {cfg.min_gain} in {lane.bad} evaluations", flush=True)
            if saved_best:
                torch.save(best_state, os.path.join(run_dir, "policy_fit_best_heldout.pt"))
                saved_best = False
    torch.save(model.state_dict(), os.path.join(run_dir, "policy_fit_last.pt"))
    if head is not None:
        torch.save(head.state_dict(), os.path.join(run_dir, "policy_fit_head_last.pt"))
    meta.update(finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), steps=step,
                lane_steps={lane.suffix[1:] or "all": lane.step for lane in lanes}, initial=first, final=last)
    (pathlib.Path(run_dir) / "metadata.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    log.close()
    print(f"policy fit done at step {step}: train fit {100 * last.get('train_fit', float('nan')):.1f}%, held-out "
          f"{100 * last.get('held_agree_dep', float('nan')):.1f}% (teacher {100 * ceiling:.1f}%) -> {run_dir}")
    return run_dir


def _copies(model: nn.Module) -> List[nn.Module]:
    """The independent networks inside `model`: itself, and under --ladder-side-nets its USSR copy."""
    twin = getattr(model, SIDE_NET_COPY, None)
    return [model] + ([twin] if isinstance(twin, nn.Module) else [])


def counts(model_cfg: Dict[str, Any]) -> Tuple[int, int]:
    """Parameters of a ladder shape and of the policy path alone (for sizing students)."""
    m = create_ladder_net("cpu", **model_cfg)
    total = sum(p.numel() for p in m.parameters())
    value = sum(p.numel() for n, p in m.named_parameters() if n.startswith(VALUE_HEADS))
    return total, total - value
