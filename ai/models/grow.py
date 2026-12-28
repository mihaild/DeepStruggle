"""Growing a trained LadderNet in place without changing what it plays.

`--resume-widen` (owner, 2026-10-13; the trunk 2026-12-14): a run resumed into a model whose grouped projections
(`lad_board`, `lad_card`: the whole board and the whole card block each into `entity_proj_dim` numbers through one
linear layer and a LayerNorm) are k_p times wider, and/or whose one-layer fusion trunk (`fusion_in`: a Linear, a
LayerNorm and a GELU, `hidden_dim` wide) is k_h times wider, continues from its state instead of restarting. The
projections are where the trunk loses state (research/findings/training/trunk_depth_and_state.md).

Each new unit is a copy of an old one (new unit i is old unit i mod n, n the old width): its incoming weights, bias and
LayerNorm gain and bias are the old unit's, exactly. A LayerNorm over a vector tiled k times has the same mean and
variance, so every copy carries exactly the old unit's activation. Every layer that reads the widened output reads
each copy with a share of the old unit's outgoing weight, the shares summing to the old weight: the fusion layer's
board and card columns read the projections' copies; the first layer of every head reads the trunk's copies --
`policy_head`, `pe_trunk` (the per-entity heads' trunk context), `branch_head_net` and `play_mode_head_net` (their
first `hidden_dim` columns; the rest is the active-card vector), the value heads and every training-only head
(`TRUNK_READERS`). The readers' sums are then the old ones, so the widened network computes the same function.

Symmetry breaking is exact: copies with identical incoming weights and identical outgoing shares would get identical
gradients and never separate, so the outgoing weight of old unit i on reader row r is split ASYMMETRICALLY, copy m
taking w * (1 + d_rim) / k with the d_rim summing to zero over the copies (relative size `split`, by default `SPLIT`,
--resume-widen-split; from a generator seeded by the run's seed and the tensor's name). The activations are identical, so the reader's sum is exact at step 0
-- in float32 storage too: the last copy takes the old weight less the others, and wherever that remainder is not a
float32 the element is split evenly, which is exact for a power-of-two k -- while the copies receive gradients that are
not multiples of each other (a per-element share).

HOW FAR apart those gradients point is the split's size, and it decides whether the added width is used at all (P68,
2026-12-25). At 1e-2, the size until then, the copies' gradients were ~0.5 degrees apart, and Adam, which takes the
direction and not the size, moved the copies together: after 410M steps the P68 arm's copies were 0.1-0.2 degrees apart
while the units themselves had turned 8-10, and the width probe A51's 0.03 at its end -- a network of the old width. At
1.0 the gradients are 27-41 degrees apart, and in 192 steps the copies separated about as far as the units turned
(research/log/P68_rescaled_plateau_calibration.md). A share that is the same for every reader (a : 1 - a) would scale one
copy's gradient against the other's and separate nothing under Adam, whatever a. At 1.0 about 29% of the elements fall to
the even split of the exactness rule above; the rest separate the copies.

Before 2026-12-14 the projection copies were separated by zero-sum noise on their incoming weights instead, which moved
the output at second order.

Adam's moments follow the gradients: a copy's incoming weights and LayerNorm parameters see ~1/k of the old unit's
gradient (its outgoing share is ~1/k), so their first moment is scaled by 1/k and the second by 1/k^2, which keeps each
element's step the size it was; a reader's column sees the old column's gradient (the copy's activation is the old
one) and keeps its moments. A --ladder-side-nets network widens each side's network alike (`ussr_net.`-prefixed keys
too), and --ladder-side-heads' USSR head copies (`ussr_heads.`) read the shared trunk's copies the same way.

The trunk is widened only where it is the fusion layer alone: residual blocks, a trunk norm or a sphere trunk after it
are refused (their streams would widen too), as are level 1 and the turn record's readers (they add to the fusion
layer's units), and card lookup and token layers (they read the projections).
"""

from __future__ import annotations

import math
import zlib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from ai.models.head_registry import AUX_HEADS, HEADS, SIDE_HEADS_COPY, SIDE_NET_COPY
from ai.models.head_registry import ENTITY_HEADS as ENTITY_HEAD_MODULES

#: The grouped projections, in the order the fusion layer reads them (board, then cards).
PROJECTIONS = ("lad_board", "lad_card")
FUSION = "fusion_in.0.weight"
#: The trunk's per-unit parameters: the fusion Linear's rows and bias, its LayerNorm's gain and bias.
TRUNK_UNIT = ("fusion_in.0.weight", "fusion_in.0.bias", "fusion_in.1.weight", "fusion_in.1.bias")
#: Every module whose first Linear reads the trunk's output in its first `hidden_dim` input columns: every head of the
#: head registry but the per-entity heads (they read the trunk through `pe_trunk`) and region attention (it reads the
#: per-country inputs), and every training-only head.
TRUNK_READERS: Tuple[str, ...] = tuple(h.name for h in HEADS if not h.entity and h.name != "region_attn") + AUX_HEADS
#: Modules that read the trunk or the projections in a way the widening does not define.
_REFUSED_TRUNK = ("res_blocks.", "trunk_norm.", "sphere.", "level1.", "rec_trunk_out.", "rec_scatter_out.", "rec_gru_out.")
_REFUSED_PROJ = ("cl_", "tok_")
#: The asymmetric split's default relative size: copy m of an outgoing weight w is w * (1 + d_m) / k, d_m ~ SPLIT, sum d_m
#: = 0. Order 1, so the copies' gradients differ in direction; SPLIT_BEFORE_RECORDED is what every widening before
#: --resume-widen-split (2026-12-25) used, whose copies do not separate (module docstring).
SPLIT = 1.0
SPLIT_BEFORE_RECORDED = 1e-2


def net_prefixes(sd: Mapping[str, Any]) -> Tuple[str, ...]:
    """The key prefix of each complete network in a state dict: "" and, under --ladder-side-nets, "ussr_net."."""
    return ("",) + ((f"{SIDE_NET_COPY}.",) if f"{SIDE_NET_COPY}.{FUSION}" in sd else ())


def _dims(sd: Mapping[str, torch.Tensor], pre: str) -> Tuple[int, int]:
    """(projection width, trunk width) of the network under `pre`."""
    return int(sd[f"{pre}lad_board.0.weight"].shape[0]), int(sd[f"{pre}{FUSION}"].shape[0])


def _factor(old: int, new: int, what: str) -> int:
    if new < old or new % old:
        raise ValueError(f"the target's {what} ({new}) is not an integer multiple of the saved one's ({old})")
    return new // old


def widen_factors(saved: Mapping[str, torch.Tensor], target: Mapping[str, torch.Tensor]) -> Tuple[int, int]:
    """(k_p, k_h): how many times wider the target's grouped projections and fusion trunk are than the saved ones;
    1 where equal. Every network of a side-split state must agree."""
    if net_prefixes(saved) != net_prefixes(target):
        raise ValueError("the saved state and the target differ in their side networks (--ladder-side-nets)")
    out: Optional[Tuple[int, int]] = None
    for pre in net_prefixes(saved):
        if int(saved[f"{pre}lad_card.0.weight"].shape[0]) != int(saved[f"{pre}lad_board.0.weight"].shape[0]) or \
                int(target[f"{pre}lad_card.0.weight"].shape[0]) != int(target[f"{pre}lad_board.0.weight"].shape[0]):
            raise ValueError("the board and card projections differ in width")
        (p, h), (p_new, h_new) = _dims(saved, pre), _dims(target, pre)
        k = (_factor(p, p_new, "projection width"), _factor(h, h_new, "fusion width"))
        if out is not None and k != out:
            raise ValueError(f"the side networks widen by different factors: {out} and {k}")
        out = k
    assert out is not None
    return out


def check_widenable(sd: Mapping[str, Any], k_proj: int, k_trunk: int) -> None:
    """Refuse a network (a state dict, or a model's) whose widened parts are read or extended by modules the widening
    does not define: residual blocks, a trunk norm or a sphere trunk after a widened fusion trunk, level 1 or a record
    reader adding to it; card lookup or token layers beside widened projections. Checked on the saved state and on the
    model it resumes into (a sphere grown in the same resume is only in the model)."""
    copies = ("", f"{SIDE_NET_COPY}.")
    for k, refused, what in ((k_trunk, _REFUSED_TRUNK, "the fusion trunk can be widened only where it is the whole "
                                                       "trunk"),
                             (k_proj, _REFUSED_PROJ, "the projections can be widened only where the fusion layer "
                                                     "alone reads them")):
        if k > 1:
            bad = [n for n in sd if n.startswith(tuple(c + r for c in copies for r in refused))]
            if bad:
                raise ValueError(f"{what}; {bad[0]} reads or extends it")


def _tile_rows(t: torch.Tensor, k: int) -> torch.Tensor:
    return t.repeat((k,) + (1,) * (t.dim() - 1))


def _generator(seed: int, name: str) -> torch.Generator:
    """The split's generator for one tensor: the run's seed and the tensor's name, so the network, pi_ref, an average
    and theta_0 split alike whichever other tensors each holds."""
    return torch.Generator().manual_seed((int(seed) * 1_000_003 + zlib.crc32(name.encode())) % (2 ** 63))


def _split_cols(w: torch.Tensor, k: int, split: float, gen: torch.Generator) -> Tuple[torch.Tensor, int]:
    """The columns of `w` (R, n) split into k copies (R, k * n), copy m at [m * n, (m + 1) * n): column i of copy m is
    w[:, i] * (1 + d_m) / k with the d_m summing to zero, and the copies summing to w exactly in `w`'s dtype. Returns
    the split and the number of elements whose copies do not sum to w exactly (0 for a power-of-two k)."""
    if k == 1:
        return w.clone(), 0
    w64 = w.double()
    # Drawn on the CPU generator whatever device `w` is on, so a state on the GPU (a resume loads to the trainer's
    # device) splits exactly as the same state on the CPU.
    z = torch.randn((k,) + tuple(w.shape), generator=gen, dtype=torch.float64).to(w.device)
    d = (z - z.mean(dim=0, keepdim=True)) * float(split)
    parts = [(w64 * (1.0 + d[m]) / k).to(w.dtype) for m in range(k - 1)]

    def rest(ps: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        r64 = w64 - torch.stack([q.double() for q in ps]).sum(dim=0)
        r = r64.to(w.dtype)
        return r, r.double() != r64

    last, bad = rest(parts)
    if bool(bad.any()):
        even = (w64 / k).to(w.dtype)
        parts = [torch.where(bad, even, q) for q in parts]
        last, bad = rest(parts)
    inexact = int((torch.stack([q.double() for q in parts + [last]]).sum(dim=0) != w64).sum())
    return torch.cat(parts + [last], dim=1), inexact


def _readers(sd: Mapping[str, torch.Tensor], pre: str) -> List[str]:
    """The weight names reading the trunk of the network under `pre`: its own heads, and under --ladder-side-heads
    (the "" network only) the USSR head copies."""
    copies = (pre,) + ((f"{SIDE_HEADS_COPY}.",) if pre == "" else ())
    out: List[str] = []
    for c in copies:
        for m in TRUNK_READERS:
            for name in (f"{c}{m}.0.weight", f"{c}{m}.weight"):
                if name in sd:
                    out.append(name)
                    break
    return out


def widen_state_dict(sd: Mapping[str, torch.Tensor], k_proj: int, k_trunk: int = 1, *, seed: int,
                     split: float = SPLIT, dims: Optional[Mapping[str, Tuple[int, int]]] = None,
                     stats: Optional[Dict[str, int]] = None) -> Dict[str, torch.Tensor]:
    """The state dict of the same network with its grouped projections k_proj and its fusion trunk k_trunk times
    wider (module docstring). Every network of a side-split state is widened. The split's draws depend only on `seed`
    and each tensor's name, so a network and an identical reference widen identically.

    `dims` ({prefix: (projection width, trunk width)}) is for a partial state (theta_0 of --head-l2-init-coef, which
    holds heads only); a full state dict gives its own. `stats["inexact"]` counts the elements whose copies do not sum
    to the old weight exactly in its dtype (0 for power-of-two factors).
    """
    if k_proj < 1 or k_trunk < 1:
        raise ValueError("the widening factors must be >= 1")
    if not (math.isfinite(split) and split > 0):
        raise ValueError(f"the split's relative size must be a positive number, not {split}: equal shares never separate")
    out = {name: t.clone() for name, t in sd.items()}
    if k_proj == 1 and k_trunk == 1:
        return out
    check_widenable(sd, k_proj, k_trunk)
    inexact = 0
    for pre in (net_prefixes(sd) if dims is None else tuple(dims)):
        p, h = dims[pre] if dims is not None else _dims(sd, pre)
        if k_proj > 1:
            for proj in PROJECTIONS:
                for leaf in ("0.weight", "0.bias", "1.weight", "1.bias"):
                    name = f"{pre}{proj}.{leaf}"
                    if name in sd:
                        out[name] = _tile_rows(sd[name], k_proj)
        fusion = f"{pre}{FUSION}"
        if fusion in sd:
            w = sd[fusion]
            if k_proj > 1:
                gen = _generator(seed, fusion)
                board, n_b = _split_cols(w[:, :p], k_proj, split, gen)
                card, n_c = _split_cols(w[:, p:2 * p], k_proj, split, gen)
                inexact += n_b + n_c
                w = torch.cat([board, card, w[:, 2 * p:]], dim=1)
            out[fusion] = _tile_rows(w, k_trunk)
        if k_trunk > 1:
            for leaf in TRUNK_UNIT[1:]:
                if f"{pre}{leaf}" in sd:
                    out[f"{pre}{leaf}"] = _tile_rows(sd[f"{pre}{leaf}"], k_trunk)
            for name in _readers(sd, pre):
                r = sd[name]
                cols, n = _split_cols(r[:, :h], k_trunk, split, _generator(seed, name))
                inexact += n
                out[name] = torch.cat([cols, r[:, h:]], dim=1)
    if stats is not None:
        stats["inexact"] = stats.get("inexact", 0) + inexact
    return out


def widen_optimizer_state(saved: Dict[str, Any], names: Sequence[str], saved_sd: Mapping[str, torch.Tensor],
                          k_proj: int, k_trunk: int = 1) -> Dict[str, Any]:
    """An Adam state dict for the widened network: `names` are the model's parameter names in `named_parameters()`
    order (the order the saved state indexes), `saved_sd` the saved (unwidened) network, whose widths it reads."""
    rows: Dict[str, int] = {}          # name -> the factor its rows are copied by (its moments scaled by 1/k^power)
    cols: Dict[str, Tuple[str, int, int]] = {}    # name -> ("fusion", p, -) or ("reader", h, -)
    for pre in net_prefixes(saved_sd):
        p, h = _dims(saved_sd, pre)
        for proj in PROJECTIONS:
            for leaf in ("0.weight", "0.bias", "1.weight", "1.bias"):
                rows[f"{pre}{proj}.{leaf}"] = k_proj
        for leaf in TRUNK_UNIT:
            rows[f"{pre}{leaf}"] = k_trunk
        cols[f"{pre}{FUSION}"] = ("fusion", p, k_proj)
        for name in _readers(saved_sd, pre):
            cols[name] = ("reader", h, k_trunk)
    state: Dict[Any, Any] = {}
    for idx, st in saved["state"].items():
        name = names[int(idx)]
        new_st = dict(st)
        for key, power in (("exp_avg", 1), ("exp_avg_sq", 2)):
            if key not in st:
                continue
            t = st[key]
            if name in cols:
                kind, n, k = cols[name]
                if kind == "fusion":
                    t = torch.cat([t[:, :n].repeat(1, k), t[:, n:2 * n].repeat(1, k), t[:, 2 * n:]], dim=1)
                else:
                    t = torch.cat([t[:, :n].repeat(1, k), t[:, n:]], dim=1)
            if name in rows and rows[name] > 1:
                t = _tile_rows(t, rows[name]) / float(rows[name] ** power)
            new_st[key] = t
        state[idx] = new_st
    return {"state": state, "param_groups": [dict(g) for g in saved["param_groups"]]}


# ---- token layers grown at identity (P35 item 1's grown read) ---------------------------------------

#: The per-entity heads' first layers (the head registry's entity heads: country, card, P42's macro): their input is
#: (identity, token, raw slots, trunk context), so a grown token path widens them at
#: [identity_dim, identity_dim + token_dim).
ENTITY_HEADS: Tuple[str, ...] = tuple(f"{h}.0.weight" for h in ENTITY_HEAD_MODULES)


def _insert_zero_cols(w: torch.Tensor, at: int, n: int) -> torch.Tensor:
    return torch.cat([w[:, :at], w.new_zeros(w.shape[0], n), w[:, at:]], dim=1)


def grow_tokens_state_dict(saved: Mapping[str, torch.Tensor], target: Mapping[str, torch.Tensor],
                           token_dim: int, identity_dim: int) -> Dict[str, torch.Tensor]:
    """The state dict of `target` -- the saved network with `--ladder-token-layers` added -- that computes
    exactly what the saved network did: every saved tensor kept, the token modules as `target` initialised
    them, and zero weights wherever the fusion layer (its last `token_dim` inputs: the global token) and the
    per-entity heads (inputs [identity_dim, identity_dim + token_dim): each entity's token) read the new
    path. The zero weights take gradient at once, so the token path starts learning from the first step
    (the Cell A pattern)."""
    return grow_heads_state_dict(saved, target, token_dim=token_dim, identity_dim=0, target_identity_dim=identity_dim,
                                 card_head=False)


#: The per-card head (and its --ladder-head-norm), absent from a `--ladder-head-entities country` network.
CARD_HEAD: Tuple[str, ...] = ("pe_card.", "head_norms.pe_card.")
#: Its output layer, which LadderNet builds at zero: the grown card logits are the dense head's, exactly.
CARD_HEAD_OUT: Tuple[str, ...] = ("pe_card.2.weight", "pe_card.2.bias")
#: The learned identity embeddings (--identity-dim), which the per-entity heads read beside each entity's raw row.
IDENTITY: Tuple[str, ...] = ("card_identity.", "country_identity.")


def grow_heads_state_dict(saved: Mapping[str, torch.Tensor], target: Mapping[str, torch.Tensor], *,
                          token_dim: int, identity_dim: int, target_identity_dim: int,
                          card_head: bool) -> Dict[str, torch.Tensor]:
    """The state dict of `target` -- the saved network with any of token layers (`token_dim` > 0, their width), the
    identity embeddings (`identity_dim` > 0: the saved network has none) and the per-card head (`card_head`: it has
    only the per-country head) added -- that computes exactly what the saved network did (P62 S2 / S4).

    Every saved tensor is kept; the new modules are as `target` initialised them; the per-card head's output layer
    must be zero there (LadderNet builds it so), so every card logit stays the dense head's; and every saved layer
    that reads a new input reads it through zero columns: the fusion layer's last `token_dim` inputs (the global
    token), and the per-entity heads' first layers, whose input is (identity, token, raw slots, trunk context) --
    the identity at [0, identity_dim) when it is new and the token at [target_identity_dim, + token_dim)."""
    if any(k.startswith("region_attn.") for k in target):
        raise ValueError("growing token layers, identity or the per-card head under region attention is not defined: "
                         "its input widens too")
    extra = sorted(set(saved) - set(target) - {"keep_idx"})
    if extra:
        raise ValueError(f"the saved state has tensors the grown network lacks: {extra[:5]}")
    if card_head and any(k.startswith(CARD_HEAD) for k in saved):
        raise ValueError("growing the per-card head: the saved network already has one")
    if identity_dim and any(k.startswith(IDENTITY) for k in saved):
        raise ValueError("growing identity embeddings: the saved network already has them")
    out: Dict[str, torch.Tensor] = {}
    for name, t in target.items():
        s = saved.get(name)
        if s is not None and s.shape == t.shape:
            out[name] = s.clone()
        elif name == FUSION and token_dim and s is not None and s.shape[1] + token_dim == t.shape[1]:
            out[name] = _insert_zero_cols(s, s.shape[1], token_dim)
        elif name in ENTITY_HEADS and s is not None and s.shape[1] + identity_dim + token_dim == t.shape[1]:
            w = _insert_zero_cols(s, 0, identity_dim) if identity_dim else s
            out[name] = _insert_zero_cols(w, target_identity_dim, token_dim) if token_dim else w.clone()
        elif s is None and token_dim and name.startswith("tok_"):
            out[name] = t.clone()
        elif s is None and identity_dim and name.startswith(IDENTITY):
            out[name] = t.clone()
        elif s is None and card_head and name.startswith(CARD_HEAD):
            if name in CARD_HEAD_OUT and t.any():
                raise ValueError(f"growing the per-card head: the new network's {name} is not zero, so the card "
                                 "logits would change")
            out[name] = t.clone()
        else:
            raise ValueError(f"cannot grow {name}: saved {None if s is None else tuple(s.shape)}, "
                             f"target {tuple(t.shape)}")
    return out


def grow_tokens_optimizer_state(saved: Dict[str, Any], names: Sequence[str], token_dim: int,
                                identity_dim: int) -> Dict[str, Any]:
    """Adam's state for the grown network: `names` are its parameter names in `named_parameters()` order.
    The saved state indexed the same names less the token modules; a widened weight's moments get zero
    columns where its weights did, the token modules start without state (Adam initialises it). The groups
    come back as one in model order, which the trainer maps onto its own (per-rate) groups, as
    grow_macro_optimizer_state's (audit T-15, 2026-11-22: rewriting only the first of several saved groups gave
    duplicate parameter indices, so a --mup / --policy-head-lr-mult / --no-decay-norms-biases state crashed)."""
    old = [n for n in names if not n.startswith("tok_")]
    flat = [int(i) for g in saved["param_groups"] for i in g["params"]]
    if flat != list(range(len(old))):
        raise ValueError(f"the saved optimizer does not index the {len(old)} parameters of the network less its token "
                         f"modules in model order")
    state: Dict[Any, Any] = {}
    for i, name in enumerate(names):
        if name.startswith("tok_"):
            continue
        st = saved["state"].get(old.index(name))
        if st is None:
            continue
        new_st = dict(st)
        for key in ("exp_avg", "exp_avg_sq"):
            if key not in st:
                continue
            m = st[key]
            if name == FUSION:
                new_st[key] = _insert_zero_cols(m, m.shape[1], token_dim)
            elif name in ENTITY_HEADS:
                new_st[key] = _insert_zero_cols(m, identity_dim, token_dim)
        state[i] = new_st
    group = dict(saved["param_groups"][0])
    group["params"] = list(range(len(names)))
    return {"state": state, "param_groups": [group]}


#: P42: the dense policy output, which grows from the base flat width to the macro view's.
POLICY_OUT = ("policy_head.3.weight", "policy_head.3.bias")
#: The macro view's per-country head, absent from a base network.
MACRO_HEAD: Tuple[str, ...] = ("pe_macro.", "head_norms.pe_macro.")   # the macro head, and its --ladder-head-norm
#: The grown until-control rows' bias: on J5's 700M positions -10 left up to 1.8e-4 of probability on them, past the
#: identity bar of 1e-4; -12 is ~e^-2 of that.
MACRO_START_BIAS = -12.0


def grow_macro_state_dict(saved: Mapping[str, torch.Tensor], target: Mapping[str, torch.Tensor],
                          base_size: int, bias: float = MACRO_START_BIAS) -> Dict[str, torch.Tensor]:
    """The state dict of `target` -- the saved base network in P42's macro view -- that plays what the saved one
    did on every base slot: every saved tensor kept, the dense policy output's new rows (the until-control slots)
    at weight 0 and bias `bias`, and the macro head as `target` initialised it (its output layer is zero). The
    until-control slots then start at ~e^bias against the base options, and the zero-avoiding term lifts them."""
    extra = sorted(set(saved) - set(target) - {"keep_idx"})
    if extra:
        raise ValueError(f"the saved state has tensors the grown network lacks: {extra[:5]}")
    out: Dict[str, torch.Tensor] = {}
    for name, t in target.items():
        s = saved.get(name)
        if s is not None and s.shape == t.shape:
            out[name] = s.clone()
        elif name in POLICY_OUT and s is not None and s.shape[0] == base_size and t.shape[0] > base_size:
            new = t.new_full((t.shape[0] - base_size,) + tuple(t.shape[1:]),
                             0.0 if name.endswith("weight") else bias)
            out[name] = torch.cat([s.to(t.dtype), new], dim=0)
        elif s is None and name.startswith(MACRO_HEAD):
            out[name] = t.clone()
        else:
            raise ValueError(f"cannot grow {name} into the macro view: saved "
                             f"{None if s is None else tuple(s.shape)}, target {tuple(t.shape)}")
    return out


def grow_macro_optimizer_state(saved: Dict[str, Any], names: Sequence[str], sizes: Mapping[str, int],
                               base_size: int) -> Dict[str, Any]:
    """Adam's state for the grown network: `names` are its parameter names in `named_parameters()` order, `sizes`
    the grown dense output's row count per name. The saved state indexed the same names less the macro head; the
    dense output's moments get zero rows for the new slots, the macro head starts without state. The groups come back
    as one in model order, which the trainer maps onto its own (per-rate) groups, as for any added head."""
    old = [n for n in names if not n.startswith(MACRO_HEAD)]
    new_index = {name: i for i, name in enumerate(names)}
    state: Dict[Any, Any] = {}
    for j, name in enumerate(old):
        st = saved["state"].get(j)
        if st is None:
            continue
        new_st = dict(st)
        if name in POLICY_OUT:
            for key in ("exp_avg", "exp_avg_sq"):
                m = st.get(key)
                if m is None:
                    continue
                if m.shape[0] != base_size:
                    raise ValueError(f"{name}'s moments have {m.shape[0]} rows, expected {base_size}")
                pad = m.new_zeros((sizes[name] - base_size,) + tuple(m.shape[1:]))
                new_st[key] = torch.cat([m, pad], dim=0)
        state[new_index[name]] = new_st
    flat = [int(i) for g in saved["param_groups"] for i in g["params"]]
    if flat != list(range(len(old))):
        raise ValueError(f"the saved optimizer does not index the {len(old)} parameters of the network less its macro "
                         f"head in model order")
    group = dict(saved["param_groups"][0])
    group["params"] = list(range(len(names)))
    return {"state": state, "param_groups": [group]}


#: P65's record readers (ai/models/record_encoder.py, LadderNet --ladder-record-*): every module the modest form adds.
RECORD_MODULES = ("record_enc.", "rec_queries", "rec_trunk_read.", "rec_trunk_out.", "rec_country_q.",
                  "rec_country_read.", "rec_country_out.",
                  # the readers without attention: the entity scatter and the GRU
                  "rec_scatter.", "rec_scatter_country.", "rec_scatter_card.", "rec_scatter_global.",
                  "rec_scatter_out.", "rec_scatter_head.", "rec_gru.", "rec_gru_out.", "rec_gru_head.")
#: Its read-ins, which the grown network must start at zero (each ADDED to an existing pre-activation).
RECORD_READ_INS = tuple(f"{m}.{w}" for m in ("rec_trunk_out", "rec_country_out", "rec_scatter_out", "rec_scatter_head",
                                             "rec_gru_out", "rec_gru_head") for w in ("weight", "bias"))


def _strip_side(key: str) -> str:
    return key[len(SIDE_NET_COPY) + 1:] if key.startswith(SIDE_NET_COPY + ".") else key


def grow_record_state_dict(saved: Mapping[str, torch.Tensor], target: Mapping[str, torch.Tensor]
                           ) -> Dict[str, torch.Tensor]:
    """The state dict of `target` -- the saved network with a turn-record reader added (the modest form, the entity
    scatter or the GRU: `--ladder-record-*`,
    the TURN_RECORD observation bit) -- that computes exactly what the saved network did: every saved tensor kept, the
    record modules as `target` initialised them, the read-ins at zero (they are added to the fusion's and the
    per-country head's pre-activations, so the sum is the saved one bit for bit), and the observation-feature buffers
    the target's (the record bit set). A saved tensor the target lacks, a shape that differs, or a new tensor that is
    not a record module is refused."""
    out = dict(target)
    for k, v in saved.items():
        if k not in target:
            raise ValueError(f"growing the record: the saved {k} has no place in the target network")
        base = _strip_side(k)
        if base == "obs_features":
            continue
        if tuple(v.shape) != tuple(target[k].shape):
            raise ValueError(f"growing the record: {k} is {tuple(v.shape)} saved, {tuple(target[k].shape)} in the target")
        out[k] = v.detach().clone()
    for k in target:
        if k in saved:
            continue
        if not _strip_side(k).startswith(RECORD_MODULES):
            raise ValueError(f"growing the record: {k} is new and is not a record module")
        if _strip_side(k) in RECORD_READ_INS and bool(torch.any(target[k] != 0)):
            raise ValueError(f"growing the record: the read-in {k} must start at zero")
    return out
