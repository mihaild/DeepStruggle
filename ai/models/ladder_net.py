"""LadderNet — one backbone that can express every rung of P21.

`research/plans/P21_architecture_ladder.md` builds the architecture up from a flat MLP one
mechanism at a time, so that each mechanism gets a matched control by construction. That needs a
backbone whose structure is *configuration*, not a class hierarchy:

    M0  input_mode="flat"                                     a plain MLP
    M1  input_mode="grouped"                                  per-block dense projections
    M2  input_mode="entity",  aggregation="flatten"           shared encoder, position kept
    M3  ... + card_self_attention=True                        cards attend to cards
    M4  ... + cross_attention=True                            cards attend to countries
    M5  ... aggregation="pool"                                the removal that is measured last

and orthogonally `per_entity_heads` and `identity_dim`, which exist to repair the pooling loss
and are therefore tested as a 2x2 against `aggregation` rather than as rungs.

**Every axis is required at construction. There are no defaults.** A defaulted `layout` argument
was the mechanism behind five separate instances of one bug in this repository, because handing a
model the wrong variant returns a number instead of raising. The same discipline applies here: the
configuration is explicit, it is recorded on the model by `ladder_config()`, and `create_like`
rebuilds a copy from that record rather than from a caller's argument list.

`ColdWarNetMLP` already implements the M0 shape and predates this file; `input_mode="flat"`
reproduces it. The older class is left alone so E3-era MLP checkpoints keep loading.

**Per-side parameters** (owner, 2026-11-23; A38 / A39): `side_heads` gives every head after the trunk a USSR copy
(`ussr_heads.*`), `side_nets` the whole network (`ussr_net.*`); each row goes through its own side's copy by I_AM_US
(global 61). See the note where they are built, and `ai/models/head_registry.py` for how the tools see the copies.
"""

from __future__ import annotations

import contextlib
import copy
from typing import Any, Callable, Dict, Iterator, Tuple, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import ts_engine as ts

from ai.models.coldwar_net_v2 import (STATIC_BOARD_SLOTS, STATIC_CARD_SLOTS,
                                      ColdWarNetV2, pad_mask, static_input_mask)
from ai.models.level1 import Level1
from ai.models.token_transformer import RMSNorm, TokenTransformer
from ai.models.record_encoder import RECORD_WIDTH, Block, CrossRead, RecordEncoder, RecordGRU, RecordScatter
from ai.models.head_registry import HEAD_NORMS, NORM_HEADS, SIDE_HEAD_MODULES, SIDE_HEADS_COPY, SIDE_NET_COPY
from ai.models.hyperspherical import SphereTrunk
from bindings.action_encoder import ActionEncoder

#: The branch block of the flat action space (event branches, CONFIRM_DONE, DEFCON values, regions).
BRANCH_BLOCK = ActionEncoder.BASE_ACTION_SIZE - ActionEncoder.BRANCH_OFFSET
#: The play-mode block (EVENT, SPACE, OPS_INFLUENCE, OPS_COUP, OPS_REALIGN).
PLAY_MODE_BLOCK = 5
#: Card-feature slot 13: 1.0 for the card the decision is about (engine/include/ts/game_state.hpp).
ACTIVE_CARD_SLOT = ts.OBS_CARD_ACTIVE
#: The card row's "in my hand" slot (card_slots::MY_HAND): the asymmetric token layout's hand slots read it.
MY_HAND_SLOT = ts.OBS_CARD_MY_HAND
#: Global feature 61, I_AM_US: 1.0 when the observation is the US's, 0.0 the USSR's (engine/src/observation.cpp).
#: A side-split network (--ladder-side-heads / --ladder-side-nets) routes each row by it; tests/training check it
#: against the engine.
I_AM_US_GLOBAL = 61


def static_routing() -> bool:
    """Whether the forward is being traced or captured at fixed shapes -- torch.compile, torch.export / ONNX, a JIT
    trace or a CUDA-graph capture -- where a side-split network cannot split its batch by side (a data-dependent
    shape) and runs every row through both copies instead, keeping each row's own side's output."""
    if torch.compiler.is_compiling() or torch.compiler.is_exporting() or torch.jit.is_tracing():
        return True
    if torch.onnx.is_in_onnx_export():
        return True
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def select_rows(us: torch.Tensor, a: Any, b: Any) -> Any:
    """Per row, `a`'s value where `us` (B,) is true and `b`'s elsewhere: for a tensor, or for a tuple of tensors and
    Nones (the same structure in both)."""
    if isinstance(a, tuple):
        return tuple(select_rows(us, x, y) for x, y in zip(a, b))
    if a is None:
        return None
    assert isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
    return torch.where(us.view(-1, *([1] * (a.dim() - 1))), a, b)


def merge_rows(a: Any, b: Any, order: torch.Tensor) -> Any:
    """`a`'s rows then `b`'s, put back in batch order (`order[i]`: the stacked row that is batch row i)."""
    if isinstance(a, tuple):
        return tuple(merge_rows(x, y, order) for x, y in zip(a, b))
    if a is None:
        return None
    assert isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)
    return torch.cat([a, b], dim=0).index_select(0, order)


#: The one-network implementations a side-split network routes each side's rows through (`LadderNet._routed`).
RowFn = Callable[["LadderNet", torch.Tensor, "torch.Tensor | None"], Any]

#: Countries the ownership head predicts: all 84 (P29 bet 2).
#: Width of each optional observation block, by ts.OBS_FEATURE_* bit (engine/include/ts/game_state.hpp,
#: obs_features). Restated so the model does not import the engine; tests/bindings check it
#: against ts.obs_size_for.
#: OPP_EVENT_GATED (1 << 3) is a rule bit (ts.OBS_FEATURES_RULES): no width, and nothing in the
#: observation changes -- it is the rule the network's seat plays, which it is trained with.
OBS_FEATURE_WIDTHS: Dict[int, int] = {1 << 1: 3, 1 << 2: 0,   # OPS_BUDGET, HEADLINE_REVEAL (no width)
                                      1 << 3: 0,             # OPP_EVENT_GATED (no width)
                                      1 << 4: 0,             # CANONICAL_FIRST (P43, a rule bit, no width)
                                      1 << 5: 0,             # CANONICAL_LAST (P43, a rule bit, no width)
                                      1 << 6: 0,             # CANONICAL_LEARNED (P43 V3, a rule bit, no width)
                                      1 << 7: 0,             # PLACEMENT_LEGAL (edits base slot 19, no width)
                                      1 << 8: 0,             # PLACEMENT_ORDER (edits base slot 19, no width)
                                      1 << 9: 0,             # OWN_EVENT_GATED (a person's rule bit, no width)
                                      1 << 10: 0,            # ALWAYS_ASK_DISCARD (retired 2026-12-14; reserved, no width)
                                      1 << 11: 0,            # UNCAPPED_DEFICIT (base slots 24-25 uncapped, no width)
                                      1 << 12: 0,            # HONEST_CONTEXT (base globals 80-82, 86, 87; no width)
                                      1 << 13: 0,            # RELATIVE_EFFECTS (base globals 12-56; no width)
                                      1 << 14: 176,          # LAST_PLAY (P59: 84 + 84 per country, 8 global)
                                      1 << 15: 0,            # OWN_KNOWN (P60: card slot 2 on my public cards; no width)
                                      1 << 16: 0,            # COUP_LOSS_SLOT (board slot 7 as the coup plays it; no width)
                                      1 << 17: 192 * 14 + 2,  # TURN_RECORD (P65: read by the record encoder only)
                                      1 << 18: 0}            # LEAKY_STOP (global 86 in every view, the pre-2026-12-15 view; no width)

#: P59 (owner, 2026-11-29): the LAST_PLAY block (ts.OBS_FEATURE_LAST_PLAY), the opponent's last completed card play.
#: Its two per-country parts -- the change of the opponent's Influence and of the decider's, / 4 -- join each country's
#: row (26 -> 28 slots) wherever the rows are read (the grouped board projection, the per-country head, the token
#: path's country tokens); its eight global floats join the global group after the 100 base globals and any OPS_BUDGET.
#: The observation keeps the engine's layout; `LadderNet._split_input` regroups it.
LAST_PLAY_BIT = 1 << 14
LAST_PLAY_COUNTRY = 2
LAST_PLAY_GLOBAL = 8


def _obs_extra(features: int) -> int:
    unknown = int(features) & ~sum(OBS_FEATURE_WIDTHS)
    if unknown:
        raise ValueError(f"unknown observation feature bits {unknown:#x}")
    return sum(w for bit, w in OBS_FEATURE_WIDTHS.items() if int(features) & bit)


#: P65 (owner, 2026-12-14): the TURN_RECORD block (ts.OBS_FEATURE_TURN_RECORD), the turn's public micro-actions. Its
#: identities are embedded by the record encoder (`ai/models/record_encoder.py`), never read as numbers, so it is not in
#: the global group: a network reads it only through `--ladder-record-layers` (the modest form) or
#: `--ladder-summary-tokens` (the bounded form), and a network given the bit without either is refused.
TURN_RECORD_BIT = 1 << 17


def _obs_global_extra(features: int) -> int:
    """The appended floats the global group reads: every block's, less LAST_PLAY's per-country part (the rows') and
    TURN_RECORD (the record encoder's)."""
    return (_obs_extra(features) - (84 * LAST_PLAY_COUNTRY if int(features) & LAST_PLAY_BIT else 0)
            - (RECORD_WIDTH if int(features) & TURN_RECORD_BIT else 0))


AUX_OWN_COUNTRIES = 84
#: outputs per card of the card-event head: 5 Ops-reach + 12 event-outcome targets
#: (ai.training.card_event_targets.AUX_DIM; restated here so the model does not import the engine).
CARD_AUX_DIM = 17
#: Attention heads in the C1 token path. Pinned (not a setting), because the head count cannot be
#: recovered from the weights.
TOKEN_HEADS = 4
#: The attention head count a checkpoint without `num_attn_heads_buf` was built with (every one before 2026-11-22).
DEFAULT_NUM_ATTN_HEADS = 4


def conventional_card_lookup_dim(hk: int) -> int:
    """The card lookup's per-head width a checkpoint without `cl_heads_buf` was built with, from heads x dim."""
    return 32 if hk % 32 == 0 else hk


#: How the observation is read before the trunk.
INPUT_MODES: Tuple[str, ...] = ("flat", "grouped", "entity")
#: How per-entity tokens become a fixed-size vector. Only meaningful for `input_mode="entity"`.
AGGREGATIONS: Tuple[str, ...] = ("flatten", "pool")
#: Which per-entity heads exist. The card-collision finding predicts `country` carries most of
#: M2's +352.8 Elo, since `pe_card` cannot distinguish 95 of 110 cards without identity.
HEAD_ENTITIES: Tuple[str, ...] = ("both", "country", "card")
#: What the trunk reads off the main token path (P66): J5's global token and two means, or the global token and the
#: register tokens concatenated.
TOKEN_READOUTS: Tuple[str, ...] = ("mean", "registers")
#: The token path's arithmetic (--ladder-token-precision): "auto" (bf16 autocast on the GPU, float32 elsewhere: every
#: run so far), "bf16" (autocast on any device), "fp32" (none).
TOKEN_PRECISIONS: Tuple[str, ...] = ("auto", "bf16", "fp32")


def _token_bf16(precision: str, x: torch.Tensor) -> bool:
    """Whether the token path runs under bf16 autocast for an input on `x`'s device."""
    if precision == "auto":
        return bool(x.is_cuda)
    if precision not in TOKEN_PRECISIONS:
        raise ValueError(f"token precision must be one of {TOKEN_PRECISIONS}; got {precision!r}")
    return precision == "bf16"


class _LeakUp(torch.autograd.Function):
    """Adds zero going forward; going back, `leak` times the incoming gradient where it is negative
    -- where gradient descent would RAISE the logit -- weighted by how saturated the move is
    (`weight`, tanh^2 of its scaled deficit: 0 at the top move, ~1 deep in the cap), and nothing
    where it would lower it. Unweighted, the top move took the leak too -- every well-rewarded top
    move pushed up twice as hard, the gaps widened until every alternative sat at the floor, and
    entropy fell 0.26 -> 0.07 in 25M (E7-A8-R1-S44@6400M+A12)."""

    @staticmethod
    def forward(ctx: Any, z: torch.Tensor, weight: torch.Tensor, leak: float) -> torch.Tensor:   # type: ignore[override]
        ctx.leak = float(leak)
        ctx.save_for_backward(weight)
        return torch.zeros_like(z)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> Tuple[torch.Tensor, None, None]:   # type: ignore[override]
        (weight,) = ctx.saved_tensors
        return ctx.leak * weight * grad.clamp(max=0.0), None, None


def region_bounds() -> list[tuple[int, int]]:
    """The [lo, hi) country-id range of each region: the engine numbers countries region by region
    (Europe 0-20, Middle East 21-30, Asia 31-45, Africa 46-63, Central America 64-73, South America
    74-83), so a region is a slice. Raises if that ever stops being true."""
    regs = [str(ts.MapData.get_country_info(i)["region"]) for i in range(84)]
    bounds, start = [], 0
    for i in range(1, 85):
        if i == 84 or regs[i] != regs[start]:
            bounds.append((start, i))
            start = i
    if len({regs[lo] for lo, _ in bounds}) != len(bounds):
        raise RuntimeError("country ids are no longer contiguous by region; RegionAttention slices them")
    return bounds


class RegionAttention(nn.Module):
    """Cell A (owner, 2026-10-16): the per-country head's inputs compared within their region before the
    head reads them. Each country's input is joined with the mean of its map neighbours' (access across
    region borders, one GEMM), then attends to the countries of its own region -- six slices of at most
    21 -- and the result is added residually. The output projection starts at zero, so a network grown
    with it plays as the one without it."""

    def __init__(self, in_dim: int, dim: int, heads: int) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"region attention width {dim} is not a multiple of its {heads} heads")
        self.dim, self.heads = int(dim), int(heads)
        self.bounds = region_bounds()
        self.norm = nn.LayerNorm(2 * in_dim)
        self.qkv = nn.Linear(2 * in_dim, 3 * dim)
        self.out = nn.Linear(dim, in_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        nb = torch.zeros(84, 84)
        for i in range(84):
            js = [int(j) for j in ts.MapData.get_country_info(i)["neighbors"] if 0 <= int(j) < 84]
            for j in js:
                nb[i, j] = 1.0 / len(js)
        # The map the layer was built with, and its head count, travel with the weights.
        self.register_buffer("neighbour_mean", nb)
        self.register_buffer("n_heads", torch.tensor(int(heads)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        nb_m = cast(torch.Tensor, self.neighbour_mean)
        nb = (nb_m @ x.transpose(0, 1).reshape(n, b * d)).view(n, b, d).transpose(0, 1)
        qkv = self.qkv(self.norm(torch.cat([x, nb], dim=-1)))             # (B, 84, 3 dim)
        dh = self.dim // self.heads
        outs = []
        for lo, hi in self.bounds:
            s = hi - lo
            blk = qkv[:, lo:hi].reshape(b, s, 3, self.heads, dh).permute(2, 0, 3, 1, 4)   # (3, B, H, s, dh)
            att = torch.softmax(blk[0] @ blk[1].transpose(-1, -2) * dh ** -0.5, dim=-1)
            outs.append((att @ blk[2]).transpose(1, 2).reshape(b, s, self.dim))
        return x + self.out(torch.cat(outs, dim=1))


#: P64: the value heads' temperature inputs, (1 - own temperature, 1 - the opponent's), given as this many columns after
#: the observation.
VALUE_TEMP_INPUTS = 2
#: The state-dict prefixes of those inputs (the network's, and --ladder-side-nets' USSR network's): what a resume grows.
VALUE_TEMP_PREFIXES: tuple[str, ...] = ("value_temp.", f"{SIDE_NET_COPY}.value_temp.")


class ValueTempInputs(nn.Module):
    """P64's temperature inputs to the win and VP heads: each head's first layer reads them through its own (width, 2)
    weights, zero at the start (no random numbers drawn); `play` is the inputs at which the network reads a row given
    without them, (1 - the US's, 1 - the USSR's) play temperature -- the run's sharp pair (`set_value_temp_play`)."""

    play: torch.Tensor

    def __init__(self, width: int) -> None:
        super().__init__()
        self.win = nn.Parameter(torch.zeros(int(width), VALUE_TEMP_INPUTS))
        self.vp = nn.Parameter(torch.zeros(int(width), VALUE_TEMP_INPUTS))
        self.register_buffer("play", torch.zeros(VALUE_TEMP_INPUTS))


def has_value_temp_inputs(net: Any) -> bool:
    """Whether `net` is a LadderNet whose value heads read P64's temperature inputs."""
    return isinstance(net, LadderNet) and net.value_temp is not None


def value_input_width(net: Any) -> int:
    """The columns a caller adds after the observation to give `net` its value inputs: 2 with P64's, else 0."""
    return VALUE_TEMP_INPUTS if has_value_temp_inputs(net) else 0


def with_value_inputs(obs: torch.Tensor, vin: torch.Tensor) -> torch.Tensor:
    """`obs` (B, W) with each row's value inputs `vin` (B, 2) as two columns after it: what a network with P64's
    temperature inputs reads them from. Not an observation: the network strips them before its trunk."""
    return torch.cat([obs, vin.to(device=obs.device, dtype=obs.dtype)], dim=1)


def temperature_value_inputs(t_own: torch.Tensor, t_opp: torch.Tensor) -> torch.Tensor:
    """(B, 2): P64's value inputs (1 - own temperature, 1 - the opponent's) from each row's two temperatures."""
    return torch.stack([1.0 - t_own, 1.0 - t_opp], dim=1).float()


def value_temp_play(net: Any) -> tuple[float, float]:
    """The (US, USSR) temperatures a network with P64's inputs reads a row without them at -- its play pair."""
    if not has_value_temp_inputs(net):
        raise ValueError("this network has no temperature inputs")
    play = cast(LadderNet, net).value_temp.play.detach().cpu()           # type: ignore[union-attr]
    return 1.0 - float(play[0]), 1.0 - float(play[1])


@torch.no_grad()
def set_value_temp_play(net: Any, t_us: float, t_ussr: float) -> None:
    """Record (t_us, t_ussr) as the pair `net` reads a row given without inputs at, in the network and in a
    --ladder-side-nets network's USSR copy alike."""
    if not has_value_temp_inputs(net):
        raise ValueError("this network has no temperature inputs")
    for m in net.modules():
        if isinstance(m, ValueTempInputs):
            m.play.copy_(torch.tensor([1.0 - float(t_us), 1.0 - float(t_ussr)], dtype=m.play.dtype))


def play_value_inputs(net: Any, obs: torch.Tensor) -> torch.Tensor:
    """(B, 2): each row's value inputs at `net`'s recorded play pair, from its side (I_AM_US): a US row (1 - t_US,
    1 - t_USSR), a USSR row the two swapped."""
    vt = cast(LadderNet, net).value_temp
    if vt is None:
        raise ValueError("this network has no temperature inputs")
    us = cast(LadderNet, net).is_us(obs).unsqueeze(1)
    p = vt.play.to(obs.dtype)
    return torch.where(us, p.unsqueeze(0), p.flip(0).unsqueeze(0))


def play_obs(net: Any, obs: torch.Tensor) -> torch.Tensor:
    """`obs` as a searcher or an agent gives it to `net` at play (P64): with the value inputs of the network's recorded
    play pair -- the run's sharp pair -- appended explicitly where it reads them, else unchanged."""
    if not has_value_temp_inputs(net) or obs.shape[-1] != cast(LadderNet, net).TOTAL_OBS_SIZE:
        return obs
    return with_value_inputs(obs, play_value_inputs(net, obs))


class LadderNet(ColdWarNetV2):
    """A P21 rung. All structural axes are explicit; see the module docstring."""

    # The M2 family may switch either head off (`head_entities`) or remove the trunk context
    # (`head_context`), so these are optional here where the base class always builds them.
    pe_trunk: nn.Linear | None          # type: ignore[assignment]
    pe_country: nn.Sequential | None    # type: ignore[assignment]
    #: P59: where the LAST_PLAY block starts in the engine's observation (set only for a network that reads it).
    LAST_PLAY_OFFSET: int
    pe_card: nn.Sequential | None       # type: ignore[assignment]

    def __init__(self, *,
                 input_mode: str,
                 aggregation: str,
                 entity_dim: int,
                 card_self_attention: bool,
                 cross_attention: bool,
                 per_entity_heads: int,
                 head_context: bool,
                 head_static: bool,
                 head_entities: str,
                 identity_dim: int,
                 card_lookup: bool,
                 card_lookup_heads: int,
                 card_lookup_dim: int,
                 card_lookup_identity_dim: int,
                 drop_static: bool,
                 hidden_dim: int,
                 num_res_blocks: int,
                 entity_proj_dim: int,
                 num_attn_heads: int,
                 categorical_value: bool,
                 head_center: bool = False,
                 aux_heads: bool = False,
                 card_aux: bool = False,
                 opp_legal_aux: bool = False,
                 prior_gain: bool = False,
                 branch_head: bool = False,
                 play_mode_head: bool = False,
                 obs_features: int = 0,
                 logit_cap: float = 0.0,
                 res_dropout: float = 0.05,
                 trunk_norm: bool = False,
                 res_post_norm: bool = False,
                 sphere_blocks: int = 0,
                 sphere_expansion: int = 4,
                 sphere_out_scale: float = 1.0,
                 sphere_carry_norm: bool = False,
                 head_norm: bool = False,
                 logit_cap_grad: str = "tanh",
                 logit_cap_leak: float = 0.0,
                 logit_cap_leak_up: float = 0.0,
                 token_layers: int = 0,
                 token_dim: int = 0,
                 token_main: bool = False,
                 token_heads: int = 4,
                 token_mlp_mult: int = 2,
                 token_card_memory: int = 0,
                 token_registers: int = 0,
                 token_readout: str = "mean",
                 macro_influence: bool = False,
                 region_attn_dim: int = 0,
                 region_attn_heads: int = 4,
                 side_heads: bool = False,
                 side_nets: bool = False,
                 opp_card_aux: bool = False,
                 opp_hand_aux: bool = False,
                 value_temp_inputs: bool = False,
                 level1: Dict[str, int] | None = None,
                 record_layers: int = 0,
                 record_dim: int = 0,
                 record_heads: int = 4,
                 record_queries: int = 0,
                 record_country_read: bool = False,
                 summary_tokens: int = 0,
                 summary_reads: int = 1,
                 summary_rounds: int = 0,
                 record_scatter_dim: int = 0,
                 record_scatter_proj: int = 64,
                 record_gru_dim: int = 0,
                 record_gru_scatter: bool = False,
                 **kwargs: Any) -> None:
        if input_mode not in INPUT_MODES:
            raise ValueError(f"input_mode must be one of {INPUT_MODES}; got {input_mode!r}")
        if aggregation not in AGGREGATIONS:
            raise ValueError(f"aggregation must be one of {AGGREGATIONS}; got {aggregation!r}")
        if head_entities not in HEAD_ENTITIES:
            raise ValueError(f"head_entities must be one of {HEAD_ENTITIES}; "
                             f"got {head_entities!r}")
        if not per_entity_heads and (not head_context or not head_static
                                     or head_entities != "both"):
            raise ValueError(
                "head_context / head_static / head_entities only mean anything with "
                "--per-entity-heads > 0. Refused rather than silently ignored.")

        if token_layers and input_mode != "grouped":
            raise ValueError("token_layers is a parallel path beside the grouped projections; "
                             "it needs input_mode='grouped'.")
        if token_layers and token_dim <= 0:
            raise ValueError(f"token_layers={token_layers} needs a positive token_dim")
        if token_main and not (token_layers and per_entity_heads):
            raise ValueError("token_main makes the token path the network's main path: it needs token_layers and "
                             "the per-entity heads that read the tokens")
        if token_card_memory and not token_main:
            raise ValueError("token_card_memory is a layout of the main token path; it needs token_main")
        # P65: the turn record's readers (ai/models/record_encoder.py). The modest form (--ladder-record-layers) is an
        # encoder over the entries beside the grouped trunk, read into the trunk by learned queries and into each
        # country's head by cross-attention, every read-in through a zero-initialised Linear ADDED to an existing
        # pre-activation -- so a trained network grown into it computes exactly what it did (ai/models/grow.py
        # grow_record_state_dict). The bounded form (--ladder-summary-tokens) is the main path: learned summary tokens
        # read every input (countries, cards, the globals, the record's entries), attend among themselves, and are read
        # by the trunk (flattened, no pooling) and by each country's and card's head.
        # Two readers without attention (P65 G1, the cost line): the ENTITY SCATTER (--ladder-record-scatter-dim):
        # each entry's embedding through a small MLP, summed into the row of the country it points at, of the cards it
        # names or resolves and a global row, the three blocks entering as further grouped projections; and the
        # RECURRENT reader (--ladder-record-gru-dim): a single-layer GRU over the entries in order, its final state read
        # into the trunk (and, --ladder-record-gru-scatter, every step's state summed into its country for that head).
        # Both read in through zero Linears added to existing pre-activations, as the modest form.
        has_record = bool(int(obs_features) & TURN_RECORD_BIT)
        readers = [k for k, on in (("record_layers", record_layers), ("summary_tokens", summary_tokens),
                                   ("record_scatter_dim", record_scatter_dim), ("record_gru_dim", record_gru_dim)) if on]
        if len(readers) > 1:
            raise ValueError(f"one record reader at a time, not {readers}")
        if readers and not has_record:
            raise ValueError("the record readers read the TURN_RECORD block: give the turn_record observation feature")
        if has_record and not readers:
            raise ValueError("the TURN_RECORD block holds identities a network must embed: it is read only by a record "
                             "reader (--ladder-record-layers, --ladder-summary-tokens, --ladder-record-scatter-dim, "
                             "--ladder-record-gru-dim); refused rather than read as numbers")
        if level1 is not None and readers:
            raise ValueError("level 1 (P67) and the record readers (P65) each add to the trunk's and the countries' heads' "
                             "pre-activations through the same place; a network has one or the other")
        if (record_layers or summary_tokens) and record_dim <= 0:
            raise ValueError("the record readers need a positive --ladder-record-dim")
        if record_gru_scatter and not record_gru_dim:
            raise ValueError("--ladder-record-gru-scatter scatters the GRU's states: give --ladder-record-gru-dim")
        if readers:
            if input_mode != "grouped" or token_layers or token_main or side_heads:
                raise ValueError("the record readers are built on the grouped input without token layers or "
                                 "--ladder-side-heads (use --ladder-side-nets)")
        if summary_tokens and (entity_proj_dim or not per_entity_heads or record_queries or record_country_read):
            raise ValueError("the summary path is the main path: --ladder-entity-proj-dim 0, per-entity heads on, and no "
                             "modest-form read-ins (--ladder-record-queries / --ladder-record-country-read)")
        if record_layers and not summary_tokens and not (record_queries or record_country_read):
            raise ValueError("a record encoder nothing reads: give --ladder-record-queries and/or "
                             "--ladder-record-country-read")
        if token_card_memory < 0:
            raise ValueError(f"token_card_memory is a count of hand slots, got {token_card_memory}")
        if token_registers < 0:
            raise ValueError(f"token_registers is a count of register tokens, got {token_registers}")
        if token_registers and not token_main:
            raise ValueError("token_registers are tokens of the main token path; they need token_main")
        if token_readout not in TOKEN_READOUTS:
            raise ValueError(f"token_readout must be one of {TOKEN_READOUTS}; got {token_readout!r}")
        if token_readout == "registers" and not token_registers:
            raise ValueError("token_readout='registers' reads the register tokens; it needs token_registers > 0")
        if token_main and entity_proj_dim:
            raise ValueError("token_main drops the grouped projections; --ladder-entity-proj-dim must be 0, not "
                             f"{entity_proj_dim}: refused rather than silently ignored")
        tokenless = input_mode in ("flat", "grouped")
        # `grouped` keeps every entity's RAW slots at a fixed offset, so a per-entity head can
        # read country i's own features and reach country i's logit with no learned token space
        # in between -- `pe_country` already takes the raw slots alongside the token. That is the
        # lookup mechanism on its own, uncontaminated by the lossy 26->d compression that a
        # shared encoder imposes.
        raw_tokens = (input_mode == "grouped") and bool(per_entity_heads)
        if tokenless:
            # Refused rather than ignored. A model built with heads it cannot feed would train
            # happily and silently be a different architecture from the one that was asked for.
            if per_entity_heads and input_mode == "flat":
                raise ValueError(
                    "input_mode='flat' never reshapes the observation into entities, so "
                    "per-entity heads have nothing to read. Use 'grouped' for raw-feature "
                    "per-entity heads.")
            if card_self_attention or cross_attention:
                raise ValueError(
                    f"input_mode={input_mode!r} forms no attention tokens. Cross-attention "
                    f"between 14-wide card rows and 26-wide country rows needs kdim/vdim "
                    f"plumbing and a head count dividing 14; that is a separate rung.")
            if identity_dim and not raw_tokens:
                raise ValueError(
                    f"input_mode={input_mode!r} reads each entity at a fixed offset, so position "
                    f"already identifies it for the trunk. An identity embedding is only useful "
                    f"where a function is SHARED across entities -- add --per-entity-heads and "
                    f"it will be given to that head.")
        else:
            # P21: static per-entity slots are what a *shared* encoder uses to tell its tokens
            # apart. Dropping them is only correct where the reader is positional.
            if drop_static:
                raise ValueError(
                    "drop_static is for positional readers (flat/grouped), where a constant "
                    "input is exactly a bias. With a shared per-entity encoder the static slots "
                    "are how it knows what kind of entity it is looking at.")

        self.res_dropout = float(res_dropout)
        if res_post_norm and num_res_blocks == 0:
            raise ValueError("res_post_norm normalises each residual block's output; there are none")
        self.res_post_norm = bool(res_post_norm)
        super().__init__(hidden_dim=hidden_dim, num_res_blocks=num_res_blocks, res_dropout=float(res_dropout),
                         res_post_norm=bool(res_post_norm),
                         num_attn_heads=num_attn_heads, categorical_value=categorical_value,
                         # Built for a raw-token head too: there the identity vector is the
                         # head's only way to tell two same-typed entities apart.
                         identity_dim=(identity_dim if (not tokenless or raw_tokens) else 0),
                         per_entity_heads=0,          # rebuilt below at the right token width
                         graph_layers=0,              # P21 runs without graph convolution
                         self_transform=False,
                         attn_readout=0,
                         # The view spec (owner, 2026-10-01): optional observation blocks are
                         # appended right after the 100 globals, so they widen the global slice
                         # that `global_proj` reads and nothing else moves.
                         global_features=ColdWarNetV2.GLOBAL_SIZE + _obs_global_extra(obs_features),
                         **kwargs)
        # P59: LAST_PLAY's per-country floats are not in the global group but in the observation, which keeps the
        # engine's layout: the width a caller hands in is the engine's. Each country's row is 28 slots wide for every
        # reader of the rows (`row_features`), the base's 26 then the opponent's change and the decider's.
        self.last_play = bool(int(obs_features) & LAST_PLAY_BIT)
        self.row_features = self.board_features + (LAST_PLAY_COUNTRY if self.last_play else 0)
        if self.last_play:
            if input_mode != "grouped":
                raise ValueError("the last_play block joins each country's row in the grouped input; the "
                                 f"{input_mode!r} input mode reads no rows it could join (refused rather than read "
                                 "as something else)")
            self.TOTAL_OBS_SIZE += 84 * LAST_PLAY_COUNTRY
            self.HIST_OFFSET += 84 * LAST_PLAY_COUNTRY
            #: Where the block starts in the engine's observation: after the 100 globals and any OPS_BUDGET block.
            self.LAST_PLAY_OFFSET = (self.GLOBAL_OFFSET + ColdWarNetV2.GLOBAL_SIZE
                                     + _obs_global_extra(int(obs_features) & ~LAST_PLAY_BIT))
        # P65: the TURN_RECORD block is the engine's last, after every other appended block.
        self.RECORD_OFFSET = self.TOTAL_OBS_SIZE
        if has_record:
            self.TOTAL_OBS_SIZE += RECORD_WIDTH

        self.input_mode = str(input_mode)
        self.aggregation = str(aggregation)
        # Canonical: the token width is meaningless without tokens, so a tokenless
        # rung records 0. That makes `ladder_config()` exactly recoverable from the
        # weights, which is what `ladder_config_from_state_dict` relies on.
        self.entity_dim = 0 if tokenless else int(entity_dim)
        self.card_self_attention = bool(card_self_attention)
        self.cross_attention = bool(cross_attention)
        # Canonical False on the summary path, which reads no grouped projection the flag could shape: so the
        # configuration is recovered from the weights exactly.
        self.drop_static = bool(drop_static) and not summary_tokens
        self.raw_tokens = bool(raw_tokens)
        self.head_context = bool(head_context)
        self.head_static = bool(head_static)
        self.head_entities = str(head_entities)
        self.entity_proj_dim = int(entity_proj_dim)
        self.ladder_num_attn_heads = int(num_attn_heads)
        # The head count is not recoverable from an attention layer's weights (audit M-3.3: the reload assumed 4). A
        # buffer only off that default, so every earlier checkpoint loads unchanged and the count travels with the rest.
        if self.ladder_num_attn_heads != DEFAULT_NUM_ATTN_HEADS:
            self.register_buffer("num_attn_heads_buf", torch.tensor(self.ladder_num_attn_heads, dtype=torch.int64))
        self.ladder_per_entity_heads = int(per_entity_heads)
        # Kept explicitly rather than read back off `fusion_in`, so the config
        # record cannot drift from what was asked for.
        self.ladder_hidden_dim = int(hidden_dim)

        # Everything v2 builds that this configuration does not use is *replaced*, not bypassed:
        # a registered-but-unused module puts never-updated parameters into the checkpoint and
        # into any count of how big the network is, which is the number the ladder exists to keep
        # honest.
        for name in ("gconv1", "gconv2", "board_fc", "board_proj", "card_fc", "card_proj",
                     "cross_attn", "cross_attn_ln", "cross_card_proj", "hist_conv",
                     "ro_query", "ro_country_kv", "ro_card_kv", "ro_out"):
            if hasattr(self, name):
                setattr(self, name, None)
        # P41 J5: the token transformer is the main path, so the global block reaches the trunk through its token.
        self.token_main = bool(token_main)
        self.token_heads = int(token_heads)
        self.token_mlp_mult = int(token_mlp_mult)
        #: The asymmetric layout (owner, 2026-11-04): this many hand slots as active card tokens, the 110 cards as a
        #: read-only memory. 0 = every card a token (the 195-token layout).
        self.token_card_memory = int(token_card_memory)
        #: P66: register tokens after the global one (learned vectors, the same for every row); 0 = none, J5's layout.
        self.token_registers = int(token_registers)
        #: P66: what the trunk reads off the token path -- "mean" (J5's: the global token and the mean of the countries'
        #: and of the cards' tokens) or "registers" (the global token and the R registers, concatenated, no mean).
        self.token_readout = str(token_readout)
        self.tok_registers: nn.Parameter | None = None
        #: The token path's arithmetic (--ladder-token-precision; a trainer setting, not configuration): "auto" is bf16
        #: autocast on the GPU and float32 elsewhere (every run so far), "bf16" autocast on any device, "fp32" none.
        self.token_precision = "auto"
        #: P42: the network decides in the macro view -- its policy covers the 84 until-control slots too.
        self.macro_influence = bool(macro_influence)
        self.pe_macro: nn.Sequential | None = None
        self.tok_empty_slot: nn.Parameter | None = None
        self.record_scatter_dim = int(record_scatter_dim)
        self.record_scatter_proj = int(record_scatter_proj) if record_scatter_dim else 0
        self.record_gru_dim = int(record_gru_dim)
        self.record_layers = int(record_layers)
        self.record_dim = int(record_dim) if (record_layers or summary_tokens) else 0
        self.record_heads = int(record_heads)
        self.summary_tokens = int(summary_tokens)
        self.summary_reads = int(summary_reads) if self.summary_tokens else 0
        self.summary_rounds = int(summary_rounds) if self.summary_tokens else 0
        if self.token_main or self.summary_tokens:
            setattr(self, "global_proj", None)

        d = int(entity_dim)
        p = self.entity_proj_dim
        # The trunk reads raw slots in tokenless modes; identity, when present, goes to the
        # head alone. In `entity` mode it is concatenated before the shared encoder as usual.
        board_in = self.row_features + (0 if tokenless else self.identity_dim)
        card_in = self.card_features + (0 if tokenless else self.identity_dim)

        if self.input_mode == "flat":
            keep = ~static_input_mask(self.board_features, self.card_features,
                                      self.TOTAL_OBS_SIZE) if self.drop_static \
                else torch.ones(self.TOTAL_OBS_SIZE, dtype=torch.bool)
            self.register_buffer("keep_idx", torch.nonzero(keep).squeeze(-1), persistent=False)
            self.lad_in = _mlp(int(keep.sum()), p)
            fused_width = p

        elif self.input_mode == "grouped":
            # Over the rows as `_split_input` hands them over: 84 x row_features, then the cards.
            rows = 84 * self.row_features
            if self.drop_static:
                keep = ~static_input_mask(self.row_features, self.card_features, rows + self.CARD_SIZE)
            else:
                keep = torch.ones(rows + self.CARD_SIZE, dtype=torch.bool)
            b_keep = torch.nonzero(keep[:rows]).squeeze(-1)
            c_keep = torch.nonzero(keep[rows:rows + self.CARD_SIZE]).squeeze(-1)
            self.register_buffer("board_keep_idx", b_keep, persistent=False)
            self.register_buffer("card_keep_idx", c_keep, persistent=False)
            if self.token_main or self.summary_tokens:
                fused_width = 0
            else:
                self.lad_board = _mlp(int(b_keep.numel()), p)
                self.lad_card = _mlp(int(c_keep.numel()), p)
                fused_width = 2 * p + 128

        else:  # entity
            self.lad_board_enc = nn.Sequential(nn.Linear(board_in, d), nn.GELU())
            self.lad_card_enc = nn.Sequential(nn.Linear(card_in, d), nn.GELU())
            if self.card_self_attention:
                self.lad_self_attn = nn.MultiheadAttention(
                    embed_dim=d, num_heads=num_attn_heads, batch_first=True)
                self.lad_self_ln = nn.LayerNorm(d)
            if self.cross_attention:
                self.lad_cross_attn = nn.MultiheadAttention(
                    embed_dim=d, num_heads=num_attn_heads, batch_first=True)
                self.lad_cross_ln = nn.LayerNorm(d)
            board_agg = 84 * d if self.aggregation == "flatten" else 2 * d
            card_agg = 110 * d if self.aggregation == "flatten" else 2 * d
            self.lad_board = _mlp(board_agg, p)
            self.lad_card = _mlp(card_agg, p)
            if self.cross_attention:
                self.lad_cross = _mlp(card_agg, p)
            fused_width = (3 if self.cross_attention else 2) * p + 128

        # P22: identity-keyed card lookup. A parallel path over the RAW card rows -- the trunk's
        # own card projection is untouched, so this adds a mechanism rather than replacing one.
        self.card_lookup = bool(card_lookup)
        self.card_lookup_heads = int(card_lookup_heads)
        self.card_lookup_dim = int(card_lookup_dim)
        self.card_lookup_identity_dim = int(card_lookup_identity_dim)
        self.cl_identity: nn.Parameter | None = None
        self.cl_key: nn.Linear | None = None
        self.cl_value: nn.Linear | None = None
        self.cl_query: nn.Linear | None = None
        self.cl_out: nn.Linear | None = None
        if self.card_lookup:
            if self.card_lookup_heads <= 0 or self.card_lookup_dim <= 0:
                raise ValueError(
                    f"card_lookup needs positive heads and dim, got "
                    f"{self.card_lookup_heads} and {self.card_lookup_dim}.")
            hk = self.card_lookup_heads * self.card_lookup_dim
            # heads x dim is recoverable from the weights, its factorisation is not (audit M-3.3: the reload pinned dim
            # at 32). A buffer only off that convention, so every earlier checkpoint loads unchanged.
            if self.card_lookup_dim != conventional_card_lookup_dim(hk):
                self.register_buffer("cl_heads_buf", torch.tensor(self.card_lookup_heads, dtype=torch.int64))
            if self.card_lookup_identity_dim:
                # Identity is what makes a card addressable. Without it, Europe Scoring and Asia
                # Scoring are identical on every property -- same ops, same era, both scoring --
                # so a query retrieves an average over the cards it needed to tell apart. The
                # identity-free variant is kept reachable because it is the ablation that
                # attributes the gain, not because it is expected to work.
                # Scaled to UNIT expected norm, not the usual small embedding init. The keys
                # concatenate identity with the raw row, whose slots are 0/1 with a norm around
                # 1.5, so an identity at 0.02 is ~50x smaller and simply invisible beside them:
                # at that scale a query built from card 12's own identity ranked it 107th of 110.
                # At 1/sqrt(d) it ranks 1st. Training could in principle grow the embedding, but
                # starting a mechanism in a regime where it cannot be used is not a fair test of
                # it.
                self.cl_identity = nn.Parameter(
                    torch.randn(110, self.card_lookup_identity_dim)
                    / (self.card_lookup_identity_dim ** 0.5))
            # Keys carry the FULL row, location included, not just the properties. With location
            # only in the values the query can ask "where is card X" but cannot select BY
            # location, so "do I hold cards like Y" is inexpressible -- the query has nothing to
            # match a location against. Both query types need it, so it appears in keys and
            # values alike.
            self.cl_key = nn.Linear(self.card_lookup_identity_dim + self.card_features, hk)
            self.cl_value = nn.Linear(self.card_features, hk)
            # Queried from the PRE-fusion vector, not the trunk: the output is concatenated into
            # fusion_in's input, so querying the trunk would be circular.
            self.cl_query = nn.Linear(fused_width, hk)
            self.cl_out = nn.Linear(hk, hk)
            fused_width += hk

        # P30 C1: card and country tokens with attention, beside the grouped projections. Every
        # country row and card row becomes a token (a projection of its full row plus a learned
        # identity), the globals one more; `token_layers` pre-norm transformer layers let any
        # token read any other -- the card x board interactions the grouped trunk represents only
        # partly (research/log/P30_card_board_targets.md: 0.80 against 0.90 with attention). The
        # global token's output joins the fusion input, and each per-entity head reads its own
        # contextualised token. Canonical 0/0 when off, so the config is recovered from weights.
        self.token_layers = int(token_layers)
        #: Rows per pass of the token path when a batch is larger (--ladder-token-chunk), each pass
        #: checkpointed under autograd, so its activations are recomputed in the backward instead of
        #: held. The path is per-sample, so the function is unchanged; 0 = one pass. Set by the
        #: trainer, not part of the configuration.
        self.token_chunk = 0
        #: Rows per pass of the record readers when a batch is larger (P65 G1: an attention reader at the update's
        #: 32,768 rows x 128 entries), each pass checkpointed under autograd -- its activations recomputed in the
        #: backward instead of held -- as `token_chunk` does for the token path. The readers are per-row, so the function
        #: is unchanged; 0 = one pass. Set by whoever runs the network (`set_record_chunk`), not configuration.
        self.record_chunk = 0
        self.token_dim = int(token_dim) if self.token_layers else 0
        if self.token_layers:
            t = self.token_dim
            self.tok_country_in = nn.Linear(self.row_features, t)
            self.tok_card_in = nn.Linear(self.card_features, t)
            self.tok_global_in = nn.Linear(self.GLOBAL_SIZE, t)
            self.tok_country_id = nn.Parameter(torch.randn(84, t) * 0.02)
            self.tok_card_id = nn.Parameter(torch.randn(110, t) * 0.02)
            if self.token_main:
                if self.token_registers:
                    # Drawn only when asked for, so a network without registers initialises exactly as before. Random,
                    # not equal: identical registers get identical updates and would stay one register.
                    self.tok_registers = nn.Parameter(torch.randn(self.token_registers, t) * 0.02)
                self.tok_main = TokenTransformer(t, self.token_layers, self.token_heads, self.token_mlp_mult,
                                                 memory=self.token_card_memory > 0, registers=self.token_registers)
                if self.token_card_memory:
                    # An unused hand slot: the "empty" status, learned. The count is in the weights for config recovery.
                    self.tok_empty_slot = nn.Parameter(torch.randn(t) * 0.02)
                    self.register_buffer("tok_mem_slots_buf",
                                         torch.tensor(self.token_card_memory, dtype=torch.int64))
                if self.token_readout == "registers":
                    # The trunk reads the global token and every register, concatenated (P66). A buffer, so the read-out
                    # is recovered from the weights even where the widths coincide (R = 2: 3t either way).
                    self.register_buffer("tok_register_readout", torch.ones((), dtype=torch.int64))
                    fused_width = (1 + self.token_registers) * t
                else:
                    # The trunk reads the global token's output and the mean of each entity type's.
                    fused_width = 3 * t
            else:
                layer = nn.TransformerEncoderLayer(t, TOKEN_HEADS, 2 * t, dropout=0.0,
                                                   batch_first=True, norm_first=True)
                self.tok_enc = nn.TransformerEncoder(layer, self.token_layers,
                                                     enable_nested_tensor=False)
                self.tok_norm = nn.LayerNorm(t)
                fused_width += t

        self.record_enc: RecordEncoder | None = None
        self.rec_queries: nn.Parameter | None = None
        self.rec_trunk_read: CrossRead | None = None
        self.rec_trunk_out: nn.Linear | None = None
        if self.record_dim:
            r = self.record_dim
            self.record_enc = RecordEncoder(r, self.record_layers, self.record_heads)
        if self.summary_tokens:
            r = self.record_dim
            self.sum_country_in = nn.Linear(self.row_features, r)
            self.sum_card_in = nn.Linear(self.card_features, r)
            self.sum_global_in = nn.Linear(self.GLOBAL_SIZE, r)
            self.sum_tokens = nn.Parameter(torch.randn(self.summary_tokens, r) * 0.02)
            self.sum_reads = nn.ModuleList(CrossRead(r, self.record_heads) for _ in range(self.summary_reads))
            self.sum_blocks = nn.ModuleList(Block(r, self.record_heads) for _ in range(self.summary_rounds))
            self.sum_norm = RMSNorm(r)
            self.sum_country_read = CrossRead(r, self.record_heads)
            self.sum_card_read = CrossRead(r, self.record_heads)
            # The trunk reads every summary token in its place (flattened): nothing is averaged.
            fused_width = self.summary_tokens * r
        self.fusion_in = nn.Sequential(
            nn.Linear(fused_width, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        if self.record_layers and record_queries:
            r = self.record_dim
            self.rec_queries = nn.Parameter(torch.randn(int(record_queries), r) * 0.02)
            self.rec_trunk_read = CrossRead(r, self.record_heads)
            # Added to the fusion layer's pre-activation; zero, so the network without the record is unchanged.
            self.rec_trunk_out = _zero_linear(int(record_queries) * r, hidden_dim)
        self.rec_scatter: RecordScatter | None = None
        self.rec_gru: RecordGRU | None = None
        if self.record_scatter_dim:
            sd_, sp = self.record_scatter_dim, self.record_scatter_proj
            self.rec_scatter = RecordScatter(sd_)
            # The three summed blocks as further grouped projections; their concatenation enters the fusion's
            # pre-activation through a zero Linear.
            self.rec_scatter_country = _mlp(84 * sd_, sp)
            self.rec_scatter_card = _mlp(110 * sd_, sp)
            self.rec_scatter_global = _mlp(sd_, sp)
            self.rec_scatter_out = _zero_linear(3 * sp, hidden_dim)
        if self.record_gru_dim:
            self.rec_gru = RecordGRU(self.record_gru_dim)
            self.rec_gru_out = _zero_linear(self.record_gru_dim, hidden_dim)

        # Per-entity heads at *this* token width. v2 hard-codes 64, which would silently build
        # the wrong shape for any other entity_dim.
        self.per_entity_heads = int(per_entity_heads)
        if self.per_entity_heads:
            k = self.per_entity_heads
            # `ctx` is the ONLY path from the trunk into the correction. Without it the head is a
            # pure per-entity map and the whole mechanism is embarrassingly parallel (arm M2a).
            ctx_w = k if self.head_context else 0
            self.pe_trunk = nn.Linear(hidden_dim, k) if self.head_context else None
            # With raw tokens the raw slots arrive in the `raw` slot, so the token slot carries
            # the identity vector instead -- width 0 when there is no identity.
            tok_w = ((self.identity_dim + self.token_dim + (self.record_dim if self.summary_tokens else 0))
                     if self.raw_tokens else d)
            # Dropping the constant slots leaves the dynamic ones, which is where the mechanism's
            # content has to be: constants alone would be a fixed per-TYPE bias (arm M2b).
            b_raw = board_in - (0 if self.head_static else len(STATIC_BOARD_SLOTS))
            c_raw = card_in - (0 if self.head_static else len(STATIC_CARD_SLOTS))
            self.pe_country = (nn.Sequential(nn.Linear(tok_w + b_raw + ctx_w, k), nn.GELU(),
                                             nn.Linear(k, 1))
                               if self.head_entities in ("both", "country") else None)
            self._country_head_in = tok_w + b_raw          # each country's input (context excluded)
            self.pe_card = (nn.Sequential(nn.Linear(tok_w + c_raw + ctx_w, k), nn.GELU(),
                                          nn.Linear(k, 1))
                            if self.head_entities in ("both", "card") else None)
            if self.macro_influence and self.pe_country is not None:
                # The until-control slot of each country, read from that country's own input and the trunk
                # context, like its one-point slot: "take it" and "one point" are separate judgements.
                self.pe_macro = nn.Sequential(nn.Linear(tok_w + b_raw + ctx_w, k), nn.GELU(), nn.Linear(k, 1))
            for head in (self.pe_country, self.pe_card, self.pe_macro):
                if head is None:
                    continue
                out = head[-1]
                assert isinstance(out, nn.Linear)
                nn.init.zeros_(out.weight)
                nn.init.zeros_(out.bias)
        if self.macro_influence:
            last = self.policy_head[-1]
            assert isinstance(last, nn.Linear)
            self.policy_head[-1] = nn.Linear(last.in_features, ActionEncoder.FLAT_ACTION_SIZE)
        # --ladder-head-center: the per-entity heads' hidden features are centred across entities
        # before the final projection, so a head's output has no common component except its
        # final bias. In E4 a decision's legal set never mixes countries with non-country actions,
        # so a shift common to every country logit is invisible to the policy and gets no gradient;
        # left free it drifts without limit -- to a median ~2,300 and a tail of ~40,000 by 590M in
        # E4-57-44, all of it in pe_country's output (research/log/E4_long_runs.md) -- and at that
        # scale TF32 rounding costs nats on unlikely actions. Centring the features rather than the
        # output keeps the raw values at the size of the differences between entities, and the
        # bias, the only common term left, receives exactly zero gradient and never moves. The
        # function class is unchanged up to that invisible shift. E4.1's merged view does mix
        # countries with play modes, so the trainer refuses the combination. Recorded as a buffer,
        # so the architecture is recovered from the weights like everything else.
        if head_center and not self.per_entity_heads:
            raise ValueError("head_center centres the per-entity heads; there are none to centre.")
        self.head_center = bool(head_center)
        if self.head_center:
            self.register_buffer("pe_center", torch.ones(()))

        # P65: each country's head reads the record -- a query from the country's own row and its identity (the record
        # encoder's table, shared with the entries' country field) attends over the entries; the result enters the
        # head's first layer through a zero-initialised Linear added to its pre-activation.
        self.rec_country_q: nn.Linear | None = None
        self.rec_country_read: CrossRead | None = None
        self.rec_country_out: nn.Linear | None = None
        self.rec_scatter_head: nn.Linear | None = None
        self.rec_gru_head: nn.Linear | None = None
        if self.record_scatter_dim and self.pe_country_or_none() is not None:
            # Each country's summed entries into its own head, zero.
            self.rec_scatter_head = _zero_linear(self.record_scatter_dim, self.per_entity_heads)
        if record_gru_scatter:
            if self.pe_country_or_none() is None:
                raise ValueError("--ladder-record-gru-scatter feeds the per-country head; this network has none")
            self.rec_gru_head = _zero_linear(self.record_gru_dim, self.per_entity_heads)
        if record_country_read:
            if self.pe_country_or_none() is None:
                raise ValueError("--ladder-record-country-read feeds the per-country head; this network has none")
            r = self.record_dim
            self.rec_country_q = nn.Linear(self.row_features, r)
            self.rec_country_read = CrossRead(r, self.record_heads)
            out = nn.Linear(r, self.per_entity_heads)
            nn.init.zeros_(out.weight)
            nn.init.zeros_(out.bias)
            self.rec_country_out = out

        # P29 bet 2: auxiliary targets read off the trunk, trained from each game's end -- who
        # controls every country (mine / the opponent's / neither, in the mover's frame) and the
        # final VP margin. KataGo's ownership and score heads: the trunk learns what holding a
        # country is worth before the policy can take it. Used by the training loss only, never
        # by the policy or the value; forward() is untouched. Built only when asked for, and
        # recovered from the weights (`aux_own_head.*`) like every other optional part.
        self.aux_heads = bool(aux_heads)
        if self.aux_heads:
            self.aux_own_head = nn.Sequential(
                nn.Linear(hidden_dim, 256), nn.GELU(), nn.Linear(256, AUX_OWN_COUNTRIES * 3))
            self.aux_vp_head = nn.Sequential(
                nn.Linear(hidden_dim, 128), nn.GELU(), nn.Linear(128, 1))

        # P30: the card-event auxiliary target (--aux-card-events). For every card, what its event
        # would do on this board and what its Ops could take (ai.training.card_event_targets),
        # read off the trunk so the gradient reaches it: the trained trunks were found to carry no
        # more of this than an untrained one (research/log/P30_card_board_targets.md). Training
        # loss only; forward() is untouched. Recovered from the weights (`card_aux_head.*`).
        # The observation feature set (ts.OBS_FEATURE_* bits) this network reads, kept in the
        # weights so a checkpoint names its own view: width alone cannot tell two equal-width
        # feature sets apart. A buffer only when non-zero, so base checkpoints are unchanged.
        self.obs_feature_bits = int(obs_features)
        if self.obs_feature_bits:
            self.register_buffer("obs_features", torch.tensor(self.obs_feature_bits, dtype=torch.int64))
        # --ladder-logit-cap (owner, 2026-10-09): each legal move's deficit to the top legal move is
        # bounded to c through c * tanh(deficit / c). Uncapped, the policy saturates -- a coup under
        # the opponent's Cuban Missile Crisis led influence by 28 nats, P(coup) was 1 in float32, and
        # policy gradient, scaled by 1 - P, could not move it however the game ended
        # (research/log/E7_cuban_missile_crisis_probe.md). Centred on the top move, not the mean:
        # the mean is dragged down by the many hopeless legal moves, and centring there squashes
        # the good moves together. Monotonic, so the greedy move is unchanged. A buffer only when
        # on, so uncapped checkpoints are unchanged.
        self.logit_cap_value = float(logit_cap)
        # --ladder-trunk-norm (owner, 2026-10-23): a LayerNorm on the trunk output, after the residual
        # blocks. The blocks are pre-LN, so each adds an unnormalised increment to the stream and
        # nothing bounds the sum; the play-mode, Ops-mode and branch heads read it raw. In A22 (four
        # blocks) its RMS grew 1.3 -> 4.4 -> 28.9 at 0 / 40 / 400M (A8, whose trunk ends in the
        # fusion's LayerNorm, 0.37) and those heads' logits reached spreads of 1,000-15,000: the
        # decisions turned deterministic, stopped learning, and a flip cost a KL of thousands
        # (research/runs.md, E8-A34-R1-S44). A module only when on, so every earlier checkpoint is
        # unchanged; it initialises to the identity affine and draws no random numbers.
        if trunk_norm and num_res_blocks == 0:
            raise ValueError("trunk_norm normalises the residual blocks' output; with none the trunk "
                             "already ends in the fusion's LayerNorm")
        self.trunk_norm: nn.LayerNorm | None = nn.LayerNorm(hidden_dim) if trunk_norm else None
        # --ladder-sphere-blocks (P38 rung 2, owner 2026-10-24): SimbaV2's hyperspherical trunk after the fusion
        # (ai/models/hyperspherical.py) -- the stream on the unit sphere, renormalised at every block, and the
        # blocks' weight rows projected back to unit norm after each optimiser step (`project_weights`, which
        # nash_pg.make_optimizer hooks to every step). It replaces the residual blocks, not a patch to them.
        if sphere_blocks and (num_res_blocks or trunk_norm):
            raise ValueError("sphere_blocks replaces the residual blocks and the trunk norm; give neither")
        if sphere_carry_norm and not sphere_blocks:
            raise ValueError("sphere_carry_norm is a sphere trunk's option; give sphere_blocks")
        self.sphere: SphereTrunk | None = (SphereTrunk(hidden_dim, int(sphere_blocks), int(sphere_expansion),
                                                       float(sphere_out_scale), bool(sphere_carry_norm))
                                           if sphere_blocks else None)
        # How the gradient passes the cap. "tanh": through it -- d/dz of c*tanh(d/c) is
        # 1 - tanh^2(d/c), ~0.0013 at a 28-nat deficit, so a saturated move's raw logit learns
        # ~750x slower than its capped probability says, and moving the top logit moves every
        # saturated capped logit with it. "straight": the capped values forward, the raw logits'
        # gradient as if uncapped (straight-through) -- a sampled alternative is pushed at the
        # full softmax gradient. Forward, and so play, is identical; only training differs.
        if logit_cap_grad not in ("tanh", "straight"):
            raise ValueError(f"logit_cap_grad must be 'tanh' or 'straight', not {logit_cap_grad!r}")
        self.logit_cap_grad = str(logit_cap_grad)
        # A middle way: the tanh's own gradient plus `leak` times the raw one (out = capped +
        # leak * (z - z.detach())), so a saturated move gets ~leak of the full softmax gradient
        # while the tanh still damps sharpening. The straight-through cap removed that damping and
        # the policy sharpened fast (entropy 0.31 -> 0.22, KL per update 0.1-0.2 within 15M,
        # E7-A8-R1-S44@6400M+A10). Forward, and so play, is unchanged.
        self.logit_cap_leak = float(logit_cap_leak)
        # The leak only where it raises a logit (the incoming gradient negative). A capped policy
        # cannot push a bad move below the floor (~e^-c), so a gradient pushing saturated moves
        # DOWN never stops; leaked into the trunk it drifts the whole network -- the symmetric
        # leak did (A11: entropy 0.37 -> 0.28, KL to pi_ref 0.008 -> 0.046 in 40M). Pushes UP are
        # satisfiable -- a raised move enters the cap's band and the ordinary softmax takes over --
        # and they are the ones a trap needs: a losing coup's negative advantage raises the rest.
        self.logit_cap_leak_up = float(logit_cap_leak_up)
        if self.logit_cap_value > 0.0:
            self.register_buffer("logit_cap", torch.tensor(self.logit_cap_value, dtype=torch.float32))
        self.card_aux = bool(card_aux)
        if self.card_aux:
            self.card_aux_head = nn.Sequential(
                nn.Linear(hidden_dim, 512), nn.GELU(), nn.Linear(512, 110 * CARD_AUX_DIM))
        # P31 1d (--aux-opp-legality): per country, whether the OPPONENT may place influence there
        # and may coup there at its next decision -- after this side's play, so it is not the
        # current observation's can_opp_place / can_opp_coup (slots 20, 22), which a head would
        # merely copy. It teaches the trunk what a play does to the opponent's options (Chernobyl's
        # region, DEFCON's locks). Training loss only; forward() is untouched. Recovered from the
        # weights (`opp_legal_head.*`).
        self.opp_legal_aux = bool(opp_legal_aux)
        if self.opp_legal_aux:
            self.opp_legal_head = nn.Sequential(
                nn.Linear(hidden_dim, 256), nn.GELU(), nn.Linear(256, 84 * 2))
        # --ladder-branch-head (owner, 2026-10-06): the branch block's logits (event branches,
        # CONFIRM_DONE, DEFCON values, regions -- flat 200..219) get a correction read from the trunk
        # AND which card is resolving (the observation's ACTIVE_NOW card flag). The branch slots are
        # shared by every card with a branch, so slot 0 is "end the game" for Wargames and something
        # else elsewhere; a head without the card learns a card-independent average. Measured: the
        # trunk predicts whether ending at Wargames' branch wins at 0.98 AUC while the plain policy's
        # P(end) is ~0.2 at any lead (research/log/P31_branch_arms_B1_B2.md). The last layer starts at
        # zero, so a network with the head starts as the one without it.
        self.branch_head = bool(branch_head)
        if self.branch_head:
            if input_mode == "flat":
                raise ValueError("branch_head reads the card nodes; the flat input mode has none")
            self.branch_head_net = nn.Sequential(
                nn.Linear(hidden_dim + 110 + (self.token_dim if self.token_main else 0)
                          + (self.record_dim if self.summary_tokens else 0), 128), nn.GELU(),
                nn.Linear(128, BRANCH_BLOCK))
            out = self.branch_head_net[-1]
            assert isinstance(out, nn.Linear)
            nn.init.zeros_(out.weight)
            nn.init.zeros_(out.bias)
        # --ladder-play-mode-head (owner, 2026-10-07): the same for the play-mode block (flat 110..114:
        # EVENT, SPACE, OPS_INFLUENCE / COUP / REALIGN -- the last three also the deferred Ops-mode
        # choice), read from the trunk and the card being played (ACTIVE_NOW at those decisions). The
        # play-mode slots are shared by all 110 cards, so a push on one card's event moves every card's
        # (E7-29-44: forcing three cards' events halved the event share of every play-mode decision).
        # Zero-initialised.
        self.play_mode_head = bool(play_mode_head)
        if self.play_mode_head:
            if input_mode == "flat":
                raise ValueError("play_mode_head reads the card nodes; the flat input mode has none")
            self.play_mode_head_net = nn.Sequential(
                nn.Linear(hidden_dim + 110 + (self.token_dim if self.token_main else 0)
                          + (self.record_dim if self.summary_tokens else 0), 128), nn.GELU(),
                nn.Linear(128, PLAY_MODE_BLOCK))
            out = self.play_mode_head_net[-1]
            assert isinstance(out, nn.Linear)
            nn.init.zeros_(out.weight)
            nn.init.zeros_(out.bias)
        # --ladder-region-attn-dim (Cell A, owner 2026-10-16): the per-country head's inputs attend to
        # their region and neighbours before the head reads them. Registered last, so a state written
        # without it resumes into it (generic_trainer.ADDABLE_HEADS) and plays as before: zero output.
        self.region_attn_dim = int(region_attn_dim)
        self.region_attn_heads = int(region_attn_heads)
        self.region_attn: RegionAttention | None = None
        if self.region_attn_dim:
            if not self.per_entity_heads or self.pe_country is None:
                raise ValueError("region attention feeds the per-country head; this network has none")
            self.region_attn = RegionAttention(self._country_head_in, self.region_attn_dim, self.region_attn_heads)
        # --ladder-head-norm (owner, 2026-10-26): a LayerNorm between the first Linear and the GELU of every policy head
        # that has none -- the per-entity heads, the branch head, the play-mode head -- as the base policy head and the
        # value heads already have. Those heads, and only those, go dormant in every network measured (the plateaued
        # control: per-country 15.6%, branch 10.2%; R48 at 12,120M: 35.9% / 31.2% / play-mode 12.5%; the sphere trunk:
        # 50% / 18% / 14%; the base head 0-2%): their pre-activations drift into GELU's dead region as their inputs and
        # weights grow, which a per-sample norm stops. Separate modules, registered last, so the heads' own weights keep
        # their names and a state written without them resumes into them (generic_trainer.ADDABLE_HEADS).
        self.head_norms: nn.ModuleDict | None = None
        if head_norm:
            norms: Dict[str, nn.Module] = {}
            for name in NORM_HEADS:                    # the head registry's, P42's macro head last
                head = getattr(self, name, None)
                if isinstance(head, nn.Sequential) and isinstance(head[0], nn.Linear):
                    norms[name] = nn.LayerNorm(head[0].out_features)
            if not norms:
                raise ValueError("head_norm normalises the per-entity, branch and play-mode heads; this network has none")
            self.head_norms = nn.ModuleDict(norms)
        # P46c (owner, 2026-11-14; --critic-prior-gain learned): the gain g(s) on the critic's prior per opponent and
        # seat, a second critic output read off the trunk like the win head. In pool games the win value is
        # sigmoid(c(s) +- (base(turn) + g(s)) * beta); g is trained by the value loss on those rows, and its gradient
        # reaches the trunk as the value's does. Never read by forward() -- the policy and the value are unchanged --
        # and its last layer starts at zero, so a network given the head plays and values exactly as before.
        # Registered last, so a state written without it resumes into it (generic_trainer.ADDABLE_HEADS); recovered
        # from the weights (`prior_gain_head.*`).
        self.prior_gain = bool(prior_gain)
        if self.prior_gain:
            self.prior_gain_head = nn.Sequential(nn.Linear(hidden_dim, 128), nn.GELU(), nn.Linear(128, 1))
            _last = self.prior_gain_head[2]
            assert isinstance(_last, nn.Linear)
            nn.init.zeros_(_last.weight)
            nn.init.zeros_(_last.bias)
        # P59's second arm (owner, 2026-11-29; P41's J2 and J3): two training-only heads about the opponent, read off the
        # trunk and used by their losses only -- forward() never reads them, so the policy and the value are unchanged.
        #   --aux-opp-card (J2): at a card choice, the card the opponent plays at its next card choice (110 logits).
        #   --aux-opp-hand (J3): for every card the decider has not seen, whether the opponent holds it -- a correction
        #     to the logit of hand size / pool size (P33f's prior), so the last layer starts at zero and the head at the
        #     prior. The true hand is a training target only.
        # Registered last (before the side copies), so a state written without them resumes into them
        # (generic_trainer._ADDABLE); recovered from the weights (`opp_card_head.*`, `opp_hand_head.*`).
        self.opp_card_aux = bool(opp_card_aux)
        self.opp_hand_aux = bool(opp_hand_aux)
        for _name, _on in (("opp_card_head", self.opp_card_aux), ("opp_hand_head", self.opp_hand_aux)):
            if _on:
                _head = nn.Sequential(nn.Linear(hidden_dim, 256), nn.GELU(), nn.Linear(256, 110))
                _out = _head[2]
                assert isinstance(_out, nn.Linear)
                nn.init.zeros_(_out.weight)
                nn.init.zeros_(_out.bias)
                setattr(self, _name, _head)

        # Per-side parameters (owner, 2026-11-23; research/log/E9_base_regression.md sections 7-8: the two sides share
        # their region preferences through the shared weights, mostly pe_country, and barely read I_AM_US). Each row is
        # routed by the side it is observed from (global 61, I_AM_US), so the observation and the action space are
        # unchanged. Both copies start as copies of the one network the same configuration builds without the option
        # (deep copies; no random numbers drawn), so at step 0 the split network computes exactly the shared one and
        # the two differ only in what they learn. The US copy keeps the plain names, so every key of the shared
        # network keeps its name and meaning; the USSR copy sits under one prefix (ai/models/head_registry.py).
        #   --ladder-side-heads: every head after the trunk -- the head registry's policy and value heads, the head
        #     norms and the training-only heads -- has a USSR copy in `ussr_heads`; the trunk and the input
        #     projections stay shared. One trunk pass, then the batch is split by side and each half runs through its
        #     own heads (`_per_side`).
        #   --ladder-side-nets: a complete second LadderNet of the same configuration, `ussr_net`, for the USSR rows.
        #     The batch is split by side and each half runs through its own network (`_routed`).
        #   Where shapes must be static (`static_routing`: torch.compile, CUDA-graph capture, ONNX export) a split is a
        #   data-dependent shape, so every row runs through both copies instead and keeps its own side's output: the
        #   same function, at the cost of the copied part twice. The compiled update avoids that cost by splitting the
        #   batch itself, outside the compiled region, and running each side's rows, padded to a bucket size, through
        #   `side_net(s)` under `fixed_side(s)` (ai/training/side_split.py): one copy per row, the same outputs and
        #   gradients. The rollout's CUDA graph keeps both copies: it is launch-bound, and a per-side pair was slower.
        # P64 (owner, 2026-12-07; research/plans/P64_europe_and_late_war.md, "Games at pairs of temperatures"): the
        # critic told the pair of temperatures its game is played at -- two extra inputs to the win and VP heads,
        # (1 - own temperature, 1 - the opponent's), added to each head's first layer through weights that start at
        # zero (no random numbers drawn), so a network trained at (1, 1) gives exactly the same values there. A head
        # input, not an observation: the engine and the observation are unchanged. A caller gives a row's inputs as
        # two columns after the observation (`with_value_inputs`); a row without them is read at the network's
        # recorded play pair (`value_temp.play`, the run's sharp pair; `set_value_temp_play`). Registered last
        # (before the side copies), so --ladder-side-nets' USSR network has its own; recovered from the weights
        # (`value_temp.win`).
        self.value_temp: ValueTempInputs | None = None
        if value_temp_inputs:
            if self.categorical_value:
                raise ValueError("value_temp_inputs (P64) are built for the scalar win and VP heads, not the "
                                 "categorical value")
            if side_heads:
                raise ValueError("value_temp_inputs (P64) are not defined with --ladder-side-heads (its heads split the "
                                 "trunk's rows by side, not the inputs')")
            _win = self.val_win_head
            assert isinstance(_win, nn.Sequential)
            _first = _win[0]
            assert isinstance(_first, nn.Linear)
            self.value_temp = ValueTempInputs(int(_first.out_features))
        # P67 (research/plans/P67_two_level_network.md): level 1, the token transformer run once a card play, whose
        # kept output this network (level 2) reads through two zero-initialised additive read-ins -- into the fusion's
        # pre-activation and into the per-country head's (ai/models/level1.py). Registered last before the side copies,
        # so --ladder-side-nets' USSR network has its own, and every key of the plain network keeps its name (a plain
        # state loads into it: `grow_level1`). The kept output arrives as KEPT_WIDTH columns after the observation; a row
        # without them reads none, which is the plain network bit for bit.
        self.level1: Level1 | None = None
        if level1 is not None:
            if input_mode != "grouped" or self.token_main:
                raise ValueError("level 1 feeds the grouped plain network (level 2); this one is not")
            if self.pe_country is None or not self.head_context:
                raise ValueError("level 1's country read-in feeds the per-country head with its trunk context; this "
                                 "network has none")
            if value_temp_inputs or side_heads or self.macro_influence:
                raise ValueError("level 1 is not defined with value_temp_inputs, side_heads or macro_influence")
            self.level1 = Level1(dict(level1), self.row_features, self.card_features, self.GLOBAL_SIZE,
                                 int(hidden_dim), self.per_entity_heads)
        if side_heads and side_nets:
            raise ValueError("side_heads and side_nets are alternatives: side_nets already gives each side its own heads")
        self.side_heads = bool(side_heads)
        self.ussr_heads: nn.ModuleDict | None = None
        self.ussr_net: LadderNet | None = None
        #: Under --ladder-side-heads, the head copy every row goes through regardless of its I_AM_US (`fixed_side`), or
        #: None to route each row by its side. A plain attribute: torch.compile guards on its value.
        self._fixed_side: int | None = None
        if self.side_heads:
            copies: Dict[str, nn.Module] = {}
            for name in SIDE_HEAD_MODULES:
                head = getattr(self, name, None)
                if isinstance(head, nn.Module):
                    copies[name] = copy.deepcopy(head)
            self.ussr_heads = nn.ModuleDict(copies)
        if side_nets:
            with torch.random.fork_rng(devices=[]):       # the copy's own initialisation is overwritten below
                twin = LadderNet(**self.ladder_config())
            twin.load_state_dict(self.state_dict())
            self.ussr_net = twin

    def pe_country_or_none(self) -> nn.Module | None:
        """The per-country head, or None (a network without per-entity heads never sets it)."""
        return getattr(self, "pe_country", None) if self.per_entity_heads else None

    # ------------------------------------------------------------------ per side

    def is_us(self, obs: torch.Tensor) -> torch.Tensor:
        """(B,) bool: which rows are observed from the US seat (I_AM_US, global 61)."""
        return obs[:, self.GLOBAL_OFFSET + I_AM_US_GLOBAL] > 0.5

    def side_net(self, s: int) -> LadderNet:
        """The network side `s`'s rows (0 US, 1 USSR) run through: under --ladder-side-nets this one (US) or `ussr_net`,
        else this one -- whose head copy, under --ladder-side-heads, `fixed_side(s)` chooses."""
        if s not in (0, 1):
            raise ValueError(f"side must be 0 (US) or 1 (USSR), got {s!r}")
        if self.ussr_net is None:
            return self
        return self if s == 0 else self.ussr_net

    @contextlib.contextmanager
    def fixed_side(self, s: int) -> Iterator[None]:
        """Every row through side `s`'s head copy (--ladder-side-heads) while the context is open, whatever its I_AM_US:
        for a caller that split the batch by side itself (ai/training/side_split.py). Nothing for any other network."""
        if s not in (0, 1):
            raise ValueError(f"side must be 0 (US) or 1 (USSR), got {s!r}")
        if self.ussr_heads is None:
            yield
            return
        prev, self._fixed_side = self._fixed_side, s
        try:
            yield
        finally:
            self._fixed_side = prev

    def side_forward(self, s: int, fn: RowFn, obs: torch.Tensor, mask: torch.Tensor | None) -> Any:
        """`fn` (a one-network implementation, `SIDE_ROW_FNS`) with every row taken as side `s`'s, whatever its I_AM_US:
        its own side's network or head copy only, so no static-routing double pass. The caller keeps only side `s`'s rows."""
        with self.fixed_side(s):
            return fn(self.side_net(s), obs, mask)

    def _hd(self, name: str, s: int = 0) -> Any:
        """The head module `name` of side copy `s` (0: the plain module, the US rows' under --ladder-side-heads;
        1: the USSR rows' copy), or None when the network has no such head."""
        if s == 0:
            return getattr(self, name, None)
        copies = self.ussr_heads
        if copies is None:
            raise ValueError("this network has no per-side head copies (--ladder-side-heads)")
        return copies[name] if name in copies else None

    def _per_side(self, obs: torch.Tensor, one: Callable[..., Any], h: torch.Tensor,
                  tokens: tuple[torch.Tensor, ...] | None = None, mask: torch.Tensor | None = None) -> Any:
        """`one(s, h, tokens, mask)` with each row's own side's head copy under --ladder-side-heads: the batch split by
        side and each half through its copy, or, where shapes must be static (`static_routing`), every row through
        both copies and each row's own side's output kept."""
        if self.ussr_heads is None:
            return one(0, h, tokens, mask)
        if self._fixed_side is not None:
            return one(self._fixed_side, h, tokens, mask)
        us = self.is_us(obs)
        if static_routing():
            return select_rows(us, one(0, h, tokens, mask), one(1, h, tokens, mask))
        i_us = torch.nonzero(us).squeeze(1)
        i_ussr = torch.nonzero(~us).squeeze(1)
        n_us = int(i_us.numel())
        if n_us == obs.shape[0]:
            return one(0, h, tokens, mask)
        if n_us == 0:
            return one(1, h, tokens, mask)

        def part(s: int, i: torch.Tensor) -> Any:
            return one(s, h.index_select(0, i), None if tokens is None else tuple(t.index_select(0, i) for t in tokens),
                       None if mask is None else mask.index_select(0, i))

        return merge_rows(part(0, i_us), part(1, i_ussr), torch.argsort(torch.cat([i_us, i_ussr])))

    def _routed(self, obs: torch.Tensor, mask: torch.Tensor | None, fn: RowFn) -> Any:
        """`fn(net, obs, mask)` -- a one-network implementation -- with each row through its side's network under
        --ladder-side-nets, else through this one."""
        twin = self.ussr_net
        if twin is None:
            return fn(self, obs, mask)
        us = self.is_us(obs)
        if static_routing():
            return select_rows(us, fn(self, obs, mask), fn(twin, obs, mask))
        i_us = torch.nonzero(us).squeeze(1)
        i_ussr = torch.nonzero(~us).squeeze(1)
        n_us = int(i_us.numel())
        if n_us == obs.shape[0]:
            return fn(self, obs, mask)
        if n_us == 0:
            return fn(twin, obs, mask)

        def rows(i: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
            return obs.index_select(0, i), (None if mask is None else mask.index_select(0, i))

        a = fn(self, *rows(i_us))
        b = fn(twin, *rows(i_ussr))
        return merge_rows(a, b, torch.argsort(torch.cat([i_us, i_ussr])))

    def forward(self, obs: torch.Tensor, mask: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._routed(obs, mask, _forward_one)

    def forward_with_risk(self, obs: torch.Tensor, mask: torch.Tensor | None = None
                          ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._routed(obs, mask, _forward_with_risk_one)

    def forward_with_value_logits(self, obs: torch.Tensor, mask: torch.Tensor | None = None
                                  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        return self._routed(obs, mask, _forward_with_value_logits_one)

    def forward_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self._routed(obs, None, _forward_value_one)

    @torch.no_grad()
    def defcon_risk(self, obs: torch.Tensor) -> torch.Tensor:
        return self._routed(obs, None, _defcon_risk_one)

    def _head_norm(self, name: str, s: int = 0) -> nn.Module | None:
        norms = self._hd(HEAD_NORMS, s)
        if norms is None or name not in norms:
            return None
        return norms[name]

    def _mlp_head(self, name: str, x: torch.Tensor, s: int = 0) -> torch.Tensor:
        """A Linear -> GELU -> Linear head, with --ladder-head-norm's LayerNorm before the GELU when there is one."""
        head = self._hd(name, s)
        assert isinstance(head, nn.Sequential)
        norm = self._head_norm(name, s)
        if norm is None:
            return head(x)                         # exactly the head as it was, hooks and all
        return head[2](head[1](norm(head[0](x))))

    def _trunk_heads(self, obs: torch.Tensor, *heads: Tuple[str, Tuple[int, ...]]) -> tuple[torch.Tensor, ...]:
        """Training-only heads read off one trunk pass, each (name, shape) viewed as (B, *shape), each row from its own
        side's copy."""
        h, _attn, _tokens = self._encode(obs)
        ctx, h, _tokens = self._heads_in(h, None)      # fix verification V-6.4: every head honours --bf16-fp32-heads
        with ctx:
            return self._per_side(obs, lambda s, h_, _t, _m: tuple(self._hd(name, s)(h_).view(-1, *shape)
                                                                   for name, shape in heads), h)

    def forward_card_aux(self, obs: torch.Tensor) -> torch.Tensor:
        """The card-event predictions, (B, 110, CARD_AUX_DIM): per card, the standardised
        ops-arithmetic and event-outcome targets of `ai.training.card_event_targets`."""
        if not self.card_aux:
            raise RuntimeError("this network was built without the card-event head (--aux-card-events)")
        return self._routed(obs, None, lambda n, o, _m: n._trunk_heads(o, ("card_aux_head", (110, CARD_AUX_DIM)))[0])

    def forward_opp_legal(self, obs: torch.Tensor) -> torch.Tensor:
        """The opponent-legality logits, (B, 84, 2): per country, may the opponent place influence
        there (0) and coup there (1) at its next decision."""
        if not self.opp_legal_aux:
            raise RuntimeError("this network was built without the opponent-legality head (--aux-opp-legality)")
        return self._routed(obs, None, lambda n, o, _m: n._trunk_heads(o, ("opp_legal_head", (84, 2)))[0])

    def forward_opponent_heads(self, obs: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """P59's second arm: (the opponent's next card, (B, 110) logits -- --aux-opp-card; the hidden-hand correction,
        (B, 110) logits added to the prior's -- --aux-opp-hand), from one trunk pass, each row from its own side's
        network; None for a head the network was built without."""
        names = [(n, (110,)) for n, on in (("opp_card_head", self.opp_card_aux), ("opp_hand_head", self.opp_hand_aux))
                 if on]
        if not names:
            raise RuntimeError("this network was built without the opponent heads (--aux-opp-card / --aux-opp-hand)")
        outs = iter(self._routed(obs, None, lambda n, o, _m: n._trunk_heads(o, *names)))
        card = next(outs) if self.opp_card_aux else None
        hand = next(outs) if self.opp_hand_aux else None
        return card, hand

    def forward_prior_gain(self, obs: torch.Tensor) -> torch.Tensor:
        """P46c: the learned part of the prior's gain, (B, 1), read off the trunk."""
        if not self.prior_gain:
            raise RuntimeError("this network was built without the prior-gain head (--critic-prior-gain learned)")
        return self._routed(obs, None, lambda n, o, _m: n._trunk_heads(o, ("prior_gain_head", (1,)))[0])

    def forward_aux(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The auxiliary predictions: ownership logits (B, 84, 3) -- mine / opponent's / neither --
        and the final VP margin (B, 1) in the mover's frame, VP / 20."""
        if not self.aux_heads:
            raise RuntimeError("this network was built without aux heads (--aux-ownership / --aux-vp-margin)")
        return self._routed(obs, None, lambda n, o, _m: n._trunk_heads(o, ("aux_own_head", (AUX_OWN_COUNTRIES, 3)),
                                                                       ("aux_vp_head", (1,))))


    def _card_lookup(self, card_raw: torch.Tensor, pre: torch.Tensor,
                     b: int) -> torch.Tensor:
        """Content-addressed retrieval over the 110 card rows.

        Keys and values both carry the full row, so two question shapes are expressible:

          * **where is card X** -- the query matches an identity, and the retrieved value's
            location slots answer it;
          * **do I hold cards like Y** -- the query matches a location together with properties,
            which needs location in the KEYS; with it only in the values there is nothing for a
            query to select on.

        The query comes from `pre`, so either question is conditional on state -- *Europe is
        negative, therefore check Europe Scoring* -- where the dense card projection computes
        every lookup unconditionally.
        """
        assert self.cl_key is not None and self.cl_value is not None
        assert self.cl_query is not None and self.cl_out is not None
        rows = card_raw.view(b, 110, self.card_features)
        if self.cl_identity is not None:
            ident = self.cl_identity.unsqueeze(0).expand(b, -1, -1)
            k_in = torch.cat([ident, rows], dim=-1)
        else:
            k_in = rows
        nh, dk = self.card_lookup_heads, self.card_lookup_dim
        k = self.cl_key(k_in).view(b, 110, nh, dk).transpose(1, 2)    # (B,nh,110,dk)
        v = self.cl_value(rows).view(b, 110, nh, dk).transpose(1, 2)  # (B,nh,110,dk)
        q = self.cl_query(pre).view(b, nh, 1, dk)                     # (B,nh,1,dk)
        w = torch.softmax((q @ k.transpose(-2, -1)) / (dk ** 0.5), dim=-1)
        return self.cl_out((w @ v).view(b, nh * dk))

    def _token_path(self, board_raw: torch.Tensor, card_raw: torch.Tensor, glob: torch.Tensor,
                    b: int) -> torch.Tensor:
        """(B, 1 + R + 84 + 110, token_dim): the global token, then any R registers, countries, cards, after
        `token_layers` of full self-attention; in passes of `token_chunk` rows when set."""
        n = self.token_chunk
        if n <= 0 or b <= n:
            return self._token_pass(board_raw, card_raw, glob, b)
        parts: list[torch.Tensor] = []
        for i in range(0, b, n):
            m = min(n, b - i)
            args = (board_raw[i:i + m], card_raw[i:i + m], glob[i:i + m], m)
            if torch.is_grad_enabled():
                out = checkpoint(self._token_pass, *args, use_reentrant=False)
                assert isinstance(out, torch.Tensor)
                parts.append(out)
            else:
                parts.append(self._token_pass(*args))
        return torch.cat(parts)

    def _token_pass(self, board_raw: torch.Tensor, card_raw: torch.Tensor, glob: torch.Tensor,
                    b: int) -> torch.Tensor:
        # bf16 on the GPU: the 195-token attention is the dominant cost of the whole network
        # (~3.5x faster than TF32 measured at batch 4096), and its output re-enters fp32 at the
        # fusion. Off the GPU (CPU tournaments, ONNX export) it runs in fp32 -- unless
        # --ladder-token-precision says otherwise (`token_precision`).
        with torch.autocast(device_type=board_raw.device.type, dtype=torch.bfloat16,
                            enabled=_token_bf16(self.token_precision, board_raw)):
            c = self.tok_country_in(board_raw.view(b, 84, self.row_features)) + self.tok_country_id
            k = self.tok_card_in(card_raw.view(b, 110, self.card_features)) + self.tok_card_id
            g = self.tok_global_in(glob).unsqueeze(1)
            if self.tok_registers is not None:
                # The registers ride with the global token: global, registers, countries, cards.
                g = torch.cat([g, self.tok_registers.unsqueeze(0).expand(b, -1, -1)], dim=1)
            if self.token_card_memory:
                out = self._asymmetric_pass(g, c, k, card_raw.view(b, 110, self.card_features))
            else:
                x = torch.cat([g, c, k], dim=1)
                out = self.tok_main(x) if self.token_main else self.tok_norm(self.tok_enc(x))
        return out.float()

    def _asymmetric_pass(self, g: torch.Tensor, c: torch.Tensor, k: torch.Tensor,
                         rows: torch.Tensor) -> torch.Tensor:
        """The asymmetric layout: the global token, the 84 countries and `token_card_memory` hand slots are the active
        tokens; all 110 card tokens are the read-only memory they attend. A hand slot holds a card in my hand or in play
        (its ACTIVE_CARD slot above zero: the play-mode and branch heads read that card's output), in card order; an
        unused slot holds the learned empty status. Returns the same (B, 1 + R + 84 + 110, t) as the full layout: each
        card that held a slot gets that slot's output, every other card its normalised memory entry. `g` is the global
        token and any registers (B, 1 + R, t)."""
        n = self.token_card_memory
        lead = g.shape[1] + 84
        t = k.shape[-1]
        held = (rows[..., MY_HAND_SLOT] > 0.5) | (rows[..., ACTIVE_CARD_SLOT] > 0.05)
        if not (torch.jit.is_tracing() or torch.onnx.is_in_onnx_export()):
            # Asynchronous: no host sync per forward. More held cards than slots would drop one silently.
            torch._assert_async(held.sum(dim=1).max() <= n,
                                f"more cards in hand or in play than the {n} hand slots of the asymmetric layout")
        # float32: bf16 holds integers exactly only to 256, so a score like 1000 - 109 would tie and reorder.
        order = torch.arange(110, device=rows.device, dtype=torch.float32)
        idx = (held.float() * 1000.0 - order).topk(n, dim=1).indices                # held cards first, in card order
        used = held.gather(1, idx).unsqueeze(-1)
        at = idx.unsqueeze(-1).expand(-1, -1, t)
        empty = self.tok_empty_slot
        assert empty is not None
        slots = torch.where(used, k.gather(1, at), empty.to(k.dtype))
        out = self.tok_main(torch.cat([g, c, slots], dim=1), k)
        head, hand, mem = out[:, :lead], out[:, lead:lead + n], out[:, lead + n:]
        cards = mem.scatter(1, at, torch.where(used, hand, mem.gather(1, at)))
        return torch.cat([head, cards], dim=1)

    # ------------------------------------------------------------------ config

    def _entity_out(self, head: nn.Module, x: torch.Tensor,
                    ctx: torch.Tensor | None = None, norm: nn.Module | None = None,
                    add: torch.Tensor | None = None) -> torch.Tensor:
        """A per-entity head over [batch, entities, features] -> [batch, entities]; under
        head_center the hidden features are centred across entities before the last layer.

        `ctx` [batch, k], when given, is the trunk context that every entity of a sample shares,
        read by the last k input columns of the head's first layer. Its term is computed once per
        sample and broadcast over the entities instead of being concatenated onto each of them:
        Linear(cat[x, ctx]) = x Wx^T + (ctx Wc^T + b) is the same function from the same weights,
        without 84 (or 110) copies of one product. Concatenated, the 90-wide input also missed
        the tensor cores (not 8-aligned) and the head cost more than the rest of the network; split,
        E7's update fell from 0.36 to 0.29 s per iteration, and the two forms agree to 3e-13 in
        float64 (research/log/E7_training_throughput_profile.md).
        """
        assert isinstance(head, nn.Sequential)
        if ctx is None:
            pre = head[0](x)
        else:
            first = head[0]
            assert isinstance(first, nn.Linear)
            kx = x.shape[-1]
            pre = (F.linear(x, first.weight[:, :kx])
                   + F.linear(ctx, first.weight[:, kx:], first.bias).unsqueeze(1))
        if add is not None:                        # P67's kept addend or P65's record read-in, (B, entities, k)
            pre = pre + add
        if norm is not None:                       # --ladder-head-norm, per entity over the hidden features
            pre = norm(pre)
        f = head[1:-1](pre)
        if self.head_center:
            f = f - f.mean(dim=1, keepdim=True)
        return head[-1](f).squeeze(-1)

    def ladder_config(self) -> Dict[str, Any]:
        """The full structural configuration, for the checkpoint and for `create_like`.

        Read off the model, never from a caller's arguments: a frozen evaluation copy built by
        listing arguments has to list all of them, and this repository has twice lost a run at
        its first snapshot because one was left at a factory default.
        """
        return dict(
            input_mode=self.input_mode,
            aggregation=self.aggregation,
            entity_dim=self.entity_dim,
            card_self_attention=self.card_self_attention,
            cross_attention=self.cross_attention,
            per_entity_heads=self.per_entity_heads,
            head_context=self.head_context,
            head_static=self.head_static,
            head_entities=self.head_entities,
            identity_dim=self.identity_dim,
            card_lookup=self.card_lookup,
            card_lookup_heads=self.card_lookup_heads,
            card_lookup_dim=self.card_lookup_dim,
            card_lookup_identity_dim=self.card_lookup_identity_dim,
            token_layers=self.token_layers,
            token_dim=self.token_dim,
            drop_static=self.drop_static,
            hidden_dim=self.ladder_hidden_dim,
            num_res_blocks=len(self.res_blocks),
            entity_proj_dim=self.entity_proj_dim,
            num_attn_heads=self.ladder_num_attn_heads,
            categorical_value=bool(self.categorical_value),
            head_center=self.head_center,
            aux_heads=self.aux_heads,
            card_aux=self.card_aux,
            opp_legal_aux=self.opp_legal_aux,
            branch_head=self.branch_head,
            play_mode_head=self.play_mode_head,
            obs_features=self.obs_feature_bits,
            **({"logit_cap": self.logit_cap_value} if self.logit_cap_value > 0.0 else {}),
            # Recorded only off its historical 0.05, so every earlier config is unchanged.
            **({"res_dropout": self.res_dropout} if self.res_dropout != 0.05 else {}),
            **({"trunk_norm": True} if self.trunk_norm is not None else {}),
            **({"res_post_norm": True} if self.res_post_norm else {}),
            **({"sphere_blocks": len(self.sphere.blocks), "sphere_expansion": self.sphere.expansion}
               if self.sphere is not None else {}),
            **({"sphere_out_scale": self.sphere.out_scale}
               if self.sphere is not None and self.sphere.out_scale != 1.0 else {}),
            **({"sphere_carry_norm": True} if self.sphere is not None and self.sphere.carry_norm else {}),
            **({"head_norm": True} if self.head_norms is not None else {}),
            **({"prior_gain": True} if self.prior_gain else {}),
            **({"logit_cap_grad": self.logit_cap_grad} if self.logit_cap_grad != "tanh" else {}),
            **({"logit_cap_leak": self.logit_cap_leak} if self.logit_cap_leak > 0.0 else {}),
            **({"logit_cap_leak_up": self.logit_cap_leak_up} if self.logit_cap_leak_up > 0.0 else {}),
            **({"region_attn_dim": self.region_attn_dim, "region_attn_heads": self.region_attn_heads}
               if self.region_attn_dim else {}),
            **({"token_main": True, "token_heads": self.token_heads, "token_mlp_mult": self.token_mlp_mult}
               if self.token_main else {}),
            **({"token_card_memory": self.token_card_memory} if self.token_card_memory else {}),
            **({"token_registers": self.token_registers} if self.token_registers else {}),
            **({"token_readout": self.token_readout} if self.token_readout != "mean" else {}),
            **({"macro_influence": True} if self.macro_influence else {}),
            **({"side_heads": True} if self.side_heads else {}),
            **({"side_nets": True} if self.ussr_net is not None else {}),
            **({"opp_card_aux": True} if self.opp_card_aux else {}),
            **({"opp_hand_aux": True} if self.opp_hand_aux else {}),
            **({"value_temp_inputs": True} if self.value_temp is not None else {}),
            **({"level1": dict(self.level1.cfg)} if self.level1 is not None else {}),
            **({"record_layers": self.record_layers, "record_dim": self.record_dim, "record_heads": self.record_heads,
                "record_queries": 0 if self.rec_queries is None else int(self.rec_queries.shape[0]),
                "record_country_read": self.rec_country_read is not None}
               if self.record_layers and not self.summary_tokens else {}),
            **({"record_scatter_dim": self.record_scatter_dim, "record_scatter_proj": self.record_scatter_proj}
               if self.record_scatter_dim else {}),
            **({"record_gru_dim": self.record_gru_dim, "record_gru_scatter": self.rec_gru_head is not None}
               if self.record_gru_dim else {}),
            **({"summary_tokens": self.summary_tokens, "summary_reads": self.summary_reads,
                "summary_rounds": self.summary_rounds, "record_dim": self.record_dim,
                "record_heads": self.record_heads, "record_layers": self.record_layers}
               if self.summary_tokens else {}),
        )


    # ----------------------------------------------------- the per-entity correction

    #: Kept slot indices when `head_static` is off, as tensors registered lazily in `_encode`.
    def _dynamic_slice(self, nodes: torch.Tensor, static: Tuple[int, ...]) -> torch.Tensor:
        keep = [i for i in range(nodes.shape[-1]) if i not in static]
        return nodes[..., keep]

    def _cap_logits(self, logits: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        c = self.logit_cap_value
        if c <= 0.0:
            return logits
        z = logits.float()
        if mask is not None:
            legal = pad_mask(mask, z.shape[-1])
            top = z.masked_fill(~legal, float("-inf")).amax(dim=-1, keepdim=True)
            top = torch.where(torch.isfinite(top), top, torch.zeros_like(top))   # no legal move
        else:
            top = z.amax(dim=-1, keepdim=True)
        capped = top + c * torch.tanh((z - top) / c)
        if self.logit_cap_grad == "straight":
            capped = z + (capped - z).detach()
        elif self.logit_cap_leak > 0.0:
            capped = capped + self.logit_cap_leak * (z - z.detach())
        if self.logit_cap_grad != "straight" and self.logit_cap_leak_up > 0.0:
            weight = torch.tanh(((z - top) / c).detach()) ** 2
            capped = capped + _LeakUp.apply(z, weight, self.logit_cap_leak_up)
        return capped.to(logits.dtype)

    def _policy_logits(self, h: torch.Tensor,
                       tokens: tuple[torch.Tensor, ...] | None, s: int = 0) -> torch.Tensor:
        """The per-entity logits (`_entity_policy_logits`), plus the branch head's correction on the
        branch block when the network has one; every head from side copy `s`."""
        logits = self._entity_policy_logits(h, tokens, s)
        if not (self.branch_head or self.play_mode_head):
            return logits
        assert tokens is not None
        card_nodes = tokens[3]
        active = (card_nodes[..., ACTIVE_CARD_SLOT] > 0.95).to(h.dtype)
        x = torch.cat([h, active], dim=-1)   # (B, H + 110)
        if self.token_main:
            # "Event or Ops for this card" reads this card's own token (zero when no card is active).
            x = torch.cat([x, (tokens[2] * active.unsqueeze(-1)).sum(dim=1)], dim=-1)
        elif self.summary_tokens:
            # The bounded form: the active card's read of the summary tokens (its slice after the identity).
            x = torch.cat([x, (tokens[2][..., self.identity_dim:] * active.unsqueeze(-1)).sum(dim=1)], dim=-1)
        zero = logits.new_zeros(())
        pm = (self._mlp_head("play_mode_head_net", x, s).to(logits.dtype) if self.play_mode_head
              else zero.expand(logits.shape[0], PLAY_MODE_BLOCK))
        br = (self._mlp_head("branch_head_net", x, s).to(logits.dtype) if self.branch_head
              else zero.expand(logits.shape[0], BRANCH_BLOCK))
        a, b, e = ActionEncoder.PLAY_MODE_OFFSET, ActionEncoder.BRANCH_OFFSET, ActionEncoder.BASE_ACTION_SIZE
        return torch.cat([logits[:, :a], logits[:, a:a + PLAY_MODE_BLOCK] + pm,
                          logits[:, a + PLAY_MODE_BLOCK:b], logits[:, b:e] + br, logits[:, e:]], dim=-1)

    def _entity_policy_logits(self, h: torch.Tensor,
                              tokens: tuple[torch.Tensor, ...] | None, s: int = 0) -> torch.Tensor:
        """The dense logits plus a per-entity correction, honouring the M2-family axes.

        The inherited version assumes both heads exist and that a trunk context is always fed.
        Here `head_entities` may switch one head off and `head_context` may remove the only path
        from the trunk into the correction -- so the concatenation is built rather than fixed.
        """
        base = self._hd("policy_head", s)(h)
        if not self.per_entity_heads or tokens is None:
            return base

        h_board, board_nodes, h_cards, card_nodes = tokens[:4]
        # P67: level 1's per-country addend, or P65's record read-in. Never both (refused at construction).
        country_add = tokens[4] if len(tokens) > 4 else None
        if not self.head_static:
            board_nodes = self._dynamic_slice(board_nodes, STATIC_BOARD_SLOTS)
            card_nodes = self._dynamic_slice(card_nodes, STATIC_CARD_SLOTS)

        # The trunk context, when there is one, is the last input block of each head's first
        # layer and the same for every entity of a sample; `_entity_out` adds its term once per
        # sample rather than concatenating it onto every entity.
        ctx: torch.Tensor | None = None
        if self.head_context:
            pe_trunk = self._hd("pe_trunk", s)
            assert pe_trunk is not None
            ctx = pe_trunk(h)
        pe_card, pe_country, pe_macro = self._hd("pe_card", s), self._hd("pe_country", s), self._hd("pe_macro", s)
        region_attn = self._hd("region_attn", s)

        _A = ActionEncoder
        card_block = base[:, :_A.PLAY_MODE_OFFSET]
        gap_mid = base[:, _A.PLAY_MODE_OFFSET:_A.NODE_OFFSET] * 0.0
        country_block = base[:, _A.NODE_OFFSET:_A.BRANCH_OFFSET]
        gap_end = base[:, _A.BRANCH_OFFSET:_A.BASE_ACTION_SIZE] * 0.0

        card_corr = (self._entity_out(pe_card, torch.cat([h_cards, card_nodes], dim=-1), ctx,
                                      self._head_norm("pe_card", s))
                     if pe_card is not None else card_block * 0.0)
        country_in = torch.cat([h_board, board_nodes], dim=-1)
        if region_attn is not None:
            country_in = region_attn(country_in)
        if pe_country is None:
            country_corr = country_block * 0.0
        elif country_add is None:
            country_corr = self._entity_out(pe_country, country_in, ctx, self._head_norm("pe_country", s))
        else:
            country_corr = self._entity_out(pe_country, country_in, ctx, self._head_norm("pe_country", s),
                                            add=country_add)
        parts = [card_corr, gap_mid, country_corr, gap_end]
        if base.shape[-1] > _A.BASE_ACTION_SIZE:      # P42's until-control slots
            macro_block = base[:, _A.BASE_ACTION_SIZE:]
            parts.append(self._entity_out(pe_macro, country_in, ctx, self._head_norm("pe_macro", s))
                         if pe_macro is not None else macro_block * 0.0)
        return base + torch.cat(parts, dim=-1)

    # ----------------------------------------------------------------- encoder

    def _split_input(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The engine's observation as the grouped readers take it: the country rows (B, 84 * row_features), the card
        rows and the global group. Without LAST_PLAY these are plain slices; with it (P59) each country's row gains the
        block's two changes in that country and the global group its eight floats."""
        card_raw = obs[:, self.CARD_OFFSET:self.CARD_OFFSET + self.CARD_SIZE]
        if not self.last_play:
            return obs[:, :self.BOARD_SIZE], card_raw, obs[:, self.GLOBAL_OFFSET:self.GLOBAL_OFFSET + self.GLOBAL_SIZE]
        b = obs.shape[0]
        at = self.LAST_PLAY_OFFSET
        n = 84 * LAST_PLAY_COUNTRY
        per = obs[:, at:at + n].reshape(b, LAST_PLAY_COUNTRY, 84).transpose(1, 2)        # (B, 84, 2)
        rows = torch.cat([obs[:, :self.BOARD_SIZE].reshape(b, 84, self.board_features), per], dim=-1)
        glob = torch.cat([obs[:, self.GLOBAL_OFFSET:at], obs[:, at + n:at + n + LAST_PLAY_GLOBAL]], dim=-1)
        return rows.reshape(b, 84 * self.row_features), card_raw, glob

    # ------------------------------------------------- P64's temperature inputs

    def _value_in(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(the observation, the value heads' temperature inputs): the two columns after the observation where a caller
        gave them (`with_value_inputs`), else each row's at the recorded play pair; None without the inputs."""
        if self.value_temp is None:
            return obs, None
        n = self.TOTAL_OBS_SIZE
        if obs.shape[-1] == n + VALUE_TEMP_INPUTS:
            # A contiguous copy, not the strided view: the trunk then runs on exactly the memory layout it has without
            # the inputs (a matmul over rows of another stride rounds differently on the CPU), so at inputs 0 every
            # bit is what the network without them computes. The copy costs one pass over the batch's observations.
            return obs[:, :n].contiguous(), obs[:, n:]
        return obs, play_value_inputs(self, obs)

    def _vin_term(self, head: str, vin: torch.Tensor) -> torch.Tensor:
        vt = self.value_temp
        if vt is None:
            raise ValueError("this network has no temperature inputs")
        return F.linear(vin, vt.win if head == "win" else vt.vp)

    def _encode(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None,
                                                  tuple[torch.Tensor, ...] | None]:
        if self.value_temp is not None and obs.shape[-1] == self.TOTAL_OBS_SIZE + VALUE_TEMP_INPUTS:
            obs = obs[:, :self.TOTAL_OBS_SIZE].contiguous()   # a training-only head's pass over rows with the inputs
        kept: torch.Tensor | None = None
        age: torch.Tensor | None = None
        if self.level1 is not None and obs.shape[-1] == self.TOTAL_OBS_SIZE + self.level1.input_width:
            # P67: level 1's kept output and its age after the observation. Contiguous copies, so the trunk runs on the
            # memory layout it has without them (a matmul over a strided view rounds differently on the CPU).
            k_end = self.TOTAL_OBS_SIZE + self.level1.kept_width
            kept = obs[:, self.TOTAL_OBS_SIZE:k_end].contiguous()
            age = obs[:, k_end:].contiguous()
            obs = obs[:, :self.TOTAL_OBS_SIZE].contiguous()
        elif self.level1 is not None:
            # Refused, not read as "nothing kept": a caller that does not carry the kept output (a searcher, a one-state
            # agent, an export) would otherwise play the network without its level 1, silently. Nothing kept is zeros.
            raise ValueError("this network has level 1 (P67): its rows carry the kept output and its age after the "
                             f"observation ({self.level1.input_width} columns, zeros for none; ai/training/two_level.py)")
        if obs.shape[-1] != self.TOTAL_OBS_SIZE:
            raise ValueError(
                f"observation is {obs.shape[-1]} floats wide; this model reads "
                f"{self.TOTAL_OBS_SIZE}. Every slice below is taken at a fixed offset, so a "
                f"mismatched vector is misread rather than rejected.")
        b = obs.shape[0]
        attn_weights: torch.Tensor | None = None
        tokens: tuple[torch.Tensor, ...] | None = None

        if self.input_mode == "flat":
            h = self.fusion_in(self.lad_in(
                torch.index_select(obs, 1, cast(torch.Tensor, self.keep_idx))))

        elif self.input_mode == "grouped":
            board_raw, card_raw, glob = self._split_input(obs)
            tok_country = tok_cards = None
            if self.summary_tokens:
                summ, tok_country, tok_cards = self._record_chunked(self._summary_part, obs, board_raw, card_raw, glob)
                assert summ is not None
                pre = summ.reshape(b, -1)
            elif self.token_main:
                t_out = self._token_path(board_raw, card_raw, glob, b)
                lead = 1 + self.token_registers
                tok_country, tok_cards = t_out[:, lead:lead + 84], t_out[:, lead + 84:]
                if self.token_readout == "registers":
                    pre = t_out[:, :lead].reshape(b, lead * self.token_dim)    # the global token, then each register
                else:
                    pre = torch.cat([t_out[:, 0], tok_country.mean(dim=1), tok_cards.mean(dim=1)], dim=-1)
            else:
                e_board = self.lad_board(torch.index_select(
                    board_raw, 1, cast(torch.Tensor, self.board_keep_idx)))
                e_card = self.lad_card(torch.index_select(
                    card_raw, 1, cast(torch.Tensor, self.card_keep_idx)))
                pre = torch.cat([e_board, e_card, self.global_proj(glob)], dim=-1)
                if self.card_lookup:
                    pre = torch.cat([pre, self._card_lookup(card_raw, pre, b)], dim=-1)
                if self.token_layers:
                    t_out = self._token_path(board_raw, card_raw, glob, b)
                    tok_country, tok_cards = t_out[:, 1:85], t_out[:, 85:]
                    pre = torch.cat([pre, t_out[:, 0]], dim=-1)
            trunk_add = country_add = None
            if self.record_enc is not None or self.rec_scatter is not None or self.rec_gru is not None:
                if not self.summary_tokens:
                    trunk_add, country_add = self._record_chunked(self._read_in_part, obs, board_raw)
            if kept is not None:                       # P67; a network with level 1 has no record reader
                hid = self.ladder_hidden_dim
                assert self.level1 is not None and age is not None
                add = kept[:, :hid] + F.linear(age, self.level1.readin_age.weight)
                h = self.fusion_in[2](self.fusion_in[1](self.fusion_in[0](pre) + add))
                country_add = kept[:, hid:].view(b, 84, self.per_entity_heads)
            elif trunk_add is not None:
                # The read-ins are added to the fusion's pre-activation: zero, and the network is the one without them.
                first, norm, act = self.fusion_in[0], self.fusion_in[1], self.fusion_in[2]
                h = act(norm(first(pre) + trunk_add.to(pre.dtype)))
            else:
                h = self.fusion_in(pre)
            if self.raw_tokens:
                # The tokens are the raw slots themselves. `_policy_logits` concatenates
                # (token, raw, trunk context); with raw tokens the first two would be the same
                # vector, so an empty token slice is passed and the head is sized for it.
                b_nodes = board_raw.view(b, 84, self.row_features)
                c_nodes = card_raw.view(b, 110, self.card_features)
                if self.country_identity is not None and self.card_identity is not None:
                    tok_b = self.country_identity.weight.unsqueeze(0).expand(b, -1, -1)
                    tok_c = self.card_identity.weight.unsqueeze(0).expand(b, -1, -1)
                else:
                    tok_b = b_nodes.new_zeros(b, 84, 0)
                    tok_c = c_nodes.new_zeros(b, 110, 0)
                if tok_country is not None and tok_cards is not None:
                    tok_b = torch.cat([tok_b, tok_country], dim=-1)
                    tok_c = torch.cat([tok_c, tok_cards], dim=-1)
                tokens = (tok_b, b_nodes, tok_c, c_nodes)
                if country_add is not None:
                    # The per-country head's addend (the record's read-in, or level 1's) rides after the four tokens the heads always read.
                    tokens = tokens + (country_add,)

        else:  # entity
            board_nodes = obs[:, :self.BOARD_SIZE].view(b, 84, self.board_features)
            card_nodes = obs[:, self.CARD_OFFSET:self.CARD_OFFSET + self.CARD_SIZE] \
                .view(b, 110, self.card_features)
            if self.country_identity is not None:
                board_nodes = torch.cat(
                    [board_nodes, self.country_identity.weight.unsqueeze(0).expand(b, -1, -1)],
                    dim=-1)
            if self.card_identity is not None:
                card_nodes = torch.cat(
                    [card_nodes, self.card_identity.weight.unsqueeze(0).expand(b, -1, -1)],
                    dim=-1)

            h_board = self.lad_board_enc(board_nodes)          # (B, 84, d)
            h_cards = self.lad_card_enc(card_nodes)            # (B, 110, d)

            if self.card_self_attention:
                sa, _ = self.lad_self_attn(h_cards, h_cards, h_cards)
                h_cards = self.lad_self_ln(h_cards + sa)

            parts = [self.lad_board(_agg(h_board, self.aggregation)),
                     self.lad_card(_agg(h_cards, self.aggregation))]
            if self.cross_attention:
                ca, attn_weights = self.lad_cross_attn(h_cards, h_board, h_board)
                h_cross = self.lad_cross_ln(h_cards + ca)
                parts.append(self.lad_cross(_agg(h_cross, self.aggregation)))

            glob = obs[:, self.GLOBAL_OFFSET:self.GLOBAL_OFFSET + self.GLOBAL_SIZE]
            parts.append(self.global_proj(glob))
            h = self.fusion_in(torch.cat(parts, dim=-1))
            tokens = (h_board, board_nodes, h_cards, card_nodes)

        for block in self.res_blocks:
            h = block(h)
        if self.trunk_norm is not None:
            h = self.trunk_norm(h)
        if self.sphere is not None:
            h = self.sphere(h)
        return h, attn_weights, tokens

    # ------------------------------------------------------------------ P65: the turn record

    def _record_chunked(self, fn: Callable[..., tuple[torch.Tensor | None, ...]], *xs: torch.Tensor
                        ) -> tuple[torch.Tensor | None, ...]:
        """`fn(*xs)` over the batch, or -- with `record_chunk` and a larger batch -- over `record_chunk` rows at a time,
        each pass checkpointed under autograd, the outputs joined (None stays None)."""
        b = xs[0].shape[0]
        n = self.record_chunk
        if n <= 0 or b <= n:
            return fn(*xs)
        parts: list[tuple[torch.Tensor | None, ...]] = []
        for i in range(0, b, n):
            sl = tuple(x[i:i + n] for x in xs)
            if torch.is_grad_enabled():
                out = checkpoint(fn, *sl, use_reentrant=False)
                parts.append(cast(tuple[torch.Tensor | None, ...], out))
            else:
                parts.append(fn(*sl))
        return tuple(None if p[0] is None else torch.cat([cast(torch.Tensor, q[k]) for q in parts])
                     for k, p in enumerate(zip(*parts)))

    def _summary_part(self, obs: torch.Tensor, board_raw: torch.Tensor, card_raw: torch.Tensor, glob: torch.Tensor
                      ) -> tuple[torch.Tensor | None, ...]:
        """The bounded form's main path on these rows (`_summary_path`), its record tokens included."""
        return self._summary_path(board_raw, card_raw, glob, self._record_tokens(obs), obs.shape[0])

    def _read_in_part(self, obs: torch.Tensor, board_raw: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """The record's read-ins on these rows (`_record_read_ins`), the modest form's tokens included."""
        rec = self._record_tokens(obs) if self.record_enc is not None else None
        return self._record_read_ins(obs, board_raw, rec, obs.shape[0])

    def _record_autocast(self, obs: torch.Tensor) -> Any:
        """bf16 on the GPU for the record's attention, as the token path (its outputs re-enter fp32); fp32 elsewhere."""
        return torch.autocast(device_type=obs.device.type, dtype=torch.bfloat16, enabled=obs.is_cuda)

    def _record_tokens(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The record's tokens (B, 1 + L, record_dim), float32, and their validity (B, 1 + L) bool."""
        assert self.record_enc is not None
        block = obs[:, self.RECORD_OFFSET:self.RECORD_OFFSET + RECORD_WIDTH]
        with self._record_autocast(obs):
            x, valid = self.record_enc(block, static_routing())
        return x.to(obs.dtype), valid

    def _summary_path(self, board_raw: torch.Tensor, card_raw: torch.Tensor, glob: torch.Tensor,
                      rec: tuple[torch.Tensor, torch.Tensor], b: int
                      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The bounded form: (the summary tokens (B, S, r), each country's read of them (B, 84, r), each card's
        (B, 110, r)). Inputs: a token per country (its row and identity), per card, the globals, and the record's."""
        enc = self.record_enc
        assert enc is not None
        with self._record_autocast(board_raw):
            countries = self.sum_country_in(board_raw.view(b, 84, self.row_features)) + enc.embed.country_id[:84]
            cards = self.sum_card_in(card_raw.view(b, 110, self.card_features)) + enc.embed.card_id[1:]
            inputs = torch.cat([countries, cards, self.sum_global_in(glob).unsqueeze(1), rec[0].to(countries.dtype)],
                               dim=1)
            valid = torch.cat([rec[1].new_ones(b, 84 + 110 + 1), rec[1]], dim=1)
            summ = self.sum_tokens.unsqueeze(0).expand(b, -1, -1).to(inputs.dtype)
            for read in self.sum_reads:
                summ = read(summ, inputs, valid)
            every = summ.new_ones(b, summ.shape[1], dtype=torch.bool)
            for blk in self.sum_blocks:
                summ = blk(summ, every)
            summ = self.sum_norm(summ)
            tok_country = self.sum_country_read(countries, summ, every)
            tok_cards = self.sum_card_read(cards, summ, every)
        dt = board_raw.dtype
        return summ.to(dt), tok_country.to(dt), tok_cards.to(dt)

    def _record_read_ins(self, obs: torch.Tensor, board_raw: torch.Tensor,
                         rec: tuple[torch.Tensor, torch.Tensor] | None, b: int
                         ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """(the trunk's record read-in (B, hidden), the per-country head's (B, 84, k)), each None where the network
        reads none: the modest form's queries and cross-attention, the scatter's blocks, the GRU's states. Every
        read-in ends in a zero-initialised Linear."""
        trunk: torch.Tensor | None = None
        country: torch.Tensor | None = None
        dt = board_raw.dtype
        static = static_routing()
        if self.rec_trunk_read is not None and self.rec_queries is not None and self.rec_trunk_out is not None:
            assert rec is not None
            with self._record_autocast(obs):
                q = self.rec_queries.unsqueeze(0).expand(b, -1, -1).to(rec[0].dtype)
                read = self.rec_trunk_read(q, rec[0], rec[1]).reshape(b, -1)
            trunk = self.rec_trunk_out(read.to(dt))
        if self.rec_country_read is not None and self.rec_country_q is not None and self.rec_country_out is not None:
            enc = self.record_enc
            assert enc is not None and rec is not None
            rows = board_raw.view(b, 84, self.row_features)
            with self._record_autocast(rows):
                q = self.rec_country_q(rows) + enc.embed.country_id[:84]
                r = self.rec_country_read(q, rec[0].to(q.dtype), rec[1])
            country = self.rec_country_out(r.to(dt))
        block = obs[:, self.RECORD_OFFSET:self.RECORD_OFFSET + RECORD_WIDTH]
        if self.rec_scatter is not None:
            countries, cards, glob = self.rec_scatter(block, static)
            parts = torch.cat([self.rec_scatter_country(countries.reshape(b, -1)),
                               self.rec_scatter_card(cards.reshape(b, -1)), self.rec_scatter_global(glob)], dim=-1)
            trunk = self.rec_scatter_out(parts)
            if self.rec_scatter_head is not None:
                country = self.rec_scatter_head(countries)
        if self.rec_gru is not None:
            final, steps, _present, where = self.rec_gru(block, static)
            trunk = self.rec_gru_out(final)
            if self.rec_gru_head is not None:
                n, d = steps.shape[1], steps.shape[2]
                rows_ = steps.new_zeros(b, 85, d).scatter_add_(1, where.unsqueeze(-1).expand(b, n, d), steps)
                country = self.rec_gru_head(rows_[:, :84])
        return trunk, country

    @torch.no_grad()
    def project_weights(self) -> None:
        """The sphere trunk's weight rows back to unit norm (no-op without one); run after every optimiser step."""
        if self.sphere is not None:
            self.sphere.project()
        if self.ussr_net is not None:
            self.ussr_net.project_weights()

    def extract_features(self, obs: torch.Tensor, return_attn_weights: bool = False):
        if self.ussr_net is not None:
            # Each row's trunk from its side's network; the attention maps of two networks are not one map.
            if return_attn_weights:
                raise ValueError("a --ladder-side-nets network has two trunks; it returns no single attention map")
            return self._routed(obs, None, lambda n, o, _m: n._encode(o)[0])
        h, attn, _tokens = self._encode(obs)
        if return_attn_weights:
            return h, attn
        return h


def _forward_one(net: LadderNet, obs: torch.Tensor, mask: torch.Tensor | None) -> Any:
    return ColdWarNetV2.forward(net, obs, mask)


def _forward_with_risk_one(net: LadderNet, obs: torch.Tensor, mask: torch.Tensor | None) -> Any:
    return ColdWarNetV2.forward_with_risk(net, obs, mask)


def _forward_with_value_logits_one(net: LadderNet, obs: torch.Tensor, mask: torch.Tensor | None) -> Any:
    return ColdWarNetV2.forward_with_value_logits(net, obs, mask)


def _forward_value_one(net: LadderNet, obs: torch.Tensor, _mask: torch.Tensor | None) -> Any:
    return ColdWarNetV2.forward_value(net, obs)


def _defcon_risk_one(net: LadderNet, obs: torch.Tensor, _mask: torch.Tensor | None) -> Any:
    h, _attn, _tokens = net._encode(obs)
    ctx, h, _tokens = net._heads_in(h, None)
    with ctx:
        return net._per_side(obs, lambda s, h_, _t, _m: torch.sigmoid(net._hd("defcon_risk_head", s)(h_)), h)


#: The one-network implementation of each forward a side-split network's caller may run per side (`side_forward`), by
#: the name of the LadderNet method it implements.
SIDE_ROW_FNS: Dict[str, RowFn] = {"forward": _forward_one, "forward_with_risk": _forward_with_risk_one,
                                  "forward_with_value_logits": _forward_with_value_logits_one,
                                  "forward_value": _forward_value_one}


#: Slots 0..7 of a card row are the location one-hot; 8..13 are ops, rel_side, era, one_time,
#: is_scoring and ACTIVE_CARD. The split is what makes a lookup natural: 8..13 say what a card IS
#: (key material), 0..7 say where it currently is (the value being retrieved).
CARD_LOCATION_SLOTS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)


def _zero_linear(in_width: int, out_width: int) -> nn.Linear:
    """A read-in: a Linear at zero, ADDED to an existing pre-activation, so the network is the one without it."""
    lin = nn.Linear(in_width, out_width)
    nn.init.zeros_(lin.weight)
    nn.init.zeros_(lin.bias)
    return lin


def _mlp(in_width: int, out_width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_width, out_width), nn.LayerNorm(out_width), nn.GELU())


def _agg(tokens: torch.Tensor, how: str) -> torch.Tensor:
    """(B, N, d) -> (B, N*d) keeping position, or (B, 2d) discarding it."""
    if how == "flatten":
        return tokens.reshape(tokens.shape[0], -1)
    return torch.cat([tokens.mean(dim=1), tokens.max(dim=1).values], dim=-1)


def ladder_config_from_state_dict(sd: Dict[str, Any]) -> Dict[str, Any] | None:
    """Recover a rung's configuration from its weights, or None if this is not a LadderNet.

    Checkpoints in this repository are bare state dicts and the architecture is detected by
    weight name, never from a recorded config. That is the stronger contract: a saved config can
    drift from the weights it claims to describe, while shapes cannot.

    **Must be tried before the v2 detection.** `lad_cross_attn.*` contains the substring
    `cross_attn`, so a cross-attention rung matches v2's test and would be rebuilt as a
    ColdWarNetV2 -- loading most tensors, silently dropping the rest, and rating a different
    network than the one that trained.
    """
    if "lad_in.0.weight" in sd:
        input_mode = "flat"
    elif "lad_board_enc.0.weight" in sd:
        input_mode = "entity"
    elif "lad_board.0.weight" in sd or "tok_main.heads_buf" in sd or "sum_tokens" in sd:
        input_mode = "grouped"
    else:
        return None
    token_main = "tok_main.heads_buf" in sd
    summary = "sum_tokens" in sd

    fusion = sd["fusion_in.0.weight"]
    hidden_dim = int(fusion.shape[0])
    blocks = {k.split(".")[1] for k in sd if k.startswith("res_blocks.")}
    ident = sd.get("country_identity.weight")
    pe = sd.get("pe_trunk.weight")

    if input_mode == "flat":
        proj = sd["lad_in.0.weight"]
        in_width = int(proj.shape[1])
        entity_dim, aggregation = 0, "flatten"
    elif token_main or summary:
        proj = None
        in_width = 0
        entity_dim, aggregation = 0, "flatten"
    else:
        proj = sd["lad_board.0.weight"]
        if input_mode == "grouped":
            in_width = int(proj.shape[1]) + int(sd["lad_card.0.weight"].shape[1])
            entity_dim, aggregation = 0, "flatten"
        else:
            entity_dim = int(sd["lad_board_enc.0.weight"].shape[0])
            # 84*d if position was kept, 2*d if mean+max discarded it
            aggregation = "flatten" if int(proj.shape[1]) == 84 * entity_dim else "pool"
            in_width = 0

    drop_static = False
    # P59: a LAST_PLAY network's country rows are 28 slots wide (row_features).
    row_features = ColdWarNetV2.BOARD_FEATURES + (
        LAST_PLAY_COUNTRY if "obs_features" in sd and int(sd["obs_features"]) & LAST_PLAY_BIT else 0)
    if input_mode in ("flat", "grouped"):
        mask = static_input_mask()
        static = int(mask.sum())
        # `flat` reads the whole observation; `grouped` reads only board+card, since the global
        # block goes through `global_proj`. Comparing a grouped width against the full-observation
        # total reported drop_static=False for a run that had it on.
        full = (int(mask.numel()) if input_mode == "flat"
                else 84 * row_features + ColdWarNetV2.CARD_SIZE)
        drop_static = (in_width == full - static) and (in_width != full)

    # The M2-family head axes, all recovered from the weights like everything else here.
    has_country = "pe_country.0.weight" in sd
    has_card = "pe_card.0.weight" in sd
    head_entities = ("both" if has_country and has_card
                     else "country" if has_country
                     else "card" if has_card else "both")
    # With no heads at all the three axes are inert, and the constructor refuses anything but
    # these, so they must be recovered as the canonical values rather than inferred from weights
    # that were never built.
    head_context = pe is not None                      # pe_trunk exists only with a context
    # P22 card lookup. Recovered from shapes like everything else: cl_key exists iff the lookup
    # is built, cl_out is square at heads*dim, and the identity width is cl_key's input minus the
    # six property slots. A saved config could disagree with the weights; shapes cannot.
    cl_key = sd.get("cl_key.weight")
    if cl_key is not None:
        card_lookup = True
        hk = int(sd["cl_out.weight"].shape[0])
        cl_ident = sd.get("cl_identity")
        card_lookup_identity_dim = int(cl_ident.shape[1]) if cl_ident is not None else 0
        # heads*dim is recoverable but not their factorisation: a network off the convention (dim 32) carries its head
        # count (`cl_heads_buf`); one without the buffer is on it.
        if "cl_heads_buf" in sd:
            card_lookup_heads = int(sd["cl_heads_buf"])
            card_lookup_dim = hk // card_lookup_heads
        else:
            card_lookup_dim = conventional_card_lookup_dim(hk)
            card_lookup_heads = hk // card_lookup_dim
    else:
        card_lookup = False
        card_lookup_heads = card_lookup_dim = card_lookup_identity_dim = 0

    identity_dim = int(ident.shape[1]) if ident is not None else 0
    tok_in = sd.get("tok_country_in.weight")
    token_dim = int(tok_in.shape[0]) if tok_in is not None else 0
    token_layers = (len({k.split(".")[2] for k in sd if k.startswith("tok_main.blocks.")}) if token_main
                    else len({k.split(".")[2] for k in sd if k.startswith("tok_enc.layers.")}))
    per_entity_heads = (int(pe.shape[0]) if pe is not None
                        else int(sd["pe_country.0.weight"].shape[0]) if has_country
                        else int(sd["pe_card.0.weight"].shape[0]) if has_card else 0)
    # head_static from the head's input width: token + raw + context, where the raw part is the
    # full slot count or the dynamic remainder.
    head_static = True
    if not (has_country or has_card):
        head_entities, head_context, head_static = "both", True, True
    if has_country or has_card:
        # The identity embedding is in the head's input in every mode: beside the token in flat / grouped, and in the
        # entity encoder's input -- which the head reads raw -- in entity mode (audit M-3.1: leaving it out there
        # misdetected head_static on every entity checkpoint with an identity, and the reload failed).
        tok_w = ((identity_dim + token_dim + (int(sd["sum_tokens"].shape[1]) if summary else 0))
                 if input_mode != "entity" else (entity_dim + identity_dim))
        ctx_w = per_entity_heads if head_context else 0
        if has_country:
            raw_w = int(sd["pe_country.0.weight"].shape[1]) - tok_w - ctx_w
            head_static = raw_w == row_features
        else:
            raw_w = int(sd["pe_card.0.weight"].shape[1]) - tok_w - ctx_w
            head_static = raw_w == ColdWarNetV2.CARD_FEATURES

    return dict(
        input_mode=input_mode,
        aggregation=aggregation,
        entity_dim=entity_dim,
        card_self_attention=any(k.startswith("lad_self_attn.") for k in sd),
        cross_attention=any(k.startswith("lad_cross_attn.") for k in sd),
        per_entity_heads=per_entity_heads,
        head_context=head_context,
        head_static=head_static,
        head_entities=head_entities,
        identity_dim=identity_dim,
        card_lookup=card_lookup,
        card_lookup_heads=card_lookup_heads,
        card_lookup_dim=card_lookup_dim,
        card_lookup_identity_dim=card_lookup_identity_dim,
        token_layers=token_layers,
        token_dim=token_dim,
        drop_static=drop_static,
        hidden_dim=hidden_dim,
        num_res_blocks=len(blocks),
        entity_proj_dim=int(proj.shape[0]) if proj is not None else 0,
        num_attn_heads=(int(sd["num_attn_heads_buf"]) if "num_attn_heads_buf" in sd else DEFAULT_NUM_ATTN_HEADS),
        head_center="pe_center" in sd,
        categorical_value=any(k.startswith("value_dist_head") for k in sd),
        aux_heads=any(k.startswith("aux_own_head.") for k in sd),
        card_aux=any(k.startswith("card_aux_head.") for k in sd),
        opp_legal_aux=any(k.startswith("opp_legal_head.") for k in sd),
        branch_head=any(k.startswith("branch_head_net.") for k in sd),
        play_mode_head=any(k.startswith("play_mode_head_net.") for k in sd),
        obs_features=int(sd["obs_features"]) if "obs_features" in sd else 0,
        **({"logit_cap": float(sd["logit_cap"])} if "logit_cap" in sd else {}),
        **({"trunk_norm": True} if "trunk_norm.weight" in sd else {}),
        **({"res_post_norm": True} if "res_blocks.0.ln_post.weight" in sd else {}),
        **({"sphere_blocks": len({k.split(".")[2] for k in sd if k.startswith("sphere.blocks.")}),
            "sphere_expansion": int(sd["sphere.blocks.0.w1.weight"].shape[0]) // int(sd["sphere.blocks.0.w1.weight"].shape[1])}
           if "sphere.blocks.0.w1.weight" in sd else {}),
        **({"sphere_out_scale": float(sd["sphere.out_scale_buf"])} if "sphere.out_scale_buf" in sd else {}),
        **({"sphere_carry_norm": True} if "sphere.carry_norm_buf" in sd else {}),
        **({"head_norm": True} if any(k.startswith("head_norms.") for k in sd) else {}),
        **({"prior_gain": True} if any(k.startswith("prior_gain_head.") for k in sd) else {}),
        **({"region_attn_dim": int(sd["region_attn.qkv.weight"].shape[0]) // 3,
            "region_attn_heads": int(sd["region_attn.n_heads"])} if "region_attn.qkv.weight" in sd else {}),
        **({"token_main": True, "token_heads": int(sd["tok_main.heads_buf"]),
            "token_mlp_mult": int(sd["tok_main.blocks.0.mlp_card.0.weight"].shape[0]) // token_dim}
           if token_main else {}),
        **({"token_card_memory": int(sd["tok_mem_slots_buf"])} if "tok_mem_slots_buf" in sd else {}),
        **({"token_registers": int(sd["tok_registers"].shape[0])} if "tok_registers" in sd else {}),
        **({"token_readout": "registers"} if "tok_register_readout" in sd else {}),
        **({"macro_influence": True}
           if int(sd["policy_head.3.weight"].shape[0]) > ActionEncoder.BASE_ACTION_SIZE else {}),
        # Per-side parameters: the USSR copy of the heads, or of the whole network, under its own prefix. Every key
        # read above is the US copy's (the plain names), which has the same shape as the USSR one.
        **({"side_heads": True} if any(k.startswith(SIDE_HEADS_COPY + ".") for k in sd) else {}),
        **({"side_nets": True} if any(k.startswith(SIDE_NET_COPY + ".") for k in sd) else {}),
        **({"opp_card_aux": True} if any(k.startswith("opp_card_head.") for k in sd) else {}),
        **({"opp_hand_aux": True} if any(k.startswith("opp_hand_head.") for k in sd) else {}),
        **({"value_temp_inputs": True} if "value_temp.win" in sd else {}),
        **({"level1": level1_config_from_state_dict(sd)} if "level1.tok_main.heads_buf" in sd else {}),
        **_record_config_from_state_dict(sd),
    )


#: The token path's vectors, by attribute name: the identities, the register tokens and the asymmetric layout's empty
#: slot (P66: what --token-no-decay takes out of weight decay, with the token path's norm gains).
TOKEN_VECTORS: Tuple[str, ...] = ("tok_country_id", "tok_card_id", "tok_registers", "tok_empty_slot")


def token_vector_names(model: nn.Module) -> list[str]:
    """The names of the token path's identities, register vectors and RMSNorm gains, in every copy of the network (a
    --ladder-side-nets network's USSR copy under its prefix), in the model's parameter order. Empty without a main token
    path: the A18 path (`tok_enc`) normalises with LayerNorm and is not covered."""
    if not (getattr(model, "token_main", False) or getattr(model, "level1", None) is not None):
        return []
    gains = {f"{n}.gain" for n, m in model.named_modules() if isinstance(m, RMSNorm)}
    return [n for n, _ in model.named_parameters() if n in gains or n.rsplit(".", 1)[-1] in TOKEN_VECTORS]


def level1_config_from_state_dict(sd: Dict[str, Any]) -> Dict[str, int]:
    """P67: a level 1's configuration from its weights (the US copy's keys, `level1.*`)."""
    t = int(sd["level1.tok_country_in.weight"].shape[0])
    reg = sd.get("level1.tok_registers")
    return {"layers": len({k.split(".")[3] for k in sd if k.startswith("level1.tok_main.blocks.")}), "dim": t,
            "heads": int(sd["level1.tok_main.heads_buf"]),
            "mlp_mult": int(sd["level1.tok_main.blocks.0.mlp_card.0.weight"].shape[0]) // t,
            "registers": 0 if reg is None else int(reg.shape[0])}


def level1_kept(net: LadderNet, obs: torch.Tensor) -> torch.Tensor:
    """P67: (B, KEPT) -- level 1's output on each row's observation (the plain width), each row through its own side's
    network under --ladder-side-nets."""
    if net.level1 is None:
        raise ValueError("this network has no level 1")
    return net._routed(obs, None, _level1_one)


def _level1_one(net: LadderNet, obs: torch.Tensor, _mask: torch.Tensor | None) -> torch.Tensor:
    assert net.level1 is not None
    return net.level1(*net._split_input(obs))


def kept_width(net: nn.Module) -> int:
    """The floats of level 1's kept output (a side and an env) of a P67 network; 0 without level 1."""
    l1 = getattr(net, "level1", None)
    return int(l1.kept_width) if isinstance(l1, Level1) else 0


def level1_columns(net: nn.Module) -> int:
    """The columns a P67 network reads after the observation -- the kept output, then its age; 0 without level 1."""
    l1 = getattr(net, "level1", None)
    return int(l1.input_width) if isinstance(l1, Level1) else 0


def grow_level1(plain_state: Dict[str, Any], level1: Dict[str, int], seed: int = 0) -> LadderNet:
    """P67: a plain LadderNet's state (A53's, say) as a network with level 1: every plain key loads unchanged and level 1
    starts fresh with its read-ins at zero, so the result computes exactly what the plain network did."""
    cfg = ladder_config_from_state_dict(plain_state)
    if cfg is None:
        raise ValueError("not a LadderNet state")
    if "level1" in cfg:
        raise ValueError("the state already has a level 1")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        net = LadderNet(**cfg, level1=dict(level1))
    missing, unexpected = net.load_state_dict(plain_state, strict=False)
    if unexpected or any(".level1." not in f".{k}" for k in missing):
        raise ValueError(f"the plain state does not map onto the network: missing {missing[:4]}, unexpected "
                         f"{unexpected[:4]}")
    return net


def _record_config_from_state_dict(sd: Dict[str, Any]) -> Dict[str, Any]:
    """P65's record readers, from their weights (the head count from `record_enc.heads_buf`)."""
    if "rec_scatter.tail.weight" in sd:
        return {"record_scatter_dim": int(sd["rec_scatter.tail.weight"].shape[0]),
                "record_scatter_proj": int(sd["rec_scatter_global.0.weight"].shape[0])}
    if "rec_gru.tail.weight" in sd:
        return {"record_gru_dim": int(sd["rec_gru.tail.weight"].shape[0]),
                "record_gru_scatter": "rec_gru_head.weight" in sd}
    if "record_enc.heads_buf" not in sd:
        return {}
    layers = len({k.split(".")[2] for k in sd if k.startswith("record_enc.blocks.")})
    out: Dict[str, Any] = {"record_layers": layers, "record_dim": int(sd["record_enc.turn_token"].shape[0]),
                           "record_heads": int(sd["record_enc.heads_buf"])}
    if "sum_tokens" in sd:
        out.update(summary_tokens=int(sd["sum_tokens"].shape[0]),
                   summary_reads=len({k.split(".")[1] for k in sd if k.startswith("sum_reads.")}),
                   summary_rounds=len({k.split(".")[1] for k in sd if k.startswith("sum_blocks.")}))
    else:
        out.update(record_queries=int(sd["rec_queries"].shape[0]) if "rec_queries" in sd else 0,
                   record_country_read="rec_country_out.weight" in sd)
    return out

def create_ladder_net(device: torch.device | str, **config: Any) -> LadderNet:
    """Build a rung. Every structural axis must be named; see `LadderNet`."""
    dev = torch.device(device) if isinstance(device, str) else device
    return LadderNet(**config).to(dev)
