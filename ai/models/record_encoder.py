"""P65: the turn record (obs_features bit 17, TURN_RECORD) as tokens, and the attention that reads them.

The engine writes the turn's public micro-actions as 192 rows of 14 floats, then the count / 192 and the overflow flag
(engine/AGENTS.md section 29; engine/src/observation.cpp): per row present; who (+1 the observer, -1 the opponent, 0
nobody); the decision type, primary, secondary, flags and card being resolved as raw integers; the country (-1 none);
the observer's and the opponent's influence there before and after (/ 10); DEFCON after / 5; VP after / 20 from the
observer's side. Identities are embedded, never read as numbers.

* `RecordEmbed` -- one token per entry: the sum of the embeddings of who, (decision type, primary) jointly, secondary,
  flags, the card resolved, the country, a learned position (the order matters: owner, 2026-12-14), and a linear map of
  the six raw numbers. The primary is a card for SELECT_CARD and a country for POINT_NODE, so those primaries also add
  the card / country table's row: one identity table each, shared with the entries' card and country fields and with
  the readers' queries (`RecordEncoder.country_id`), so attention can match an entry to the country that asks. A
  leading learned "turn" token (with the count and the overflow flag) is always present, so a reader never attends
  over nothing.
* `RecordEncoder` -- the embedding and `layers` pre-RMSNorm self-attention blocks over the entries, padding masked.
* `CrossRead` -- queries attending over a token set (padding masked), pre-norm, residual, with an MLP.

Length: the entries are cut to the batch's longest record rounded up to 16 (the same function: padding is masked);
under static shapes (`static`: torch.compile, CUDA graphs, export) all 192 -- unless the encoder is given a fixed
`bucket` (P65 G1, the cost of a shorter static shape): then always `bucket` entries, static or not, and a record
longer than that is cut to its first `bucket` entries with the overflow flag set, as the engine's own record does past
its 192 (the count then reads `bucket`). Not configuration: an attribute set by whoever runs the network
(`set_record_bucket`), like the token path's chunk.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ai.models.token_transformer import RMSNorm

RECORD_ROWS = 192
RECORD_FIELDS = 14
RECORD_WIDTH = RECORD_ROWS * RECORD_FIELDS + 2
#: DecisionType values (engine/include/ts/micro_action.hpp): the primaries that name a card / a country.
DT_SELECT_CARD = 1
DT_POINT_NODE = 5
#: Rows rounded up to this many when cut to the batch's longest record.
LENGTH_STEP = 16
NO_COUNTRY = 84


def record_length(count_max: int, static: bool, bucket: int = 0) -> int:
    """Entries read for a batch whose longest record has `count_max` entries (`bucket` > 0: always that many)."""
    if bucket:
        return int(bucket)
    if static:
        return RECORD_ROWS
    return min(RECORD_ROWS, max(LENGTH_STEP, int(math.ceil(max(0, count_max) / LENGTH_STEP)) * LENGTH_STEP))


class Attention(nn.Module):
    """Multi-head attention of queries over keys/values, with a key padding mask (B, Lk) bool, True = attend."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"record width {dim} is not divisible by {heads} heads")
        self.heads = int(heads)
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, xq: torch.Tensor, xkv: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        b, nq, d = xq.shape
        nk = xkv.shape[1]
        h = self.heads
        q = self.q(xq).view(b, nq, h, d // h).transpose(1, 2)
        k, v = self.kv(xkv).chunk(2, dim=-1)
        k = k.reshape(b, nk, h, d // h).transpose(1, 2)
        v = v.reshape(b, nk, h, d // h).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
        return self.out(a.transpose(1, 2).reshape(b, nq, d))


class Block(nn.Module):
    """A pre-RMSNorm self-attention block with a 2x MLP."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm_attn = RMSNorm(dim)
        self.attn = Attention(dim, heads)
        self.norm_mlp = RMSNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        y = self.norm_attn(x)
        x = x + self.attn(y, y, valid)
        return x + self.mlp(self.norm_mlp(x))


class CrossRead(nn.Module):
    """Queries reading a token set: q + Attn(norm(q), norm(kv)), then + MLP(norm(.))."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.norm_q = RMSNorm(dim)
        self.norm_kv = RMSNorm(dim)
        self.attn = Attention(dim, heads)
        self.norm_mlp = RMSNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, q: torch.Tensor, kv: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        x = q + self.attn(self.norm_q(q), self.norm_kv(kv), valid)
        return x + self.mlp(self.norm_mlp(x))


class EntryEmbed(nn.Module):
    """One token per entry (B, n, dim): the sum of the embeddings of who, (decision type, primary) jointly, secondary,
    flags, the card resolved, the country, the learned position, and a linear map of the six raw numbers; a card / a
    country primary also adds its identity row (the same tables). Also returns, per entry, the country it points at
    (`NO_COUNTRY`: none), the card it names (a SELECT_CARD primary; 0: none) and the card it resolves (0: none) -- where
    the scatter reader puts it."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        d = int(dim)
        self.country_id = nn.Parameter(torch.randn(NO_COUNTRY + 1, d) * 0.02)   # 84: no country
        self.card_id = nn.Parameter(torch.randn(111, d) * 0.02)                 # 0: no card
        self.who = nn.Embedding(3, d)
        self.dt_primary = nn.Embedding(8 * 256, d)
        self.secondary = nn.Embedding(8, d)
        self.flags = nn.Embedding(8, d)
        self.position = nn.Parameter(torch.randn(RECORD_ROWS, d) * 0.02)
        self.numbers = nn.Linear(6, d)
        for emb in (self.who, self.dt_primary, self.secondary, self.flags):
            nn.init.normal_(emb.weight, std=0.02)

    def forward(self, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(tokens (B, n, d) -- zero where absent --, present (B, n) bool, country (B, n), named card, resolved card)."""
        n = rows.shape[1]
        ids = torch.round(rows[..., :8]).long()
        present = rows[..., 0] > 0.5
        who = (ids[..., 1] + 1).clamp(0, 2)
        dt = ids[..., 2].clamp(0, 7)
        primary = ids[..., 3].clamp(0, 255)
        card = ids[..., 6].clamp(0, 110)
        country = torch.where(ids[..., 7] < 0, torch.full_like(ids[..., 7], NO_COUNTRY), ids[..., 7].clamp(0, 83))
        x = (self.who(who) + self.dt_primary(dt * 256 + primary) + self.secondary(ids[..., 4].clamp(0, 7))
             + self.flags((ids[..., 5] >> 5).clamp(0, 7)) + self.card_id[card] + self.country_id[country]
             + self.position[:n].unsqueeze(0) + self.numbers(rows[..., 8:14]))
        is_card = (dt == DT_SELECT_CARD) & (primary >= 1) & (primary <= 110)
        is_country = (dt == DT_POINT_NODE) & (primary < 84)
        x = x + torch.where(is_card.unsqueeze(-1), self.card_id[primary.clamp(0, 110)], torch.zeros_like(x))
        x = x + torch.where(is_country.unsqueeze(-1), self.country_id[primary.clamp(0, 83)], torch.zeros_like(x))
        named = torch.where(is_card, primary, torch.zeros_like(primary))
        x = x * present.unsqueeze(-1).to(x.dtype)
        absent = ~present
        return (x, present, country.masked_fill(absent, NO_COUNTRY), named.masked_fill(absent, 0),
                card.masked_fill(absent, 0))


class RecordReader(nn.Module):
    """A reader of the record block: the entries it reads (`bucket`; module docstring) and the tail (count, overflow)
    as the engine's own full record shows it when the bucket cuts."""

    def __init__(self) -> None:
        super().__init__()
        #: A fixed number of entries read (0: the batch's longest, or all 192 under static shapes); module docstring.
        self.bucket = 0

    def entries(self, block: torch.Tensor, static: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """(rows (B, n, RECORD_FIELDS), tail (B, 2): the count / 192 and the overflow flag after any cut)."""
        b = block.shape[0]
        count = block[:, RECORD_ROWS * RECORD_FIELDS] * RECORD_ROWS
        if self.bucket:
            n = record_length(0, static, self.bucket)
        else:
            n = record_length(int(torch.round(count.max()).item()) if (b and not static) else RECORD_ROWS, static)
        rows = block[:, :RECORD_ROWS * RECORD_FIELDS].view(b, RECORD_ROWS, RECORD_FIELDS)[:, :n]
        tail = block[:, RECORD_ROWS * RECORD_FIELDS:RECORD_WIDTH]
        if self.bucket and n < RECORD_ROWS:
            # Cut at the bucket: the record reads as the engine's does when full -- its count the cap, overflow set.
            cut = (count > n + 0.5).unsqueeze(1)
            capped = torch.stack([torch.full_like(count, n / RECORD_ROWS), torch.ones_like(count)], dim=1)
            tail = torch.where(cut, capped, tail)
        return rows, tail


class RecordEncoder(RecordReader):
    """The record block (B, RECORD_WIDTH) -> (tokens (B, 1 + L, dim), valid (B, 1 + L) bool): the turn token, then the
    entries, through `layers` blocks (0: the embeddings alone, normalised)."""

    def __init__(self, dim: int, layers: int, heads: int) -> None:
        super().__init__()
        d = int(dim)
        self.dim = d
        self.embed = EntryEmbed(d)
        self.turn_token = nn.Parameter(torch.randn(d) * 0.02)
        self.turn_numbers = nn.Linear(2, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(int(layers)))
        self.norm = RMSNorm(d)
        # The head count leaves no shape of its own: kept in the weights for the configuration's recovery.
        self.register_buffer("heads_buf", torch.tensor(int(heads), dtype=torch.int64))

    def forward(self, block: torch.Tensor, static: bool) -> tuple[torch.Tensor, torch.Tensor]:
        b = block.shape[0]
        rows, tail = self.entries(block, static)
        x, present, _country, _named, _card = self.embed(rows)
        turn = (self.turn_token + self.turn_numbers(tail)).unsqueeze(1)
        x = torch.cat([turn, x], dim=1)
        valid = torch.cat([present.new_ones(b, 1), present], dim=1)
        for blk in self.blocks:
            x = blk(x, valid)
        return self.norm(x), valid


class RecordScatter(RecordReader):
    """(v), no attention: each entry's token through a small MLP, then SUMMED into the row of the country it points at
    (84 x dim), into the rows of the card it names and the card it resolves (110 x dim; once when they are the same),
    and into a global row when it points at neither (plus the tail's two numbers). Order reaches a row only through the
    position embedding inside each entry; the cost is linear in the entries. Sums, never means."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        d = int(dim)
        self.embed = EntryEmbed(d)
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.tail = nn.Linear(2, d)

    def forward(self, block: torch.Tensor, static: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(countries (B, 84, d), cards (B, 110, d), global (B, d))."""
        rows, tail = self.entries(block, static)
        x, present, country, named, card = self.embed(rows)
        y = self.mlp(x) * present.unsqueeze(-1).to(x.dtype)
        b, n, d = y.shape
        countries = y.new_zeros(b, NO_COUNTRY + 1, d).scatter_add_(1, country.unsqueeze(-1).expand(b, n, d), y)
        cards = y.new_zeros(b, 111, d).scatter_add_(1, named.unsqueeze(-1).expand(b, n, d), y)
        other = (card != named).unsqueeze(-1).to(y.dtype)
        cards = cards.scatter_add_(1, card.unsqueeze(-1).expand(b, n, d), y * other)
        neither = ((country == NO_COUNTRY) & (named == 0) & (card == 0)).unsqueeze(-1).to(y.dtype)
        glob = (y * neither).sum(1) + self.tail(tail)
        return countries[:, :NO_COUNTRY], cards[:, 1:], glob


class RecordGRU(RecordReader):
    """(vi), recurrent: a single-layer GRU over the entries in order; the state after the last present entry (the
    initial zero state for an empty record), and every step's state.

    Two implementations of one function from one set of weights (an `nn.GRU`'s layout, held as plain parameters: dynamo
    refuses to trace through an `nn.GRU` module at all, even for its weights): the GRU kernel (`torch._VF.gru`, cuDNN on
    the GPU) over the padded sequence, whose output at the last present entry IS the unpadded sequence's final state
    (the record's entries are a prefix: a step's output depends on the entries up to it only); and a cell loop,
    h <- present ? cell(x, h) : h, of plain matmuls and pointwise ops -- what a CUDA-graph capture, torch.compile or an
    export takes (`static`, i.e. `static_routing`), and `loop = True` forces it."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        d = int(dim)
        self.embed = EntryEmbed(d)
        # nn.GRU's own initialisation (uniform in +-1/sqrt(d)), kept as plain parameters.
        k = 1.0 / math.sqrt(d)
        self.weight_ih = nn.Parameter(torch.empty(3 * d, d).uniform_(-k, k))
        self.weight_hh = nn.Parameter(torch.empty(3 * d, d).uniform_(-k, k))
        self.bias_ih = nn.Parameter(torch.empty(3 * d).uniform_(-k, k))
        self.bias_hh = nn.Parameter(torch.empty(3 * d).uniform_(-k, k))
        self.tail = nn.Linear(2, d)
        self.loop = False

    def _cell_loop(self, x: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        w_ih, w_hh, b_ih, b_hh = self.weight_ih, self.weight_hh, self.bias_ih, self.bias_hh
        b, n, d = x.shape
        gi_all = F.linear(x, w_ih, b_ih)                       # (B, n, 3d): the input part of every step at once
        h = x.new_zeros(b, d)
        out = []
        for t in range(n):
            gi = gi_all[:, t]
            gh = F.linear(h, w_hh, b_hh)
            r = torch.sigmoid(gi[:, :d] + gh[:, :d])
            z = torch.sigmoid(gi[:, d:2 * d] + gh[:, d:2 * d])
            c = torch.tanh(gi[:, 2 * d:] + r * gh[:, 2 * d:])
            h = torch.where(present[:, t:t + 1], (1 - z) * c + z * h, h)
            out.append(h)
        return torch.stack(out, dim=1)

    def kernel(self, x: torch.Tensor) -> torch.Tensor:
        """Every step's state (B, n, d) over the whole padded sequence, by the GRU kernel."""
        h0 = x.new_zeros(1, x.shape[0], x.shape[2])
        out, _h = torch._VF.gru(x, h0, [self.weight_ih, self.weight_hh, self.bias_ih, self.bias_hh], True, 1, 0.0,
                                self.training, False, True)
        return out

    def forward(self, block: torch.Tensor, static: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(final state (B, d) with the tail's map added, every step's state (B, n, d) -- zero where absent --,
        present (B, n), country (B, n))."""
        rows, tail = self.entries(block, static)
        x, present, country, _named, _card = self.embed(rows)
        b, n, d = x.shape
        if self.loop or static:
            steps = self._cell_loop(x, present)
        else:
            steps = self.kernel(x)
        last = (present.sum(1) - 1).clamp(min=0)
        final = steps.gather(1, last.view(b, 1, 1).expand(b, 1, d)).squeeze(1)
        final = final * (present.sum(1) > 0).unsqueeze(-1).to(final.dtype)       # an empty record: the zero state
        steps = steps * present.unsqueeze(-1).to(steps.dtype)
        return final + self.tail(tail), steps, present, country


def set_record_bucket(model: nn.Module, bucket: int) -> int:
    """Every record reader in `model` (each side's) reads `bucket` entries (0: the default); returns how many."""
    if bucket < 0 or bucket > RECORD_ROWS:
        raise ValueError(f"a record bucket is 0..{RECORD_ROWS}, got {bucket}")
    n = 0
    for m in model.modules():
        if isinstance(m, RecordReader):
            m.bucket = int(bucket)
            n += 1
    return n


def set_record_gru_loop(model: nn.Module, loop: bool) -> int:
    """Every recurrent record reader in `model` runs its cell loop (True) or the GRU kernel where shapes are dynamic
    (False, the default); returns how many."""
    n = 0
    for m in model.modules():
        if isinstance(m, RecordGRU):
            m.loop = bool(loop)
            n += 1
    return n


def set_record_chunk(model: nn.Module, rows: int) -> int:
    """Every network in `model` (each side's) runs its record reader `rows` rows at a time, checkpointed under autograd
    (0: one pass; LadderNet.record_chunk); returns how many networks."""
    if rows < 0:
        raise ValueError(f"a record chunk is a row count, got {rows}")
    n = 0
    for m in model.modules():
        if hasattr(m, "record_chunk"):
            setattr(m, "record_chunk", int(rows))
            n += 1
    return n
