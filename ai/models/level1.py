"""P67's level 1 (research/plans/P67_two_level_network.md): P66's token transformer, run once a card play.

A LadderNet built with `level1={...}` (--level1-*) owns one of these per side network. It reads a side's observation at
that side's level-1 points (ai/training/two_level.py: every action-round card choice, every headline choice, a side's
first setup placement and its first decision once both headlines are revealed) and returns what the side keeps until
its next level-1 point, already in the form level 2 adds it:

* the global token and the R register tokens (1 + R tokens of width t), through `readin_global` into the fusion
  layer's pre-activation (the plain network's hidden width);
* each country's token, through `readin_country` into the per-country head's first-layer pre-activation (its width k).

The two read-ins are linear and start at zero, so a network with level 1 computes, at initialisation, exactly what the
same network without it does (`LadderNet` with zero kept columns is the plain network bit for bit). What is kept is the
read-ins' image of the tokens -- hidden + 84 k floats (6,336 for A53's 960 / 64) -- rather than the (1 + R + 84) t
token values: the same function (the read-ins are linear), fewer floats held a side and an env. Nothing of the card
tokens is kept. The token path is P66's: identities, registers, pre-RMSNorm blocks with an MLP per token type, optional
chunked passes, compiled blocks and a precision setting (--ladder-token-precision), run-time attributes as on LadderNet.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from ai.models.token_transformer import TokenTransformer

#: The configuration keys of a level 1 (LadderNet's `level1` dict), all required.
LEVEL1_KEYS = ("layers", "dim", "heads", "mlp_mult", "registers")
#: The kept output's age, three floats after it in level 2's input (owner, 2026-12-21; ai/training/two_level.py
#: `kept_age`): whether anything but the side's own decisions may have changed the game since the pass, and the side's
#: own and the opponent's decisions since it, each capped at AGE_CAP and divided by it. Zero at a level-1 point.
AGE_WIDTH = 3
AGE_CAP = 12


def _bf16(precision: str, x: torch.Tensor) -> bool:
    if precision == "auto":
        return bool(x.is_cuda)
    if precision not in ("bf16", "fp32"):
        raise ValueError(f"token precision must be auto, bf16 or fp32; got {precision!r}")
    return precision == "bf16"


class Level1(nn.Module):
    def __init__(self, cfg: Dict[str, int], row_features: int, card_features: int, global_size: int,
                 hidden: int, head_width: int) -> None:
        super().__init__()
        missing = [k for k in LEVEL1_KEYS if k not in cfg]
        if missing:
            raise ValueError(f"a level-1 configuration needs {LEVEL1_KEYS}; missing {missing}")
        unknown = sorted(set(cfg) - set(LEVEL1_KEYS))
        if unknown:
            raise ValueError(f"unknown level-1 settings {unknown}")
        t, r = int(cfg["dim"]), int(cfg["registers"])
        if t <= 0 or int(cfg["layers"]) <= 0:
            raise ValueError(f"level 1 needs a positive width and depth, got {cfg}")
        self.cfg = {k: int(cfg[k]) for k in LEVEL1_KEYS}
        self.row_features, self.card_features = int(row_features), int(card_features)
        self.dim, self.registers = t, r
        self.hidden, self.head_width = int(hidden), int(head_width)
        self.tok_country_in = nn.Linear(self.row_features, t)
        self.tok_card_in = nn.Linear(self.card_features, t)
        self.tok_global_in = nn.Linear(int(global_size), t)
        self.tok_country_id = nn.Parameter(torch.randn(84, t) * 0.02)
        self.tok_card_id = nn.Parameter(torch.randn(110, t) * 0.02)
        self.tok_registers: nn.Parameter | None = nn.Parameter(torch.randn(r, t) * 0.02) if r else None
        self.tok_main = TokenTransformer(t, int(cfg["layers"]), int(cfg["heads"]), int(cfg["mlp_mult"]),
                                         registers=r)
        # The read-ins, zero at the start: level 2 then computes exactly what it does without level 1.
        self.readin_global = nn.Linear((1 + r) * t, self.hidden, bias=False)
        self.readin_country = nn.Linear(t, self.head_width, bias=False)
        nn.init.zeros_(self.readin_global.weight)
        nn.init.zeros_(self.readin_country.weight)
        #: The age's read-in into the fusion's pre-activation, zero at the start like the others.
        self.readin_age = nn.Linear(AGE_WIDTH, self.hidden, bias=False)
        nn.init.zeros_(self.readin_age.weight)
        #: Rows per checkpointed pass (as LadderNet.token_chunk) and the arithmetic (as LadderNet.token_precision):
        #: run-time settings, not configuration.
        self.token_chunk = 0
        self.token_precision = "auto"
        #: --level1-skip-unread: the last block computes the tokens the read-ins take (global, registers, countries), not
        #: the 110 cards' outputs nothing reads: the same function and gradient up to rounding, less work.
        self.skip_unread = False
        #: How the steps behind the age's first number were counted in this network's training (ai/training/two_level.py
        #: AGE_COUNTS), from its run's record; None: not known, and it is then not played.
        self.age_count: str | None = None

    @property
    def kept_width(self) -> int:
        """Floats kept a side and an env: the fusion's addend, then 84 per-country head addends."""
        return self.hidden + 84 * self.head_width

    @property
    def input_width(self) -> int:
        """The columns level 2 reads after the observation: the kept output, then its age."""
        return self.kept_width + AGE_WIDTH

    def tokens(self, board_raw: torch.Tensor, card_raw: torch.Tensor, glob: torch.Tensor) -> torch.Tensor:
        """(B, 1 + R + 84 + 110, t): the global token, the registers, the countries, the cards after the blocks (the cards
        left out under `skip_unread`)."""
        n = self.token_chunk
        b = board_raw.shape[0]
        if n <= 0 or b <= n:
            return self._pass(board_raw, card_raw, glob)
        parts = []
        for i in range(0, b, n):
            args = (board_raw[i:i + n], card_raw[i:i + n], glob[i:i + n])
            if torch.is_grad_enabled():
                out = checkpoint(self._pass, *args, use_reentrant=False)
                assert isinstance(out, torch.Tensor)
                parts.append(out)
            else:
                parts.append(self._pass(*args))
        return torch.cat(parts)

    def _pass(self, board_raw: torch.Tensor, card_raw: torch.Tensor, glob: torch.Tensor) -> torch.Tensor:
        b = board_raw.shape[0]
        with torch.autocast(device_type=board_raw.device.type, dtype=torch.bfloat16,
                            enabled=_bf16(self.token_precision, board_raw)):
            c = self.tok_country_in(board_raw.view(b, 84, self.row_features)) + self.tok_country_id
            k = self.tok_card_in(card_raw.view(b, 110, self.card_features)) + self.tok_card_id
            g = self.tok_global_in(glob).unsqueeze(1)
            if self.tok_registers is not None:
                g = torch.cat([g, self.tok_registers.unsqueeze(0).expand(b, -1, -1)], dim=1)
            out = self.tok_main(torch.cat([g, c, k], dim=1),
                                read=1 + self.registers + 84 if self.skip_unread else None)
        return out.to(board_raw.dtype)          # out of bf16 (when autocast ran) into the input's precision

    def forward(self, board_raw: torch.Tensor, card_raw: torch.Tensor, glob: torch.Tensor) -> torch.Tensor:
        """(B, kept_width): the fusion's addend (hidden), then each country's head addend (84 x k), flattened."""
        out = self.tokens(board_raw, card_raw, glob)
        b, lead = out.shape[0], 1 + self.registers
        g = self.readin_global(out[:, :lead].reshape(b, lead * self.dim))
        c = self.readin_country(out[:, lead:lead + 84])
        return torch.cat([g, c.reshape(b, 84 * self.head_width)], dim=1)
