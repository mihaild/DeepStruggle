"""P59's second arm (owner, 2026-11-29): two training-only heads about the opponent -- P41's J2 and J3.

No observation changes and the policy reads nothing new: each head reads the trunk and is trained by its own loss,
added to the update's at a weight.

* **The opponent's next card play** (`--aux-opp-card`, J2): at a card choice (a headline choice, or the phasing
  side's card choice on the round's own frame: `last_play::opens_card_play`), the card the opponent plays at its next
  card choice -- cross-entropy over the 110 cards against the rollout's own record. A row whose opponent makes no
  card choice later in the same game within the rollout (the game ends, the rollout ends, the opponent passes) has no
  target and is masked.
* **The opponent's hand** (`--aux-opp-hand`, J3): for every card the decider has not seen (the observation's
  DECK_OR_HIDDEN slot: the deck and the opponent's unseen cards, P33f's pool), whether the opponent holds it -- the true
  hand, read from the engine (`VectorizedBatchRunner.get_opponent_targets_into`), a training target only. The head is a
  correction to the logit of hand size / pool size (P33f's prior), so it starts at the prior; its log loss per pool card
  is logged beside the prior's on the same rows, against P33f's references (the prior 0.3914, the public probe 0.3780).

Both losses are taken on the learner's rows, each row through its own side's network (`LadderNet._routed`); under
--side-independent-update each side's loss is the mean over its own rows (`side_mean`), so each side's head learns
from its own rows alone, and the update clips each network on its own.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

#: Where the card rows start in the observation and how wide each is; slot 0 is DECK_OR_HIDDEN
#: (engine/include/ts/game_state.hpp, card_slots).
CARD_OFFSET = 84 * 26
CARD_FEATURES = 14
#: P33f's reference log losses per hidden-pool card (research/log/P33_diagnostics.md): the prior, hand size / pool size,
#: and the public probe (the card block and globals).
PRIOR_REFERENCE = 0.3914
PUBLIC_PROBE_REFERENCE = 0.3780


def hidden_pool(obs: torch.Tensor) -> torch.Tensor:
    """(B, 110) bool: the cards the decider has not seen -- the draw deck and the opponent's unseen cards."""
    rows = obs[:, CARD_OFFSET:CARD_OFFSET + 110 * CARD_FEATURES].reshape(-1, 110, CARD_FEATURES)
    return rows[:, :, 0] > 0.5


def prior_logit(y: torch.Tensor, pool: torch.Tensor) -> torch.Tensor:
    """logit(hand size / pool size) for every card (ai/eval/belief_probe.prior_logit): the opponent's unseen hand over the
    hidden pool, the same for every pool card -- public arithmetic (its hand count less the cards the decider knows)."""
    p = (y.sum(1, keepdim=True) / pool.sum(1, keepdim=True).clamp(min=1)).clamp(1e-4, 1 - 1e-4)
    return torch.log(p / (1 - p)).expand_as(y)


class OpponentTargets:
    """Per rollout row: the card the opponent plays at its next card choice (-1: none in the rollout) and the
    opponent's hand (whether the row carries it: a `hand_frac` sample of the decisions)."""

    def __init__(self, buffer_size: int, num_envs: int, card: bool, hand: bool, hand_frac: float,
                 seed: int = 0) -> None:
        if not 0.0 < hand_frac <= 1.0:
            raise ValueError("--aux-opp-hand-frac must be in (0, 1]")
        self.card, self.hand, self.hand_frac = bool(card), bool(hand), float(hand_frac)
        self.num_envs = int(num_envs)
        self.card_tgt = np.full((buffer_size, num_envs), -1, dtype=np.int16)
        self.hand_bits = np.zeros((buffer_size, num_envs, 110), dtype=np.uint8) if hand else None
        self.hand_on = np.zeros((buffer_size, num_envs), dtype=bool)
        self.choice = np.zeros(num_envs, dtype=np.uint8)
        self._hands_now = np.zeros((num_envs, 110), dtype=np.uint8)
        #: Per env, per side (0 US, 1 USSR): buffer steps of card choices waiting for the other side's next one.
        self._pending: List[List[List[int]]] = [[[], []] for _ in range(num_envs)]
        self._rng = np.random.default_rng(seed)
        self.choices_seen = 0
        self.targets_set = 0

    def reset(self) -> None:
        """A new rollout: no row has a target yet, and nothing waits (a row of the last rollout cannot be answered)."""
        self.card_tgt.fill(-1)
        self.hand_on.fill(False)
        if self.hand_bits is not None:
            self.hand_bits.fill(0)
        for e in self._pending:
            e[0].clear()
            e[1].clear()
        self.choices_seen = 0
        self.targets_set = 0

    def record(self, t: int, runner: object, dp: np.ndarray, actions: np.ndarray) -> None:
        """Buffer step `t`, before the step: each env's decision, its decider (`dp`, 1 US / -1 USSR / 0 none) and the
        action taken. A card choice answers the other side's waiting rows and waits for the other side's next."""
        get = getattr(runner, "get_opponent_targets_into")
        get(self.choice, self._hands_now)
        movers = dp != 0
        if self.hand_bits is not None:
            self.hand_bits[t] = self._hands_now
            self.hand_on[t] = movers & (self._rng.random(self.num_envs) < self.hand_frac)
        if not self.card:
            return
        for e in np.flatnonzero(movers & (self.choice > 0)):
            e = int(e)
            s = 0 if int(dp[e]) == 1 else 1
            a = int(actions[e])
            card = a if 0 <= a < 110 else -1          # flat 0..109 is card id - 1; a pass names no card
            waiting = self._pending[e][1 - s]
            if waiting:
                for t0 in waiting:
                    self.card_tgt[t0, e] = card
                self.targets_set += len(waiting) if card >= 0 else 0
                waiting.clear()
            self._pending[e][s].append(int(t))
            self.choices_seen += 1

    def game_over(self, envs: np.ndarray) -> None:
        """Games that ended: their waiting rows are never answered (no target)."""
        for e in np.asarray(envs, dtype=np.int64):
            self._pending[int(e)][0].clear()
            self._pending[int(e)][1].clear()

    def tensors(self, device: torch.device) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """(card targets (rows,) long, hand bits (rows, 110) bool or None, hand rows (rows,) bool), by flat buffer row."""
        card = torch.from_numpy(self.card_tgt.reshape(-1).astype(np.int64)).to(device)
        bits = (torch.from_numpy(self.hand_bits.reshape(-1, 110)).to(device) > 0
                if self.hand_bits is not None else None)
        on = torch.from_numpy(self.hand_on.reshape(-1)).to(device)
        return card, bits, on


def opponent_head_losses(forward: Callable[[torch.Tensor], Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]],
                         obs: torch.Tensor, learner: torch.Tensor, card_tgt: torch.Tensor,
                         hand_bits: Optional[torch.Tensor], hand_on: torch.Tensor,
                         sides_of: Callable[[torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]]],
                         side_mean: Callable[..., torch.Tensor], card: bool, hand: bool
                         ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """One minibatch's (J2 loss, J3 loss, sums for the logs). Only the learner's rows that carry a target are run
    through the heads (one trunk pass, `forward`)."""
    zero = obs.new_zeros(())
    want = learner > 0.5
    has_card = (card_tgt >= 0) if card else torch.zeros_like(want)
    has_hand = hand_on if (hand and hand_bits is not None) else torch.zeros_like(want)
    idx = torch.nonzero(want & (has_card | has_hand)).squeeze(1)
    stats = {k: zero.detach().clone() for k in ("card_n", "card_ce", "card_hits", "hand_rows", "hand_entries",
                                               "hand_bce", "hand_prior_bce")}
    if idx.numel() == 0:
        return zero, zero, stats
    o = obs.index_select(0, idx)
    sides = sides_of(o)
    card_logits, hand_logits = forward(o)
    loss_card, loss_hand = zero, zero
    if card and card_logits is not None:
        tgt = card_tgt.index_select(0, idx)
        w = (tgt >= 0).float()
        ce = F.cross_entropy(card_logits.float(), tgt.clamp(min=0), reduction="none")
        loss_card = side_mean(ce, w, sides)
        stats["card_n"] = w.sum().detach()
        stats["card_ce"] = (ce * w).sum().detach()
        stats["card_hits"] = ((card_logits.argmax(-1) == tgt).float() * w).sum().detach()
    if hand and hand_logits is not None and hand_bits is not None:
        pool = hidden_pool(o)
        y = (hand_bits.index_select(0, idx) & pool).float()
        m = pool.float()
        rows = hand_on.index_select(0, idx).float() * (m.sum(1) > 0).float()
        prior = prior_logit(y, m)
        bce = F.binary_cross_entropy_with_logits(hand_logits.float() + prior, y, reduction="none") * m
        row_loss = bce.sum(1) / m.sum(1).clamp(min=1.0)
        loss_hand = side_mean(row_loss, rows, sides)
        with torch.no_grad():
            pbce = F.binary_cross_entropy_with_logits(prior, y, reduction="none") * m
            sel = rows.unsqueeze(1)
            stats["hand_rows"] = rows.sum()
            stats["hand_entries"] = (m * sel).sum()
            stats["hand_bce"] = (bce * sel).sum()
            stats["hand_prior_bce"] = (pbce * sel).sum()
    return loss_card, loss_hand, stats
