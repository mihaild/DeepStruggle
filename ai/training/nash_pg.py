"""NashPG (Nash Policy Gradient) and Oracle-Guided Multi-Task Trainers for Twilight Struggle Self-Play.

Implements:
1. BaseNashPGTrainer: Unified base class managing vectorized C++ rollouts, temperature scheduling,
   zero-sum GAE credit slicing, and outer-loop reference policy anchoring π_ref^(k).
2. NashPGTrainer: Standard Nash Policy Gradient trainer for ColdWarNet V1, V2, and V3.
3. The privileged oracle critic and opponent-belief head lived here, as
   OracleGuidedNashPGTrainer against ColdWarNetV4. Both are removed; P5 is queued to
   measure the idea and will rebuild it against the current critic (see the plan file for
   the commit to read the old implementation out of). What it did:
   - Suphx-style Oracle Critic supervision and Knowledge Distillation.
   - Auxiliary Opponent Hand Belief Head multi-label BCE loss.
"""

import contextlib
import copy
import fcntl
import gc
import os
import time
from concurrent.futures import wait as wait_futures
from dataclasses import dataclass
from typing import Callable, Collection, Dict, Iterator, List, Mapping, Optional, Any, Sequence, Tuple, cast
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import ts_engine as ts

from ai.models.coldwar_net_v2 import VP_LIMIT, ColdWarNetV2, set_on_every_copy
from ai.models.head_registry import is_side_split
from ai.models.ladder_net import (LadderNet, has_value_temp_inputs, kept_width, level1_columns, level1_kept,
                                  set_value_temp_play,
                                  temperature_value_inputs, value_input_width, with_value_inputs)
from ai.models.hold_norms import NormHold
from ai.models.hyperspherical import register_sphere_projection
from ai.models.level1 import AGE_WIDTH
from ai.search.batched_mcts import BatchedMCTS, BatchedMCTSConfig
from ai.training.card_event_targets import aux_label
from ai.training.opponent_heads import OpponentTargets, opponent_head_losses
from ai.training.two_level import (AGE_APPLIED, KeptOpponent, KeptState, PlayPartition, TwoLevelRows, age_count_of,
                                   applied_steps, kept_opponent_blockers, partition_plays, rows_with_kept, self_contained,
                                   set_age_count, step_counts, tag, two_level_blockers, untag, with_kept)
from ai.training.afterstate_critic import KIND_NAMES as AFTERSTATE_KINDS
from ai.training.afterstate_critic import AfterstateCapture, AfterstateRows
from ai.training.afterstate_critic import build_targets_with_prior as build_afterstate_targets
from ai.training.afterstate_critic import learner_seat_rows
from ai.training.afterstate_critic import (last_moment_values, last_moment_vp_values, missing_last_moments,
                                           next_decision_targets, node_tensors, read_all_node_values,
                                           remap_terminal_faces)
from ai.training.restart_pool import critic_judge
from ai.rewards.region_reward import RegionTargetedReward
from ai.rewards.take_reward import TakeTargetedReward
from tools.lib.learner_rules import RuleTracker
from tools.lib.openings import FORCED_OPENINGS_US, FORCED_OPENINGS_USSR, NODE_OFFSET as _NODE, OPENINGS

from bindings.ts_env import TsVectorizedEnv, model_obs_features
from bindings.action_encoder import ActionEncoder
from .rollout_buffer import RolloutBuffer, setup_phase_slot
from .rollout_store import ChunkLoader, Fields, RolloutStore
from .temperature_pairs import ExploreWindows, TemperaturePairs, episode_pair_stats, headline_choice_rows

from bindings.action_encoder import ActionEncoder as _AE

#: The play-mode block of the flat action space (EVENT, SPACE, OPS_INFLUENCE, OPS_COUP, OPS_REALIGN)
#: and the rows that choose among it, defined once in show_and_decide (P31 1a builds on them).
from .show_and_decide import (EVENT_SLOT, PLAY_MODE_HI, PLAY_MODE_LO,  # noqa: E402,F401
                              ApplicableEventForcer, ScenarioSeeder, apply_floor, floor_eps,
                              floor_rows, play_mode_rows)
from .mode_cf import ModeCounterfactual, mode_cf_loss  # noqa: E402
from .turn_credit import TurnCredit  # noqa: E402
from ai.search.rollout_root import ContinuationValues, RolloutConfig, RolloutTeacher, TeacherPolicyTargets  # noqa: E402
from .search_workers import SearchWorkers  # noqa: E402
from .searched_games import SearchedGames  # noqa: E402
from .forced_openings import OpeningSeeder  # noqa: E402
from .head_l2 import head_init_params, head_l2_to_init, head_pairs  # noqa: E402
from .critic_tracker import CriticTracker
from .graphed_forward import GraphCache, forbid_captures
from .host_copies import PinnedGather, PinnedHostArrays, ReadBack, StagedCopy
from .fast_host_allowlist import blockers as fast_host_blockers
from .overlap import Handoff, OverlapState, PhaseScoped, snapshot_buffer, tensors_in
from .overlap import blockers as overlap_blockers
from .side_split import SplitForward

# Fixed-probe entropy: number of (observation, mask) pairs frozen at the start of
# training, and how often (in iterations) the probe is re-evaluated.
ENTROPY_PROBE_SIZE = 2000
#: --compile-update choices and the torch.compile mode each one uses (P26).
COMPILE_UPDATE_MODES: Dict[str, str] = {"off": "", "default": "default",
                                        "max-autotune": "max-autotune-no-cudagraphs"}
ENTROPY_PROBE_INTERVAL = 10


#: Positions per call to the training searcher when a rollout's queued decisions are answered:
#: the batch the network runs at, and the size of the searcher's largest featuriser.
SEARCH_CHUNK = 1024


@dataclass(frozen=True)
class PredealRows:
    """One rollout step's pre-deal parks (P33): the buffer step, the envs parked, and their
    observations from each side, until the update."""
    step: int
    envs: np.ndarray
    us: torch.Tensor
    ussr: torch.Tensor


@dataclass
class UpdateChunk:
    """One chunk of an optimiser step's rows on the device: get_batches' 13 fields (`batch`); under
    --rollouts-per-update K > 1 also the rows' pi_ref log-probabilities and the step's share of the pre-deal and
    afterstate rows (with K = 1 those are read from the whole-buffer tensors, as before)."""
    batch: Tuple[torch.Tensor, ...]
    ref_log_p: Optional[torch.Tensor] = None
    pd_obs: Optional[torch.Tensor] = None
    pd_tgt: Optional[torch.Tensor] = None
    as_obs: Optional[torch.Tensor] = None
    as_tgt: Optional[torch.Tensor] = None
    as_kind: Optional[torch.Tensor] = None
    run: Optional[Tuple[int, int]] = None             # --level1-groups: the chunk's plays, as ranks


@dataclass
class StepDen:
    """--rollouts-per-update K > 1 (and --level1-groups, whose chunks are one minibatch's groups of plays): what an
    optimiser step's loss divides by, counted over its whole (K x --batch-size row) minibatch before any of its chunks is
    computed, so each chunk adds its rows' sums over these and
    the K chunks' gradients add up to the gradient of the loss on the whole minibatch -- every mean taken over the large
    minibatch as the K = 1 update takes it over its own, per side where the update is per side (clamped at 1, as there).
    `thr` the advantage filter's thresholds, taken over the large minibatch's learner rows; `k3_*` each seat's
    approximate-KL sums, gathered over the chunks."""
    n: torch.Tensor                                   # rows
    own: torch.Tensor                                 # learner rows
    keep: torch.Tensor                                # rows in the surrogate (learner rows, after the filter)
    side_rows: Tuple[torch.Tensor, torch.Tensor]      # per side (US, USSR): rows
    side_own: Tuple[torch.Tensor, torch.Tensor]       # learner rows
    side_keep: Tuple[torch.Tensor, torch.Tensor]      # surrogate rows
    filter_on: bool
    thr: Optional[List[Optional[torch.Tensor]]]
    pd_n: torch.Tensor                                # the step's pre-deal rows
    pd_side: Tuple[torch.Tensor, torch.Tensor]
    as_n: torch.Tensor                                # the step's afterstate rows
    as_side: Tuple[torch.Tensor, torch.Tensor]
    k3_sum: Dict[int, torch.Tensor]
    k3_cnt: Dict[int, torch.Tensor]


def rows_mean(x: torch.Tensor, den: Optional[StepDen]) -> torch.Tensor:
    """The mean of `x` over the minibatch's rows: x.mean(), or under --rollouts-per-update K > 1 this chunk's share of
    the large minibatch's mean, x.sum() / its row count."""
    return x.mean() if den is None else x.sum() / den.n


def combine_rollout_metrics(parts: Sequence[Dict[str, Any]], diagnostics: Dict[str, float]) -> Dict[str, Any]:
    """--rollouts-per-update K > 1: one iteration's rollout metrics from its K rollouts' (`parts`). The finished games
    are joined; the steps, the rollout time and the per-rollout counts (afterstate/*, side_rewards/*, the random
    setups) summed; the per-rollout rates (the learner's entropy by seat, the play-mode event share, the setup
    entropy) averaged; every other figure, a state read at the rollout's end (the critic tracker, the pool), is the
    last rollout's. The advantage and critic diagnostics are the K rollouts' together (`diagnostics`: the store's,
    after the advantages were normalised over all of them)."""
    out: Dict[str, Any] = dict(parts[-1])
    keys = {k for p in parts for k in p}
    for k in keys:
        vals = [p[k] for p in parts if k in p]
        if k in ("completed_episodes", "opponent_episodes"):
            out[k] = [e for v in vals for e in v]
        elif k in ("steps", "rollout_time", "setup_random_forced", "setup_random_games") or k.startswith(
                ("afterstate/", "side_rewards/")):
            out[k] = sum(vals)
        elif k in ("entropy_us", "entropy_ussr", "play_mode_event_frac", "entropy_setup"):
            out[k] = float(np.mean(vals))
    out["fps"] = float(out["steps"]) / max(float(out["rollout_time"]), 1e-6)
    out.update(diagnostics)
    return out


@dataclass(frozen=True)
class CardAuxRow:
    """A labelled card-event target (`card_event_targets.aux_label`) with its observation."""
    obs: torch.Tensor           # float16, on the device
    cards: np.ndarray           # (12,) held cards
    target: np.ndarray          # (12, AUX_DIM) standardised targets
    mask: np.ndarray            # (12, AUX_DIM) which targets are labelled


def filter_search_visits(
    actions: Sequence[int],
    visits: "np.ndarray",
    legal_mask: "np.ndarray",
    width: int,
) -> Tuple[Optional[List[Tuple[int, float]]], float]:
    """Drop a determinized search's illegal recommendations and renormalise what survives.

    A determinized search may legitimately propose an action that cannot be played in the real
    state, because in this game the legal SET depends on hidden information -- `batched_mcts.py`
    says exactly this where it solves the same problem for an acting agent, letting the search
    propose and the true mask dispose. The training-target path did not dispose, so visits that
    were legal only under the sampled determinization became target mass on masked actions, which
    with the -1e9 mask fill showed up as `search_ce` above 1e5 on a third of iterations.

    Returns `(pairs, dropped_visits)` where `pairs` is `[(action, probability), ...]` over the
    surviving visits, normalised to sum to 1, or `None` when nothing legal survived -- in which
    case the caller must record no target rather than a guessed one.

    A free function so the dropping path is directly testable: the rate is ~1 row in 160, far too
    rare for a short smoke run to exercise, and an untested filter that silently stops filtering
    returns the bug.
    """
    keep = [
        0 <= int(a) < min(int(width), int(legal_mask.shape[0])) and bool(legal_mask[int(a)])
        for a in actions
    ]
    total = 0.0
    dropped = 0.0
    for k, w in zip(keep, visits):
        if k:
            total += float(w)
        else:
            dropped += float(w)
    if total <= 0.0:
        return None, dropped
    pairs = [(int(a), float(w) / total)
             for k, a, w in zip(keep, actions, visits) if k and float(w) > 0.0]
    return pairs, dropped


def wolf_seat_weights(sp_ussr: float, power: float = 1.0, dead_zone: float = 0.0,
                      dead_zone_mode: str = "shift") -> Tuple[float, float]:
    """Per-seat policy-gradient weights (w_us, w_ussr) from the USSR's self-play win share.

    "Win or learn fast" (Bowling & Veloso, 2002): the seat that is winning learns slowly, and the
    seat that is losing learns fast. With x the USSR's share, the USSR's weight goes as
    (1 - x)^p and the US's as x^p, normalised so the two average 1:

        w_us = 2 x^p / (x^p + (1-x)^p),   w_ussr = 2 (1-x)^p / (x^p + (1-x)^p)

    At p = 1 this is exactly w_us = 2x and w_ussr = 2(1 - x). At an even split both are 1. The
    ratio between the seats is (x / (1-x))^p, so p < 1 softens it. x is clipped to [0.01, 0.99]
    only so that neither weight reaches exactly zero.

    `dead_zone` d leaves both weights at 1 while |x - 0.5| <= d, and outside it shifts x toward
    0.5 by d before applying the formula, so the weights leave 1 continuously at the zone's edge
    instead of jumping. d = 0 is the rule above exactly. E4-38/E4-39 showed the full rule keeps
    the self-play split near even but trades the lead back and forth (the USSR weight swung
    0.28-1.65); a dead zone acts only near a real imbalance.

    `dead_zone_mode="jump"` applies the plain rule unshifted once outside the zone: the weights jump
    from 1 at the edge, but a 0.90 split is braked 9:1 as without a zone, not 3:1. E4-41 (shift)
    sharpened and was stronger than its control on both seeds, but its seed 5 still drifted from
    0.67 to 0.96 against the softer brake.
    """
    if dead_zone_mode not in ("shift", "jump"):
        raise ValueError(f"dead_zone_mode must be 'shift' or 'jump', got {dead_zone_mode!r}")
    x = float(sp_ussr)
    d = max(0.0, float(dead_zone))
    if d > 0.0:
        off = x - 0.5
        if abs(off) <= d:
            return 1.0, 1.0
        if dead_zone_mode == "shift":
            x = 0.5 + (1.0 if off > 0 else -1.0) * (abs(off) - d)
    x = min(0.99, max(0.01, x))
    a = x ** float(power)
    b = (1.0 - x) ** float(power)
    return 2.0 * a / (a + b), 2.0 * b / (a + b)


#: Rollout temperature bands. The default samples at the policy itself (every band 1.0), so the
#: log-probabilities PPO records at temperature 1 are the ones the actions were drawn from.
#: Adopted 2026-09-27 (research/log/E5_06_rollout_temperature.md): from scratch it plateaus
#: +135/+170 above the old bands and 69-70% head to head, on two seeds.
DEFAULT_ROLLOUT_TEMPS: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
#: The bands every run used before then: all below 1.0, so every environment sampled sharper
#: than the policy while PPO recorded temperature-1 log-probabilities. A run whose metadata
#: records no `rollout_temps` used these.
LEGACY_ROLLOUT_TEMPS: Tuple[float, float, float, float] = (0.15, 0.50, 0.10, 0.35)


def opponent_actions(logits: torch.Tensor, actions: torch.Tensor, opp_rows: torch.Tensor,
                     temperature: float) -> torch.Tensor:
    """P24: re-choose the frozen opponent's actions at its own temperature.

    `logits` holds each row's deciding network's logits (the opponent's on `opp_rows`, masked to
    -1e9 off the legal set), and `actions` what the rollout sampled at the learner's temperature.
    At 0 the opponent plays its argmax -- the policy a greedy tournament measures -- otherwise it
    samples softmax(logits / temperature). Learner rows are returned unchanged.
    """
    if temperature <= 0.0:
        chosen = logits.argmax(dim=-1)
    else:
        chosen = torch.multinomial(F.softmax(logits / temperature, dim=-1), 1).squeeze(1)
    return torch.where(opp_rows, chosen, actions)


def bonus_entropy(entropy: torch.Tensor, mask: torch.Tensor, normalize: bool) -> torch.Tensor:
    """The per-decision entropy the entropy bonus rewards.

    Raw by default. With `normalize` (--entropy-normalize) it is entropy / log(legal count), the
    fraction of that decision's maximum. A 50-option decision then carries no more room for the
    bonus than a 4-option one: E4.1's merged view grows the play- and op-mode decisions from ~4
    options to ~50, and a losing seat's policy there drifted to near-uniform (0.96 of its maximum)
    under the fixed bonus (research/log/P23_E4_1_ab.md). A forced decision (one legal action) has
    zero entropy and stays zero."""
    if not normalize:
        return entropy
    n = mask.to(entropy.dtype).sum(-1)
    return torch.where(n > 1.5, entropy / torch.log(n.clamp(min=2.0)), torch.zeros_like(entropy))


def _value_only(net: nn.Module, obs: torch.Tensor) -> torch.Tensor:
    """`net`'s v_win for value-only rows: its forward_value (no policy heads) where it has one, else forward()'s."""
    fv = getattr(net, "forward_value", None)
    out = fv(obs) if callable(fv) else net(obs, None)[1]
    assert isinstance(out, torch.Tensor)
    return out


def _vp_only(net: nn.Module, obs: torch.Tensor) -> torch.Tensor:
    """`net`'s v_vp (the auxiliary VP head, in the observing side's frame) for value-only rows, from forward()."""
    out = net(obs, None)[2]
    assert isinstance(out, torch.Tensor)
    return out


def wolf_sample_weights(players: torch.Tensor, w_us: float, w_ussr: float) -> torch.Tensor:
    """Each sample's surrogate weight from its acting seat: +1 US, -1 USSR, anything else 1."""
    ones = torch.ones(players.shape, dtype=torch.float32, device=players.device)
    return torch.where(players == 1, ones * w_us, torch.where(players == -1, ones * w_ussr, ones))


def teacher_kl(cur_log_p: torch.Tensor, teacher_log_p: torch.Tensor, rows: torch.Tensor
               ) -> Tuple[torch.Tensor, torch.Tensor]:
    """KL(teacher || policy) per row, averaged over the selected `rows`, and the row count.

    Both log-probabilities come from logits masked with the same legal set (fill -1e9), so a
    masked action has teacher probability exactly 0 and adds nothing; nothing here is clamped.
    No host sync: with no row selected the mean is 0.
    """
    t_p = teacher_log_p.exp()
    kl_row = (t_p * (teacher_log_p - cur_log_p)).sum(dim=-1)
    w = rows.to(kl_row.dtype)
    n = w.sum()
    return (kl_row * w).sum() / n.clamp(min=1.0), n


class FixedEntropyProbe:
    """A frozen pool of (observation, action-mask) pairs for drift-free entropy tracking.

    On-policy entropy is measured on whatever states the current policy happens to visit,
    so it moves with the state distribution and can hide (or fake) policy collapse. This
    pool is sampled exactly once and never resampled, so its entropy is comparable across
    the whole run.
    """

    def __init__(self, size: int = ENTROPY_PROBE_SIZE, chunk_size: int = 256, seed: int = 20240517) -> None:
        self.size = size
        self.chunk_size = chunk_size
        self.seed = seed
        self.obs: Optional[torch.Tensor] = None
        self.masks: Optional[torch.Tensor] = None

    @property
    def is_filled(self) -> bool:
        return self.obs is not None and self.masks is not None

    def fill_from(self, obs: torch.Tensor, masks: torch.Tensor) -> bool:
        """Populates the pool from a flat (N, obs_dim) / (N, action_dim) sample.

        No-op once filled -- that permanence is the whole point of the probe.
        Returns True only on the call that actually filled it.
        """
        if self.is_filled:
            return False
        flat_obs = obs.reshape(obs.shape[0], -1)
        flat_masks = masks.reshape(masks.shape[0], -1)
        # Only states with a real choice to make: a forced single-action state has zero
        # entropy by construction and would just dilute the signal.
        eligible = torch.nonzero(flat_masks.sum(dim=-1) >= 2, as_tuple=False).reshape(-1)
        if eligible.numel() == 0:
            return False
        n_eligible = int(eligible.numel())
        n = min(self.size, n_eligible)
        rng = np.random.RandomState(self.seed)
        picked = rng.choice(n_eligible, size=n, replace=False)
        idx = eligible[torch.from_numpy(picked).long().to(eligible.device)]
        self.obs = flat_obs[idx].detach().clone().float()
        self.masks = flat_masks[idx].detach().clone()
        return True

    def mean_entropy(self, net: nn.Module) -> Optional[float]:
        """Mean masked policy entropy over the frozen pool, or None if not yet filled."""
        if self.obs is None or self.masks is None:
            return None
        was_training = net.training
        net.eval()
        total = 0.0
        count = 0
        try:
            with torch.no_grad():
                for start in range(0, self.obs.shape[0], self.chunk_size):
                    chunk_obs = self.obs[start : start + self.chunk_size]
                    chunk_masks = self.masks[start : start + self.chunk_size]
                    out = net(chunk_obs, chunk_masks)
                    logits = out[0] if isinstance(out, (tuple, list)) else out
                    logits = logits.float().masked_fill(chunk_masks == 0, -1e9)
                    log_p = F.log_softmax(logits, dim=-1)
                    entropy = -(log_p.exp() * log_p).sum(dim=-1)
                    total += float(entropy.sum().item())
                    count += int(entropy.shape[0])
        finally:
            if was_training:
                net.train()
        return total / max(1, count)


@contextlib.contextmanager
def phase_lock(path: str) -> Any:
    """An exclusive lock on `path` (created if absent) for the duration of the block; yields the
    seconds waited for it. flock is per open file, so it excludes other processes and other opens
    in this one; the kernel drops it if the holder dies."""
    t0 = time.time()
    with open(path, "a+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield time.time() - t0
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def make_optimizer(net: nn.Module, lr: float, weight_decay: float = 1e-4,
                   decay_norms_biases: bool = True, betas: Tuple[float, float] = (0.9, 0.999), eps: float = 1e-8,
                   lr_mults: Optional[Dict[str, float]] = None,
                   no_decay: Optional[Collection[str]] = None,
                   apart: Optional[Collection[str]] = None,
                   held: Optional[Collection[str]] = None) -> torch.optim.AdamW:
    """The RL update's AdamW. By default one group with every parameter decayed (every run before P38, so their
    optimiser states resume unchanged); with `decay_norms_biases` False, the parameters of fewer than two dimensions
    -- LayerNorm gains and biases -- go undecayed in a second group.

    `lr_mults` (P39 arms 4 and 5: muP's per-layer rates, a slower policy head) gives a parameter, by name, a rate of
    `lr * mult`. The groups are then contiguous runs of parameters in the model's own order that share a weight decay
    and a multiplier, each carrying its `lr_mult` so the schedule scales it (the global parameter order is kept, so a
    single-group state maps onto them: `regroup_optimizer_state`).

    `no_decay` (P66, --token-no-decay) names parameters taken out of weight decay whatever their shape -- the token
    path's identities, register vectors and norm gains (`ai.models.ladder_net.token_vector_names`). Given (non-empty),
    the groups are the contiguous runs of the last form.

    `apart` (P67, --level1-warmup-steps) names parameters kept in groups of their own, marked `level1: True`, so the
    schedule can ramp them on their own warm-up.

    `held` (--hold-norms, ai/models/hold_norms.py) names the layers held at a fixed norm: undecayed, since the
    projection after each step undoes what decay takes, and in groups of their own, marked `held: True`, so the schedule
    can give them their own multiplier (--hold-norms-rate)."""
    hold = frozenset(held or ())
    skip = frozenset(no_decay or ()) | hold
    sep = frozenset(apart or ())
    if lr_mults is None and decay_norms_biases and not skip and not sep:
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=float(weight_decay), betas=betas, eps=eps)
    elif lr_mults is None and not skip and not sep:
        # Contiguous runs in the model's order (audit T-14): the saved state's global index is the parameter's place
        # in named_parameters(), as in every other layout. (Before 2026-11-22 this was two groups, every >= 2-D
        # parameter then every other one, so a resume into another layout moved moments between parameters;
        # optimizer_state_in_model_order recognises and reorders such a state.)
        groups: List[Dict[str, Any]] = []
        for p in net.parameters():
            wd = float(weight_decay) if p.ndim >= 2 else 0.0
            if groups and groups[-1]["weight_decay"] == wd:
                groups[-1]["params"].append(p)
            else:
                groups.append({"params": [p], "weight_decay": wd})
        opt = torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps)
    else:
        groups: List[Dict[str, Any]] = []
        unknown = (skip | sep) - {n for n, _ in net.named_parameters()}
        if unknown:
            raise ValueError(f"no_decay / apart / held name parameters the network does not have: {sorted(unknown)[:5]}")
        for name, p in net.named_parameters():
            wd = float(weight_decay) if ((decay_norms_biases or p.ndim >= 2) and name not in skip) else 0.0
            mult = float((lr_mults or {}).get(name, 1.0))
            own, fixed = name in sep, name in hold
            if groups and groups[-1]["weight_decay"] == wd and groups[-1]["lr_mult"] == mult and \
                    bool(groups[-1].get("level1", False)) == own and bool(groups[-1].get("held", False)) == fixed:
                groups[-1]["params"].append(p)
            else:
                groups.append({"params": [p], "weight_decay": wd, "lr_mult": mult, "lr": lr * mult,
                               **({"level1": True} if own else {}), **({"held": True} if fixed else {})})
        opt = torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps)
    # A hyperspherical trunk (P38 rung 2) keeps its weight rows at unit norm: re-projected after every step, wherever
    # the step is taken (the update and every auxiliary fit share this optimiser; other trainers register the same).
    return register_sphere_projection(opt, net)


def optimizer_param_names(optimizer: torch.optim.Optimizer, net: nn.Module) -> Optional[List[str]]:
    """The parameter name behind each index of `optimizer.state_dict()` (its groups' parameters, flattened), saved
    beside the state so a resume can check that every moment lands on the parameter it was taken for. None when the
    optimizer holds a parameter `net` does not."""
    by_id = {id(p): n for n, p in net.named_parameters()}
    names = [by_id.get(id(p)) for g in optimizer.param_groups for p in g["params"]]
    return None if any(n is None for n in names) else [str(n) for n in names]


def optimizer_state_in_model_order(saved: Dict[str, Any], saved_names: Optional[Sequence[str]],
                                   saved_model: Mapping[str, Any], model_names: Sequence[str]) -> Dict[str, Any]:
    """A saved optimizer state indexed in the saved model's parameter order (audit T-14), which every resume
    transform (regroup, widen, grow, added heads) assumes.

    `saved_model` is the saved model's state dict and `model_names` the current model's parameter names; the saved
    model's parameters are the current names it holds, in the current order. With `saved_names` (written beside the
    state since 2026-11-22) each index is mapped by name. Without them the state is in model order unless it has the
    pre-2026-11-22 `--no-decay-norms-biases` layout -- two groups, every >= 2-D parameter then the rest, the second
    undecayed, no lr_mult -- which is reordered. Then every moment's shape is checked against its parameter's. A state
    already in model order is returned as it is; a reordered one as a single group (the current optimizer's groups
    and hyperparameters are applied on load)."""
    order = [n for n in model_names if n in saved_model]
    groups = saved["param_groups"]
    flat = [int(i) for g in groups for i in g["params"]]
    if len(flat) != len(order):
        # Parameters the current model lacks: the model's own load refuses them with the names; nothing to map here.
        return saved
    if saved_names is not None:
        names = [str(n) for n in saved_names]
        if sorted(names) != sorted(order) or len(names) != len(flat):
            raise RuntimeError("the saved optimizer state's parameter names are not the saved model's parameters")
        # The state's index for each name: its position in the saved groups' flattened order.
        by_name = {n: flat[k] for k, n in enumerate(names)}
    elif (len(groups) == 2 and not any("lr_mult" in g for g in groups)
          and float(groups[1].get("weight_decay", 0.0)) == 0.0
          and len(groups[0]["params"]) == sum(1 for n in order if saved_model[n].dim() >= 2)):
        decay = [n for n in order if saved_model[n].dim() >= 2]
        keep = [n for n in order if saved_model[n].dim() < 2]
        by_name = {n: flat[k] for k, n in enumerate(decay + keep)}
    else:
        by_name = {n: flat[k] for k, n in enumerate(order)}
    state = saved["state"]
    for n in order:
        st = state.get(by_name[n])
        avg = st.get("exp_avg") if isinstance(st, dict) else None
        if isinstance(avg, torch.Tensor) and tuple(avg.shape) != tuple(saved_model[n].shape):
            raise RuntimeError(f"the saved optimizer state's moment for {n} has shape {tuple(avg.shape)}, the "
                               f"parameter {tuple(saved_model[n].shape)}: the state does not index the parameters in "
                               f"the order it claims")
    if all(by_name[n] == k for k, n in enumerate(order)) and flat == list(range(len(order))):
        return saved
    new_state = {k: state[by_name[n]] for k, n in enumerate(order) if by_name[n] in state}
    group = {key: v for key, v in groups[0].items() if key not in ("params", "lr_mult")}
    group["params"] = list(range(len(order)))
    return {"state": new_state, "param_groups": [group]}


def regroup_optimizer_state(saved: Dict[str, Any], optimizer: torch.optim.Optimizer) -> Dict[str, Any]:
    """A saved AdamW state laid out in other groups, mapped onto `optimizer`'s groups. Both layouts must index the
    parameters in the model's order (one group, or contiguous groups from `make_optimizer`'s `lr_mults`): the
    per-parameter moments are keyed by that global index and carry over as they are; the groups' hyperparameters are
    the current optimiser's (its rates and decays are what the run was launched with)."""
    flat_saved = [i for g in saved["param_groups"] for i in g["params"]]
    current = optimizer.state_dict()["param_groups"]
    flat_now = [i for g in current for i in g["params"]]
    if flat_saved != list(range(len(flat_saved))) or flat_now != list(range(len(flat_now))) \
            or len(flat_saved) != len(flat_now):
        raise RuntimeError("the saved optimizer state and this optimizer do not both index the parameters in model "
                           "order; their groups cannot be mapped onto each other")
    return {"state": dict(saved["state"]), "param_groups": [dict(g) for g in current]}


class BaseNashPGTrainer:
    """Abstract base class for Nash Policy Gradient self-play trainers."""

    # --overlap-rollout: the attributes through which the rollout and the update exchange data, each of which a thread
    # may hold its own value of while the two run side by side (ai/training/overlap.py). Off, plain attributes.
    active_net: PhaseScoped[nn.Module] = PhaseScoped()
    buffer: PhaseScoped[RolloutBuffer] = PhaseScoped()
    _as_rows: PhaseScoped[List[AfterstateRows]] = PhaseScoped()
    _predeal_rows: PhaseScoped[List[PredealRows]] = PhaseScoped()
    #: --hold-norms (ai/models/hold_norms.py), set by the pipeline once the network is the one the run trains.
    norm_hold: Optional[NormHold] = None
    #: The env step --level1-warmup-steps counts from: the branch point of a run that attached level 1 to a trained
    #: network (--resume-attach-level1), else 0.
    level1_warmup_start: int = 0

    def __init__(
        self,
        active_net: nn.Module,
        reference_net: Optional[nn.Module] = None,
        env: Optional[TsVectorizedEnv] = None,
        num_envs: int = 512,
        buffer_size: int = 128,
        batch_size: int = 4096,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,    # AdamW's decoupled decay
        decay_norms_biases: bool = True,
        adam_betas: Tuple[float, float] = (0.9, 0.999),
        adam_eps: float = 1e-8,
        lr_mults: Optional[Dict[str, float]] = None,
        no_decay: Optional[Sequence[str]] = None,
        optimizer_apart: Optional[Sequence[str]] = None,
        optimizer_held: Optional[Sequence[str]] = None,
        eta: float = 0.1,              # NashPG KL-regularization strength
        clip_eps: float = 0.2,         # PPO clipping epsilon
        search_ce_coef: float = 0.0,   # P15-X4b: weight on CE toward the searcher. 0 = off
        search_sims: int = 32,
        search_subsample: float = 0.125,
        search_node_filter: str = "card_playmode",
        search_gumbel_k: int = 0,      # P32 T1: >0 targets the Gumbel root's improved policy
        search_prior_temperature: float = 1.0,
        search_teacher_net: Optional[nn.Module] = None,   # P32: a FROZEN network to search with
        search_value_beta: float = 0.0,   # P32 T2: the share of the search value in v_win's target
        search_rollout_horizon: int = 0,  # > 0: the search-CE targets come from a rollout root
        search_rollout_k: int = 4,
        search_rollout_worlds: int = 16,
        search_rollout_stop: str = "boundaries",   # where the rollout root's playouts stop (STOPS)
        search_rollout_leaf_side: str = "mover",   # whose side its leaves are read from (LEAF_SIDES)
        predeal_value_coef: float = 0.0,  # P33: the critic on both sides at the turn-end park (0 = off)
        afterstate_value_coef: float = 0.0,  # the critic right after a side's decision and around its rolls (0 = off)
        afterstate_frac: float = 0.25,    # the share of the learner's decisions whose moments are captured
        update_bf16: bool = False,        # P52: the update's network forwards under bf16 autocast
        bf16_fp32_heads: bool = False,    # P52: ...with the heads (logits, values) in fp32
        afterstate_advantage: bool = False,   # P56: the policy's advantage from each side's chain with the afterstate node
        afterstate_lambda_opp: float = 1.0,   # P56: the decay at that node (1: the plain chain's weight)
        searched_games_workers: int = 0,  # P33: worker processes playing whole games with the rollout root
        searched_games_envs: int = 32,    # games each of them plays at once
        searched_value_coef: float = 0.0,  # weight of the value loss on those games' decisions
        searched_value_buffer: int = 262144,  # their replay store, in rows (float16, on the CPU)
        searched_value_batch: int = 1024,  # rows of it sampled per minibatch
        search_workers: int = 0,          # > 0: the rollout-root targets priced by worker processes
        search_teacher_policy: bool = False,   # the frozen teacher's raw policy as the target (no search)
        teacher_net: Optional[nn.Module] = None,  # P32: a frozen policy to distil, one seat
        teacher_coef: float = 0.0,
        teacher_seat: int = 1,         # +1 US, -1 USSR, 0 both
        ent_coef: float = 0.01,        # Entropy exploration coefficient
        vf_coef: float = 0.5,          # Value loss coefficient
        vp_coef: float = 0.05,         # Auxiliary VP loss weight
        value_dist_coef: float = 0.02, # Categorical VP distribution loss weight
        adv_filter_quantile: float = 0.0,  # P1: drop the lowest-|A| share from the policy loss
        defcon_coef: float = 0.0,      # Auxiliary DEFCON-risk loss weight (0 disables the head)
        gamma: float = 1.0,            # Undiscounted: see note below
        # gamma must be exactly 1.0. Twilight Struggle is zero-sum and decided only at the
        # end, so any discount biases the agent against the endgame. At 0.999 over the
        # ~300 micro-decisions of a full game a terminal reward arrives attenuated by
        # ~26%, which is largest precisely where instant wins and losses live.
        gae_lambda: float = 0.98,      # GAE lambda
        num_epochs: int = 4,           # Inner-loop optimization epochs per iteration
        ref_update_freq: int = 200_000,# Outer-loop reference update frequency in steps
        max_grad_norm: float = 1.0,
        slice_turn_boundaries: bool = False,
        same_perspective_bootstrap: bool = False,
        per_player_gae: bool = False,
        priority_alpha: float = 0.0,
        temperature_schedule: bool = True,
        setup_explore_frac: float = 0.0,
        setup_random_frac: float = 0.0,   # P49b arm S: games whose learner-seat setup is uniform random, as environment
        rollout_temps: Optional[Sequence[float]] = None,
        merged_influence: bool = False,
        macro_influence: bool = False,
        per_seat_adv_norm: bool = False,
        opponent_temperature: Optional[float] = None,
        adv_norm_learner_only: bool = False,
        wolf_seat_weight: bool = False,
        wolf_power: float = 1.0,
        wolf_ema_games: float = 2000.0,
        wolf_scope: str = "surrogate",
        wolf_dead_zone: float = 0.0,
        wolf_dead_zone_mode: str = "shift",
        adv_norm_floor: float = 0.0,
        entropy_ceiling: float = 0.0,
        entropy_ceiling_lr: float = 0.01,
        entropy_ceiling_min_coef: float = -0.02,
        entropy_ceiling_grace_steps: float = 5_000_000.0,
        target_kl: float = 0.0,
        entropy_normalize: bool = False,
        setup_entropy_floor: float = 0.0,
        setup_entropy_lr: float = 0.01,
        setup_entropy_max_coef: float = 1.0,
        setup_mc_credit: bool = False,
        setup_script_frac: float = 0.0,
        play_mode_temp: float = 1.0,
        setup_script_openings: Sequence[str] = (),
        play_mode_floor: float = 0.0,
        floor_scope: str = "all",
        floor_from: int = 0,
        floor_anneal_from: Optional[int] = None,
        floor_anneal_steps: int = 0,
        seed_scenarios: Sequence[str] = (),
        seed_frac: float = 0.0,
        seed_scenarios_from: int = 0,
        forced_openings_frac: float = 0.0,     # > 0: per side, that share of games start from a forced opening
        forced_openings_us: Sequence[str] = FORCED_OPENINGS_US,
        forced_openings_ussr: Sequence[str] = FORCED_OPENINGS_USSR,
        aux_opp_legality: float = 0.0,
        aux_opp_legality_frac: float = 0.1,
        aux_opp_legality_min_batch: int = 4096,
        aux_opp_card: float = 0.0,       # P59 J2: CE on the opponent's next card play, at this weight (0 = off)
        aux_opp_hand: float = 0.0,       # P59 J3: BCE on the opponent's hidden hand, at this weight (0 = off)
        aux_opp_hand_frac: float = 0.25,  # P59 J3: the share of decisions that carry the hand target
        mode_cf_coef: float = 0.0,
        mode_cf_subsample: int = 16,
        mode_cf_playouts: int = 1,
        mode_cf_from: int = 0,
        turn_credit_coef: float = 0.0,     # P32 B4': CE toward turn-end priced targets. 0 = off
        turn_credit_budget: int = 64,
        turn_credit_worlds: int = 16,
        turn_credit_beta: float = 10.0,
        turn_credit_k: float = 9.0,
        turn_credit_floor: float = 1e-3,
        turn_credit_nested_p: float = 0.0,
        turn_credit_nested_share: float = 0.33,
        turn_credit_narrow_share: float = 0.5,
        turn_credit_cap: int = 12,
        turn_credit_steps: int = 4,
        turn_credit_batch: int = 512,
        turn_credit_buffer: int = 8192,
        turn_credit_workers: int = 0,
        force_applicable_events: Sequence[str] = (),
        force_event_frac: float = 0.1,
        force_events_from: int = 0,
        force_event_credit: str = "own",
        floor_rows_kind: str = "play_mode_and_events",
        setup_mc_coef: float = 1.0,
        setup_mc_min_batch: int = 512,
        aux_own_coef: float = 0.0,
        aux_vp_coef: float = 0.0,
        aux_sample_frac: float = 0.1,
        aux_min_batch: int = 4096,
        aux_card_coef: float = 0.0,
        aux_card_sample_frac: float = 0.0005,
        aux_card_min_batch: int = 2048,
        aux_card_buffer: int = 65536,
        aux_card_steps: int = 4,
        aux_card_batch: int = 512,
        cuda_graphs: bool = True,
        compile_update: str = "off",
        z_loss_coef: float = 0.0,
        logit_gap_coef: float = 0.0,   # gap penalty: coef * mean relu(top - z - gap)^2 over legal moves
        logit_gap: float = 7.0,
        zero_avoid_coef: float = 0.0,   # P41 J1: coef * KL(uniform || pi) over the legal moves, learner rows
        zero_avoid_scope: str = "all",  # 'setup': only the learner's setup placements (P41 exploiters)
        head_l2_init_coef: float = 0.0,  # P44: coef * sum ||theta - theta_0||^2 over the policy and value heads
        value_selfplay_only: bool = False,  # P44 diagnostic: the value loss on self-play games' rows only
        value_learner_only: bool = False,   # 2026-11-20: the value loss on the learner's own decisions only
        update_learner_rows_only: bool = False,  # 2026-11-26: the update reads the learner's own rows only
        side_independent_update: bool = False,  # 2026-11-26: A39's two networks updated as two independent models
        critic_prior: bool = False,  # P46b: the win head shifted by the pool's prior for the game's opponent
        win_value_loss: str = "mse",  # 2026-11-30: 'bce' fits the win head by cross-entropy on sigmoid(2x)
        adv_filter_scope: str = "pooled",  # 2026-11-30: --adv-filter-quantile's threshold over both seats or per seat
        critic_prior_gain: str = "fixed",  # P46: 'fixed' (the turn line) or 'learned' (a critic-only gain g(s))
        critic_prior_gain_init: str = "line",  # P46: a learned gain starts at the turn line or at zero
        setup_block_lambda: bool = False,
        block_lambda: str = "off",
        phase_lock_path: Optional[str] = None,
        rollouts_per_update: int = 1,  # P61: K consecutive rollouts before each update (1: one, as always)
        temperature_pairs: Optional[TemperaturePairs] = None,  # P64: per-game (US, USSR) temperatures; None: none
        zero_avoid_temp1_only: bool = False,  # P64: with the pairs, the zero-avoiding term on T = 1 rows only
        explore: Optional[ExploreWindows] = None,  # P64 3c --explore-windows: each turn's explorer, redrawn at the park
        policy_temp1_only: bool = False,  # P64 3c: the policy terms on the rows sampled at temperature 1 only
        explore_cut: bool = False,  # P64 3c part 2: every return cut at the turn boundary, nobody's pre-deal value
        overlap_rollout: bool = False,  # B1 (2026-12-14): the next rollout collected while the update runs
        level1_groups: int = 1,  # P67: each minibatch's gradient accumulated over this many groups of whole plays
        device: torch.device | str = "cuda",
    ):
        #: Two arms on one machine take turns: the rollout under `<path>.rollout`, the update under
        #: `<path>.update`, so while one collects the other updates (the rollout is CPU-bound, the
        #: update GPU-bound) instead of both doing the same at once. Each arm stays exactly serial
        #: -- the same data, order and numbers -- only the wall clock changes.
        self.phase_lock_path = phase_lock_path
        #: B1, --overlap-rollout (owner, 2026-12-14): iteration k's update trains on the rollout collected during
        #: iteration k-1, by the weights from before update k-1, while rollout k+1 is collected (ai/training/overlap.py).
        #: `_overlap` holds its state from the first overlapped iteration on; None with the flag off.
        self.overlap_rollout = bool(overlap_rollout)
        self._overlap: Optional[OverlapState] = None
        self.device = torch.device(device if (torch.cuda.is_available() and device == "cuda") else ("cuda" if torch.cuda.is_available() and str(device).startswith("cuda") else "cpu"))
        self.active_net = active_net.to(self.device)
        #: P64 3c (--explore-windows, owner 2026-12-08): sharp play by default, exploration in windows. Each turn draws
        #: its explorer -- nobody, the US or the USSR -- whose moves that turn sample at the explorer's temperature,
        #: every other move at the sharp one (headline card choices at 1 for both seats under "t1"). Carried by the
        #: pairs' plumbing: the three draws are three pairs (`ExploreWindows.pairs`), redrawn at each turn's pre-deal
        #: park instead of once a game, so the value inputs on every row say who explores this turn. None: no windows.
        self.explore: Optional[ExploreWindows] = explore
        if explore is not None:
            if temperature_pairs is not None:
                raise ValueError("--explore-windows draws each turn's temperatures; --temperature-pairs each game's: "
                                 "give one, not both")
            if float(predeal_value_coef) <= 0.0:
                raise ValueError("--explore-windows redraws each turn's explorer at the turn's pre-deal park: it needs "
                                 "the pre-deal capture (--predeal-value-coef > 0)")
            temperature_pairs = explore.pairs()
        #: P64 (--temperature-pairs): each game's (US, USSR) sampling temperatures, drawn from these when it starts;
        #: the network's value heads read the pair (`ai/training/temperature_pairs.py`). None: every move sampled at
        #: the policy, as always.
        self.temp_pairs: Optional[TemperaturePairs] = temperature_pairs
        if (temperature_pairs is not None) != has_value_temp_inputs(self.active_net):
            raise ValueError("--temperature-pairs and a network whose value heads read the pair go together: "
                             + ("the network has no temperature inputs (build it with value_temp_inputs)"
                                if temperature_pairs is not None else
                                "this network's value heads read a temperature pair; give --temperature-pairs"))
        # P23 / E4.1: the learner decides in the merged-influence view. Pool opponents decide in
        # their own (OpponentPool.merged), so each env's two sides are set per iteration; see
        # `_apply_views`. The searcher builds E4 masks for its targets, so the two are not
        # combined until it learns the other view -- refused here rather than mis-targeted.
        self.merged_influence = bool(merged_influence)
        # P42: the learner decides in the macro view (the until-control slots); exclusive with the merged view.
        self.macro_influence = bool(macro_influence)
        if self.merged_influence and self.macro_influence:
            raise ValueError("--merged-influence and --macro-influence are separate action views; pick one")
        #: The learner's action view as the runner takes it: 0 E4, 1 merged (E4.1), 2 macro (P42).
        self.action_view = 1 if self.merged_influence else 2 if self.macro_influence else 0
        # R49 (P33): the rollout root's greedy-continuation value as v_win's target, with no policy target.
        rollout_values = search_rollout_horizon > 0 and search_value_beta > 0.0 and search_ce_coef <= 0.0
        #: The rollout teacher's root, one config for the in-process teacher and its worker processes alike.
        teacher_cfg = RolloutConfig(k=int(search_rollout_k), worlds=int(search_rollout_worlds),
                                    horizon=int(search_rollout_horizon), rule="z2", stop=str(search_rollout_stop),
                                    cuda_graphs=bool(cuda_graphs), leaf_side=str(search_rollout_leaf_side))
        if rollout_values and (search_gumbel_k > 0 or search_workers > 0 or search_teacher_policy):
            raise ValueError("rollout-root value targets (--search-value-beta with --search-rollout-horizon) "
                             "take no --search-gumbel-k, --search-workers or --search-teacher-policy")
        if search_rollout_horizon > 0 and not rollout_values and (
                search_gumbel_k > 0 or search_ce_coef <= 0.0 or search_value_beta > 0.0):
            raise ValueError("rollout-root targets (--search-rollout-horizon) replace the Gumbel root: policy targets "
                             "need --search-ce-coef > 0 and neither --search-gumbel-k nor --search-value-beta; value "
                             "targets (R49) need --search-value-beta > 0 and --search-ce-coef 0")
        if search_teacher_policy and (search_teacher_net is None or search_ce_coef <= 0.0 or search_gumbel_k > 0
                                      or search_rollout_horizon > 0 or search_workers > 0):
            raise ValueError("--search-teacher-policy targets a frozen teacher's raw policy: it needs "
                             "--search-teacher-checkpoint and --search-ce-coef > 0, and no other searcher")
        if search_workers > 0 and (search_rollout_horizon <= 0 or search_teacher_net is None):
            raise ValueError("--search-workers prices rollout-root targets of a frozen teacher: it needs "
                             "--search-rollout-horizon > 0 and --search-teacher-checkpoint")
        if search_value_beta > 0.0 and search_gumbel_k <= 0 and not rollout_values:
            raise ValueError("search values into the critic need the Gumbel root (T2, --search-gumbel-k > 0) "
                             "or the rollout root's continuation (R49, --search-rollout-horizon > 0, no CE)")
        if self.merged_influence and (search_ce_coef > 0.0 or search_value_beta > 0.0):
            raise ValueError("--merged-influence with search CE is not supported: the searcher's "
                             "targets are built in the E4 view (P23)")
        if self.macro_influence and (search_ce_coef > 0.0 or search_value_beta > 0.0):
            raise ValueError("--macro-influence with search CE is not supported: the searcher's "
                             "targets are built in the E4 view (P42)")

        if reference_net is not None:
            self.reference_net = reference_net.to(self.device)
        else:
            self.reference_net = copy.deepcopy(self.active_net).to(self.device)
        self.reference_net.eval()

        self.num_envs = num_envs if env is None else env.num_envs
        self.buffer_size = buffer_size
        self.batch_size = min(batch_size, self.num_envs * self.buffer_size)
        self.lr = lr
        self.eta = eta
        self.clip_eps = clip_eps
        # P15-X4b. A searcher used ONLY to produce cross-entropy targets: rollouts keep sampling
        # from the raw policy, so the state distribution is identical to the baseline's and the
        # arm stays one factor. Acting on the search policy is a different experiment.
        self.search_ce_coef = float(search_ce_coef)
        # P32: distil a frozen teacher's policy on the learner's own decisions in one seat -- a
        # seat-locked exploiter that plays that seat better than this network does. KL(teacher
        # || policy) beside the RL loss; rollouts and everything else are unchanged.
        self.teacher_coef = float(teacher_coef)
        self.teacher_seat = int(teacher_seat)
        self.teacher_net: Optional[nn.Module] = None
        if self.teacher_coef > 0.0:
            if teacher_net is None:
                raise ValueError("teacher_coef > 0 needs a teacher_net")
            self.teacher_net = teacher_net.to(self.device).eval()
            for _p in self.teacher_net.parameters():
                _p.requires_grad_(False)
        # P32 T2: the target for v_win at a searched decision is (1 - beta) * the lambda-return +
        # beta * the search value -- the improved policy's expected completed Q at the root. The
        # policy loss and the advantages are untouched, so it cannot flatten the policy.
        self.search_value_beta = float(search_value_beta)
        self._searcher: Optional[Any] = None   # BatchedMCTS (Gumbel / PUCT) or RolloutTeacher
        #: P36's gated active search (ai/training/active_search.py), set by the pipeline after
        #: construction: the root plays a fraction of the learner's entry decisions as environment
        #: once its gate is open, and its improved policy is the search-CE target there.
        self.active_search: Optional[Any] = None
        #: P40 Arm S's searched opponent (ai/training/searched_opponent.py), set by the pipeline after
        #: construction: in a block of envs the opponent's side is a lagged snapshot of the learner with
        #: the rollout root at its searched decisions, its games held while the root's batch fills.
        self.searched_opp: Optional[Any] = None
        if self.search_ce_coef > 0.0 or self.search_value_beta > 0.0:
            # The network the searcher runs: the one being trained, or a frozen teacher. Searching
            # with the learner closes a loop -- targets built from the network follow it as it
            # changes (R29: target entropy 0.17 -> 0.53 behind the policy's 0.21 -> 0.93); a frozen
            # teacher's targets hold still, which is what standard distillation relies on.
            if search_teacher_net is not None:
                search_teacher_net = search_teacher_net.to(self.device).eval()
                for _p in search_teacher_net.parameters():
                    _p.requires_grad_(False)
            if rollout_values:
                # R49: greedy continuations from pi_ref -- the learner's own frozen snapshot, refreshed in
                # place with the reference policy (a frozen teacher if one is given).
                self._searcher = ContinuationValues(
                    search_teacher_net if search_teacher_net is not None else self.reference_net,
                    RolloutConfig(k=1, worlds=int(search_rollout_worlds), horizon=int(search_rollout_horizon),
                                  rule="argmax", stop=str(search_rollout_stop), cuda_graphs=bool(cuda_graphs),
                                  leaf_side=str(search_rollout_leaf_side)),
                    device=self.device, subsample=search_subsample, node_filter=search_node_filter)
            elif search_teacher_policy:
                # The control for the rollout teacher: the teacher's own policy, no search.
                self._searcher = TeacherPolicyTargets(search_teacher_net, device=self.device,
                                                      subsample=search_subsample, node_filter=search_node_filter)
            elif search_rollout_horizon > 0:
                # The rollout root as the teacher's search (R32's mechanics, another searcher): its
                # candidates' rollout values give the improved policy (ai/search/rollout_root.py).
                self._searcher = RolloutTeacher(
                    search_teacher_net if search_teacher_net is not None else active_net, teacher_cfg,
                    device=self.device, subsample=search_subsample, node_filter=search_node_filter)
            else:
                self._searcher = BatchedMCTS(
                    search_teacher_net if search_teacher_net is not None else active_net, device=self.device,
                    config=BatchedMCTSConfig(
                        simulations=search_sims, temperature=0.0, auto_advance=True,
                        advance_root=False, determinize=True,
                        node_filter=search_node_filter, subsample=search_subsample,
                        # P32 T1: the Gumbel root's improved policy as the target instead of visit
                        # counts -- sharp where the search agrees, moved where its values differ.
                        gumbel_k=int(search_gumbel_k), gumbel_scale=1.0,
                        fpu_reduction=0.2 if search_gumbel_k > 0 else 0.0,
                        gumbel_prior_temperature=float(search_prior_temperature),
                        # A per-side network's tree reads one side's critic only (owner, 2026-11-26); a single
                        # network's keeps each node's mover's, as every searched run before it did.
                        value_side="searcher" if is_side_split(
                            search_teacher_net if search_teacher_net is not None else active_net) else "mover"),
                    featurise_capacity=SEARCH_CHUNK)
            if rollout_values:
                print(f"[R49] rollout-root value targets: beta {search_value_beta}, {search_rollout_worlds} worlds, "
                      f"horizon {search_rollout_horizon}, stop {search_rollout_stop}, leaves read from the "
                      f"{search_rollout_leaf_side}'s side, subsample {search_subsample}, from "
                      f"{'the frozen teacher' if search_teacher_net is not None else 'pi_ref'}", flush=True)
            print(f"[X4b] search CE on: coef {self.search_ce_coef}, {search_sims} sims, "
                  f"{search_node_filter}, subsample {search_subsample}"
                  + (f", rollout-root targets k={search_rollout_k}, {search_rollout_worlds} worlds, horizon "
                     f"{search_rollout_horizon}" if search_rollout_horizon > 0 else
                     f", Gumbel improved-policy targets k={search_gumbel_k}, root T={search_prior_temperature}"
                     if search_gumbel_k > 0 else ", visit-count targets"), flush=True)
        self.search_gumbel_k = int(search_gumbel_k)
        self.search_rollout_horizon = int(search_rollout_horizon)
        self.search_teacher_policy = bool(search_teacher_policy)
        #: With workers, the queued decisions are streamed to them during the rollout and collected
        #: at its end, so the targets land on this rollout's rows as before (ai/training/search_workers.py).
        self._search_pool: Optional[SearchWorkers] = None
        if search_workers > 0:
            # The same config as the in-process teacher's, whole (audit S-9.4: the workers' copy had
            # dropped cuda_graphs, and WorkerRolloutConfig every field past six).
            self._search_pool = SearchWorkers(int(search_workers), search_teacher_net, teacher_cfg, self.device)
            print(f"[X4b] the rollout-root targets are priced by {search_workers} worker processes "
                  f"beside the rollout", flush=True)
        self.search_saturated_frac = 0.0
        #: (buffer step, env, cloned state) of every decision to search this rollout; searched in
        #: one batch by `_flush_search_targets` when the rollout ends.
        self._search_queue: List[Tuple[int, int, Any]] = []
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        #: P33, the pre-deal critic: each env's turn-end park (after a turn's last action, before the
        #: deal; nobody's decision) is recorded from both sides by the runner, and joins the value loss
        #: with that side's next-decision lambda-return as its target (the result where the game ends
        #: first). _predeal_rows holds each step's parks until the update.
        #: Both extra critics' coefficients are TOTAL weights (owner, 2026-11-22, audit T-2): each term is the mean squared
        #: error over its own rows of the minibatch, times coef x vf_coef, beside the main value loss's mean over the
        #: decision rows -- so at 1.0 each term weighs as much as the main value loss, and a row weighs (decision rows /
        #: its rows) times a decision row: ~31x for a pre-deal row, ~2.7x for an afterstate row in R170.
        self.predeal_value_coef = float(predeal_value_coef)
        #: The critic at every moment of a side's turn (ai/training/afterstate_critic.py, owner 2026-11-18): right after
        #: its decision and before / after each of its die rolls, from its own perspective, with the pre-deal rows'
        #: target. Built at the first rollout (it needs the buffer's width and the env's settle mode).
        self.afterstate_value_coef = float(afterstate_value_coef)
        self.afterstate_frac = float(afterstate_frac)
        #: P52 (owner, 2026-11-20): the update's network forwards under bf16 autocast, their outputs cast back to fp32
        #: before any loss. The rollout keeps fp32 (its CUDA graphs and the stored log-probs). A numerics change.
        self.update_bf16 = bool(update_bf16)
        #: P52b (owner, 2026-11-21): under --update-bf16 the heads run in fp32 from an fp32 copy of the trunk, so the
        #: logits PPO's ratio reads are not rounded to bf16 (rounded, 4.5% of rows left the 0.1 clip band before any
        #: learning). Sets the networks' fp32_heads each update.
        self.bf16_fp32_heads = bool(bf16_fp32_heads)
        #: P56 (owner, 2026-11-21): the policy's advantage from each side's own chain (per-player GAE) with the
        #: decision's own-view afterstate as a node; for a move followed by a die the node is the exact average over
        #: the die's distinct outcomes (the runner's roll faces), which is also the before-roll row's value target,
        #: and the roll's own luck is left out of the advantage. Value targets otherwise as configured. The decay at
        #: the node (--afterstate-lambda-opp) defaults to 1; rows in a game against a pool member keep 1.
        self.afterstate_advantage = bool(afterstate_advantage)
        self.afterstate_lambda_opp = float(afterstate_lambda_opp)
        if self.afterstate_advantage and float(afterstate_value_coef) <= 0.0:
            raise ValueError("--afterstate-advantage needs the afterstate critic (--afterstate-value-coef > 0)")
        if self.afterstate_advantage and not per_player_gae:
            # The policy's chain and the value targets must be one chain at one reach: without per-player returns the
            # value targets stay interleaved, and --gae-lambda would set two different reaches (P56 plan, T1).
            raise ValueError("--afterstate-advantage needs --per-player-gae (T1: --per-player-gae --gae-lambda 0.96)")
        if per_player_gae:
            check_per_player_gae(afterstate_value_coef, afterstate_frac, gamma)
        if not 0.0 <= self.afterstate_lambda_opp <= 1.0:
            raise ValueError(f"--afterstate-lambda-opp must be in [0, 1], got {afterstate_lambda_opp}")
        if self.bf16_fp32_heads and not self.update_bf16:
            raise ValueError("--bf16-fp32-heads needs --update-bf16")
        self.afterstate: Optional[AfterstateCapture] = None
        self._as_rows = []
        self._as_obs: Optional[torch.Tensor] = None
        self._as_tgt: Optional[torch.Tensor] = None
        self._as_kind: Optional[torch.Tensor] = None
        self._predeal_on = False
        self._predeal_rows = []
        self._pd_obs: Optional[torch.Tensor] = None
        self._pd_tgt: Optional[torch.Tensor] = None
        #: P33, the critic on searched games (ai/training/searched_games.py): workers playing whole games
        #: with the rollout root (stop=earlier, leaf=own, the measured best) on pi_ref, both sides; each
        #: decision with the game's result from its decider's side trains the value head only.
        self.searched_games_workers = int(searched_games_workers)
        self.searched_games_envs = int(searched_games_envs)
        self.searched_value_coef = float(searched_value_coef)
        self.searched_value_batch = int(searched_value_batch)
        self._sg: Optional[SearchedGames] = None
        self._sg_cap = int(searched_value_buffer)
        self._sg_obs: Optional[torch.Tensor] = None
        self._sg_tgt: Optional[torch.Tensor] = None
        self._sg_size = 0
        self._sg_next = 0
        if self.searched_games_workers > 0 and self.searched_value_coef <= 0.0:
            raise ValueError("--searched-games-workers needs --searched-value-coef > 0 (the rows train nothing else)")
        self.vp_coef = vp_coef
        self.value_dist_coef = value_dist_coef
        # P1 advantage filtering. Samples whose |advantage| falls below this quantile of the
        # minibatch are dropped from the *policy* term only; the value head still sees every
        # sample, which is the point -- the critic needs the uninformative states too.
        # 0.0 disables it. It changes the effective batch size, so it is screened as its own
        # factor rather than folded into the categorical change.
        self.adv_filter_quantile = float(adv_filter_quantile)
        self.defcon_coef = defcon_coef
        if defcon_coef > 0.0 and not hasattr(self.active_net, "forward_with_risk"):
            raise ValueError(
                f"--defcon-coef={defcon_coef} was requested but "
                f"{type(self.active_net).__name__} has no DEFCON-risk head. It is "
                f"implemented for v1 and v2; adding it to another architecture means "
                f"giving that class defcon_risk_head and forward_with_risk."
            )
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.num_epochs = num_epochs
        self.ref_update_freq = ref_update_freq
        self.max_grad_norm = max_grad_norm
        self.slice_turn_boundaries = slice_turn_boundaries
        #: Bootstrap from V(s_{t+1}, p_t) instead of -V(s_{t+1}, p_{t+1}). Off by default: it
        #: changes what the critic is trained on, so it is an arm, not a correction applied
        #: silently. See `RolloutBuffer.compute_gae`.
        self.same_perspective_bootstrap = same_perspective_bootstrap
        #: Compute GAE within each player's own subsequence of decisions instead of over the
        #: interleaved one, which removes the cross-perspective bootstrap entirely rather than
        #: patching its sign. Off by default. See RolloutBuffer._gae_per_player.
        self.per_player_gae = per_player_gae
        self.priority_alpha = priority_alpha
        self.temperature_schedule = temperature_schedule

        # Forced opening exploration. The setup placement saturates: measured on E3-30-28 @240M
        # the chosen opening carries a logit 16.56 above the runner-up, so softmax gives it
        # p = 1 - 6e-8 even at tau = 1.0, and the rollout schedule samples at tau in [0.10, 0.50],
        # which is *sharper* still. No temperature reaches an alternative -- at tau=1 the second
        # choice comes up once per 16 million games -- so exploring the opening at all requires
        # overriding the action, not softening the distribution.
        #
        # The forced action is stored as the action taken, and its log-prob is the policy's own
        # log-prob of it, so the PPO ratio still starts at 1.0 and the transition trains normally.
        self.setup_explore_frac = float(setup_explore_frac)
        self._setup_explore_env = np.zeros(self.num_envs, dtype=bool)
        #: P49b arm S (owner, 2026-11-18): in a drawn share of games (each game drawn at its start) the LEARNER's
        #: setup placements are a uniform legal choice made by the environment -- learner 0 on those rows, so no
        #: policy gradient and out of the learner's statistics, the stored log-prob the policy's own; the rest of
        #: the game is the learner's and is trained as usual, the critic on all of it. The opponent's setup is its
        #: own. Unlike --setup-explore-frac (both sides, trained on).
        self.setup_random_frac = float(setup_random_frac)
        self._rs_rng = np.random.default_rng(54_321)
        self._rs_game = self._rs_rng.random(self.num_envs) < self.setup_random_frac
        self.setup_random_forced = 0
        self.setup_random_games = 0
        if self.setup_explore_frac > 0.0:
            n_expl = int(round(self.num_envs * self.setup_explore_frac))
            self._setup_explore_env[:n_expl] = True
            print(f"[setup explore] forcing a uniform legal opening in {n_expl}/{self.num_envs} "
                  f"envs ({self.setup_explore_frac:.0%}); those placements are trained on",
                  flush=True)
        #: Decisions since this env's episode began, so the SETUP check runs only where setup
        #: can still be live rather than on every step of a ~440-decision episode.
        self._ep_decisions = np.zeros(self.num_envs, dtype=np.int32)
        self._setup_rng = np.random.default_rng(12345)

        # --setup-script-frac (owner, 2026-10-02): in a drawn fraction of games both sides' setup is
        # played by one of `setup_script_openings` (tools/lib/openings.py), and those placements are
        # TRAINED as if the policy had chosen them. The stored log-prob is the policy's own, so the
        # ratio starts at 1 and the clip bounds how fast a scripted placement can rise; the credit is
        # the game result (--setup-mc-credit, required), so a scripted opening gains probability only
        # where its games beat the critic's baseline. Drawn afresh for every game.
        # --play-mode-temp (owner, 2026-10-02; the expert review's first candidate): the learner
        # samples its play-mode decision -- event, space or Ops for a chosen card -- at this
        # temperature, so events the policy gives p ~ 0.01 still get tried. Exploration only: the
        # stored log-prob is the policy's own (tau = 1), as for the rollout temperatures.
        if play_mode_temp <= 0.0:
            raise ValueError("--play-mode-temp must be positive")
        self.play_mode_temp = float(play_mode_temp)
        self.setup_script_frac = float(setup_script_frac)
        self.setup_script_openings: Tuple[str, ...] = tuple(setup_script_openings)
        self._script_open = np.full(self.num_envs, -1, dtype=np.int32)      # -1: its own setup
        self._script_cursor = {1: np.zeros(self.num_envs, dtype=np.int32),
                               -1: np.zeros(self.num_envs, dtype=np.int32)}
        self._script_rng = np.random.default_rng(67890)
        self._script_games = np.zeros(2, dtype=np.int64)                   # (scripted, own) games drawn
        self._script_scripts: List[Dict[int, List[int]]] = []
        if self.setup_script_frac > 0.0:
            if not 0.0 < self.setup_script_frac <= 1.0:
                raise ValueError("--setup-script-frac must be in (0, 1]")
            if not self.setup_script_openings:
                raise ValueError("--setup-script-frac needs at least one opening")
            if not setup_mc_credit:
                raise ValueError(
                    "--setup-script-frac needs --setup-mc-credit: the scripted placements are trained "
                    "on the game result; through the lambda-return their credit would be the critic's "
                    "view of openings it has barely seen")
            if self.setup_explore_frac > 0.0:
                raise ValueError("--setup-script-frac and --setup-explore-frac both override setup actions")
            for name in self.setup_script_openings:
                o = OPENINGS.get(name)
                if o is None or {"US", "USSR"} - set(o):
                    raise ValueError(f"opening {name!r} is unknown or does not script both sides")
                self._script_scripts.append({1: [_NODE + c for c in o["US"]],
                                             -1: [_NODE + c for c in o["USSR"]]})
            self._script_draw(np.arange(self.num_envs))
            print(f"[setup script] {self.setup_script_frac:.0%} of games set up by one of "
                  f"{list(self.setup_script_openings)} (both sides), trained on with the policy's own "
                  f"log-prob and the game result as credit", flush=True)

        # P31 1a (owner 2026-10-06): a uniform floor in the learner's BEHAVIOUR policy at play-mode
        # decisions and the non-country choices inside events, mu = (1 - eps) pi + eps uniform. The
        # stored log-prob stays log pi; each sample's surrogate is weighted by pi_old / mu (see
        # apply_floor for why the ratio must not be taken against mu). Learner rows only:
        # a frozen opponent's actions are the environment. eps follows floor_eps(): 0 before
        # floor_from, then constant, then linear to 0 over floor_anneal_steps from floor_anneal_from.
        if play_mode_floor < 0.0 or play_mode_floor >= 1.0:
            raise ValueError("--play-mode-floor must be in [0, 1)")
        if floor_scope not in ("all", "seeded"):
            raise ValueError("--floor-scope must be 'all' or 'seeded'")
        if floor_scope == "seeded" and play_mode_floor > 0.0 and not seed_scenarios:
            raise ValueError("--floor-scope seeded needs --seed-scenarios: there are no seeded games")
        self.play_mode_floor = float(play_mode_floor)
        self.floor_scope = str(floor_scope)
        if floor_rows_kind not in ("play_mode_and_events", "event_choices"):
            raise ValueError("--floor-rows must be play_mode_and_events or event_choices")
        self.floor_rows_kind = str(floor_rows_kind)
        self.floor_from = int(floor_from)
        self.floor_anneal_from = None if floor_anneal_from is None else int(floor_anneal_from)
        self.floor_anneal_steps = int(floor_anneal_steps)
        self._floor_stats = torch.zeros(3, dtype=torch.float64, device=self.device)  # rows, uniform draws, learner rows
        #: The floor's per-sample behaviour weight pi_old / mu over the buffer, flat [T * N]; 1 off
        #: the floor. Applied to the surrogate outside the clip (see apply_floor).
        self._behaviour_w: Optional[torch.Tensor] = None
        if self.play_mode_floor > 0.0:
            print(f"[floor] eps {self.play_mode_floor:g} at play-mode and in-event choices "
                  f"({self.floor_scope} games), from {self.floor_from:,} steps"
                  + (f", annealed to 0 over {self.floor_anneal_steps:,} from {self.floor_anneal_from:,}"
                     if self.floor_anneal_from is not None else "")
                  + "; corrected by the weight pi_old / mu on the surrogate", flush=True)
        # P31 1b (owner 2026-10-06): in a drawn fraction of games, the listed precursor events are
        # played for the US as ENVIRONMENT -- stored with learner = 0, so no policy gradient.
        self.seeder: Optional[ScenarioSeeder] = None
        self._seed_started = False
        if seed_scenarios:
            if seed_frac <= 0.0:
                raise ValueError("--seed-scenarios needs --seed-frac > 0")
            self.seeder = ScenarioSeeder(list(seed_scenarios), float(seed_frac), self.num_envs,
                                         start_step=int(seed_scenarios_from))
            print(f"[seed scenarios] {list(seed_scenarios)} forced as environment in "
                  f"{seed_frac:.0%} of games from {int(seed_scenarios_from):,} steps (no policy "
                  f"gradient on the forced plays)", flush=True)
        elif seed_frac > 0.0:
            raise ValueError("--seed-frac needs --seed-scenarios")
        # Owner 2026-10-13: openings forced as environment, independently per side
        # (ai/training/forced_openings.py) -- the network learns to play on from them.
        self.opening_seeder: Optional[OpeningSeeder] = None
        self._openings_started = False
        if forced_openings_frac > 0.0:
            self.opening_seeder = OpeningSeeder(float(forced_openings_frac), list(forced_openings_us),
                                                list(forced_openings_ussr), self.num_envs)
            print(f"[forced openings] each side, independently, in {forced_openings_frac:.0%} of games: US "
                  f"{list(forced_openings_us)}, USSR {list(forced_openings_ussr)} -- as environment (no policy "
                  f"gradient on the forced placements or the Marshall Plan headline)", flush=True)
        # Owner 2026-10-06: at the learner's play-mode decision for Wargames / Arms Race / One Small
        # Step with the event legal and applicable, play the event with probability
        # force_event_frac, trained as the policy's own (show_and_decide.ApplicableEventForcer).
        self.event_forcer: Optional[ApplicableEventForcer] = None
        #: P58 (--learner-rule): a rule imposed on the learner's rows as a restriction of their mask
        #: (tools/lib/learner_rules.py), set by the pipeline after construction; None = off, nothing changes.
        self.learner_rule: Optional[RuleTracker] = None
        if force_event_credit not in ("own", "environment"):
            raise ValueError("--force-event-credit must be own or environment")
        #: "own": the forced event is the learner's play (learner 1, log pi); "environment": as P31 1b,
        #: learner 0 -- no policy gradient on it, the decisions after it are the policy's own.
        self.force_event_credit = str(force_event_credit)
        if force_applicable_events:
            self.event_forcer = ApplicableEventForcer(list(force_applicable_events), float(force_event_frac),
                                                      start_step=int(force_events_from))
            print(f"[force events] {list(force_applicable_events)}: event played in "
                  f"{float(force_event_frac):.0%} of the learner's applicable plays from "
                  f"{int(force_events_from):,} steps, credited as "
                  f"{'the policy' + chr(39) + 's own' if force_event_credit == 'own' else 'environment'}",
                  flush=True)

        # AdamW at `weight_decay` (1e-4, every parameter, one group: what every run before P38 used, so their
        # optimiser states resume unchanged). P38 rung 1 (owner, 2026-10-24): SimBa's 1e-2 against the measured
        # growth of the policy heads' weights (20-50x a fresh head's at the plateau, P37a), with the norms' gains
        # and every bias -- the parameters of fewer than two dimensions -- left undecayed, as is standard: decaying
        # a LayerNorm's gain shrinks the normalised features themselves.
        self.optimizer = make_optimizer(self.active_net, lr, weight_decay, decay_norms_biases,
                                        betas=(float(adam_betas[0]), float(adam_betas[1])), eps=float(adam_eps),
                                        lr_mults=lr_mults, no_decay=no_decay, apart=optimizer_apart, held=optimizer_held)

        self.env = env if env is not None else TsVectorizedEnv(num_envs=self.num_envs, base_seed=int(time.time()))
        check_reward_form(self.env.reward_calc, self.per_player_gae)
        # Tier-1 critic discrimination. Holds one sample per game per turn until that
        # game's winner is known; costs an integer compare per env per step.
        self.critic_tracker = CriticTracker(num_envs=self.num_envs)
        #: Optional frozen-opponent pool. None means ordinary self-play, where the
        #: learner plays both sides and every transition receives policy gradient.
        self.opponent_pool: Any = None
        #: P48b: the restart pool (ai/training/restart_pool.py), set by the trainer when --restart-pool-frac > 0. Its
        #: environments start from pooled positions; their games train as any other, but are kept out of the
        #: whole-game statistics and the critic tracker.
        self.restart_pool: Any = None
        self._restart_judge: Any = None
        #: Which environments are pure self-play. Game statistics are reported over
        #: these only, so a pooled run stays comparable with an unpooled one.
        self._selfplay_mask = np.ones(self.num_envs, dtype=bool)
        #: The view spec's observation half: the feature set the learner reads (recorded in its
        #: weights). Every seat gets it; pool members must use the same feature set.
        self.obs_features = model_obs_features(active_net)
        if self.env is not None:
            self.env.set_obs_features(self.obs_features, self.obs_features)
        self.buffer = RolloutBuffer(
            buffer_size=self.buffer_size,
            num_envs=self.num_envs,
            # Taken from the env rather than fixed, so the buffer cannot disagree with the
            # layout the environment is actually producing. A mismatch here would be a reshape
            # error at best and a silently misaligned observation at worst.
            obs_dim=getattr(self.env, "observation_size", 4293),
            action_dim=ActionEncoder.FLAT_ACTION_SIZE,
            device=self.device,
        )
        #: P67 (research/plans/P67_two_level_network.md): a network with level 1 (ai/models/level1.py). Each env's and
        #: side's kept output (`_kept`), each buffer row's play (`_row_plays`), and the rollout's play table -- each
        #: play's level-1 observation and its rollout-time kept output. None without level 1.
        self.two_level = kept_width(active_net) > 0
        if self.two_level:
            # The age count the network came with (generic_trainer: its run's); every step the env applied for a new one.
            set_age_count(active_net, age_count_of(active_net) or AGE_APPLIED)
        self._kept: Optional[KeptState] = None
        #: A frozen P67 opponent's seat (`_kept_opponent_begin`); None unless the pool's fixed member has level 1.
        self._opp_kept: Optional[KeptOpponent] = None
        self._row_plays: Optional[torch.Tensor] = None
        #: Each buffer row's kept output's age (ai/training/two_level.py kept_age), stored as the rollout read it.
        self._row_age: Optional[torch.Tensor] = None
        self._play_obs: Optional[torch.Tensor] = None
        self._play_kept: Optional[torch.Tensor] = None
        self._two_level_checked = False
        #: P67 --level1-groups: a minibatch's forward and backward run over this many groups of its plays, one after
        #: another, and one optimiser step on their summed gradient: the ungrouped step's up to rounding, with a group's
        #: activations held at a time instead of the minibatch's (so --ladder-token-chunk's recompute is not needed).
        self.level1_groups = int(level1_groups)
        if self.level1_groups < 1 or (self.level1_groups > 1 and not self.two_level):
            raise ValueError(f"--level1-groups {level1_groups}: at least 1, and more than 1 only for a network with level 1")
        self.buffer.per_seat_adv_norm = bool(per_seat_adv_norm)
        self.buffer.adv_norm_learner_only = bool(adv_norm_learner_only)
        #: P24: the temperature pool opponents play at in rollouts; None samples them exactly as
        #: the learner is sampled, as every run before it did.
        self.opponent_temperature: Optional[float] = (
            None if opponent_temperature is None else float(opponent_temperature))
        # P25 3j-3l, the levers that act on the collapse loop's own closing points. Each is off at
        # 0 and off leaves the update bitwise unchanged. None is defined together with WoLF or
        # per-seat normalisation, so those combinations are refused rather than half-applied.
        if adv_norm_floor < 0.0 or entropy_ceiling < 0.0 or target_kl < 0.0:
            raise ValueError("adv_norm_floor, entropy_ceiling and target_kl must be >= 0")
        if (adv_norm_floor > 0.0 or entropy_ceiling > 0.0 or target_kl > 0.0) and wolf_seat_weight:
            raise ValueError("the P25 3j-3l levers are not defined together with --wolf-seat-weight")
        if adv_norm_floor > 0.0 and per_seat_adv_norm:
            raise ValueError("--adv-norm-floor floors the shared divisor; it is not defined with "
                             "--per-seat-adv-norm")
        #: 3j: see RolloutBuffer.adv_norm_floor.
        self.buffer.adv_norm_floor = float(adv_norm_floor)
        #: 3k, --entropy-ceiling: a one-sided, per-seat entropy coefficient. Once per iteration,
        #: after grace_steps, c_seat -= lr * (H_seat - ceiling), clipped to [min_coef, ent_coef],
        #: with H_seat the seat's mean rollout entropy. It never exceeds ent_coef, so below the
        #: ceiling it is the fixed bonus; above it the bonus shrinks and then becomes a penalty.
        #: One-sided because a two-sided target would also push a sharpening seat back up.
        self.entropy_ceiling = float(entropy_ceiling)
        self.entropy_ceiling_lr = float(entropy_ceiling_lr)
        self.entropy_ceiling_min_coef = float(entropy_ceiling_min_coef)
        self.entropy_ceiling_grace_steps = float(entropy_ceiling_grace_steps)
        self.ent_coef_seat: Dict[int, float] = {1: float(ent_coef), -1: float(ent_coef)}
        #: 3l, --target-kl: per-seat early stopping. In each minibatch a seat's approximate KL
        #: from the rollout policy, E[(r - 1) - log r] over its own decisions, is measured before
        #: the step; once it exceeds the target the seat's policy terms are masked out for the rest
        #: of the update (the value loss continues). The per-seat KL is logged whether or not the
        #: target is set, because the target is chosen from the controls' own distribution.
        self.target_kl = float(target_kl)
        #: --entropy-normalize: the bonus rewards entropy / log(legal) per decision; see bonus_entropy.
        self.entropy_normalize = bool(entropy_normalize)
        #: --setup-entropy-floor: a one-sided entropy FLOOR on the learner's setup placements, in
        #: nats. A setup placement pushed to p ~ 1 is never sampled differently again, and both the
        #: policy gradient and the ordinary entropy bonus vanish there, so the opening locks,
        #: good or bad (research/log/E5_11_setup_lock_and_critic_views.md). An extra bonus on setup
        #: decisions only, whose coefficient moves by lr x (floor - rollout setup entropy) each
        #: iteration within [0, max_coef]: zero while the setup is above the floor, so it acts
        #: only once the opening starts to lock. Normalised like the ordinary bonus (per learner
        #: decision), so a coefficient of 0.01 is the ordinary bonus again on those decisions.
        if setup_entropy_floor < 0.0 or setup_entropy_lr < 0.0 or setup_entropy_max_coef < 0.0:
            raise ValueError("setup_entropy_floor, setup_entropy_lr and setup_entropy_max_coef must be >= 0")
        self.setup_entropy_floor = float(setup_entropy_floor)
        self.setup_entropy_lr = float(setup_entropy_lr)
        self.setup_entropy_max_coef = float(setup_entropy_max_coef)
        self.setup_ent_coef = 0.0
        #: --setup-mc-credit: the learner's setup placements are credited with the GAME RESULT
        #: (Monte Carlo, lambda = 1 to the end), not the lambda-return. With gamma 1 and lambda
        #: 0.98 a setup placement's GAE weights the result by ~0.98^(decisions to the end), i.e.
        #: <= 0.01, so the setup learns only from the critic's values of the positions just after
        #: it -- and the critic over-rates unfamiliar openings 3-4x
        #: (research/log/E5_11_setup_lock_and_critic_views.md). Ataraxos trains its setup on MC
        #: returns for the same reason. A game outlasts a rollout, so each setup decision waits in
        #: a per-env pending list until its game ends, then joins a ready batch trained with the
        #: PPO clip against the log-prob it was sampled with; advantage = result - V(s), the critic
        #: only as a baseline. Setup rows are dropped from the ordinary surrogate; the entropy
        #: bonus (and --setup-entropy-floor) and the KL to pi_ref still apply to them there.
        self.setup_mc_credit = bool(setup_mc_credit)
        self.setup_mc_coef = float(setup_mc_coef)
        self.setup_mc_min_batch = int(setup_mc_min_batch)
        self._setup_pending: List[List[Tuple[Any, ...]]] = [[] for _ in range(self.num_envs)]
        self._setup_ready: List[Tuple[Any, ...]] = []
        #: P29 bet 2, --aux-ownership / --aux-vp-margin: auxiliary targets from each game's end --
        #: who controls every country (mine / the opponent's / neither, in the mover's frame) and
        #: the final VP margin -- read by extra heads on the trunk (LadderNet.forward_aux). A game
        #: outlasts a rollout, so a sampled fraction of positions (--aux-sample-frac, observations
        #: kept at half precision) waits per env until its game ends, as the setup credit does, and
        #: the labelled batch is trained in its own step once --aux-min-batch are ready.
        self.aux_own_coef = float(aux_own_coef)
        self.aux_vp_coef = float(aux_vp_coef)
        self.aux_sample_frac = float(aux_sample_frac)
        self.aux_min_batch = int(aux_min_batch)
        self.aux_targets = self.aux_own_coef > 0.0 or self.aux_vp_coef > 0.0
        self._aux_pending: List[List[Tuple[Any, int]]] = [[] for _ in range(self.num_envs)]
        self._aux_ready: List[Tuple[Any, np.ndarray, float]] = []
        if self.aux_targets:
            if not getattr(self.active_net, "aux_heads", False):
                raise ValueError("--aux-ownership / --aux-vp-margin need a network built with aux heads")
            self.env.record_final_control = True
        #: P30, --aux-card-events: for every card in the mover's hand, what its event would do on
        #: this board and what its Ops could take (ai.training.card_event_targets), predicted by a
        #: per-card head on the trunk (LadderNet.forward_card_aux). Labelled by the engine at the
        #: moment of the decision, so a sampled position (--aux-card-sample-frac) is ready at once.
        #: Labelling costs engine calls in Python, so few positions are labelled; they go into a
        #: FIFO buffer (--aux-card-buffer) and, once --aux-card-min-batch are in it, every iteration
        #: takes --aux-card-steps optimiser steps on minibatches of --aux-card-batch drawn from it.
        #: Reusing the buffer is the point: P29 bet 2 trained each labelled batch once, a few hundred
        #: steps in a run, and its head never reached the trunk.
        self.aux_card_coef = float(aux_card_coef)
        self.aux_card_sample_frac = float(aux_card_sample_frac)
        self.aux_card_min_batch = int(aux_card_min_batch)
        self.aux_card_buffer = int(aux_card_buffer)
        self.aux_card_steps = int(aux_card_steps)
        self.aux_card_batch = int(aux_card_batch)
        self._card_ready: List[CardAuxRow] = []
        self._card_labelled = 0
        self._card_label_seconds = 0.0
        if self.aux_card_coef > 0.0 and not getattr(self.active_net, "card_aux", False):
            raise ValueError("--aux-card-events needs a network built with the card-event head")
        # P31 1d: the opponent's legality at its next decision (see _opp_legal_record).
        self.aux_opp_legality = float(aux_opp_legality)
        self.aux_opp_legality_frac = float(aux_opp_legality_frac)
        self.aux_opp_legality_min_batch = int(aux_opp_legality_min_batch)
        if self.aux_opp_legality > 0.0 and not getattr(self.active_net, "opp_legal_aux", False):
            raise ValueError("--aux-opp-legality needs a network built with the opponent-legality head")
        if not 0.0 < self.aux_opp_legality_frac <= 1.0:
            raise ValueError("--aux-opp-legality-frac must be in (0, 1]")
        # P59's second arm (ai/training/opponent_heads.py): the opponent's next card play (J2) and its hidden hand (J3),
        # training-only heads whose losses join the update's, per side under --side-independent-update.
        self.aux_opp_card = float(aux_opp_card)
        self.aux_opp_hand = float(aux_opp_hand)
        if self.aux_opp_card > 0.0 and not getattr(self.active_net, "opp_card_aux", False):
            raise ValueError("--aux-opp-card needs a network built with the opponent's-next-card head")
        if self.aux_opp_hand > 0.0 and not getattr(self.active_net, "opp_hand_aux", False):
            raise ValueError("--aux-opp-hand needs a network built with the opponent's-hand head")
        self._opp_targets: Optional[OpponentTargets] = (
            OpponentTargets(self.buffer_size, self.num_envs, self.aux_opp_card > 0.0, self.aux_opp_hand > 0.0,
                            float(aux_opp_hand_frac), seed=int(np.random.randint(1, 1 << 30)))
            if (self.aux_opp_card > 0.0 or self.aux_opp_hand > 0.0) else None)
        #: Per env, per side (0 = US, 1 = USSR): sampled positions waiting for the other side's next
        #: decision, as (observation fp16, that position's own can_opp flags).
        self._ol_pending: List[List[List[Tuple[torch.Tensor, torch.Tensor]]]] = [
            [[], []] for _ in range(self.num_envs)]
        self._ol_npend = np.zeros((self.num_envs, 2), dtype=np.int64)
        self._ol_ready: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        # P31 1c: counterfactual mode credit (ai/training/mode_cf.py). Values per option are stored
        # flat over the buffer, [T * N, A], and read in the update by each minibatch's flat index.
        self.mode_cf_coef = float(mode_cf_coef)
        self.mode_cf_from = int(mode_cf_from)
        self.mode_cf: Optional[ModeCounterfactual] = None
        self._cf_adv: Optional[torch.Tensor] = None
        self._cf_has: Optional[torch.Tensor] = None
        self._cf_stats: Dict[str, float] = {}
        if self.mode_cf_coef > 0.0:
            if self.merged_influence or self.macro_influence:
                raise ValueError("--mode-cf-coef with --merged-influence or --macro-influence is not supported: "
                                 "the playouts step E4 actions")
            self.mode_cf = ModeCounterfactual(int(mode_cf_subsample), int(mode_cf_playouts),
                                              auto_advance=bool(getattr(self.env, "_auto_advance", True)),
                                              obs_features=int(model_obs_features(self.active_net)))
            print(f"[mode cf] coef {self.mode_cf_coef:g}: every option of 1 in {int(mode_cf_subsample)} "
                  f"learner floor decisions played out ({int(mode_cf_playouts)} game(s) each), "
                  f"from {self.mode_cf_from:,} steps", flush=True)
        # P32 B4' (ai/training/turn_credit.py): sampled learner decisions priced to the end of the
        # turn at each rollout's end; their improved targets trained on after each PPO update.
        self.turn_credit: Optional[TurnCredit] = None
        if turn_credit_coef > 0.0:
            if self.merged_influence or self.macro_influence:
                raise ValueError("--turn-credit-coef with --merged-influence or --macro-influence is not "
                                 "supported: the pricing steps E4 actions")
            self.turn_credit = TurnCredit(
                turn_credit_coef, budget=turn_credit_budget, worlds=turn_credit_worlds, beta=turn_credit_beta,
                k_se=turn_credit_k, floor=turn_credit_floor, nested_p=turn_credit_nested_p,
                nested_share=turn_credit_nested_share, narrow_share=turn_credit_narrow_share,
                cap=turn_credit_cap, buffer=turn_credit_buffer, steps=turn_credit_steps,
                batch=turn_credit_batch, obs_features=int(model_obs_features(self.active_net)),
                workers=turn_credit_workers)
            print(f"[turn credit] coef {turn_credit_coef:g}: {turn_credit_budget} learner decisions per rollout "
                  f"(2-{turn_credit_cap} options) priced over {turn_credit_worlds} worlds to the turn's end, "
                  f"beta {turn_credit_beta:g}, nested p {turn_credit_nested_p:g}, {turn_credit_steps} x "
                  f"{turn_credit_batch} CE steps per update"
                  + (f", priced by {turn_credit_workers} worker process(es) beside the next rollout"
                     if turn_credit_workers > 0 else ""), flush=True)
        #: P26: torch.compile for the update's forwards only (the learner's per-minibatch pass and
        #: the pi_ref log-probs). The rollout keeps its CUDA graphs of the eager network, so dynamo
        #: never runs inside a rollout; parameters are shared, so checkpoints are the eager
        #: module's. Compilation reorders arithmetic: off by default until an A/B passes.
        #: "max-autotune" is inductor's max-autotune-no-cudagraphs -- the cudagraph modes crashed
        #: with an illegal memory access beside this trainer's own graphs.
        if compile_update not in COMPILE_UPDATE_MODES:
            raise ValueError(f"compile_update must be one of {sorted(COMPILE_UPDATE_MODES)}, "
                             f"got {compile_update!r}")
        self.compile_update = str(compile_update)
        #: P67: updates still to be followed by a garbage collection (train_step).
        self._collect_after = 3 if self.two_level and self.compile_update != "off" else 0
        #: z-loss (PaLM): coef * mean(logsumexp(logits)^2) on the update's policy logits. The
        #: softmax is invariant to a common shift of the logits, so nothing else bounds their level,
        #: and it drifts upward without limit: ~350 by 240M in fp32, 2,300 median / 39,000 max by
        #: 590M in E4-57-44, and both 800M runs diverged through it (research/log/E4_long_runs.md).
        #: The penalty pulls the log-normaliser toward 0. 0 is off and leaves the update exactly as
        #: it was; the log-normaliser is logged either way (logit_lse_mean / _absmax).
        if z_loss_coef < 0.0:
            raise ValueError(f"z_loss_coef must be >= 0, got {z_loss_coef}")
        self.z_loss_coef = float(z_loss_coef)
        # A penalty on how far a legal move's logit falls below the top legal move, beyond
        # `logit_gap` (owner, 2026-10-09). A real loss term: its gradient is what it does. A
        # saturated softmax -- a losing coup led its alternatives by 28 nats, P = 1 in float32 --
        # gives policy gradient nothing to work with (it scales with 1 - P); every logit cap tried
        # either kept that (the tanh's own gradient vanishes there) or drifted the network (any
        # gradient past the cap is a signal with no effect on play, and it reaches the trunk).
        # Bounded gaps keep every move learnable at ~e^-gap.
        if logit_gap_coef < 0.0:
            raise ValueError(f"logit_gap_coef must be >= 0, got {logit_gap_coef}")
        self.logit_gap_coef = float(logit_gap_coef)
        self.logit_gap = float(logit_gap)
        # P41 J1 (Jaxcalibur's regulariser beside the entropy bonus): KL(uniform || pi) over the legal moves,
        # -mean_a log pi(a) - log|A|. It is zero-AVOIDING where entropy is not: a move at probability ~0 costs
        # -log pi without bound, so no legal move's logit can fall arbitrarily far behind -- the saturation
        # (19-33 nats) the gap penalty bounds crudely, with a gradient that is the move's own deficit.
        if zero_avoid_coef < 0.0:
            raise ValueError(f"zero_avoid_coef must be >= 0, got {zero_avoid_coef}")
        self.zero_avoid_coef = float(zero_avoid_coef)
        if zero_avoid_scope not in ("all", "setup"):
            raise ValueError(f"zero_avoid_scope must be 'all' or 'setup', got {zero_avoid_scope!r}")
        #: 'setup' keeps the floor on the opening placements only, so an opening the policy rarely plays stays
        #: reachable while every later decision trains without it (P41's exploiters of J1, owner 2026-11-03).
        self.zero_avoid_scope = str(zero_avoid_scope)
        # P64 (owner, 2026-12-08): under --temperature-pairs the zero-avoiding term only on the rows sampled at
        # temperature exactly 1 (each row's own seat's), its mean over those rows (each side's under
        # --side-independent-update): a temperature-1 row feels what it feels without pairs, and a row sampled below 1
        # feels nothing. Without it (R220) the term sat on every row, the tempered ones included: at 0.3 the rare moves
        # it lifts are almost never sampled, so nothing in the surrogate pushed them back, and the logits flattened.
        self.zero_avoid_temp1_only = bool(zero_avoid_temp1_only)
        if self.zero_avoid_temp1_only and (temperature_pairs is None or self.zero_avoid_coef <= 0.0):
            raise ValueError("--zero-avoid-temp1-only restricts the zero-avoiding term to the temperature-1 rows of "
                             "--temperature-pairs: it needs --temperature-pairs and --zero-avoid-coef > 0")
        # With no row ever sampled at 1 the row mask zeroes every row and the term is silently nothing (its normaliser
        # clamped), so refuse that as --policy-temp1-only does. Under --explore-windows the pairs are its draws, and
        # --explore-headline t1 samples every headline card choice at 1 whatever the pairs are.
        if (self.zero_avoid_temp1_only and temperature_pairs is not None
                and 1.0 not in (*temperature_pairs.us, *temperature_pairs.ussr)
                and not (explore is not None and explore.headline == "t1")):
            raise ValueError("--zero-avoid-temp1-only keeps the zero-avoiding term on the rows sampled at temperature "
                             "1, and no pair plays at 1: the term would be zero on every row")
        # P44 step 1's arm: L2 toward the initial weights on the policy and value heads (ai/training/head_l2.py).
        # theta_0 is the network as constructed here; a resume replaces it with the run's own (set_head_init).
        if head_l2_init_coef < 0.0:
            raise ValueError(f"head_l2_init_coef must be >= 0, got {head_l2_init_coef}")
        self.head_l2_init_coef = float(head_l2_init_coef)
        self.head_init: Dict[str, torch.Tensor] = (head_init_params(self.active_net)
                                                   if self.head_l2_init_coef > 0.0 else {})
        self._head_l2_pairs = head_pairs(self.active_net, self.head_init) if self.head_init else []
        # P44 diagnostic (2026-11-14): the critic fitted on self-play games only. Pool games' rows still enter GAE
        # and the policy loss; the value loss skips them, so the critic cannot learn that the side playing unlike
        # the current self (an older snapshot) tends to lose. `_value_rows` marks, per buffer row, whether its
        # game was self-play when the row was written.
        self.value_selfplay_only = bool(value_selfplay_only)
        # 2026-11-20, the both-seat exploiter collapse: against a frozen opponent in either seat, the board does not say
        # which seat is the learner's, so a critic fitted on every row blends the learner's and the opponent's
        # prospects in the same seat. Fitted on the learner's own decisions only (with --per-player-gae, so its targets
        # bootstrap from the learner's own next decision), it is only ever asked about the learner's positions.
        self.value_learner_only = bool(value_learner_only)
        if self.value_selfplay_only and self.value_learner_only:
            raise ValueError("value_selfplay_only and value_learner_only pick different rows; use one")
        self._value_rows: Optional[torch.Tensor] = None
        # 2026-11-26 (owner: "why does the US side get any updates on a USSR exploiter? It is waste of compute"): against
        # a fixed opponent, the opponent's rows leave the update entirely -- no policy, KL, entropy or value term reads
        # them, pi_ref is not evaluated on them, and the afterstate / pre-deal value rows of a seat the learner does not
        # play are dropped -- so a seat the learner never plays (a seat-locked run) receives no gradient and, its
        # gradients left None, no AdamW step or decay either. Only sound where no learner target reads a value at an
        # opponent row: --per-player-gae (each side's chain bootstraps from its own next decision; the interleaved
        # chain bootstraps every learner row from the value at the opponent's next decision, which the critic must then
        # be fitted at). The minibatches keep their number (ceil(rows / --batch-size), as with every row), each taking
        # an even share of the learner's rows: the optimizer steps per iteration and the learner rows per step are what
        # they were, the opponent's rows removed from each.
        self.update_learner_rows_only = bool(update_learner_rows_only)
        self.buffer.diag_learner_only = self.update_learner_rows_only
        if self.update_learner_rows_only:
            if not per_player_gae:
                raise ValueError("--update-learner-rows-only needs --per-player-gae: without it every learner row's "
                                 "advantage bootstraps from the critic at the opponent's next decision, so the critic "
                                 "must be fitted on the opponent's rows")
            if not adv_norm_learner_only:
                raise ValueError("--update-learner-rows-only needs --adv-norm-learner-only: the advantages are "
                                 "normalised over the rows the update reads")
            if self.value_selfplay_only:
                raise ValueError("--update-learner-rows-only and --value-selfplay-only pick different rows; use one")
        #: Per buffer row, the seat the learner plays in that row's env: 0 for both (a self-play env), else +1 / -1.
        #: Filled only under update_learner_rows_only, for the afterstate and pre-deal rows' seats.
        self._learner_seat_rows: Optional[np.ndarray] = None
        #: "us" / "ussr" when the network is one side's of a --ladder-side-nets state, taken out alone
        #: (tools/scripts/extract_side_net.py; generic_trainer.check_side_only); carried by every resume state.
        self.side_only: Optional[str] = None
        # P46b (2026-11-14): in a pool game the critic's win probability is shifted in log-odds by the pool's prior
        # for that opponent and seat (OpponentPool.prior_shift: w(turn) * beta, signed by whose decision it is), in
        # the values GAE uses, in the bootstrap and in the value loss alike; self-play rows are unshifted. The
        # network then learns the self-play value on every row, and the opponent's strength comes from the prior
        # instead of being read from style. `_prior_rows` holds each buffer row's shift for the update.
        if critic_prior and value_selfplay_only:
            raise ValueError("critic_prior and value_selfplay_only are alternative treatments of pool games; pick one")
        self.critic_prior = bool(critic_prior)
        self._prior_rows: Optional[torch.Tensor] = None
        # P46c arms A / B (owner, 2026-11-14): the weight on the prior learned instead of the turn line. The win value
        # is sigmoid(c(s) +- g(s) beta), c the win head's logit and g(s) = base(turn) + h(s), h the network's prior-gain
        # head on the trunk (LadderNet.forward_prior_gain; its last layer zero, so g starts at base): base = the turn
        # line ('line') or 0 ('zero'). h is trained with the network, by the value loss on the rows with a prior; the
        # rows keep beta and base so the update recomputes g with gradient.
        if critic_prior_gain not in ("fixed", "learned"):
            raise ValueError(f"critic_prior_gain must be 'fixed' or 'learned', got {critic_prior_gain!r}")
        if critic_prior_gain_init not in ("line", "zero"):
            raise ValueError(f"critic_prior_gain_init must be 'line' or 'zero', got {critic_prior_gain_init!r}")
        self.critic_prior_gain = critic_prior_gain
        self.critic_prior_gain_init = critic_prior_gain_init
        self.gain_learned = bool(self.critic_prior and critic_prior_gain == "learned")
        self._prior_beta_rows: Optional[torch.Tensor] = None
        self._prior_base_rows: Optional[torch.Tensor] = None
        self._prior_turn_rows: Optional[np.ndarray] = None
        self._gain_stats: Dict[str, List[float]] = {}
        self._shift_stats = [0, 0, 0.0]   # rows seen, rows shifted, sum of |shift| over them (P46)
        # 2026-11-28 (owner: "when playing against exploiters, don't forget to add prior to critic"): every moment of a
        # game against a member is the critic's against THAT member, not only its decisions. Per buffer step and env:
        # the learner's seat in its game against a whole-game member (0: self-play / no member), that member's beta in
        # that seat, and the turn -- read at the decision, before the step, so the afterstate and pre-deal rows the
        # step files take the prior of the game they belong to (`_prior_rows_for`), with the sign of their side.
        self._prior_step_seat: Optional[np.ndarray] = None
        self._prior_step_beta: Optional[np.ndarray] = None
        self._prior_step_turn: Optional[np.ndarray] = None
        #: Per trained afterstate / pre-deal row (the update's _as_obs / _pd_obs order): its signed beta and the gain's
        #: base (the turn line for a fixed gain or a learned one started at it, else 0).
        self._as_prior: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._pd_prior: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._as_prior_stats = [0, 0]     # afterstate moments captured, those with a prior (this rollout)
        if self.gain_learned and not getattr(self.active_net, "prior_gain", False):
            raise ValueError("--critic-prior-gain learned needs a network built with the prior-gain head")
        self._compiled_methods: Dict[Tuple[int, str], Tuple[nn.Module, Callable[..., Any]]] = {}
        #: --wolf-seat-weight. Each seat's PPO surrogate is scaled by `wolf_seat_weights`, driven by
        #: an exponential average of the USSR's win share in pure self-play games (both seats the
        #: current policy). The entropy bonus, the KL to pi_ref and the value loss are left
        #: unweighted, so on the losing seat the policy gradient gains on the entropy bonus, and
        #: the winning seat is held closer to pi_ref. Off by default, and off leaves the update
        #: untouched.
        self.wolf_seat_weight = bool(wolf_seat_weight)
        self.wolf_power = float(wolf_power)
        #: Games of memory in the average: each iteration's self-play games move it by
        #: alpha = min(1, games / wolf_ema_games).
        self.wolf_ema_games = float(wolf_ema_games)
        #: What the per-seat weights scale. "surrogate" (the first version, E4-38) scales the PPO
        #: surrogate alone; the unweighted entropy bonus then outweighs the down-weighted seat's
        #: policy gradient and pushes that seat toward uniform, and E4-38's entropy stayed ~1.75
        #: for 60M. "policy" scales the seat's whole policy objective -- surrogate, entropy bonus
        #: and KL to pi_ref together -- which is a per-seat learning rate, WoLF as published.
        if wolf_scope not in ("surrogate", "policy"):
            raise ValueError(f"wolf_scope must be 'surrogate' or 'policy', got {wolf_scope!r}")
        self.wolf_scope = str(wolf_scope)
        #: Half-width of the band around an even self-play split where the weights stay 1.
        self.wolf_dead_zone = float(wolf_dead_zone)
        #: "shift" (default, E4-41) or "jump": see wolf_seat_weights.
        self.wolf_dead_zone_mode = str(wolf_dead_zone_mode)
        wolf_seat_weights(0.5, 1.0, 0.0, self.wolf_dead_zone_mode)   # validates the mode
        # 2026-11-26 (owner: "nothing should mix signals for different sides. Critics from different sides should not
        # be compared, gradient normalizations should be independent, etc. It should always be effectively two
        # completely independent models"): under --side-independent-update an A39 (--ladder-side-nets) network's two
        # networks are updated as two separate models trained on their own rows. Per side s: the advantages are
        # normalised with side s's statistics alone; every loss term is a mean over side s's rows alone and the loss
        # differentiated is the sum of the two sides' losses, so side s's gradient is the one a model trained on its
        # rows alone would get (the other side's row count, values and gradients never enter it); and each side's
        # gradient is clipped to max_grad_norm on its own. What can only be one scalar decided from both sides, or a
        # step taken on both networks' pooled rows outside the PPO update, is refused (`_check_side_independent`).
        self.side_independent_update = bool(side_independent_update)
        #: --win-value-loss (owner, 2026-11-30): "bce" fits the win head -- on the decisions, the pre-deal, afterstate
        #: and searched-game rows alike -- by twice the cross-entropy of p(win) = sigmoid(2x) against (target + 1) / 2,
        #: from the head's pre-tanh x (`win_bce_rows`); "mse" is every run before, bit for bit. Each side's mean under
        #: --side-independent-update, as the squared error. v_win is still tanh(x) everywhere it is read.
        if win_value_loss not in WIN_VALUE_LOSSES:
            raise ValueError(f"--win-value-loss must be one of {WIN_VALUE_LOSSES}, got {win_value_loss!r}")
        self.win_value_loss = str(win_value_loss)
        self.win_bce = self.win_value_loss == "bce"
        if self.win_bce:
            check_win_head_logits(self.active_net)
        #: --adv-filter-scope (2026-11-30): over which rows --adv-filter-quantile's threshold is taken. "pooled" (every
        #: run before, bit for bit): the learner's kept rows of both seats together; "side": each seat's own (b_players
        #: 1 / -1), so one seat's |A| scale never sets the other's cut. Under --side-independent-update the threshold is
        #: each side's own whatever this says (that update's rule since 2026-11-26). Nothing while the quantile is 0.
        if adv_filter_scope not in ADV_FILTER_SCOPES:
            raise ValueError(f"--adv-filter-scope must be one of {ADV_FILTER_SCOPES}, got {adv_filter_scope!r}")
        self.adv_filter_scope = str(adv_filter_scope)
        #: Under side_independent_update: (the US network's parameters, the USSR network's), for per-side clipping.
        self._side_params: Optional[Tuple[List[nn.Parameter], List[nn.Parameter]]] = None
        if self.side_independent_update:
            self._side_params = side_parameters(self.active_net)
            self._check_side_independent(per_player_gae=bool(per_player_gae), adv_norm_floor=float(adv_norm_floor))
            # Per-seat normalisation, each seat from its own rows only, never the batch-wide statistics.
            self.buffer.per_seat_adv_norm = True
            self.buffer.side_independent = True
        #: Rollout forwards replayed as CUDA graphs (ai/training/graphed_forward.py): bitwise the
        #: same kernels as eager, one launch instead of ~317. The learner's and the pool
        #: opponent's graphs replay one after the other on the current stream -- see
        #: _graphed_forward for why never concurrently. CUDA only; --no-cuda-graphs is eager.
        self._graphs: Optional[GraphCache] = None
        #: The rollout's per-step host traffic without host syncs (`_fast_host_path`; --no-fast-host-copies: off), and
        #: its pinned buffers, made at the first fast rollout.
        self.fast_host_copies = True
        self._fast_host_noted = False      # the allow-list's refusal said once (`_fast_host_path`)
        self._pins: Optional[PinnedHostArrays] = None
        self._staged: Optional[StagedCopy] = None
        self._readback: Optional[ReadBack] = None
        self._pd_gather: Optional[PinnedGather] = None
        if cuda_graphs and self.device.type == "cuda":
            # P64: the learner's rollout forward carries its rows' temperature inputs after the observation.
            # P67: and a level-1 network's rows their decider's kept output.
            self._graphs = GraphCache(self.num_envs, self.buffer.obs_dim + value_input_width(self.active_net)
                                      + level1_columns(self.active_net), ActionEncoder.FLAT_ACTION_SIZE, self.device)
            # GAE's backward recursion too: ~5,000 elementwise launches per rollout, same kernels.
            self.buffer.graph_gae = True
        self.buffer.setup_block_lambda = bool(setup_block_lambda)
        self.buffer.block_lambda = str(block_lambda)
        self.buffer.block_mode()          # validates
        #: A2 needs each env's RNG state at every decision; read only when it is used.
        self._record_rngs = self.buffer.block_mode() == "same-side"
        #: The USSR's smoothed self-play win share. Starts even, and is carried in the resume
        #: state so a resumed run does not relearn it.
        self.wolf_sp_ussr = 0.5

        # Rollout temperature bands, one per quarter of the environments. The default samples at
        # the policy (DEFAULT_ROLLOUT_TEMPS); the pre-2026-09-27 bands, all below 1.0, sharpened
        # every environment and made the policy's argmax blunder universal (LEGACY_ROLLOUT_TEMPS).
        _bands = list(rollout_temps) if rollout_temps else list(DEFAULT_ROLLOUT_TEMPS)
        if len(_bands) != 4:
            raise ValueError(f"rollout_temps needs exactly 4 values, got {len(_bands)}")
        if any(t <= 0.0 for t in _bands):
            raise ValueError(f"rollout temperatures must be positive, got {_bands}")
        if self.temperature_schedule and self.num_envs > 1:
            temps = np.zeros(self.num_envs, dtype=np.float32)
            temps[0 : self.num_envs // 4] = _bands[0]
            temps[self.num_envs // 4 : self.num_envs // 2] = _bands[1]
            temps[self.num_envs // 2 : 3 * self.num_envs // 4] = _bands[2]
            temps[3 * self.num_envs // 4 :] = _bands[3]
            print(f"[rollout temps] bands {_bands} (default {list(DEFAULT_ROLLOUT_TEMPS)}; before "
                  f"2026-09-27 {list(LEGACY_ROLLOUT_TEMPS)})", flush=True)
            self.env_temps = torch.from_numpy(temps).unsqueeze(1).to(self.device)
        else:
            self.env_temps = torch.ones((self.num_envs, 1), dtype=torch.float32, device=self.device)

        self._obs_np, self._masks_np, _ = self.env.reset_all()
        self._dones_np = np.zeros(self.num_envs, dtype=np.float32)
        self._info: Dict[str, Any] = {"acting_players": np.zeros(self.num_envs, dtype=np.int32)}

        self.total_env_steps = 0
        self.steps_since_ref_update = 0
        self.total_iterations = 0

        # Frozen entropy probe, filled from the very first rollout and never resampled.
        self.entropy_probe = FixedEntropyProbe(size=ENTROPY_PROBE_SIZE)
        self.entropy_probe_interval = ENTROPY_PROBE_INTERVAL

        #: --rollouts-per-update (P61, owner 2026-12-01): K consecutive rollouts of buffer_size steps from the same
        #: num_envs games, under the networks frozen between updates, before each update. Each is collected and its
        #: returns and advantages computed exactly as a single rollout's (bootstrapped at its own end); the rows wait
        #: on the host (`RolloutStore`), and the advantages are normalised over all K rollouts' rows together. The
        #: update takes as many optimiser steps as with K = 1, each on K x batch_size rows: the gradient accumulated
        #: over K chunks of batch_size rows whose every mean is the large minibatch's (`StepDen`), then one step.
        #: 1 (the default) is the update as it was, bit for bit.
        if int(rollouts_per_update) < 1:
            raise ValueError(f"--rollouts-per-update must be >= 1, got {rollouts_per_update}")
        self.rollouts_per_update = int(rollouts_per_update)
        self._store: Optional[RolloutStore] = None
        self._loader: Optional[ChunkLoader] = None
        if self.rollouts_per_update > 1:
            self._check_rollouts_per_update(adv_norm_floor=float(adv_norm_floor))
            self.buffer.defer_normalise = True

        #: P64: each env's current game's pair (index into temp_pairs), drawn at the first rollout and when its game
        #: ends; per buffer row, the decider's temperature, its value inputs (1 - own, 1 - opponent's) and the pair.
        self._env_pair = np.zeros(self.num_envs, dtype=np.int64)
        self._pairs_started = False
        self._pairs_checked = False
        self._pair_table: Optional[torch.Tensor] = None
        self._row_temp: Optional[torch.Tensor] = None
        self._row_vin: Optional[torch.Tensor] = None
        self._row_pair: Optional[torch.Tensor] = None
        if self.temp_pairs is not None:
            self._pair_table = self.temp_pairs.table().to(self.device)
            self.set_play_pair()
            if self.explore is None:
                print(f"[temperature pairs] {' '.join(self.temp_pairs.canonical())} (US,USSR:share); each game draws "
                      f"its pair at its start; the value heads read (1 - own, 1 - opponent's) temperature, and at play "
                      f"the sharp pair {self.temp_pairs.sharp}", flush=True)
            else:
                _x = self.explore
                print(f"[explore windows] every move at T={_x.sharp:g}; each turn draws its explorer (nobody / US / "
                      f"USSR: {' / '.join(f'{w:.4g}' for w in _x.shares)}) at the game's start and at each pre-deal "
                      f"park, whose moves that turn sample at T={_x.explorer:g}; headline card choices "
                      + ("at T=1 for both seats" if _x.headline == "t1" else "at the turn's temperatures")
                      + f"; the value heads read (1 - own, 1 - opponent's) of the turn's draw, and at play the sharp "
                      f"pair {self.temp_pairs.sharp}", flush=True)
        #: P64 3c (--policy-temp1-only): the policy terms -- the PPO surrogate, the KL to pi_ref, the --target-kl stop's
        #: measurement, the zero-avoiding term and the entropy bonus -- only on the rows sampled at temperature exactly 1,
        #: each a mean over each side's own such rows, and the advantages normalised over them (each side's); the critic
        #: on every row. A row sampled below 1 then carries no policy gradient at all.
        self.policy_temp1_only = bool(policy_temp1_only)
        if self.policy_temp1_only:
            self._check_policy_temp1_only()
            if self.zero_avoid_coef > 0.0:
                # The zero-avoiding term is one of the policy terms: its rows are the temperature-1 rows too.
                self.zero_avoid_temp1_only = True
        #: Per buffer row under --policy-temp1-only, whether it was sampled at temperature 1 (the rows the policy terms
        #: and the advantages' statistics read); set before GAE each rollout.
        self._row_t1: Optional[torch.Tensor] = None
        #: P64 3c part 2 (--explore-cut, owner 2026-12-08: "Critic: lets use cut"): no value depends on a future or a
        #: past draw. Every return is cut at each turn boundary that does not end the game -- the row whose move ends
        #: the turn, the step its pre-deal park is filed at -- and continues from each side's pre-deal value read at
        #: the inputs of a turn nobody explores, whatever the next turn's draw: the win return, the node chain's
        #: advantage, the VP return, and the afterstate and pre-deal rows' targets. (2, T, N) per rollout, NaN off the
        #: cut rows: each side's win and VP value at its park, read by the rollout network once the rollout's steps are
        #: done (_read_cut_values; the network does not change during a rollout). _cut_rows holds each step's parks
        #: until then, on the device: one small forward and a host copy per step cost R223 ~0.3 s a rollout.
        self.explore_cut = bool(explore_cut)
        self._cut_win: Optional[np.ndarray] = None
        self._cut_vp: Optional[np.ndarray] = None
        self._cut_rows: List[PredealRows] = []
        self._cut_keep: List[np.ndarray] = []
        if self.explore_cut:
            refused = [name for name, on in (
                ("no --explore-windows (the cut reads the pre-deal value at nobody's inputs)", self.explore is None),
                ("no --per-player-gae (the cut is of each side's own chain)", not self.per_player_gae),
                ("--slice-turn-boundaries (it cuts the same boundaries to nothing)", bool(self.slice_turn_boundaries)),
                ("--rollouts-per-update > 1", self.rollouts_per_update > 1),
                ("--same-perspective-bootstrap", bool(self.same_perspective_bootstrap)),
            ) if on]
            if refused:
                raise ValueError("--explore-cut (P64) is not defined with " + "; ".join(refused))
        if self.overlap_rollout:
            self._check_overlap()

    def _check_overlap(self) -> None:
        """--overlap-rollout runs only where nothing but the buffer, the afterstate / pre-deal rows and the network
        passes between the rollout and the update (ai/training/overlap.py's allow-list). Checked at construction and
        before every iteration (the pipeline sets some options after construction)."""
        why = overlap_blockers(self)
        if why:
            raise ValueError("--overlap-rollout is checked for the base recipe's options only (ai/training/overlap.py); "
                             "not with " + "; ".join(why))

    def _cut_stats(self) -> Dict[str, float]:
        """--explore-cut, this rollout: the turn boundaries cut (explore_cut_boundaries), their share of the buffer's
        rows (explore_cut_row_frac), and the share of the decision rows whose return is bootstrapped at a cut -- each
        side's last decision before one (explore_cut_boot_frac)."""
        assert self._cut_win is not None
        cut = np.isfinite(self._cut_win[0])
        players = self.buffer.players[:self.buffer.buffer_size].cpu().numpy()
        dones = self.buffer.dones[:self.buffer.buffer_size].cpu().numpy() > 0.5
        T, N = cut.shape
        # Backward: whether the next barrier after row t (its own row included) is a cut, per side, before the side's
        # next decision -- a row bootstraps at a cut when, scanning forward, a cut comes before its side's next move.
        boot = np.zeros((T, N), dtype=bool)
        state = {1: np.zeros(N, dtype=bool), -1: np.zeros(N, dtype=bool)}
        for t in range(T - 1, -1, -1):
            for q in (1, -1):
                state[q] = np.where(dones[t], False, np.where(cut[t], True, state[q]))
                mv = players[t] == q
                boot[t] = np.where(mv, state[q], boot[t])
                state[q] = np.where(mv, False, state[q])
        decided = (players == 1) | (players == -1)
        return {"explore_cut_boundaries": float(cut.sum()), "explore_cut_row_frac": float(cut.mean()),
                "explore_cut_boot_frac": float(boot.sum()) / max(1.0, float(decided.sum()))}

    def _read_cut_values(self, rows: Sequence[PredealRows], keep: Optional[Sequence[np.ndarray]] = None,
                         chunk: int = 32768) -> Tuple[np.ndarray, np.ndarray]:
        """--explore-cut: each side's win and VP value at the pre-deal parks `rows` (a rollout's parks: each step, its
        envs and both sides' views of their parks, on the device), from its own view at the inputs of a turn nobody
        explores -- each in the side's own frame, as its network reads it -- as (2, T, N) arrays, NaN off the parks
        and at those `keep` (per row, a bool per env; None: all kept) drops -- a game that ended at its park.

        Read once the rollout's steps are done, in a few large batches, by the rollout network (it does not change
        during a rollout): the same rows and inputs as a read at each park, with one host copy a rollout instead of a
        small forward and a copy at every step."""
        assert self.temp_pairs is not None
        T, N = self.buffer.buffer_size, self.num_envs
        cut_win = np.full((2, T, N), np.nan, dtype=np.float32)
        cut_vp = np.full((2, T, N), np.nan, dtype=np.float32)
        if not rows:
            return cut_win, cut_vp
        t_us, t_ussr = self.temp_pairs.sharp
        # Every US view, then every USSR view, in the rows' order.
        obs = torch.cat([r.us for r in rows] + [r.ussr for r in rows]).float()
        n_all = int(obs.shape[0])
        nobody = temperature_value_inputs(torch.full((n_all,), float(t_us)),
                                          torch.full((n_all,), float(t_ussr))).to(obs.device)
        x = with_value_inputs(obs, nobody)
        v_win_parts: List[torch.Tensor] = []
        v_vp_parts: List[torch.Tensor] = []
        with torch.no_grad():
            for lo in range(0, n_all, chunk):
                xc = x[lo:lo + chunk]
                v_win_parts.append(_value_only(self.active_net, xc).reshape(-1).float())
                v_vp_parts.append(_vp_only(self.active_net, xc).reshape(-1).float())
        v_win = torch.cat(v_win_parts).cpu().numpy()
        v_vp = torch.cat(v_vp_parts).cpu().numpy()
        steps = np.concatenate([np.full(r.envs.size, r.step, dtype=np.int64) for r in rows])
        envs = np.concatenate([np.asarray(r.envs, dtype=np.int64) for r in rows])
        n = int(envs.size)
        k = (np.ones(n, dtype=bool) if keep is None
             else np.concatenate([np.asarray(m, dtype=bool).reshape(-1) for m in keep]))
        if k.size != n:
            raise ValueError(f"--explore-cut: {k.size} keep flags for {n} parks")
        steps, envs = steps[k], envs[k]
        cut_win[0, steps, envs] = v_win[:n][k]
        cut_win[1, steps, envs] = v_win[n:][k]
        cut_vp[0, steps, envs] = v_vp[:n][k]
        cut_vp[1, steps, envs] = v_vp[n:][k]
        return cut_win, cut_vp

    def _check_policy_temp1_only(self) -> None:
        """--policy-temp1-only: refuse a run with no temperature-1 rows to keep, and every policy term or controller the
        row mask does not carry (one that reads the logits or the rollout's entropy on every row)."""
        if self.temp_pairs is None:
            raise ValueError("--policy-temp1-only keeps the rows sampled at temperature 1: it needs each row's "
                             "temperature (--explore-windows or --temperature-pairs)")
        if self.explore is not None and self.explore.explorer != 1.0:
            raise ValueError(f"--policy-temp1-only keeps the rows sampled at temperature 1, and the explorer samples at "
                             f"{self.explore.explorer:g}: only the headlines would train the policy")
        if self.explore is None and 1.0 not in (*self.temp_pairs.us, *self.temp_pairs.ussr):
            raise ValueError("--policy-temp1-only keeps the rows sampled at temperature 1, and no pair plays at 1")
        refused = [name for name, on in (
            ("--rollouts-per-update > 1", self.rollouts_per_update > 1),
            ("--z-loss-coef (on every row's logits)", self.z_loss_coef > 0.0),
            ("--logit-gap-coef (on every row's logits)", self.logit_gap_coef > 0.0),
            ("--entropy-ceiling (a controller on the rollout's entropy over every row)", self.entropy_ceiling > 0.0),
            ("--setup-entropy-floor (a controller on the rollout's setup entropy)", self.setup_entropy_floor > 0.0),
            ("--wolf-seat-weight", self.wolf_seat_weight),
            ("--adv-norm-floor (a divisor over every row)", self.buffer.adv_norm_floor > 0.0),
        ) if on]
        if refused:
            raise ValueError("--policy-temp1-only (P64) is not defined with " + "; ".join(refused))

    # ------------------------------------------------------------------ P64: games at pairs of temperatures

    def set_play_pair(self) -> None:
        """Record the run's sharp pair as the pair the network (and pi_ref) read a row given without inputs at --
        what every reader outside the training rows (evaluations, search, the web page) gets."""
        assert self.temp_pairs is not None
        t_us, t_ussr = self.temp_pairs.sharp
        for net in (self.active_net, self.reference_net):
            set_value_temp_play(net, t_us, t_ussr)

    def _check_temperature_pairs(self) -> None:
        """--temperature-pairs: refuse every option that samples, stores or reads a row in a way the pairs do not carry
        (a move not drawn at its seat's temperature, a log-probability stored at another, a value read without the
        row's inputs, an opponent whose network is not the learner's)."""
        refused = [name for name, on in (
            ("an opponent pool / league (--opponent-frac > 0)", self.opponent_pool is not None),
            ("a searched opponent", self.searched_opp is not None),
            ("the restart pool", self.restart_pool is not None),
            ("--rollouts-per-update > 1", self.rollouts_per_update > 1),
            ("--rollout-temps other than 1", bool((self.env_temps != 1.0).any())),
            ("--play-mode-temp", self.play_mode_temp != 1.0),
            ("--play-mode-floor", self.play_mode_floor > 0.0),
            ("--setup-explore-frac", self.setup_explore_frac > 0.0),
            ("--setup-script-frac", self.setup_script_frac > 0.0),
            ("--setup-random-frac", self.setup_random_frac > 0.0),
            ("--seed-scenarios", self.seeder is not None),
            ("--forced-openings-frac", self.opening_seeder is not None),
            ("--force-applicable-events", self.event_forcer is not None),
            ("--active-search-spec", self.active_search is not None),
            ("search targets / values (--search-ce-coef, --search-value-beta)", self._searcher is not None),
            ("--searched-games-workers", self.searched_games_workers > 0),
            ("--teacher-coef", self.teacher_net is not None),
            ("--mode-cf-coef", self.mode_cf is not None),
            ("--turn-credit-coef", self.turn_credit is not None),
            ("--setup-mc-credit", self.setup_mc_credit),
            ("the critic prior", self.critic_prior),
            ("--same-perspective-bootstrap", self.same_perspective_bootstrap),
            ("--update-bf16", self.update_bf16),
        ) if on]
        if refused:
            raise ValueError("--temperature-pairs (P64) is not defined with " + "; ".join(refused))
        self._pairs_checked = True

    def _draw_pairs(self, envs: np.ndarray) -> None:
        """Each of `envs` starts a game: its pair drawn from the run's sampling stream."""
        assert self.temp_pairs is not None
        if envs.size:
            self._env_pair[envs] = self.temp_pairs.draw(int(envs.size))

    def _pair_temps(self, envs: np.ndarray, sides: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(own, opponent's) temperature of side `sides` (+1 US, -1 USSR) in each env's current game, on the host."""
        assert self.temp_pairs is not None
        k = self._env_pair[np.asarray(envs, dtype=np.int64)]
        t_us = np.asarray(self.temp_pairs.us, dtype=np.float32)[k]
        t_ussr = np.asarray(self.temp_pairs.ussr, dtype=np.float32)[k]
        us = np.asarray(sides) == 1
        return np.where(us, t_us, t_ussr), np.where(us, t_ussr, t_us)

    def _pair_inputs(self, envs: np.ndarray, sides: np.ndarray, device: Any) -> torch.Tensor:
        """(n, 2): the value inputs of side `sides` in each env's current game."""
        own, opp = self._pair_temps(envs, sides)
        return temperature_value_inputs(torch.from_numpy(own), torch.from_numpy(opp)).to(device)

    def _pair_rows(self, rows: AfterstateRows) -> None:
        """An afterstate step's rows and their roll outcomes, each with its side's value inputs after the observation."""
        # One host-to-device copy for the rows and their roll outcomes (each copy is a stream sync).
        n = len(rows.envs)
        envs, sides = np.asarray(rows.envs), np.asarray(rows.sides)
        fr: Optional[np.ndarray] = None
        if rows.face_obs is not None and rows.face_row is not None:
            fr = np.asarray(rows.face_row, dtype=np.int64)
            envs, sides = np.concatenate([envs, envs[fr]]), np.concatenate([sides, sides[fr]])
        vin = self._pair_inputs(envs, sides, rows.obs.device)
        rows.obs = with_value_inputs(rows.obs, vin[:n])
        if fr is not None and rows.face_obs is not None:
            rows.face_obs = with_value_inputs(rows.face_obs, vin[n:].to(rows.face_obs.device))

    def _check_rollouts_per_update(self, adv_norm_floor: float = 0.0) -> None:
        """--rollouts-per-update K > 1: refuse every option whose rows or loss terms the K-rollout store and the
        chunked update do not carry (per-row targets kept beside the buffer, losses with their own minibatch
        statistics), and every per-rollout controller that would then move K times per update. Called at
        construction and again before each collection (the pipeline sets some of these after construction)."""
        refused = [name for name, on in (
            ("--search-ce-coef / --search-value-beta (search targets per row)",
             self.search_ce_coef > 0.0 or self.search_value_beta > 0.0 or self._searcher is not None),
            ("--searched-games-workers", self.searched_games_workers > 0),
            ("--teacher-coef", self.teacher_net is not None),
            ("--mode-cf-coef", self.mode_cf is not None),
            ("--turn-credit-coef", self.turn_credit is not None),
            ("--defcon-coef (its positive weight is a minibatch statistic)", self.defcon_coef > 0.0),
            ("--logit-gap-coef", self.logit_gap_coef > 0.0),
            ("--critic-prior-window", self.critic_prior),
            ("--wolf-seat-weight", self.wolf_seat_weight),
            ("--adv-norm-floor", adv_norm_floor > 0.0 or self.buffer.adv_norm_floor > 0.0),
            ("--entropy-ceiling (a per-rollout controller)", self.entropy_ceiling > 0.0),
            ("--setup-entropy-floor (a per-rollout controller)", self.setup_entropy_floor > 0.0),
            ("--setup-mc-credit", self.setup_mc_credit),
            ("--aux-ownership / --aux-vp-margin", self.aux_targets),
            ("--aux-card-events", self.aux_card_coef > 0.0),
            ("--aux-opp-legality", self.aux_opp_legality > 0.0),
            ("--aux-opp-card / --aux-opp-hand", self._opp_targets is not None),
            ("--play-mode-floor (behaviour weights per row)", self.play_mode_floor > 0.0),
            ("--value-selfplay-only / --value-learner-only (value rows per row)",
             self.value_selfplay_only or self.value_learner_only),
            ("--active-search-spec", self.active_search is not None),
            ("a searched opponent (held rows)", self.searched_opp is not None or self.buffer.uses_hold),
        ) if on]
        if refused:
            raise ValueError("--rollouts-per-update > 1 is built for the PPO update's own terms (per side or pooled, "
                             "the advantage filter, the KL stop, the zero-avoiding term, the pre-deal and afterstate "
                             "critics); not defined with " + "; ".join(refused))

    def _is_us_rows(self, obs: torch.Tensor) -> Optional[torch.Tensor]:
        """Under --side-independent-update, which of these rows the US network reads (its I_AM_US); else None."""
        if not self.side_independent_update:
            return None
        return cast(LadderNet, self.active_net).is_us(obs)

    def _stash_rollout(self, k: int) -> None:
        """--rollouts-per-update K > 1: rollout `k`, just collected into the device buffer with its returns and raw
        advantages, moved to the store with its pre-deal and afterstate rows -- their targets built from this rollout
        alone, as the K = 1 update builds them from its one."""
        assert self._store is not None
        if self.side_independent_update:
            self._check_side_rows()
        self._build_predeal_targets()
        pd = None
        if self._pd_obs is not None and self._pd_tgt is not None:
            pd = (self._pd_obs, self._pd_tgt, self._is_us_rows(self._pd_obs))
        self._pd_obs = self._pd_tgt = None
        self._pd_prior = None
        after = None
        if self._as_rows:
            _rows, self._as_rows = self._as_rows, []
            a_obs, a_tgt, a_kind, _a_prior = build_afterstate_targets(
                _rows, self.buffer.players.cpu().numpy(), self.buffer.dones.cpu().numpy() > 0.5,
                self.buffer.rewards.float().cpu().numpy(), self.buffer.returns_win.float().cpu().numpy(),
                self.buffer.learner.float().cpu().numpy() > 0.5, self.device, self._learner_seat_rows,
                side_rewards=self.buffer.side_rewards, cut_boot=self._cut_win if self.explore_cut else None)
            if a_obs is not None and a_tgt is not None and a_kind is not None:
                after = (a_obs, a_tgt, a_kind, self._is_us_rows(a_obs))
        self._store.put(k, self.buffer, pd, after)

    def _collect_rollouts_k(self) -> Dict[str, Any]:
        """--rollouts-per-update K > 1: K rollouts into the store, then their advantages normalised together."""
        self._check_rollouts_per_update()
        k_roll = self.rollouts_per_update
        if self._store is None:
            self._store = RolloutStore(k_roll, self.buffer_size, self.num_envs, self.buffer.obs_dim,
                                       self.buffer.action_dim, pin=self.device.type == "cuda",
                                       old_log_p=self.update_bf16)
            self._loader = ChunkLoader(self.device)
            _gb = (self._store.host_rows * self.buffer.obs_dim * 4
                   + self._store.rows * (self.buffer.action_dim * 5 + 40)) / 1e9
            print(f"[rollouts per update] {k_roll} rollouts of {self.buffer_size} steps x {self.num_envs} games per "
                  f"update ({self._store.rows:,} rows, ~{_gb:.1f} GB on the host, pre-deal and afterstate rows "
                  f"beside); {k_roll} chunks of {self.batch_size:,} rows per optimiser step", flush=True)
        st = self._store
        st.per_seat_adv_norm = self.buffer.per_seat_adv_norm
        st.adv_norm_learner_only = self.buffer.adv_norm_learner_only
        st.side_independent = self.buffer.side_independent
        st.clear()
        parts: List[Dict[str, Any]] = []
        t0 = time.time()
        for k in range(k_roll):
            parts.append(self.collect_rollouts())
            self._stash_rollout(k)
        st.finalize()
        st.diag_learner_only = self.buffer.diag_learner_only
        out = combine_rollout_metrics(parts, st.diagnostics())
        out["rollouts_per_update"] = k_roll
        # The time the store took beyond the K rollouts themselves: building each one's extra rows' targets, the copies
        # to the host, the joint normalisation.
        out["rollout_store_time"] = time.time() - t0 - float(out["rollout_time"])
        return out

    def _check_side_independent(self, per_player_gae: bool, adv_norm_floor: float) -> None:
        """--side-independent-update: refuse every option that would decide one quantity from both sides' rows, or step
        the optimiser on both networks outside the PPO update's per-side losses."""
        if not per_player_gae:
            raise ValueError("--side-independent-update needs --per-player-gae: the interleaved chain bootstraps each "
                             "side's advantage from the other side's critic, negated -- two sides' critics compared")
        refused = [name for name, on in (
            ("--wolf-seat-weight (per-seat weights from the USSR's self-play win share)", self.wolf_seat_weight),
            ("--adv-norm-floor (one floored divisor)", adv_norm_floor > 0.0),
            ("--setup-entropy-floor (one coefficient from both sides' setup entropy)", self.setup_entropy_floor > 0.0),
            ("--setup-mc-credit (its own step on both sides' placements)", self.setup_mc_credit),
            ("--aux-ownership / --aux-vp-margin (their own step on pooled rows)", self.aux_targets),
            ("--aux-card-events (its own step on pooled rows)", self.aux_card_coef > 0.0),
            ("--aux-opp-legality (its own step on pooled rows)", self.aux_opp_legality > 0.0),
            ("--turn-credit-coef (its own step on pooled rows)", self.turn_credit is not None),
            ("--critic-prior-window without --update-learner-rows-only (the member's rows would reach the learner's "
             "other network, shifted by the learner's seat's prior)",
             self.critic_prior and not self.update_learner_rows_only),
        ) if on]
        if refused:
            raise ValueError("--side-independent-update trains the two side networks as independent models; not "
                             "defined with " + "; ".join(refused))

    def _side_rows(self, obs: torch.Tensor) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """Under --side-independent-update, (US, USSR) float masks of the rows of `obs` each side's network reads (its
        I_AM_US, as the network routes them); None otherwise."""
        if not self.side_independent_update:
            return None
        us = cast(LadderNet, self.active_net).is_us(obs)
        return us.float(), (~us).float()

    def _zero_avoid_term(self, logits: torch.Tensor, mask: torch.Tensor, own: torch.Tensor, obs: torch.Tensor,
                         temp: Optional[torch.Tensor], sides: Optional[Tuple[torch.Tensor, torch.Tensor]],
                         den: Optional[StepDen]) -> torch.Tensor:
        """The update's zero-avoiding term (before its coefficient). Over the learner's own rows (`own`), as the entropy
        bonus: the opponent's choices are the environment. Masked logits are -1e9, so their log-probabilities are
        zeroed out, not summed. Each side's own mean under --side-independent-update (`sides`); under
        --rollouts-per-update K > 1 (`den`) the covered rows' sum over the step's learner rows.

        --zero-avoid-temp1-only (P64): `own` keeps only the rows sampled at temperature exactly 1 (`temp`, each row's
        own seat's), so the term and its denominator are those rows' -- each side's T = 1 learner rows -- and a row
        sampled below 1 carries no term at all. Every temperature 1 multiplies `own` by ones: the term unchanged."""
        if self.zero_avoid_temp1_only:
            if temp is None or den is not None:
                raise ValueError("--zero-avoid-temp1-only needs each row's temperature (--temperature-pairs) and "
                                 "--rollouts-per-update 1")
            own = own * (temp == 1.0).to(own.dtype)
        scope = self.zero_avoid_scope
        if den is not None:
            if sides is not None:
                return sum((zero_avoid_sum(logits, mask, own * f.to(own.dtype), obs, scope) / d
                            for f, d in zip(sides, den.side_own)), logits.new_zeros((), dtype=torch.float32))
            return zero_avoid_sum(logits, mask, own, obs, scope) / den.own
        if sides is not None:
            return sum((zero_avoid_loss(logits, mask, own * f.to(own.dtype), obs, scope) for f in sides),
                       logits.new_zeros((), dtype=torch.float32))
        return zero_avoid_loss(logits, mask, own, obs, scope)

    def _clip_grads(self) -> None:
        """clip_grad_norm_ to max_grad_norm: over the whole network, or under --side-independent-update over each side's
        network on its own, so one side's gradient norm never scales the other's step."""
        if self._side_params is None:
            nn.utils.clip_grad_norm_(self.active_net.parameters(), max_norm=self.max_grad_norm)
            return
        for params in self._side_params:
            nn.utils.clip_grad_norm_(params, max_norm=self.max_grad_norm)

    def _check_side_rows(self) -> None:
        """--side-independent-update normalises the advantages by the buffer's acting seat and splits the losses by the
        network a row is routed through (its I_AM_US): refuse a buffer in which the two disagree on any row."""
        n = self.buffer.buffer_size * self.num_envs
        us = cast(LadderNet, self.active_net).is_us(self.buffer.obs.view(n, self.buffer.obs_dim))
        p = self.buffer.players.view(n)
        bad = (us != (p == 1)) | (~us != (p == -1))
        if bool(bad.any()):
            raise RuntimeError(f"--side-independent-update: {int(bad.sum())} buffer row(s) whose acting seat is not the "
                               "side their observation is routed to")

    def set_head_init(self, init: Dict[str, torch.Tensor]) -> None:
        """Pull the heads toward a resumed run's own initial weights instead of this process's construction (the
        initial head weights travel in the resume state, so a continuation or a branch keeps its run's theta_0)."""
        if self.head_l2_init_coef <= 0.0:
            return
        if set(init) != set(self.head_init):
            raise ValueError("the resume state's initial head weights cover other parameters than this network's heads")
        head_pairs(self.active_net, init)                      # names and shapes match the network
        for name, p0 in init.items():                          # in place: the loss's pairs hold these tensors
            self.head_init[name].copy_(p0.to(self.head_init[name].device))

    def set_reward_calculator(self, reward_calc: Any) -> None:
        check_reward_form(reward_calc, self.per_player_gae)
        self.env.reward_calc = reward_calc

    @staticmethod
    def _require_terminal_only(reward_calc: Any) -> None:
        """Fix verification V-5 (2026-11-22): --per-player-gae's end-of-rollout bootstrap from a side's own last
        afterstate moment already holds the rewards after that moment, which the pass adds again on top: only a reward
        paid at the game's end alone (RewardCalculator.terminal_only) leaves nothing to count twice -- or one that pays
        each side its own (`per_side`, P57), whose rewards the pass leaves out of such a bootstrap."""
        if not bool(getattr(reward_calc, "terminal_only", False)):
            raise ValueError(f"--per-player-gae needs a terminal-only reward (--reward-scheme terminal, no --vp-potential; "
                             f"got {type(reward_calc).__name__}) or a per-side one (per_side, e.g. --target-region under "
                             "--per-player-gae): a zero-sum reward's intermediate rewards after a side's last decision "
                             "would be counted twice at the rollout's end")

    def set_slice_turn_boundaries(self, slice_boundaries: bool) -> None:
        self.slice_turn_boundaries = slice_boundaries

    def _amp(self) -> Any:
        """--update-bf16: bf16 autocast for an update forward on CUDA; otherwise a context that does nothing."""
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.update_bf16 and self.device.type == "cuda")

    def _update_net(self, net: nn.Module) -> Callable[..., Any]:
        """`net` as the update calls it: compiled under --compile-update, else itself. Compiled
        lazily and keyed by identity, so a network swapped in later is compiled on its own."""
        if self.compile_update == "off":
            return net
        return self._update_method(net, "forward")

    def _update_method(self, net: nn.Module, name: str) -> Callable[..., Any]:
        """`net.<name>` (forward, forward_with_risk, forward_with_value_logits) as the update calls it:
        compiled under --compile-update, else the bound method itself, keyed by identity and name.

        A side-split network (A38 / A39) is compiled per side instead (ai/training/side_split.py): compiled
        whole, it would run every row through both sides' copies (`static_routing`); split outside the
        compiled region, each row runs through its own side's copy only -- the same outputs and gradients
        at one copy's cost."""
        fn = cast(Callable[..., Any], getattr(net, name))
        if self.compile_update == "off":
            return fn
        hit = self._compiled_methods.get((id(net), name))
        if hit is None or hit[0] is not net:
            mode = COMPILE_UPDATE_MODES[self.compile_update]
            if isinstance(net, LadderNet) and is_side_split(net):
                hit = (net, SplitForward(net, name, {"mode": mode}))
            elif name == "forward":
                hit = (net, cast(Callable[..., Any], torch.compile(net, mode=mode)))
            else:
                hit = (net, cast(Callable[..., Any], torch.compile(fn, mode=mode)))
            self._compiled_methods[(id(net), name)] = hit
        return hit[1]

    def update_reference_policy(self) -> None:
        """Updates the frozen reference anchor: π_ref^(k+1) ← π_θ^(k)."""
        self.reference_net.load_state_dict(self.active_net.state_dict())
        self.reference_net.to(self.device)
        self.reference_net.eval()
        if self._sg is not None:
            self._sg.refresh(self.reference_net)
        print(f"\n[NashPG Outer Loop] Updated reference policy π_ref at {self.total_env_steps:,} total steps (Round {self.total_iterations})", flush=True)

    def _side_views(self, env_idx: int) -> Tuple[int, int]:
        """(US's action view, USSR's action view) for one env this iteration: 0 E4, 1 merged, 2 macro."""
        mine = self.action_view
        pool = self.opponent_pool
        if pool is None or not pool.is_mixed[env_idx]:
            return mine, mine
        theirs = int(pool.view_of(env_idx))   # P45: a league game's member, else the iteration's opponent
        return (mine, theirs) if int(pool.learner_side[env_idx]) == 1 else (theirs, mine)

    def _uniform_view(self) -> Optional[int]:
        """The single action view every side of every env is in, or None when they differ."""
        pool = self.opponent_pool
        if pool is None or not pool.is_mixed.any() or pool.views_in_use() == [self.action_view]:
            return self.action_view
        return None

    def _apply_views(self) -> None:
        """P23 / P42: point every env's two sides at the right action view for this iteration.

        A no-op for an all-E4 run, so E4 training is untouched. The env skips a runner call when
        nothing changed, and a uniform view is set in one call.
        """
        if self.env is None:
            return
        uniform = self._uniform_view()
        if uniform is not None:
            if uniform or self.env.view_us.any() or self.env.view_ussr.any():
                if not (np.all(self.env.view_us == uniform) and np.all(self.env.view_ussr == uniform)):
                    self.env.set_action_views(uniform, uniform)
            return
        us = np.zeros(self.num_envs, dtype=np.int8)
        ussr = np.zeros(self.num_envs, dtype=np.int8)
        for i in range(self.num_envs):
            us[i], ussr[i] = self._side_views(i)
        self.env.set_action_views(us, ussr)

    def _apply_view_env(self, env_idx: int) -> None:
        if self.env is None or (self.action_view == 0 and self.opponent_pool is not None
                                and not any(self.opponent_pool.merged) and not any(self.opponent_pool.macro)):
            return
        us, ussr = self._side_views(env_idx)
        self.env.set_action_views_env(env_idx, us, ussr)

    def _update_entropy_ceiling(self, metrics: Dict[str, Any]) -> None:
        """3k: move each seat's entropy coefficient toward keeping its rollout entropy at or below
        the ceiling. Nothing moves before the grace period, when entropy is still near uniform."""
        if self.total_env_steps < self.entropy_ceiling_grace_steps:
            return
        for code, tag in ((1, "us"), (-1, "ussr")):
            h = metrics.get(f"entropy_{tag}")
            if h is None:
                continue
            c = self.ent_coef_seat[code] - self.entropy_ceiling_lr * (float(h) - self.entropy_ceiling)
            self.ent_coef_seat[code] = min(self.ent_coef, max(self.entropy_ceiling_min_coef, c))

    def _prior_shift_rollout(self, obs_t: torch.Tensor, v_win_t: torch.Tensor, decision_players: Any, turns: Any,
                             row: Optional[int]) -> torch.Tensor:
        """P46b / P46: the log-odds shift per env at the current decision -- w(turn) beta with the fixed line, or
        (base + h(s)) beta with a learned gain -- recorded at buffer row `row` (None: the bootstrap, not stored).
        With a learned gain a stored row returns no shift: its beta, base and turn are kept, and the head is read for
        the whole rollout at once before GAE (`_apply_gain_to_buffer`); only the bootstrap reads it here."""
        shape = (self.buffer.buffer_size, self.num_envs)
        if not self.gain_learned:
            shift_np = self._prior_shift_np(decision_players, turns)
            shift = torch.from_numpy(shift_np).to(self.device)
            if row is not None:
                self._count_shift(shift_np)
                if self._prior_rows is None or tuple(self._prior_rows.shape) != shape:
                    self._prior_rows = torch.zeros(shape, dtype=torch.float32, device=self.device)
                self._prior_rows[row] = shift
            return shift
        assert self.opponent_pool is not None
        beta_np, wline_np = self.opponent_pool.prior_terms(np.asarray(decision_players), np.asarray(turns),
                                                           learner_rows_only=self.update_learner_rows_only)
        beta = torch.from_numpy(beta_np).to(self.device)
        base = torch.from_numpy(wline_np if self.critic_prior_gain_init == "line"
                                else np.zeros_like(wline_np)).to(self.device)
        if row is not None:
            if self._prior_beta_rows is None or tuple(self._prior_beta_rows.shape) != shape:
                self._prior_beta_rows = torch.zeros(shape, dtype=torch.float32, device=self.device)
                self._prior_base_rows = torch.zeros(shape, dtype=torch.float32, device=self.device)
                self._prior_turn_rows = np.zeros(shape, dtype=np.int16)
            self._prior_beta_rows[row] = beta
            assert self._prior_base_rows is not None and self._prior_turn_rows is not None
            self._prior_base_rows[row] = base
            self._prior_turn_rows[row] = np.asarray(turns)
            return torch.zeros_like(beta)
        g = base.clone()
        has = beta_np != 0
        if has.any():
            idx = torch.from_numpy(np.flatnonzero(has)).to(self.device)
            with torch.no_grad():
                g.index_add_(0, idx, self._gain_head(obs_t.index_select(0, idx)).float())
        return beta * g

    def _apply_gain_to_buffer(self) -> None:
        """P46c: shift the rollout's stored win values on the rows with a prior by (base + h(s)) * beta, h read over
        those rows only in chunks of 8,192, and keep the iteration's gain and shift statistics (g by turn band and in
        near-even positions, near even = |logit of the raw value| < 0.5)."""
        if self._prior_beta_rows is None or self._prior_base_rows is None or self._prior_turn_rows is None:
            return
        beta = self._prior_beta_rows.view(-1)
        has = beta != 0
        idx = torch.nonzero(has).squeeze(-1)
        n_all = int(beta.numel())
        has_np = has.cpu().numpy()
        if not idx.numel():
            self._count_shift(np.zeros(n_all, dtype=np.float32), has_np)
            return
        obs = self.buffer.obs.view(n_all, -1)
        h = torch.empty(int(idx.numel()), dtype=torch.float32, device=self.device)
        _was = self.active_net.training
        self.active_net.eval()
        with torch.no_grad():
            for lo in range(0, int(idx.numel()), 8192):
                sl = idx[lo:lo + 8192]
                h[lo:lo + int(sl.numel())] = self._gain_head(obs.index_select(0, sl).float()).float()
        self.active_net.train(_was)
        b_sel = beta.index_select(0, idx)
        g = self._prior_base_rows.view(-1).index_select(0, idx) + h
        v = self.buffer.values_win.view(-1)
        v_raw = v.index_select(0, idx)
        v.index_copy_(0, idx, prior_apply(v_raw, g * b_sel, torch.ones_like(b_sel, dtype=torch.bool)))
        idx_np = idx.cpu().numpy()
        g_np = g.cpu().numpy()
        shift_np = np.zeros(n_all, dtype=np.float32)
        shift_np[idx_np] = g_np * b_sel.cpu().numpy()
        self._count_shift(shift_np, has_np)
        t_np = self._prior_turn_rows.reshape(-1)[idx_np]
        p = np.clip((v_raw.cpu().numpy() + 1.0) * 0.5, 1e-4, 1 - 1e-4)
        near = np.abs(np.log(p / (1 - p))) < 0.5
        for name, sel in (("t1_3", t_np <= 3), ("t4_7", (t_np >= 4) & (t_np <= 7)), ("t8_10", t_np >= 8),
                          ("near_even", near)):
            if sel.any():
                self._gain_stats.setdefault(name, []).extend(g_np[sel].tolist())

    def _gain_head(self, obs: torch.Tensor) -> torch.Tensor:
        """P46c: the learned part h(s) of the prior's gain, (B,), from the active network's prior-gain head."""
        fwd = getattr(self.active_net, "forward_prior_gain")
        return fwd(obs).squeeze(-1)

    def _count_shift(self, shift_np: np.ndarray, active: Optional[np.ndarray] = None) -> None:
        """Rows seen, rows with a prior (`active`, default a nonzero shift) and their summed |shift|."""
        nz = (shift_np != 0) if active is None else active
        self._shift_stats[0] += int(shift_np.size)
        self._shift_stats[1] += int(nz.sum())
        self._shift_stats[2] += float(np.abs(shift_np[nz]).sum())

    def _prior_shift_np(self, decision_players: Any, turns: Any) -> np.ndarray:
        """P46b: the pool's log-odds shift per env at the current decision (zeros without a pool)."""
        if self.opponent_pool is None:
            return np.zeros(self.num_envs, dtype=np.float32)
        return self.opponent_pool.prior_shift(np.asarray(decision_players), np.asarray(turns),
                                              learner_rows_only=self.update_learner_rows_only)

    def _record_step_prior(self, step: int, turns: Any) -> None:
        """2026-11-28: file buffer step `step`'s per-env learner seat against a whole-game member, that member's beta
        there and the turn (`_prior_step_*`), read before the step as the decision rows' shift is."""
        assert self.opponent_pool is not None
        shape = (self.buffer.buffer_size, self.num_envs)
        if self._prior_step_seat is None or self._prior_step_seat.shape != shape:
            self._prior_step_seat = np.zeros(shape, dtype=np.int8)
            self._prior_step_beta = np.zeros(shape, dtype=np.float32)
            self._prior_step_turn = np.ones(shape, dtype=np.int16)
        assert self._prior_step_beta is not None and self._prior_step_turn is not None
        seat, beta = self.opponent_pool.prior_seat_beta()
        self._prior_step_seat[step] = seat
        self._prior_step_beta[step] = beta
        self._prior_step_turn[step] = np.asarray(turns, dtype=np.int16)

    def _prior_rows_for(self, t: np.ndarray, e: np.ndarray, side: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """2026-11-28: per moment (buffer step t, env e, side +1 / -1 it is observed from) the signed beta of its game
        -- + in the learner's seat, - in the member's (0 there under --update-learner-rows-only, as the decision
        rows), 0 in self-play -- and the gain's base at the step's turn (the turn line for a fixed gain or a learned
        one started at it, 0 for a learned one started at zero). The shift is base * beta (fixed) or (base + h(s)) *
        beta (learned)."""
        n = len(t)
        if self._prior_step_seat is None or self._prior_step_beta is None or self._prior_step_turn is None or not n:
            return np.zeros(n, dtype=np.float32), np.zeros(n, dtype=np.float32)
        seat = self._prior_step_seat[t, e].astype(np.int64)
        b = self._prior_step_beta[t, e]
        sign = np.where((seat != 0) & (side == seat), 1.0,
                        np.where((seat != 0) & (side == -seat) & (not self.update_learner_rows_only), -1.0, 0.0))
        beta = (sign * b).astype(np.float32)
        if self.gain_learned and self.critic_prior_gain_init == "zero":
            base = np.zeros(n, dtype=np.float32)
        else:
            assert self.opponent_pool is not None
            turns = self._prior_step_turn[t, e]
            base = np.array([self.opponent_pool.prior_turn_w(int(x)) for x in turns], dtype=np.float32) \
                if n else np.zeros(0, dtype=np.float32)
        return beta, np.where(beta != 0, base, 0.0).astype(np.float32)

    def _prior_on_rows(self, obs: torch.Tensor, v: torch.Tensor, beta: torch.Tensor,
                       base: torch.Tensor) -> torch.Tensor:
        """The win value `v` of rows `obs` with their game's prior: sigmoid(logit p + g beta) on the rows with a prior
        (beta != 0), g = base (fixed) or base + h(s) (learned, read on those rows only -- with gradient when grad is on,
        so the gain head trains on member-game rows alone); the other rows are returned untouched. The update's (inside
        `win_head_logits`): under --win-value-loss bce `v` is the logit `_win_in` gives and the shift is added to it."""
        has = beta != 0
        if not bool(has.any()):
            return v
        g = base.to(v.dtype)
        if self.gain_learned:
            idx = torch.nonzero(has).squeeze(-1)
            with self._amp():
                h = self._gain_head(obs.index_select(0, idx))
            g = g.index_add(0, idx, h.to(g.dtype))
        return self._win_prior(v, g * beta.to(v.dtype), has)

    def _win_rows(self, v: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """The win head's loss per row: (v - target)^2, or under --win-value-loss bce `win_bce_rows` of the logit `v`
        (`_win_in`)."""
        if self.win_bce:
            return win_bce_rows(v, target)
        return (v - target) ** 2

    def _win_mean(self, v: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """`_win_rows`' mean (F.mse_loss itself under mse, so the default is the loss as it was)."""
        if self.win_bce:
            return win_bce_rows(v, target).mean()
        return F.mse_loss(v, target)

    def _win_in(self, out: torch.Tensor) -> torch.Tensor:
        """The win head's output in the update (inside `win_head_logits`) as the losses read it: v_win itself, or
        under --win-value-loss bce the logit of p(win), 2x."""
        return 2.0 * out if self.win_bce else out

    def _win_prior(self, v: torch.Tensor, shift: torch.Tensor, active: Optional[torch.Tensor] = None) -> torch.Tensor:
        """The critic prior on `_win_in`'s output: `prior_apply`, or `prior_apply_logit` on the logit."""
        return (prior_apply_logit if self.win_bce else prior_apply)(v, shift, active)

    def _shift_node_values(self, obs: torch.Tensor, v: torch.Tensor, beta: np.ndarray, base: np.ndarray
                           ) -> torch.Tensor:
        """read_all_node_values's prior_fn: the rollout-time read of the afterstate moments and roll outcomes, shifted
        by their game's prior (no gradient; the network in eval mode, as for the stored decision values)."""
        b = torch.from_numpy(np.ascontiguousarray(beta, dtype=np.float32)).to(v.device)
        if not bool((b != 0).any()):
            return v
        g = torch.from_numpy(np.ascontiguousarray(base, dtype=np.float32)).to(v.device)
        _was = self.active_net.training
        self.active_net.eval()
        try:
            with torch.no_grad():
                if self.gain_learned:
                    has = b != 0
                    idx = torch.nonzero(has).squeeze(-1)
                    h = torch.empty(int(idx.numel()), dtype=torch.float32, device=v.device)
                    for lo in range(0, int(idx.numel()), 8192):
                        sl = idx[lo:lo + 8192]
                        h[lo:lo + int(sl.numel())] = self._gain_head(
                            obs.index_select(0, sl.to(obs.device)).float()).float().to(v.device)
                    g = g.index_add(0, idx, h)
                return prior_apply(v.float(), g * b, b != 0)
        finally:
            self.active_net.train(_was)

    def _setup_mc_record(self, obs_t: torch.Tensor, masks_t: torch.Tensor, actions_t: torch.Tensor,
                         log_probs_t: torch.Tensor, v_win_t: torch.Tensor, learner_np: np.ndarray,
                         dp: np.ndarray) -> None:
        """--setup-mc-credit: file this step's learner setup placements under their env."""
        setup = np.asarray(self._obs_np)[:, setup_phase_slot()] < (0.5 / 6.0)
        rows = np.flatnonzero(setup & learner_np)
        if rows.size == 0:
            return
        idx = torch.from_numpy(rows).to(obs_t.device)
        o, m = obs_t.index_select(0, idx), masks_t.index_select(0, idx)
        a, lp = actions_t.index_select(0, idx), log_probs_t.index_select(0, idx)
        v = v_win_t.reshape(-1).index_select(0, idx)
        for j, i in enumerate(rows):
            self._setup_pending[int(i)].append((o[j], m[j], a[j], lp[j].detach(), v[j].detach(), int(dp[i])))

    def _setup_mc_resolve(self, completed_episodes: Sequence[Dict[str, Any]]) -> None:
        """--setup-mc-credit: a finished game's setup placements get its result, seen by their mover."""
        for ep in completed_episodes:
            i = int(ep.get("env_idx", -1))
            if not 0 <= i < self.num_envs or not self._setup_pending[i]:
                continue
            util = float(ep.get("terminal_utility", 0.0))            # +1 US win, -1 USSR win
            for rec in self._setup_pending[i]:
                self._setup_ready.append(rec + (util * (1.0 if rec[5] == 1 else -1.0),))
            self._setup_pending[i] = []

    def _aux_record(self, obs_t: torch.Tensor, dp: np.ndarray) -> None:
        """Aux targets: file a sampled fraction of this step's decisions under their env."""
        pick = (dp != 0) & (np.random.random(dp.shape[0]) < self.aux_sample_frac)
        rows = np.flatnonzero(pick)
        if rows.size == 0:
            return
        o = obs_t.index_select(0, torch.from_numpy(rows).to(obs_t.device)).half()
        for j, i in enumerate(rows):
            self._aux_pending[int(i)].append((o[j], int(dp[i])))

    def _aux_resolve(self, completed_episodes: Sequence[Dict[str, Any]]) -> None:
        """Aux targets: a finished game labels its waiting positions, each in its mover's frame."""
        for ep in completed_episodes:
            i = int(ep.get("env_idx", -1))
            if not 0 <= i < self.num_envs or not self._aux_pending[i]:
                continue
            ctrl = ep.get("final_control")
            if ctrl is None:                         # not recorded: nothing to label them with
                self._aux_pending[i] = []
                continue
            vp = float(ep.get("victory_points", 0)) / 20.0
            for o, mover in self._aux_pending[i]:
                own = np.asarray(ctrl, dtype=np.int8) * np.int8(mover)     # +1 mine, -1 theirs, 0 neither
                cls = np.where(own == 1, 0, np.where(own == -1, 1, 2)).astype(np.int64)
                self._aux_ready.append((o, cls, vp * float(mover)))
            self._aux_pending[i] = []

    def _card_aux_record(self, obs_t: torch.Tensor, dp: np.ndarray) -> None:
        """Card-event target: label a sampled fraction of this step's decisions with the engine."""
        rows = np.flatnonzero((dp != 0) & (np.random.random(dp.shape[0]) < self.aux_card_sample_frac))
        if rows.size == 0:
            return
        t0 = time.perf_counter()
        o = obs_t.index_select(0, torch.from_numpy(rows).to(obs_t.device))
        o_np = o.float().cpu().numpy()
        o16 = o.half()
        for j, i in enumerate(rows):
            st = self.env.runner.get_state(int(i))
            lab = aux_label(st, ts.Player(int(dp[i])), o_np[j], int(np.random.randint(1, 1 << 30)))
            if lab is not None:
                self._card_ready.append(CardAuxRow(o16[j], *lab))
                self._card_labelled += 1
        if len(self._card_ready) > self.aux_card_buffer:
            del self._card_ready[:len(self._card_ready) - self.aux_card_buffer]
        self._card_label_seconds += time.perf_counter() - t0

    #: Board slots (26 per country, in the mover's frame): the mover's own legality and its
    #: opponent's, as the engine computes them (engine/src/observation.cpp).
    _CAN_MY_PLACE, _CAN_OPP_PLACE, _CAN_MY_COUP, _CAN_OPP_COUP = 19, 20, 21, 22
    _OL_READY_CAP = 65536

    def _opp_legal_record(self, obs_t: torch.Tensor, dp: np.ndarray) -> None:
        """P31 1d. A sampled position's label is its opponent's legality at the opponent's NEXT
        decision in that game -- read from the opponent's own observation then (its can_my_place /
        can_my_coup), after whatever this side played. So each decision first answers the other
        side's pending positions in its env, then (sampled) joins its own side's."""
        board = obs_t[:, :84 * 26].reshape(-1, 84, 26)
        own = torch.stack([board[:, :, self._CAN_MY_PLACE], board[:, :, self._CAN_MY_COUP]], -1) > 0.5
        side = np.where(dp == 1, 0, 1)
        movers = dp != 0
        answer = np.flatnonzero(movers & (self._ol_npend[np.arange(dp.shape[0]), 1 - side] > 0))
        for e in answer:
            e = int(e)
            other = 1 - int(side[e])
            for o16, cp in self._ol_pending[e][other]:
                self._ol_ready.append((o16, own[e], cp))
            self._ol_pending[e][other] = []
            self._ol_npend[e, other] = 0
        rows = np.flatnonzero(movers & (np.random.random(dp.shape[0]) < self.aux_opp_legality_frac))
        if rows.size:
            idx = torch.from_numpy(rows).to(obs_t.device)
            o16 = obs_t.index_select(0, idx).half()
            cp = torch.stack([board[:, :, self._CAN_OPP_PLACE], board[:, :, self._CAN_OPP_COUP]],
                             -1).index_select(0, idx) > 0.5
            for j, e in enumerate(rows):
                k = int(side[e])
                self._ol_pending[int(e)][k].append((o16[j], cp[j]))
                self._ol_npend[int(e), k] += 1
        if len(self._ol_ready) > self._OL_READY_CAP:
            del self._ol_ready[:len(self._ol_ready) - self._OL_READY_CAP]

    def _opp_head_metrics(self, sums: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """P59 J2 / J3, over the update's minibatches (every epoch): the next-card head's cross-entropy and top-1 accuracy
        per target row; the hand head's log loss per hidden-pool card beside the prior's on the same rows (P33f: the prior
        0.3914, the public probe 0.3780 -- opponent_heads.PRIOR_REFERENCE / PUBLIC_PROBE_REFERENCE); and the rollout's
        card choices and the rows they gave a target."""
        v = {k: float(t) for k, t in sums.items()}
        out: Dict[str, float] = {}
        tg = self._opp_targets
        if tg is not None:
            out["opp_card_choices"] = float(tg.choices_seen)
            out["opp_card_targets"] = float(tg.targets_set)
        if self.aux_opp_card > 0.0 and v.get("card_n", 0.0) > 0:
            out["opp_card_loss"] = v["card_ce"] / v["card_n"]
            out["opp_card_acc"] = v["card_hits"] / v["card_n"]
            out["opp_card_rows"] = v["card_n"]
        if self.aux_opp_hand > 0.0 and v.get("hand_entries", 0.0) > 0:
            out["opp_hand_loss"] = v["hand_bce"] / v["hand_entries"]
            out["opp_hand_prior_loss"] = v["hand_prior_bce"] / v["hand_entries"]
            out["opp_hand_rows"] = v["hand_rows"]
        return out

    def _opp_legal_game_over(self, envs: np.ndarray) -> None:
        """P31 1d: a game ended; its pending positions were never answered and get no label."""
        for e in np.asarray(envs, dtype=np.int64):
            if self._ol_npend[int(e)].sum() > 0:
                self._ol_pending[int(e)] = [[], []]
                self._ol_npend[int(e)] = 0

    def _opp_legal_update(self) -> Dict[str, float]:
        """P31 1d: one optimiser step on the answered positions, BCE on the 84 x 2 flags.
        `opp_legal_copy_acc` is how often the position's own can_opp flags were already the answer
        and `opp_legal_changed_frac` how often they were not -- the part a head cannot copy."""
        out: Dict[str, float] = {"opp_legal_ready": float(len(self._ol_ready)),
                                 "opp_legal_pending": float(self._ol_npend.sum())}
        n = len(self._ol_ready)
        if n < max(1, self.aux_opp_legality_min_batch):
            return out
        recs, self._ol_ready = self._ol_ready, []
        obs = torch.stack([r[0] for r in recs]).float()
        y = torch.stack([r[1] for r in recs]).float()
        cp = torch.stack([r[2] for r in recs]).float()
        net = cast(Any, self.active_net)
        net.train()
        self.optimizer.zero_grad(set_to_none=True)
        bce_sum, correct = 0.0, 0.0
        for k in range(0, n, self.batch_size):
            sl = slice(k, k + self.batch_size)
            logits = net.forward_opp_legal(obs[sl]).float()
            bce = F.binary_cross_entropy_with_logits(logits, y[sl], reduction="sum") / 168.0
            (self.aux_opp_legality * bce / n).backward()
            with torch.no_grad():
                bce_sum += float(bce)
                correct += float(((logits > 0).float() == y[sl]).float().sum()) / 168.0
        nn.utils.clip_grad_norm_(self.active_net.parameters(), max_norm=self.max_grad_norm)
        self.optimizer.step()
        net.eval()
        with torch.no_grad():
            changed = float((cp != y).float().mean())
        out.update({"opp_legal_n": float(n), "opp_legal_loss": bce_sum / n,
                    "opp_legal_acc": correct / n, "opp_legal_copy_acc": 1.0 - changed,
                    "opp_legal_changed_frac": changed})
        return out

    def _card_aux_update(self) -> Dict[str, float]:
        """Card-event target: --aux-card-steps optimiser steps, each on a minibatch drawn from the
        buffer; masked MSE on the standardised targets at the held cards."""
        out: Dict[str, float] = {"card_aux_ready": float(len(self._card_ready)),
                                 "card_aux_labelled": float(self._card_labelled),
                                 "card_aux_label_s": float(self._card_label_seconds)}
        self._card_label_seconds = 0.0
        n = len(self._card_ready)
        if n < max(1, self.aux_card_min_batch) or self.aux_card_steps <= 0:
            return out
        net = cast(Any, self.active_net)
        net.train()
        se_sum, lab_sum = 0.0, 0.0
        for _ in range(self.aux_card_steps):
            pick = np.random.randint(0, n, size=min(self.aux_card_batch, n))
            recs = [self._card_ready[int(k)] for k in pick]
            dev = recs[0].obs.device
            obs = torch.stack([r.obs for r in recs]).float()
            cards = torch.from_numpy(np.stack([r.cards for r in recs]).astype(np.int64)).to(dev)
            y = torch.from_numpy(np.stack([r.target for r in recs])).to(dev)
            m = torch.from_numpy(np.stack([r.mask for r in recs])).to(dev)
            pred = net.forward_card_aux(obs).float()                           # (b, 110, D)
            idx = (cards - 1).clamp_min(0).unsqueeze(-1).expand(-1, -1, pred.shape[-1])
            g = torch.gather(pred, 1, idx)                                     # (b, 12, D)
            n_lab = float(m.sum())
            se = ((g - y) ** 2 * m).sum()
            self.optimizer.zero_grad(set_to_none=True)
            (self.aux_card_coef * se / max(1.0, n_lab)).backward()
            nn.utils.clip_grad_norm_(self.active_net.parameters(), max_norm=self.max_grad_norm)
            self.optimizer.step()
            se_sum += float(se.detach())
            lab_sum += n_lab
        net.eval()
        # the targets are standardised, so 1 - mse is the explained share of their variance
        out.update({"card_aux_n": float(self.aux_card_steps * min(self.aux_card_batch, n)),
                    "card_aux_loss": se_sum / max(1.0, lab_sum), "card_aux_r2": 1.0 - se_sum / max(1.0, lab_sum)})
        return out

    def _aux_update(self) -> Dict[str, float]:
        """Aux targets: one step on the labelled positions, ownership CE plus VP-margin MSE."""
        out: Dict[str, float] = {"aux_ready": float(len(self._aux_ready)),
                                 "aux_pending": float(sum(len(p) for p in self._aux_pending))}
        n = len(self._aux_ready)
        if n < max(1, self.aux_min_batch):
            return out
        recs, self._aux_ready = self._aux_ready, []
        dev = recs[0][0].device
        obs = torch.stack([r[0] for r in recs]).float()
        cls = torch.from_numpy(np.stack([r[1] for r in recs])).to(dev)
        vp = torch.tensor([r[2] for r in recs], dtype=torch.float32, device=dev)
        net = cast(Any, self.active_net)
        net.train()
        self.optimizer.zero_grad(set_to_none=True)
        own_loss_sum = 0.0
        vp_loss_sum = 0.0
        correct = 0.0
        for k in range(0, n, self.batch_size):
            sl = slice(k, k + self.batch_size)
            own_logits, vp_pred = net.forward_aux(obs[sl])
            own_logits = own_logits.float()
            own_ce = F.cross_entropy(own_logits.reshape(-1, 3), cls[sl].reshape(-1), reduction="sum") / 84.0
            vp_se = F.mse_loss(vp_pred.float().reshape(-1), vp[sl], reduction="sum")
            loss = (self.aux_own_coef * own_ce + self.aux_vp_coef * vp_se) / n
            loss.backward()
            with torch.no_grad():
                own_loss_sum += float(own_ce)
                vp_loss_sum += float(vp_se)
                correct += float((own_logits.argmax(-1) == cls[sl]).float().sum()) / 84.0
        nn.utils.clip_grad_norm_(self.active_net.parameters(), max_norm=self.max_grad_norm)
        self.optimizer.step()
        net.eval()
        out.update({"aux_n": float(n), "aux_own_loss": own_loss_sum / n, "aux_own_acc": correct / n,
                    "aux_vp_loss": vp_loss_sum / n})
        return out

    def _setup_mc_update(self) -> Dict[str, float]:
        """--setup-mc-credit: one clipped policy step on the setup placements whose games ended."""
        out: Dict[str, float] = {"setup_mc_ready": float(len(self._setup_ready)),
                                 "setup_mc_pending": float(sum(len(p) for p in self._setup_pending))}
        n = len(self._setup_ready)
        if n < max(1, self.setup_mc_min_batch):
            return out
        recs, self._setup_ready = self._setup_ready, []
        obs = torch.stack([r[0] for r in recs])
        masks = torch.stack([r[1] for r in recs])
        act = torch.stack([r[2] for r in recs]).long().reshape(-1)
        old_lp = torch.stack([r[3] for r in recs]).float().reshape(-1)
        v = torch.stack([r[4] for r in recs]).float().reshape(-1)
        g = torch.tensor([r[6] for r in recs], dtype=torch.float32, device=obs.device)
        adv = g - v
        if self.setup_script_frac > 0.0:
            # Centred per side. The credit result - V averaged +0.03..+0.18 in every update of
            # E7-10-44 and E7-11-44 (the learner beats its pool ~71% of the time and the critic
            # cannot see the opponent). A uniform positive credit barely moves the policy's own
            # placements (p ~ 1, gradient ~ 0) but pushes every scripted one up at full strength --
            # E7-11-44 adopted a -12.5 pp USSR opening that way. Centred, a scripted opening rises
            # only where its games beat the average of that side's placements in the batch.
            side = torch.tensor([int(r[5]) for r in recs], device=obs.device)
            for _code in (1, -1):
                _sel = side == _code
                if bool(_sel.any()):
                    adv[_sel] = adv[_sel] - adv[_sel].mean()
            out["setup_mc_adv_centre_us"] = float((g - v)[side == 1].mean()) if bool((side == 1).any()) else 0.0
            out["setup_mc_adv_centre_ussr"] = float((g - v)[side == -1].mean()) if bool((side == -1).any()) else 0.0
            # The rollout log-prob is stale by the time a game ends -- several PPO updates later.
            # For the policy's own placements (p ~ 1) that hardly matters; for a scripted one at
            # p ~ 1e-8 a few nats of drift puts the ratio far outside the clip, which then passes
            # the gradient of a LOST game at full weight x ratio and blocks that of a won one: the
            # update drove the scripted openings down and the setup entropy to 0 (E7-10-44's first
            # launch, voided). Measured from the current policy instead, every ratio starts at 1 and
            # the single step below is a plain result-minus-baseline policy gradient.
            with torch.no_grad():
                old_lp = torch.cat([
                    F.log_softmax(self.active_net(obs[i:i + self.batch_size], masks[i:i + self.batch_size])[0].float(),
                                  dim=-1).gather(1, act[i:i + self.batch_size].unsqueeze(1)).squeeze(1)
                    for i in range(0, n, self.batch_size)])
        # Scale only: the critic baseline already centres it, and a state-only baseline cannot
        # bias the gradient however wrong the critic is.
        adv_n = adv / adv.std().clamp(min=0.1) if n > 1 else adv
        self.active_net.train()
        self.optimizer.zero_grad(set_to_none=True)
        clip_n = 0.0
        ratio_dev = 0.0
        for i in range(0, n, self.batch_size):
            sl = slice(i, i + self.batch_size)
            logits = self.active_net(obs[sl], masks[sl])[0].float()
            lp = F.log_softmax(logits, dim=-1).gather(1, act[sl].unsqueeze(1)).squeeze(1)
            ratio = torch.exp(torch.clamp(lp - old_lp[sl], -20.0, 20.0))
            a = adv_n[sl]
            surr = torch.min(ratio * a, torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * a)
            loss = -self.setup_mc_coef * surr.sum() / n
            loss.backward()
            with torch.no_grad():
                clip_n += float(((ratio < 1.0 - self.clip_eps) | (ratio > 1.0 + self.clip_eps)).float().sum())
                ratio_dev += float((ratio - 1.0).abs().sum())
        nn.utils.clip_grad_norm_(self.active_net.parameters(), max_norm=self.max_grad_norm)
        self.optimizer.step()
        self.active_net.eval()
        if self.setup_script_frac > 0.0:
            out["setup_script_lp_mean"] = float(old_lp.mean())
        out.update({"setup_mc_n": float(n), "setup_mc_result_mean": float(g.mean()),
                    "setup_mc_adv_mean": float(adv.mean()), "setup_mc_adv_std": float(adv.std()) if n > 1 else 0.0,
                    "setup_mc_clip_frac": clip_n / n, "setup_mc_ratio_dev": ratio_dev / n})
        return out

    def _update_setup_entropy(self, h: float) -> None:
        """--setup-entropy-floor: move the setup bonus toward holding setup entropy at the floor."""
        c = self.setup_ent_coef + self.setup_entropy_lr * (self.setup_entropy_floor - float(h))
        self.setup_ent_coef = min(self.setup_entropy_max_coef, max(0.0, c))

    def _graphed_forward(self, obs_t: torch.Tensor, masks_t: torch.Tensor,
                         learner_np: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The rollout forward as CUDA-graph replays: the learner over every env, and in a mixed
        batch the pool opponent over every env too; the opponent's rows are then copied into the
        learner's logits. Values always come from the learner (see the eager branch in
        collect_rollouts for why).

        The two replays run one after the other on the current stream, NEVER concurrently on two
        streams. A captured graph bakes in the cuBLAS workspace of the stream it was captured on,
        and PyTorch hands out streams from a pool of 32 per device, reused round-robin. After ~16
        captures (two streams each; one capture per new pool member, i.e. per snapshot) an
        opponent's graph can share the learner's workspace, and replayed concurrently their split-K
        kernels, which coordinate through counters in that workspace, deadlocked the GPU: E4-42-03,
        E4-42-05 and E4-44-05 all hung here, in the first sync after the replays, with the GPU at
        100% and low power (research/log/training_throughput_cpu.md). Serialised replays cannot
        race whatever workspace they share.
        """
        assert self._graphs is not None
        g_l = self._graphs.get(self.active_net)
        g_l.load(obs_t, masks_t)
        mixed = self.opponent_pool is not None and not bool(learner_np.all())
        if not mixed:
            g_l.replay()
            logits, v_win_t, v_vp_t = g_l.outputs()
            return logits, v_win_t, v_vp_t
        assert self.opponent_pool is not None
        g_l.replay()
        logits, v_win_t, v_vp_t = g_l.outputs()
        logits = logits.float()
        for net, rows in self.opponent_pool.opponent_rows(learner_np):
            idx = torch.from_numpy(rows).to(self.device)
            if net is self.opponent_pool.current:
                g_o = self._graphs.get(net)
                g_o.load(obs_t, masks_t)
                g_o.replay()
                logits.index_copy_(0, idx, g_o.static_out[0].index_select(0, idx).float())
            else:
                # P45: a league member, or a per-game own-pool member (L6), on the rows of its own games: a graph
                # at a small padded batch (GraphCache.bucket), one launch instead of an eager pass per member --
                # eager, twelve members per step held a per-game run to 28k steps/s against 61k.
                out = self._graphs.run_rows(net, obs_t.index_select(0, idx), masks_t.index_select(0, idx))
                logits.index_copy_(0, idx, out.float())
        return logits, v_win_t, v_vp_t

    def _searched_opponent_moves(self, obs_t: torch.Tensor, masks_t: torch.Tensor, logits: torch.Tensor,
                                 actions_t: torch.Tensor, learner_np: np.ndarray
                                 ) -> Tuple[torch.Tensor, torch.Tensor, Optional[np.ndarray]]:
        """(logits, actions, hold) with the searched opponent's rows filled in (see collect_rollouts)."""
        so = self.searched_opp
        assert so is not None and self.env is not None
        idx = so.opponent_rows(learner_np)
        if not idx.size:
            return logits, actions_t, None
        idx_t = torch.from_numpy(idx).to(self.device)
        with torch.no_grad():
            if self._graphs is not None:
                g = self._graphs.get(so.snapshot)
                g.load(obs_t, masks_t)
                g.replay()
                so_logits = g.static_out[0].index_select(0, idx_t).float()
            else:
                so_logits = so.snapshot(obs_t.index_select(0, idx_t), masks_t.index_select(0, idx_t))[0].float()
        logits = logits.float()
        logits.index_copy_(0, idx_t, so_logits)
        greedy_t = so_logits.argmax(dim=-1)
        actions_t = actions_t.clone()
        actions_t.index_copy_(0, idx_t, greedy_t)
        greedy = np.zeros(self.num_envs, dtype=np.int64)
        greedy[idx] = greedy_t.cpu().numpy()
        envs, picks, hold = so.plan(self.env.runner, np.asarray(self._masks_np), idx, greedy)
        if envs.size:
            actions_t[torch.from_numpy(envs).to(self.device)] = torch.from_numpy(picks).to(self.device)
        return logits, actions_t, (hold if hold.any() else None)

    @property
    def has_opponent(self) -> bool:
        """Whether any game is the learner against someone else: an opponent pool (mixed envs, a fixed exploit
        target at --opponent-frac 1.0) or the searched opponent. Without one every game is self-play, and every
        statistic is what it always was."""
        return self.opponent_pool is not None or self.searched_opp is not None

    def _learner_seat_of(self, env_idx: int) -> int:
        """The learner's seat in env `env_idx`'s current game: +1 US / -1 USSR against an opponent, 0 in self-play."""
        if self._selfplay_mask[env_idx]:
            return 0
        if self.opponent_pool is not None and bool(self.opponent_pool.is_mixed[env_idx]):
            return int(self.opponent_pool.learner_side[env_idx])
        if self.searched_opp is not None and bool(self.searched_opp.is_searched[env_idx]):
            return int(self.searched_opp.side[env_idx])
        return 0

    def seat_env(self, us: Any, ussr: Any) -> None:
        """Seat each env's sides in a feature set (`TsVectorizedEnv.set_obs_features`) and re-read the observations and
        masks the next rollout step acts on. The runner rebuilds them for the current positions, but the arrays taken
        at reset are views of the buffer it replaced: without this the first step's rows stay in the old sets (and a
        rule bit's mask unapplied) -- for an opponent observed in its own observation bits, the wrong view."""
        self.env.set_obs_features(us, ussr)
        self._obs_np = np.array(self.env.runner.get_observations(), copy=False)
        self._masks_np = np.array(self.env.runner.get_action_masks(), copy=False)

    def _check_opponent_view(self, pool: Any) -> None:
        """Refuse a pool whose seats are not observed as it says before a rollout touches the env.

        The pool's learner set must be the learner's. A frozen seat with its own observation bits
        (`OpponentPool.opponent_own_view`) is sound only where no learner target reads a value at an opponent row --
        the learner's one pass over the batch reads the opponent's rows in the opponent's view -- which is per-player
        GAE with the update on the learner's rows only. And the env must seat each side in the set the pool gives it,
        or one network would read the other's view without failing."""
        if pool.obs_features != self.obs_features:
            raise ValueError("opponent pool observation features do not match the learner")
        own = int(getattr(pool, "observation_bits_differ", 0))
        if own and not (self.per_player_gae and self.update_learner_rows_only):
            raise ValueError(f"an opponent observed in its own observation bits ({own:#x} differ from the learner's) "
                             "needs --per-player-gae and --update-learner-rows-only: the learner's critic reads the "
                             "opponent's rows in the opponent's view, so no learner target may read a value there")
        env_us = getattr(self.env, "obs_features_us", None)
        env_ussr = getattr(self.env, "obs_features_ussr", None)
        if own and env_us is not None and env_ussr is not None:
            us, ussr = pool.seat_features()
            if not (np.array_equal(np.asarray(env_us), us) and np.array_equal(np.asarray(env_ussr), ussr)):
                raise ValueError("the env does not seat each side in the feature set the opponent pool gives it "
                                 "(env.set_obs_features(*pool.seat_features()))")

    def _fast_host_path(self) -> bool:
        """Whether this rollout moves its per-step host data without host syncs (host_copies.py; the trainer profile's
        A1 / A3 / A4, 2026-12-11). Only on CUDA, and only for a configuration on the allow-list
        (ai/training/fast_host_allowlist.py): every rollout feature at the value the fast path was checked at, and no
        trainer attribute that list has not reviewed -- so a feature added later takes the plain path, which is the old
        code, until someone checks it and adds it there deliberately. `--no-fast-host-copies` (`fast_host_copies =
        False`) forces the plain path. The rows stored are the same either way, bit for bit."""
        if self.device.type != "cuda" or not self.fast_host_copies:
            return False
        why = fast_host_blockers(self)
        if why and not self._fast_host_noted:
            if any(w.startswith("unreviewed") for w in why):
                # Said once: an attribute the allow-list has not reviewed is a feature nobody has checked yet.
                print("[fast host copies] off: " + "; ".join(why), flush=True)
            self._fast_host_noted = True
        return not why

    def _host_io_init(self) -> None:
        """The fast path's pinned buffers, made once."""
        if self._pins is None:
            self._pins = PinnedHostArrays()
            # The env releases the registration before its runner's buffers can be freed or moved (TsVectorizedEnv).
            self.env.host_pins = self._pins
            self._staged = StagedCopy(self.device)
            self._readback = ReadBack()
            self._pd_gather = PinnedGather(self.device)

    # ------------------------------------------------------------------ P67: level 1 in the rollout

    def _two_level_begin(self) -> None:
        """A rollout of a network with level 1: the configuration checked once (`two_level_blockers`), the kept state made
        once, and every kept play re-filed with its output recomputed by the current weights."""
        if not self._two_level_checked:
            why = two_level_blockers(self)
            if why:
                raise ValueError("a network with level 1 (P67) trains on the base recipe's options only; off them: "
                                 + ", ".join(why))
            self._two_level_checked = True
        if self._kept is None:
            self._kept = KeptState(self.num_envs, self.buffer.obs_dim, kept_width(self.active_net), self.device,
                                   age_count_of(self.active_net) or AGE_APPLIED)
        shape = (self.buffer.buffer_size, self.num_envs)
        if self._row_plays is None or tuple(self._row_plays.shape) != shape:
            self._row_plays = torch.full(shape, -1, dtype=torch.long, device=self.device)
            self._row_age = torch.zeros((*shape, AGE_WIDTH), device=self.device)
        self._row_plays.fill_(-1)
        assert self._row_age is not None
        self._row_age.zero_()
        self._kept.begin_rollout(cast(LadderNet, self.active_net))

    def _kept_opponent_begin(self) -> None:
        """A rollout against a frozen network with level 1 (P67): its seat made once, or refused."""
        nets = [] if self.opponent_pool is None else [n for n in self.opponent_pool.nets if kept_width(n)]
        if not nets:
            self._opp_kept = None
            return
        why = kept_opponent_blockers(self)
        if why:
            raise ValueError("an opponent with level 1 (P67) cannot be seated: " + "; ".join(why))
        if self._opp_kept is None or self._opp_kept.net is not nets[0]:
            self._opp_kept = KeptOpponent(cast(LadderNet, nets[0]), self.num_envs, self.buffer.obs_dim,
                                          ActionEncoder.FLAT_ACTION_SIZE, self.device, self._graphs is not None)
        self._opp_kept.begin_rollout()

    def _tag_afterstates(self, rows: AfterstateRows) -> None:
        """Each captured moment (and each of its roll outcomes) tagged with the play its side holds now."""
        assert self._kept is not None
        envs, sides = np.asarray(rows.envs), np.asarray(rows.sides)
        plays = self._kept.plays_of(envs, sides).to(rows.obs.device)
        # Each moment's own count: what its side's next decision would read there, not the count after the step.
        applied = step_counts(self.env.runner.get_afterstate_applied(), self.device)
        if int(applied.numel()) != len(envs):
            raise RuntimeError(f"P67: {len(envs)} captured moments, {int(applied.numel())} step counts")
        rows.obs = tag(rows.obs, plays, self._kept.age_of(envs, sides, applied).to(rows.obs.device))
        if rows.face_obs is not None:
            fr_np = np.asarray(rows.face_row, dtype=np.int64)
            fr = torch.from_numpy(fr_np).to(rows.face_obs.device)
            # A roll's outcome comes after the die (and any the compound node covers): at least one step past its row,
            # which is all the age reads of it (more steps than the side's own decisions).
            face_applied = applied.index_select(0, fr.to(applied.device)) + 1
            rows.face_obs = tag(rows.face_obs, plays.to(rows.face_obs.device).index_select(0, fr),
                                self._kept.age_of(envs[fr_np], sides[fr_np], face_applied).to(rows.face_obs.device))

    def _rows_with_own_kept(self, net: nn.Module, obs: torch.Tensor, sel: Any) -> torch.Tensor:
        """Buffer rows `sel` (a slice or an index tensor) as `net`'s level-2 input, its own level 1 run once on each
        distinct play among them (no gradient where none is enabled): pi_ref's pass over the buffer."""
        assert self._row_plays is not None and self._row_age is not None and self._play_obs is not None
        plays = self._row_plays.view(-1)[sel]
        return rows_with_kept(cast(LadderNet, net), tag(obs, plays, self._row_age.view(-1, AGE_WIDTH)[sel]),
                              self._play_obs)

    def _minibatch_kept(self, pp: PlayPartition, j: int, run: Optional[Tuple[int, int]] = None
                        ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Level 1 of the active network on minibatch `j`'s plays (or on the group of them ranked [run[0], run[1]),
        --level1-groups), once each, with gradient; returned as the function that turns any tagged row of those plays (a
        decision, afterstate or pre-deal row) into level 2's input."""
        assert self._play_obs is not None
        lo, hi = (int(pp.bounds[j]), int(pp.bounds[j + 1])) if run is None else run
        plays = pp.perm[lo:hi]
        n = int(plays.numel())
        with self._amp():
            kept_mb = (level1_kept(cast(LadderNet, self.active_net), self._play_obs.index_select(0, plays)).float()
                       if n else None)
        width = kept_width(self.active_net)

        def to_input(tagged: torch.Tensor) -> torch.Tensor:
            obs, p, age = untag(tagged)
            has = p >= 0
            local = pp.rank.index_select(0, p.clamp(min=0)) - lo
            if bool(((local < 0) | (local >= n)).logical_and(has).any()):
                raise RuntimeError("P67: a row of the minibatch belongs to a play outside it")
            if kept_mb is None:
                kept = obs.new_zeros((obs.shape[0], width))
            else:
                kept = kept_mb.index_select(0, local.clamp(min=0, max=max(n - 1, 0)))
                kept = torch.where(has.unsqueeze(1), kept, torch.zeros_like(kept))
            return torch.cat([obs, kept.to(obs.dtype), age], dim=1)

        return to_input

    def _rollout_value_fn(self, fn: Callable[[nn.Module, torch.Tensor], torch.Tensor]
                          ) -> Callable[[torch.Tensor], torch.Tensor]:
        """`fn(active_net, obs)` for the rollout's captured moments; with level 1 their tagged rows read the kept output
        the rollout computed for their play."""
        if self._play_kept is None:
            return lambda _o: fn(self.active_net, _o)
        table = self._play_kept
        return lambda _o: fn(self.active_net, with_kept(_o, table.to(_o.device)))

    def collect_rollouts(self) -> Dict[str, Any]:
        """Collects on-policy rollouts across all parallel environments."""
        if self.temp_pairs is not None and not self._pairs_checked:
            self._check_temperature_pairs()
        if self.opponent_pool is not None:
            self._check_opponent_view(self.opponent_pool)
        t0 = time.time()
        if self._search_pool is not None:
            self._search_pool.begin()
        self.active_net.eval()
        if self._graphs is not None:
            self._graphs.begin_rollout()
            # Release the graphs of pool members evicted since the last rollout.
            self._graphs.retain([self.active_net] + (list(self.opponent_pool.nets)
                                                     if self.opponent_pool is not None else [])
                                + ([self.searched_opp.snapshot] if self.searched_opp is not None else []))
        if self.opponent_pool is not None:
            self.opponent_pool.start_iteration()
            self._selfplay_mask = ~self.opponent_pool.is_mixed
        else:
            self._selfplay_mask = np.ones(self.num_envs, dtype=bool)
        if self.searched_opp is not None:
            if self.searched_opp.maybe_refresh(self.active_net, int(self.total_env_steps)):
                print(f"[searched opponent] the snapshot refreshed from the learner at "
                      f"{self.total_env_steps / 1e6:.0f}M", flush=True)
            # Its games are the learner against the root, not self-play: kept out of the self-play
            # statistics as a pool game is.
            self._selfplay_mask &= ~self.searched_opp.is_searched
        self._apply_views()
        self.buffer.reset()
        if self.two_level:
            self._two_level_begin()
        self._kept_opponent_begin()
        if self._opp_targets is not None:
            self._opp_targets.reset()
        # P64: each env's game's pair (a device copy, refreshed when a game ends), the rows' records, and the sums the
        # per-pair metrics are read from: games finished (pair, episode); per pair the learner rows' entropy at 1 and
        # at the row's temperature, and their count; per seat the entropy at the row's temperature.
        _pair_eps: List[Tuple[int, Dict[str, Any]]] = []
        _env_pair_t: Optional[torch.Tensor] = None
        _pair_ent: Optional[torch.Tensor] = None
        seat_ent_t_sum = {1: torch.zeros((), device=self.device), -1: torch.zeros((), device=self.device)}
        if self.temp_pairs is not None:
            if not self._pairs_started:
                # The first rollout's games (a resumed run's too: the games restart, and the sampling stream is
                # restored by now).
                self._draw_pairs(np.arange(self.num_envs))
                self._pairs_started = True
            _shape = (self.buffer.buffer_size, self.num_envs)
            if self._row_temp is None or tuple(self._row_temp.shape) != _shape:
                self._row_temp = torch.ones(_shape, dtype=torch.float32, device=self.device)
                self._row_vin = torch.zeros((*_shape, 2), dtype=torch.float32, device=self.device)
                self._row_pair = torch.zeros(_shape, dtype=torch.int64, device=self.device)
            _env_pair_t = torch.from_numpy(self._env_pair).to(self.device)
            _pair_ent = torch.zeros((3, len(self.temp_pairs)), device=self.device)
        # P64 3c: the learner's headline card choices this rollout, and the turns whose explorer was drawn at a park.
        _hl_rows = torch.zeros((), device=self.device)
        _redraws = 0
        if self.explore_cut:
            # Each step's cut parks, read after the rollout's last step (_read_cut_values).
            self._cut_rows, self._cut_keep = [], []
            self._cut_win = self._cut_vp = None
        if self.active_search is not None:
            if self.active_search.maybe_refresh(self.active_net, int(self.total_env_steps)):
                print(f"[active search] the searched snapshot refreshed from the learner at "
                      f"{self.total_env_steps / 1e6:.0f}M", flush=True)
            self.active_search.begin_rollout(self.buffer)
        if self._behaviour_w is not None:
            self._behaviour_w.fill_(1.0)
        if self.opening_seeder is not None and not self._openings_started:
            self.opening_seeder.draw(np.arange(self.num_envs))
            self._openings_started = True
        if self.seeder is not None and not self._seed_started:
            # The first rollout's games are drawn here rather than in __init__, because a resumed
            # run only knows its step count (and so whether seeding has started) after loading.
            self.seeder.draw(np.arange(self.num_envs), self.total_env_steps)
            self._seed_started = True
        seat_entropy_sum = {1: torch.zeros((), device=self.device), -1: torch.zeros((), device=self.device)}
        seat_entropy_n = {1: torch.zeros((), device=self.device), -1: torch.zeros((), device=self.device)}
        setup_entropy_sum = torch.zeros((), device=self.device)
        setup_entropy_n = torch.zeros((), device=self.device)
        pm_n = torch.zeros((), device=self.device)
        pm_event = torch.zeros((), device=self.device)
        _setup_slot = setup_phase_slot()
        sp_games = 0.0
        sp_us_wins = 0.0
        completed_episodes: List[Dict[str, Any]] = []
        # The learner's games against an opponent (a pool member, a fixed exploit target, the searched root), each
        # with the seat the learner played in it (`learner_seat`, +1 US / -1 USSR): self-play games stay in
        # `completed_episodes` alone, so a run without an opponent reports exactly what it always did.
        opponent_episodes: List[Dict[str, Any]] = []
        # The per-step host traffic without host syncs (host_copies.py): only on CUDA and only where nothing between two
        # steps rewrites the runner's buffers (`_fast_host_path`); the stored rows are the plain path's bit for bit.
        _fast = self._fast_host_path()
        _prefetch: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        # The fast path's copies out of the runner's own (page-locked) buffers are asynchronous DMAs: `_copied` is an
        # event recorded right after each, waited on immediately before the next env.step, which is what rewrites those
        # buffers. Today the step's read back already orders it (it follows the copies on the stream), so the wait
        # finds the event done and costs nothing; the event makes it a guarantee rather than a consequence of where the
        # read back happens to sit, so no later reordering of the loop can let a step rewrite a buffer mid-copy.
        _copied: Optional[torch.cuda.Event] = None
        if _fast:
            self._host_io_init()
        _v_win_np: Optional[np.ndarray] = None
        # --overlap-rollout: the moves are drawn from the rollout's own stream, so the update beside it (which draws from
        # torch's global one) cannot shift them; None (torch's global stream) otherwise.
        _sample_gen: Optional[torch.Generator] = self._overlap.generator if self._overlap is not None else None

        for _ in range(self.buffer_size):
            # copy=True is load-bearing. The env's observation and mask arrays are views into
            # buffers the runner reuses, so `env.step()` below overwrites them in place -- and
            # `buffer.add` is called *after* that step. On CUDA `.to(device)` already copies, so
            # this was invisible; on CPU `.to("cpu")` is a no-op and the buffer stored the
            # *post*-step observation and mask against the pre-step action. It hid during setup,
            # where consecutive masks are identical, and only showed on the step where the side
            # to move changed.
            # Who is to move in each environment, needed before acting so the batch can be
            # split between the learner and a frozen opponent.
            _dp = np.asarray(self.env.runner.get_decision_players(), dtype=np.int8)
            if self.opponent_pool is not None:
                learner_np = self.opponent_pool.learner_acts(_dp)
            else:
                learner_np = np.ones(self.num_envs, dtype=bool)
            if self.searched_opp is not None:
                learner_np = self.searched_opp.learner_acts(_dp, learner_np)
            # Whose seat each decision is, before any override below (the seeders, random setups, the event
            # forcer, active search) turns a forced learner move into an environment move: the learner's seat
            # record (--update-learner-rows-only) is about the seat, not about who chose this move, and read
            # from the overridden mask it recorded the opponent's seat at every forced learner decision.
            _learner_seat_np = np.array(learner_np, dtype=bool, copy=True)
            if self.learner_rule is not None:
                # P58: the rule restricts the mask of the learner's rows before anything reads it, so the sampled
                # move, the stored log-prob, the stored mask and the update all see the restricted distribution.
                self._masks_np, _ = self.learner_rule.restrict(self._obs_np, self._masks_np, _dp,
                                                               np.asarray(learner_np, dtype=bool),
                                                               self.env.runner.get_state)
            _dp_dev: Optional[torch.Tensor] = None
            if _fast:
                assert self._pins is not None and self._staged is not None
                if _prefetch is not None:
                    # Issued right after the last step's env.step, from the runner's page-locked buffers.
                    obs_t, masks_t = _prefetch
                    _prefetch = None
                else:
                    obs_t = self._pins.tensor(self._obs_np).to(self.device, torch.float32, non_blocking=True)
                    masks_t = self._pins.tensor(self._masks_np).to(self.device, non_blocking=True)
                    # Waited on before the next env.step (see `_copied` above).
                    _copied = torch.cuda.Event()
                    _copied.record()
                learner_t, _dp_dev = self._staged.copy([np.asarray(learner_np), _dp])
            else:
                obs_t = torch.from_numpy(self._obs_np).to(self.device, torch.float32, copy=True)
                masks_t = torch.from_numpy(self._masks_np).to(self.device, copy=True)
                learner_t = torch.from_numpy(learner_np).to(self.device)
            _hold: Optional[np.ndarray] = None
            # P64: the decider's temperature in each env's game, and its value inputs (1 - own, 1 - opponent's) after
            # the observation, which the network's value heads read (the observation itself is unchanged).
            _obs_in = obs_t
            _t_row: Optional[torch.Tensor] = None
            _vin_t: Optional[torch.Tensor] = None
            if self.temp_pairs is not None:
                assert self._pair_table is not None and _env_pair_t is not None
                _pt = self._pair_table.index_select(0, _env_pair_t)
                _is_us_t = torch.from_numpy(_dp.astype(np.int64)).to(self.device) == 1
                _t_row = torch.where(_is_us_t, _pt[:, 0], _pt[:, 1])
                _vin_t = temperature_value_inputs(_t_row, torch.where(_is_us_t, _pt[:, 1], _pt[:, 0]))
                _obs_in = with_value_inputs(obs_t, _vin_t)
                if self.explore is not None and self.explore.headline == "t1":
                    # P64 3c: a headline card choice samples at 1 for both seats whatever the turn's draw; its value
                    # inputs stay the draw's (above).
                    _hl = headline_choice_rows(obs_t, masks_t)
                    _t_row = torch.where(_hl, torch.ones_like(_t_row), _t_row)
                    _hl_rows += (_hl & learner_t).sum()

            if self._kept is not None:
                # P67: level 1 on this step's level-1 points, and each row's input to level 2 -- the observation and its
                # decider's kept output -- with the row's play.
                assert self._row_plays is not None
                _dp_l = (_dp_dev if _dp_dev is not None else torch.from_numpy(_dp).to(self.device)).long()
                assert self._row_age is not None
                _obs_in, _row_play, _row_age = self._kept.advance(cast(LadderNet, self.active_net), obs_t, masks_t,
                                                                  _dp_l, applied_steps(self.env.runner, self.device))
                self._row_plays[self.buffer.step] = _row_play
                self._row_age[self.buffer.step] = _row_age
            # P67: a frozen opponent with level 1 fills its own rows after the learner's pass (`_opp_kept` below).
            _pass_np = np.ones_like(_learner_seat_np) if self._opp_kept is not None else learner_np
            with torch.no_grad():
                if self._graphs is not None:
                    logits, v_win_t, v_vp_t = self._graphed_forward(_obs_in, masks_t, _pass_np)
                elif self.opponent_pool is None or bool(_pass_np.all()):
                    logits, v_win_t, v_vp_t = self.active_net(_obs_in, masks_t)
                else:
                    # One learner pass over the whole batch gives the learner's logits AND the
                    # values at every state (GAE must bootstrap with the learner's critic, opponent-
                    # chosen states included), and the opponent runs on its own rows only. This
                    # used to be three passes -- opponent rows, learner rows, then the learner again
                    # over everything for values -- about twice the work of a full batch.
                    #
                    # The opponent's rows are selected by index, computed on the host from
                    # `learner_np`, which is already there: a boolean mask on the device needs a
                    # nonzero() and so a CPU-GPU sync each time it is used.
                    logits, v_win_t, v_vp_t = self.active_net(obs_t, masks_t)
                    logits = logits.float()
                    # P45: the iteration's opponent on its own-pool rows, each league member on the rows
                    # of its own games.
                    for _net, _rows in self.opponent_pool.opponent_rows(learner_np):
                        opp_idx = torch.from_numpy(_rows).to(self.device)
                        opp_logits, _, _ = _net(obs_t.index_select(0, opp_idx), masks_t.index_select(0, opp_idx))
                        logits.index_copy_(0, opp_idx, opp_logits.float())
                if self._opp_kept is not None:
                    logits = self._opp_kept.fill(logits, obs_t, masks_t, _dp, _learner_seat_np, self.env.runner)
                v_win_t = v_win_t.squeeze(-1)
                v_vp_t = v_vp_t.squeeze(-1)
                if self.restart_pool is not None and self.restart_pool.awaiting_v.any():
                    # A restart's first decision: the critic's US win probability there is its v (P48b).
                    self.restart_pool.first_values((v_win_t.float().cpu().numpy() * _dp + 1.0) / 2.0)
                if self.critic_prior:
                    _turns_np = np.asarray(self.env.runner.get_turns())
                    _shift_t = self._prior_shift_rollout(obs_t, v_win_t, _dp, _turns_np, self.buffer.step)
                    v_win_t = prior_apply(v_win_t, _shift_t)
                    self._record_step_prior(self.buffer.step, _turns_np)

                # Multi-temperature exploration: Sample actions from temperature-scaled
                # behavior distribution beta(a|s) = softmax(logits / tau) with stratified per-env
                # temperatures (tau in [0.10, 0.50]) to encourage diverse trajectory exploration.
                # A play-mode decision: every legal action is a play-mode slot (event, space, Ops),
                # and event or space is among them -- the event/Ops choice for a chosen card.
                _pm = play_mode_rows(masks_t)
                _pm_learner = _pm & learner_t
                if self.temperature_schedule and self.num_envs > 1:
                    row_temps = self.env_temps
                else:
                    row_temps = torch.ones((self.num_envs, 1), dtype=torch.float32, device=self.device)
                if self.play_mode_temp != 1.0:
                    row_temps = torch.where(_pm_learner.unsqueeze(1), row_temps * self.play_mode_temp, row_temps)
                if _t_row is not None:
                    # P64: each seat samples at its own temperature in this game (the bands are refused off 1).
                    row_temps = _t_row.unsqueeze(1)
                if (self.temperature_schedule and self.num_envs > 1) or self.play_mode_temp != 1.0 \
                        or _t_row is not None:
                    actions_t = torch.multinomial(F.softmax(logits / row_temps, dim=-1), 1,
                                                  generator=_sample_gen).squeeze(1)
                else:
                    actions_t = torch.multinomial(F.softmax(logits, dim=-1), 1, generator=_sample_gen).squeeze(1)

                # NOTE (Design Choice): Store canonical (tau=1.0) log-probabilities rather than
                # temperature-scaled log-probs log(beta(a|s)). This ensures the PPO importance ratio
                # r_t(theta) = exp(cur_lp - old_lp) = pi_theta(a) / pi_theta_old(a) initializes at exactly
                # 1.0 at step 0, allowing PPO clipping [1 - eps, 1 + eps] to operate smoothly without
                # immediately saturating the clip bounds on modal actions under low temperatures.
                # Stratified temperature sampling thus acts as pure exploration noise for optimizing
                # the underlying canonical policy parameterization pi_theta.
                if self.setup_explore_frac > 0.0:
                    self._force_setup_exploration(actions_t, masks_t)
                if self.opponent_temperature is not None and not bool(learner_np.all()):
                    actions_t = opponent_actions(logits, actions_t, ~learner_t,
                                                 self.opponent_temperature)
                if self.searched_opp is not None:
                    # P40 Arm S: the searched opponent's rows -- the snapshot's logits (stored, so the
                    # row's log-prob is the snapshot's own), its greedy move, the root's move where it
                    # has decided, and the hold for games waiting on the root's batch.
                    logits, actions_t, _hold = self._searched_opponent_moves(
                        obs_t, masks_t, logits, actions_t, learner_np)

                if self.setup_script_frac > 0.0:
                    # After every other override, so a scripted game is scripted whoever moves;
                    # before the log-prob, so the stored one is the policy's own for that action.
                    self._apply_setup_script(actions_t, masks_t, _dp)

                unscaled_log_probs = F.log_softmax(logits, dim=-1)
                # P64: the stored log-probability is the one the move was drawn at -- the policy at the seat's
                # temperature -- so a tempered row is on-policy for the tempered policy the update reads it at.
                _lp_drawn = unscaled_log_probs if _t_row is None else F.log_softmax(logits / row_temps, dim=-1)
                # P31 1a: the floor, on the learner's own floor rows. Off (eps 0), nothing here
                # draws from the RNG, so a run without the flag is bit-identical to before.
                _eps = self._current_floor_eps()
                if _eps > 0.0:
                    _fr = floor_rows(masks_t, self.floor_rows_kind) & learner_t
                    if self.floor_scope == "seeded":
                        assert self.seeder is not None
                        _fr = _fr & torch.from_numpy(self.seeder.seeded).to(self.device)
                    actions_t, log_probs_t, _bw, _took = apply_floor(actions_t, unscaled_log_probs,
                                                                     masks_t, _fr, _eps)
                    if self._behaviour_w is None:
                        self._behaviour_w = torch.ones(self.buffer_size * self.num_envs,
                                                       dtype=torch.float32, device=self.device)
                    _s = self.buffer.step * self.num_envs
                    self._behaviour_w[_s:_s + self.num_envs] = _bw
                    self._floor_stats += torch.stack(
                        [_fr.sum(), _took.sum(), learner_t.sum()]).to(torch.float64)
                else:
                    log_probs_t = _lp_drawn.gather(1, actions_t.unsqueeze(1)).squeeze(1)
                # P31 1b: the forced precursor plays, after every other override. They are the
                # environment's: learner = 0 from here on (no policy gradient, not in the learner's
                # statistics), and the stored log-prob is the policy's own for the forced action.
                if self.seeder is not None:
                    _forced = self.seeder.apply(actions_t, np.asarray(self._masks_np), _dp,
                                                self.env.runner, bool(self.env._auto_advance))
                    if _forced.any():
                        learner_np = np.asarray(learner_np, dtype=bool) & ~_forced
                        learner_t = torch.from_numpy(learner_np).to(self.device)
                        _pm_learner = _pm & learner_t
                        _forced_t = torch.from_numpy(_forced).to(self.device)
                        log_probs_t = torch.where(
                            _forced_t,
                            unscaled_log_probs.gather(1, actions_t.unsqueeze(1)).squeeze(1),
                            log_probs_t)
                if self.setup_random_frac > 0.0:
                    _rs = self._random_setup_apply(actions_t, np.asarray(self._masks_np),
                                                   np.asarray(learner_np, dtype=bool))
                    if _rs.any():
                        learner_np = np.asarray(learner_np, dtype=bool) & ~_rs
                        learner_t = torch.from_numpy(learner_np).to(self.device)
                        _pm_learner = _pm & learner_t
                        _rs_t = torch.from_numpy(_rs).to(self.device)
                        log_probs_t = torch.where(
                            _rs_t, unscaled_log_probs.gather(1, actions_t.unsqueeze(1)).squeeze(1), log_probs_t)
                if self.opening_seeder is not None:
                    _fo = self.opening_seeder.apply(actions_t, np.asarray(self._masks_np), _dp, self.env.runner)
                    if _fo.any():
                        learner_np = np.asarray(learner_np, dtype=bool) & ~_fo
                        learner_t = torch.from_numpy(learner_np).to(self.device)
                        _pm_learner = _pm & learner_t
                        _fo_t = torch.from_numpy(_fo).to(self.device)
                        log_probs_t = torch.where(
                            _fo_t, unscaled_log_probs.gather(1, actions_t.unsqueeze(1)).squeeze(1), log_probs_t)
                if self.event_forcer is not None:
                    # Applicable events forced as the policy's OWN play: learner stays 1, the stored
                    # log-prob is log pi of the event, and a floor weight on the row goes back to 1.
                    _ev = self.event_forcer.apply(actions_t, masks_t, np.asarray(learner_np, dtype=bool),
                                                  self.env.runner, int(self.total_env_steps))
                    if _ev.any():
                        _ev_t = torch.from_numpy(_ev).to(self.device)
                        log_probs_t = torch.where(
                            _ev_t, unscaled_log_probs.gather(1, actions_t.unsqueeze(1)).squeeze(1),
                            log_probs_t)
                        if self.force_event_credit == "environment":
                            learner_np = np.asarray(learner_np, dtype=bool) & ~_ev
                            learner_t = torch.from_numpy(learner_np).to(self.device)
                            _pm_learner = _pm & learner_t
                        if self._behaviour_w is not None and _eps > 0.0:
                            _s = self.buffer.step * self.num_envs
                            _w = self._behaviour_w[_s:_s + self.num_envs]
                            _w[_ev_t] = 1.0
                if self.active_search is not None and self.active_search.joined:
                    # P36: the root's move at a fraction of the learner's entry decisions, played as
                    # ENVIRONMENT like a forced opening (learner 0, the stored log-prob the net's own of
                    # the move), with the root's improved policy filed as the row's search target.
                    _as = self.active_search.apply(actions_t, np.asarray(learner_np, dtype=bool),
                                                   self.env.runner, self.buffer, self.buffer.step)
                    if _as.any():
                        learner_np = np.asarray(learner_np, dtype=bool) & ~_as
                        learner_t = torch.from_numpy(learner_np).to(self.device)
                        _pm_learner = _pm & learner_t
                        _as_t = torch.from_numpy(_as).to(self.device)
                        log_probs_t = torch.where(
                            _as_t, unscaled_log_probs.gather(1, actions_t.unsqueeze(1)).squeeze(1), log_probs_t)

                # Per-seat policy entropy of the LEARNER's own decisions. Every collapse shows
                # entropy rising, and the pooled figure cannot say on which seat. Masked logits
                # are finite (-1e9), so p * log p is exactly zero there. Kept on the device: one
                # reduction per seat per step, no host sync.
                _ent = -(unscaled_log_probs.exp() * unscaled_log_probs).sum(dim=-1)
                _dp_t = _dp_dev if _dp_dev is not None else torch.from_numpy(_dp).to(self.device)
                for _code in (1, -1):
                    _sel = learner_t & (_dp_t == _code)
                    seat_entropy_sum[_code] += (_ent * _sel).sum()
                    seat_entropy_n[_code] += _sel.sum()
                # The learner's setup placements (global phase slot exactly 0 in SETUP).
                pm_n += _pm_learner.sum()
                pm_event += (_pm_learner & (actions_t == EVENT_SLOT)).sum()
                _setup_sel = learner_t & (obs_t[:, _setup_slot] < (0.5 / 6.0))
                setup_entropy_sum += (_ent * _setup_sel).sum()
                setup_entropy_n += _setup_sel.sum()
                if _t_row is not None:
                    assert _pair_ent is not None and _env_pair_t is not None and _vin_t is not None
                    assert self._row_temp is not None and self._row_vin is not None and self._row_pair is not None
                    # The entropy the moves were drawn at, beside the temperature-1 entropy above.
                    _ent_t = -(_lp_drawn.exp() * _lp_drawn).sum(dim=-1)
                    _lf = learner_t.float()
                    for _code in (1, -1):
                        seat_ent_t_sum[_code] += (_ent_t * (learner_t & (_dp_t == _code))).sum()
                    _pair_ent.index_add_(1, _env_pair_t, torch.stack([_ent * _lf, _ent_t * _lf, _lf]))
                    self._row_temp[self.buffer.step] = _t_row
                    self._row_vin[self.buffer.step] = _vin_t
                    self._row_pair[self.buffer.step] = _env_pair_t

            if _fast:
                # One read back a step: the actions, and the critic's values the tracker reads after the step.
                assert self._readback is not None
                actions_np, _v_win_np = self._readback.read([actions_t, v_win_t])
            else:
                actions_np = actions_t.cpu().numpy()
            if self.mode_cf is not None and self.total_env_steps >= self.mode_cf_from:
                # P31 1c: the learner's floor decisions, 1 in k, cloned before the step.
                _cand = np.flatnonzero((floor_rows(masks_t) & learner_t).cpu().numpy())
                _pick = self.mode_cf.pick(_cand)
                if _pick.size:
                    self.mode_cf.enqueue(self.buffer.step, _pick, self.env.runner,
                                         np.asarray(self._masks_np), actions_np, _dp)
            if self.turn_credit is not None:
                # B4': cloned before the step, like the search and mode-cf queues.
                self.turn_credit.record(self.env.runner, np.asarray(self._masks_np),
                                        np.asarray(learner_np, dtype=bool))
            if self.setup_mc_credit:
                self._setup_mc_record(obs_t, masks_t, actions_t, log_probs_t, v_win_t,
                                      np.asarray(learner_np, dtype=bool), _dp)
            if self.aux_targets:
                self._aux_record(obs_t, np.asarray(_dp))
            if self.aux_card_coef > 0.0:
                self._card_aux_record(obs_t, np.asarray(_dp))
            if self.aux_opp_legality > 0.0:
                self._opp_legal_record(obs_t, np.asarray(_dp))
            if self._opp_targets is not None:
                self._opp_targets.record(self.buffer.step, self.env.runner, np.asarray(_dp), actions_np)
            # A2 (--block-lambda same-side): each env's RNG state at this decision, read before the
            # step. A change by the next decision means a chance node came between them.
            _rngs_np: Optional[np.ndarray] = None
            if self._record_rngs:
                _rngs_np = np.array([self.env.runner.get_state(i).rng_state
                                     for i in range(self.num_envs)], dtype=np.uint64).view(np.int64)

            # P15-X4b. MUST happen before the step: `_queue_search_targets` reads the runner's current
            # state, and `buffer.add` below files the answer against `obs_t`, which is s_t. Taken
            # after the step the runner holds s_{t+1} (see the bootstrap note further down), so
            # every target would describe the position *after* the one it is stored with -- a
            # distribution over another state's actions, then masked against s_t's legal set, so
            # the mass lands wherever those indices happen to mean something here. It does not
            # fail loudly: it trains the policy toward noise with a real gradient behind it, which
            # collapsed two arms (entropy 1.03 -> 0.36, critic to chance) before it was found.
            self._queue_search_targets(self.buffer.step)

            if self.predeal_value_coef > 0.0 and not self._predeal_on:
                self.env.runner.set_capture_predeal(True)
                self._predeal_on = True
                print(f"[pre-deal] the critic on both sides at the turn-end park, coef "
                      f"{self.predeal_value_coef}", flush=True)
            # P43 V3: a CANONICAL_LEARNED run opening now takes its order from the logits of whoever decides it
            # (learner or pool member, as `logits` holds) before the step. Nothing happens without the bit.
            self.env.give_run_priorities(logits)
            # P48b: which envs play a whole game this step (a restart's game is not offered to the pool, and stays
            # out of the whole-game statistics), and their pre-step states, the candidates at a turn rollover.
            _whole = self.env.env_start_turn == 1
            _sp_now = self._selfplay_mask & _whole if self.restart_pool is not None else self._selfplay_mask
            if self.afterstate_value_coef > 0.0:
                if self.afterstate is None:
                    self.afterstate = AfterstateCapture(self.afterstate_frac, self.obs_features, self.buffer.obs_dim,
                                                        forced=bool(self.env._auto_advance),
                                                        seed=int(np.random.randint(1 << 30)),
                                                        roll_faces=self.afterstate_advantage,
                                                        every_decider=self.per_player_gae)
                self.afterstate.before(self.env.runner, np.asarray(learner_np, dtype=bool), np.asarray(_dp))
            if self.restart_pool is not None:
                self.restart_pool.steps = int(self.total_env_steps + self.buffer.step * self.num_envs)
                self.restart_pool.before_step(self.env.runner, _whole)
            if _copied is not None:
                # The runner's buffers are about to be rewritten: every copy out of them must have finished (`_copied`).
                _copied.synchronize()
                _copied = None
            if _hold is not None:
                next_obs_np, next_masks_np, rewards_np, self._dones_np, self._info = self.env.step(
                    actions_np, hold=_hold)
            else:
                next_obs_np, next_masks_np, rewards_np, self._dones_np, self._info = self.env.step(actions_np)
            if _fast:
                # The next step's observations and masks, copied while this step's bookkeeping runs (nothing on the fast
                # path writes the runner's buffers before the next env.step, which follows this step's read back).
                assert self._pins is not None
                _prefetch = (self._pins.tensor(next_obs_np).to(self.device, torch.float32, non_blocking=True),
                             self._pins.tensor(next_masks_np).to(self.device, non_blocking=True))
                # Recorded right after the prefetch, waited on immediately before the next env.step (see `_copied`).
                _copied = torch.cuda.Event()
                _copied.record()
            if self.restart_pool is not None:
                if self._restart_judge is None:
                    self._restart_judge = critic_judge(self.active_net, self.obs_features, self.device)
                self.restart_pool.after_step(self.env.runner, _whole, self._dones_np, self._restart_judge)
                for _e in self._info.get("completed_episodes", []):
                    if int(_e.get("start_turn", 1)) > 1:
                        _w = str(_e.get("winner", ""))
                        self.restart_pool.complete(int(_e["env_idx"]),
                                                   1.0 if _w == "US" else 0.0 if _w == "USSR" else 0.5)
            if self.afterstate is not None:
                _asr = self.afterstate.after(self.env.runner, self.buffer.step, np.asarray(self._dones_np) > 0.5,
                                             self.device)
                if _asr is not None:
                    if self._kept is not None:
                        self._tag_afterstates(_asr)
                    _face_fn = getattr(self.env.reward_calc, "terminal_face_values", None)
                    if _face_fn is not None and bool(getattr(self.env.reward_calc, "per_side", False)):
                        # P57: a die face that ends the game is worth what this step would pay that side (read now,
                        # before the next step moves the reward's per-game totals), not the bare result.
                        remap_terminal_faces(_asr, _face_fn)
                    if self.critic_prior:
                        # The game's prior on each moment, signed by its side, as the step's decision row has it.
                        _asr.prior_beta, _asr.prior_base = self._prior_rows_for(
                            np.full(len(_asr.envs), _asr.step, dtype=np.int64), np.asarray(_asr.envs, dtype=np.int64),
                            np.asarray(_asr.sides, dtype=np.int64))
                        self._as_prior_stats[0] += int(len(_asr.envs))
                        self._as_prior_stats[1] += int(np.count_nonzero(_asr.prior_beta))
                    if self.temp_pairs is not None:
                        self._pair_rows(_asr)
                    self._as_rows.append(_asr)
            # P64: whether this step drew any env's pair (a turn's explorer at its park, a new game), so the device copy
            # the next step reads is refreshed once, after both draws.
            _pairs_drawn = False
            if self._predeal_on:
                _pf, _pus, _pussr = self.env.runner.get_predeal()
                _pe = np.flatnonzero(np.asarray(_pf))
                if _pe.size:
                    _w = self.buffer.obs_dim
                    if _fast:
                        assert self._pd_gather is not None
                        _pd_us = self._pd_gather.copy(np.asarray(_pus), _pe, _w)
                        _pd_ussr = self._pd_gather.copy(np.asarray(_pussr), _pe, _w)
                    else:
                        _pd_us = torch.from_numpy(np.array(np.asarray(_pus)[_pe, :_w])).to(self.device)
                        _pd_ussr = torch.from_numpy(np.array(np.asarray(_pussr)[_pe, :_w])).to(self.device)
                    if self._kept is not None:
                        # P67: each side's view of the park reads that side's kept output (its own, possibly from an
                        # earlier turn: what it holds at that moment).
                        _ones = np.ones(_pe.size)
                        _applied = step_counts(np.asarray(self.env.runner.get_predeal_applied())[_pe], self.device)
                        _pd_us = tag(_pd_us, self._kept.plays_of(_pe, _ones), self._kept.age_of(_pe, _ones, _applied))
                        _pd_ussr = tag(_pd_ussr, self._kept.plays_of(_pe, -_ones),
                                       self._kept.age_of(_pe, -_ones, _applied))
                    _ended_at_park = np.asarray(self._dones_np)[_pe] > 0.5
                    if self.explore is not None:
                        # P64 3c: the park is the turn boundary -- after the turn's last action round, before the
                        # deal; every later decision is the next turn's (its headline, or the turn-end Eagle / Bear Has
                        # Landed discard just before it) -- so the next turn's explorer is drawn here, before the
                        # pre-deal rows take their inputs: they carry the turn about to start. A game that ended at its
                        # park (turn 10's final scoring) keeps its draw; its env's next game draws below.
                        _turn_on = _pe[~_ended_at_park]
                        if _turn_on.size:
                            self._draw_pairs(_turn_on)
                            _redraws += int(_turn_on.size)
                            _pairs_drawn = True
                        if self.explore_cut and _turn_on.size:
                            # P64 3c part 2: the cut's bootstrap -- both sides' views of the park, kept on the device and
                            # read after the rollout's last step by the rollout network, at nobody's inputs whatever the
                            # next turn's draw (a game that ended at its park is a done, not a cut: read with the step's
                            # other parks, its values are dropped).
                            self._cut_rows.append(PredealRows(self.buffer.step, _pe, _pd_us, _pd_ussr))
                            self._cut_keep.append(~_ended_at_park)
                    if self.temp_pairs is not None:
                        # P64: each side's view of the park with its value inputs in that env's game (one copy for both).
                        _pvin = self._pair_inputs(np.concatenate([_pe, _pe]),
                                                  np.concatenate([np.ones(_pe.size), -np.ones(_pe.size)]), self.device)
                        _pd_us = with_value_inputs(_pd_us, _pvin[:_pe.size])
                        _pd_ussr = with_value_inputs(_pd_ussr, _pvin[_pe.size:])
                    self._predeal_rows.append(PredealRows(self.buffer.step, _pe, _pd_us, _pd_ussr))

            if self._kept is not None:
                # After this step's afterstate and pre-deal rows took their plays: a finished game keeps nothing.
                self._kept.reset(np.flatnonzero(np.asarray(self._dones_np) > 0.5))
            if self._opp_kept is not None:
                self._opp_kept.player.reset(np.flatnonzero(np.asarray(self._dones_np) > 0.5))
            if self.learner_rule is not None:
                self.learner_rule.reset(np.flatnonzero(self._dones_np > 0.5))
            if self.temp_pairs is not None:
                # P64: a finished game is filed under its pair (after this step's afterstate and pre-deal rows took
                # theirs), and the env's next game draws its own. Under --explore-windows: the draw of the turn the game
                # ended in, and the next game's first turn.
                for _e in self._info.get("completed_episodes", []):
                    _pair_eps.append((int(self._env_pair[int(_e["env_idx"])]), _e))
                _ended_np = np.flatnonzero(self._dones_np > 0.5)
                if _ended_np.size:
                    self._draw_pairs(_ended_np)
                    _pairs_drawn = True
                if _pairs_drawn:
                    _env_pair_t = torch.from_numpy(self._env_pair).to(self.device)
            if self.setup_explore_frac > 0.0:
                self._ep_decisions += 1
                self._ep_decisions[self._dones_np > 0.5] = 0
            if self.setup_script_frac > 0.0:
                self._script_draw(np.flatnonzero(self._dones_np > 0.5))
            if self.seeder is not None:
                self.seeder.draw(np.flatnonzero(self._dones_np > 0.5), self.total_env_steps)
            if self.setup_random_frac > 0.0:
                _new = np.flatnonzero(self._dones_np > 0.5)
                if _new.size:
                    self._rs_game[_new] = self._rs_rng.random(_new.size) < self.setup_random_frac
                    self.setup_random_games += int(self._rs_game[_new].sum())
            if self.opening_seeder is not None:
                self.opening_seeder.draw(np.flatnonzero(self._dones_np > 0.5))
            if self.aux_opp_legality > 0.0:
                self._opp_legal_game_over(np.flatnonzero(self._dones_np > 0.5))
            if self._opp_targets is not None:
                self._opp_targets.game_over(np.flatnonzero(self._dones_np > 0.5))

            # V(s_{t+1}, p_t): the resulting state seen by the player who just moved, rather than
            # by whoever moves next. The default bootstrap negates the next step's value, which
            # assumes V(s, me) = -V(s, opponent) -- exact only under perfect information, and
            # measurably false here (mean |v_US + v_USSR| = 0.144 where it should be 0). The gap
            # lands hardest on the last decision before the side switches: a card played for its
            # event is then scored by the opponent's opinion of the result, formed without seeing
            # the deciding player's hand.
            #
            # `_info["acting_players"]` is captured before the step (ts_env.py:288), so it names
            # p_t, and the runner now holds s_{t+1}. Terminal steps are included and cost nothing:
            # the env has auto-reset by now, so the value is of an unrelated fresh game, and
            # `non_terminal` zeroes it in compute_gae.
            next_own_t = None
            if self.same_perspective_bootstrap:
                own_obs = self.env.observations_for(
                    np.asarray(self._info["acting_players"], dtype=np.int8))
                with torch.no_grad():
                    _l, own_v, _vp = self.active_net(
                        torch.from_numpy(own_obs).to(self.device, torch.float32), None)
                next_own_t = own_v.squeeze(-1)

            if self.update_learner_rows_only:
                if self._learner_seat_rows is None:
                    self._learner_seat_rows = np.zeros((self.buffer.buffer_size, self.num_envs), dtype=np.int8)
                _acting = np.asarray(self._info["acting_players"], dtype=np.int8)
                self._learner_seat_rows[self.buffer.step] = np.where(
                    self._selfplay_mask, 0, np.where(_learner_seat_np, _acting, -_acting))
            if self.value_selfplay_only or self.value_learner_only:
                if self._value_rows is None or tuple(self._value_rows.shape) != (self.buffer.buffer_size, self.num_envs):
                    self._value_rows = torch.ones((self.buffer.buffer_size, self.num_envs), dtype=torch.float32,
                                                  device=self.device)
                self._value_rows[self.buffer.step] = torch.from_numpy(
                    (learner_np if self.value_learner_only else self._selfplay_mask).astype(np.float32)).to(self.device)
            if _fast:
                # The step's host results in one staged copy (the same bytes; the casts as the plain path makes them).
                assert self._staged is not None
                _keys = [k for k in ("turns", "victory_points", "defcon_blunder") if k in self._info]
                _st = self._staged.copy([np.asarray(rewards_np), np.asarray(self._dones_np),
                                         np.asarray(self._info["acting_players"])]
                                        + [np.asarray(self._info[k]) for k in _keys])
                _sd = dict(zip(_keys, _st[3:]))
                _rewards_in: Any = _st[0]
                _dones_t = _st[1].float()
                _players_t = _st[2]
                _turns_t = _sd.get("turns")
                _vps_t = _sd["victory_points"].float() if "victory_points" in _sd else None
                _defcon_t = _sd.get("defcon_blunder")
            else:
                _rewards_in = rewards_np
                _dones_t = torch.from_numpy(self._dones_np).float().to(self.device)
                _players_t = torch.from_numpy(self._info["acting_players"]).to(self.device)
                _turns_t = torch.from_numpy(self._info["turns"]).to(self.device) if "turns" in self._info else None
                _vps_t = (torch.from_numpy(self._info["victory_points"]).float().to(self.device)
                          if "victory_points" in self._info else None)
                _defcon_t = (torch.from_numpy(self._info["defcon_blunder"]).to(self.device)
                             if "defcon_blunder" in self._info else None)
            self.buffer.add(
                obs=obs_t,
                masks=masks_t,
                actions=actions_t,
                log_probs=log_probs_t,
                rewards=_rewards_in,
                dones=_dones_t,
                values_win=v_win_t,
                values_vp=v_vp_t,
                players=_players_t,
                learner=learner_t.float(),
                turns=_turns_t,
                vps=_vps_t,
                defcon_blunder=_defcon_t,
                next_values_own=next_own_t,
                rngs=_rngs_np,
                held=(torch.from_numpy(_hold).to(self.device) if _hold is not None else None),
                side_rewards=self._info.get("side_rewards"),
            )

            # v_win is from the *acting* player's perspective; multiplying by the acting
            # player (US = +1, USSR = -1) puts every sample on one fixed perspective, so the
            # sign does not flip with whoever happens to be moving. `turns` is the pre-step
            # acting turn, which is the state v_win was computed on.
            acting = np.asarray(self._info["acting_players"])
            # Self-play environments only. A mixed environment's outcome is the learner against
            # a frozen snapshot, which says nothing about how balanced the learner is against
            # itself -- and the base rate, which AUC and Brier skill are measured against, would
            # be the pool's difficulty rather than the policy's own. Keeping this to self-play
            # is what makes the numbers comparable with runs that have no pool at all.
            self.critic_tracker.observe(
                (_v_win_np if _fast else v_win_t.detach().cpu().numpy()) * acting,
                np.asarray(self._info["turns"]),
                _sp_now,
            )
            # Per finished env, the learner's seat in the game that just ended (0: a self-play game), read BEFORE the
            # pool and the searched opponent redraw it for the next game below.
            _ended_seat: Dict[int, int] = {}
            # And the pool member that played it as a whole game (--opponent-per-game), for vs_opp_m<id>_*.
            _ended_member: Dict[int, int] = {}
            for _i, _reason in enumerate(self._info.get("ending_reasons", [])):
                if not _reason:
                    continue
                _ended_seat[_i] = self._learner_seat_of(_i)
                if self.opponent_pool is not None and bool(self.opponent_pool.is_mixed[_i]):
                    _ended_member[_i] = int(self.opponent_pool.env_member[_i])
                if _sp_now[_i]:
                    _vp = float(self._info["victory_points"][_i])
                    self.critic_tracker.resolve(_i, None if _vp == 0 else _vp > 0)
                    if self.critic_prior and self.opponent_pool is not None:
                        self.opponent_pool.prior_selfplay(_vp)
                    sp_games += 1.0
                    sp_us_wins += 1.0 if _vp > 0 else (0.5 if _vp == 0 else 0.0)
                else:
                    # Clear the pending samples without recording an outcome, or they would be
                    # attached to whatever the next episode in this slot produces.
                    self.critic_tracker.reset_env(_i)
                if self.searched_opp is not None:
                    self.searched_opp.on_episode_end(_i, float(self._info["victory_points"][_i]))
                if self.opponent_pool is not None:
                    # The outcome goes with it: the pool keys its per-opponent win rates off
                    # this, and without them there is no in-run signal for whether pooling works
                    # and no basis for a PFSP draw.
                    self.opponent_pool.on_episode_end(
                        _i, victory_points=float(self._info["victory_points"][_i]))
                    if self.opponent_pool.seat_balance:
                        # Balancing may have turned this env mixed or back to self-play for its
                        # next episode; the self-play mask must follow, or the next game's result
                        # is filed under the wrong kind.
                        self._selfplay_mask[_i] = not bool(self.opponent_pool.is_mixed[_i])
                    # The learner's side was just redrawn, so this env's views may have swapped.
                    self._apply_view_env(_i)

            if self.setup_mc_credit and self._info.get("completed_episodes"):
                self._setup_mc_resolve(self._info["completed_episodes"])
            if self.aux_targets and self._info.get("completed_episodes"):
                self._aux_resolve(self._info["completed_episodes"])
            if "completed_episodes" in self._info and self._info["completed_episodes"]:
                # Win rate, ending mix and game length describe how the policy plays. Games
                # against a frozen pool opponent are a different question and would make a
                # pooled run incomparable with an unpooled one, so only self-play episodes are
                # summarised. (The blunder and position probes already run their own separate
                # self-play games, so they need no filtering.)
                #
                # The game's kind is the one captured as it ended: under seat balance the pool has already redrawn the
                # env for its next game (and `_selfplay_mask` with it), which filed a game under the wrong kind.
                for e in self._info["completed_episodes"]:
                    _env = int(e.get("env_idx", 0))
                    _seat = _ended_seat.get(_env)
                    if _seat is None:
                        _seat = 0 if self._selfplay_mask[_env] else self._learner_seat_of(_env)
                    if _seat == 0:
                        completed_episodes.append(e)
                    else:
                        _m = _ended_member.get(_env, -1)
                        opponent_episodes.append({**e, "learner_seat": int(_seat),
                                                  **({"opponent_member": _m} if _m >= 0 else {})})

            self._obs_np = next_obs_np
            self._masks_np = next_masks_np

        if _copied is not None:
            # The last prefetch, before anything after the rollout (the next rollout's first step, a snapshot's
            # evaluation, a reset) can touch the runner's buffers.
            _copied.synchronize()
            _copied = None
        self._flush_search_targets()
        if self.explore_cut:
            self._cut_win, self._cut_vp = self._read_cut_values(self._cut_rows, self._cut_keep)
            self._cut_rows, self._cut_keep = [], []
        if self.mode_cf is not None:
            self._flush_mode_cf()
        if self.turn_credit is not None:
            _was = self.active_net.training
            self.active_net.eval()
            self.turn_credit.flush(self.active_net, self.device)
            self.active_net.train(_was)

        if self.gain_learned:
            self._apply_gain_to_buffer()

        # Evaluate last state for GAE bootstrapping
        if _prefetch is not None:
            last_obs_t, last_masks_t = _prefetch      # the last step's prefetch: the same bytes
        else:
            last_obs_t = torch.from_numpy(self._obs_np).float().to(self.device)
            last_masks_t = torch.from_numpy(self._masks_np).to(self.device)
        _last_in = last_obs_t
        if self.temp_pairs is not None:
            # P64: the side to move at the end, with its value inputs in its env's current game.
            _last_in = with_value_inputs(last_obs_t, self._pair_inputs(
                np.arange(self.num_envs), np.asarray(self.env.runner.get_decision_players()), self.device))
        if self._kept is not None:
            # P67: the play table, and the last observation's value with its decider's kept output -- level 1 run there
            # if it is a point (not filed: the next rollout files it).
            self._play_obs, self._play_kept = self._kept.table()
            _lp = torch.from_numpy(np.asarray(self.env.runner.get_decision_players(), dtype=np.int64)).to(self.device)
            _last_in, _, _ = self._kept.advance(cast(LadderNet, self.active_net), last_obs_t, last_masks_t, _lp,
                                                applied_steps(self.env.runner, self.device), commit=False)
        with torch.no_grad():
            _, last_v_win, last_v_vp = self.active_net(_last_in, last_masks_t)

        _last_info = self.env._get_batch_info()
        last_players = torch.from_numpy(_last_info["decision_players"]).to(self.device)
        if self.critic_prior:
            last_v_win = prior_apply(last_v_win.squeeze(-1), self._prior_shift_rollout(
                last_obs_t, last_v_win.squeeze(-1), _last_info["decision_players"], _last_info["turns"],
                None)).unsqueeze(-1)
        _node = None
        # 2026-11-28: under the critic prior every moment of a game against a member is read with its game's prior
        # (each outcome of a roll before the average, a finished one counting its result), so the nodes, the rolls'
        # averages and the last-moment bootstraps below are the same critic as the decision rows' stored values.
        _node_prior = self._shift_node_values if self.critic_prior else None
        if self.critic_prior and self.per_player_gae and not self.afterstate_advantage:
            read_all_node_values(self._as_rows, self._rollout_value_fn(_value_only), prior_fn=_node_prior)
        if self.afterstate_advantage:
            # P56: the rows' values and the rolls' averages from the rollout-time network, read in a few large batches.
            read_all_node_values(self._as_rows, self._rollout_value_fn(_value_only), prior_fn=_node_prior)
            # On the host: the per-player pass that takes them runs there.
            _u, _post, _ex, _nt = node_tensors(self._as_rows, self.buffer.buffer_size, self.num_envs,
                                               torch.device("cpu"))
            # A game against a pool member keeps the plain chain's weight at the node.
            _lam = torch.from_numpy(np.where(self._selfplay_mask, self.afterstate_lambda_opp, 1.0).astype(np.float32))
            _node = (_u, _post, _lam, _ex, _nt)
        _last_side = None
        _last_side_vp: Optional[np.ndarray] = None
        if self.per_player_gae:
            # Audit T-4(2): the side not to move at the end bootstraps from its own last captured moment (only those rows
            # are read when --afterstate-advantage has not read them all).
            _pl_np = self.buffer.players[:self.buffer.buffer_size].cpu().numpy()
            _ls = last_moment_values(self._as_rows, _pl_np, self.num_envs, self._rollout_value_fn(_value_only))
            # Fix verification V-5: never the negated value of the side to move instead (a walk cut at MAX_WALK).
            _pp_cuts = self.buffer.per_player_cuts(self.slice_turn_boundaries)
            if self._cut_win is not None:
                # --explore-cut: a side whose chain is cut after its last decision needs no bootstrap past the buffer.
                _pp_cuts = _pp_cuts | np.isfinite(self._cut_win[0])
            _miss = missing_last_moments(_ls, _pl_np, _pp_cuts, np.asarray(_last_info["decision_players"]))
            if _miss.any():
                _q, _e = np.nonzero(_miss)
                raise RuntimeError(
                    f"--per-player-gae: {int(_miss.sum())} side(s) not to move at the rollout's end have no captured "
                    f"afterstate moment of their last decision (first: env {int(_e[0])}, "
                    f"{'US' if int(_q[0]) == 0 else 'USSR'}; walks cut since the last report: "
                    f"{0 if self.afterstate is None else self.afterstate.mismatched}); refusing the negated "
                    "bootstrap of the side to move")
            _last_side = torch.from_numpy(_ls)
            # 2026-11-24: the VP head's return too -- each side's own v_vp at its own last moment, through its own
            # network; never the negated v_vp of the side to move (RolloutBuffer._vp_returns_per_player).
            _last_side_vp = last_moment_vp_values(self._as_rows, _pl_np, self.num_envs, self._rollout_value_fn(_vp_only))
            _miss_vp = missing_last_moments(_last_side_vp, _pl_np, _pp_cuts,
                                            np.asarray(_last_info["decision_players"]))
            if _miss_vp.any():
                _q, _e = np.nonzero(_miss_vp)
                raise RuntimeError(
                    f"--per-player-gae: {int(_miss_vp.sum())} side(s) not to move at the rollout's end have no VP "
                    f"estimate of their own at the last moment of their last decision (first: env {int(_e[0])}, "
                    f"{'US' if int(_q[0]) == 0 else 'USSR'}); refusing the negated VP bootstrap of the side to move")
        # P64 3c --policy-temp1-only: the advantages' statistics over the rows the policy terms read (each side's
        # temperature-1 rows); every row is still normalised, with them.
        self._row_t1 = None
        if self.policy_temp1_only:
            assert self._row_temp is not None
            self._row_t1 = self._row_temp == 1.0
        self.buffer.adv_stat_rows = self._row_t1
        self.buffer.compute_gae(
            last_v_win=last_v_win.squeeze(-1),
            last_v_vp=last_v_vp.squeeze(-1),
            last_players=last_players,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            slice_turn_boundaries=self.slice_turn_boundaries,
            same_perspective_bootstrap=self.same_perspective_bootstrap,
            per_player_gae=self.per_player_gae,
            afterstate_node=_node,
            last_side_values=_last_side,
            last_side_vp=_last_side_vp,
            cut_boot_win=self._cut_win if self.explore_cut else None,
            cut_boot_vp=self._cut_vp if self.explore_cut else None,
        )
        if self.search_value_beta > 0.0:
            self._mix_search_values()

        # Freeze the entropy probe pool from the first rollout only.
        if not self.entropy_probe.is_filled:
            _probe_obs = self.buffer.obs.reshape(-1, self.buffer.obs_dim)
            if self._kept is not None:
                # P67: self-contained rows (each with its play's level-1 observation), read through TwoLevelRows.
                assert self._row_plays is not None and self._row_age is not None and self._play_obs is not None
                _probe_obs = self_contained(_probe_obs, self._row_plays.reshape(-1),
                                            self._row_age.reshape(-1, AGE_WIDTH), self._play_obs)
            self.entropy_probe.fill_from(
                _probe_obs,
                self.buffer.masks.reshape(-1, self.buffer.action_dim),
            )

        if self.opponent_pool is not None and self.opponent_pool.seat_balance:
            self.opponent_pool.observe_selfplay(sp_us_wins, sp_games)
        if self.wolf_seat_weight and sp_games > 0:
            _alpha = min(1.0, sp_games / self.wolf_ema_games)
            self.wolf_sp_ussr = ((1.0 - _alpha) * self.wolf_sp_ussr
                                 + _alpha * (1.0 - sp_us_wins / sp_games))

        steps_collected = self.buffer_size * self.num_envs
        self.total_env_steps += steps_collected
        self.steps_since_ref_update += steps_collected
        rollout_time = time.time() - t0

        metrics: Dict[str, Any] = {
            "steps": steps_collected,
            "rollout_time": rollout_time,
            "fps": steps_collected / max(rollout_time, 1e-6),
            "completed_episodes": completed_episodes,
        }
        if self.has_opponent:
            metrics["opponent_episodes"] = opponent_episodes
        # With an opponent, every advantage and critic diagnostic is over the learner's own rows: the opponent's rows
        # carry another network's moves, judged by the learner's critic, and say nothing about either.
        self.buffer.diag_learner_only = self.update_learner_rows_only or self.has_opponent
        metrics.update(self.buffer.diagnostics())
        if self.wolf_seat_weight:
            _w_us, _w_ussr = wolf_seat_weights(self.wolf_sp_ussr, self.wolf_power,
                                               self.wolf_dead_zone, self.wolf_dead_zone_mode)
            metrics["wolf_sp_ussr"] = self.wolf_sp_ussr
            metrics["wolf_w_us"] = _w_us
            metrics["wolf_w_ussr"] = _w_ussr
        for _code, _tag in ((1, "us"), (-1, "ussr")):
            _n = float(seat_entropy_n[_code].item())
            if _n > 0:
                metrics[f"entropy_{_tag}"] = float(seat_entropy_sum[_code].item()) / _n
                if self.temp_pairs is not None:
                    # P64: the entropy of the distribution the seat's moves were drawn from (its game's temperature).
                    metrics[f"entropy_tempered_{_tag}"] = float(seat_ent_t_sum[_code].item()) / _n
        if self.temp_pairs is not None and _pair_ent is not None:
            # P64, per pair: the games finished (each seat's win rate, the endings) and the learner rows' entropy at 1
            # and at the row's temperature (tpair/<us>-<ussr>/...).
            metrics.update(episode_pair_stats(self.temp_pairs, _pair_eps))
            _pe_h = _pair_ent.cpu().tolist()
            for _k in range(len(self.temp_pairs)):
                if _pe_h[2][_k] > 0:
                    _pre = f"tpair/{self.temp_pairs.label(_k)}/"
                    metrics[_pre + "entropy"] = _pe_h[0][_k] / _pe_h[2][_k]
                    metrics[_pre + "entropy_tempered"] = _pe_h[1][_k] / _pe_h[2][_k]
                    metrics[_pre + "rows"] = _pe_h[2][_k]
            if self.explore is not None:
                # P64 3c: the learner's headline card choices (at 1 under "t1") and the turns drawn at a park.
                metrics["explore_headline_rows"] = float(_hl_rows.item())
                metrics["explore_redraws"] = float(_redraws)
            if self.explore_cut and self._cut_win is not None:
                metrics.update(self._cut_stats())
        if self.entropy_ceiling > 0.0:
            self._update_entropy_ceiling(metrics)
            metrics["ent_coef_us"] = self.ent_coef_seat[1]
            metrics["ent_coef_ussr"] = self.ent_coef_seat[-1]
        _pmn = float(pm_n.item())
        if _pmn > 0:
            metrics["play_mode_event_frac"] = float(pm_event.item()) / _pmn
        _sn = float(setup_entropy_n.item())
        if _sn > 0:
            metrics["entropy_setup"] = float(setup_entropy_sum.item()) / _sn
            if self.setup_entropy_floor > 0.0:
                self._update_setup_entropy(metrics["entropy_setup"])
        if self.setup_entropy_floor > 0.0:
            metrics["setup_ent_coef"] = self.setup_ent_coef
        metrics.update(self.critic_tracker.metrics())
        # Pool size and span, so a pool that silently stops growing is visible as a flat line
        # rather than being invisible. Without this the mechanism cannot be verified from a run.
        if self.opponent_pool is not None:
            metrics.update(self.opponent_pool.stats())
        if self.searched_opp is not None:
            metrics.update(self.searched_opp.stats())
        if self.restart_pool is not None:
            metrics.update(self.restart_pool.metrics())
        if self.afterstate is not None:
            metrics.update(self.afterstate.metrics())
        if isinstance(self.env.reward_calc, (RegionTargetedReward, TakeTargetedReward)):
            metrics.update(self.env.reward_calc.metrics())
        if self.buffer.side_rewards is not None:
            # P57: what each side was paid this rollout, and on how many steps -- a seat-locked per-side reward pays
            # the learner's seat alone, so the other side's two read 0.
            for _q, _tag in ((0, "us"), (1, "ussr")):
                _sr = self.buffer.side_rewards[_q]
                metrics[f"side_rewards/{_tag}_sum"] = float(_sr.sum())
                metrics[f"side_rewards/{_tag}_steps_paid"] = float(np.count_nonzero(_sr))
        if self.setup_random_frac > 0.0:
            metrics["setup_random_forced"] = float(self.setup_random_forced)
            metrics["setup_random_games"] = float(self.setup_random_games)
            self.setup_random_forced = self.setup_random_games = 0
        # How much of the searcher's answer the real mask rejected. A determinized search can
        # legitimately propose an action that is illegal in the true state, so a small nonzero
        # rate is expected and healthy; it going to zero would mean the filter is not reaching
        # the targets, and it being large would mean the determinization has drifted far from
        # the real position.
        if self._searcher is not None:
            if self.search_value_beta > 0.0:
                metrics["search_value_rows"] = float(getattr(self, "search_value_rows", 0))
                metrics["search_value_vs_return"] = float(getattr(self, "search_value_vs_return", 0.0))
                metrics["search_value_vs_critic"] = float(getattr(self, "search_value_vs_critic", 0.0))
                metrics["search_value_bias"] = float(getattr(self, "search_value_bias", 0.0))
                metrics["search_value_bias_us"] = float(getattr(self, "search_value_bias_us", 0.0))
                metrics["search_value_bias_ussr"] = float(getattr(self, "search_value_bias_ussr", 0.0))
            metrics["search_dropped_visit_frac"] = float(
                getattr(self, "search_dropped_visit_frac", 0.0))
            metrics["search_dropped_row_frac"] = float(
                getattr(self, "search_dropped_row_frac", 0.0))
        if self._gain_stats:
            for name, vals in self._gain_stats.items():
                metrics[f"prior_gain_{name}"] = float(np.mean(vals))
            self._gain_stats = {}
        if self.critic_prior and self._shift_stats[0]:
            seen, shifted, total = self._shift_stats
            metrics["prior_shift_rows_frac"] = shifted / seen
            metrics["prior_shift_abs_mean"] = total / shifted if shifted else 0.0
            self._shift_stats = [0, 0, 0.0]
        if self.critic_prior and self._as_prior_stats[0]:
            # The afterstate moments that carry their game's prior (2026-11-28), beside the decision rows' share.
            metrics["prior_afterstate_rows_frac"] = self._as_prior_stats[1] / self._as_prior_stats[0]
            self._as_prior_stats = [0, 0]
        return metrics

    def train_step(self) -> Dict[str, float]:
        raise NotImplementedError("Subclasses must implement train_step")

    def _build_predeal_targets(self) -> None:
        raise NotImplementedError("Subclasses that train the pre-deal critic implement _build_predeal_targets")

    def _flush_mode_cf(self) -> None:
        """P31 1c: price the queued decisions' options and file them against their buffer rows."""
        assert self.mode_cf is not None
        n_rows = self.buffer_size * self.num_envs
        if self._cf_adv is None:
            self._cf_adv = torch.zeros((n_rows, ActionEncoder.FLAT_ACTION_SIZE), dtype=torch.float16,
                                       device=self.device)
            self._cf_has = torch.zeros(n_rows, dtype=torch.bool, device=self.device)
        assert self._cf_has is not None
        self._cf_adv.zero_()
        self._cf_has.zero_()
        t0 = time.perf_counter()
        plies0 = self.mode_cf.plies_played
        was_training = self.active_net.training
        self.active_net.eval()
        results = self.mode_cf.flush(self.active_net, self.device)
        self.active_net.train(was_training)
        spread, worse, n_opt = 0.0, 0, 0
        for q, qv in results:
            taken = np.flatnonzero(q.options == q.taken)
            if taken.size != 1:
                raise RuntimeError(f"the taken action {q.taken} is not among the decision's options")
            adv = qv - qv[taken[0]]
            idx = q.step * self.num_envs + q.env
            self._cf_adv[idx, torch.from_numpy(q.options).to(self.device)] = torch.from_numpy(
                adv).to(self.device, torch.float16)
            self._cf_has[idx] = True
            spread += float(qv.max() - qv.min())
            worse += int(adv.max() > 0)
            n_opt += int(q.options.size)
        n = len(results)
        self._cf_stats = {"mode_cf_n": float(n), "mode_cf_options": n_opt / max(n, 1),
                          "mode_cf_spread": spread / max(n, 1),
                          "mode_cf_taken_beaten_frac": worse / max(n, 1),
                          "mode_cf_plies": float(self.mode_cf.plies_played - plies0),
                          "mode_cf_seconds": time.perf_counter() - t0}

    def _current_floor_eps(self) -> float:
        """P31 1a: the floor's eps at the current step count."""
        return floor_eps(self.play_mode_floor, int(self.total_env_steps), self.floor_from,
                         self.floor_anneal_from, self.floor_anneal_steps)

    def _script_draw(self, envs: np.ndarray) -> None:
        """--setup-script-frac: decide afresh, for each of `envs` (at a game start), whether its
        setup is scripted and by which opening."""
        envs = np.asarray(envs, dtype=np.int64)
        if envs.size == 0:
            return
        pick = self._script_rng.random(envs.size) < self.setup_script_frac
        which = self._script_rng.integers(0, len(self._script_scripts), envs.size)
        self._script_open[envs] = np.where(pick, which, -1)
        self._script_cursor[1][envs] = 0
        self._script_cursor[-1][envs] = 0
        self._script_games += (int(pick.sum()), int((~pick).sum()))

    def _apply_setup_script(self, actions_t: torch.Tensor, masks_t: torch.Tensor, dp: np.ndarray) -> None:
        """--setup-script-frac: overwrite the setup placements of scripted games, for whichever agent
        is moving (a pool opponent's placements are scripted too; only the learner's are trained).
        Setup rows are recognised from the observation's phase slot (exactly 0 in SETUP)."""
        setup = np.asarray(self._obs_np)[:, setup_phase_slot()] < (0.5 / 6.0)
        rows = np.flatnonzero(setup & (self._script_open >= 0) & (dp != 0))
        if rows.size == 0:
            return
        masks_np = masks_t.detach().cpu().numpy()
        for r in rows:
            side = int(dp[r])
            script = self._script_scripts[int(self._script_open[r])][side]
            k = int(self._script_cursor[side][r])
            if k >= len(script):
                raise RuntimeError(f"env {r}: side {side} has no scripted placement {k}")
            idx = script[k]
            if not masks_np[r][idx]:
                raise RuntimeError(f"env {r}: scripted setup placement {k} (flat action {idx}) is "
                                   f"illegal here -- refusing a partly scripted opening")
            actions_t[r] = idx
            self._script_cursor[side][r] = k + 1

    def _force_setup_exploration(self, actions_t: torch.Tensor, masks_t: torch.Tensor) -> None:
        """Replace the chosen opening with a uniform legal one, in the designated envs.

        Only while an env is still in `Phase.SETUP`, which is checked against the engine rather
        than guessed from the decision type: a `POINT_NODE` at turn 1 is also what an ordinary
        placement looks like, and overriding those would be a different experiment.

        The phase check reads the runner's state, so it is bounded to the opening window of each
        episode -- setup is about 15 decisions of roughly 440 -- rather than run every step.
        """

        cand = np.flatnonzero(self._setup_explore_env & (self._ep_decisions < 30))
        if cand.size == 0:
            return
        masks_np = masks_t.detach().cpu().numpy()
        forced = 0
        for i in cand:
            idx = int(i)
            # --setup-explore-frac was asked for: a runner that cannot report an env's state cannot
            # run it, and skipping would silently train without the experiment.
            st = self.env.runner.get_state(idx)
            if st.current_phase != ts.Phase.SETUP:
                continue
            legal = np.flatnonzero(masks_np[idx])
            if legal.size <= 1:
                continue
            actions_t[idx] = int(self._setup_rng.choice(legal))
            forced += 1
        self.setup_forced_actions = getattr(self, "setup_forced_actions", 0) + forced

    def _random_setup_apply(self, actions_t: torch.Tensor, masks_np: np.ndarray, learner_np: np.ndarray) -> np.ndarray:
        """P49b arm S: in this step's drawn games, the learner's setup placement replaced by a uniform legal one.
        Returns the rows forced (the caller marks them environment). Only SETUP-phase decisions of the learner."""
        forced = np.zeros(self.num_envs, dtype=bool)
        for i in np.flatnonzero(self._rs_game & learner_np):
            idx = int(i)
            if self.env.runner.get_state(idx).current_phase != ts.Phase.SETUP:
                continue
            legal = np.flatnonzero(masks_np[idx])
            if legal.size <= 1:
                continue
            actions_t[idx] = int(self._rs_rng.choice(legal))
            forced[idx] = True
        self.setup_random_forced += int(forced.sum())
        return forced

    def _mix_search_values(self) -> None:
        """P32 T2: blend the search value into v_win's target at the searched decisions, after
        GAE so the advantages -- and the policy loss -- are the control's. Logs how far the search
        value sits from the lambda-return it partly replaces, and from the critic's own estimate."""
        sel = self.buffer.has_search_v > 0.5
        n = int(sel.sum())
        self.search_value_rows = n
        if n == 0:
            return
        sv, ret = self.buffer.search_v[sel], self.buffer.returns_win[sel]
        self.search_value_vs_return = float((sv - ret).abs().mean())
        # Signed: a frozen teacher's search value is its value under its own improved policy, which
        # can sit uniformly above the student's return -- an optimism only the searched rows carry.
        self.search_value_bias = float((sv - ret).mean())
        # Per seat: the US critic is the suspect one (search on R32 scores 47% as US against its
        # own greedy policy), so an optimism would show there first.
        seat = self.buffer.players[sel]
        for name, side in (("us", 1), ("ussr", -1)):
            m = seat == side
            setattr(self, f"search_value_bias_{name}", float((sv - ret)[m].mean()) if bool(m.any()) else 0.0)
        self.search_value_vs_critic = float((sv - self.buffer.values_win[sel]).abs().mean())
        b = self.search_value_beta
        self.buffer.returns_win[sel] = (1.0 - b) * ret + b * sv

    def _queue_search_targets(self, step: int) -> None:
        """Note the decisions this configuration searches at buffer row `step`, for
        `_flush_search_targets` to answer when the rollout ends.

        P15-X4b. **Reads the runner's current state, so it must be called while that state is
        still the one the target will be stored against** -- before `env.step`, not after. Taken
        after the step the runner holds s_{t+1}, so every target would describe the position after
        the one it is filed with; that collapsed two arms (entropy 1.03 -> 0.36, critic to chance)
        before it was found.

        Deferring the search is exact. Search only *answers* -- the actions played were already
        sampled from the raw policy, so the state distribution is the baseline's -- and the weights
        do not change during a rollout, so a position searched at the end gets the answer it would
        have got at its step. What changes is the batch: searching each step's ~25 positions on its
        own ran the network at batch ~25 and featurised every leaf from Python, 8x off the
        unsearched throughput (research/log/search_performance_profile.md). The searcher's random
        draws come in a different order, so a run is not bit-identical to the per-step version.
        """
        if self._searcher is None:
            return

        for i in range(self.num_envs):
            st = self.env.runner.get_state(i)
            if not ts.Engine.is_terminal(st) and self._searcher.should_search(st):
                self._search_queue.append((step, i, st.clone()))
        if self._search_pool is not None:
            self._search_pool.feed(self._search_queue)

    def _flush_search_targets(self) -> None:
        """Search every queued decision in one batch and write the visit distributions into the
        buffer rows they were queued against.

        A target is dropped when the searcher returns nothing, and normalised over the visits it
        did return **that are legal in the real state**. The search is DETERMINIZED, and in this
        game the legal SET itself can depend on hidden information (`batched_mcts.py`), so visits
        on actions legal only under the sampled world are removed here, as the acting agent's
        path does. Before that filter existed `search_ce` exceeded 1e5 in a third of iterations:
        the mask fill is -1e9, so a stray visit's mass cost 1e9 per unit.
        """
        if self._searcher is None:
            return

        queue, self._search_queue = self._search_queue, []
        # Every row is rewritten each rollout: a row left alone would keep last rollout's target.
        self.buffer.search_pi.zero_()
        self.buffer.has_search.zero_()
        self.buffer.has_search_v.zero_()
        if not queue:
            return
        was_training = self.active_net.training
        self.active_net.eval()
        try:
            res: List[Tuple[List[int], Any]] = []
            root_values: List[float] = []
            sat_n = 0.0
            if self._search_pool is not None:
                self._search_pool.feed(queue, final=True)
                got = self._search_pool.collect()
                res = [got.get(j, ([], np.zeros(0))) for j in range(len(queue))]
            for s0 in range(0, len(queue) if self._search_pool is None else 0, SEARCH_CHUNK):
                chunk = [st for _t, _i, st in queue[s0:s0 + SEARCH_CHUNK]]
                if self.search_gumbel_k > 0 or self.search_rollout_horizon > 0 or self.search_teacher_policy:
                    res.extend(self._searcher.improved_policies(chunk))
                    # The Gumbel root keeps its values on its root; ContinuationValues (R49) on itself.
                    root = getattr(self._searcher, "_gumbel", self._searcher)
                    sat_n += float(getattr(root, "last_saturated_frac", 0.0)) * len(chunk)
                    root_values.extend(float(x) for x in getattr(root, "last_values", []))
                else:
                    res.extend(self._searcher.run(chunk))
            self.search_saturated_frac = sat_n / max(1, len(queue))
        finally:
            self.active_net.train(was_training)

        width = int(self.buffer.search_pi.shape[-1])
        t_idx: List[int] = []
        e_idx: List[int] = []
        a_idx: List[int] = []
        vals: List[float] = []
        flag_t: List[int] = []
        flag_e: List[int] = []
        dropped_visits = 0.0
        total_visits = 0.0
        dropped_rows = 0
        for (t, i, st), (acts, visits) in zip(queue, res):
            if not acts:
                continue
            v = np.asarray(visits, dtype=np.float32)
            total_visits += float(v.sum())
            # The real state's mask is the only authority on what may be played.
            legal_mask = np.asarray(ActionEncoder.get_legal_mask(st))
            probs, dropped = filter_search_visits(acts, v, legal_mask, width)
            if dropped > 0.0:
                dropped_visits += dropped
                dropped_rows += 1
            if probs is None:
                # Every visit was illegal here: no usable target rather than a guessed one.
                continue
            for a, p in probs:
                t_idx.append(t)
                e_idx.append(i)
                a_idx.append(int(a))
                vals.append(float(p))
            flag_t.append(t)
            flag_e.append(i)
        if self.search_value_beta > 0.0 and len(root_values) == len(queue):
            sv = [(t, i, x) for (t, i, _st), x in zip(queue, root_values) if np.isfinite(x)]
            if sv:
                dev = self.buffer.search_v.device
                ti = torch.tensor([a for a, _b, _c in sv], device=dev)
                ei = torch.tensor([b for _a, b, _c in sv], device=dev)
                self.buffer.search_v[ti, ei] = torch.tensor([c for _a, _b, c in sv],
                                                            dtype=self.buffer.search_v.dtype, device=dev)
                self.buffer.has_search_v[ti, ei] = 1.0
        if vals:
            dev = self.buffer.search_pi.device
            self.buffer.search_pi[torch.tensor(t_idx, device=dev), torch.tensor(e_idx, device=dev),
                                  torch.tensor(a_idx, device=dev)] = torch.tensor(
                                      vals, dtype=self.buffer.search_pi.dtype, device=dev)
            self.buffer.has_search[torch.tensor(flag_t, device=dev),
                                   torch.tensor(flag_e, device=dev)] = 1.0
        # The share of the searcher's visits the real mask rejected. (Before 2026-10-04 this was
        # dropped visits per searched row -- up to the simulation count -- despite its name.)
        self.search_dropped_visit_frac = dropped_visits / max(1.0, total_visits)
        self.search_dropped_row_frac = dropped_rows / max(1, len(queue))
        self.search_targets_produced = getattr(self, "search_targets_produced", 0) + len(flag_t)

    def _overlap_state(self) -> OverlapState:
        """--overlap-rollout's state, made at the first overlapped iteration (after a resume has loaded the weights);
        the allow-list is checked again every iteration."""
        self._check_overlap()
        if self._overlap is None:
            self._overlap = OverlapState(self.active_net, self.device)
        return self._overlap

    def _overlap_collect(self, ov: OverlapState) -> Tuple[Dict[str, Any], int]:
        """One rollout by the actor, into the trainer's own buffer, on the rollout's stream and generator: (its
        metrics, its env steps). Its steps are not counted yet -- they are when the update takes the rollout
        (`_overlap_iteration`), so every step counter means steps trained on, as in a serial run."""
        n0, r0 = self.total_env_steps, self.steps_since_ref_update
        with ov.scope(active_net=ov.actor), ov.on_rollout_stream():
            metrics = self.collect_rollouts()
        steps = int(self.total_env_steps - n0)
        self.total_env_steps, self.steps_since_ref_update = n0, r0
        return metrics, steps

    def _overlap_take(self, ov: OverlapState, metrics: Dict[str, Any], steps: int) -> Handoff:
        """The rollout just collected, handed to its update: the buffer copied (the next rollout refills it) and the
        afterstate / pre-deal rows moved out of the trainer (the next rollout files its own)."""
        ov.after_rollout()
        as_rows, self._as_rows = self._as_rows, []
        pd_rows, self._predeal_rows = self._predeal_rows, []
        keep: List[torch.Tensor] = []
        tensors_in(as_rows, keep)
        tensors_in(pd_rows, keep)
        return Handoff(buffer=snapshot_buffer(self.buffer), as_rows=as_rows, predeal_rows=pd_rows, steps=steps,
                       metrics=metrics, version=ov.actor_version, keep=keep)

    def _overlap_update(self, ov: OverlapState, h: Handoff) -> Dict[str, float]:
        """The update on a handed-off rollout (on the worker thread): the trainer's buffer and rows as the update
        reads them are the rollout's, on this thread only."""
        with ov.scope(buffer=h.buffer, _as_rows=list(h.as_rows), _predeal_rows=list(h.predeal_rows)):
            t0 = time.time()
            m = self.train_step()
            m["update_time"] = time.time() - t0
        return m

    def _overlap_iteration(self) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """(rollout metrics, update metrics) of one overlapped iteration (ai/training/overlap.py): the update trains on
        the rollout collected during the previous iteration while the actor -- the learner's weights from before this
        update -- collects the next one. The first iteration of a process, or one with nothing collected ahead,
        collects first; the first update runs alone."""
        ov = self._overlap_state()
        t0 = time.time()
        h, ov.ready = ov.ready, None
        if h is None:
            ov.sync_actor(self.active_net)
            h = self._overlap_take(ov, *self._overlap_collect(ov))
        stale = ov.updates - h.version
        if stale not in (0, 1):
            raise RuntimeError(f"--overlap-rollout: a rollout {stale} updates old reached the update")
        self.total_env_steps += h.steps
        self.steps_since_ref_update += h.steps
        t_wait = 0.0
        t_roll = 0.0
        nxt: Optional[Tuple[Dict[str, Any], int]] = None
        if not ov.warm:
            # Alone: the first update compiles and autotunes, which must time an idle GPU.
            train_metrics = ov.submit(self._overlap_update, ov, h).result()
            ov.warm = True
        else:
            # Before the update is issued: the actor's copies precede its kernels on the same stream.
            ov.sync_actor(self.active_net)
            fut = ov.submit(self._overlap_update, ov, h)
            t1 = time.time()
            try:
                with forbid_captures("the rollout and the update run side by side (--overlap-rollout)"):
                    nxt = self._overlap_collect(ov)
            except BaseException:
                wait_futures([fut])           # never leave the update running behind an error
                raise
            t_roll = time.time() - t1
            t2 = time.time()
            train_metrics = fut.result()
            t_wait = time.time() - t2
        ov.quiesce()
        ov.updates += 1
        rollout_metrics = dict(h.metrics)
        # The trained rollout's copy and rows released before the next copy is made: one copy on the device at a time.
        del h
        if nxt is not None:
            ov.ready = self._overlap_take(ov, *nxt)
        rollout_metrics["overlap_staleness"] = float(stale)
        rollout_metrics["overlap_concurrent_rollout_time"] = t_roll
        rollout_metrics["overlap_wait_update_time"] = t_wait
        rollout_metrics["overlap_iteration_time"] = time.time() - t0
        return rollout_metrics, train_metrics

    def train_iteration(self) -> Dict[str, Any]:
        """Runs one full training iteration (rollout collection + inner SGD epochs + reference check). Under
        --rollouts-per-update K > 1 the collection is K rollouts and the iteration one update on all of them."""
        self.total_iterations += 1
        _collect = self._collect_rollouts_k if self.rollouts_per_update > 1 else self.collect_rollouts
        if self.overlap_rollout:
            rollout_metrics, train_metrics = self._overlap_iteration()
        elif self.phase_lock_path:
            with phase_lock(self.phase_lock_path + ".rollout") as wait_rollout:
                rollout_metrics = _collect()
            with phase_lock(self.phase_lock_path + ".update") as wait_update:
                _t_update = time.time()
                train_metrics = self.train_step()
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)   # the update's kernels finish under the lock
                train_metrics["update_time"] = time.time() - _t_update
            rollout_metrics["phase_lock_wait_rollout"] = wait_rollout
            rollout_metrics["phase_lock_wait_update"] = wait_update
        else:
            rollout_metrics = _collect()
            # The update's wall time (it ends reading its logs back from the device, so its kernels have run).
            _t_update = time.time()
            train_metrics = self.train_step()
            train_metrics["update_time"] = time.time() - _t_update

        if self.steps_since_ref_update >= self.ref_update_freq:
            self.update_reference_policy()
            self.steps_since_ref_update = 0

        combined: Dict[str, Any] = {**rollout_metrics, **train_metrics}
        if self.setup_mc_credit:
            combined.update(self._setup_mc_update())
        if self.setup_script_frac > 0.0:
            _tot = max(1, int(self._script_games.sum()))
            combined["setup_script_games_frac"] = float(self._script_games[0]) / _tot
        if self.play_mode_floor > 0.0:
            # Per iteration: eps, the share of the learner's decisions the floor covered, and the
            # share of those that took the uniform draw (~eps when it is on).
            _fs = self._floor_stats.tolist()
            self._floor_stats.zero_()
            combined["floor_eps"] = self._current_floor_eps()
            combined["floor_row_frac"] = _fs[0] / max(_fs[2], 1.0)
            combined["floor_draw_frac"] = _fs[1] / max(_fs[0], 1.0)
        if self.mode_cf is not None:
            combined.update(self._cf_stats)
        if self.learner_rule is not None:
            # P58: the learner's rows the rule restricted this iteration, per game finished in it (any game).
            _rc = self.learner_rule.take_counts()
            _lg = max(1, len(rollout_metrics.get("opponent_episodes", [])) + len(rollout_metrics.get("completed_episodes", [])))
            combined["rule/rows_per_game"] = _rc["rows"] / _lg
            combined["rule/reduced_per_game"] = _rc["reduced"] / _lg
            for _k in ("point", "mode", "card"):
                combined[f"rule/{_k}_rows"] = float(_rc[_k])
        if self.event_forcer is not None:
            for _name in self.event_forcer.forced:
                combined[f"force_applicable_{_name}"] = float(self.event_forcer.applicable[_name])
                combined[f"force_forced_{_name}"] = float(self.event_forcer.forced[_name])
        if self.opening_seeder is not None:
            combined["forced_openings_moves"] = float(self.opening_seeder.forced_moves)
        if self.seeder is not None:
            _g = self.seeder.games
            combined["seed_games_frac"] = float(_g[0]) / max(float(_g.sum()), 1.0)
            for _name, _n in self.seeder.forced.items():
                combined[f"seed_forced_{_name}"] = float(_n)
        if self.aux_targets:
            combined.update(self._aux_update())
        if self.aux_card_coef > 0.0:
            combined.update(self._card_aux_update())
        if self.aux_opp_legality > 0.0:
            combined.update(self._opp_legal_update())
        if self.turn_credit is not None:
            combined.update(self.turn_credit.update(self.active_net, self.optimizer, self.max_grad_norm))

        # Fixed-probe entropy: evaluated on the frozen pool every N iterations, so it is
        # directly comparable across the run unlike the on-policy "entropy" above.
        if self.total_iterations == 1 or self.total_iterations % self.entropy_probe_interval == 0:
            probe_entropy = self.entropy_probe.mean_entropy(
                TwoLevelRows(cast(LadderNet, self.active_net)) if self.two_level else self.active_net)
            if probe_entropy is not None:
                combined["entropy_fixed_probe"] = probe_entropy

        return combined


def side_parameters(net: nn.Module) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """(the US network's parameters, the USSR network's) of an A39 (--ladder-side-nets) network: the USSR network is
    `ussr_net`, the US network everything else. Refuses any other network, where the two sides share parameters."""
    if not isinstance(net, LadderNet) or net.ussr_net is None:
        raise ValueError("--side-independent-update needs --ladder-side-nets (A39): two networks sharing no parameter "
                         "(--ladder-side-heads shares the trunk; a plain network shares everything)")
    ussr = list(net.ussr_net.parameters())
    ids = {id(q) for q in ussr}
    us = [q for q in net.parameters() if id(q) not in ids]
    return us, ussr


def side_mean(x: torch.Tensor, w: torch.Tensor, sides: Optional[Tuple[torch.Tensor, torch.Tensor]],
              den: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
    """The `w`-weighted mean of `x` over the rows, sum(x w) / max(1, sum w) -- or, given `sides` (per-row float masks
    of the two side networks' rows: --side-independent-update), the sum over the sides of that mean over each side's
    rows alone: each side's term, and so its gradient, is its own rows' mean, whatever the other side's rows are.
    `den` (--rollouts-per-update K > 1, with `sides`): each side's divisor taken over the whole large minibatch, of
    which these rows are one chunk."""
    if sides is None:
        return (x * w).sum() / w.sum().clamp(min=1.0)
    total = x.new_zeros(())
    for i, f in enumerate(sides):
        wf = w * f.to(w.dtype)
        total = total + (x * wf).sum() / (wf.sum().clamp(min=1.0) if den is None else den[i])
    return total


def prior_apply(v_win: torch.Tensor, shift: torch.Tensor, active: Optional[torch.Tensor] = None) -> torch.Tensor:
    """P46b: the win value v in [-1, 1] read as a probability (v + 1) / 2, shifted in log-odds by `shift`, and
    mapped back, on the rows `active` marks (default: the rows with a nonzero shift); the rest are returned
    untouched. A learned gain passes the rows that have a prior (beta != 0): masking on the shift itself would give
    a gain that is exactly 0 -- arm A's start -- no gradient, and it could never move."""
    p = ((v_win + 1.0) * 0.5).clamp(1e-4, 1.0 - 1e-4)
    shifted = 2.0 * torch.sigmoid(torch.log(p) - torch.log1p(-p) + shift.to(v_win.dtype)) - 1.0
    return torch.where(shift != 0 if active is None else active, shifted, v_win)


#: --win-value-loss (2026-11-30): how the win head is fitted to its targets -- the squared error of tanh(x) ("mse", every
#: run before), or the cross-entropy of p(win) = sigmoid(2x) ("bce").
WIN_VALUE_LOSSES: Tuple[str, ...] = ("mse", "bce")
#: --adv-filter-scope: the advantage filter's threshold over both seats' learner rows, or each seat's own.
ADV_FILTER_SCOPES: Tuple[str, ...] = ("pooled", "side")


def prior_apply_logit(z: torch.Tensor, shift: torch.Tensor, active: Optional[torch.Tensor] = None) -> torch.Tensor:
    """`prior_apply` in the win head's log-odds frame (--win-value-loss bce): `z` = logit p(win) = 2x for the head's
    pre-tanh output x, shifted by `shift` on the same rows. tanh((z + shift) / 2) is prior_apply's value, without its
    clamp of p to [1e-4, 1 - 1e-4] (which would stop the gradient of a confident head)."""
    return torch.where(shift != 0 if active is None else active, z + shift.to(z.dtype), z)


def win_bce_rows(z: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """--win-value-loss bce, per row: twice the binary cross-entropy of p(win) = sigmoid(z) against the soft target
    (target + 1) / 2 (a win 1, a loss 0, a draw or an even lambda-return 0.5; clipped to [0, 1] in case a return leaves
    [-1, 1]), computed from the logit z = 2x (BCE with logits: stable at any |x|).

    Why sigmoid(2x): the head's value is tanh(x) = 2 sigmoid(2x) - 1, so p = (v + 1) / 2 = sigmoid(2x) is the same
    reading of the same output -- v_win stays tanh(x) wherever it is read (GAE, the afterstate advantage, search).

    Why twice: with t the target and v = tanh(x),
        MSE:  d/dx (tanh x - t)^2            = 2 (v - t) (1 - v^2)      -> -2t at x = 0
        BCE:  d/dx BCE(sigmoid(2x), (t+1)/2)  = 2 (sigmoid(2x) - (t+1)/2) = v - t   -> -t at x = 0
    so 2 x BCE has MSE's gradient at even positions, 2 (v - t), and keeps it where MSE's vanishes: it drops the
    (1 - v^2) factor by which a saturated tanh stops learning from a target on the other side."""
    p = ((target.to(z.dtype) + 1.0) * 0.5).clamp(0.0, 1.0)
    return 2.0 * F.binary_cross_entropy_with_logits(z, p, reduction="none")


@contextlib.contextmanager
def win_head_logits(net: nn.Module, on: bool) -> Any:
    """Within: under `on`, every forward of `net` (and of each network inside it) returns the win head's pre-tanh x in
    v_win's place (ColdWarNetV2.win_logit_out); off again on the way out, so every read outside sees tanh(x)."""
    if not on:
        yield
        return
    set_on_every_copy(net, "win_logit_out", True)
    try:
        yield
    finally:
        set_on_every_copy(net, "win_logit_out", False)


def check_win_head_logits(net: nn.Module) -> None:
    """--win-value-loss bce reads the win head before its tanh: refuse a network that has no such head -- not a
    ColdWarNetV2 / LadderNet (whose forwards honour `win_logit_out`), or a win head (any side copy's) that is not a
    Sequential ending in nn.Tanh. --categorical-value is fine: its distribution replaces the VP head, not the win head."""
    if not isinstance(net, ColdWarNetV2):
        raise ValueError(f"--win-value-loss bce needs a ColdWarNetV2 / LadderNet (a tanh win head it can read before "
                         f"the tanh), not {type(net).__name__}")
    heads = [(name, m) for name, m in net.named_modules() if name.split(".")[-1] == "val_win_head"]
    bad = [name for name, m in heads if not (isinstance(m, nn.Sequential) and isinstance(m[-1], nn.Tanh))]
    if not heads or bad:
        raise ValueError(f"--win-value-loss bce needs every win head to end in a tanh; not so for {bad or 'any'}")


def zero_avoid_kl(logits: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """P41 J1: the weighted mean over rows of KL(uniform || pi) on each row's legal moves,
    -mean_{legal a} log pi(a) - log|legal|: 0 at the uniform policy and at a forced move, growing without bound as
    any legal move's probability goes to zero. `weight` selects rows (the learner's own)."""
    kl = zero_avoid_rows(logits, mask)
    w = weight.to(kl.dtype)
    return (kl * w).sum() / w.sum().clamp(min=1.0)


def zero_avoid_rows(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Each row's KL(uniform || pi) on its legal moves (`zero_avoid_kl`'s rows)."""
    legal = mask.bool()
    n = legal.sum(dim=-1).clamp(min=1).to(torch.float32)
    log_p = F.log_softmax(logits.float(), dim=-1).masked_fill(~legal, 0.0)
    return -log_p.sum(dim=-1) / n - torch.log(n)


def zero_avoid_sum(logits: torch.Tensor, mask: torch.Tensor, own: torch.Tensor, obs: torch.Tensor,
                   scope: str) -> torch.Tensor:
    """`zero_avoid_loss`'s numerator: KL(uniform || pi) summed over the rows `scope` covers. --rollouts-per-update
    K > 1 divides it by the large minibatch's learner rows, as `zero_avoid_loss` divides by its own."""
    kl = zero_avoid_rows(logits, mask)
    return (kl * zero_avoid_weight(own, obs, scope).to(kl.dtype)).sum()


def zero_avoid_weight(own: torch.Tensor, obs: torch.Tensor, scope: str) -> torch.Tensor:
    """The rows the zero-avoiding term covers: the learner's own (`own`), or under scope 'setup' only its setup
    placements, recognised from the observation's phase slot (exactly 0 in SETUP)."""
    if scope == "all":
        return own
    return own * (obs[:, setup_phase_slot()] < (0.5 / 6.0)).to(own.dtype)


def zero_avoid_loss(logits: torch.Tensor, mask: torch.Tensor, own: torch.Tensor, obs: torch.Tensor,
                    scope: str) -> torch.Tensor:
    """The zero-avoiding term as the update adds it: KL(uniform || pi) summed over the rows `scope` covers and divided
    by all of the learner's rows, so a covered row weighs the same under scope 'setup' as under 'all' (J1's) --
    a mean over the setup rows alone would put the whole coefficient on them, a floor ~7x stronger per placement."""
    w = zero_avoid_weight(own, obs, scope)
    return zero_avoid_kl(logits, mask, w) * (w.sum() / own.sum().clamp(min=1.0))


def check_reward_form(reward_calc: Any, per_player_gae: bool) -> None:
    """The reward's form against the advantage's. Fix verification V-5 (2026-11-22): a zero-sum reward under
    --per-player-gae must be terminal-only -- the pass reads it with a sign per side, and its end-of-rollout
    bootstrap from a side's own last afterstate moment would count intermediate rewards twice. P57 (owner,
    2026-11-27): a reward that declares itself ``per_side`` (each side paid its own) is accepted dense: each side's
    rewards join its own chain and the bootstrap from a moment adds none of those the moment's value holds
    (RolloutBuffer._gae_per_player_both). A ``per_side`` reward without --per-player-gae is refused: the
    interleaved recursion reads one zero-sum reward."""
    per_side = bool(getattr(reward_calc, "per_side", False))
    if per_side and not per_player_gae:
        raise ValueError(f"{type(reward_calc).__name__} pays each side its own reward (per_side), which only "
                         "--per-player-gae takes: the interleaved recursion reads one zero-sum reward")
    if per_player_gae and not per_side:
        BaseNashPGTrainer._require_terminal_only(reward_calc)


def check_per_player_gae(afterstate_value_coef: float, afterstate_frac: float, gamma: float) -> None:
    """Fix verification V-5 (owner, 2026-11-22): what --per-player-gae needs besides a terminal-only reward
    (BaseNashPGTrainer._require_terminal_only). The chain of the side NOT to move at a rollout's end bootstraps from that
    side's own last afterstate moment (audit T-4(2)); there is no other own-view value to take."""
    if float(afterstate_value_coef) <= 0.0 or float(afterstate_frac) < 1.0:
        # Without every decision's walk, an uncaptured side fell back silently to the negated value of the side to
        # move -- the cross-perspective bootstrap per-player GAE exists to remove.
        raise ValueError("--per-player-gae needs the afterstate critic at every decision (--afterstate-value-coef > 0 "
                         f"--afterstate-frac 1.0; got {float(afterstate_value_coef):g} and {float(afterstate_frac):g}): "
                         "the side not to move at a rollout's end bootstraps from its own last afterstate moment")
    if float(gamma) != 1.0:
        # That moment sits one step after the side's last decision, but the pass discounts the bootstrap by
        # gamma^(steps to the buffer's end).
        raise ValueError(f"--per-player-gae needs --gamma 1.0 (got {float(gamma):g}): the end-of-rollout bootstrap from "
                         "a side's own last moment would be discounted over the steps after it")


class NashPGTrainer(BaseNashPGTrainer):
    """Standard NashPG Trainer for ColdWarNet V1, V2, and V3."""

    def _ingest_searched_games(self) -> int:
        """Start the searched-games workers on first use; move the decisions they have finished into the
        replay store. Returns the rows added."""
        if self.searched_games_workers <= 0:
            return 0
        if self._sg is None:
            self._sg = SearchedGames(self.searched_games_workers, self.reference_net,
                                     RolloutConfig(k=4, worlds=16, horizon=4, rule="z2", stop="earlier",
                                                   leaf_side="own"),
                                     self.device, envs=self.searched_games_envs)
            print(f"[searched games] {self.searched_games_workers} worker(s) x {self.searched_games_envs} games, "
                  f"rollout root k=4, 16 worlds, stop=earlier, leaf=own, on pi_ref; value coef "
                  f"{self.searched_value_coef}", flush=True)
            return 0
        got = self._sg.drain()
        if got is None:
            return 0
        obs, tgt, _games = got
        if self._sg_obs is None:
            self._sg_obs = torch.zeros((self._sg_cap, obs.shape[1]), dtype=torch.float16)
            self._sg_tgt = torch.zeros(self._sg_cap, dtype=torch.float32)
        assert self._sg_obs is not None and self._sg_tgt is not None
        w = min(obs.shape[1], self._sg_obs.shape[1])
        for lo in range(0, obs.shape[0], self._sg_cap):
            o, t = obs[lo:lo + self._sg_cap], tgt[lo:lo + self._sg_cap]
            idx = (self._sg_next + np.arange(o.shape[0])) % self._sg_cap
            ii = torch.from_numpy(idx)
            self._sg_obs[ii, :w] = torch.from_numpy(o[:, :w]).to(torch.float16)
            self._sg_tgt[ii] = torch.from_numpy(t)
            self._sg_next = int((self._sg_next + o.shape[0]) % self._sg_cap)
            self._sg_size = min(self._sg_cap, self._sg_size + o.shape[0])
        return int(obs.shape[0])

    def _build_predeal_targets(self) -> None:
        """The pre-deal rows of this rollout with their targets, in _pd_obs / _pd_tgt. A side's target
        is the lambda-return of its next decision in the same env (a learner row: the value targets
        are the learner's), or the game's result if it ends first (a held scoring card or final
        scoring at this turn end, or a win before that side moves again); a row whose next decision
        falls outside the buffer, or is an opponent-pool snapshot's, is dropped."""
        rows, self._predeal_rows = self._predeal_rows, []
        self._pd_obs = self._pd_tgt = None
        self._pd_prior = None
        if not rows:
            return
        players = self.buffer.players.cpu().numpy()
        dones = self.buffer.dones.cpu().numpy() > 0.5
        rewards = self.buffer.rewards.float().cpu().numpy()
        rets = self.buffer.returns_win.float().cpu().numpy()
        learner = self.buffer.learner.float().cpu().numpy() > 0.5
        # Each row twice, US then USSR, in the order the rows were filed (the afterstate rows' rule, vectorized).
        t = np.concatenate([np.full(2 * len(pd.envs), pd.step, dtype=np.int64) for pd in rows])
        e = np.concatenate([np.repeat(np.asarray(pd.envs, dtype=np.int64), 2) for pd in rows])
        side = np.tile(np.array([1, -1], dtype=np.int64), len(e) // 2)
        # --explore-cut: a pre-deal row is filed at the cut row and lies past it, so only a later cut applies to it
        # (its next decision is the next turn's first, whose return is itself cut at that turn's end).
        target, keep = next_decision_targets(t, e, side, players, dones, rewards, rets, learner,
                                             getattr(self.buffer, "side_rewards", None),
                                             cut_boot=getattr(self, "_cut_win", None) if getattr(self, "explore_cut", False)
                                             else None, strict_cut=True)
        if self._learner_seat_rows is not None:
            # --update-learner-rows-only: a seat the learner plays only; and in a game against the opponent, a row
            # filed at the step its env's game ended belongs to the next game, whose seat the step's record does not
            # give (a seat drawn per game). A self-play env's rows (seat 0) are all kept, as without the option.
            _seat = self._learner_seat_rows[t, e]
            keep = keep & learner_seat_rows(t, e, side, self._learner_seat_rows) & ((_seat == 0) | ~dones[t, e])
        if self.critic_prior and self._prior_step_seat is not None:
            # The critic prior (2026-11-28): a row filed at the step a game against a member ended belongs to the next
            # game, whose opponent the step's record does not give; it is dropped, as --update-learner-rows-only does.
            keep = keep & ((self._prior_step_seat[t, e] == 0) | ~dones[t, e])
        if keep.any():
            obs = torch.cat([torch.stack((pd.us, pd.ussr), dim=1).reshape(-1, pd.us.shape[1]) for pd in rows])
            idx = torch.from_numpy(np.flatnonzero(keep)).to(obs.device)
            self._pd_obs = obs.index_select(0, idx)
            self._pd_tgt = torch.from_numpy(target[keep]).to(self.device)
            if self.critic_prior:
                _b, _g = self._prior_rows_for(t[keep], e[keep], side[keep])
                self._pd_prior = (torch.from_numpy(_b).to(self.device), torch.from_numpy(_g).to(self.device))

    def _value_loss(self, cur_v_win, cur_v_vp, b_ret_win, b_ret_vp, value_logits):
        """MSE on the two scalars, or cross-entropy on the distribution.

        The categorical target is the lambda-return *in VP units* projected two-hot onto the
        atoms -- not the realised final VP. The buffer already computes that return for the
        auxiliary VP head, so this reuses the same bootstrapped target the scalar head was
        fitting, which keeps the change to the loss and not to what is being learned.

        `cur_v_win` keeps its own MSE against `b_ret_win`, exactly as in the scalar variant.
        The distribution replaces the auxiliary *VP* head, not the win head: v_win is the
        baseline GAE subtracts, and an earlier version that derived it from the distribution as
        P(VP>0) - P(VP<0) saturated -- see the note in coldwar_net_v2 where the heads are built.
        So the win objective here is bit-for-bit the control's, and the distribution is an
        additive term carrying its own coefficient.
        """
        if value_logits is None:
            return (self._win_mean(cur_v_win, b_ret_win)
                    + self.vp_coef * F.mse_loss(cur_v_vp, b_ret_vp))
        # getattr for the same reason forward_with_risk uses it: active_net is typed
        # nn.Module, and these live on ColdWarNetV2.
        two_hot = getattr(self.active_net, "two_hot")
        # b_ret_vp is *normalised* VP in [-1, 1] -- rollout_buffer divides the final score by 20
        # -- while the atom support is real VP across [-20, +20]. Rescaling here is not cosmetic:
        # without it every target lands on the three middle atoms and the distribution never
        # learns its tails. The arm that ran without the rescale oscillated between the two sides
        # instead of learning both (80M, 40% against the anchor with 14% as the US, where the
        # scalar control reached 84%). v_win no longer reads this distribution, so that arm's
        # second failure mode is gone, but a degenerate distribution still makes v_vp useless.
        target = two_hot(b_ret_vp.detach() * float(VP_LIMIT))
        log_p = F.log_softmax(value_logits, dim=-1)
        cross_entropy = -(target * log_p).sum(dim=-1).mean()
        # Its own coefficient, not vp_coef: cross-entropy over 41 atoms starts near ln(41) and
        # settles around 1.6, where the MSE it replaces sits near 0.04, so reusing vp_coef would
        # weight the same sub-objective about forty times harder.
        return self._win_mean(cur_v_win, b_ret_win) + self.value_dist_coef * cross_entropy

    def _value_loss_rows(self, cur_v_win: torch.Tensor, cur_v_vp: torch.Tensor, b_ret_win: torch.Tensor,
                         b_ret_vp: torch.Tensor, value_logits: Optional[torch.Tensor],
                         rows: torch.Tensor) -> torch.Tensor:
        """`_value_loss` over the rows `rows` marks (1.0) only: --value-selfplay-only, the scalar heads' MSE."""
        if value_logits is not None:
            raise ValueError("--value-selfplay-only is built for the scalar value heads, not --categorical-value")
        n = rows.sum().clamp(min=1.0)
        return ((rows * self._win_rows(cur_v_win, b_ret_win)).sum()
                + self.vp_coef * (rows * (cur_v_vp - b_ret_vp) ** 2).sum()) / n

    def _value_loss_sum(self, cur_v_win: torch.Tensor, cur_v_vp: torch.Tensor, b_ret_win: torch.Tensor,
                        b_ret_vp: torch.Tensor, value_logits: Optional[torch.Tensor]) -> torch.Tensor:
        """`_value_loss`'s numerator over these rows (every term a sum, not a mean): --rollouts-per-update K > 1 divides
        it by the large minibatch's row count."""
        s = self._win_rows(cur_v_win, b_ret_win).sum()
        if value_logits is None:
            return s + self.vp_coef * ((cur_v_vp - b_ret_vp) ** 2).sum()
        two_hot = getattr(self.active_net, "two_hot")
        target = two_hot(b_ret_vp.detach() * float(VP_LIMIT))
        return s + self.value_dist_coef * (-(target * F.log_softmax(value_logits, dim=-1)).sum(dim=-1)).sum()

    def _value_loss_sides(self, cur_v_win: torch.Tensor, cur_v_vp: torch.Tensor, b_ret_win: torch.Tensor,
                          b_ret_vp: torch.Tensor, value_logits: Optional[torch.Tensor], rows: Optional[torch.Tensor],
                          sides: Tuple[torch.Tensor, torch.Tensor],
                          den: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> torch.Tensor:
        """--side-independent-update: `_value_loss` (or `_value_loss_rows` over the rows `rows` marks) as the sum over the
        two sides of each side's own mean (`den`: each side's divisor over the large minibatch, `side_mean`)."""
        if value_logits is not None and rows is not None:
            raise ValueError("--value-selfplay-only is built for the scalar value heads, not --categorical-value")
        w = torch.ones_like(cur_v_win) if rows is None else rows.to(cur_v_win.dtype)
        se_win = self._win_rows(cur_v_win, b_ret_win)
        if value_logits is None:
            return side_mean(se_win + self.vp_coef * (cur_v_vp - b_ret_vp) ** 2, w, sides, den)
        two_hot = getattr(self.active_net, "two_hot")
        target = two_hot(b_ret_vp.detach() * float(VP_LIMIT))
        cross_entropy = -(target * F.log_softmax(value_logits, dim=-1)).sum(dim=-1)
        return side_mean(se_win + self.value_dist_coef * cross_entropy, w, sides, den)

    def _adv_filter(self, keep: torch.Tensor, b_adv: torch.Tensor, b_players: torch.Tensor,
                    sides: Optional[Tuple[torch.Tensor, torch.Tensor]], b_has_search: torch.Tensor,
                    thr: Optional[List[Optional[torch.Tensor]]] = None
                    ) -> Tuple[torch.Tensor, List[Optional[torch.Tensor]]]:
        """--adv-filter-quantile: `keep` cut, for the surrogate, to the rows with |A| >= the quantile of the kept rows'
        |A| -- each side's own (the rows its network reads under --side-independent-update, else the acting seat, under
        --adv-filter-scope side), else both seats' together -- searched decisions exempt. The thresholds are taken here
        over these rows, or given (`thr`: under --rollouts-per-update K > 1, taken over the step's whole minibatch, of
        which these rows are a chunk). Returns the cut `keep` and the thresholds (None where too few rows had one)."""
        if sides is not None or self.adv_filter_scope == "side":
            # Each side's threshold from its own kept rows only: the rows its network reads under
            # --side-independent-update (which _check_side_rows holds to the acting seat), else the acting seat.
            _seat_rows = ([_f > 0.5 for _f in sides] if sides is not None
                          else [b_players == 1, b_players == -1])
            _kept = torch.zeros_like(keep)
            out: List[Optional[torch.Tensor]] = []
            for _i, _sr in enumerate(_seat_rows):
                _ks = keep & _sr
                thresh: Optional[torch.Tensor] = None
                if thr is None:
                    own_adv = b_adv.abs()[_ks]
                    if own_adv.numel() > 1:
                        thresh = torch.quantile(own_adv.float(), self.adv_filter_quantile)
                else:
                    thresh = thr[_i]
                if thresh is not None:
                    _ks = _ks & ((b_adv.abs() >= thresh) | (b_has_search > 0.5))
                _kept = _kept | _ks
                out.append(thresh)
            return _kept, out
        # Keep the samples the policy can actually learn from. The threshold is a
        # quantile of this minibatch rather than a fixed |A|, so it adapts as the
        # advantage scale shrinks over training instead of silently dropping
        # everything late on. Taken over the learner's own samples, so a mixed
        # batch does not move the threshold with transitions it will discard.
        thresh = None
        if thr is None:
            own_adv = b_adv.abs()[keep]
            if own_adv.numel() > 1:
                thresh = torch.quantile(own_adv.float(), self.adv_filter_quantile)
        else:
            thresh = thr[0]
        if thresh is not None:
            # A searched decision is exempt: X4b exists to put gradient on
            # exactly these states, and the filter would drop the ones whose
            # outcome-advantage is small -- which late in a run is most of them.
            keep = keep & ((b_adv.abs() >= thresh) | (b_has_search > 0.5))
        return keep, [thresh]

    @staticmethod
    def _filter_stats(keep_pre: torch.Tensor, keep: torch.Tensor, b_adv: torch.Tensor, b_players: torch.Tensor,
                      filt: Dict[str, Dict[int, torch.Tensor]]) -> None:
        """--adv-filter-quantile's logs, per seat, of one optimiser step's minibatch: the share of its eligible learner
        rows kept and the kept rows' mean |A|, added to the update's sums (`filt`: frac, n, abs, abs_n)."""
        with torch.no_grad():
            _absa = b_adv.detach().abs().double()
            for _code in (1, -1):
                _in = keep_pre & (b_players == _code)
                _n_in = _in.double().sum()
                _kp = (keep & (b_players == _code)).double()
                _n_kp = _kp.sum()
                filt["frac"][_code] += _n_kp / _n_in.clamp(min=1.0)
                filt["n"][_code] += (_n_in > 0).double()
                filt["abs"][_code] += (_absa * _kp).sum() / _n_kp.clamp(min=1.0)
                filt["abs_n"][_code] += (_n_kp > 0).double()

    # --- --rollouts-per-update K > 1: the update read from the store -------------------------------------------------

    def _store_passes(self, store: RolloutStore, upd_rows: Optional[torch.Tensor], ref_fwd: Callable[..., Any],
                      act_fwd: Callable[..., Any]) -> None:
        """pi_ref's log-probabilities of every row the update reads, and under --update-bf16 the old log-probabilities
        from the update's own forward (in eval mode, as the K = 1 pass), into the store: the K = 1 update's passes over
        its buffer, once per update, in --batch-size chunks."""
        assert self._loader is not None
        rows = torch.arange(store.rows) if upd_rows is None else torch.nonzero(upd_rows).squeeze(1)
        parts = [store.split_rows(rows[i:i + self.batch_size]) for i in range(0, int(rows.numel()), self.batch_size)]
        obs, masks, acts = store.flat("obs"), store.flat("masks"), store.flat("actions")

        def reqs(with_acts: bool) -> List[Fields]:
            return [[(obs, ih, int(dr.numel())), (masks, p, 0)] + ([(acts, p, 0)] if with_acts else [])
                    for p, ih, dr in parts]
        with torch.no_grad(), self._amp():
            for (p, ih, dr), got in zip(parts, self._loader.iterate(reqs(False))):
                o = self._fill_dev_obs(store, got[0], int(ih.numel()), dr)
                store.ref_log_p.index_copy_(0, p, F.log_softmax(ref_fwd(o, got[1])[0].float(), dim=-1).cpu())
        if store.old_log_p_amp is not None:
            old = store.old_log_p_amp
            self.active_net.eval()
            try:
                with torch.no_grad(), self._amp():
                    for (p, ih, dr), got in zip(parts, self._loader.iterate(reqs(True))):
                        o = self._fill_dev_obs(store, got[0], int(ih.numel()), dr)
                        old.index_copy_(0, p, F.log_softmax(act_fwd(o, got[1])[0].float(), dim=-1)
                                        .gather(1, got[2].unsqueeze(1)).squeeze(1).cpu())
            finally:
                self.active_net.train()

    def _fill_dev_obs(self, store: RolloutStore, obs: torch.Tensor, n_host: int, dev_rows: torch.Tensor
                      ) -> torch.Tensor:
        """A chunk's observations: the loader brought its host rows into the first `n_host` rows of `obs`; the rest
        are the last rollout's, gathered here from the device buffer (`dev_rows`) into the rows left free."""
        if dev_rows.numel():
            assert store.dev_obs is not None
            torch.index_select(store.dev_obs, 0, dev_rows.to(store.dev_obs.device), out=obs[n_host:])
        return obs

    @staticmethod
    def _store_extras(store: RolloutStore, pd_idx: Optional[torch.Tensor], as_idx: Optional[torch.Tensor]
                      ) -> Tuple[bool, bool]:
        """Whether a chunk carries pre-deal rows and afterstate rows."""
        return (pd_idx is not None and store.pd_obs is not None and store.pd_tgt is not None,
                as_idx is not None and store.as_obs is not None and store.as_tgt is not None
                and store.as_kind is not None)

    def _store_fields(self, store: RolloutStore, idx: torch.Tensor, pd_idx: Optional[torch.Tensor],
                      as_idx: Optional[torch.Tensor], policy: bool = False) -> Fields:
        """What one chunk reads from the store: its rows' fields (only those the KL pre-pass needs, `policy`), and its
        share of the step's pre-deal and afterstate rows. `_store_chunk` unpacks it in the same order."""
        # `idx` reordered host rows first (`split_rows`, as `_store_chunk` reads it); the observation's other rows are
        # left free for the device buffer's.
        idx, idx_h, dev_rows = store.split_rows(idx)
        f: List[Tuple[torch.Tensor, torch.Tensor, int]] = [(store.flat("obs"), idx_h, int(dev_rows.numel()))]
        f += [(store.flat(n), idx, 0) for n in ("masks", "actions", "log_probs", "learner", "players")]
        if store.old_log_p_amp is not None:
            f.append((store.old_log_p_amp, idx, 0))
        if policy:
            return f
        f += [(store.flat(n), idx, 0) for n in ("advantages", "returns_win", "returns_vp", "defcon_risk_target")]
        f.append((store.ref_log_p, idx, 0))
        has_pd, has_as = self._store_extras(store, pd_idx, as_idx)
        if has_pd:
            assert pd_idx is not None and store.pd_obs is not None and store.pd_tgt is not None
            f += [(store.pd_obs, pd_idx, 0), (store.pd_tgt, pd_idx, 0)]
        if has_as:
            assert as_idx is not None and store.as_obs is not None and store.as_tgt is not None \
                and store.as_kind is not None
            f += [(store.as_obs, as_idx, 0), (store.as_tgt, as_idx, 0), (store.as_kind, as_idx, 0)]
        return f

    def _store_chunk(self, store: RolloutStore, got: Sequence[torch.Tensor], dev_rows: torch.Tensor,
                     policy: bool = False, has_pd: bool = False, has_as: bool = False) -> UpdateChunk:
        """A chunk the loader brought (`_store_fields`' order) as the update reads it; `dev_rows` its rows of the last
        rollout, whose observations are gathered from the device buffer."""
        b_mask, b_act, b_old_lp, b_learner, b_players = got[1:6]
        b_obs = self._fill_dev_obs(store, got[0], int(got[0].shape[0]) - int(dev_rows.numel()), dev_rows)
        i = 6
        if store.old_log_p_amp is not None:
            # --update-bf16: the learner's rows take the update's own forward's old log-probs (the K = 1 rule).
            b_old_lp = torch.where(b_learner > 0.5, got[6].to(b_old_lp.dtype), b_old_lp)
            i = 7
        n = int(b_obs.shape[0])
        zeros = torch.zeros(n, device=b_obs.device)
        no_idx = torch.zeros(0, dtype=torch.long)
        if policy:
            return UpdateChunk((b_obs, b_mask, b_act, b_old_lp, zeros, zeros, zeros, zeros, b_learner,
                                b_obs.new_zeros((n, 0)), zeros, b_players, no_idx))
        b_adv, b_ret_win, b_ret_vp, b_risk, ref = got[i:i + 5]
        i += 5
        ch = UpdateChunk((b_obs, b_mask, b_act, b_old_lp, b_adv, b_ret_win, b_ret_vp, b_risk, b_learner,
                          b_obs.new_zeros((n, 0)), zeros, b_players, no_idx), ref_log_p=ref)
        if has_pd:
            ch.pd_obs, ch.pd_tgt = got[i], got[i + 1]
            i += 2
        if has_as:
            ch.as_obs, ch.as_tgt, ch.as_kind = got[i], got[i + 1], got[i + 2]
        return ch

    def _step_den(self, store: RolloutStore, big: torch.Tensor, pd_j: Optional[torch.Tensor],
                  as_j: Optional[torch.Tensor], filt: Optional[Dict[str, Dict[int, torch.Tensor]]]) -> StepDen:
        """The step's denominators over its whole minibatch `big` (store rows) and its pre-deal / afterstate rows,
        counted from the stored fields before any chunk's forward (`StepDen`): the side of a row its acting seat, which
        `_check_side_rows` holds equal to the network it is routed to under --side-independent-update."""
        return self._count_den(
            store.flat("learner").index_select(0, big) > 0.5, store.flat("players").index_select(0, big),
            lambda: store.flat("advantages").index_select(0, big),
            0 if pd_j is None else int(pd_j.numel()),
            None if pd_j is None or store.pd_us is None else store.pd_us.index_select(0, pd_j),
            0 if as_j is None else int(as_j.numel()),
            None if as_j is None or store.as_us is None else store.as_us.index_select(0, as_j), filt)

    def _count_den(self, lrn: torch.Tensor, pl: torch.Tensor, advantages: Callable[[], torch.Tensor],
                   pd_m: int, pd_us: Optional[torch.Tensor], as_m: int, as_us: Optional[torch.Tensor],
                   filt: Optional[Dict[str, Dict[int, torch.Tensor]]]) -> StepDen:
        """A step's denominators from its rows' learner flags, acting seats and advantages, and its pre-deal and
        afterstate rows' counts and sides (True: the US's)."""
        dev = self.device
        us, ussr = pl == 1, pl == -1
        n = int(pl.numel())
        keep = lrn
        filter_on = self.adv_filter_quantile > 0.0 and n > 1
        thr: Optional[List[Optional[torch.Tensor]]] = None
        if filter_on:
            adv = advantages()
            sides = (us.float(), ussr.float()) if self.side_independent_update else None
            keep, thr = self._adv_filter(lrn, adv, pl, sides, torch.zeros(n, device=pl.device), None)
            if filt is not None:
                self._filter_stats(lrn, keep, adv, pl, filt)

        def c(x: torch.Tensor) -> torch.Tensor:
            return x.float().sum().clamp(min=1.0).to(dev)

        def extra(m: int, u: Optional[torch.Tensor]) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
            tot = torch.tensor(float(max(1, m)), device=dev)
            return (tot, (tot, tot)) if u is None else (tot, (c(u), c(~u)))

        pd_n, pd_side = extra(pd_m, pd_us)
        as_n, as_side = extra(as_m, as_us)
        z = {1: torch.zeros((), dtype=torch.float64, device=dev), -1: torch.zeros((), dtype=torch.float64, device=dev)}
        return StepDen(n=torch.tensor(float(n), device=dev), own=c(lrn), keep=c(keep), side_rows=(c(us), c(ussr)),
                       side_own=(c(lrn & us), c(lrn & ussr)), side_keep=(c(keep & us), c(keep & ussr)),
                       filter_on=filter_on, thr=None if thr is None else [None if t is None else t.to(dev) for t in thr],
                       pd_n=pd_n, pd_side=pd_side, as_n=as_n, as_side=as_side,
                       k3_sum=dict(z), k3_cnt={k: v.clone() for k, v in z.items()})

    def _seat_kl_step(self, sums: Dict[int, torch.Tensor], cnts: Dict[int, torch.Tensor],
                      seat: Dict[str, Dict[int, torch.Tensor]]) -> None:
        """One step's per-seat approximate KL from the rollout policy (`sums` / `cnts` over the step's learner rows of
        each seat) into the update's logs, and under --target-kl the seat stopped from this step on if it is over: the
        K = 1 update's rule, per optimiser step."""
        for _code in (1, -1):
            _cnt = cnts[_code]
            _kl_s = sums[_code] / _cnt.clamp(min=1.0)
            _has = (_cnt > 0).double()
            seat["kl_sum"][_code] += _kl_s * _has
            seat["kl_cnt"][_code] += _has
            if self.target_kl > 0.0:
                _over = ((_kl_s > self.target_kl) & (_cnt > 0)).double()
                seat["act"][_code] = seat["act"][_code] * (1.0 - _over)
                seat["stopped"][_code] += 1.0 - seat["act"][_code]

    def _kl_prepass(self, store: RolloutStore, chunks: Iterator[List[torch.Tensor]], dev_rows: List[torch.Tensor],
                    act_fwd: Callable[..., Any], seat: Dict[str, Dict[int, torch.Tensor]]) -> None:
        """--target-kl with K > 1: the step's per-seat KL from the rollout policy over its whole minibatch, measured
        before the step as the K = 1 update measures it on its minibatch -- a forward without gradient over the K
        chunks -- so the stop applies to every chunk of the step that crosses it."""
        z = {1: torch.zeros((), dtype=torch.float64, device=self.device),
             -1: torch.zeros((), dtype=torch.float64, device=self.device)}
        sums, cnts = dict(z), {k: v.clone() for k, v in z.items()}
        for c in range(self.rollouts_per_update):
            ch = self._store_chunk(store, next(chunks), dev_rows[c], policy=True)
            b_obs, b_mask, b_act, b_old_lp = ch.batch[:4]
            b_learner, b_players = ch.batch[8], ch.batch[11]
            with torch.no_grad():
                with self._amp():
                    logits = act_fwd(b_obs, b_mask)[0]
                if self.update_bf16:
                    logits = logits.float()
                cur_lp = torch.distributions.Categorical(logits=logits, validate_args=False).log_prob(b_act)
                log_ratio = cur_lp - b_old_lp
                ratio = torch.exp(torch.clamp(log_ratio, -20.0, 20.0))
                k3 = ((ratio - 1.0) - torch.clamp(log_ratio, -20.0, 20.0)).double()
                own = b_learner > 0.5
                for _code in (1, -1):
                    sel = (own & (b_players == _code)).double()
                    sums[_code] = sums[_code] + (k3 * sel).sum()
                    cnts[_code] = cnts[_code] + sel.sum()
        self._seat_kl_step(sums, cnts, seat)

    def _store_steps(self, store: RolloutStore, pd_chunks: List[torch.Tensor], as_chunks: List[torch.Tensor],
                     upd_rows: Optional[torch.Tensor], n_mb: int, act_fwd: Callable[..., Any],
                     seat: Dict[str, Dict[int, torch.Tensor]], filt: Optional[Dict[str, Dict[int, torch.Tensor]]]
                     ) -> Iterator[Tuple[UpdateChunk, Optional[StepDen], int, bool]]:
        """An epoch of the K > 1 update: its minibatches of K x --batch-size store rows (the K = 1 sampling and
        split: `batch_index_parts`), each with its share of the pre-deal and afterstate rows, as K chunks brought to the
        device one ahead (`ChunkLoader`); before a step's first chunk its denominators (`_step_den`) and under
        --target-kl its KL stop (`_kl_prepass`), after its last the per-seat KL logs."""
        k_roll = self.rollouts_per_update
        assert self._loader is not None
        parts = [p for p in store.batch_index_parts(self.batch_size * k_roll, self.priority_alpha, rows=upd_rows,
                                                    num_batches=None if upd_rows is None else n_mb) if p.numel()]
        reqs: List[Fields] = []
        plan: List[Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], List[Tuple[bool, bool]],
                         List[torch.Tensor]]] = []
        for j, big in enumerate(parts):
            subs = list(torch.tensor_split(big, k_roll))
            pd_j = pd_chunks[j] if j < len(pd_chunks) else None
            as_j = as_chunks[j] if j < len(as_chunks) else None
            pd_s: List[Optional[torch.Tensor]] = (list(torch.tensor_split(pd_j, k_roll)) if pd_j is not None
                                                  else [None] * k_roll)
            as_s: List[Optional[torch.Tensor]] = (list(torch.tensor_split(as_j, k_roll)) if as_j is not None
                                                  else [None] * k_roll)
            if self.target_kl > 0.0:
                reqs.extend(self._store_fields(store, sub, None, None, policy=True) for sub in subs)
            reqs.extend(self._store_fields(store, sub, pd_s[c], as_s[c]) for c, sub in enumerate(subs))
            plan.append((big, pd_j, as_j, [self._store_extras(store, pd_s[c], as_s[c]) for c in range(k_roll)],
                         [store.split_rows(sub)[2] for sub in subs]))
        chunks = self._loader.iterate(reqs)
        for big, pd_j, as_j, extras, dev_rows in plan:
            den = self._step_den(store, big, pd_j, as_j, filt)
            if self.target_kl > 0.0:
                self._kl_prepass(store, chunks, dev_rows, act_fwd, seat)
            for c in range(k_roll):
                yield (self._store_chunk(store, next(chunks), dev_rows[c], False, *extras[c]), den, c,
                       c == k_roll - 1)
            if self.target_kl <= 0.0:
                self._seat_kl_step(den.k3_sum, den.k3_cnt, seat)

    def _group_steps(self, pp: PlayPartition, parts: List[torch.Tensor], pd_chunks: List[torch.Tensor],
                     as_chunks: List[torch.Tensor], seat: Dict[str, Dict[int, torch.Tensor]],
                     filt: Optional[Dict[str, Dict[int, torch.Tensor]]]
                     ) -> Iterator[Tuple[UpdateChunk, Optional[StepDen], int, bool]]:
        """An epoch of the update with --level1-groups > 1: each minibatch of whole plays (`parts`, its decision rows)
        as groups of its plays, a group's decision, pre-deal and afterstate rows together, divided by the whole
        minibatch's counts (`_count_den`), so the groups' gradients add up to the ungrouped minibatch's."""
        assert self._row_plays is not None
        rp = self._row_plays.view(-1)
        is_us = cast(LadderNet, self.active_net).is_us

        def extra(obs: Optional[torch.Tensor], chunks: List[torch.Tensor], j: int, b: List[int]
                  ) -> Tuple[int, Optional[torch.Tensor], Optional[List[torch.Tensor]]]:
            if obs is None or j >= len(chunks) or not chunks[j].numel():
                return 0, None, None
            sel = chunks[j]
            return (int(sel.numel()), is_us(obs.index_select(0, sel)) if self.side_independent_update else None,
                    pp.group_rows(b, sel, untag(obs)[1]))

        for j, rows in enumerate(parts):
            if not rows.numel():
                raise RuntimeError(f"P67: minibatch {j} has no decision row")
            b = pp.group_bounds(j, rows, rp, self.level1_groups)
            pd_m, pd_us, pd_g = extra(self._pd_obs, pd_chunks, j, b)
            as_m, as_us, as_g = extra(self._as_obs, as_chunks, j, b)
            n = self.buffer.buffer_size * self.num_envs
            den = self._count_den(self.buffer.learner.view(n).index_select(0, rows) > 0.5,
                                  self.buffer.players.view(n).index_select(0, rows),
                                  lambda: self.buffer.advantages.view(n).index_select(0, rows),
                                  pd_m, pd_us, as_m, as_us, filt)
            last = len(b) - 2
            for g, batch in enumerate(self.buffer.get_batches(self.batch_size, parts=pp.group_rows(b, rows, rp))):
                ch = UpdateChunk(batch, run=(b[g], b[g + 1]))
                if pd_g is not None and self._pd_obs is not None and self._pd_tgt is not None:
                    ch.pd_obs, ch.pd_tgt = (t.index_select(0, pd_g[g]) for t in (self._pd_obs, self._pd_tgt))
                if as_g is not None and self._as_obs is not None and self._as_tgt is not None \
                        and self._as_kind is not None:
                    ch.as_obs, ch.as_tgt, ch.as_kind = (t.index_select(0, as_g[g]) for t in
                                                        (self._as_obs, self._as_tgt, self._as_kind))
                yield ch, den, g, g == last
            self._seat_kl_step(den.k3_sum, den.k3_cnt, seat)

    def train_step(self) -> Dict[str, float]:
        # --win-value-loss bce: the active network's forwards in the update give the win head's pre-tanh x (`_win_in`
        # makes it the logit 2x); every read outside the update -- rollouts, GAE, evals -- still sees tanh(x).
        with win_head_logits(self.active_net, self.win_bce):
            out = self._train_step()
        if self._collect_after > 0:
            # Compiling leaves reference cycles that hold its example inputs: ~3 GiB on the GPU for P67's level 1 (size S),
            # until Python next collects by itself. Collected after each of the first updates, where graphs compile.
            self._collect_after -= 1
            gc.collect()
        return out

    def _train_step(self) -> Dict[str, float]:
        self.active_net.train()
        if self.bf16_fp32_heads:
            for _net in (self.active_net, self.reference_net, self.teacher_net):
                if _net is not None:
                    set_on_every_copy(_net, "fp32_heads", True)     # a --ladder-side-nets copy reads its own

        total_loss_accum = 0.0
        policy_loss_accum = 0.0
        # The objective that is actually differentiated, and the KL regulariser's contribution to
        # it. `policy_loss` below reports only the PPO surrogate, so a regulariser that grows to
        # dominate the update leaves no trace in any logged series.
        policy_loss_total_accum = 0.0
        kl_term_accum = 0.0
        val_loss_accum = 0.0
        risk_loss_accum = 0.0
        kl_accum = 0.0
        entropy_accum = 0.0
        clip_frac_accum = 0.0
        # P15-X4b. The CE term's own magnitude and how much of the update it claims. Without
        # these the arm that collapsed at ~20M gave no warning: the first visible symptom was
        # kl_div reaching 30, by which point the policy had already gone. The share matters more
        # than the value, because gradients are globally norm-clipped -- a CE term that dominates
        # the raw gradient does not produce a larger step, it produces a step that is almost
        # entirely CE, crowding the advantage and value signals out of the update.
        search_ce_accum = 0.0
        search_ce_frac_accum = 0.0
        search_rows_accum = 0
        # How much of the search target lands OUTSIDE the legal mask. Inferred until now from the
        # size of search_ce (mask fill -1e9, so CE ~ 1e5 implies ~1e-4 of misplaced mass);
        # measured directly here, because the inference only works while the misplaced action is
        # illegal and says nothing about the legal-but-wrong case.
        search_illegal_mass_accum = 0.0      # worst single row in the iteration
        search_illegal_rows_accum = 0        # rows with any mass outside the mask
        search_rows_seen_accum = 0           # searched rows examined, for the rate
        # Entropy of the search target itself. Compare against `entropy`, the policy's own: the
        # decline's signature is policy entropy RISING, and whether the target's rises with it
        # decides whether the CE term is teaching that or merely failing to prevent it.
        search_target_entropy_accum = 0.0
        search_target_entropy_rows = 0
        # The two norms behind search_ce_grad_frac, kept separately. The ratio hides which side
        # moved, which is exactly what the open question turns on.
        ce_norm_accum = 0.0
        total_norm_accum = 0.0
        # Importance-ratio diagnostics. E3-32-30 went from healthy to NaN logits in one
        # iteration, and the stated cause -- exp() overflowing -- does not survive the
        # arithmetic: a log-prob is <= 0, so with the opening's measured -16.6 the exponent
        # reaches only ~16.6 and exp(16.6) is 1.6e7, far inside float32. The likelier path is a
        # large ratio meeting a NEGATIVE advantage, where PPO's min() selects the unclipped
        # branch and the gradient scales with the ratio; clip_grad_norm_ then turns an inf norm
        # into a zero scale and 0 * inf into NaN. These three separate the two stories.
        logratio_max_accum = -1e30      # before clamping, so the clamp cannot hide it
        old_lp_min_accum = 1e30         # how negative a stored log-prob actually gets
        ratio_negadv_max_accum = 0.0    # the dangerous combination, on its own
        num_updates = 0
        wolf_w_us, wolf_w_ussr = wolf_seat_weights(self.wolf_sp_ussr, self.wolf_power,
                                                   self.wolf_dead_zone, self.wolf_dead_zone_mode)
        # 3k: this update's per-seat entropy coefficients, as device scalars.
        ent_c_us = torch.tensor(self.ent_coef_seat[1], device=self.device)
        ent_c_ussr = torch.tensor(self.ent_coef_seat[-1], device=self.device)
        setup_c = self.setup_ent_coef
        _setup_slot_u = setup_phase_slot()
        # 3l: whether each seat is still updating its policy (1.0) or has been stopped (0.0), and
        # the per-seat approximate KL, accumulated on the device so the check costs no sync.
        seat_act = {1: torch.ones((), dtype=torch.float64, device=self.device),
                    -1: torch.ones((), dtype=torch.float64, device=self.device)}
        seat_kl_sum = {1: torch.zeros((), dtype=torch.float64, device=self.device),
                       -1: torch.zeros((), dtype=torch.float64, device=self.device)}
        seat_kl_cnt = {1: torch.zeros((), dtype=torch.float64, device=self.device),
                       -1: torch.zeros((), dtype=torch.float64, device=self.device)}
        seat_stopped = {1: torch.zeros((), dtype=torch.float64, device=self.device),
                        -1: torch.zeros((), dtype=torch.float64, device=self.device)}
        # Per-minibatch diagnostics accumulate ON THE DEVICE and are read once, after the loop.
        # Reading each with .item()/float()/bool() inside the loop forced ~14 CPU-GPU syncs per
        # minibatch, each stalling the queue until the GPU caught up
        # (research/log/training_throughput_cpu.md).
        def _z(v: float = 0.0) -> torch.Tensor:
            # float64, as the Python floats these replace were.
            return torch.full((), v, dtype=torch.float64, device=self.device)
        loss_t, policy_loss_t, policy_loss_total_t = _z(), _z(), _z()
        cf_loss_t = _z()
        val_loss_t, kl_t, entropy_t, clip_frac_t, risk_loss_t = _z(), _z(), _z(), _z(), _z()
        win_mse_t = _z()   # --win-value-loss bce: the decisions' squared error of tanh(z / 2), val_loss's MSE reading
        logratio_max_t, old_lp_min_t, ratio_negadv_max_t = _z(-1e30), _z(1e30), _z()
        lse_sum_t, lse_absmax_t, z_loss_t = _z(), _z(), _z()
        gap_loss_t, gap_frac_t = _z(), _z()
        za_loss_t = _z()
        hl2_t = _z()
        # With an opponent: the learner's own rows per seat -- (count, clipped, KL to pi_ref, entropy) -- so the
        # logged clip fraction, KL and entropy never average in the opponent's rows (stored for GAE, never trained).
        _seat_diag = self.has_opponent
        seat_rows_t = {1: _z(), -1: _z()}
        seat_clip_t = {1: _z(), -1: _z()}
        seat_klref_t = {1: _z(), -1: _z()}
        seat_ent_t = {1: _z(), -1: _z()}
        # --adv-filter-quantile: per seat, the sums over minibatches of the share of its eligible learner rows the filter
        # kept and of the kept rows' mean |A|, and the minibatches with any eligible row of that seat.
        _filt_on = self.adv_filter_quantile > 0.0
        filt_frac_t = {1: _z(), -1: _z()}
        filt_abs_t = {1: _z(), -1: _z()}
        filt_n_t = {1: _z(), -1: _z()}
        filt_abs_n_t = {1: _z(), -1: _z()}

        # pi_ref's log-probabilities over the whole buffer, once. pi_ref is frozen for the whole
        # update (it is refreshed after train_step, in train_iteration) and always in eval mode,
        # and the rollout data does not change across epochs -- so recomputing them for every
        # minibatch of every epoch did num_epochs times the work for the same numbers. Chunked at
        # the minibatch size, so each forward has the shape the per-minibatch one had.
        _ref_fwd = self._update_net(self.reference_net)
        _act_fwd = self._update_net(self.active_net)
        # --rollouts-per-update K > 1: the K rollouts' rows wait in the store on the host (their pre-deal and afterstate
        # rows with targets built rollout by rollout, `_stash_rollout`); the passes over every row run on it in chunks
        # and each minibatch is read a chunk at a time (`_store_steps`). K = 1: the device buffer, as before.
        _store = self._store if self.rollouts_per_update > 1 else None
        _upd_rows: Optional[torch.Tensor] = None
        old_lp_amp_all: Optional[torch.Tensor] = None
        teacher_log_p_all: Optional[torch.Tensor] = None
        _as_kind_all: Optional[torch.Tensor] = None
        if _store is not None:
            _n_all = _store.rows
            if self.update_learner_rows_only:
                _upd_rows = _store.flat("learner") > 0.5
            self._store_passes(_store, _upd_rows, _ref_fwd, _act_fwd)
            ref_log_p_all = _store.ref_log_p
            old_lp_amp_all = _store.old_log_p_amp
            self._pd_obs = self._pd_tgt = None
            self._pd_prior = None
            self._as_obs = self._as_tgt = self._as_kind = None
            self._as_prior = None
            _pd_rows = 0 if _store.pd_tgt is None else int(_store.pd_tgt.shape[0])
            _as_rows_n = 0 if _store.as_tgt is None else int(_store.as_tgt.shape[0])
            _as_kind_all = _store.as_kind
        else:
            _n_all = self.buffer.buffer_size * self.num_envs
            _all_obs = self.buffer.obs.view(_n_all, self.buffer.obs_dim)
            _all_masks = self.buffer.masks.view(_n_all, self.buffer.action_dim)
            if self.side_independent_update:
                self._check_side_rows()
            # --update-learner-rows-only: the rows the update reads (the learner's), and the passes over the whole buffer
            # below evaluated on those rows only (the others are never gathered: no minibatch holds them).
            _upd_idx: Optional[torch.Tensor] = None
            if self.update_learner_rows_only:
                _upd_rows = self.buffer.learner.view(_n_all) > 0.5
                _upd_idx = torch.nonzero(_upd_rows).squeeze(1)

            def _rows_pass(f: Callable[[Any], torch.Tensor], tail: Tuple[int, ...]) -> torch.Tensor:
                """`f(sel)` over the buffer in --batch-size chunks (`sel` a slice, or an index tensor of the update's rows),
                as one (rows, *tail) tensor indexed by buffer row; rows the update does not read stay 0."""
                if _upd_idx is None:
                    return torch.cat([f(slice(i, i + self.batch_size)) for i in range(0, _n_all, self.batch_size)])
                full = torch.zeros((_n_all, *tail), device=self.device)
                n_sel = int(_upd_idx.numel())
                if n_sel:
                    full.index_copy_(0, _upd_idx, torch.cat([f(_upd_idx[i:i + self.batch_size])
                                                             for i in range(0, n_sel, self.batch_size)]).float())
                return full

            with torch.no_grad(), self._amp():
                if self.two_level:
                    # P67: pi_ref reads its own level 1, once a play of each chunk (the plays cut by a chunk boundary
                    # twice), on the plays' level-1 observations.
                    ref_log_p_all = _rows_pass(lambda sel: F.log_softmax(_ref_fwd(
                        self._rows_with_own_kept(self.reference_net, _all_obs[sel], sel), _all_masks[sel])[0].float(),
                        dim=-1), (self.buffer.action_dim,))
                elif self.temp_pairs is None:
                    ref_log_p_all = _rows_pass(lambda sel: F.log_softmax(
                        _ref_fwd(_all_obs[sel], _all_masks[sel])[0].float(), dim=-1), (self.buffer.action_dim,))
                else:
                    # P64: pi_ref at each row's temperature, as the policy is read there.
                    assert self._row_temp is not None
                    _all_temp = self._row_temp.view(_n_all, 1)
                    ref_log_p_all = _rows_pass(lambda sel: F.log_softmax(
                        _ref_fwd(_all_obs[sel], _all_masks[sel])[0].float() / _all_temp[sel], dim=-1),
                        (self.buffer.action_dim,))

            # Audit M-7: under --update-bf16 the new log-probs come from a bf16 forward, so the old ones are taken from the
            # same forward of the same (not yet updated) network, once, rather than from the fp32 rollout: otherwise the
            # precision gap alone moves the ratio before any step. The learner's stored log-prob is the active network's
            # own at temperature 1 (the floor stores log pi too), so it is replaced on learner rows only; other rows keep
            # theirs (an opponent's, never in the policy loss). Off by default, which leaves the stored log-probs as they
            # are.
            if self.update_bf16:
                _all_acts = self.buffer.actions.view(_n_all)
                # Fix verification V-6.1 (2026-11-22): in eval mode, as the rollout that sampled the actions ran -- the old
                # log-probs are the behaviour policy's. In train mode every dropout layer drew a mask of its own here (one
                # no minibatch shares) and moved torch's global stream, which the rollout samples from.
                self.active_net.eval()
                try:
                    with torch.no_grad(), self._amp():
                        old_lp_amp_all = _rows_pass(lambda sel: F.log_softmax(
                            _act_fwd(_all_obs[sel], _all_masks[sel])[0].float(), dim=-1)
                            .gather(1, _all_acts[sel].unsqueeze(1)).squeeze(1), ())
                finally:
                    self.active_net.train()

            if self.teacher_net is not None:
                _teach_fwd = self._update_net(self.teacher_net)
                with torch.no_grad():
                    teacher_log_p_all = _rows_pass(lambda sel: F.log_softmax(
                        _teach_fwd(_all_obs[sel], _all_masks[sel])[0], dim=-1), (self.buffer.action_dim,))
            self._build_predeal_targets()
            # The afterstate rows of this rollout with their targets (the pre-deal rule, one side each).
            self._as_obs = self._as_tgt = self._as_kind = None
            self._as_prior = None
            if self._as_rows:
                _rows, self._as_rows = self._as_rows, []
                self._as_obs, self._as_tgt, self._as_kind, self._as_prior = build_afterstate_targets(
                    _rows, self.buffer.players.cpu().numpy(), self.buffer.dones.cpu().numpy() > 0.5,
                    self.buffer.rewards.float().cpu().numpy(), self.buffer.returns_win.float().cpu().numpy(),
                    self.buffer.learner.float().cpu().numpy() > 0.5, self.device, self._learner_seat_rows,
                    side_rewards=self.buffer.side_rewards, cut_boot=self._cut_win if self.explore_cut else None)
            _pd_rows = 0 if self._pd_tgt is None else int(self._pd_tgt.shape[0])
            _as_rows_n = 0 if self._as_tgt is None else int(self._as_tgt.shape[0])
            _as_kind_all = self._as_kind
        teacher_kl_t, teacher_rows_t = _z(), _z()
        pd_loss_t, pd_batches, _pd_step = _z(), 0, -1
        # The rows trained on, by kind (the capture's afterstate/rows_* count what was recorded; under
        # --afterstate-advantage the before-roll rows wait on a die and are never trained on).
        _as_trained = ([0] * len(AFTERSTATE_KINDS) if _as_kind_all is None else
                       [int(c) for c in torch.bincount(_as_kind_all.detach().cpu(), minlength=len(AFTERSTATE_KINDS))])
        as_se_kind = torch.zeros(len(AFTERSTATE_KINDS), device=self.device)
        as_n_kind = torch.zeros(len(AFTERSTATE_KINDS), device=self.device)
        sg_added = self._ingest_searched_games()
        sg_loss_t, sg_batches = _z(), 0
        # P59's opponent heads: each buffer row's targets, and the sums their logs are read from.
        _opp_t = self._opp_targets.tensors(self.device) if self._opp_targets is not None else None
        _opp_sums: Dict[str, torch.Tensor] = {}
        # K x --batch-size rows an optimiser step (K = 1: --batch-size), so as many steps an epoch as with K = 1.
        _n_mb = max(1, -(-_n_all // (self.batch_size * self.rollouts_per_update)))
        _idx_dev = self.device if _store is None else torch.device("cpu")
        _seat_state = {"act": seat_act, "kl_sum": seat_kl_sum, "kl_cnt": seat_kl_cnt, "stopped": seat_stopped}
        # P64, per pair over the update's learner rows: the approximate KL from the rollout policy (at the row's
        # temperature), the KL to pi_ref, the win value's squared error, the entropy at 1 and at the row's temperature,
        # and the rows; and the entropy at the row's temperature over every minibatch.
        pair_upd = (torch.zeros((8, len(self.temp_pairs)), dtype=torch.float64, device=self.device)
                    if self.temp_pairs is not None else None)
        # P64 3c --policy-temp1-only: the policy rows (sampled at 1) over the update, and their clip fraction.
        pol_rows_t, pol_all_t, pol_clip_t = _z(), _z(), _z()
        entropy_tempered_t = _z()
        _filt = {"frac": filt_frac_t, "n": filt_n_t, "abs": filt_abs_t, "abs_n": filt_abs_n_t}

        def _steps(_pd_chunks: List[torch.Tensor], _as_chunks: List[torch.Tensor]
                   ) -> Iterator[Tuple[UpdateChunk, Optional[StepDen], int, bool]]:
            """The update's chunks in order: (chunk, the step's denominators, its index in the step, whether it is the
            step's last). K = 1: each minibatch of get_batches is a step of one chunk, as before."""
            if _pp is not None and self.level1_groups > 1:
                assert _play_parts is not None
                yield from self._group_steps(_pp, _play_parts, _pd_chunks, _as_chunks, _seat_state,
                                             _filt if _filt_on else None)
                return
            if _store is None:
                for _b in self.buffer.get_batches(self.batch_size, self.priority_alpha, rows=_upd_rows,
                                                  num_batches=None if _upd_rows is None else _n_mb,
                                                  parts=_play_parts):
                    yield UpdateChunk(_b), None, 0, True
                return
            yield from self._store_steps(_store, _pd_chunks, _as_chunks, _upd_rows, _n_mb, _act_fwd, _seat_state,
                                         _filt if _filt_on else None)


        for _ in range(self.num_epochs):
            # Each minibatch of an epoch takes its share of the pre-deal rows, each row once an epoch.
            _pd_chunks: List[torch.Tensor] = (
                list(torch.tensor_split(torch.randperm(_pd_rows, device=_idx_dev), _n_mb)) if _pd_rows else [])
            _as_chunks: List[torch.Tensor] = (
                list(torch.tensor_split(torch.randperm(_as_rows_n, device=_idx_dev), _n_mb)) if _as_rows_n else [])
            # P67: minibatches of whole plays, shuffled by play; each play's afterstate and pre-deal rows in its play's.
            _pp: Optional[PlayPartition] = None
            _play_parts: Optional[List[torch.Tensor]] = None
            if self.two_level:
                assert self._row_plays is not None and self._play_obs is not None
                _rp = self._row_plays.view(-1)
                _pp = partition_plays(_rp, int(self._play_obs.shape[0]), self.batch_size)
                if _pp.n != _n_mb:
                    raise RuntimeError(f"P67: {_pp.n} play minibatches against {_n_mb} row minibatches")
                _play_parts = _pp.chunks_of(_rp)
                _pd_chunks = _pp.chunks_of(untag(self._pd_obs)[1]) if _pd_rows and self._pd_obs is not None else []
                _as_chunks = _pp.chunks_of(untag(self._as_obs)[1]) if _as_rows_n and self._as_obs is not None else []
            _mb = 0
            # One optimiser step per minibatch: its gradient accumulated over the step's chunks (K = 1: one) before it.
            for _chunk, _den, _ci, _last in _steps(_pd_chunks, _as_chunks):
                (b_obs, b_mask, b_act, b_old_lp, b_adv, b_ret_win, b_ret_vp,
                 b_defcon_risk, b_learner, b_search_pi, b_has_search,
                 b_players, b_idx) = _chunk.batch
                # P64: each row's temperature (its log-probabilities are read at it) and its value inputs after the
                # observation (the value heads read them; every other reader of b_obs takes the observation alone).
                b_temp: Optional[torch.Tensor] = None
                b_pair: Optional[torch.Tensor] = None
                b_obs_in = b_obs
                # P67: this minibatch's plays through level 1, once each, with gradient; every row of the minibatch reads
                # its play's output from it (`_tl_in`).
                _tl_in: Callable[[torch.Tensor], torch.Tensor] = lambda _t: _t     # noqa: E731
                if _pp is not None:
                    assert self._row_plays is not None
                    _tl_in = self._minibatch_kept(_pp, _mb, _chunk.run)
                    assert self._row_age is not None
                    b_obs_in = _tl_in(tag(b_obs, self._row_plays.view(-1).index_select(0, b_idx),
                                          self._row_age.view(-1, AGE_WIDTH).index_select(0, b_idx)))
                if self.temp_pairs is not None:
                    assert self._row_temp is not None and self._row_vin is not None and self._row_pair is not None
                    b_temp = self._row_temp.view(-1).index_select(0, b_idx)
                    b_pair = self._row_pair.view(-1).index_select(0, b_idx)
                    b_obs_in = with_value_inputs(b_obs, self._row_vin.view(-1, 2).index_select(0, b_idx))
                # P64 3c --policy-temp1-only: the rows the policy terms read (sampled at temperature 1); None: every row.
                b_t1: Optional[torch.Tensor] = None
                if self.policy_temp1_only:
                    assert b_temp is not None
                    b_t1 = b_temp == 1.0
                if _ci == 0:
                    self.optimizer.zero_grad()
                if old_lp_amp_all is not None and _den is None:
                    b_old_lp = torch.where(b_learner > 0.5, old_lp_amp_all.index_select(0, b_idx).to(b_old_lp.dtype),
                                           b_old_lp)
                use_risk = self.defcon_coef > 0.0
                cur_value_logits = None
                with self._amp():
                    if use_risk:
                        forward_with_risk = self._update_method(self.active_net, "forward_with_risk")
                        cur_logits, cur_v_win, cur_v_vp, cur_risk = forward_with_risk(b_obs_in, b_mask)
                        cur_risk = cur_risk.squeeze(-1)
                    elif getattr(self.active_net, "categorical_value", False):
                        # One backbone pass for the policy, both scalars and the value logits the
                        # cross-entropy needs; re-running the trunk for the logits would double the
                        # cost of every update.
                        forward_with_value_logits = self._update_method(
                            self.active_net, "forward_with_value_logits")
                        cur_logits, cur_v_win, cur_v_vp, cur_value_logits = (
                            forward_with_value_logits(b_obs_in, b_mask))
                        cur_risk = None
                    else:
                        cur_logits, cur_v_win, cur_v_vp = _act_fwd(b_obs_in, b_mask)
                        cur_risk = None
                if self.update_bf16:
                    cur_logits, cur_v_win, cur_v_vp = cur_logits.float(), cur_v_win.float(), cur_v_vp.float()
                    cur_risk = None if cur_risk is None else cur_risk.float()
                    cur_value_logits = None if cur_value_logits is None else cur_value_logits.float()
                # v_win, or under --win-value-loss bce the logit of p(win): every win-value term below reads it so.
                cur_v_win = self._win_in(cur_v_win.squeeze(-1))
                # --side-independent-update: (US, USSR) row masks; every loss below is then each side's own mean.
                _sides = self._side_rows(b_obs)
                if self.gain_learned and self._prior_beta_rows is not None:
                    _b = self._prior_beta_rows.view(-1).index_select(0, b_idx)
                    _g = self._prior_base_rows.view(-1).index_select(0, b_idx) \
                        if self._prior_base_rows is not None else torch.zeros_like(_b)
                    _has = _b != 0
                    _gi = torch.nonzero(_has).squeeze(-1)
                    if _gi.numel():
                        # the head on the rows with a prior only: an extra pass of the trunk, with gradient
                        # Under the update's autocast like the trunk pass it corrects (audit M-7).
                        with self._amp():
                            _gh = self._gain_head(b_obs.index_select(0, _gi))
                        _g = _g.index_add(0, _gi, _gh.to(_g.dtype))
                    cur_v_win = self._win_prior(cur_v_win, _g * _b, _has)
                elif self.critic_prior and self._prior_rows is not None:
                    cur_v_win = self._win_prior(cur_v_win, self._prior_rows.view(-1).index_select(0, b_idx))
                cur_v_vp = cur_v_vp.squeeze(-1)

                # validate_args=False: the logits come straight from the network, and validation ran a
                # support check that forced a CPU-GPU sync on every minibatch -- ~17% of the update
                # (research/log/training_throughput_cpu.md). The distribution itself is unchanged.
                cur_dist = torch.distributions.Categorical(logits=cur_logits, validate_args=False)
                # P64: the surrogate, the KL stop and the KL to pi_ref read each row's policy at its temperature
                # (`_kl_logits`); the entropy bonus, the logit level and the zero-avoiding term stay at temperature 1.
                # A set whose every temperature is 1 ("1.0,1.0:1") divides by nothing: x / 1 is exact, but the extra node
                # would reorder how autograd sums the logits' gradient, and that set is today's update bit for bit.
                _kl_logits = cur_logits
                cur_entropy_t: Optional[torch.Tensor] = None
                if b_temp is not None and self.temp_pairs is not None and not self.temp_pairs.trivial:
                    _kl_logits = cur_logits / b_temp.unsqueeze(1).to(cur_logits.dtype)
                    _dist_t = torch.distributions.Categorical(logits=_kl_logits, validate_args=False)
                    cur_lp = _dist_t.log_prob(b_act)
                    cur_entropy_t = _dist_t.entropy()
                else:
                    cur_lp = cur_dist.log_prob(b_act)
                cur_entropy = cur_dist.entropy()
                if b_temp is not None and cur_entropy_t is None:
                    cur_entropy_t = cur_entropy
                # Masked with the policy loss below; the KL to pi_ref is deliberately
                # left over the whole batch, for broader state coverage.

                # Bound the exponent before exp(). The log-ratio is unbounded below by the
                # stored log-prob: an action the policy assigned ~6e-8 -- which is exactly what
                # --setup-explore-frac forces, since the opening carries a 16.56 logit gap --
                # gives old_lp near -16.6, and a modest shift then overflows exp() to inf.
                # Clipping the ratio afterwards does not help, because inf survives clamp and
                # inf * advantage is NaN. E3-32-30 died this way at 53.7M steps with every
                # instrument healthy in the iteration before: AUC 0.781, entropy 1.04, KL 0.126.
                #
                # +-20 is far outside the PPO clip range, so this changes nothing a healthy
                # update would have done -- it only stops an overflow becoming NaN.
                log_ratio = cur_lp - b_old_lp
                ratio = torch.exp(torch.clamp(log_ratio, -20.0, 20.0))
                with torch.no_grad():
                    logratio_max_t = torch.maximum(logratio_max_t, log_ratio.max().double())
                    old_lp_min_t = torch.minimum(old_lp_min_t, b_old_lp.min().double())
                    ratio_negadv_max_t = torch.maximum(
                        ratio_negadv_max_t,
                        torch.where(b_adv < 0, ratio, torch.zeros_like(ratio)).max().double())
                with torch.no_grad():
                    # 3l: each seat's approximate KL from the rollout policy on this minibatch,
                    # measured before the step; stopping applies from this minibatch on.
                    _k3 = ((ratio - 1.0) - torch.clamp(log_ratio, -20.0, 20.0)).double()
                    _own_b = b_learner > 0.5
                    if b_t1 is not None:
                        # P64 3c: the stop measures the rows the surrogate reads.
                        _own_b = _own_b & b_t1
                    if self.setup_mc_credit:
                        # Setup placements are not in this surrogate (they train in
                        # _setup_mc_update), so they are not in its KL either. A scripted one
                        # (--setup-script-frac) has log-prob near -18 and would swamp the statistic.
                        _own_b = _own_b & (b_obs[:, setup_phase_slot()] >= (0.5 / 6.0))
                    for _code in (1, -1):
                        _sel = (_own_b & (b_players == _code)).double()
                        _cnt = _sel.sum()
                        if _den is not None:
                            # K > 1: the step's KL over its whole minibatch -- the stop decided before its first chunk
                            # (`_kl_prepass`), or without --target-kl gathered here and read after its last.
                            if self.target_kl <= 0.0:
                                _den.k3_sum[_code] += (_k3 * _sel).sum()
                                _den.k3_cnt[_code] += _cnt
                            continue
                        _has = (_cnt > 0).double()
                        _kl_s = (_k3 * _sel).sum() / _cnt.clamp(min=1.0)
                        seat_kl_sum[_code] += _kl_s * _has
                        seat_kl_cnt[_code] += _has
                        if self.target_kl > 0.0:
                            _over = ((_kl_s > self.target_kl) & (_cnt > 0)).double()
                            seat_act[_code] = seat_act[_code] * (1.0 - _over)
                            seat_stopped[_code] += 1.0 - seat_act[_code]
                surr1 = ratio * b_adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * b_adv
                surrogate = -torch.min(surr1, surr2)
                if self._behaviour_w is not None:
                    # P31 1a: the floor's importance weight pi_old / mu, outside the clip.
                    surrogate = surrogate * self._behaviour_w.index_select(0, b_idx)
                if self.wolf_seat_weight:
                    # WoLF: the winning seat's surrogate is scaled down and the losing seat's
                    # up (see wolf_seat_weights). Only the surrogate; see __init__.
                    surrogate = surrogate * wolf_sample_weights(
                        b_players, wolf_w_us, wolf_w_ussr).to(surrogate.dtype)
                # A frozen opponent's actions are part of the environment, not of the policy
                # being trained: they are stored so GAE stays a recursion over consecutive
                # steps, but they must not pull on the policy. Without a pool this is all ones
                # and the expression reduces to the plain mean.
                keep = b_learner > 0.5
                if b_t1 is not None:
                    keep = keep & b_t1                       # P64 3c: the surrogate on the temperature-1 rows only
                if self.setup_mc_credit:
                    # Setup placements take their credit from the game result instead
                    # (_setup_mc_update); the lambda-return reaching them is the critic's.
                    keep = keep & (b_obs[:, setup_phase_slot()] >= (0.5 / 6.0))
                _keep_pre = keep
                # The thresholds over this minibatch's rows, or under K > 1 over the step's whole minibatch.
                if (self.adv_filter_quantile > 0.0 and surrogate.numel() > 1) if _den is None else _den.filter_on:
                    keep, _ = self._adv_filter(keep, b_adv, b_players, _sides, b_has_search,
                                               None if _den is None else _den.thr)
                if _filt_on and _den is None:
                    self._filter_stats(_keep_pre, keep, b_adv, b_players, _filt)
                # Mean over the kept samples as sum / count, which needs no host round trip; with
                # nothing kept it is 0, as before.
                _keep_f = keep.to(surrogate.dtype)
                if _sides is not None:
                    _surr = surrogate
                    if self.target_kl > 0.0:
                        _surr = surrogate * torch.where(b_players == 1, seat_act[1], seat_act[-1]).to(surrogate.dtype)
                    ppo_loss = side_mean(_surr, _keep_f, _sides, None if _den is None else _den.side_keep)
                elif self.target_kl > 0.0:
                    # A stopped seat's samples leave the numerator only: the denominator stays the
                    # full count, so stopping one seat does not speed up the other.
                    _seat_w = torch.where(b_players == 1, seat_act[1], seat_act[-1]).to(surrogate.dtype)
                    ppo_loss = ((surrogate * _keep_f * _seat_w).sum()
                                / (_keep_f.sum().clamp(min=1.0) if _den is None else _den.keep))
                else:
                    ppo_loss = (surrogate * _keep_f).sum() / (_keep_f.sum().clamp(min=1.0) if _den is None
                                                              else _den.keep)

                with torch.no_grad():
                    _clipped = (ratio < 1.0 - self.clip_eps) | (ratio > 1.0 + self.clip_eps)
                    clip_frac_t += rows_mean(_clipped.float(), _den)
                    if b_t1 is not None:
                        _pr = (b_t1 & (b_learner > 0.5)).double()
                        pol_rows_t += _pr.sum()
                        pol_all_t += float(_pr.numel())
                        pol_clip_t += (_clipped.double() * _pr).sum()

                ref_log_p = ref_log_p_all.index_select(0, b_idx) if _chunk.ref_log_p is None else _chunk.ref_log_p

                cur_p = F.softmax(_kl_logits, dim=-1)
                cur_log_p = F.log_softmax(_kl_logits, dim=-1)
                kl_per = torch.sum(cur_p * (cur_log_p - ref_log_p), dim=-1)
                kl_div = rows_mean(kl_per, _den)

                # Entropy over the learner's own actions only, for the same reason as the
                # surrogate: an entropy bonus on a frozen opponent's choices would push
                # the learner's policy toward states it did not choose to be in.
                _own_f = (b_learner > 0.5).to(cur_entropy.dtype)
                if b_t1 is not None:
                    # P64 3c: the entropy bonus and the zero-avoiding term on the temperature-1 rows, their means too.
                    _own_f = _own_f * b_t1.to(_own_f.dtype)
                _own_n = _own_f.sum().clamp(min=1.0) if _den is None else _den.own
                # The entropy the bonus rewards: raw, or as a fraction of each decision's maximum.
                # The logged entropy stays raw (cur_entropy.mean() below).
                ent_b = bonus_entropy(cur_entropy, b_mask, self.entropy_normalize)
                own_entropy = (ent_b * _own_f).sum() / _own_n
                # P15-X4b: pull the policy toward the searcher, on searched decisions only.
                # Soft cross-entropy against the visit distribution.
                #
                # The target is SUPPOSED to be zero outside the legal set, and this comment used
                # to assert it was. It is not. With the mask fill at -1e9, target mass e on a
                # masked action contributes e * 1e9 to the CE, and search_ce is observed above
                # 100 -- impossible for a 212-way softmax, whose maximum is log(212) = 5.36 -- in
                # about a third of iterations on every search arm measured, implying ~1e-4 of the
                # target sitting outside the legal set.
                #
                # Training is not visibly harmed: the CE gradient is (pi - p_target), so a masked
                # action contributes ~1e-4 and search_ce_grad_frac stays flat through the spikes.
                # What it costs is the METRIC -- a third of the rows are unusable -- and what it
                # warns about is worse: mass landing on the wrong action is only detectable when
                # the wrong action happens to be illegal. The same misalignment placing mass on a
                # LEGAL wrong action would be silent, which is exactly how the earlier
                # search-target off-by-one survived.
                #
                # So measure it rather than infer it from the loss magnitude. This is a
                # diagnostic only; the loss is deliberately left alone, because changing it would
                # change the experiment for arms in flight.
                search_ce = cur_logits.sum() * 0.0
                if self.search_ce_coef > 0.0 and bool((b_has_search > 0.5).any()):
                    sel = b_has_search > 0.5
                    if _sides is not None:
                        # Rows without a target hold an all-zero one, so they add exactly 0 before the weights.
                        search_ce = side_mean(-(b_search_pi * cur_log_p).sum(dim=-1), sel.to(cur_log_p.dtype), _sides)
                    else:
                        search_ce = -(b_search_pi[sel] * cur_log_p[sel]).sum(dim=-1).mean()
                    with torch.no_grad():
                        # Entropy of the TARGET, which is the one quantity that separates two
                        # readings of the decline. Its signature is policy entropy RISING while
                        # strength falls, which is backwards for a policy that is merely
                        # over-sharpening. One explanation is a feedback loop: if the searcher's
                        # visit distribution flattens -- because the network guiding it has
                        # weakened, or because the positions reached are less decisive -- then
                        # the CE term is actively TEACHING the policy to be flatter, which
                        # weakens it further. If that is what happens, target entropy rises
                        # before or with policy entropy. If target entropy stays flat while the
                        # policy's rises, the CE term is not the thing doing it and the loop is
                        # dead as an explanation.
                        _t = b_search_pi[sel].clamp_min(1e-12)
                        _tent = -(b_search_pi[sel] * _t.log()).sum(dim=-1)
                        search_target_entropy_accum += float(_tent.mean())
                        search_target_entropy_rows += 1
                        _legal = b_mask[sel].bool()
                        _illegal_mass = (b_search_pi[sel] * (~_legal).to(b_search_pi.dtype))
                        _row = _illegal_mass.sum(dim=-1)
                        search_illegal_mass_accum = max(
                            search_illegal_mass_accum, float(_row.max()))
                        search_illegal_rows_accum += int((_row > 1e-9).sum())
                        search_rows_seen_accum += int(_row.numel())

                kl_term = kl_div
                # P64 3c: the KL to pi_ref over the temperature-1 rows only (each side's under the side-independent
                # update, below); None: every row of the minibatch.
                _kl_w = None if b_t1 is None else b_t1.to(kl_per.dtype)
                if _kl_w is not None:
                    kl_term = side_mean(kl_per, _kl_w, None)
                ent_term = own_entropy
                if self.wolf_seat_weight and self.wolf_scope == "policy":
                    # WoLF as a per-seat learning rate: the entropy bonus and the KL to pi_ref are
                    # scaled with the surrogate, so a seat's own balance between them is unchanged
                    # and only its speed is. The logged kl_div and entropy stay unweighted.
                    _w = wolf_sample_weights(b_players, wolf_w_us, wolf_w_ussr).to(kl_per.dtype)
                    kl_term = (kl_per * _w).mean()
                    ent_term = (ent_b * _w * _own_f).sum() / _own_n
                ent_loss = self.ent_coef * ent_term
                if self.target_kl > 0.0:
                    _sw = torch.where(b_players == 1, seat_act[1], seat_act[-1]).to(kl_per.dtype)
                    kl_term = rows_mean(kl_per * _sw, _den) if _kl_w is None else side_mean(kl_per * _sw, _kl_w, None)
                    ent_term = (ent_b * _own_f * _sw).sum() / _own_n
                    ent_loss = self.ent_coef * ent_term
                if self.entropy_ceiling > 0.0:
                    _c = torch.where(b_players == 1, ent_c_us, ent_c_ussr).to(cur_entropy.dtype)
                    _ew = _own_f
                    if self.target_kl > 0.0:
                        _ew = _own_f * torch.where(b_players == 1, seat_act[1],
                                                   seat_act[-1]).to(cur_entropy.dtype)
                    ent_loss = (ent_b * _ew * _c).sum() / _own_n
                if setup_c > 0.0:
                    # The setup floor's bonus: raw entropy (the floor is in nats), learner's setup
                    # placements only, normalised per learner decision like the ordinary bonus.
                    _setup_f = (b_obs[:, _setup_slot_u] < (0.5 / 6.0)).to(cur_entropy.dtype) * _own_f
                    ent_loss = ent_loss + setup_c * (cur_entropy * _setup_f).sum() / _own_n
                if _sides is not None:
                    # The same terms, each a mean over one side's rows (KL to pi_ref over all of them, the bonuses
                    # over its learner rows), summed over the sides. A stopped seat (--target-kl) weighs 0.
                    _sa = (torch.where(b_players == 1, seat_act[1], seat_act[-1]).to(kl_per.dtype)
                           if self.target_kl > 0.0 else torch.ones_like(kl_per))
                    kl_term = side_mean(kl_per * _sa, torch.ones_like(kl_per) if _kl_w is None else _kl_w, _sides,
                                        None if _den is None else _den.side_rows)
                    _c = (torch.where(b_players == 1, ent_c_us, ent_c_ussr).to(cur_entropy.dtype)
                          if self.entropy_ceiling > 0.0 else self.ent_coef)
                    ent_loss = side_mean(ent_b * _c * _sa, _own_f, _sides, None if _den is None else _den.side_own)
                    if setup_c > 0.0:
                        _setup_fs = (b_obs[:, _setup_slot_u] < (0.5 / 6.0)).to(cur_entropy.dtype)
                        ent_loss = ent_loss + setup_c * side_mean(cur_entropy * _setup_fs, _own_f, _sides,
                                                                  None if _den is None else _den.side_own)
                policy_loss = (ppo_loss + self.eta * kl_term - ent_loss
                               + self.search_ce_coef * search_ce)
                if teacher_log_p_all is not None:
                    _t_rows = b_learner > 0.5
                    if self.teacher_seat != 0:
                        _t_rows = _t_rows & (b_players == self.teacher_seat)
                    if _sides is not None:
                        _t_parts = [teacher_kl(cur_log_p, teacher_log_p_all.index_select(0, b_idx), _t_rows & (_f > 0.5))
                                    for _f in _sides]
                        _t_kl, _t_n = _t_parts[0][0] + _t_parts[1][0], _t_parts[0][1] + _t_parts[1][1]
                    else:
                        _t_kl, _t_n = teacher_kl(cur_log_p, teacher_log_p_all.index_select(0, b_idx),
                                                 _t_rows)
                    policy_loss = policy_loss + self.teacher_coef * _t_kl
                    teacher_kl_t += _t_kl.detach().double()
                    teacher_rows_t += _t_n.detach().double()
                if self._cf_has is not None and self._cf_adv is not None and self.mode_cf_coef > 0.0:
                    # P31 1c: the all-options term, -c * sum_a pi(a) * (Q(a) - Q(taken)), on the
                    # minibatch's priced rows only (no host sync: an empty selection adds zero).
                    _cf_a, _cf_h = self._cf_adv.index_select(0, b_idx), self._cf_has.index_select(0, b_idx)
                    if _sides is not None:
                        _cf_loss = sum((mode_cf_loss(cur_logits, _cf_a, _cf_h * _f.to(_cf_h.dtype)) for _f in _sides),
                                       cur_logits.new_zeros(()))
                    else:
                        _cf_loss = mode_cf_loss(cur_logits, _cf_a, _cf_h)
                    policy_loss = policy_loss + self.mode_cf_coef * _cf_loss
                    cf_loss_t += _cf_loss.detach()
                # The log-normaliser over the legal actions (masked logits are -1e9, so they add
                # exactly nothing): the level the z-loss holds down.
                lse = torch.logsumexp(cur_logits.float(), dim=-1)
                if self.z_loss_coef > 0.0:
                    z_loss = self.z_loss_coef * (rows_mean(lse * lse, _den) if _sides is None
                                                 else side_mean(lse * lse, torch.ones_like(lse), _sides,
                                                                None if _den is None else _den.side_rows))
                    policy_loss = policy_loss + z_loss
                    z_loss_t += z_loss.detach()
                if self.logit_gap_coef > 0.0:
                    _legal = b_mask.bool()
                    _z_f = cur_logits.float()
                    _top = _z_f.masked_fill(~_legal, float("-inf")).amax(dim=-1, keepdim=True)
                    _top = torch.where(torch.isfinite(_top), _top, torch.zeros_like(_top))
                    _excess = torch.relu((_top - _z_f) - self.logit_gap) * _legal.to(_z_f.dtype)
                    _n_legal = _legal.sum(dim=-1).clamp(min=1).to(_z_f.dtype)
                    _gap_row = (_excess * _excess).sum(dim=-1) / _n_legal
                    _gap_loss = _gap_row.mean() if _sides is None else side_mean(_gap_row, torch.ones_like(_gap_row),
                                                                                 _sides)
                    policy_loss = policy_loss + self.logit_gap_coef * _gap_loss
                    with torch.no_grad():
                        gap_loss_t += _gap_loss.detach().double()
                        gap_frac_t += ((_excess > 0).sum().double()
                                       / _legal.sum().clamp(min=1).double())
                if self.zero_avoid_coef > 0.0:
                    _za_loss = self._zero_avoid_term(cur_logits, b_mask, _own_f, b_obs, b_temp, _sides, _den)
                    policy_loss = policy_loss + self.zero_avoid_coef * _za_loss
                    with torch.no_grad():
                        za_loss_t += _za_loss.detach().double()
                with torch.no_grad():
                    lse_sum_t += rows_mean(lse, _den).double()
                    lse_absmax_t = torch.maximum(lse_absmax_t, lse.abs().max().double())
                if _sides is not None:
                    _vrows = (self._value_rows.view(-1).index_select(0, b_idx)
                              if (self.value_selfplay_only or self.value_learner_only) and self._value_rows is not None
                              else None)
                    val_loss = self._value_loss_sides(cur_v_win, cur_v_vp, b_ret_win, b_ret_vp, cur_value_logits,
                                                      _vrows, _sides, None if _den is None else _den.side_rows)
                elif (self.value_selfplay_only or self.value_learner_only) and self._value_rows is not None:
                    val_loss = self._value_loss_rows(cur_v_win, cur_v_vp, b_ret_win, b_ret_vp, cur_value_logits,
                                                     self._value_rows.view(-1).index_select(0, b_idx))
                elif _den is not None:
                    val_loss = self._value_loss_sum(cur_v_win, cur_v_vp, b_ret_win, b_ret_vp, cur_value_logits) / _den.n
                else:
                    val_loss = self._value_loss(cur_v_win, cur_v_vp, b_ret_win, b_ret_vp,
                                                cur_value_logits)
                loss = policy_loss + self.vf_coef * val_loss
                if self._head_l2_pairs and _ci == 0:
                    # (once an optimiser step: it is a function of the weights alone)
                    # P44: L2 toward the initial weights on the policy and value heads (head_l2.py).
                    _hl2 = head_l2_to_init(self._head_l2_pairs)
                    loss = loss + self.head_l2_init_coef * _hl2
                    hl2_t += _hl2.detach().double()

                # Auxiliary DEFCON-risk objective. Positives are rare (a few percent of
                # steps), so the loss is weighted towards them rather than letting the
                # constant-zero solution dominate.
                if cur_risk is not None and _sides is not None:
                    # Each side's positive weight from its own rows, and its own mean.
                    risk_loss = cur_risk.new_zeros(())
                    for _f in _sides:
                        _fr = _f.to(b_defcon_risk.dtype)
                        _pos = (b_defcon_risk * _fr).sum()
                        _pw = ((_fr.sum() - _pos) / _pos.clamp(min=1.0)).clamp(1.0, 100.0)
                        _bce = F.binary_cross_entropy_with_logits(cur_risk, b_defcon_risk, pos_weight=_pw,
                                                                  reduction="none")
                        risk_loss = risk_loss + (_bce * _fr).sum() / _fr.sum().clamp(min=1.0)
                    loss = loss + self.defcon_coef * risk_loss
                    risk_loss_t += risk_loss.detach()
                elif cur_risk is not None:
                    pos = b_defcon_risk.sum()
                    pos_weight = ((b_defcon_risk.numel() - pos) / pos.clamp(min=1.0)).clamp(1.0, 100.0)
                    risk_loss = F.binary_cross_entropy_with_logits(
                        cur_risk, b_defcon_risk, pos_weight=pos_weight
                    )
                    loss = loss + self.defcon_coef * risk_loss
                    risk_loss_t += risk_loss.detach()

                if _den is not None and _chunk.pd_obs is not None and _chunk.pd_tgt is not None \
                        and _chunk.pd_obs.shape[0]:
                    # K > 1: this chunk's share of the step's pre-deal rows, over all of the step's (per side).
                    with self._amp():
                        _pd_v = self._win_in(_value_only(self.active_net, _tl_in(_chunk.pd_obs)).squeeze(-1).float())
                    _pd_se = self._win_rows(_pd_v.float(), _chunk.pd_tgt)
                    _pd_loss = (_pd_se.sum() / _den.pd_n if _sides is None else
                                side_mean(_pd_se, torch.ones_like(_pd_se), self._side_rows(_chunk.pd_obs), _den.pd_side))
                    loss = loss + self.vf_coef * self.predeal_value_coef * _pd_loss
                    pd_loss_t += _pd_loss.detach()
                    if _pd_step != num_updates:             # once a step, whichever of its chunks has the first row
                        pd_batches, _pd_step = pd_batches + 1, num_updates
                elif _den is None and _mb < len(_pd_chunks) and _pd_chunks[_mb].numel() and self._pd_obs is not None \
                        and self._pd_tgt is not None:
                    _sel = _pd_chunks[_mb]
                    with self._amp():
                        _pd_v = self._win_in(
                            _value_only(self.active_net, _tl_in(self._pd_obs.index_select(0, _sel))).squeeze(-1).float())
                    if self._pd_prior is not None:
                        # The critic prior on the prediction (the target is the return against the game's opponent).
                        _pd_v = self._prior_on_rows(self._pd_obs.index_select(0, _sel), _pd_v,
                                                    self._pd_prior[0].index_select(0, _sel),
                                                    self._pd_prior[1].index_select(0, _sel))
                    if _sides is not None:
                        _pd_o = self._pd_obs.index_select(0, _sel)
                        _pd_se = self._win_rows(_pd_v.float(), self._pd_tgt.index_select(0, _sel))
                        _pd_loss = side_mean(_pd_se, torch.ones_like(_pd_se), self._side_rows(_pd_o))
                    else:
                        _pd_loss = self._win_mean(_pd_v.float(), self._pd_tgt.index_select(0, _sel))
                    loss = loss + self.vf_coef * self.predeal_value_coef * _pd_loss
                    pd_loss_t += _pd_loss.detach()
                    pd_batches += 1
                if _den is not None and _chunk.as_obs is not None and _chunk.as_tgt is not None \
                        and _chunk.as_kind is not None and _chunk.as_obs.shape[0]:
                    # K > 1: likewise the step's afterstate rows.
                    with self._amp():
                        _as_v = self._win_in(_value_only(self.active_net, _tl_in(_chunk.as_obs)).squeeze(-1).float())
                    _as_se = self._win_rows(_as_v, _chunk.as_tgt)
                    _as_l = (_as_se.sum() / _den.as_n if _sides is None else
                             side_mean(_as_se, torch.ones_like(_as_se), self._side_rows(_chunk.as_obs), _den.as_side))
                    loss = loss + self.vf_coef * self.afterstate_value_coef * _as_l
                    if self.win_bce:
                        _as_se = (torch.tanh(0.5 * _as_v.detach()) - _chunk.as_tgt) ** 2
                    as_se_kind.index_add_(0, _chunk.as_kind, _as_se.detach())
                    as_n_kind.index_add_(0, _chunk.as_kind, torch.ones_like(_as_se))
                elif _den is None and _mb < len(_as_chunks) and _as_chunks[_mb].numel() and self._as_obs is not None \
                        and self._as_tgt is not None and self._as_kind is not None:
                    _sel = _as_chunks[_mb]
                    with self._amp():
                        _as_v = self._win_in(
                            _value_only(self.active_net, _tl_in(self._as_obs.index_select(0, _sel))).squeeze(-1).float())
                    if self._as_prior is not None:
                        # The critic prior on the prediction (the target is the return against the game's opponent).
                        _as_v = self._prior_on_rows(self._as_obs.index_select(0, _sel), _as_v,
                                                    self._as_prior[0].index_select(0, _sel),
                                                    self._as_prior[1].index_select(0, _sel))
                    _as_se = self._win_rows(_as_v, self._as_tgt.index_select(0, _sel))
                    _as_l = (_as_se.mean() if _sides is None else
                             side_mean(_as_se, torch.ones_like(_as_se), self._side_rows(self._as_obs.index_select(0, _sel))))
                    loss = loss + self.vf_coef * self.afterstate_value_coef * _as_l
                    if self.win_bce:
                        # The logged afterstate_value_loss_<kind> stays the squared error of the value tanh(z / 2).
                        _as_se = (torch.tanh(0.5 * _as_v.detach()) - self._as_tgt.index_select(0, _sel)) ** 2
                    _k = self._as_kind.index_select(0, _sel)
                    as_se_kind.index_add_(0, _k, _as_se.detach())
                    as_n_kind.index_add_(0, _k, torch.ones_like(_as_se))
                if _last:
                    _mb += 1
                if _opp_t is not None:
                    # P59 J2 / J3: one trunk pass on the learner's rows that carry a target, each side's mean.
                    _net = cast(LadderNet, self.active_net)
                    with self._amp():
                        _lc, _lh, _st = opponent_head_losses(
                            _net.forward_opponent_heads, b_obs, b_learner, _opp_t[0].index_select(0, b_idx),
                            None if _opp_t[1] is None else _opp_t[1].index_select(0, b_idx),
                            _opp_t[2].index_select(0, b_idx), self._side_rows, side_mean,
                            self.aux_opp_card > 0.0, self.aux_opp_hand > 0.0)
                    loss = loss + self.aux_opp_card * _lc + self.aux_opp_hand * _lh
                    for _k, _v in _st.items():
                        _opp_sums[_k] = _opp_sums.get(_k, _z()) + _v.double()
                if self._sg_size and self._sg_obs is not None and self._sg_tgt is not None:
                    _si = torch.randint(self._sg_size, (self.searched_value_batch,))
                    with self._amp():   # the update's precision, as the other value passes (audit M-7)
                        _sv = self._win_in(
                            self.active_net(self._sg_obs[_si].to(self.device, torch.float32), None)[1].squeeze(-1))
                    if _sides is not None:
                        _sg_se = self._win_rows(_sv.float(), self._sg_tgt[_si].to(self.device))
                        _sl = side_mean(_sg_se, torch.ones_like(_sg_se),
                                        self._side_rows(self._sg_obs[_si].to(self.device, torch.float32)))
                    else:
                        _sl = self._win_mean(_sv.float(), self._sg_tgt[_si].to(self.device))
                    loss = loss + self.vf_coef * self.searched_value_coef * _sl
                    sg_loss_t += _sl.detach()
                    sg_batches += 1

                if self.search_ce_coef > 0.0 and float(search_ce) != 0.0:
                    # One extra backward on the CE term alone, retaining the graph, to see what
                    # share of the update it is claiming. Only while the term is active.
                    ce_grads = torch.autograd.grad(
                        self.search_ce_coef * search_ce,
                        [q for q in self.active_net.parameters() if q.requires_grad],
                        retain_graph=True, allow_unused=True)
                    _ce_sq = [(g.detach() ** 2).sum() for g in ce_grads if g is not None]
                    ce_norm = (torch.sqrt(torch.stack(_ce_sq).sum()) if _ce_sq
                               else torch.zeros((), device=self.device))
                    self.optimizer.zero_grad()
                else:
                    ce_norm = None
                loss.backward()
                if ce_norm is not None:
                    # Only the search-CE diagnostics read the whole-model gradient norm, so it is
                    # not computed (a few hundred small kernels) on every minibatch otherwise.
                    _tot_sq = [(q.grad.detach() ** 2).sum()
                               for q in self.active_net.parameters() if q.grad is not None]
                    total_norm = (torch.sqrt(torch.stack(_tot_sq).sum()) if _tot_sq
                                  else torch.zeros((), device=self.device))
                    search_ce_accum += float(search_ce)
                    search_ce_frac_accum += float(ce_norm / total_norm.clamp(min=1e-9))
                    search_rows_accum += 1
                    # The ratio alone cannot say WHICH side moved, and that is now the open
                    # question: on E3-35-28 search_ce_grad_frac falls 0.238 -> 0.025 while the
                    # search targets stay sharp (measured) and the KL is ruled out (measured).
                    # A policy drifting AWAY from a fixed target should give a LARGER
                    # (pi - p_target), so either the CE gradient is shrinking anyway or the other
                    # terms are growing past it. Logging both norms separates those in one look.
                    ce_norm_accum += float(ce_norm)
                    total_norm_accum += float(total_norm)
                loss_t += loss.detach()
                # NOTE: this is the PPO surrogate ALONE, not the assembled policy_loss. Kept as
                # it is so the series stays comparable across every run ever logged; the
                # assembled objective and the regulariser's share are logged separately below,
                # because their absence is how a KL term reaching 300x the surrogate stayed
                # invisible for two days. See research/archive/E3_ladder/log/P15_kl_domination.md.
                policy_loss_t += ppo_loss.detach()
                policy_loss_total_t += policy_loss.detach()
                val_loss_t += val_loss.detach()
                if self.win_bce:
                    with torch.no_grad():
                        win_mse_t += rows_mean((torch.tanh(0.5 * cur_v_win) - b_ret_win) ** 2, _den).double()
                kl_t += kl_div.detach()
                entropy_t += rows_mean(cur_entropy, _den).detach()
                if pair_upd is not None and b_pair is not None and cur_entropy_t is not None:
                    with torch.no_grad():
                        entropy_tempered_t += rows_mean(cur_entropy_t, _den).detach().double()
                        _pf = (b_learner > 0.5).double()
                        _pv = torch.tanh(0.5 * cur_v_win.detach()) if self.win_bce else cur_v_win.detach()
                        # (rows 6, 7: the approximate KL over the learner's temperature-1 rows, and their count)
                        _p1 = _pf * (b_temp == 1.0).double() if b_temp is not None else _pf
                        pair_upd.index_add_(1, b_pair, torch.stack([
                            _k3.double() * _pf, kl_per.detach().double() * _pf,
                            ((_pv.double() - b_ret_win.double()) ** 2) * _pf,
                            cur_entropy.detach().double() * _pf, cur_entropy_t.detach().double() * _pf, _pf,
                            _k3.double() * _p1, _p1]))
                if _seat_diag:
                    with torch.no_grad():
                        _lrn = b_learner > 0.5
                        for _code in (1, -1):
                            _sel = (_lrn & (b_players == _code)).double()
                            seat_rows_t[_code] += _sel.sum()
                            seat_clip_t[_code] += (_clipped.double() * _sel).sum()
                            seat_klref_t[_code] += (kl_per.detach().double() * _sel).sum()
                            seat_ent_t[_code] += (cur_entropy.detach().double() * _sel).sum()
                if _last:
                    # The step, on the gradient of the whole minibatch (K = 1: of its one chunk).
                    self._clip_grads()
                    self.optimizer.step()
                    num_updates += 1

        # One host read for everything accumulated on the device.
        (total_loss_accum, policy_loss_accum, policy_loss_total_accum, val_loss_accum, kl_accum,
         entropy_accum, clip_frac_accum, risk_loss_accum, logratio_max_accum, old_lp_min_accum,
         ratio_negadv_max_accum, akl_us_s, akl_us_n, akl_ussr_s, akl_ussr_n, stop_us, stop_ussr,
         lse_sum_accum, lse_absmax_accum, z_loss_accum
         ) = torch.stack([
            loss_t, policy_loss_t, policy_loss_total_t, val_loss_t, kl_t, entropy_t, clip_frac_t,
            risk_loss_t, logratio_max_t, old_lp_min_t, ratio_negadv_max_t,
            seat_kl_sum[1], seat_kl_cnt[1], seat_kl_sum[-1], seat_kl_cnt[-1],
            seat_stopped[1], seat_stopped[-1],
            lse_sum_t, lse_absmax_t, z_loss_t]).tolist()
        kl_term_accum = float(self.eta) * kl_accum
        seat_out: Dict[str, float] = {}
        filt_out: Dict[str, float] = {}
        if _filt_on:
            _fv = torch.stack([t for _c in (1, -1) for t in (filt_frac_t[_c], filt_n_t[_c], filt_abs_t[_c],
                                                              filt_abs_n_t[_c])]).tolist()
            for _k, _tag in enumerate(("us", "ussr")):
                _fs, _fn, _as_sum, _as_n = _fv[4 * _k:4 * _k + 4]
                # Means over the minibatches holding any of the seat's learner rows (any kept row, for |A|).
                if _fn > 0:
                    filt_out[f"adv_filter_kept_frac_{_tag}"] = _fs / _fn
                if _as_n > 0:
                    filt_out[f"adv_filter_kept_absadv_{_tag}"] = _as_sum / _as_n
        if _seat_diag:
            _vals = torch.stack([t for _c in (1, -1) for t in (seat_rows_t[_c], seat_clip_t[_c], seat_klref_t[_c],
                                                                seat_ent_t[_c])]).tolist()
            _tot = [0.0, 0.0, 0.0, 0.0]
            for _k, _tag in enumerate(("us", "ussr")):
                _n, _cl, _kl, _en = _vals[4 * _k:4 * _k + 4]
                _tot = [a + b for a, b in zip(_tot, (_n, _cl, _kl, _en))]
                # (each seat's entropy is entropy_us / entropy_ussr, the learner's own decisions in the rollout)
                if _n > 0:
                    # Row-weighted over every minibatch row the learner played in that seat.
                    seat_out[f"clip_frac_{_tag}"] = _cl / _n
                    seat_out[f"kl_div_{_tag}"] = _kl / _n
            if _tot[0] > 0:
                # The pooled figures over the learner's rows only. kl_term stays the objective's own: the KL term
                # differentiated is over every row of the batch.
                seat_out["clip_frac"] = _tot[1] / _tot[0]
                seat_out["kl_div"] = _tot[2] / _tot[0]
                seat_out["entropy"] = _tot[3] / _tot[0]

        out: Dict[str, Any] = {
            "loss": total_loss_accum / max(1, num_updates),
            "defcon_risk_loss": risk_loss_accum / max(1, num_updates),
            "policy_loss": policy_loss_accum / max(1, num_updates),
            # The assembled objective, and how much of it is the KL pull toward pi_ref. When
            # kl_term approaches or exceeds |policy_loss|, the update has stopped being policy
            # improvement and become regularisation.
            "policy_loss_total": policy_loss_total_accum / max(1, num_updates),
            "kl_term": kl_term_accum / max(1, num_updates),
            **({"mode_cf_loss": float(cf_loss_t) / max(1, num_updates)} if self.mode_cf is not None else {}),
            # The policy logits' level (log-normaliser over legal actions), mean over minibatches
            # and largest |value| seen; and the z-loss term when it is on.
            "logit_lse_mean": lse_sum_accum / max(1, num_updates),
            "logit_lse_absmax": lse_absmax_accum,
            "z_loss": z_loss_accum / max(1, num_updates),
            # The gap penalty (before its coefficient) and the share of legal moves beyond the gap.
            "logit_gap_loss": float(gap_loss_t) / max(1, num_updates),
            "logit_gap_frac": float(gap_frac_t) / max(1, num_updates),
            "zero_avoid_kl": float(za_loss_t) / max(1, num_updates),
            **({"head_l2_init_dist": float(hl2_t) / max(1, num_updates)} if self._head_l2_pairs else {}),
            "val_loss": val_loss_accum / max(1, num_updates),
            # Under --win-value-loss bce val_loss holds the cross-entropy; this is the win value's squared error on the
            # same rows (every row of the minibatch), the number val_loss's win term is under mse.
            **({"win_value_mse": float(win_mse_t) / max(1, num_updates)} if self.win_bce else {}),
            **({"predeal_value_loss": float(pd_loss_t) / max(1, pd_batches), "predeal_rows": _pd_rows}
               if self.predeal_value_coef > 0.0 else {}),
            # The afterstate rows' value MSE by kind (after the decision, before a roll, after a roll), beside
            # val_loss on the decisions themselves; afterstate/* (capture counts) come from the rollout.
            **({"afterstate_rows": float(_as_rows_n),
                **{f"afterstate_trained_{name}": float(_as_trained[k]) for k, name in enumerate(AFTERSTATE_KINDS)},
                **{f"afterstate_value_loss_{name}": float(as_se_kind[k]) / max(1.0, float(as_n_kind[k]))
                   for k, name in enumerate(AFTERSTATE_KINDS) if float(as_n_kind[k]) > 0}}
               if self.afterstate_value_coef > 0.0 else {}),
            **({"searched_value_loss": float(sg_loss_t) / max(1, sg_batches), "searched_rows": self._sg_size,
                "searched_rows_added": sg_added, "searched_games": 0 if self._sg is None else self._sg.games}
               if self.searched_games_workers > 0 else {}),
            **(self._opp_head_metrics(_opp_sums) if self._opp_targets is not None else {}),
            "kl_div": kl_accum / max(1, num_updates),
            # 3l: per-seat approximate KL from the rollout policy (mean over minibatches), and
            # the share of minibatches in which the seat's policy terms were stopped.
            "approx_kl_us": akl_us_s / max(1.0, akl_us_n),
            "approx_kl_ussr": akl_ussr_s / max(1.0, akl_ussr_n),
            "kl_stop_frac_us": stop_us / max(1, num_updates),
            "kl_stop_frac_ussr": stop_ussr / max(1, num_updates),
            "entropy": entropy_accum / max(1, num_updates),
            "clip_frac": clip_frac_accum / max(1, num_updates),
            # 0.0 when search CE is off, so the key is always present and a run without it is
            # still distinguishable from a run whose term silently produced nothing.
            # P32: the mean per-minibatch KL(teacher || policy) on the distilled seat's own
            # decisions, and those decisions per minibatch; 0.0 without a teacher.
            "teacher_kl": float(teacher_kl_t) / max(1, num_updates),
            "teacher_rows": float(teacher_rows_t) / max(1, num_updates),
            # P32 T1: the share of searched decisions whose policy was saturated (max p > 1 - 1e-6)
            # at the last rollout -- where an improved-policy target cannot move it.
            "search_saturated_frac": float(getattr(self, "search_saturated_frac", 0.0)),
            "search_ce": search_ce_accum / max(1, search_rows_accum),
            "search_ce_grad_frac": search_ce_frac_accum / max(1, search_rows_accum),
            # The numerator and denominator of that ratio, and how many minibatches carried a
            # searched row at all. Together they say whether a falling share means the CE
            # gradient shrank, the rest of the update grew, or simply that fewer rows were
            # searched -- three different problems with three different fixes.
            #
            # These will NOT divide to give search_ce_grad_frac, and neither is wrong:
            # grad_frac is the mean of per-minibatch RATIOS, while these are means of the norms
            # themselves, and E[a/b] != E[a]/E[b]. Measured on a smoke: 0.5567 / 4.3237 = 0.129
            # against a reported grad_frac of 0.191. Read each series for its own trend rather
            # than reconciling them against each other.
            "search_ce_grad_norm": ce_norm_accum / max(1, search_rows_accum),
            "total_grad_norm": total_norm_accum / max(1, search_rows_accum),
            "search_ce_rows": float(search_rows_accum),
            # Target/mask alignment. A nonzero rate means the searcher is recommending actions
            # the current mask forbids, which is a misalignment whose legal-action counterpart
            # would be invisible -- see the comment beside the CE term.
            # Read beside "entropy": if this rises with the policy's, the CE term is teaching the
            # policy to be flatter; if it stays put, the loop is not the explanation.
            "search_target_entropy": (
                search_target_entropy_accum / search_target_entropy_rows
                if search_target_entropy_rows else 0.0),
            "search_target_illegal_mass_max": search_illegal_mass_accum,
            "search_target_illegal_row_frac": (
                search_illegal_rows_accum / search_rows_seen_accum
                if search_rows_seen_accum else 0.0),
            # Maxima and a minimum over the iteration, not means: a single pathological sample
            # is what poisons a batch, and an average would bury it.
            "logratio_max": logratio_max_accum if num_updates else 0.0,
            "old_logprob_min": old_lp_min_accum if num_updates else 0.0,
            "ratio_negadv_max": ratio_negadv_max_accum,
            # --adv-filter-quantile > 0: each seat's share of its learner rows the filter kept, and their mean |A|.
            **filt_out,
        }
        if pair_upd is not None and self.temp_pairs is not None:
            out["entropy_tempered"] = float(entropy_tempered_t) / max(1, num_updates)
            _pu = pair_upd.cpu().tolist()
            for _k in range(len(self.temp_pairs)):
                if _pu[5][_k] > 0:
                    _pre = f"tpair/{self.temp_pairs.label(_k)}/"
                    for _j, _name in enumerate(("approx_kl", "kl_ref", "value_loss", "update_entropy",
                                                "update_entropy_tempered")):
                        out[_pre + _name] = _pu[_j][_k] / _pu[5][_k]
                    # the share of the draw's learner rows sampled at temperature 1 (the policy rows under
                    # --policy-temp1-only), and their approximate KL
                    out[_pre + "policy_rows_frac"] = _pu[7][_k] / _pu[5][_k]
                    if _pu[7][_k] > 0:
                        out[_pre + "approx_kl_policy"] = _pu[6][_k] / _pu[7][_k]
            if self.policy_temp1_only:
                # P64 3c: the share of the update's rows the policy terms read, and their clip fraction.
                out["policy_rows_frac"] = float(pol_rows_t) / max(1.0, float(pol_all_t))
                out["clip_frac_policy"] = float(pol_clip_t) / max(1.0, float(pol_rows_t))
        if _seat_diag:
            out.update(seat_out)
            # A seat the learner never played this iteration (a seat-locked run) has no per-seat KL: absent, not 0.
            for _tag, _cnt in (("us", akl_us_n), ("ussr", akl_ussr_n)):
                if _cnt <= 0:
                    out.pop(f"approx_kl_{_tag}", None)
                    out.pop(f"kl_stop_frac_{_tag}", None)
        return out
