import os
if 'TRITON_CACHE_DIR' not in os.environ:
    os.environ['TRITON_CACHE_DIR'] = os.path.abspath('.triton_cache')
# Generic Trainer: Configurable multi-stage training with live snapshot tournament evaluation.

import copy as _copy
import os
import re
import sys
import subprocess
import time
import collections
import json
import re
import argparse
import random
from pathlib import Path
from typing import Any, Dict, Final, List, Mapping, Optional, Sequence, Set, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import ts_engine as ts
from ai.models.coldwar_net import ColdWarNet, create_coldwar_net
from ai.models.head_registry import HEAD_NORMS, SIDE_COPIES, copy_prefixes, is_side_split
from ai.models.coldwar_net_v2 import (POLICY_HEAD_MODULES, ColdWarNetV2, create_coldwar_net_v2, create_like,
                                      fresh_policy_head_norms, policy_head_norms, set_on_every_copy)
from ai.models.grow import (MACRO_START_BIAS, POLICY_OUT, SPLIT, check_widenable, grow_macro_optimizer_state,
                            grow_macro_state_dict, grow_tokens_optimizer_state, grow_tokens_state_dict, net_prefixes,
                            widen_factors, widen_optimizer_state, widen_state_dict)
from ai.models.hold_norms import NormHold, held_parameters, parse_rate, rate_multiplier, split_side
from ai.models.hyperspherical import SphereTrunk, register_sphere_projection
from ai.models.ladder_net import (TOKEN_PRECISIONS, VALUE_TEMP_PREFIXES, LadderNet, create_ladder_net,
                                  has_value_temp_inputs, token_vector_names, value_temp_play)
from ai.models.level1 import Level1
from ai.models.rescale import (factor_lines, normed_linears, rescale_factors, rescale_optimizer_state,
                               rescale_state_dict)
from ai.models.token_transformer import TokenTransformer
from ai.models.mup import (base_shapes_for, combine_lr_mults, mup_lr_mults, policy_head_lr_mults,
                           zero_output_layers)
from ai.rewards.region_reward import RegionTargetedReward
from ai.rewards.take_reward import TakeTargetedReward
from ai.rewards.reward_calculator import ZeroSumTerminalReward, ShapedZeroSumReward, UsefulActionsReward, VPPotentialShaping, EndingTargetedReward
from bindings.ts_env import (OBS_LAYOUT_NAME, TsVectorizedEnv, check_obs_width,
                             model_obs_features)
from ai.training.active_search import ActiveSearch, gate_metrics
from ai.training.feature_branch import (LAST_PLAY, RELATIVE_EFFECTS, branch_resume_blob_, grow_last_play_blob_,
                                        grow_last_play_module, permute_module_)
from ai.training.searched_opponent import SearchedOpponent
from ai.training.rollout_buffer import RolloutBuffer
from ai.training.temperature_pairs import make_explore_windows, parse_temperature_pairs
from ai.training.run_name import is_run_name
from ai.training.schedule import WeightEMA, scheduled_lr, warmup_factor
from ai.training.training_rng import preserves_training_rng
from ai.training.two_level import AGE_COUNT_KEY, age_count_of, run_age_count, set_age_count
from ai.training.nash_pg import (DEFAULT_ROLLOUT_TEMPS, NashPGTrainer, check_per_player_gae, optimizer_param_names,
                                 optimizer_state_in_model_order, regroup_optimizer_state)
from ai.training.restart_pool import RestartPool, parse_turn_weights
from ai.training.start_pool import DEFAULT_TURN_MIX, StartPositionPool
from ai.eval.agreement import evaluate_dataset
from ai.training.human_corpus_dataset import HumanCorpusDataset
from ai.training.warmup_dataset_loader import WarmupDataset
from bindings.ts_env import ENDING_REASON_KEYS, model_obs_features
from ai.eval.blunders import RULES as BLUNDER_RULES
from ai.itsc_reference import ITSC_GAMES, ITSC_REFERENCE, reference_for
from tools.lib.player_agent import PlayerAgent, NeuralAgent, load_agent, resolve_device
from tools.lib.action_view import checkpoint_merged_influence, run_macro_view, run_view
from tools.lib.batch_tournament import BatchMatchRunner
from tools.lib.checkpoint_utils import discover_checkpoints
from tools.lib.data_root import checkpoints_dir
from tools.lib.openings import (FORCED_OPENINGS_US, FORCED_OPENINGS_USSR, HUMAN_OPENING_MIX, OPENINGS,
                                play_scripted_setup)
from tools.lib.player_agent import load_checkpoint_into
from tools.lib.side_nets import side_only_of
from tools.lib.learner_rules import RuleTracker
from tools.tournament import run_massive_tournament
from ai.eval.blunders import measure_blunders_batched
from ai.eval.decisive_probe import measure_decisive_batched
from ai.eval.position_diagnostics import format_report, profile_self_play_batched
from ai.models.ladder_net import create_ladder_net
from ai.models.coldwar_net_v2 import create_coldwar_net_mlp
from ai.training.opponent_pool import OpponentPool, load_pool
from ai.training import opponent_games
from ai.training.rollout_buffer import setup_phase_slot
from bindings.action_encoder import ActionEncoder

# TensorBoard is optional: a missing (or broken) install must never take down a
# multi-hour training run, so the writer degrades to a no-op and JSONL logging carries on.
_SUMMARY_WRITER_CLS: Optional[Any] = None
_SUMMARY_WRITER_IMPORT_ERROR: Optional[str] = None
try:
    from torch.utils.tensorboard import SummaryWriter as _ImportedSummaryWriter
    _SUMMARY_WRITER_CLS = _ImportedSummaryWriter
except Exception as _tb_err:  # pragma: no cover - depends on the local install
    _SUMMARY_WRITER_IMPORT_ERROR = str(_tb_err)


# Maps training_metrics.jsonl keys to TensorBoard tags. Every JSONL metric is mirrored;
# anything not listed here lands under "misc/" so new metrics cannot silently go missing.
TB_TAGS: Dict[str, str] = {
    # --- progress: where the run is, and how fast ------------------------------------------
    "elapsed_seconds": "progress/elapsed_seconds",
    "iteration": "progress/iteration",
    "steps_per_sec": "progress/steps_per_sec",
    "steps_per_sec_avg": "progress/steps_per_sec_avg",
    "rollout_time": "progress/rollout_seconds",
    "update_time": "progress/update_seconds",
    "rollout_store_time": "progress/rollout_store_seconds",

    # --- internal: the optimiser's own view. Nothing here says whether the agent plays well,
    # only whether the update is sane and the critic is learning. -------------------------
    "loss": "internal/loss",
    "policy_loss": "internal/policy_loss",
    "value_loss": "internal/value_loss",
    "kl_div": "internal/kl_div",
    "entropy": "internal/entropy",
    "entropy_fixed_probe": "internal/entropy_fixed_probe",
    "clip_frac": "internal/clip_frac",
    "explained_variance": "internal/explained_variance",
    "adv_std": "internal/adv_std",
    "adv_std_raw": "internal/adv_std_raw",
    # With an opponent only: the learner's own rows in each seat (nash_pg.train_step, RolloutBuffer.diagnostics).
    "clip_frac_us": "internal/clip_frac_us",
    "clip_frac_ussr": "internal/clip_frac_ussr",
    "adv_filter_kept_frac_us": "internal/adv_filter_kept_frac_us",
    "adv_filter_kept_frac_ussr": "internal/adv_filter_kept_frac_ussr",
    "adv_filter_kept_absadv_us": "internal/adv_filter_kept_absadv_us",
    "adv_filter_kept_absadv_ussr": "internal/adv_filter_kept_absadv_ussr",
    "kl_div_us": "internal/kl_div_us",
    "kl_div_ussr": "internal/kl_div_ussr",
    "explained_variance_us": "internal/explained_variance_us",
    "explained_variance_ussr": "internal/explained_variance_ussr",

    # --- critic discrimination: does the value head still separate winners from losers? -----
    # Kept out of internal/ because these say something about the agent, not the optimiser:
    # when they fall, the advantage signal is going with them. See
    # research/method/measurement_tiers.md for why AUC rather than accuracy.
    "critic_auc": "critic/auc",
    "critic_auc_turn3": "critic/auc_turn3",
    "critic_brier_skill": "critic/brier_skill",
    "critic_base_rate": "critic/base_rate",
    "critic_samples": "critic/samples",

    # --- opponent pool: is it actually growing, and does it still span the run? ------------
    "opp_pool_size": "opponent/pool_size",
    # The LEARNER's score against each pool member (wins + draws/2), over the whole run, smoothed toward 0.5 by a
    # Beta(--opponent-pfsp-prior) prior, then the mean / min / max over members -- not the opponent's win rate, not a
    # recent window, and blind to the games T-17 cannot attribute (a game that starts and ends inside one rollout).
    # The learner's recent results, per seat, are vs_opponent/* (ai/training/opponent_games.py). Charted under names
    # that say so since 2026-11-26 (were opponent/win_rate_*); the JSONL keys are unchanged.
    "opp_win_rate_mean": "opponent/learner_score_whole_run_mean",
    "opp_win_rate_min": "opponent/learner_score_whole_run_min",
    "opp_win_rate_max": "opponent/learner_score_whole_run_max",
    "opp_games_recorded": "opponent/games_recorded",
    "opp_pfsp_entropy": "opponent/pfsp_entropy",
    "opp_pfsp_max_prob": "opponent/pfsp_max_prob",
    "opp_pool_span_m": "opponent/pool_span_msteps",
    "opp_frac_mixed": "opponent/frac_mixed",
    "opp_unattributed_games": "opponent/unattributed_games",
    "adv_frac_near_zero": "internal/adv_frac_near_zero",
    # Auxiliary heads. Emitted only when the corresponding option is on, so an absent series
    # here means "not enabled for this run", not "broken".
    "defcon_risk_loss": "internal/defcon_risk_loss",
    "belief_loss": "internal/belief_loss",
    "oracle_loss": "internal/oracle_loss",
    "distill_loss": "internal/distill_loss",

    # --- endgame: what the games themselves look like, and the only group with human
    # counterparts. Every chart here is shared by up to six lines -- pooled, the games the US
    # won, the games the USSR won, and a human line for each -- written from sibling runs.
    "episodes_completed": "endgame/episodes_completed",
    "us_win_rate": "endgame/us_win_rate",
    "ussr_win_rate": "endgame/ussr_win_rate",
    "draw_rate": "endgame/draw_rate",
    "mean_victory_points": "endgame/mean_victory_points",
    "mean_vp_margin": "endgame/mean_vp_margin",
    "mean_turn": "endgame/turn",
    "median_turn": "endgame/median_turn",
    "mean_ply": "endgame/ply",
    "median_ply": "endgame/median_ply",
    "ending_frac_20vp": "endgame/ending_20vp",
    "ending_frac_europe_control": "endgame/ending_europe_control",
    "ending_frac_final_scoring": "endgame/ending_final_scoring",
    "ending_frac_wargames": "endgame/ending_wargames",
    "ending_frac_held_scoring": "endgame/ending_held_scoring",
    "ending_frac_defcon1": "endgame/ending_defcon1",
    "ending_frac_defcon1_self": "endgame/ending_defcon1_self",
    "ending_frac_defcon1_provoked": "endgame/ending_defcon1_provoked",
    "ending_frac_defcon1_headline": "endgame/ending_defcon1_headline",

    # --- strategy: is it playing the board well? Measured off probe games at snapshots, not
    # off the training rollouts, and none of it has a human counterpart yet.
    # The battleground diagnostics. Without an explicit mapping these fell to misc/ as
    # "misc/diag/empty_battlegrounds_turn8" -- nobody had added one because they were suppressed
    # from individual charts, so the gap was invisible until the suppression was lifted.
    "diag/empty_battlegrounds_turn5": "strategy/empty_battlegrounds_turn5",
    "diag/empty_battlegrounds_turn8": "strategy/empty_battlegrounds_turn8",
    "diag/uncontrolled_battlegrounds_turn5": "strategy/uncontrolled_battlegrounds_turn5",
    "diag/uncontrolled_battlegrounds_turn8": "strategy/uncontrolled_battlegrounds_turn8",
    "diag/salvageable_frac_turn6": "strategy/salvageable_frac_turn6",
    "diag/salvageable_given_reached_turn6": "strategy/salvageable_given_reached_turn6",
    "diag/mean_final_turn": "strategy/probe_mean_final_turn",
    "decisive_win_take_rate": "strategy/decisive_win_take",
    "decisive_loss_avoid_rate": "strategy/decisive_loss_avoid",
}

#: The sampling temperatures the blunder probe runs at, and the metric prefix each writes under.
#:
#: Evaluation has always run at 0.1 while rollouts are collected at a stratified 0.1-0.5 and the
#: PPO ratio is taken against canonical 1.0 log-probabilities. A low evaluation temperature was
#: introduced to stop the policy acting on moves it rates as unlikely-but-not-negligible -- a
#: battleground coup at DEFCON 2 and its relatives, which is exactly what these rules count. That
#: makes a single-temperature blunder rate unreadable: it cannot distinguish a policy that has
#: learned not to blunder from one whose blunders are merely being argmaxed away at evaluation
#: time. Both are reported so the gap between them is visible, and 0.1 keeps the unprefixed name
#: so existing runs stay comparable.
BLUNDER_PROBES: Tuple[Tuple[float, str], ...] = ((0.1, "blunder"), (1.0, "blunder_hot"))

#: Blunder rules from ai/eval/blunders.py, logged as `strategy/blunder_<rule>_rate` plus the
#: numerator and denominator. A rate with no denominator cannot be compared across runs: a
#: policy that never held Olympic Games at DEFCON 2 has demonstrated nothing by not misplaying
#: it, which is why `_chances` is logged beside `_rate`.
for _prefix in (_p for _t, _p in BLUNDER_PROBES):
    for _rule in BLUNDER_RULES:
        TB_TAGS[f"{_prefix}_{_rule}_rate"] = f"strategy/{_prefix}_{_rule}"

#: The metric stems that make up the endgame section. Each also exists per winning side, and
#: under mid-game start sampling per start turn.
GAME_STEMS: Tuple[str, ...] = (
    "episodes_completed",
    "mean_turn", "median_turn", "mean_ply", "median_ply",
    "mean_victory_points", "mean_vp_margin",
) + tuple(f"ending_frac_{k}" for k in tuple(ENDING_REASON_KEYS) + ("defcon1",))


#: A run's name says engine, architecture, recipe and seed, and the branch points that led to it:
#: `E7-A4-R1-S44`, `E7-A4-R1-S44@4390M+S45`. A step budget is deliberately not part of it: one
#: directory holds every budget of a lineage, and the budget is in each snapshot's filename. The
#: grammar is ai.training.run_name (research/method/run_nomenclature.md); names in the scheme before
#: 2026-10-07 (`E7-20-44-4390M.45`) are still accepted, for the lineages that carry them.


def _resolve_run_dir(output_dir: Optional[str], run_name: Optional[str],
                     arch: str, timestamp: str) -> str:
    """Where a run writes, with the short name in the directory itself.

    Giving `run_name` produces a directory called `<run_name>_<timestamp>`, so a listing of the
    checkpoint directory identifies each run without opening ten `metadata.json` files.

    Passing both is allowed only when they agree. They disagreeing is the failure this is for:
    the short name would then say one thing and the path another, and the path is what every
    later command quotes.
    """
    if run_name is not None and not is_run_name(run_name):
        raise ValueError(
            f"run_name {run_name!r} is not E<n>-A<n>-R<n>-S<n>[@<n>M+<changes>]... "
            "(e.g. 'E9-A1-R1-S01'; research/method/run_nomenclature.md). Register the run under "
            "a conforming name before launching it.")
    if output_dir is not None:
        if run_name is not None and run_name not in os.path.basename(output_dir.rstrip("/")):
            raise ValueError(
                f"run_name {run_name!r} is not in output_dir {output_dir!r}. The directory name "
                "is what later commands quote, so it is the copy that has to carry the name.")
        return output_dir
    # The SHARED data tree, not `data/` relative to the current directory. A git worktree gets
    # its own empty data/ because the directory is git-ignored, so a run launched from one writes
    # where nothing else looks and loses everything when the worktree is removed.
    # tools/lib/data_root.py resolves the main checkout from git.

    if run_name is not None:
        return os.path.join(checkpoints_dir(), f"{run_name}_{timestamp}")
    return os.path.join(checkpoints_dir(), f"run_{arch}_{timestamp}")


def _game_chart(stem: str) -> str:
    """Chart name for an endgame stem: `ending_frac_20vp` reads better as `ending_20vp`."""
    if stem.startswith("ending_frac_"):
        return "ending_" + stem[len("ending_frac_"):]
    return stem


#: Populations that share the endgame charts, as (metric-key suffix, run directory). Each is
#: written as its own TensorBoard *run* under the same tag, because TensorBoard draws one line
#: per run per chart -- so `endgame/turn` carries the pooled mean, the mean over games the US
#: won, the mean over games the USSR won, and a human line for each, in one chart rather than
#: six. "." is the run's own directory, i.e. the main writer.
POPULATIONS: Tuple[Tuple[str, str], ...] = (
    ("", "."),
    ("_won_us", "won_us"),
    ("_won_ussr", "won_ussr"),
)

#: Where each population's human reference line is written. Same tags again, one run each.
HUMAN_RUNS: Dict[str, str] = {
    "": "human_ITS",
    "_won_us": "human_won_us",
    "_won_ussr": "human_won_ussr",
}

#: Charts that combine metrics which are *different quantities*, not one quantity over
#: different populations -- the sibling-run trick cannot express those, so they go through
#: SummaryWriter.add_scalars. Values are metric keys, or floats for a fixed human line.
MULTILINE_CHARTS: Dict[str, Dict[str, Union[str, float]]] = {
    "endgame/win_rate": {
        "us": "us_win_rate",
        "ussr": "ussr_win_rate",
        "draw": "draw_rate",
        "human_us": ITSC_REFERENCE["us_win_rate"],
        "human_ussr": ITSC_REFERENCE["ussr_win_rate"],
        "human_draw": ITSC_REFERENCE["draw_rate"],
    },
    "endgame/ending_mix": {
        "20vp": "ending_frac_20vp",
        "europe_control": "ending_frac_europe_control",
        "final_scoring": "ending_frac_final_scoring",
        "wargames": "ending_frac_wargames",
        "defcon1": "ending_frac_defcon1",
        "held_scoring": "ending_frac_held_scoring",
    },
    # All four battleground series on one chart. Empty and uncontrolled answer different
    # questions -- an empty battleground is one nobody has touched, an uncontrolled one may be
    # heavily contested and still score for nobody -- and both are worth watching at the point
    # the board is set (turn 5) and the point it stops moving (turn 8).
    "strategy/battlegrounds": {
        "empty_turn5": "diag/empty_battlegrounds_turn5",
        "empty_turn8": "diag/empty_battlegrounds_turn8",
        "uncontrolled_turn5": "diag/uncontrolled_battlegrounds_turn5",
        "uncontrolled_turn8": "diag/uncontrolled_battlegrounds_turn8",
    },
}

# A rate and its 95% Wilson interval on one chart, instead of three series (rate, numerator,
# denominator) that the reader has to combine mentally. The band is what makes the rate safe to
# read alone: it encodes the sample size, so a rule with two chances is visibly a band across
# most of [0, 1] rather than a confident-looking 0.0.
for _prefix in (_p for _t, _p in BLUNDER_PROBES):
    for _rule in BLUNDER_RULES:
        MULTILINE_CHARTS[f"strategy/{_prefix}_{_rule}"] = {
            "rate": f"{_prefix}_{_rule}_rate",
            "ci_low": f"{_prefix}_{_rule}_ci_low",
            "ci_high": f"{_prefix}_{_rule}_ci_high",
        }
for _name in ("win_take", "loss_avoid"):
    MULTILINE_CHARTS[f"strategy/decisive_{_name}"] = {
        "rate": f"decisive_{_name}_rate",
        "ci_low": f"decisive_{_name}_ci_low",
        "ci_high": f"decisive_{_name}_ci_high",
    }

# Per-start-turn variants are NOT pre-registered. They exist only when mid-game start sampling
# is on, which is no run since it was settled negative (--start-pool-frac defaults to 0), and
# enumerating five turns x eleven stems put 55 dead entries -- 42% of the whole table -- in
# front of every reader. `_tb_tag` derives them by rule instead, so the series still appear
# correctly if anyone turns start sampling back on.

# Metrics that describe completed episodes; meaningless (and misleading as zeros) on an
# iteration where no game finished, so they are held back from TensorBoard then.
EPISODE_DEPENDENT_KEYS = frozenset(
    ["mean_turn", "median_turn", "mean_ply", "median_ply",
     "us_win_rate", "ussr_win_rate", "draw_rate", "mean_terminal_utility",
     "mean_victory_points", "mean_vp_margin"]
    + [f"ending_frac_{k}" for k in tuple(ENDING_REASON_KEYS) + ("defcon1",)]
)

#: Suffixes the episode-dependent stems appear under: the per-start-turn groups and the
#: per-winner ones. A group with no episodes this iteration must be held back exactly as the
#: pooled one is, or an iteration the USSR happened to lose every game in reports a US mean
#: turn of 0 rather than nothing.
_GROUP_SUFFIXES: Tuple[str, ...] = ("_start", "_won_us", "_won_ussr")

#: Matches the `<stem>_start<turn>` keys the start-pool breakdown emits.
_START_SUFFIX = re.compile(r"^(.*)_start(\d+)$")


def episode_dependent_in(stats: Dict[str, float]) -> frozenset:
    """Which keys of `stats` are episode-dependent, including per-start-turn variants.

    A per-start-turn group is only emitted when that start turn actually completed an
    episode, so the suffixed keys cannot be enumerated up front -- publishing zeros for
    absent groups would be the misleading thing this hold-back exists to prevent.
    """
    return frozenset(
        k for k in stats
        if k in EPISODE_DEPENDENT_KEYS
        or any(k.startswith(f"{stem}{sfx}")
               for stem in EPISODE_DEPENDENT_KEYS for sfx in _GROUP_SUFFIXES)
    )


#: Kept in the JSONL but not mirrored to TensorBoard. `total_steps` *is* the x-axis now, so a
#: chart of it would be the line y = x. Suppressed explicitly rather than left to fall into
#: misc/, where it reads as a metric someone forgot to name.
_TB_SUPPRESSED: frozenset = frozenset({
    # The x-axis itself; a chart of it would be the line y = x.
    "total_steps",
    # sign(final VP) averaged over episodes, i.e. exactly us_win_rate - ussr_win_rate, both of
    # which are charted. Kept in the JSONL because older analysis reads it.
    "mean_terminal_utility",
    # Numerators and denominators behind the banded rate charts. The Wilson interval drawn
    # around each rate already carries the sample size -- two chances give a band across most
    # of [0, 1], four hundred give a tight one -- so these no longer need a chart each. Still
    # written to the JSONL.
    "decisive_win_available",
    "decisive_loss_avoidable",
    # A constant per run, read from the JSONL to tell which definition a rate was measured under.
    "decisive_probe_version",
    # NOT suppressed any more. These were held back on the assumption that the combined
    # `strategy/battlegrounds` chart would show them -- but SummaryWriter.add_scalars does not
    # draw a chart in the run it is called on. It writes one CHILD RUN DIRECTORY per series
    # (tb/strategy_battlegrounds_empty_turn8/, ...), which TensorBoard lists in the left-hand
    # RUNS panel. So the four names appeared in the sidebar while the parent run had no tag for
    # them and selecting it showed nothing -- the data was there and unreachable without knowing
    # to tick four extra runs. They are now written as ordinary scalars as well; the combined
    # chart still exists for anyone who wants the four overlaid.
} | {
    f"{_p}_{_r}_{_part}" for _p in (_q for _t, _q in BLUNDER_PROBES)
    for _r in BLUNDER_RULES for _part in ("count", "chances")
} | {
    # Interval bounds belong to their rate's band chart and nowhere else; written as scalars of
    # their own they would each open a chart containing one edge of a band.
    f"{_p}_{_r}_{_part}" for _p in (_q for _t, _q in BLUNDER_PROBES)
    for _r in BLUNDER_RULES for _part in ("ci_low", "ci_high")
} | {
    f"decisive_{_n}_{_part}" for _n in ("win_take", "loss_avoid")
    for _part in ("ci_low", "ci_high")
})


def _tb_tag(key: str) -> str:
    """The TensorBoard tag for a metric key.

    Most are looked up. Per-opponent evaluation results cannot be: the opponent list is built at
    runtime, so those are matched by prefix. Anything unrecognised still lands under misc/ rather
    than being dropped, so a new metric cannot go missing silently.
    """
    if key in TB_TAGS:
        return TB_TAGS[key]
    if key.startswith(opponent_games.PREFIX):
        return opponent_games.tb_tag(key[len(opponent_games.PREFIX):])
    if key.startswith("eval_win_rate_"):
        return "eval/win_rate_vs_" + key[len("eval_win_rate_"):]
    # Per-start-turn variants, derived rather than enumerated: they exist only under mid-game
    # start sampling, so pre-registering five turns x every game stem filled the table with
    # entries no ordinary run ever emits.
    match = _START_SUFFIX.match(key)
    if match:
        stem, turn = match.group(1), match.group(2)
        if stem in GAME_STEMS:
            return f"game_start{turn}/{_game_chart(stem)}"
    return f"misc/{key}"


class TensorBoardLogger:
    """Best-effort TensorBoard writer. Any failure disables it instead of raising.

    Charts are shared by several *runs* rather than split into several tags. TensorBoard draws
    one line per run per chart, so writing the same tag from sibling directories is what puts
    the pooled series, the per-winner splits and the human references together in one chart --
    `endgame/turn` carries six lines instead of occupying six charts. `add_scalars` covers the
    other case, where a chart combines genuinely different quantities (US / USSR / draw rate).
    """

    def __init__(self, log_dir: str, enabled: bool = True) -> None:
        self.log_dir = log_dir
        self.writer: Optional[Any] = None
        #: run directory -> writer, for every population and human reference line.
        self.side_writers: Dict[str, Any] = {}
        if not enabled:
            return
        if _SUMMARY_WRITER_CLS is None:
            print(
                f"Warning: TensorBoard logging unavailable ({_SUMMARY_WRITER_IMPORT_ERROR}); "
                f"continuing with JSONL metrics only. Install with: pip install tensorboard",
                flush=True,
            )
            return
        try:
            os.makedirs(log_dir, exist_ok=True)
            self.writer = _SUMMARY_WRITER_CLS(log_dir=log_dir)
            for _suffix, run_dir in POPULATIONS:
                if run_dir != ".":
                    self.side_writers[run_dir] = self._open(run_dir)
            for run_dir in HUMAN_RUNS.values():
                self.side_writers[run_dir] = self._open(run_dir)
            print(f"TensorBoard logging enabled -> {log_dir}  (tensorboard --logdir {log_dir})",
                  flush=True)
            print(f"  lines per chart: pooled + won_us + won_ussr, each against a human "
                  f"reference from {ITSC_GAMES:,} ITS games", flush=True)
        except Exception as e:
            self.writer = None
            self.side_writers = {}
            print(f"Warning: Could not start TensorBoard writer at {log_dir}: {e}. "
                  f"Continuing without it.", flush=True)

    def _open(self, run_dir: str) -> Any:
        if _SUMMARY_WRITER_CLS is None:  # unreachable: __init__ returns early without it
            raise RuntimeError("no SummaryWriter available")
        path = os.path.join(self.log_dir, run_dir)
        os.makedirs(path, exist_ok=True)
        return _SUMMARY_WRITER_CLS(log_dir=path)

    @property
    def active(self) -> bool:
        return self.writer is not None

    def _writer_for(self, key: str) -> tuple[Any, str, str]:
        """(writer, base metric key, population suffix) for a metric key.

        A `_won_us` / `_won_ussr` metric is the same quantity over a subset of the games, so it
        belongs on the same chart as the pooled one, written from that population's run.
        """
        for suffix, run_dir in POPULATIONS:
            if suffix and key.endswith(suffix):
                writer = self.side_writers.get(run_dir)
                if writer is not None:
                    return writer, key[: -len(suffix)], suffix
        if key.startswith(opponent_games.PREFIX):
            # The learner's games against an opponent, per learner seat: one sibling run per seat beside the pooled
            # line, opened on first use so a run without an opponent has no such directories.
            for _seat, suffix, run_dir in opponent_games.SEATS:
                if key.endswith(suffix):
                    writer = self.side_writers.get(run_dir)
                    if writer is None:
                        writer = self.side_writers[run_dir] = self._open(run_dir)
                    return writer, key[: -len(suffix)], suffix
        return self.writer, key, ""

    def log_metrics(self, metrics: Dict[str, Any], step: int,
                    skip_keys: Optional[frozenset[str]] = None) -> None:
        if self.writer is None:
            return
        try:
            for key, value in metrics.items():
                if key in _TB_SUPPRESSED or (skip_keys is not None and key in skip_keys):
                    continue
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                writer, base, suffix = self._writer_for(key)
                tag = _tb_tag(base)
                writer.add_scalar(tag, float(value), step)
                # The human counterpart for this population, re-emitted at the same step so the
                # flat line spans exactly the range the run covers rather than stopping at 0.
                human = reference_for(key)
                human_writer = self.side_writers.get(HUMAN_RUNS.get(suffix, ""))
                if human is not None and human_writer is not None:
                    human_writer.add_scalar(tag, float(human), step)
            self._log_multiline(metrics, step, skip_keys)
        except Exception as e:
            print(f"Warning: TensorBoard logging failed ({e}); disabling TensorBoard for the "
                  f"rest of the run.", flush=True)
            self.writer = None

    def _log_multiline(self, metrics: Dict[str, Any], step: int,
                       skip_keys: Optional[frozenset[str]]) -> None:
        """Charts combining different quantities, via add_scalars.

        A chart is emitted only when every one of its metric lines is present and not held
        back: a partial group would draw some lines and silently omit others, which reads as
        the missing ones being zero.
        """
        if self.writer is None:
            return
        for main_tag, lines in MULTILINE_CHARTS.items():
            values: Dict[str, float] = {}
            complete = True
            for label, source in lines.items():
                if isinstance(source, (int, float)):
                    values[label] = float(source)
                    continue
                if source not in metrics or (skip_keys is not None and source in skip_keys):
                    complete = False
                    break
                values[label] = float(metrics[source])
            if complete and values:
                self.writer.add_scalars(main_tag, values, step)

    def log_histogram(self, tag: str, values: Sequence[float], step: int) -> None:
        """A distribution rather than its mean -- the end-turn spread, chiefly.

        `endgame/turn` says games average 6.8; it cannot say whether that is most games ending
        near turn 7 or a mixture of turn-3 blowups and full-length games, which is the actual
        question when comparing against humans.
        """
        if self.writer is None or not len(values):
            return
        try:
            self.writer.add_histogram(tag, np.asarray(values, dtype=np.float32), step)
        except Exception:
            pass

    def log_text(self, tag: str, text: str, step: int) -> None:
        if self.writer is None:
            return
        try:
            self.writer.add_text(tag, text, step)
        except Exception:
            pass

    def flush(self) -> None:
        for w in self.side_writers.values():
            try:
                w.flush()
            except Exception:
                pass
        if self.writer is None:
            return
        try:
            self.writer.flush()
        except Exception:
            pass

    def close(self) -> None:
        for w in self.side_writers.values():
            try:
                w.close()
            except Exception:
                pass
        self.side_writers = {}
        if self.writer is None:
            return
        try:
            self.writer.close()
        except Exception:
            pass
        self.writer = None


def _episode_group_stats(episodes: List[Dict[str, Any]], suffix: str,
                         include_outcome: bool = True) -> Dict[str, float]:
    """Scalar summary of one group of finished episodes.

    `include_outcome` is False for the per-winner groups, where "who won" is the thing that
    defines the group: a ussr_win_rate of exactly 1.0 on every iteration is not a measurement.
    """
    stats: Dict[str, float] = {f"episodes_completed{suffix}": float(len(episodes))}
    turns = [float(ep["turn"]) for ep in episodes if "turn" in ep]
    stats[f"mean_turn{suffix}"] = float(np.mean(turns)) if turns else 0.0
    stats[f"median_turn{suffix}"] = float(np.median(turns)) if turns else 0.0
    # Length in plies: the finer, artefact-free companion to the turn counter. A turn
    # number cannot separate a game abandoned at turn 7 AR1 from one that ran to turn 7
    # AR7, and it reads 11 for a game that went the distance because finish_end_turn
    # increments before testing. 154 plies is a full game. See ai.game_length.
    plies = [float(ep["ply"]) for ep in episodes if "ply" in ep]
    stats[f"mean_ply{suffix}"] = float(np.mean(plies)) if plies else 0.0
    stats[f"median_ply{suffix}"] = float(np.median(plies)) if plies else 0.0

    # Which side won. Self-play carries a standing USSR imbalance that nothing was tracking
    # during a run. Free here: the episode records carry the winner.
    if include_outcome:
        # Which side won. Self-play carries a standing USSR imbalance that nothing was tracking
        # during a run. Free here: the episode records carry the
        # winner. Both sides are emitted rather than only the USSR: us_win_rate is derivable but
        # a dashboard should not make the reader do arithmetic to see the other half.
        winners = [str(ep.get("winner", "")) for ep in episodes]
        decided = [w for w in winners if w in ("US", "USSR")]
        stats[f"ussr_win_rate{suffix}"] = (
            float(sum(1 for w in decided if w == "USSR")) / float(len(decided)) if decided else 0.0)
        stats[f"us_win_rate{suffix}"] = (
            float(sum(1 for w in decided if w == "US")) / float(len(decided)) if decided else 0.0)
        stats[f"draw_rate{suffix}"] = (
            float(sum(1 for w in winners if w == "DRAW")) / float(len(winners)) if winners else 0.0)
        utils = [float(ep["terminal_utility"]) for ep in episodes if "terminal_utility" in ep]
        stats[f"mean_terminal_utility{suffix}"] = float(np.mean(utils)) if utils else 0.0

    # Final score, which the episode records have always carried and nothing displayed. It
    # separates a run that wins narrowly from one that wins by a mile, which the +/-1 terminal
    # utility cannot. US-positive, as everywhere else. ITS records no final score, so these
    # deliberately have no human reference line.
    vps = [float(ep["victory_points"]) for ep in episodes if "victory_points" in ep]
    stats[f"mean_victory_points{suffix}"] = float(np.mean(vps)) if vps else 0.0
    stats[f"mean_vp_margin{suffix}"] = float(np.mean(np.abs(vps))) if vps else 0.0

    reasons = [str(ep.get("ending_reason", "")) for ep in episodes]
    counted = [r for r in reasons if r]
    for key in ENDING_REASON_KEYS:
        stats[f"ending_frac_{key}{suffix}"] = (
            float(sum(1 for r in counted if r == key)) / float(len(counted)) if counted else 0.0
        )
    # DEFCON 1 as one number as well as split by whose decision caused it. The ITS results
    # database records the outcome without the cause, so the combined figure is the only one it
    # can be compared against -- see ai/itsc_reference.py.
    stats[f"ending_frac_defcon1{suffix}"] = (
        stats[f"ending_frac_defcon1_self{suffix}"] + stats[f"ending_frac_defcon1_provoked{suffix}"]
        + stats[f"ending_frac_defcon1_headline{suffix}"])
    return stats


def summarize_completed_episodes(episodes: List[Dict[str, Any]]) -> Dict[str, float]:
    """Aggregates the episodes that finished during one iteration into scalar metrics.

    Game length is reported at the game-turn granularity (mean and median terminal turn),
    and the ending-reason mix as a fraction of the episodes completed this iteration.

    With mid-game start sampling on, half the environments begin partway through a game, so a
    pooled mean turn or ending mix describes neither the real game nor the resumed one -- a run
    reads a mean turn of 8 while its turn-1 games still end at 6. The per-start-turn breakdown
    exists for that case and is emitted **only** in it.

    With the pool off, every episode starts at turn 1 and each suffixed series is an exact copy of
    its unsuffixed twin: a 320M run logged ten such copies for 1,220 iterations. Start sampling is
    settled negative (3.2, 3.3) and --start-pool-frac defaults to 0, so that is every ordinary run.
    """
    # P48b: with restarts in the mix, the unsuffixed series describe whole games only (a restart's game is neither
    # the real game's length nor its ending mix), and the restarts get their own `_restart` series.
    all_episodes = episodes
    whole = [ep for ep in episodes if int(ep.get("start_turn", 1)) == 1]
    restarted = [ep for ep in episodes if int(ep.get("start_turn", 1)) > 1]
    if restarted:
        # Audit T-7: an iteration that finished restarts and no whole game still carries the unsuffixed keys, as the
        # empty group (episodes_completed 0), which the loop reads as "no episode this iteration" and holds back from
        # the charts -- not a KeyError, and not a restart's numbers under the whole-game names.
        # TODO(pool): the restart pool (P48b) is unmaintained; re-check its metrics end to end before it is used again.
        stats = _episode_group_stats(whole, "")
        stats.update(_episode_group_stats(restarted, "_restart"))
        episodes = whole
    else:
        stats = _episode_group_stats(episodes, "")

    # Length and ending mix split by which side won. The two are not interchangeable in human
    # play and the difference is a real signal: in the ITS corpus a US win runs 8.62 turns and a
    # USSR win 8.00, the USSR takes half its wins on the VP track against the US's third, and the
    # US wins two thirds of the games that end at DEFCON 1. A pooled mix hides all of it.
    for side, tag in (("US", "_won_us"), ("USSR", "_won_ussr")):
        group = [ep for ep in episodes if str(ep.get("winner", "")) == side]
        stats.update(_episode_group_stats(group, tag, include_outcome=False))

    by_start: Dict[int, List[Dict[str, Any]]] = collections.defaultdict(list)
    for ep in all_episodes:
        by_start[int(ep.get("start_turn", 1))].append(ep)
    if len(by_start) > 1:
        for start_turn, group in by_start.items():
            stats.update(_episode_group_stats(group, f"_start{start_turn}"))
    return stats


#: How many decisions the per-epoch agreement pass reads. The self-play format
#: rebuilds its observations by replaying, so a full pass is minutes; this is enough
#: for a figure that is stable to a tenth of a point.
_AGREEMENT_SAMPLE = 20_000



class _HumanInjector:
    """Periodic supervised steps on human play, interleaved with RL.

    A behaviour-cloning warmup washes out early in RL: it is an initialisation, and RL walks away
    from it. This keeps the signal applied instead of applied once -- and applies it only on human
    positions, where the corpus actually has an opinion, which a KL term against a human policy
    would not: that would be evaluated on the states the RL policy visits, where a net trained on
    a few hundred games is extrapolating from nothing.

    `every` is in iterations. Small and often beats large and rare, because anything rarer than the
    washout it is fighting simply lets the policy drift back between doses.
    """

    def __init__(self, dataset_path: str, model: nn.Module, device: torch.device,
                 every: int, weight: float, batch_size: int = 512,
                 holdout_seed: int = 7, holdout_frac: float = 0.2,
                 setup_only: bool = False) -> None:

        self.every = max(1, int(every))
        self.weight = float(weight)
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self.ds = HumanCorpusDataset(dataset_path)
        self.opt = register_sphere_projection(torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4), model)
        self.steps = 0

        # Injection trains on the same games the warm start did, and no others. Without this the
        # held-out games are fed to the policy a few thousand times over a long run, and the
        # agreement figure quietly stops measuring generalisation -- the same way the first
        # synth+human warm start read 65% "held out" because it had been fitted on all 280 games.
        game = np.asarray(self.ds._column("game"))
        games = np.unique(game)
        rng = np.random.default_rng(holdout_seed)
        rng.shuffle(games)
        held = set(games[:max(1, int(holdout_frac * len(games)))].tolist())
        self.train_idx = np.flatnonzero(
            np.fromiter((g not in held for g in game), dtype=bool, count=len(game)))
        self.held_out_games = len(held)

        #: P4 arm B: only the setup placements (the observation's phase slot is 0 in SETUP), and
        #: the policy term only. A human value target at the setup is an outcome ~400 plies away
        #: from a population whose later play is nothing like ours; the point is the opening.
        self.setup_only = bool(setup_only)
        if self.setup_only:
            obs_col = self.ds._column("obs")
            phase = np.asarray(obs_col[:, setup_phase_slot()], dtype=np.float32)
            setup_rows = phase < (0.5 / 6.0)
            self.train_idx = self.train_idx[setup_rows[self.train_idx]]
            if len(self.train_idx) < batch_size:
                raise ValueError(f"only {len(self.train_idx)} setup samples in {dataset_path}")

        self._obs = self.ds._column("obs")
        self._mask = self.ds._column("mask")
        self._act = self.ds._column("action")
        self._win = self.ds._column("win")
        self._vp = self.ds._column("vp")
        self._has = self.ds._column("has_outcome")
        self._rng = np.random.default_rng(20260907)

    def _next(self):
        idx = np.sort(self._rng.choice(self.train_idx, size=self.batch_size, replace=False))
        mask = np.unpackbits(np.asarray(self._mask[idx]), axis=1)[:, :ActionEncoder.BASE_ACTION_SIZE]
        return (
            torch.from_numpy(np.asarray(self._obs[idx], dtype=np.float32)).to(self.device),
            torch.from_numpy(mask.astype(np.uint8)).to(self.device),
            torch.from_numpy(np.asarray(self._act[idx], dtype=np.int64)).to(self.device),
            torch.from_numpy(np.asarray(self._win[idx], dtype=np.float32)).to(self.device),
            torch.from_numpy(np.asarray(self._vp[idx], dtype=np.float32)).to(self.device),
            torch.from_numpy(np.asarray(self._has[idx], dtype=np.float32)).to(self.device),
        )

    def maybe_step(self, iteration: int) -> float:
        if iteration % self.every:
            return 0.0
        b_obs, b_mask, b_act, b_val, b_vp, b_has = self._next()
        self.model.train()
        logits, v_win, v_vp = self.model(b_obs, b_mask)
        denom = b_has.sum().clamp(min=1.0)
        if self.setup_only:
            loss = self.weight * F.cross_entropy(logits, b_act)
        else:
            loss = self.weight * (
                F.cross_entropy(logits, b_act)
                + 0.5 * (((v_win.squeeze(-1) - b_val) ** 2 * b_has).sum() / denom)
                + 0.05 * (((v_vp.squeeze(-1) - b_vp) ** 2 * b_has).sum() / denom))
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.opt.step()
        self.steps += 1
        return float(loss.item())


def run_search_distillation(
    model: nn.Module,
    dataset_path: str,
    output_checkpoint_path: str,
    epochs: int = 2,
    batch_size: int = 512,
    lr: float = 1e-4,
    max_games: Optional[int] = None,
    device: Optional[Union[torch.device, str]] = None,
) -> Dict[str, float]:
    """P15-X4a step 3: pull the policy toward the searcher's visit distribution.

    Cross-entropy against a SOFT target -- the searcher's normalised visit counts -- on the
    decisions a searcher actually answered. Not the played action: the played action is the raw
    policy's own, and training on it is behaviour cloning of the thing being improved.

    **The value head is left alone.** No value term, because X4a asks one question -- is the
    search edge expressible as a policy? -- and a value loss would move a second thing. The trunk
    is shared, so the value head's *inputs* still shift; that is unavoidable without freezing the
    trunk, and it is why the run is rated rather than assumed.

    Small LR by default (1e-4 against BC's 1e-3): this starts from a trained policy and is meant
    to bend it, not retrain it.
    """
    dev = resolve_device(device)
    model.to(dev)
    model.train()
    optimizer = register_sphere_projection(torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4), model)

    if os.path.isdir(dataset_path):
        raise ValueError(
            f"{dataset_path} is a directory. Search-target distillation reads a single "
            "jsonl.gz produced by tools/generate_search_targets.py.")

    print(f"=== Search-target distillation from {dataset_path} ===", flush=True)
    meta_path = dataset_path + ".meta.json"
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        print(f"    targets from {meta.get('searcher')} at commit "
              f"{str(meta.get('commit'))[:10]} (dirty={meta.get('git_dirty')})", flush=True)
    else:
        print("    WARNING: no sidecar metadata; the searcher's configuration is unrecorded",
              flush=True)

    # P23: a dataset played in the E4.1 view must be replayed in it (its composed actions do not
    # exist in E4), and the distilled network then decides in that view.
    merged = False
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            merged = bool(json.load(f).get("merged_influence", False))
    if merged:
        print("    dataset played in the E4.1 merged-influence view: replaying in it", flush=True)

    stats = {"samples": 0.0, "final_loss": 0.0, "final_agreement": 0.0, "final_top1_kl": 0.0}
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        seen = 0
        loss_sum = 0.0
        agree = 0
        for b_obs, b_mask, b_pi, _b_dt in WarmupDataset(dataset_path).stream_policy_batches(
                features=model_obs_features(model),
                batch_size=batch_size, max_games=max_games, device=dev, merged=merged):
            logits, _v_win, _v_vp = model(b_obs, b_mask)
            logp = F.log_softmax(logits, dim=-1)
            # Soft cross-entropy. The target is zero outside the legal set, so masked logits
            # (-1e9) contribute nothing and cannot produce a NaN.
            loss = -(b_pi * logp).sum(dim=-1).mean()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            n = b_obs.size(0)
            seen += n
            loss_sum += float(loss.item()) * n
            agree += int((logits.argmax(-1) == b_pi.argmax(-1)).sum().item())

        dt = max(1e-2, time.time() - t0)
        stats.update({"samples": float(seen),
                      "final_loss": loss_sum / max(1, seen),
                      "final_agreement": agree / max(1, seen)})
        print(f"  epoch {epoch}/{epochs} | {seen:,} targets ({seen/dt:.0f}/s) | "
              f"CE {stats['final_loss']:.4f} | top-1 agreement with the searcher "
              f"{stats['final_agreement']:.1%}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(output_checkpoint_path)) or ".", exist_ok=True)
    torch.save(model.state_dict(), output_checkpoint_path)
    print(f"  wrote {output_checkpoint_path}", flush=True)
    if merged:
        # A checkpoint's action view is read from its directory (tools/lib/action_view.py). Say
        # this one decides in E4.1, or every tournament and probe would show it E4 masks.
        meta_out = os.path.join(os.path.dirname(os.path.abspath(output_checkpoint_path)),
                                "metadata.json")
        if os.path.exists(meta_out):
            with open(meta_out, encoding="utf-8") as f:
                existing = json.load(f)
            if not existing.get("merged_influence", False):
                raise RuntimeError(f"{meta_out} records an E4 view; the distilled checkpoint "
                                   "decides in E4.1. Write it to its own directory.")
        else:
            with open(meta_out, "w", encoding="utf-8") as f:
                json.dump({"merged_influence": True, "merged_influence_from_step": 0,
                           "distilled_from_dataset": dataset_path}, f, indent=1)
            print(f"  wrote {meta_out} (E4.1 view)", flush=True)
    return stats


def run_behavioral_cloning_warmup(
    model: nn.Module,
    dataset_path: str,
    output_checkpoint_path: str,
    epochs: int = 5,
    batch_size: int = 1024,
    lr: float = 1e-3,
    max_games: Optional[int] = None,
    device: Optional[Union[torch.device, str]] = None,
) -> None:
    dev = resolve_device(device)
    model.to(dev)
    model.train()
    optimizer = register_sphere_projection(torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4), model)

    # A directory is the human corpus; a file is the self-play set. They differ in more than
    # storage: roughly half the human games stop mid-recording and have no outcome, so their
    # positions carry a policy target and no value target, and the batches say which.
    human = os.path.isdir(dataset_path)
    kind = "Human Corpus" if human else "Self-Play"
    print(f"=== Loading Warm-up Dataset ({kind}, streaming) from: {dataset_path} ===", flush=True)
    t0 = time.time()

    def _batches():
        if human:
            ds_h = HumanCorpusDataset(dataset_path)
            print(f"    {len(ds_h):,} samples, "
                  f"{ds_h.meta['samples_with_outcome']:,} with a value target "
                  f"({ds_h.meta['games']} games)", flush=True)
            for batch in ds_h.stream_batches(batch_size=batch_size, device=dev):
                yield batch
        else:
            for b in WarmupDataset(dataset_path).stream_batches(
                features=model_obs_features(model),
                batch_size=batch_size, max_games=max_games, device=dev, shuffle_buffer_size=4096
            ):
                # Every self-play position has an outcome, so the value target always counts.
                yield (b[0], b[1], b[2], b[3], b[4], torch.ones_like(b[3]))

    for epoch in range(1, epochs + 1):
        t_epoch = time.time()
        total_loss = 0.0
        correct_actions = 0
        samples_seen = 0

        for b_obs, b_mask, b_act, b_val, b_vp, b_has in _batches():
            logits, v_win, v_vp = model(b_obs, b_mask)
            policy_loss = F.cross_entropy(logits, b_act)
            # Masked, not dropped: a position from a game whose recording stopped still shows
            # what the human played, so it belongs in the policy loss and not the value loss.
            # Averaging over the whole batch instead would quietly scale the value term by
            # whatever fraction of it happened to be settled.
            denom = b_has.sum().clamp(min=1.0)
            val_win_loss = ((v_win.squeeze(-1) - b_val) ** 2 * b_has).sum() / denom
            val_vp_loss = ((v_vp.squeeze(-1) - b_vp) ** 2 * b_has).sum() / denom

            loss = policy_loss + 0.5 * val_win_loss + 0.05 * val_vp_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            preds = torch.argmax(logits, dim=-1)
            correct_actions += (preds == b_act).sum().item()
            cur_b_size = b_obs.size(0)
            total_loss += loss.item() * cur_b_size
            samples_seen += cur_b_size

            if samples_seen % 100000 < batch_size:
                cur_l = total_loss / max(1, samples_seen)
                cur_acc = (correct_actions / max(1, samples_seen)) * 100.0
                dt = max(1e-2, time.time() - t_epoch)
                print(f"  Epoch {epoch:2d}/{epochs:2d} | {samples_seen:,} samples ({samples_seen/dt:.0f} samples/s) | Loss: {cur_l:.4f} | Acc: {cur_acc:.2f}%", flush=True)

        avg_loss = total_loss / max(1, samples_seen)
        acc = (correct_actions / max(1, samples_seen)) * 100.0
        dt = max(1e-2, time.time() - t_epoch)
        # The in-batch figure scores every point of a play against the exact index the
        # demonstration happened to record, which marks a reordered-but-identical placement wrong.
        # Agreement is the measure that does not: it scores a play on the multiset of countries,
        # excluding coups and realignments where a die between points makes the order real. It
        # needs an unshuffled pass, since a play's points have to stay together.
        agree = evaluate_dataset(model, dataset_path, dev, max_samples=_AGREEMENT_SAMPLE)
        model.train()
        print(f"  Epoch {epoch:2d}/{epochs:2d} COMPLETED in {dt:.1f}s | Loss: {avg_loss:.4f} | "
              f"Strict Acc: {acc:.2f}% | Agreement: {agree.unordered:.2f}% "
              f"(ordered {agree.ordered:.2f}%, {agree.decisions:,} decisions) | "
              f"Total Samples: {samples_seen:,}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(output_checkpoint_path)), exist_ok=True)
    torch.save(model.state_dict(), output_checkpoint_path)
    print(f"=== Warm-up Complete in {time.time() - t0:.1f}s. Saved to: {output_checkpoint_path} ===", flush=True)


@preserves_training_rng
def evaluate_and_log_snapshot(
    model: nn.Module,
    opponents: List[PlayerAgent],
    elapsed_seconds: int,
    out_dir: str,
    report_path: str,
    games_per_side: int = 25,
    device: Optional[Union[torch.device, str]] = None,
    add_to_opponents_after: bool = True,
    arch: str = "v2",
    decisive_games: int = 128,
    position_games: int = 128,
    blunder_games: int = 32,
    num_baselines: int = 0,
    max_snapshot_opponents: int = 4,
    merged_influence: bool = False,
    forced_opening: Optional[str] = None,
    macro_influence: bool = False,
) -> Dict[str, float]:
    dev = resolve_device(device)
    snap_name = f"snapshot_{elapsed_seconds}s"
    # The model is evaluated in the action view it trains in (P23), probes included -- except P42's macro view,
    # whose probes still build base masks: they read its base policy, a diagnostic; its matches play the macro view.
    current_agent = NeuralAgent(model=model, device=dev, name=snap_name,
                                merged_influence=merged_influence, macro_influence=macro_influence)
    if forced_opening:
        # --forced-opening: the run never learns its setup, so its match evals play the opening
        # it trained from. (The probes below still let the model set up for itself.)
        setattr(current_agent, "forced_opening", forced_opening)

    # Decisive-decision rates. These move long before win rate does, because a forced win
    # or avoidable forced loss arises at well under 1% of decisions -- rare enough to be
    # invisible in aggregate results, decisive enough that each one is a whole game.
    decisive_metrics: Dict[str, float] = {}
    try:
        # Batched: the single-state loop spends 96.9% of its time in the policy forward,
        # so handing the GPU one state at a time was the whole cost.
        stats = measure_decisive_batched(model, num_envs=decisive_games,
                                         merged_influence=merged_influence)
        decisive_metrics = stats.as_metrics()
        print(f"  decisive: takes {stats.win_take_rate * 100:.0f}% of {stats.win_available} forced wins | "
              f"avoids {stats.loss_avoid_rate * 100:.0f}% of {stats.loss_avoidable} avoidable losses",
              flush=True)
    except Exception as exc:
        print(f"  (decisive probe unavailable: {exc})", flush=True)

    # Position diagnostics. Win rate plateaus while the play underneath stays incoherent;
    # these read the board instead. empty_battlegrounds_turn8 is the sharpest -- roughly a
    # quarter of battlegrounds sit untouched from turn 8 on, always the same ones, and the
    # count stops falling rather than slowly improving.
    # Named mistakes, with their denominators. These ran only in tools/play_match.py before,
    # so nothing was tracking them during training -- which is where they matter, because a
    # policy can gain Elo while learning the mistakes better rather than fewer.
    # Run at both evaluation temperatures (see BLUNDER_PROBES): 0.1, which is how tournaments
    # and replays sample, and 1.0, which is the distribution the PPO ratio actually optimises.
    # The probe is the cheap part of a snapshot evaluation -- 1.6s of ~20s measured, against 9.4s
    # for the decisive probe -- so the second pass buys the comparison for well under a percent.
    blunder_metrics: Dict[str, float] = {}
    for _temperature, _prefix in BLUNDER_PROBES:
        try:

            counts = measure_blunders_batched(
                model, num_games=blunder_games, temperature=_temperature,
                merged_influence=merged_influence)
            blunder_metrics.update(counts.metrics(prefix=_prefix))
            print(f"  blunders (tau={_temperature}):\n" + counts.summary(), flush=True)
        except Exception as e:
            print(f"  blunder probe at tau={_temperature} failed ({e}); continuing", flush=True)

    position_metrics: Dict[str, float] = {}
    try:
        # Batched: ~106k decisions/sec against ~890 for the one-state-at-a-time loop, so
        # this costs seconds rather than minutes of every snapshot evaluation.
        profile = profile_self_play_batched(model, num_envs=position_games,
                                            merged_influence=merged_influence)
        position_metrics = profile["scalars"]
        print(f"  positions: {profile['scalars']['diag/empty_battlegrounds_turn8']:.1f} empty / "
              f"{profile['scalars']['diag/uncontrolled_battlegrounds_turn8']:.1f} uncontrolled "
              f"battlegrounds at turn 8 | "
              f"{100 * profile['scalars']['diag/salvageable_frac_turn6']:.0f}% salvageable at turn 6",
              flush=True)
        with open(report_path, "a", encoding="utf-8") as f:
            f.write(f"\n<details><summary>Positions @ {elapsed_seconds}s</summary>\n\n```\n"
                    f"{format_report(profile)}\n```\n</details>\n\n")
    except Exception as exc:
        print(f"  (position diagnostics unavailable: {exc})", flush=True)

    if games_per_side <= 0:
        # A zero budget means "do not evaluate", which is a reasonable thing to ask for on a
        # smoke run. It used to reach BatchMatchRunner and divide by a chunk size of zero.
        print(f"\n--- Skipping snapshot evaluation @ {elapsed_seconds}s "
              f"(--eval-games-per-side is {games_per_side}) ---", flush=True)
        return {}

    print(f"\n--- Evaluating Newest Snapshot @ {elapsed_seconds}s against {len(opponents)} Opponents ({games_per_side*2} games each) ---", flush=True)
    report_entry = [f"### Snapshot @ {elapsed_seconds}s (Evaluated against {len(opponents)} baselines / past snapshots)\n\n"]
    report_entry.append("| Opponent | Overall Win Rate | As US Win Rate | As USSR Win Rate | Top Loss Causes (US) | Top Loss Causes (USSR) |\n")
    report_entry.append("|:---|:---:|:---:|:---:|:---|:---|\n")

    # Win rate against each fixed baseline, which is the curve this whole evaluation exists to
    # produce and which used to reach only the markdown table. Keyed by opponent name, so only the
    # baselines qualify: the snapshot opponents are renamed every interval and would each start a
    # new series that stops one interval later.
    eval_metrics: Dict[str, float] = {}

    for idx, opp in enumerate(opponents):
        res = BatchMatchRunner.play_parallel_matchup(
            current_agent, opp, games_per_side=games_per_side, device=dev, temperature=0.1)
        wr_tot = res["win_rate_a"] * 100.0
        wr_us = res["win_rate_a_as_us"] * 100.0
        wr_ussr = res["win_rate_a_as_ussr"] * 100.0

        top_us = ", ".join([f"{k} ({v})" for k, v in sorted(res["causes_loss_us"].items(), key=lambda x: x[1], reverse=True)]) or "None (0 losses)"
        top_ussr = ", ".join([f"{k} ({v})" for k, v in sorted(res["causes_loss_ussr"].items(), key=lambda x: x[1], reverse=True)]) or "None (0 losses)"

        print(f"  vs {opp.name:<25s} -> Overall: {wr_tot:5.1f}% ({res['a_wins']}W-{res['b_wins']}L) | US: {wr_us:5.1f}% ({res['a_wins_as_us']}W-{res['a_losses_as_us']}L) | USSR: {wr_ussr:5.1f}% ({res['a_wins_as_ussr']}W-{res['a_losses_as_ussr']}L)", flush=True)
        print(f"       Losses as US:   {top_us}", flush=True)
        print(f"       Losses as USSR: {top_ussr}", flush=True)

        if idx < num_baselines:
            eval_metrics[f"eval_win_rate_{opp.name}"] = float(res["win_rate_a"])
            eval_metrics[f"eval_win_rate_{opp.name}_as_us"] = float(res["win_rate_a_as_us"])
            eval_metrics[f"eval_win_rate_{opp.name}_as_ussr"] = float(res["win_rate_a_as_ussr"])

        report_entry.append(f"| **{opp.name}** | **{wr_tot:.1f}%** ({res['a_wins']}W-{res['b_wins']}L) | {wr_us:.1f}% ({res['a_wins_as_us']}W-{res['a_losses_as_us']}L) | {wr_ussr:.1f}% ({res['a_wins_as_ussr']}W-{res['a_losses_as_ussr']}L) | {top_us} | {top_ussr} |\n")

    report_entry.append("\n---\n\n")
    print("-" * 80 + "\n", flush=True)

    with open(report_path, "a", encoding="utf-8") as f:
        f.write("".join(report_entry))

    if add_to_opponents_after:
        if arch == "v1":
            frozen_net = create_coldwar_net(dev)
        else:
            # Shaped from the model being evaluated, not from the factory defaults. The card
            # block width and whether the history branch exists are both configurable now, and a
            # frozen copy built at defaults simply fails to load a configured policy -- and it
            # fails at the first snapshot rather than at startup, hours in.
            # Every dimension read off the model. Listing them by hand has failed twice.
            #
            # This was an ALLOW-LIST -- `arch in ("v2", "mlp")` -- and adding `ladder` to the CLI
            # without adding it here sent a 3.18M-parameter ladder model down the v1 branch,
            # which built a 512-wide trunk for a 480-wide checkpoint and died at the first
            # snapshot: exactly the failure the paragraph above describes, for the third time.
            # Inverted, so a new architecture gets the model-derived copy by default and only
            # the legacy v1 backbone is special-cased.
            frozen_net = create_like(model, dev)
        frozen_net.load_state_dict(model.state_dict())
        set_age_count(frozen_net, age_count_of(model))
        frozen_net.to(dev)
        frozen_net.eval()
        opponents.append(NeuralAgent(model=frozen_net, device=dev, name=f"Snapshot_{elapsed_seconds}s"))
        # Evaluate against the baselines plus only the most recent snapshots. The opponent
        # list otherwise grows by one every interval, so eval cost is quadratic in run
        # length: the last evaluation of a 3-hour run faced 14 opponents and took 957s
        # against a 900s snapshot interval, which starved training entirely. Older
        # snapshots are also the least informative comparison for a policy that has moved
        # well past them.
        if max_snapshot_opponents > 0:
            excess = len(opponents) - num_baselines - max_snapshot_opponents
            if excess > 0:
                del opponents[num_baselines:num_baselines + excess]

    return {**decisive_metrics, **position_metrics, **blunder_metrics, **eval_metrics}


def run_post_training_tournament(
    checkpoint_dir: str,
    additional_models: Optional[List[str]] = None,
    games_per_side: int = 500,
    device: Optional[Union[torch.device, str]] = None,
) -> None:
    dev = resolve_device(device)
    print("\n" + "=" * 80, flush=True)
    print(" LAUNCHING POST-TRAINING MASSIVE TOURNAMENT BENCHMARK", flush=True)
    print("=" * 80 + "\n", flush=True)

    # Snapshots only. `discover_checkpoints` lists every .pt, which is right for
    # `tools/inspect_checkpoints.py` but wrong here: a run directory also holds `resume_*.pt` and
    # `resume_state.pt`, which carry optimizer and numpy RNG state rather than a policy. Those
    # cannot be loaded under `weights_only=True`, so entering one as a tournament model raises
    # UnpicklingError and takes the whole post-training tournament down with it -- which is how
    # E4-02-01 lost its tournament after completing all 240M steps.
    ckpts = discover_checkpoints(checkpoint_dir)
    models_to_evaluate = [c["path"] for c in ckpts
                          if os.path.basename(c["path"]).startswith("snapshot_")]
    if not models_to_evaluate:
        print("  no snapshot_*.pt in the run directory; skipping the tournament", flush=True)
        return

    baselines = additional_models or ["heuristic", "random"]
    for b in baselines:
        if b not in models_to_evaluate:
            models_to_evaluate.append(b)

    report_out = os.path.join(checkpoint_dir, "final_tournament_report.md")
    json_out = os.path.join(checkpoint_dir, "final_tournament_results.json")

    run_massive_tournament(
        model_specs=models_to_evaluate,
        games_per_side=games_per_side,
        device=str(dev),
        anchor_model="HeuristicBot",
        anchor_elo=1500.0,
        output_report=report_out,
        output_json=json_out,
    )



#: Written beside the snapshots and overwritten each time one is taken. Separate from
#: `snapshot_*.pt` on purpose: those are bare state dicts that every evaluation tool, the
#: tournament runner and `load_agent` all read directly, and widening them into a dict of
#: dicts would break each of those readers silently.
RESUME_FILENAME = "resume_state.pt"

#: Per-snapshot resume states sit beside their snapshot under this name, so any snapshot can be
#: branched from and not only the run's end. resume_state.pt remains the newest one, which is what
#: an ordinary continuation wants and what --resume <dir> resolves to.
RESUME_AT_STEPS = "resume_{steps}steps.pt"


def resume_states_in(run_dir: str) -> Dict[int, str]:
    """Step count -> path, for every branch point a run directory offers."""
    found: Dict[int, str] = {}
    try:
        names = os.listdir(run_dir)
    except OSError:
        return found
    for name in names:
        m = re.fullmatch(r"resume_(\d+)steps\.pt", name)
        if m:
            found[int(m.group(1))] = os.path.join(run_dir, name)
    return found


#: A league member on disk: `snapshot_<n>steps.pt`, optionally behind a prefix (a published
#: exploiter snapshot is `<run>_snapshot_<n>steps.pt`). Not `pool_*` or `resume_*`, and not
#: `snapshot_final.pt` / `snapshot_0s.pt`, which are copies or the untrained start.
LEAGUE_SNAPSHOT_RE = re.compile(r"(?:^|_)snapshot_(\d+)steps\.pt$")


def scan_league_snapshots(dirs: Sequence[str], seen: Set[str],
                          settle_seconds: float = 20.0) -> List[str]:
    """P24: snapshot files in `dirs` not in `seen`, oldest first by modification time.

    A file modified within the last `settle_seconds` is left for the next scan rather than read
    while it may still be being written. Symlinks are followed, and `seen` holds resolved paths,
    so a snapshot published under two names is taken once.
    """
    now = time.time()
    found: List[Tuple[float, str]] = []
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if not LEAGUE_SNAPSHOT_RE.search(f):
                continue
            path = os.path.realpath(os.path.join(d, f))
            if path in seen or not os.path.isfile(path):
                continue
            mtime = os.path.getmtime(path)
            if now - mtime < settle_seconds:
                continue
            found.append((mtime, path))
    return [q for _, q in sorted(found)]


def league_member_seat(path: str) -> Optional[int]:
    """P45: the seat a league member was trained in, from its run's `metadata.json` -- +1 for a run locked to
    the US (`opponent_lock_side` "us"), -1 for the USSR, None for an unlocked run. The run is the directory the
    snapshot really lives in (a league directory of links is followed). A snapshot whose run has no readable
    metadata is refused: seating it by guess is the defect this exists to remove."""
    run_dir = os.path.dirname(os.path.realpath(path))
    meta_path = os.path.join(run_dir, "metadata.json")
    try:
        with open(meta_path) as f:
            meta = json.load(f)
    except (OSError, ValueError) as exc:
        raise ValueError(f"league member {path}: no readable metadata.json in {run_dir} ({exc}); its seat "
                         f"cannot be known") from exc
    side = meta.get("opponent_lock_side")
    if side not in (None, "us", "ussr"):
        raise ValueError(f"league member {path}: unknown opponent_lock_side {side!r} in {meta_path}")
    return {"us": 1, "ussr": -1, None: None}[side]


def resolve_resume(resume: str) -> str:
    """The resume state a --resume argument names.

    Accepts a file, a run directory (its newest state), or `<run_dir>:<steps>` / `<run_dir>@<steps>`
    to branch from a particular snapshot. A step count that does not exist is an error listing what
    the directory has, rather than a silent fall back to the newest -- resuming from the wrong point
    produces a run that looks entirely normal and answers a different question.
    """
    for sep in (":", "@"):
        if sep in resume:
            head, _, tail = resume.rpartition(sep)
            if head and tail.isdigit():
                want = int(tail)
                states = resume_states_in(head)
                if want not in states:
                    have = ", ".join(f"{k:,}" for k in sorted(states)) or "none"
                    raise FileNotFoundError(
                        f"{head} has no resume state at {want:,} steps. Available: {have}. "
                        f"(Per-snapshot states are only written by runs since they were added; "
                        f"an older run has just its final {RESUME_FILENAME}.)")
                return states[want]
    if os.path.isfile(resume):
        return resume
    return os.path.join(resume, RESUME_FILENAME)


_RUN_DIR_NAME_RE: Final = re.compile(r"^(?P<name>[^_]+)_\d{8}_\d{6}$")


def continuation_dir(resume: Optional[str], run_name: Optional[str]) -> Optional[str]:
    """The run directory an unchanged continuation writes into, or None for a new one.

    A run is one directory: continuing it under its own name from its newest state appends to
    its metrics, TensorBoard and snapshots, and adds a leg to its metadata, instead of opening a
    `<name>_<timestamp>` directory per leg. Not in place: a resume under another name (a branch
    -- a new seed, recipe or architecture is another run), from an earlier state than the newest
    (whose later snapshots would collide), or through a link directory of an old-scheme run
    (`tools/scripts/run_codes.py --link`), whose files belong to the original. A run still alive
    in that directory is an error, not a second writer.
    """
    if not resume or not run_name:
        return None
    src = os.path.abspath(resolve_resume(resume))
    d = os.path.dirname(src)
    m = _RUN_DIR_NAME_RE.match(os.path.basename(d))
    if not m or m.group("name") != run_name:
        return None
    if os.path.islink(os.path.join(d, "metadata.json")) or not os.path.isfile(os.path.join(d, "metadata.json")):
        return None
    states = resume_states_in(d)
    if os.path.basename(src) != RESUME_FILENAME:
        sm = re.fullmatch(r"resume_(\d+)steps\.pt", os.path.basename(src))
        if not sm or (states and int(sm.group(1)) < max(states)):
            return None
    try:
        with open(os.path.join(d, "run.pid"), encoding="utf-8") as f:
            pid = int(f.read().strip())
        if pid != os.getpid():
            os.kill(pid, 0)
            raise RuntimeError(f"{d} is still being written by process {pid}; stop it before "
                               "continuing the run")
    except (OSError, ValueError):
        pass                                      # no pid file, or its process is gone
    return d


def with_leg(previous: Dict[str, Any], current: Dict[str, Any]) -> Dict[str, Any]:
    """Metadata for a run continued in place: the current leg's settings at the top level (what
    every tool reads), and every leg -- its commit, flags, description, step range -- in `legs`.
    A directory written before legs existed becomes its own first leg."""
    legs = list(previous.get("legs") or [{k: v for k, v in previous.items() if k != "legs"}])
    out = dict(current)
    out["legs"] = legs + [dict(current)]
    return out


def record_start_steps(metadata_path: str, steps: int) -> None:
    """Note the step this leg started from, once the resume state has said it."""
    try:
        with open(metadata_path, encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return
    meta["start_steps"] = int(steps)
    if meta.get("legs"):
        meta["legs"][-1]["start_steps"] = int(steps)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


#: The metadata fields that define a learning-rate schedule: a continuation leg whose fields all match its
#: predecessor's is the same schedule, still counting from where that one started.
_LR_SCHEDULE_FIELDS: Final = ("lr", "lr_schedule", "lr_schedule_every", "lr_schedule_values", "lr_schedule_span",
                              "lr_min")


def resolve_lr_schedule_start(given: Optional[int], resume_steps: int, legs: Sequence[Dict[str, Any]],
                              in_place: bool) -> int:
    """The step the learning-rate schedule counts from (P28 step 2).

    An explicit --lr-schedule-start wins. A new run or a branch counts from its own start, so a schedule
    switched on at a resume point leaves the steps already trained as they were. An unchanged continuation
    in place (`legs`: the run's metadata legs, this one last) carries on with the schedule the previous leg
    ran: restarting it at each leg ran a step schedule's first rate again (R8 continued at 165M ran 3e-4 at
    230M, not 3e-5). The previous leg's start is its recorded resolution, or its explicit start, or -- a leg
    written before resolutions were recorded, which restarted the schedule where it began -- the step it
    started from; so continuing such a run keeps the rate it was training at, never jumps.
    """
    if given is not None:
        return int(given)
    if not in_place or len(legs) < 2:
        return int(resume_steps)
    current, previous = legs[-1], legs[-2]
    if any(previous.get(k) != current.get(k) for k in _LR_SCHEDULE_FIELDS):
        return int(resume_steps)
    for key in ("lr_schedule_start_resolved", "lr_schedule_start"):
        if previous.get(key) is not None:
            return int(previous[key])
    return int(previous.get("start_steps", 0) or 0)


def record_lr_schedule_start(metadata_path: str, start: int) -> None:
    """Note the step this leg's learning-rate schedule counts from, once resolved, so a later
    continuation keeps it and launch_flags.py can show it."""
    try:
        with open(metadata_path, encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return
    meta["lr_schedule_start_resolved"] = int(start)
    if meta.get("legs"):
        meta["legs"][-1]["lr_schedule_start_resolved"] = int(start)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def locate_pool_members(saved_pool: Dict[str, Any],
                        run_snapshots: Dict[int, str]) -> Tuple[List[int], List[str]]:
    """The recorded pool members whose weights can still be found: (steps, paths), in order.

    A member's recorded path wins when the file exists -- that is how a member written by an
    earlier leg of the lineage, which lives in that leg's run directory, survives a continuation
    into a new one. Otherwise it is looked up by step among `run_snapshots` (step -> path), the
    resumed run's own snapshots; states written before paths were recorded only have this. A
    member found by neither is dropped, and the caller reports how many.
    """
    want = [int(x) for x in saved_pool.get("steps", [])]
    want_paths = list(saved_pool.get("paths") or [""] * len(want))
    steps: List[int] = []
    paths: List[str] = []
    for w, q in zip(want, want_paths):
        if q and os.path.isfile(q):
            steps.append(w)
            paths.append(q)
        elif w in run_snapshots:
            steps.append(w)
            paths.append(run_snapshots[w])
    return steps, paths


def refuse_future_pool_snapshots(snapshot_steps: Sequence[int], resume_step: int, run_dir: str) -> None:
    """Audit T-17: a pool rebuilt from a run directory's snapshots on a branch from <run_dir>:<steps> (no recorded
    pool, or --reset-opponent-pool) would take snapshots written after the branch point -- opponents from its own
    future. Refused.

    TODO(pool): rebuild from the snapshots at or before the resume step only, before the opponent pool is used
    again."""
    future = sorted(n for n in snapshot_steps if n > resume_step)
    if future:
        raise ValueError(f"rebuilding the opponent pool from {run_dir} would include {len(future)} snapshot(s) written "
                         f"after the resume state's {resume_step:,} steps (first {future[0]:,}); unsupported until "
                         f"the rebuild filters them (TODO(pool) in generic_trainer.py)")


def _env_game_rng_state(trainer: Any) -> Optional[Dict[str, Any]]:
    env = getattr(trainer, "env", None)
    return env.game_rng_state() if isinstance(env, TsVectorizedEnv) else None


#: The seeds a run records (metadata.json, and each resume state): `seed` and the three streams it defaults to.
#: `seed_init` is not among them: a resume restores the weights, so the initialisation stream is spent.
SEED_COMPONENTS: Tuple[str, ...] = ("seed", "seed_sampling", "seed_env", "seed_pool")


def resolved_seeds(seed: Optional[int], seed_sampling: Optional[int] = None, seed_env: Optional[int] = None,
                   seed_pool: Optional[int] = None) -> Dict[str, Optional[int]]:
    """Each stream's seed as a launch uses it: an override, or `seed`."""
    return {"seed": seed,
            "seed_sampling": seed if seed_sampling is None else int(seed_sampling),
            "seed_env": seed if seed_env is None else int(seed_env),
            "seed_pool": seed if seed_pool is None else int(seed_pool)}


def recorded_seeds(blob: Dict[str, Any], path: str, skip_current_leg: bool = False) -> Dict[str, Optional[int]]:
    """The seeds the run that wrote a resume state used, per component.

    A state written since 2026-11-22 records them (`seeds`). An older one records only `seed`; its streams are then
    read from the run's metadata.json beside it -- the latest leg launched under that seed, skipping the current
    launch's own leg when it continues the run in place (its metadata was rewritten before the state is read) --
    and, without metadata, taken to be the default decomposition (every stream at `seed`)."""
    saved = blob.get("seeds")
    if isinstance(saved, dict):
        return {k: (None if saved.get(k) is None else int(saved[k])) for k in SEED_COMPONENTS}
    seed = blob.get("seed")
    out: Dict[str, Optional[int]] = resolved_seeds(None if seed is None else int(seed))
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(path)), "metadata.json"), encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return out
    legs = list(meta.get("legs") or [meta])
    if skip_current_leg and len(legs) > 1:
        legs = legs[:-1]
    for leg in reversed(legs):
        if seed is not None and leg.get("seed") is not None and int(leg["seed"]) == int(seed):
            for k in SEED_COMPONENTS[1:]:
                if leg.get(k) is not None:
                    out[k] = int(leg[k])
            break
    return out


def seed_changes(blob: Dict[str, Any], path: str, seeds: Dict[str, Optional[int]],
                 skip_current_leg: bool = False) -> Dict[str, Tuple[Optional[int], int]]:
    """The components a resume reseeds: {component: (recorded, given)} for each one the launch gives (not None) and
    the state was not written under. An empty dict is a continuation, which restores every stream."""
    rec = recorded_seeds(blob, path, skip_current_leg)
    out: Dict[str, Tuple[Optional[int], int]] = {}
    for k in SEED_COMPONENTS:
        given, was = seeds.get(k), rec.get(k)
        if given is not None and (was is None or int(was) != int(given)):
            out[k] = (was, int(given))
    return out


def check_side_only(side_only: Optional[str], model: nn.Module, opponent_lock_side: Optional[str],
                    opponent_frac: float, update_learner_rows_only: bool) -> None:
    """A resume state holding one side's network of a --ladder-side-nets run (tools/scripts/extract_side_net.py; owner,
    2026-11-26: a seat-locked run trains that side's network alone, the other not even built) plays that seat only:
    locked to it (--opponent-lock-side), every game against the fixed opponent (--opponent-frac 1.0), and the update on
    its own rows (--update-learner-rows-only) -- the opponent's rows are the other side's positions, which this network
    must never be fitted on."""
    if side_only is None:
        return
    if side_only not in ("us", "ussr"):
        raise ValueError(f"the resume state's side_only is {side_only!r}; expected 'us' or 'ussr'")
    if is_side_split(model):
        raise ValueError(f"the resume state is the {side_only} network alone; build the model without "
                         "--ladder-side-nets / --ladder-side-heads")
    problems = [p for p, bad in (
        (f"--opponent-lock-side {side_only}", str(opponent_lock_side) != side_only),
        ("--opponent-frac 1.0", float(opponent_frac) != 1.0),
        ("--update-learner-rows-only", not update_learner_rows_only)) if bad]
    if problems:
        raise ValueError(f"the resume state is the {side_only} network of a --ladder-side-nets run alone, which plays "
                         f"that seat only; it needs {', '.join(problems)}")


#: --opponent-seat's names and seat codes.
SEAT_CODES: Dict[str, int] = {"us": 1, "ussr": -1}


def check_critic_prior(opponent_per_game: bool, opponent_frac: float, afterstate_value_coef: float,
                       predeal_value_coef: float, per_player_gae: bool, same_perspective_bootstrap: bool,
                       value_selfplay_only: bool, value_learner_only: bool) -> None:
    """--critic-prior-window's refusals (NashPGTrainer adds --side-independent-update's: it needs
    --update-learner-rows-only)."""
    # Audit T-5 (owner, 2026-11-22). The prior shifts the stored win values of pool games (and the value loss's
    # current ones) by the opponent's prior; every mechanism below reads or trains the raw, unshifted critic
    # against those shifted targets, or treats pool games another way. The afterstate and pre-deal critics are
    # shifted alike since 2026-11-28 (owner: "when playing against exploiters, don't forget to add prior to
    # critic"): their rows' values, the exact roll averages and the last-moment bootstraps at rollout time and
    # their predictions in the value loss take their game's prior with the sign of their side -- on the
    # per-player chain, the path built and tested for it (NashPGTrainer, `_prior_rows_for`).
    if not opponent_per_game:
        raise ValueError("--critic-prior-window needs --opponent-per-game: the prior is per opponent, so a game "
                         "must have one")
    if float(opponent_frac) <= 0.0:
        raise ValueError("--critic-prior-window needs an opponent pool (--opponent-frac > 0): the prior is the pool "
                         "opponent's, so without one it shifts nothing (and a learned gain has no pool to read)")
    _cp_clash = [n for n, on in (
        ("--afterstate-value-coef without --per-player-gae (the prior on its rows is built for the per-player "
         "chain only)", float(afterstate_value_coef) > 0.0 and not per_player_gae),
        ("--predeal-value-coef without --per-player-gae (the prior on its rows is built for the per-player "
         "chain only)", float(predeal_value_coef) > 0.0 and not per_player_gae),
        ("--same-perspective-bootstrap (its V(s_t+1, p_t) is never shifted)", bool(same_perspective_bootstrap)),
        ("--value-selfplay-only (an alternative treatment of pool games)", bool(value_selfplay_only)),
        ("--value-learner-only (an alternative treatment of pool games)", bool(value_learner_only)),
    ) if on]
    if _cp_clash:
        raise ValueError(f"--critic-prior-window cannot be combined with {'; '.join(_cp_clash)}")


def fixed_member_seats(opponent_checkpoints: Sequence[str], opponent_seat: Optional[str],
                       opponent_lock_side: Optional[str], opponent_frac: float, opponent_self_pool: bool,
                       league_dirs: Optional[Sequence[str]], seat_balance: bool,
                       opponent_fixed_env_sides: bool) -> Optional[List[int]]:
    """The seat each fixed --opponent-checkpoints member plays, or None where the pool does not seat them.

    --opponent-seat us|ussr (owner, 2026-11-27, the absorption arm): every fixed member plays that seat only and the
    learner the other in each of its games, one member a whole game (--opponent-per-game). The pool is the fixed
    members alone: no learner snapshot joins it (--opponent-self-pool refused) and no league. A member that is one side's
    network of a --ladder-side-nets run trained alone (tools/scripts/extract_side_net.py; `side_only_of`) must be seated
    in that side -- with --opponent-seat, or a learner locked to the other side --, never left to play both seats."""
    seats: Optional[List[int]] = None
    if opponent_seat is not None:
        if opponent_seat not in SEAT_CODES:
            raise ValueError(f"--opponent-seat is 'us' or 'ussr', got {opponent_seat!r}")
        problems = [p for p, bad in (
            ("needs --opponent-checkpoints (the members it seats)", not opponent_checkpoints),
            ("needs --opponent-frac > 0", float(opponent_frac) <= 0.0),
            ("refuses --opponent-self-pool (a learner snapshot would join the pool and play both seats)",
             bool(opponent_self_pool)),
            ("refuses --league-dirs", bool(league_dirs)),
            ("refuses --opponent-lock-side (the member's seat decides the learner's)", opponent_lock_side is not None),
            ("refuses --seat-balance (it draws the learner's seat)", bool(seat_balance)),
            ("refuses --opponent-fixed-env-sides (it fixes the learner's seat per env)", bool(opponent_fixed_env_sides)),
        ) if bad]
        if problems:
            raise ValueError("--opponent-seat " + "; ".join(problems))
        seats = [SEAT_CODES[opponent_seat]] * len(opponent_checkpoints)
    member_seat = (SEAT_CODES[opponent_seat] if opponent_seat is not None
                   else -SEAT_CODES[opponent_lock_side] if opponent_lock_side in SEAT_CODES else None)
    for path in (opponent_checkpoints or []) if float(opponent_frac) > 0.0 else []:
        side = side_only_of(path)
        if side is not None and (member_seat is None or SEAT_CODES[side] != member_seat):
            where = "both seats" if member_seat is None else ("the US seat" if member_seat == 1 else "the USSR seat")
            raise ValueError(f"opponent {path} is the {side} network of a --ladder-side-nets run trained alone, and "
                             f"this pool would play it in {where}; seat it with --opponent-seat {side}")
    return seats


def resolve_side_independent_update(given: Optional[bool], side_nets: bool, resume_file: Optional[str]) -> bool:
    """--side-independent-update as a launch takes it: as given (--side-independent-update / --no-...); else, resuming,
    what the resume state recorded (False for a state written before the option: such a run keeps its pooled update);
    else on for a new --ladder-side-nets (A39) run and off for any other (owner, 2026-11-26)."""
    if given is not None:
        return bool(given)
    if resume_file is not None:
        blob = torch.load(resume_file, map_location="cpu", weights_only=False)
        return bool(blob.get("side_independent_update", False))
    return bool(side_nets)


def tagged_resume_due(tag_from: int, total_env_steps: int, grid: int) -> bool:
    """A step-tagged resume file is due when the steps have crossed a multiple of `grid` since `tag_from` (the last
    tagged file, or this leg's start): the files then sit at the first snapshot at or past each grid step -- e.g. with
    an 80M grid and 10M snapshots at 16,000,024,576 for the 16,000M step -- instead of drifting by the interval."""
    if grid <= 0:
        return False
    return total_env_steps // grid > tag_from // grid


def save_resume_state(path: str, model: nn.Module, trainer: Any, iteration: int,
                      total_env_steps: int, elapsed_seconds: float,
                      seed: Optional[int] = None, ema: Any = None,
                      seeds: Optional[Dict[str, Optional[int]]] = None) -> None:
    """Everything needed to pick a run back up, except the environment.

    The environment is deliberately not saved: `VectorizedBatchRunner` holds 512 live games and
    has no serialisation, and restoring it is not worth building because it does not matter --
    the games are an i.i.d. stream, so continuing with fresh deals is the same experiment. What
    does matter is the optimiser moments, the reference policy, and the step counter, because
    those are what make a resumed run continue rather than restart.
    """
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": trainer.optimizer.state_dict(),
        # The parameter behind each optimizer index, so a resume maps every moment by name (audit T-14).
        "optimizer_param_names": optimizer_param_names(trainer.optimizer, model),
        "reference_state_dict": trainer.reference_net.state_dict(),
        "total_env_steps": int(total_env_steps),
        "total_iterations": int(getattr(trainer, "total_iterations", 0)),
        "iteration": int(iteration),
        "elapsed_seconds": float(elapsed_seconds),
        "torch_rng_state": torch.get_rng_state(),
        # Every CUDA device's generator (dropout and on-device sampling draw from it) and Python's
        # `random`; a state written before these were saved restores the CPU and numpy streams only.
        "torch_cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
        # The pi_ref refresh clock (NashPG): steps since the reference policy was last refreshed. A
        # resume that restarted it at 0 would postpone the next refresh by up to ref_update_freq.
        "steps_since_ref_update": (int(trainer.steps_since_ref_update)
                                   if hasattr(trainer, "steps_since_ref_update") else None),
        # The env's game-seed generator (--seed-env drives every game's seed), so a continuation keeps drawing new
        # deals instead of replaying its first leg's. None for an env without one.
        "env_game_rng_state": _env_game_rng_state(trainer),
        # Recorded so a later resume can tell "continue this run" from "branch it": restoring the
        # RNG is right for the first and wrong for the second.
        "seed": None if seed is None else int(seed),
        # Every stream's seed (SEED_COMPONENTS), so a resume that overrides one of them alone (--seed-env, ...) is
        # seen as the branch it is; without `seeds` each defaults to `seed`.
        "seeds": dict(seeds) if seeds is not None else resolved_seeds(None if seed is None else int(seed)),
        # Which snapshots the opponent pool held and how each has fared, but not their weights --
        # those are the snapshot files already beside this state. Carrying it makes a resumed pool
        # the pool the run actually had, rather than a plausible reconstruction of one. Losing it
        # is a real change to the experiment, so it should be asked for (--reset-opponent-pool),
        # not suffered.
        "opponent_pool": (trainer.opponent_pool.state_dict()
                          if getattr(trainer, "opponent_pool", None) is not None else None),
        # --wolf-seat-weight's running self-play share; a resumed run would otherwise restart it
        # at an even split and weight both seats equally until it relearned the imbalance.
        "wolf_sp_ussr": float(getattr(trainer, "wolf_sp_ussr", 0.5)),
        # P25 3j and 3k keep running state that a resume would otherwise restart: the floor's
        # EMA of the advantage spread (and its warm-up) and each seat's entropy coefficient.
        "adv_std_ema": float(getattr(getattr(trainer, "buffer", None), "adv_std_ema", 0.0)),
        "adv_std_ema_steps": float(getattr(getattr(trainer, "buffer", None), "adv_std_ema_steps", 0.0)),
        "ent_coef_seat": (dict(trainer.ent_coef_seat) if hasattr(trainer, "ent_coef_seat") else None),
        # A single-side network taken out of a --ladder-side-nets state (tools/scripts/extract_side_net.py): the seat it
        # is ("us" / "ussr"), carried so every continuation keeps playing it seat-locked; None otherwise.
        "side_only": getattr(trainer, "side_only", None),
        # --setup-entropy-floor's adaptive coefficient.
        "setup_ent_coef": float(getattr(trainer, "setup_ent_coef", 0.0)),
        # --side-independent-update, so a resume that does not name it keeps the run's own update (owner, 2026-11-26).
        "side_independent_update": bool(getattr(trainer, "side_independent_update", False)),
        # --ema-weights: the average, beside the live weights it averages. None without the flag.
        "ema_state_dict": None if ema is None else ema.state_dict(),
        # P36's gated active search: when its gate opened and the checks so far.
        "active_search": (trainer.active_search.state_dict()
                          if getattr(trainer, "active_search", None) is not None else None),
        "searched_opponent": (trainer.searched_opp.state_dict()
                              if getattr(trainer, "searched_opp", None) is not None else None),
        # --head-l2-init-coef's theta_0 (P44): the heads' initial weights, which a resume cannot rebuild.
        "head_init_state": (dict(trainer.head_init) if getattr(trainer, "head_init", None) else None),
        # --hold-norms: the norms its layers are held at, so a continuation holds the same ones and does not drift by the
        # rounding of each restart. None without the flag.
        "held_norms": None if getattr(trainer, "norm_hold", None) is None else dict(trainer.norm_hold.targets),
        # The step --level1-warmup-steps counts from: 0 for a run trained with level 1 from scratch, the branch point for
        # one that attached it (--resume-attach-level1), so a continuation mid-ramp carries the ramp on.
        "level1_warmup_start": int(getattr(trainer, "level1_warmup_start", 0)),
    }, path)


#: Training-only heads that a resumed branch may add to a state written without them: each reads the
#: trunk and is used only by its own loss, so forward() -- policy and value -- is unchanged by adding it.
_ADDABLE: Tuple[str, ...] = ("card_aux_head.", "aux_own_head.", "aux_vp_head.",
                                 "opp_legal_head.",
                                 # P59's opponent heads (the next card, the hand): training-only, zero last layers
                                 "opp_card_head.", "opp_hand_head.",
                                 # zero-initialised, so the policy starts exactly as the saved one
                                 "branch_head_net.", "play_mode_head_net.",
                                 # Cell A's region attention: a zero output projection, registered last
                                 "region_attn.",
                                 # --ladder-head-norm: LayerNorms in the heads that have none, registered last
                                 "head_norms.",
                                 # P46c's prior gain: a critic output forward() never reads, zero at the start
                                 "prior_gain_head.",
                                 # --ladder-logit-cap: a constant, no weights; the greedy move is
                                 # unchanged and the sampled policy moves by the cap alone
                                 "logit_cap")
#: ... and the same heads in a side-split network's USSR copy (--ladder-side-heads / --ladder-side-nets), added with
#: their originals. The copies themselves are never addable: a shared state resumed into a side-split network refuses.
ADDABLE_HEADS: Tuple[str, ...] = _ADDABLE + tuple(f"{c}.{p}" for c in SIDE_COPIES for p in _ADDABLE)


def _load_allowing_added_heads(module: nn.Module, state: Dict[str, Any],
                               also: Tuple[str, ...] = ()) -> List[str]:
    """Load `state`; the only keys allowed to be missing are those of an ADDABLE_HEADS head (or an `also` prefix:
    a grown module, --resume-grow-sphere) the module has and the state lacks. Anything else missing, or anything
    unexpected, refuses."""
    missing, unexpected = module.load_state_dict(state, strict=False)
    stale = [k for k in missing if not k.startswith(ADDABLE_HEADS + also)]
    if stale or unexpected:
        raise RuntimeError(f"resume state does not match {type(module).__name__}: missing {stale}, "
                           f"unexpected {list(unexpected)}")
    return list(missing)


#: Level 1's parameters (P67, ai/models/level1.py) in a network and in its --ladder-side-nets USSR copy.
LEVEL1_PREFIXES: Tuple[str, ...] = ("level1.",) + tuple(f"{c}.level1." for c in SIDE_COPIES)


def _check_attach_level1(path: str, blob: Mapping[str, Any], model: nn.Module, reshaped: bool) -> None:
    """Refuse what --resume-attach-level1 is not defined for (`reshaped`: another option rebuilds the saved network in
    the same resume)."""
    if getattr(model, "level1", None) is None:
        raise ValueError("--resume-attach-level1 needs a model with level 1 (--ladder-level1-layers)")
    if any(k.startswith(LEVEL1_PREFIXES) for k in blob["model_state_dict"]):
        raise ValueError(f"--resume-attach-level1: {path} already has a level 1; resume it without the option")
    if reshaped:
        raise ValueError("--resume-attach-level1 does not combine with --resume-widen, --resume-rescale-norms-from or "
                         "growing tokens, a sphere or the macro view: attach it to a state that has been through those")
    if blob.get("ema_state_dict") is not None:
        raise ValueError("--resume-attach-level1 does not grow an --ema-weights average")
    if blob.get("opponent_pool") is not None:
        raise ValueError("--resume-attach-level1: the state has an opponent pool, whose members have no level 1")
    read = [n for n, p in model.named_parameters()
            if n.startswith(LEVEL1_PREFIXES) and ".readin_" in n and bool(p.detach().any())]
    if read:
        raise RuntimeError(f"level 1's read-ins must start at zero to leave the network as it was, not {read}")


def _copy_level1_(model: nn.Module, ref: nn.Module) -> int:
    """Give `ref` (pi_ref) the network's own level 1, so at the branch the two are one network; returns the tensors."""
    mine = {k: v for k, v in model.state_dict().items() if k.startswith(LEVEL1_PREFIXES)}
    theirs = ref.state_dict()
    with torch.no_grad():
        for k, v in mine.items():
            theirs[k].copy_(v)
    return len(mine)


def steps_to_host(optimizer: torch.optim.Optimizer) -> int:
    """Put each parameter's Adam `step` back on the host, where a fresh optimizer keeps it, unless its group is fused or
    capturable (which keep it on the device); returns how many moved.

    A resume state is loaded with map_location set to the training device, and torch's load_state_dict keeps `step`
    wherever it arrived. On the device, the default (foreach) Adam reads each step with `.item()` -- two host syncs
    per parameter per optimiser step: 192 a step and 3,072 an update on A48, every resumed run since resumes began
    (the trainer profile, 2026-12-11). The step's value is the same float either way, so the update is unchanged bit
    for bit (tests/training/test_optimizer_steps_host.py)."""
    moved = 0
    for group in optimizer.param_groups:
        if group.get("fused") or group.get("capturable"):
            continue
        for p in group["params"]:
            st = optimizer.state.get(p)
            if st is None:
                continue
            step = st.get("step")
            if isinstance(step, torch.Tensor) and step.device.type != "cpu":
                st["step"] = step.to("cpu")
                moved += 1
    return moved


def _load_optimizer_state(optimizer: torch.optim.Optimizer, saved: Dict[str, Any]) -> None:
    """Load a saved optimizer state, mapping its groups onto this optimizer's when the layouts differ (a run branched
    with per-group rates, P39 arms 4/5, from a single-group state or back): the per-parameter moments carry over."""
    now = optimizer.state_dict()["param_groups"]
    same = len(now) == len(saved["param_groups"]) and all(
        len(a["params"]) == len(b["params"]) for a, b in zip(now, saved["param_groups"]))
    optimizer.load_state_dict(saved if same else regroup_optimizer_state(saved, optimizer))
    steps_to_host(optimizer)
    # The moments come from the state, the hyperparameters from this launch. torch's load_state_dict restores each
    # group's saved lr, weight decay, betas and eps, and with a constant schedule nothing set them again, so a branch
    # resumed with a new --lr (or --weight-decay, --adam-beta2, --adam-eps) silently trained at the parent's values.
    changed = []
    for group, configured in zip(optimizer.param_groups, now):
        for key, value in configured.items():
            if key != "params" and group.get(key) != value:
                if key == "lr" and not changed:
                    changed.append(f"lr {group[key]:.3g} -> {value:.3g}")
                elif key != "lr":
                    changed.append(f"{key} {group.get(key)} -> {value}")
                group[key] = value
        # A key the saved group has and this launch's does not -- `lr_mult` from a --mup or --policy-head-lr-mult
        # state resumed without it -- would keep scaling the schedule's rate (audit T-18).
        for key in [k for k in group if k != "params" and k not in configured]:
            changed.append(f"{key} {group[key]} dropped")
            del group[key]
    if changed:
        print(f"[resume] optimizer hyperparameters from this launch, not the saved state: {', '.join(changed)}",
              flush=True)


def _optimizer_state_with_added(model: nn.Module, added: Sequence[str], saved: Dict[str, Any]) -> Dict[str, Any]:
    """The saved optimizer state extended to parameters added since. The saved state indexes the model's
    parameters without the added ones, in the model's order (a head registered last, or a module grown in the
    middle -- --resume-grow-sphere); each saved index is mapped to its parameter's place now, and the added ones
    get no state, which Adam initialises on first use."""
    names = [n for n, _ in model.named_parameters()]
    added_set = set(added)
    kept = [i for i, n in enumerate(names) if n not in added_set]
    groups = saved["param_groups"]
    flat = [i for g in groups for i in g["params"]]
    if flat != list(range(len(kept))):
        raise RuntimeError("the saved optimizer state does not index the restored parameters in model order")
    state = {kept[int(i)]: st for i, st in saved["state"].items()}
    out = {"state": state, "param_groups": [dict(groups[0])]}
    out["param_groups"][0]["params"] = list(range(len(names)))
    return out


def addable_feature_bits() -> int:
    """The feature bits a trained network may be branched into: the rule bits (--resume-add-rules) and the zero-width
    observation bits of ADDABLE_OBS_FEATURES (--resume-add-features)."""
    return sum(OBS_FEATURE_BITS[n] for n in RULE_FEATURES + ADDABLE_OBS_FEATURES)


def add_rule_bits_to(net: nn.Module, bits: int) -> None:
    """Make `net` play the rule bits `bits` as well as its own (P43 --resume-add-rules), or read the zero-width
    observation bits of ADDABLE_OBS_FEATURES (--resume-add-features): its recorded feature set, which
    model_obs_features reads and the runner seats. Refuses a bit that has width -- that would change what the
    network reads; last_play, which has, is added by rebuilding the network (`add_feature_bits`)."""
    if bits & LAST_PLAY:
        raise ValueError("last_play has width: a network is given it by add_feature_bits, which rebuilds it wider")
    if bits & ~addable_feature_bits():
        raise ValueError(f"only rule bits and {', '.join(ADDABLE_OBS_FEATURES)} can be added to a trained network, "
                         f"not {bits:#x}")
    had = int(getattr(net, "obs_feature_bits", 0) or 0)
    if bits & RELATIVE_EFFECTS and not had & RELATIVE_EFFECTS:
        permute_module_(net)          # its USSR network computes what it did on the relative view
    new = had | int(bits)
    # The network and every network inside it (a --ladder-side-nets network's USSR copy records its own set).
    for m in [net] + [m for m in net.modules() if m is not net and hasattr(m, "obs_feature_bits")]:
        object.__setattr__(m, "obs_feature_bits", new)   # a plain int attribute, not a parameter or module
        buf = getattr(m, "obs_features", None)
        if isinstance(buf, torch.Tensor):
            buf.fill_(new)


def add_feature_bits(net: nn.Module, bits: int) -> nn.Module:
    """`net` given the feature bits `bits` (--resume-add-rules / --resume-add-features): in place for the bits of no
    width (`add_rule_bits_to`), and for last_play as a wider copy whose new input columns are zero, so it plays what it
    did (feature_branch.grow_last_play_module). Returns the network to use."""
    if bits & ~LAST_PLAY:
        add_rule_bits_to(net, bits & ~LAST_PLAY)
    if bits & LAST_PLAY:
        return grow_last_play_module(net, bits)
    return net


def check_state_obs_features(model: nn.Module, state_dict: Mapping[str, Any], source: str) -> None:
    """Refuse weights trained on another observation view than the one the model was built for.

    The feature set is a buffer, so loading copies the saved value over the model's while the model
    goes on building the view it was built with (model_obs_features reads the attribute): with two
    sets of one width the weights would be trained on a view their own record does not name. Since
    E8 the default set is headline_reveal, so continuing an earlier run needs `--obs-features` with
    the set it was trained on -- none for any run before E8, headline_reveal for an E8 run (E8.1 adds
    opp_event_gated, the default since 2026-11-06).
    """
    saved = int(state_dict["obs_features"]) if "obs_features" in state_dict else 0
    built = model_obs_features(model)
    if saved != built:
        names = ", ".join(_obs_feature_names(saved)) or "none"
        raise ValueError(f"{source} reads observation features {saved:#x} ({names}); the model was built "
                         f"for {built:#x} ({', '.join(_obs_feature_names(built)) or 'none'}). Pass "
                         f"--obs-features {' '.join(_obs_feature_names(saved))} to train it on its own view"
                         f" (the default is headline_reveal opp_event_gated uncapped_deficit honest_context"
                         f" relative_effects coup_loss_slot, since 2026-12-09; a run from 2026-11-26 to"
                         f" then is the same without coup_loss_slot, an earlier E9 or E8.1 run headline_reveal"
                         f" opp_event_gated, an E8 run headline_reveal alone; the flag with no names is none). To"
                         f" branch a state into a view bit it lacks, pass --resume-add-features with its name")


def reset_policy_head(model: nn.Module, optimizer: torch.optim.Optimizer, seed: int = 0) -> List[str]:
    """Re-initialise the policy head's modules (`POLICY_HEAD_MODULES`, the head registry's policy heads) and their
    --ladder-head-norm LayerNorms from a fresh network of the model's shape and drop their optimiser moments, keeping
    the trunk and the value heads -- P37's last-layer reset, aimed where P37a measured the plateau's plasticity loss
    (the head's weights 20-50x a fresh head's, 13.5% dormant units). The fresh weights come from a forked, fixed-seed
    RNG, so the run's random stream is untouched. Returns the modules reset."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        fresh = create_like(model)
    done: List[str] = []
    for top in [pre + t for pre in copy_prefixes(model) for t in POLICY_HEAD_MODULES + (HEAD_NORMS,)]:
        try:                                   # every side copy's heads too (ai/models/head_registry.py)
            mod, new = model.get_submodule(top), fresh.get_submodule(top)
        except AttributeError:
            continue
        with torch.no_grad():
            for p, q in zip(mod.parameters(), new.parameters()):
                p.copy_(q.to(device=p.device, dtype=p.dtype))
                optimizer.state.pop(p, None)
        done.append(top)
    return done


def _is_macro(net: Any) -> bool:
    """Whether a network decides in P42's macro view: its policy covers the until-control slots."""
    return bool(getattr(net, "macro_influence", False))


def load_resume_state(path: str, model: nn.Module, trainer: Any,
                      seed: Optional[int] = None, widen: bool = False, grow_tokens: bool = False,
                      reset_head: bool = False, fresh_optimizer: bool = False, grow_sphere: bool = False,
                      grow_macro: bool = False, add_rules: int = 0,
                      seeds: Optional[Dict[str, Optional[int]]] = None,
                      skip_current_leg: bool = False,
                      rescale_from: Optional[str] = None, widen_split: float = SPLIT,
                      attach_level1: bool = False) -> Dict[str, Any]:
    """Restore a run in place and return where it left off.

    `seeds` are the *resuming* launch's seeds per stream (SEED_COMPONENTS, resolved: an override or `seed`); without
    it every stream takes `seed`. Each stream whose seed differs from the one the state was written under is
    reseeded by it, and only that stream: the sampling stream (torch, CUDA, numpy and Python's `random`) by
    `seed_sampling`, the env's game-seed generator by `seed_env` (returned as `env_game_rng_state` None, so the
    caller rekeys it), the opponent pool's draw by `seed_pool` (`pool_reseeded`; the pool itself is restored before
    this, by `seed_changes` on the same state). A stream whose seed matches, or that no seed is given for, is
    restored, so a resume that changes nothing is the run it would have been. Before 2026-11-22 only `seed` was
    compared, so `--seed-sampling/--seed-env/--seed-pool` without a new `--seed` were silently ignored (audit T-18).

    A state written before the seed was recorded has none, and an explicit seed then wins --
    honouring the flag is less surprising than silently ignoring it.
    """
    if is_side_split(model) and (grow_tokens or grow_sphere or grow_macro):
        # The growers rewrite the shared network's keys by name; a side-split network's USSR copy would be left as
        # saved or refused key by key. Refused here, whole, rather than grown half-way. --resume-widen widens every
        # copy (ai/models/grow.py, 2026-12-14).
        raise ValueError("--resume-grow-tokens / --resume-grow-sphere / growing into the macro view are not defined "
                         "for a side-split network (--ladder-side-heads / --ladder-side-nets)")
    blob = torch.load(path, map_location=trainer.device, weights_only=False)
    if attach_level1:
        _check_attach_level1(path, blob, model, bool(widen or rescale_from or grow_tokens or grow_sphere or grow_macro))
    if add_rules:
        # --resume-add-rules / --resume-add-features: the branch plays rule bits, or reads zero-width observation
        # bits, its weights were not trained with. None has width, so the weights load as saved; the bits are added
        # to the recorded set of the network, pi_ref and any average (the restored pool's members get them where
        # they are loaded).
        if add_rules & ~addable_feature_bits():
            raise ValueError(f"only rule bits and {', '.join(ADDABLE_OBS_FEATURES)} can be added on resume, "
                             f"not {add_rules:#x}")
        for key in ("model_state_dict", "reference_state_dict", "ema_state_dict"):
            sd = blob.get(key)
            if sd is None or "obs_features" not in sd:
                continue
            had = int(sd["obs_features"])
            if had & add_rules:
                raise ValueError(f"--resume-add-rules/--resume-add-features: the resume state's {key} already has "
                                 f"{', '.join(_obs_feature_names(had & add_rules))}")
            sd["obs_features"] = torch.tensor(had | add_rules, dtype=torch.int64)
            if "ussr_net.obs_features" in sd:          # a --ladder-side-nets network's USSR copy records its own
                sd["ussr_net.obs_features"] = torch.tensor(had | add_rules, dtype=torch.int64)
        if add_rules & RELATIVE_EFFECTS:
            # The effect bits move between slots for a USSR observer: its network's input columns move with them, and
            # the Adam moments with those (ai/training/feature_branch.py), so the branch computes what it did.
            _keys = branch_resume_blob_(blob)
            print(f"[resume add features] relative_effects: {', '.join(_keys) or 'no USSR network'} permuted "
                  f"(network, pi_ref, Adam moments): the same function wherever the information is the same", flush=True)
        if add_rules & LAST_PLAY:
            # P59: the block's 176 floats reach the network through new input columns -- each country row's two
            # slots in the board projection and the per-country head, eight in the global projection -- which start
            # at zero in the network, pi_ref, any average and the Adam moments: the same function at step 0.
            _keys = grow_last_play_blob_(blob, model.state_dict())
            print(f"[resume add features] last_play: {', '.join(_keys)} widened by zero columns (network, pi_ref, "
                  f"Adam moments): the same function at step 0", flush=True)
        print(f"[resume add features] {', '.join(_obs_feature_names(add_rules))}: added to the network, pi_ref and "
              f"the pool; the weights are unchanged"
              f"{' but for the permutation and widening above' if add_rules & (RELATIVE_EFFECTS | LAST_PLAY) else ''}",
              flush=True)
    check_state_obs_features(model, blob["model_state_dict"], f"the resume state {path}")
    if not fresh_optimizer:
        # Audit T-14: every transform below and the load assume the state indexes the parameters in model order.
        blob["optimizer_state_dict"] = optimizer_state_in_model_order(
            blob["optimizer_state_dict"], blob.get("optimizer_param_names"), blob["model_state_dict"],
            [n for n, _ in model.named_parameters()])
    if rescale_from:
        # --resume-rescale-norms-from (P68): every Linear followed by a LayerNorm back to the norm it had in an earlier
        # snapshot, weight and bias together, in the network, pi_ref and any average; Adam's moments to match
        # (ai/models/rescale.py). Before the widening, so its copies are of the scaled layers.
        if grow_tokens or grow_sphere or grow_macro:
            raise ValueError("--resume-rescale-norms-from combines with --resume-widen only, not with growing tokens, a "
                             "sphere or the macro view")
        if blob.get("head_init_state"):
            raise ValueError("--resume-rescale-norms-from: --head-l2-init-coef pulls the heads toward theta_0 at its own "
                             "scale, which a rescaled network has left")
        snap = torch.load(rescale_from, map_location=trainer.device, weights_only=False)
        if isinstance(snap, dict) and "model_state_dict" in snap:
            snap = snap["model_state_dict"]
        factors = rescale_factors(blob["model_state_dict"], snap, normed_linears(model))
        lines, left = factor_lines({n: blob["model_state_dict"][n] for n, _ in model.named_parameters()}, factors)
        for key in ("model_state_dict", "reference_state_dict", "ema_state_dict"):
            if blob.get(key) is not None:
                blob[key] = rescale_state_dict(blob[key], factors)
        if not fresh_optimizer:
            blob["optimizer_state_dict"] = rescale_optimizer_state(blob["optimizer_state_dict"],
                                                                   [n for n, _ in model.named_parameters()], factors)
        print(f"[resume rescale] {len(factors)} layers followed by a LayerNorm scaled to their norms in {rescale_from} "
              f"(weight and bias; network, pi_ref{', average' if blob.get('ema_state_dict') is not None else ''}"
              f"{'' if fresh_optimizer else ', Adam moments'}); the network computes what it did up to the LayerNorms' "
              f"epsilon:\n  " + "\n  ".join(lines) + f"\n[resume rescale] left alone: {', '.join(left)}", flush=True)
    if widen:
        # --resume-widen: the model's grouped projections are k_p times, and/or its fusion trunk k_h times, wider than
        # the state's. The network, pi_ref, any --ema-weights average and --head-l2-init-coef's theta_0 are widened
        # without changing their function, every side's network alike, and Adam's moments with them
        # (ai/models/grow.py); the split's draws come from the launch's seed and each tensor's name, so the network
        # and an identical pi_ref widen identically.
        saved_sd = blob["model_state_dict"]
        k_p, k_h = widen_factors(saved_sd, model.state_dict())
        if k_p == 1 and k_h == 1:
            raise ValueError("--resume-widen: the model's projections and fusion trunk are no wider than the resume "
                             "state's")
        check_widenable(model.state_dict(), k_p, k_h)
        dims = {pre: (int(saved_sd[f"{pre}lad_board.0.weight"].shape[0]),
                      int(saved_sd[f"{pre}fusion_in.0.weight"].shape[0])) for pre in net_prefixes(saved_sd)}
        split_seed = int(seed or 0)
        stats: Dict[str, int] = {}
        # The saved state indexes the parameters it has: a sphere trunk grown in the same resume is not among them.
        names = [n for n, _ in model.named_parameters() if not (grow_sphere and n.startswith("sphere."))]
        widened = []
        for key in ("model_state_dict", "reference_state_dict", "ema_state_dict"):
            if blob.get(key) is not None:
                blob[key] = widen_state_dict(blob[key], k_p, k_h, seed=split_seed, split=widen_split, stats=stats)
                widened.append({"model_state_dict": "network", "reference_state_dict": "pi_ref",
                                "ema_state_dict": "EMA average"}[key])
        if blob.get("head_init_state"):
            blob["head_init_state"] = widen_state_dict(blob["head_init_state"], k_p, k_h, seed=split_seed,
                                                       split=widen_split, dims=dims, stats=stats)
            widened.append("head-L2 theta_0")
        if not fresh_optimizer:          # fix verification V-3: a fresh optimiser takes none of the saved state
            blob["optimizer_state_dict"] = widen_optimizer_state(blob["optimizer_state_dict"], names, saved_sd, k_p,
                                                                 k_h)
            widened.append("Adam moments")
        p, h = dims[""]
        sides = f" in each of {len(dims)} side networks" if len(dims) > 1 else ""
        print(f"[resume widen] grouped projections {p} -> {p * k_p}, fusion trunk {h} -> {h * k_h}{sides} "
              f"({', '.join(widened)}): each unit copied with its incoming weights, every reader splitting the old "
              f"outgoing weight asymmetrically across the copies (relative {widen_split:g}, seed {split_seed}), the shares "
              f"summing to it exactly; the network computes what it did"
              + (f" -- {stats['inexact']} element(s) not exactly split in float32" if stats.get("inexact") else ""),
              flush=True)
    if grow_tokens:
        # --resume-grow-tokens: the model has token layers the state lacks. The network and pi_ref
        # are grown with zero weights where the fusion layer and the per-entity heads read the new
        # path, so they compute what they did (ai/models/grow.py); Adam's moments follow.
        t = int(getattr(model, "token_dim", 0))
        if not t or not getattr(model, "token_layers", 0):
            raise ValueError("--resume-grow-tokens needs --ladder-token-layers and --ladder-token-dim on the model")
        if any(k.startswith("tok_") for k in blob["model_state_dict"]):
            raise ValueError("--resume-grow-tokens: the resume state already has token layers")
        if blob.get("ema_state_dict") is not None:
            raise ValueError("--resume-grow-tokens does not grow an --ema-weights average")
        ident = int(getattr(model, "identity_dim", 0))
        target = model.state_dict()
        names = [n for n, _ in model.named_parameters()]
        blob["model_state_dict"] = grow_tokens_state_dict(blob["model_state_dict"], target, t, ident)
        blob["reference_state_dict"] = grow_tokens_state_dict(blob["reference_state_dict"], target, t, ident)
        if not fresh_optimizer:
            blob["optimizer_state_dict"] = grow_tokens_optimizer_state(blob["optimizer_state_dict"], names, t, ident)
        print(f"[resume grow-tokens] {getattr(model, 'token_layers', 0)} token layer(s) of width {t} added; the fusion "
              f"layer and the per-entity heads read them through zero weights, so the network computes what it did",
              flush=True)
    if grow_sphere:
        # --resume-grow-sphere (P39 arm 6): the model has a carry-norm sphere trunk the state lacks. It is inserted
        # at the identity (every alpha 0) in the network and pi_ref alike, so the grown network plays what the saved
        # one did; its parameters start with fresh Adam moments.
        sphere = getattr(model, "sphere", None)
        if sphere is None or not getattr(sphere, "carry_norm", False):
            raise ValueError("--resume-grow-sphere needs --ladder-sphere-blocks with --ladder-sphere-carry-norm")
        if any(k.startswith("sphere.") for k in blob["model_state_dict"]):
            raise ValueError("--resume-grow-sphere: the resume state already has a sphere trunk")
        if blob.get("ema_state_dict") is not None:
            raise ValueError("--resume-grow-sphere does not grow an --ema-weights average")
    if grow_macro:
        # P42: a base (E4) state continued in the macro view. The dense policy output gains the 84 until-control
        # rows (weight 0, bias MACRO_START_BIAS) and the macro head starts at zero, in the network and pi_ref alike, so every
        # base slot's logit is what it was (ai/models/grow.py); Adam's moments get zero rows to match.
        if not getattr(model, "macro_influence", False):
            raise ValueError("growing into the macro view needs a model built with macro_influence")
        if any(k.startswith("pe_macro.") for k in blob["model_state_dict"]):
            raise ValueError("the resume state is already in the macro view")
        if blob.get("ema_state_dict") is not None:
            raise ValueError("growing into the macro view does not grow an --ema-weights average")
        target = model.state_dict()
        names = [n for n, _ in model.named_parameters()]
        base = ActionEncoder.BASE_ACTION_SIZE
        blob["model_state_dict"] = grow_macro_state_dict(blob["model_state_dict"], target, base)
        blob["reference_state_dict"] = grow_macro_state_dict(blob["reference_state_dict"], target, base)
        if not fresh_optimizer:
            blob["optimizer_state_dict"] = grow_macro_optimizer_state(
                blob["optimizer_state_dict"], names, {n: int(target[n].shape[0]) for n in POLICY_OUT}, base)
        print(f"[resume grow-macro] the policy grows {base} -> {int(target[POLICY_OUT[1]].shape[0])} slots: the "
              f"until-control rows start at bias {MACRO_START_BIAS:g} and the macro head at zero, so every base logit "
              f"is unchanged",
              flush=True)
    _grown: Tuple[str, ...] = ("sphere.",) if grow_sphere else ()
    if attach_level1:
        _grown = _grown + LEVEL1_PREFIXES
    if "value_temp.win" in blob["model_state_dict"] and not has_value_temp_inputs(model):
        raise ValueError(f"{path}: its value heads read a temperature pair (P64); continue it with --temperature-pairs "
                         "or --explore-windows")
    if has_value_temp_inputs(model) and "value_temp.win" not in blob["model_state_dict"]:
        # P64 (--temperature-pairs on a state written without them): the value heads' temperature inputs are grown onto
        # the network and pi_ref with zero weights -- every logit and value at (1, 1) exactly what it was, and the
        # inputs' columns starting with fresh Adam moments; every other moment restored.
        if blob.get("ema_state_dict") is not None:
            raise ValueError("--temperature-pairs / --explore-windows: growing the value heads' temperature inputs "
                             "does not grow an --ema-weights average")
        _grown = _grown + VALUE_TEMP_PREFIXES
        print("[resume temperature inputs] the win and VP heads gain two inputs, (1 - own temperature, 1 - the "
              "opponent's), through zero weights (network and pi_ref; --ladder-side-nets' USSR network its own): the "
              "same logits and values at (1, 1)", flush=True)
    added = _load_allowing_added_heads(model, blob["model_state_dict"], _grown)
    if added:
        # A branch that adds a training-only head (e.g. --aux-card-events) to a state written
        # without it: the trunk, policy and value are restored exactly and forward() is unchanged,
        # so the branch starts as the saved network; the new head starts fresh, with fresh Adam
        # moments, and the optimizer keeps every existing parameter's moments.
        if not fresh_optimizer:
            _load_optimizer_state(trainer.optimizer,
                                  _optimizer_state_with_added(model, added, blob["optimizer_state_dict"]))
        _load_allowing_added_heads(trainer.reference_net, blob["reference_state_dict"], _grown)
        if grow_sphere:
            for _net in (model, trainer.reference_net):
                _sp = getattr(_net, "sphere", None)
                assert isinstance(_sp, SphereTrunk)
                _sp.identity_init()
            print(f"[resume grow-sphere] {len(getattr(model, 'sphere').blocks)} sphere block(s) inserted at the "
                  f"identity (alpha 0, the stem's norm carried): the network plays what it did", flush=True)
        if attach_level1:
            _n = _copy_level1_(model, trainer.reference_net)
            print(f"[resume attach-level1] level 1 added in front of the saved network at {int(blob['total_env_steps']):,} "
                  f"steps: {_n} tensors, freshly initialised, pi_ref given the same ones; the read-ins are zero, so both "
                  f"compute what they did. {'The optimiser starts fresh' if fresh_optimizer else 'Its Adam moments start fresh and every saved one is kept'}",
                  flush=True)
        heads = sorted({k.split(".")[0] for k in added if not (attach_level1 and k.startswith(LEVEL1_PREFIXES))})
        if heads:
            print(f"[resume] added to the saved network, starting fresh: {heads}; everything else restored",
                  flush=True)
    else:
        if not fresh_optimizer:
            _load_optimizer_state(trainer.optimizer, blob["optimizer_state_dict"])
        trainer.reference_net.load_state_dict(blob["reference_state_dict"])
    if reset_head:
        heads = reset_policy_head(model, trainer.optimizer)
        print(f"[resume reset-policy-head] re-initialised {heads} with fresh Adam moments; the trunk, the value heads "
              f"and pi_ref are restored as saved (pi_ref refreshes on its own schedule)", flush=True)
    if fresh_optimizer:
        # P44 0b: the weights, pi_ref, the pool and the clocks as saved, the optimiser as if new -- every Adam moment and
        # step count dropped -- so a bleed after a restart can be told from one after a distillation. Fix verification
        # V-3 (2026-11-22): the saved state is never transformed or loaded either (above), so a state laid out in other
        # groups cannot crash a resume that discards it; the optimiser keeps the launch's own groups and rates.
        trainer.optimizer.state.clear()
        print("[resume fresh-optimizer] every Adam moment and step count dropped; everything else restored", flush=True)
    if float(getattr(trainer, "head_l2_init_coef", 0.0)) > 0.0:
        _init = blob.get("head_init_state")
        if _init is None:
            raise ValueError("--head-l2-init-coef pulls the heads toward the run's initial weights, and this resume "
                             "state has none (it was written without the term): its theta_0 is not known")
        trainer.set_head_init(_init)
        print(f"[resume] head L2-init: theta_0 restored for {len(_init)} head parameters", flush=True)
    trainer.total_env_steps = int(blob["total_env_steps"])
    if hasattr(trainer, "steps_since_ref_update"):
        saved_clock = blob.get("steps_since_ref_update")
        if saved_clock is None:
            # A state written before the clock was saved. pi_ref refreshes whenever the clock reaches
            # ref_update_freq and the clock then restarts at 0, so with a fixed freq the steps since the
            # last refresh are the total modulo the freq (to within one iteration's steps).
            freq = int(trainer.ref_update_freq)
            saved_clock = int(blob["total_env_steps"]) % freq if freq > 0 else 0
            print(f"[resume] the state predates the saved pi_ref clock; derived {saved_clock:,} steps since the "
                  f"last refresh from total_env_steps % ref_update_freq", flush=True)
        trainer.steps_since_ref_update = int(saved_clock)
    if hasattr(trainer, "total_iterations"):
        trainer.total_iterations = int(blob.get("total_iterations", 0))
    if hasattr(trainer, "wolf_sp_ussr"):
        trainer.wolf_sp_ussr = float(blob.get("wolf_sp_ussr", 0.5))
    _buf = getattr(trainer, "buffer", None)
    if _buf is not None and hasattr(_buf, "adv_std_ema"):
        _buf.adv_std_ema = float(blob.get("adv_std_ema", 0.0))
        _buf.adv_std_ema_steps = float(blob.get("adv_std_ema_steps", 0.0))
    if hasattr(trainer, "ent_coef_seat") and blob.get("ent_coef_seat"):
        trainer.ent_coef_seat = {int(k): float(v) for k, v in blob["ent_coef_seat"].items()}
    if hasattr(trainer, "setup_ent_coef"):
        trainer.setup_ent_coef = float(blob.get("setup_ent_coef", 0.0))
    changes = seed_changes(blob, path, seeds if seeds is not None else resolved_seeds(seed), skip_current_leg)
    if changes:
        print("[seed] resume reseeds " + ", ".join(f"{k} {a} -> {b}" for k, (a, b) in changes.items())
              + "; restored: " + (", ".join(name for k, name in (("seed_sampling", "sampling"), ("seed_env", "env"),
                                                                ("seed_pool", "pool")) if k not in changes) or "none")
              + " -- the changed streams are deliberately not restored, so this continuation diverges.", flush=True)
    if "seed_sampling" in changes:
        _s = changes["seed_sampling"][1]
        torch.manual_seed(int(_s))
        np.random.seed(int(_s) & 0xFFFFFFFF)
        random.seed(int(_s))
    else:
        # A continuation restores every stream it saved; a failure here means the file is not the
        # state it claims to be, and continuing on another stream would silently fork the run.
        torch.set_rng_state(blob["torch_rng_state"].cpu().to(torch.uint8))
        np.random.set_state(blob["numpy_rng_state"])
        cuda_states = blob.get("torch_cuda_rng_state")
        if cuda_states is not None and torch.cuda.is_available():
            if len(cuda_states) != torch.cuda.device_count():
                raise RuntimeError(f"{path} saved the RNG of {len(cuda_states)} CUDA device(s); this process "
                                   f"sees {torch.cuda.device_count()}, so the continuation cannot restore them")
            torch.cuda.set_rng_state_all([t.cpu().to(torch.uint8) for t in cuda_states])
        if blob.get("python_rng_state") is not None:
            random.setstate(blob["python_rng_state"])
    return {
        "iteration": int(blob.get("iteration", 0)),
        "total_env_steps": int(blob["total_env_steps"]),
        "elapsed_seconds": float(blob.get("elapsed_seconds", 0.0)),
        # None for a state written before pools were carried, or for a run that had no pool.
        "opponent_pool": blob.get("opponent_pool"),
        # None for a state written without --ema-weights; the average then starts from the weights.
        "ema_state_dict": blob.get("ema_state_dict"),
        # None for a state written without --active-search-spec.
        "active_search": blob.get("active_search"),
        "searched_opponent": blob.get("searched_opponent"),
        # None for a state written before the env had its own game-seed generator, or a branch under another seed.
        "env_game_rng_state": None if "seed_env" in changes else blob.get("env_game_rng_state"),
        # The opponent pool's draw was reseeded by --seed-pool, not restored from the state.
        "pool_reseeded": "seed_pool" in changes,
        # "us" / "ussr" for one side's network taken out of a --ladder-side-nets state (extract_side_net.py).
        "side_only": blob.get("side_only"),
        # The norms --hold-norms held its layers at; None for a state written without it.
        "held_norms": blob.get("held_norms"),
        # The step level 1's own warm-up counts from: here when this resume attaches it, else as the state carries it.
        "level1_warmup_start": (int(blob["total_env_steps"]) if attach_level1
                                else int(blob.get("level1_warmup_start") or 0)),
    }


#: Observation feature names (`--obs-features`) and their ts.OBS_FEATURE_* bits. `opp_event_gated` is
#: a rule bit (ENG-9): no width, the rule the network's seat plays. So are `canonical_first` / `canonical_last`
#: (P43): every placement run placed in non-decreasing country rank, most important first or last, one action
#: sequence per board (at most one of the two).
#: leaky_stop (2026-12-15) is the OFF switch of the engine's gate on global 86 (engine/AGENTS.md section 30): never a
#: default, named only to reproduce the view every network before then read.
#: The bit of each feature a network can be trained with, read from the engine (ts.OBS_FEATURE_<NAME>) rather than
#: kept as a second copy of engine/include/ts/game_state.hpp's numbers. own_event_gated is a rule bit a person
#: plays and no network does, and always_ask_discard is retired (2026-12-14: every seat is asked), so neither has a
#: training name.
OBS_FEATURE_BITS: Dict[str, int] = {
    name: int(getattr(ts, f"OBS_FEATURE_{name.upper()}"))
    for name in ("ops_budget", "headline_reveal", "opp_event_gated", "canonical_first", "canonical_last",
                 "canonical_learned", "placement_legal", "placement_order", "uncapped_deficit", "honest_context",
                 "relative_effects", "last_play", "own_known", "coup_loss_slot", "leaky_stop")}
#: A new network's set when `--obs-features` is not given: headline_reveal since E8 (owner, 2026-10-20),
#: plus opp_event_gated since 2026-11-06 (E8.1), plus three view fixes since 2026-11-26 (owner): uncapped_deficit
#: (board slots 24-25 without their cap of 10 points), honest_context (the decision-context slots 80-82, 86 and 87 say
#: what the state says) and relative_effects (the persistent-effect bits in the observer's frame). launch_flags.py
#: compares each run against its own epoch's default (_EPOCH_DEFAULTS) and the code baseline (_CODE_BASELINE: an A
#: code names the three, so every earlier run keeps its code). Plus, since 2026-12-09 (owner), coup_loss_slot: board
#: slot 7 exactly where a coup loses the game as the coup plays it (Nuclear Subs, the Cuban Missile Crisis); an A code
#: names it too.
DEFAULT_OBS_FEATURES: List[str] = ["headline_reveal", "opp_event_gated", "uncapped_deficit", "honest_context",
                                   "relative_effects", "coup_loss_slot"]
#: The rule bits among them: the engine's minor version (E8.1), reported by launch_flags as `obs_rules`,
#: outside the A code.
RULE_FEATURES: List[str] = ["opp_event_gated", "canonical_first", "canonical_last", "canonical_learned"]
#: The rule bits that are a view rather than a rule (owner, 2026-11-07): they order a model's clicks and change no
#: game that can be played, so they belong to the run's V code, not to the engine's minor version. launch_flags.py
#: reports them as `obs_view`, the other rule bits as `obs_rules`.
VIEW_RULE_FEATURES: List[str] = ["canonical_first", "canonical_last", "canonical_learned"]
#: Observation bits of no width a trained network can be branched into (--resume-add-features), all 2026-11-26 (owner).
#: uncapped_deficit and honest_context change some slots' values, which the branch then learns (T1's networks read
#: slots 24-25 uncapped with their own weights and stop the runaway stacking the cap caused); relative_effects moves
#: effect bits between slots, and the branch permutes its USSR network's input columns to compute what it did
#: (ai/training/feature_branch.py).
#: last_play (P59, owner 2026-11-29) has width: its 176 floats reach the network through new input columns, which a
#: branch starts at zero (feature_branch.grow_last_play_*), so it too computes what it did at step 0.
#: own_known (P60, owner 2026-11-30) sets card slot 2 on the reader's own cards whose holder is public; added to a trained
#: network it reads the new marks through its unchanged weights (the plan is a from-scratch arm).
#: coup_loss_slot (owner 2026-12-09) rewrites board slot 7 under Nuclear Subs and the Cuban Missile Crisis; added like
#: own_known, the weights unchanged.
#: leaky_stop (2026-12-15) is an OFF switch, never a default: since then global 86 (ALLOW_EARLY_STOP) is the decider's
#: alone and reads 0 in every other view (the afterstate critic's rows, a searcher's leaves); the bit puts back the view
#: every engine before then wrote, the decider's value in every view. A state branched into it with the weights unchanged
#: continues exactly as it trained before the change (the control for a resume in the gated view).
ADDABLE_OBS_FEATURES: List[str] = ["uncapped_deficit", "honest_context", "relative_effects", "last_play", "own_known",
                                   "coup_loss_slot", "leaky_stop"]


def _obs_feature_names(bits: int) -> List[str]:
    return [n for n, b in OBS_FEATURE_BITS.items() if bits & b]


def obs_feature_bits(names: Sequence[str]) -> int:
    unknown = [n for n in names if n not in OBS_FEATURE_BITS]
    if unknown:
        raise ValueError(f"unknown observation features {unknown}; known: {sorted(OBS_FEATURE_BITS)}")
    if sum(n in names for n in ("canonical_first", "canonical_last", "canonical_learned")) > 1:
        raise ValueError("canonical_first, canonical_last and canonical_learned are orders of one rule (P43): "
                         "name at most one")
    return sum(OBS_FEATURE_BITS[n] for n in set(names))


def train_pipeline(
    arch: str = "v2",
    seed: Optional[int] = None,
    resume: Optional[str] = None,
    resume_every_snapshot: bool = True,
    resume_every_steps: int = 80_000_000,
    warmup_checkpoint: Optional[str] = None,
    warmup_dataset: Optional[str] = None,
    inject_dataset: Optional[str] = None,
    inject_every: int = 0,
    inject_weight: float = 1.0,
    bc_epochs: int = 5,
    train_steps: int = 80_000_000,
    vp_potential: float = 0.0,
    max_snapshot_opponents: int = 4,
    snapshot_every_steps: int = 10_000_000,
    snapshot_eval_every_steps: Optional[int] = None,
    pool_every_steps: int = 5_000_000,
    tf32: bool = True,
    eval_opponents: Optional[List[str]] = None,
    eval_games_per_side: int = 50,
    num_envs: int = 512,
    buffer_size: int = 128,
    batch_size: int = 4096,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    decay_norms_biases: bool = True,
    adam_beta2: float = 0.999,
    adam_eps: float = 1e-8,
    policy_head_lr_mult: float = 1.0,
    mup: bool = False,
    mup_base_proj_dim: int = 256,
    mup_base_hidden_dim: int = 480,
    eta: float = 0.1,
    vf_coef: float = 0.5,
    value_dist_coef: float = 0.02,
    categorical_value: bool = False,
    adv_filter_quantile: float = 0.0,
    identity_dim: int = 0,
    self_transform: bool = False,
    attn_readout: int = 0,
    per_entity_heads: int = 0,
    graph_layers: int = 2,
    drop_static: bool = False,
    ladder_config: Optional[Dict[str, Any]] = None,
    seed_init: Optional[int] = None,
    seed_sampling: Optional[int] = None,
    seed_env: Optional[int] = None,
    seed_pool: Optional[int] = None,
    entropy_coef: float = 0.01,
    reward_scheme: str = "terminal",
    output_dir: Optional[str] = None,
    run_name: Optional[str] = None,
    new_directory: bool = False,
    description: Optional[str] = None,
    device: Optional[Union[torch.device, str]] = None,
    post_tournament: bool = False,
    post_tournament_models: Optional[List[str]] = None,
    post_tournament_games: int = 500,
    curriculum_switch_steps: Optional[int] = None,
    curriculum_switch_fraction: float = 0.5,
    slice_turn_boundaries: Optional[bool] = None,
    same_perspective_bootstrap: bool = False,
    per_player_gae: bool = False,
    gamma: float = 1.0,
    priority_alpha: float = 0.0,
    defcon_coef: float = 0.0,
    opponent_checkpoints: Optional[List[str]] = None,
    opponent_frac: float = 0.0,
    opponent_lock_side: Optional[str] = None,
    opponent_self_pool: bool = False,
    opponent_pool_size: int = 12,
    reset_opponent_pool: bool = False,
    opponent_seat: Optional[str] = None,
    setup_explore_frac: float = 0.0,
    rollout_temps: Optional[List[float]] = None,
    search_ce_coef: float = 0.0,
    search_sims: int = 32,
    search_subsample: float = 0.125,
    search_node_filter: str = "card_playmode",
    search_gumbel_k: int = 0,
    search_prior_temperature: float = 1.0,
    search_teacher_checkpoint: Optional[str] = None,
    search_value_beta: float = 0.0,
    search_rollout_horizon: int = 0,
    search_rollout_k: int = 4,
    search_rollout_worlds: int = 16,
    search_rollout_stop: str = "boundaries",
    search_rollout_leaf_side: str = "mover",
    predeal_value_coef: float = 0.0,
    afterstate_value_coef: float = 0.0,
    afterstate_frac: float = 0.25,
    update_bf16: bool = False,
    bf16_fp32_heads: bool = False,
    afterstate_advantage: bool = False,
    afterstate_lambda_opp: float = 1.0,
    setup_random_frac: float = 0.0,
    target_endings: Optional[Sequence[str]] = None,
    target_region: Optional[str] = None,
    region_scale: float = 0.0,
    region_loss_share: float = 0.2,
    region_scale_ussr: Optional[float] = None,
    region_control_win: float = 1.0,
    region_dense_share: Optional[float] = None,
    region_floor: float = -1.0,
    region_cap: float = 2.0,
    region_weight: float = 0.8,
    region_win_bonus: float = 0.2,
    target_takes: Optional[str] = None,
    takes_scale: float = 0.0,
    takes_weight: float = 0.8,
    takes_win_bonus: float = 0.2,
    takes_loss_weight: float = 0.2,
    takes_cap: float = 2.0,
    learner_rule: Optional[str] = None,
    searched_games_workers: int = 0,
    searched_games_envs: int = 32,
    searched_value_coef: float = 0.0,
    searched_value_batch: int = 1024,
    search_workers: int = 0,
    search_teacher_policy: bool = False,
    active_search_spec: Optional[str] = None,
    active_search_frac: float = 1.0 / 64.0,
    active_search_ce_coef: float = 0.1,
    active_search_gate_every_steps: int = 40_000_000,
    active_search_gate_games: int = 200,
    active_search_gate_threshold: float = 0.55,
    active_search_gate_only: bool = False,
    active_search_refresh_steps: int = 10_000_000,
    active_search_refresh_steps_late: int = 50_000_000,
    active_search_late_from: int = 400_000_000,
    searched_opponent_spec: Optional[str] = None,
    searched_opponent_share: float = 0.125,
    searched_opponent_scope: str = "entry",
    searched_opponent_refresh_steps: int = 50_000_000,
    searched_opponent_batch: int = 32,
    searched_opponent_max_wait: int = 8,
    resume_weights: Optional[str] = None,
    resume_widen: bool = False,
    resume_widen_split: Optional[float] = None,
    resume_grow_sphere: bool = False,
    resume_grow_tokens: bool = False,
    resume_add_rules: Optional[List[str]] = None,
    resume_add_features: Optional[List[str]] = None,
    resume_reset_policy_head: bool = False,
    resume_fresh_optimizer: bool = False,
    resume_rescale_norms_from: Optional[str] = None,
    resume_attach_level1: bool = False,
    hold_norms: bool = False,
    hold_norms_rate: Optional[List[str]] = None,
    teacher_checkpoint: Optional[str] = None,
    teacher_coef: float = 0.0,
    teacher_seat: str = "us",
    opponent_pfsp: bool = False,
    opponent_pfsp_weighting: str = "var",
    opponent_pfsp_uniform_mix: float = 0.25,
    opponent_pool_eviction: str = "spread",
    seat_balance: bool = False,
    seat_balance_max_frac: float = 0.8,
    opponent_fixed_env_sides: bool = False,
    league_dirs: Optional[List[str]] = None,
    league_pool_size: int = 4,
    league_frac: Optional[float] = None,
    per_seat_adv_norm: bool = False,
    adv_norm_learner_only: bool = False,
    opponent_temperature: Optional[float] = None,
    wolf_seat_weight: bool = False,
    wolf_power: float = 1.0,
    wolf_ema_games: float = 2000.0,
    wolf_scope: str = "surrogate",
    wolf_dead_zone: float = 0.0,
    wolf_dead_zone_mode: str = "shift",
    adv_norm_floor: float = 0.0,
    entropy_ceiling: float = 0.0,
    target_kl: float = 0.0,
    clip_eps: float = 0.2,
    ppo_epochs: int = 4,
    entropy_normalize: bool = False,
    setup_entropy_floor: float = 0.0,
    setup_entropy_lr: float = 0.01,
    setup_entropy_max_coef: float = 1.0,
    setup_mc_credit: bool = False,
    setup_script_frac: float = 0.0,
    setup_script_openings: Optional[Sequence[str]] = None,
    play_mode_temp: float = 1.0,
    play_mode_floor: float = 0.0,
    floor_scope: str = "all",
    floor_from: int = 0,
    floor_anneal_from: Optional[int] = None,
    floor_anneal_steps: int = 0,
    seed_scenarios: Optional[Sequence[str]] = None,
    seed_frac: float = 0.0,
    seed_scenarios_from: int = 0,
    forced_openings_frac: float = 0.0,
    forced_openings_us: Sequence[str] = FORCED_OPENINGS_US,
    forced_openings_ussr: Sequence[str] = FORCED_OPENINGS_USSR,
    aux_opp_legality: float = 0.0,
    aux_opp_legality_frac: float = 0.1,
    aux_opp_legality_min_batch: int = 4096,
    aux_opp_card: float = 0.0,
    aux_opp_hand: float = 0.0,
    aux_opp_hand_frac: float = 0.25,
    mode_cf_coef: float = 0.0,
    mode_cf_subsample: int = 16,
    mode_cf_playouts: int = 1,
    mode_cf_from: int = 0,
    turn_credit_coef: float = 0.0,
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
    force_applicable_events: Optional[Sequence[str]] = None,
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
    obs_features: int = 0,
    aux_card_coef: float = 0.0,
    aux_card_sample_frac: float = 0.0005,
    aux_card_min_batch: int = 2048,
    aux_card_buffer: int = 65536,
    aux_card_steps: int = 4,
    aux_card_batch: int = 512,
    forced_opening: Optional[str] = None,
    compile_update: str = "off",
    z_loss_coef: float = 0.0,
    logit_gap_coef: float = 0.0,
    zero_avoid_coef: float = 0.0,
    zero_avoid_scope: str = "all",
    zero_avoid_ramp_steps: int = 0,
    head_l2_init_coef: float = 0.0,
    value_selfplay_only: bool = False,
    value_learner_only: bool = False,
    update_learner_rows_only: bool = False,
    side_independent_update: Optional[bool] = None,
    win_value_loss: str = "mse",
    adv_filter_scope: str = "pooled",
    rollouts_per_update: int = 1,
    temperature_pairs: Optional[Sequence[str]] = None,
    zero_avoid_temp1_only: bool = False,
    explore_windows: bool = False,
    explore_temps: Sequence[float] = (0.3, 1.0),
    explore_shares: Sequence[float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    explore_headline: str = "t1",
    policy_temp1_only: bool = False,
    explore_cut: bool = False,
    opponent_per_game: bool = False,
    critic_prior_window: int = 0,
    critic_prior_turn_weight: Tuple[float, float] = (0.98, 0.46),
    critic_prior_gain: str = "fixed",
    critic_prior_gain_init: str = "line",
    critic_prior_gain_lr_mult: float = 1.0,
    logit_gap: float = 7.0,
    setup_block_lambda: bool = False,
    block_lambda: str = "off",
    phase_lock: Optional[str] = None,
    token_chunk: int = 0,
    token_compile: bool = False,
    token_precision: str = "auto",
    token_no_decay: bool = False,
    level1_lr_mult: float = 1.0,
    level1_warmup_steps: int = 0,
    level1_groups: int = 1,
    level1_skip_unread: bool = False,
    inject_setup_only: bool = False,
    cuda_graphs: bool = True,
    fast_host_copies: bool = True,
    overlap_rollout: bool = False,
    start_pool_frac: float = 0.0,
    start_pool_capacity: int = 512,
    start_pool_episodes: int = 600,
    restart_pool_frac: float = 0.0,
    restart_pool_capacity: int = 1000,
    restart_turn_weights: Optional[str] = None,
    restart_max_continuations: int = 8,
    restart_max_age_steps: int = 10_000_000,
    restart_critic_weight: float = 2.0,
    ref_update_freq: int = 200_000,
    gae_lambda: float = 0.98,
    merged_influence: bool = False,
    macro_influence: bool = False,
    tensorboard: bool = True,
    lr_schedule: str = "constant",
    lr_schedule_start: Optional[int] = None,
    lr_schedule_every: int = 60_000_000,
    lr_schedule_values: Sequence[float] = (1e-4, 3e-5),
    lr_schedule_span: int = 200_000_000,
    lr_min: float = 3e-5,
    lr_warmup_steps: int = 0,
    ema_weights: float = 0.0,
) -> None:
    if setup_script_frac > 0.0 and not setup_script_openings:
        setup_script_openings = list(HUMAN_OPENING_MIX)
    # Checked first, before a device is resolved or a directory is made: a run whose budget is
    # nonsense should fail having built nothing. Both are in env steps and there is no time flag
    # to fall back to, which is the point -- the snapshot cadence used to be derived from
    # --duration-seconds and --snapshot-interval-seconds, and E3-22-28's first attempt thereby
    # snapshotted every 26.7M steps against its baseline's ~5M. Snapshots feed the self-play
    # opponent pool, so that quietly made it a two-factor experiment and it was discarded.
    if int(train_steps) <= 0:
        raise ValueError(
            f"train_steps must be positive, got {train_steps}. A run is budgeted in env steps; "
            "there is no wall-clock budget, because steps/sec depends on the policy and a time "
            "budget gives two arms different amounts of training.")
    if int(snapshot_every_steps) <= 0:
        raise ValueError(
            f"snapshot_every_steps must be positive, got {snapshot_every_steps}.")
    if snapshot_eval_every_steps is not None and int(snapshot_eval_every_steps) <= 0:
        raise ValueError(
            f"snapshot_eval_every_steps must be positive (or unset: every snapshot), got {snapshot_eval_every_steps}.")
    if merged_influence and macro_influence:
        raise ValueError("--merged-influence and --macro-influence are separate action views; pick one")
    if macro_influence and not (ladder_config and ladder_config.get("macro_influence")):
        raise ValueError("--macro-influence needs --arch ladder built with it (its policy covers the 304 slots)")
    if target_takes:
        # Owner, 2026-11-27: a take-battleground exploiter -- one seat, every game against the fixed target, one payoff.
        _tk = [p for p, bad in (
            ("--opponent-lock-side us|ussr (the takes are the locked seat's)", opponent_lock_side not in ("us", "ussr")),
            ("--opponent-frac 1.0 (every game against the fixed target)", float(opponent_frac) != 1.0),
            ("--reward-scheme terminal (it replaces the terminal scheme's payoff)", reward_scheme != "terminal"),
            ("no --target-region / --target-endings (one payoff)", bool(target_region or target_endings)),
            ("no --vp-potential (the shaping wrapper hides the reward's hooks)", bool(vp_potential)),
            (f"--takes-scale > 0 (got {takes_scale})", not float(takes_scale) > 0.0)) if bad]
        if _tk:
            raise ValueError(f"--target-takes {target_takes} needs {'; '.join(_tk)}")
    if vp_potential and (target_region or target_endings):
        # Audit T-12: VPPotentialShaping wraps the calculator, so the isinstance checks the targeted rewards need --
        # RegionTargetedReward.attach (its in-game Event VP record), attach_sides / the seat guard for both-seat
        # exploiters, and metrics() (which also drains its per-game lists) -- all see the wrapper and are skipped.
        raise ValueError("--vp-potential does not work with --target-region / --target-endings: the shaping wrapper "
                         "hides the targeted reward from its attach, seat and metrics hooks (the region reward would "
                         "silently drop every in-game scoring card's VP)")
    if forced_opening and restart_pool_frac > 0.0:
        # Audit T-9: the restart pool's start provider and the opening's are one slot; the restart pool was
        # silently dropped while metadata.json recorded its fraction.
        # TODO(pool): combine the two providers (a restart is past the setup) before the restart pool is used
        # again with a forced opening.
        raise ValueError("--forced-opening and --restart-pool-frac are not combined: both replace the env's "
                         "start position, and only one start provider exists")
    if start_pool_frac > 0.0 and (int(obs_features) != 0 or merged_influence or macro_influence):
        # Audit T-9: StartPositionPool.harvest plays its games in a bare TsVectorizedEnv -- the base observation (no
        # feature set, no rule bits) and the E4 action view -- so a featured or merged / macro network would harvest
        # from games it misreads or masks in another view.
        # TODO(pool): give the harvest env the model's feature set and action view before the start pool is used
        # again with such a model.
        raise ValueError(f"--start-pool-frac harvests in the base observation and the E4 action view; this run "
                         f"has feature set {int(obs_features):#x}, merged influence {bool(merged_influence)}, "
                         f"macro influence {bool(macro_influence)}. Unsupported until the harvest env takes the "
                         f"model's view (TODO(pool) in generic_trainer.py).")
    if per_player_gae:
        # Fix verification V-5 (owner, 2026-11-22): checked again by NashPGTrainer, here before anything is built.
        check_per_player_gae(afterstate_value_coef, afterstate_frac, gamma)
        if reward_scheme != "terminal" or vp_potential:
            # --target-region is accepted (P57, owner 2026-11-27): under --per-player-gae it pays the learner's seat
            # alone (per_side), and the pass takes each side's rewards on its own chain.
            raise ValueError("--per-player-gae needs a terminal-only reward (--reward-scheme terminal, no --vp-potential) "
                             "or a per-side one (--target-region): the side not to move at a rollout's end bootstraps "
                             "from its own last afterstate moment, and a zero-sum reward's intermediate rewards after it "
                             "would be counted twice")
    if critic_prior_window > 0:
        check_critic_prior(opponent_per_game=bool(opponent_per_game), opponent_frac=float(opponent_frac),
                           afterstate_value_coef=float(afterstate_value_coef),
                           predeal_value_coef=float(predeal_value_coef), per_player_gae=bool(per_player_gae),
                           same_perspective_bootstrap=bool(same_perspective_bootstrap),
                           value_selfplay_only=bool(value_selfplay_only), value_learner_only=bool(value_learner_only))
    if ladder_config and ladder_config.get("head_center") and merged_influence:
        raise ValueError(
            "--ladder-head-center removes the common shift of the country logits, which is "
            "invisible only while no decision compares countries with other actions. E4.1's "
            "merged view does (influence-first-point-in-X against the play modes), so the shift "
            "is part of the policy there. Refused rather than silently changing the policy.")
    if setup_block_lambda and block_lambda not in ("off", "setup"):
        raise ValueError(f"--setup-block-lambda is --block-lambda setup; it conflicts with "
                         f"--block-lambda {block_lambda}.")
    if int(rollouts_per_update) < 1:
        raise ValueError(f"--rollouts-per-update must be >= 1, got {rollouts_per_update}")
    # P64: games at pairs of temperatures; the value heads read the pair (built into the network below).
    _temp_pairs = parse_temperature_pairs(temperature_pairs)
    if _temp_pairs is not None and arch != "ladder":
        raise ValueError("--temperature-pairs gives the value heads temperature inputs: --arch ladder only")
    # P64 3c: exploring windows -- each turn's explorer, the critic told who explores this turn (the same head inputs).
    _explore = (make_explore_windows(explore_temps, explore_shares, explore_headline) if explore_windows else None)
    if _explore is not None and _temp_pairs is not None:
        raise ValueError("--explore-windows draws each turn's temperatures; --temperature-pairs each game's: give one")
    if _explore is not None and arch != "ladder":
        raise ValueError("--explore-windows gives the value heads temperature inputs: --arch ladder only")
    if _explore is not None and float(predeal_value_coef) <= 0.0:
        raise ValueError("--explore-windows redraws each turn's explorer at the turn's pre-deal park: it needs the "
                         "pre-deal capture (--predeal-value-coef > 0)")
    _row_temps = _temp_pairs is not None or _explore is not None
    if explore_cut and _explore is None:
        raise ValueError("--explore-cut cuts the returns at each turn boundary of --explore-windows and reads the "
                         "pre-deal value at nobody's inputs: it needs --explore-windows")
    if explore_cut and not per_player_gae:
        raise ValueError("--explore-cut is a cut of each side's own chain: it needs --per-player-gae")
    if zero_avoid_temp1_only and (not _row_temps or zero_avoid_coef <= 0.0):
        raise ValueError("--zero-avoid-temp1-only restricts the zero-avoiding term to the temperature-1 rows of "
                         "--temperature-pairs / --explore-windows: it needs one of them and --zero-avoid-coef > 0")
    if policy_temp1_only and not _row_temps:
        raise ValueError("--policy-temp1-only keeps the rows sampled at temperature 1: it needs each row's temperature "
                         "(--explore-windows or --temperature-pairs)")
    if policy_temp1_only and zero_avoid_coef > 0.0:
        # The zero-avoiding term is one of the policy terms: recorded as it runs, on the temperature-1 rows.
        zero_avoid_temp1_only = True
    if int(rollouts_per_update) > 1 and inject_dataset and inject_every > 0:
        raise ValueError("--inject-every counts iterations, and with --rollouts-per-update > 1 an iteration is K "
                         "rollouts: the injection would run K times rarer per game; not defined together")
    if inject_setup_only and not (inject_dataset and inject_every > 0):
        raise ValueError("--inject-setup-only filters --inject-dataset; give it a dataset and "
                         "--inject-every.")
    if league_dirs and opponent_frac <= 0.0:
        raise ValueError("--league-dirs adds opponents to the pool, so it needs --opponent-frac > 0.")
    if league_dirs and int(league_pool_size) < 1:
        raise ValueError(f"--league-pool-size must be >= 1, got {league_pool_size}")
    if league_frac is not None and not league_dirs:
        raise ValueError("--league-frac sets the league's share of draws; give --league-dirs.")
    if league_dirs and opponent_checkpoints:
        raise ValueError("--league-dirs grows the pool from other runs; it is not combined with a "
                         "fixed --opponent-checkpoints pool.")
    _fixed_seats = fixed_member_seats(opponent_checkpoints or [], opponent_seat, opponent_lock_side, opponent_frac,
                                      opponent_self_pool, league_dirs, seat_balance, opponent_fixed_env_sides)
    if int(pool_every_steps) <= 0:
        raise ValueError(
            f"pool_every_steps must be positive, got {pool_every_steps}. It sets the rate the "
            "self-play opponent pool grows, so two arms that differ in it are not a one-factor "
            "comparison.")
    # TF32 matmuls (P26): set either way, so a process that ran something else first cannot hand
    # a run a setting its metadata does not record.
    torch.backends.cuda.matmul.allow_tf32 = bool(tf32)

    dev = resolve_device(device)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    # Seeding both the environment stream and torch, or neither. Left None the run behaves as
    # it always has: a fixed environment seed and an unseeded network, which means two runs of
    # the same configuration differ only in initialisation and sampling. That understates
    # run-to-run variance, because every run sees the same deals and dice -- so a variance
    # estimate has to vary this, and an arm that wants to be paired with another has to share it.
    # Each source defaults to `seed`, so behaviour is unchanged unless an override is given.
    # They are separable because a single seed makes "this seed collapses" unattributable: the
    # same number picks the starting weights, the rollout sampling, the card deals and dice, and
    # the opponent draw.
    _seed_init = seed if seed_init is None else int(seed_init)
    _seed_sampling = seed if seed_sampling is None else int(seed_sampling)
    _seed_env = seed if seed_env is None else int(seed_env)
    _seed_pool = seed if seed_pool is None else int(seed_pool)
    _launch_seeds = resolved_seeds(seed, seed_sampling, seed_env, seed_pool)
    if _seed_init is not None:
        torch.manual_seed(int(_seed_init))
        np.random.seed(int(_seed_init) & 0xFFFFFFFF)
    # --seed-env seeds each env's first game and, through the env's own generator (`game_seed`), every game after it;
    # the generator is saved with the resume state. Before 2026-10-27 the later games came from the global numpy RNG,
    # which --seed-init seeds, so --seed-env alone changed only the first game of each env.
    env_base_seed = 12345 if _seed_env is None else int(_seed_env)

    # The run's short name goes in the directory name, not only in metadata. A free-form
    # directory name does not say which engine the run was trained on or which seed it used --
    # and that is how a set of cross-engine comparisons came to be written up as same-engine
    # ones.
    # An unchanged continuation of a run writes into that run's own directory.
    in_place = (None if output_dir is not None or new_directory
                else continuation_dir(resume, run_name))
    out_dir = in_place or _resolve_run_dir(output_dir, run_name, arch, timestamp)
    if in_place:
        print(f"[continuation] {run_name} continues in its own directory {out_dir}", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    # This run's own PID, so a watcher can tell THIS run from any other training process on the
    # box. tools/scripts/watch_run.py otherwise matches `pgrep -f tools/train.py`, which is true
    # whenever any run is alive: a dead run then reports STALL instead of CRASH, which is the
    # confusion that script exists to prevent. Written before anything can fail, and left behind
    # deliberately -- a stale pid file whose process is gone reads as "dead", which is correct.
    try:
        with open(os.path.join(out_dir, "run.pid"), "w", encoding="utf-8") as _pf:
            _pf.write(f"{os.getpid()}\n")
    except OSError:
        pass  # a watcher that cannot read it falls back to the pattern match

    log_path = os.path.join(out_dir, "training_metrics.jsonl")
    report_path = os.path.join(out_dir, "tournament_report.md")
    tb = TensorBoardLogger(os.path.join(out_dir, "tb"), enabled=tensorboard)

    # Write metadata.json recording git commit, training mode, and description
    git_commit = "unknown"
    git_message = "unknown"
    git_dirty: Optional[bool] = None             # None: unknown, recorded as such
    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        git_message = subprocess.check_output(["git", "log", "-1", "--pretty=%B"], text=True).strip()
        status_out = subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
        git_dirty = bool(status_out)
    except (OSError, subprocess.CalledProcessError) as exc:
        # Training still runs, but its metadata cannot name the code it ran (invariant 10), and
        # that must be visible at launch rather than discovered later in metadata.json.
        print(f"WARNING: could not read the git commit ({exc}); metadata.json records base_commit, "
              f"commit_message and git_dirty as unknown", file=sys.stderr, flush=True)

    # P23 / E4.1: the step from which this run decides in the merged-influence view. Recorded so
    # every later consumer can tell, per snapshot, which view the weights were trained in
    # (tools/lib/action_view.py). An E4 lineage continued as E4.1 switches at its resume step;
    # an E4.1 run resumed as E4.1 keeps its source's switch step.
    merged_from_step = 0
    if resume:
        _res_file = resolve_resume(resume)
        _src_merged, _src_from = run_view(os.path.dirname(os.path.abspath(_res_file)))
        if _src_merged and not merged_influence:
            raise ValueError(
                "resuming an E4.1 (--merged-influence) run without --merged-influence is not "
                "supported: its composed actions would be absent from every mask it is shown")
        if merged_influence:
            if _src_merged:
                merged_from_step = _src_from
            else:
                _rb = torch.load(_res_file, map_location="cpu", weights_only=False)
                merged_from_step = int(_rb["total_env_steps"])
                del _rb
    # P43: --resume-add-rules names rule bits the branch plays and its resume state does not. They must be rule
    # bits, and in the feature set the model is built for (--obs-features), or the check refuses the state.
    add_rule_bits = 0
    for _name in resume_add_rules or []:
        if _name not in RULE_FEATURES:
            raise ValueError(f"--resume-add-rules takes rule bits ({', '.join(RULE_FEATURES)}), not {_name!r}")
        if not resume:
            raise ValueError("--resume-add-rules is for a branch: it needs --resume")
        add_rule_bits |= OBS_FEATURE_BITS[_name]
    # 2026-11-26: --resume-add-features names observation bits (ADDABLE_OBS_FEATURES) the branch reads and its resume
    # state does not, on the same terms: in --obs-features too, the weights unchanged (last_play, P59: widened by zero
    # input columns).
    for _name in resume_add_features or []:
        if _name not in ADDABLE_OBS_FEATURES:
            raise ValueError(f"--resume-add-features takes the observation bits a branch can add "
                             f"({', '.join(ADDABLE_OBS_FEATURES)}), not {_name!r}; rule bits go in --resume-add-rules")
        if not resume:
            raise ValueError("--resume-add-features is for a branch: it needs --resume")
        add_rule_bits |= OBS_FEATURE_BITS[_name]
    # P42: the same record for the macro view. A base lineage continued in it is grown at its resume step
    # (ai/models/grow.py); a macro run resumed keeps its source's switch step.
    macro_from_step = 0
    grow_macro = False
    if resume:
        _src_macro, _src_macro_from = run_macro_view(os.path.dirname(os.path.abspath(resolve_resume(resume))))
        if _src_macro and not macro_influence:
            raise ValueError("resuming a --macro-influence run without --macro-influence is not supported: its "
                             "policy covers slots the base view never offers")
        if macro_influence:
            if _src_macro:
                macro_from_step = _src_macro_from
            else:
                _rb = torch.load(resolve_resume(resume), map_location="cpu", weights_only=False)
                macro_from_step = int(_rb["total_env_steps"])
                del _rb
                grow_macro = True
    if resume_weights and macro_influence:
        raise ValueError("--resume-weights into the macro view is not supported; branch with --resume")
    # Owner 2026-11-26: a new A39 run updates its two networks as independent models; a resumed run keeps what its
    # state recorded (off for every state written before the option), whatever the default.
    side_independent_update = resolve_side_independent_update(
        side_independent_update, bool(ladder_config and ladder_config.get("side_nets")),
        resolve_resume(resume) if resume else None)

    metadata_path = os.path.join(out_dir, "metadata.json")
    # P67: read before this leg's own record replaces the run's (a continuation in place).
    _age_source = resolve_resume(resume) if resume else warmup_checkpoint
    _age_count = run_age_count(_age_source, new_level1=not _age_source or resume_attach_level1) \
        if (ladder_config or {}).get("level1") else None
    metadata_info = {
        "run_id": os.path.basename(out_dir),
        # The run's registered short name. None for a run launched before the field existed, or
        # launched without it -- which is itself worth being able to see.
        "run_name": run_name,
        "arch": arch,
        # Recorded, not chosen. There is one observation layout; the field stays so a run's
        # metadata still says which, and so older runs stay readable beside newer ones.
        "obs_layout": OBS_LAYOUT_NAME,
        "seed": seed,
        # The ladder's whole architecture lives here and nowhere else in metadata: `arch` says
        # only "ladder", and every structural axis -- input mode, aggregation, widths, which
        # entities get a per-entity head -- is carried in this dict. Without it
        # `tools/scripts/launch_flags.py --diff` is blind to exactly the kind of drift invariant
        # 15 exists to catch, which is how 34 M2d arms were launched with no record of the shape
        # they trained. None for non-ladder runs.
        # The aux heads are built from --aux-* rather than a --ladder-* flag, but they are part of
        # the network, so the record says so (only when they exist: older runs stay comparable).
        "ladder_config": ({**dict(ladder_config), **({"aux_heads": True} if (aux_own_coef > 0.0
                          or aux_vp_coef > 0.0) else {}),
                          **({"card_aux": True} if aux_card_coef > 0.0 else {}),
                          **({"opp_legal_aux": True} if aux_opp_legality > 0.0 else {}),
                          **({"opp_card_aux": True} if aux_opp_card > 0.0 else {}),
                          **({"opp_hand_aux": True} if aux_opp_hand > 0.0 else {}),
                          **({"prior_gain": True} if critic_prior_gain == "learned" else {}),
                          # P64: the value heads' temperature inputs, built from --temperature-pairs / --explore-windows
                          **({"value_temp_inputs": True} if _row_temps else {}),
                          **({"obs_features": int(obs_features)} if obs_features else {})} if ladder_config else None),
        # Each defaults to `seed`; recorded resolved so a run says which streams it actually used.
        "seed_init": (seed if seed_init is None else int(seed_init)),
        "seed_sampling": (seed if seed_sampling is None else int(seed_sampling)),
        "seed_env": (seed if seed_env is None else int(seed_env)),
        "seed_pool": (seed if seed_pool is None else int(seed_pool)),
        "resumed_from": resume,
        "base_commit": git_commit,
        "commit_message": git_message,
        "git_dirty": git_dirty,
        "training_mode": reward_scheme,
        "reward_scheme": reward_scheme,
        "same_perspective_bootstrap": same_perspective_bootstrap,
        "per_player_gae": per_player_gae,
        "resume_every_snapshot": bool(resume_every_snapshot),
        "resume_every_steps": int(resume_every_steps),
        "decisiveness_turns": 0.0,   # retired 2026-11-22; recorded at the value every run had, for run codes
        "vp_potential": float(vp_potential),
        "train_steps": int(train_steps),
        "snapshot_every_steps": int(snapshot_every_steps),
        # None: every snapshot is evaluated (every run before 2026-12-05). Reporting only, like the snapshot interval.
        "snapshot_eval_every_steps": (None if snapshot_eval_every_steps is None else int(snapshot_eval_every_steps)),
        "pool_every_steps": int(pool_every_steps),
        "tf32": bool(tf32),
        "search_ce_coef": float(search_ce_coef),
        "search_sims": int(search_sims),
        "search_subsample": float(search_subsample),
        "search_node_filter": search_node_filter,
        "search_gumbel_k": int(search_gumbel_k),
        "search_prior_temperature": float(search_prior_temperature),
        "search_teacher_checkpoint": search_teacher_checkpoint,
        "search_value_beta": float(search_value_beta),
        "search_rollout_horizon": int(search_rollout_horizon),
        "search_rollout_k": int(search_rollout_k),
        "search_rollout_worlds": int(search_rollout_worlds),
        "search_rollout_stop": str(search_rollout_stop),
        "search_rollout_leaf_side": str(search_rollout_leaf_side),
        "predeal_value_coef": float(predeal_value_coef),
        "afterstate_value_coef": float(afterstate_value_coef),
        "afterstate_frac": float(afterstate_frac),
        "update_bf16": bool(update_bf16),
        "bf16_fp32_heads": bool(bf16_fp32_heads),
        "afterstate_advantage": bool(afterstate_advantage),
        "afterstate_lambda_opp": float(afterstate_lambda_opp),
        "setup_random_frac": float(setup_random_frac),
        "target_endings": list(target_endings) if target_endings else None,
        "target_region": target_region,
        "region_scale": float(region_scale),
        "region_loss_share": float(region_loss_share),
        "region_scale_ussr": region_scale_ussr,
        "region_control_win": float(region_control_win),
        "region_dense_share": None if region_dense_share is None else float(region_dense_share),
        "region_floor": float(region_floor),
        "region_cap": float(region_cap),
        "region_weight": float(region_weight),
        "region_win_bonus": float(region_win_bonus),
        "target_takes": target_takes,
        "takes_scale": float(takes_scale),
        "takes_weight": float(takes_weight),
        "takes_win_bonus": float(takes_win_bonus),
        "takes_loss_weight": float(takes_loss_weight),
        "takes_cap": float(takes_cap),
        "learner_rule": learner_rule,
        "searched_games_workers": int(searched_games_workers),
        "searched_games_envs": int(searched_games_envs),
        "searched_value_coef": float(searched_value_coef),
        "searched_value_batch": int(searched_value_batch),
        "search_workers": int(search_workers),
        "search_teacher_policy": bool(search_teacher_policy),
        "active_search_spec": active_search_spec,
        "active_search_frac": float(active_search_frac),
        "active_search_ce_coef": float(active_search_ce_coef),
        "active_search_gate_every_steps": int(active_search_gate_every_steps),
        "active_search_gate_games": int(active_search_gate_games),
        "active_search_gate_threshold": float(active_search_gate_threshold),
        "active_search_gate_only": bool(active_search_gate_only),
        "active_search_refresh_steps": int(active_search_refresh_steps),
        "active_search_refresh_steps_late": int(active_search_refresh_steps_late),
        "active_search_late_from": int(active_search_late_from),
        # P40 Arm S's searched opponent: off when the spec is None.
        "searched_opponent_spec": searched_opponent_spec,
        "searched_opponent_share": float(searched_opponent_share),
        "searched_opponent_scope": searched_opponent_scope,
        "searched_opponent_refresh_steps": int(searched_opponent_refresh_steps),
        "searched_opponent_batch": int(searched_opponent_batch),
        "searched_opponent_max_wait": int(searched_opponent_max_wait),
        "resume_weights": resume_weights,
        "resume_widen": bool(resume_widen),
        "resume_widen_split": (SPLIT if resume_widen_split is None else resume_widen_split) if resume_widen else None,
        "resume_grow_sphere": bool(resume_grow_sphere),
        "resume_grow_tokens": bool(resume_grow_tokens),
        "resume_add_rules": list(resume_add_rules or []),
        "resume_add_features": list(resume_add_features or []),
        "resume_reset_policy_head": bool(resume_reset_policy_head),
        "resume_fresh_optimizer": bool(resume_fresh_optimizer),
        "resume_rescale_norms_from": resume_rescale_norms_from,
        "teacher_checkpoint": teacher_checkpoint,
        "teacher_coef": float(teacher_coef),
        "teacher_seat": teacher_seat,
        "opponent_pfsp": bool(opponent_pfsp),
        "opponent_pfsp_weighting": opponent_pfsp_weighting,
        "opponent_pfsp_uniform_mix": float(opponent_pfsp_uniform_mix),
        "opponent_pool_eviction": str(opponent_pool_eviction),
        "curriculum_switch_steps": (None if curriculum_switch_steps is None
                                    else int(curriculum_switch_steps)),
        "num_envs": num_envs,
        # The hyperparameters that distinguish one run from another. Without these an ablation is
        # indistinguishable from its control in the record -- an `--eta 0` run once wrote metadata
        # identical to its control's apart from the free-text description, and prose is not
        # something a later query can filter on.
        "train_steps": train_steps,
        "eta": eta,
        "vf_coef": vf_coef,
        "value_dist_coef": value_dist_coef,
        "categorical_value": bool(categorical_value),
        "adv_filter_quantile": adv_filter_quantile,
        "window_provoked_defcon": False,   # retired 2026-11-22, recorded as every run had it
        "identity_dim": int(identity_dim),
        "self_transform": bool(self_transform),
        "attn_readout": int(attn_readout),
        "per_entity_heads": int(per_entity_heads),
        "graph_layers": int(graph_layers),
        "drop_static": bool(drop_static),
        # The opponent-pool configuration: the difference between a self-play run and one trained
        # against its own history, which is otherwise recorded nowhere. `opponent_frac` is the
        # operative one -- a pool with frac 0 is not in use however it is configured.
        "opponent_frac": float(opponent_frac),
        "opponent_self_pool": bool(opponent_self_pool),
        "opponent_pool_size": int(opponent_pool_size),
        "reset_opponent_pool": bool(reset_opponent_pool),
        "setup_explore_frac": float(setup_explore_frac),
        # Always the bands actually used: a record of None means a run from before the default
        # changed, and so the legacy bands (see nash_pg.LEGACY_ROLLOUT_TEMPS).
        "rollout_temps": list(rollout_temps) if rollout_temps else list(DEFAULT_ROLLOUT_TEMPS),
        "opponent_checkpoints": list(opponent_checkpoints or []),
        # Recorded because they change what the arm IS, and an unrecorded flag is how a
        # two-factor experiment stays invisible -- snapshot_every_steps was missing for
        # exactly this reason and cost a 47M-step run. The side lock decides which seat
        # ever receives a gradient; the warm start decides what the run began from; the
        # eval opponents decide whether the in-run trace can rate the arm at all.
        "opponent_lock_side": opponent_lock_side,
        # The seat every fixed member plays (--opponent-seat; the learner the other in their games); None unseated.
        **({"opponent_seat": opponent_seat} if opponent_seat is not None else {}),
        "warmup_checkpoint": warmup_checkpoint,
        "eval_opponents": list(eval_opponents or []),
        "ent_coef": entropy_coef,
        "ref_update_freq": ref_update_freq,
        "seat_balance": bool(seat_balance),
        "seat_balance_max_frac": float(seat_balance_max_frac),
        "opponent_fixed_env_sides": bool(opponent_fixed_env_sides),
        "league_dirs": [os.path.abspath(d) for d in league_dirs] if league_dirs else None,
        "league_pool_size": int(league_pool_size),
        "league_frac": None if league_frac is None else float(league_frac),
        # P45: how league games are played -- a member only in the seat its run was locked to, one member for a
        # whole game. Runs before 2026-11-12 had neither (None here); a league run's recipe code must not be
        # shared across the two (research/run_codes.json overrides).
        "league_seating": "member_seat_whole_game" if league_dirs else None,
        "per_seat_adv_norm": bool(per_seat_adv_norm),
        "adv_norm_learner_only": bool(adv_norm_learner_only),
        "opponent_temperature": None if opponent_temperature is None else float(opponent_temperature),
        "wolf_seat_weight": bool(wolf_seat_weight),
        "wolf_power": float(wolf_power),
        "wolf_ema_games": float(wolf_ema_games),
        "wolf_scope": str(wolf_scope),
        "wolf_dead_zone": float(wolf_dead_zone),
        "wolf_dead_zone_mode": str(wolf_dead_zone_mode),
        "adv_norm_floor": float(adv_norm_floor),
        "entropy_ceiling": float(entropy_ceiling),
        "target_kl": float(target_kl),
        "clip_eps": float(clip_eps),
        "ppo_epochs": int(ppo_epochs),
        "entropy_normalize": bool(entropy_normalize),
        "setup_entropy_floor": float(setup_entropy_floor),
        "setup_entropy_lr": float(setup_entropy_lr),
        "setup_entropy_max_coef": float(setup_entropy_max_coef),
        "forced_opening": forced_opening,
        "setup_mc_credit": bool(setup_mc_credit),
        "setup_script_frac": float(setup_script_frac),
        "play_mode_temp": float(play_mode_temp),
        # P31 1a / 1b (2026-10-06).
        "play_mode_floor": float(play_mode_floor),
        "floor_scope": str(floor_scope),
        "floor_from": int(floor_from),
        "floor_anneal_from": None if floor_anneal_from is None else int(floor_anneal_from),
        "floor_anneal_steps": int(floor_anneal_steps),
        "seed_scenarios": list(seed_scenarios) if seed_scenarios else None,
        "seed_frac": float(seed_frac),
        "seed_scenarios_from": int(seed_scenarios_from),
        "forced_openings_frac": float(forced_openings_frac),
        "forced_openings_us": list(forced_openings_us),
        "forced_openings_ussr": list(forced_openings_ussr),
        "aux_opp_legality": float(aux_opp_legality),
        "aux_opp_legality_frac": float(aux_opp_legality_frac),
        "aux_opp_legality_min_batch": int(aux_opp_legality_min_batch),
        "aux_opp_card": float(aux_opp_card),
        "aux_opp_hand": float(aux_opp_hand),
        "aux_opp_hand_frac": float(aux_opp_hand_frac),
        "mode_cf_coef": float(mode_cf_coef),
        "mode_cf_subsample": int(mode_cf_subsample),
        "mode_cf_playouts": int(mode_cf_playouts),
        "mode_cf_from": int(mode_cf_from),
        "turn_credit_coef": float(turn_credit_coef),
        "turn_credit_budget": int(turn_credit_budget),
        "turn_credit_worlds": int(turn_credit_worlds),
        "turn_credit_beta": float(turn_credit_beta),
        "turn_credit_k": float(turn_credit_k),
        "turn_credit_floor": float(turn_credit_floor),
        "turn_credit_nested_p": float(turn_credit_nested_p),
        "turn_credit_nested_share": float(turn_credit_nested_share),
        "turn_credit_narrow_share": float(turn_credit_narrow_share),
        "turn_credit_cap": int(turn_credit_cap),
        "turn_credit_steps": int(turn_credit_steps),
        "turn_credit_batch": int(turn_credit_batch),
        "turn_credit_buffer": int(turn_credit_buffer),
        "turn_credit_workers": int(turn_credit_workers),
        "force_applicable_events": list(force_applicable_events) if force_applicable_events else None,
        "force_event_frac": float(force_event_frac),
        "force_events_from": int(force_events_from),
        "force_event_credit": str(force_event_credit),
        "floor_rows": str(floor_rows_kind),
        "setup_script_openings": (list(setup_script_openings) if setup_script_frac > 0.0 and setup_script_openings else None),
        "setup_mc_coef": float(setup_mc_coef),
        "setup_mc_min_batch": int(setup_mc_min_batch),
        # P29 bet 2: auxiliary ownership / VP-margin targets (0 = off).
        "aux_own_coef": float(aux_own_coef),
        "aux_vp_coef": float(aux_vp_coef),
        "aux_sample_frac": float(aux_sample_frac),
        "aux_min_batch": int(aux_min_batch),
        # P30: the card-event auxiliary target (0 = off).
        # The view spec's observation half (owner, 2026-10-01): appended observation blocks the
        # network reads, by name; also in the weights as the `obs_features` buffer.
        "obs_features": _obs_feature_names(int(obs_features)),
        "aux_card_coef": float(aux_card_coef),
        "aux_card_sample_frac": float(aux_card_sample_frac),
        "aux_card_min_batch": int(aux_card_min_batch),
        "aux_card_buffer": int(aux_card_buffer),
        "aux_card_steps": int(aux_card_steps),
        "aux_card_batch": int(aux_card_batch),
        "compile_update": str(compile_update),
        "z_loss_coef": float(z_loss_coef),
        "logit_gap_coef": float(logit_gap_coef),
        "logit_gap": float(logit_gap),
        "zero_avoid_coef": float(zero_avoid_coef),
        "zero_avoid_scope": str(zero_avoid_scope),
        "zero_avoid_ramp_steps": int(zero_avoid_ramp_steps),
        "head_l2_init_coef": float(head_l2_init_coef),
        "value_selfplay_only": bool(value_selfplay_only),
        "value_learner_only": bool(value_learner_only),
        "update_learner_rows_only": bool(update_learner_rows_only),
        # Recorded only when on: every run before it (and every A8 run) did the pooled update.
        **({"side_independent_update": True} if side_independent_update else {}),
        # 2026-11-30: the win head's loss ("mse" every run before; "bce" its cross-entropy on sigmoid(2x)).
        "win_value_loss": str(win_value_loss),
        # 2026-11-30: --adv-filter-quantile's threshold over both seats ("pooled", every run before) or each seat's own.
        "adv_filter_scope": str(adv_filter_scope),
        # P61 (2026-12-01): rollouts collected before each update (1 every run before).
        "rollouts_per_update": int(rollouts_per_update),
        # P64 (2026-12-07): each game's (US, USSR) temperatures and their shares, "us,ussr:share" (None: no pairs, every
        # run before); the sharp pair is the one the value heads are read at in play.
        "temperature_pairs": None if _temp_pairs is None else _temp_pairs.canonical(),
        # P64 (2026-12-08): the zero-avoiding term on the pairs' temperature-1 rows only (False: on every learner row,
        # the tempered ones too -- R220 and every run before).
        "zero_avoid_temp1_only": bool(zero_avoid_temp1_only),
        # P64 3c (2026-12-08): exploring windows -- each turn's explorer (nobody / US / USSR by explore_shares) samples at
        # explore_temps[1], every other move at explore_temps[0], headline choices per explore_headline (False: none,
        # every run before; the other three are then inert at their defaults) -- and the policy terms on the rows
        # sampled at temperature 1 only (False: on every row, every run before; with --zero-avoid-coef it sets
        # zero_avoid_temp1_only above).
        "explore_windows": _explore is not None,
        "explore_temps": [float(x) for x in explore_temps],
        "explore_shares": [float(x) for x in explore_shares],
        "explore_headline": str(explore_headline),
        "policy_temp1_only": bool(policy_temp1_only),
        # P64 3c part 2 (2026-12-08): every return cut at each turn boundary, continued from the side's pre-deal value at
        # nobody's inputs (False: no cut, every run before).
        "explore_cut": bool(explore_cut),
        "opponent_per_game": bool(opponent_per_game),
        "critic_prior_window": int(critic_prior_window),
        "critic_prior_turn_weight": [float(x) for x in critic_prior_turn_weight],
        "critic_prior_gain": str(critic_prior_gain),
        "critic_prior_gain_init": str(critic_prior_gain_init),
        "critic_prior_gain_lr_mult": float(critic_prior_gain_lr_mult),
        # P67: recorded only when on.
        **({"resume_attach_level1": True} if resume_attach_level1 else {}),
        "phase_lock": phase_lock,
        "token_chunk": int(token_chunk),
        "token_compile": bool(token_compile),
        # P66: recorded only off their defaults, so every earlier run's metadata is unchanged.
        **({"token_precision": str(token_precision)} if token_precision != "auto" else {}),
        **({"token_no_decay": True} if token_no_decay else {}),
        # --hold-norms: recorded only when on.
        **({"hold_norms": True, "hold_norms_rate": [str(x) for x in hold_norms_rate or []]} if hold_norms else {}),
        # P67: recorded only off their defaults.
        **({"level1_lr_mult": float(level1_lr_mult)} if level1_lr_mult != 1.0 else {}),
        **({"level1_warmup_steps": int(level1_warmup_steps)} if level1_warmup_steps else {}),
        **({"level1_groups": int(level1_groups)} if level1_groups != 1 else {}),
        **({"level1_skip_unread": True} if level1_skip_unread else {}),
        # What this run's rows count for the age's first number: every evaluation of its networks counts the same.
        **({AGE_COUNT_KEY: _age_count} if _age_count is not None else {}),
        "setup_block_lambda": bool(setup_block_lambda),
        "block_lambda": str(block_lambda),
        "inject_setup_only": bool(inject_setup_only),
        "cuda_graphs": bool(cuda_graphs),
        "fast_host_copies": bool(fast_host_copies),
        "overlap_rollout": bool(overlap_rollout),
        # P28 step 2. lr_schedule_start None means "where this run starts", i.e. the resume point.
        "lr_schedule": str(lr_schedule),
        "lr_schedule_start": None if lr_schedule_start is None else int(lr_schedule_start),
        "lr_schedule_every": int(lr_schedule_every),
        "lr_schedule_values": [float(v) for v in lr_schedule_values],
        "lr_schedule_span": int(lr_schedule_span),
        "lr_warmup_steps": int(lr_warmup_steps),
        "lr_min": float(lr_min),
        "ema_weights": float(ema_weights),
        # The optimisation settings, under their CLI names so tools/scripts/launch_flags.py can
        # diff them. Until 2026-09-24 none of these was recorded, so a run launched with a
        # different lr, batch or buffer size, gamma or eval budget passed the drift check.
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "decay_norms_biases": bool(decay_norms_biases),
        "adam_beta2": float(adam_beta2),
        "adam_eps": float(adam_eps),
        "policy_head_lr_mult": float(policy_head_lr_mult),
        "mup": bool(mup),
        "mup_base_proj_dim": int(mup_base_proj_dim),
        "mup_base_hidden_dim": int(mup_base_hidden_dim),
        "batch_size": int(batch_size),
        "buffer_size": int(buffer_size),
        "gamma": float(gamma),
        "priority_alpha": float(priority_alpha),
        "defcon_coef": float(defcon_coef),
        # Retired 2026-11-22 (the blunder window and the blunder-aware reward were removed), and still recorded at the
        # values every run since 2026-11-06 has had, which is the behaviour now in force: launch_flags reads them, so
        # a run with today's recipe keeps the codes of the runs before it (R169, ...).
        "no_blunder_window": True,
        "no_held_scoring_blunder": False,
        "slice_turn_boundaries": {None: "auto", True: "on", False: "off"}[slice_turn_boundaries],
        "eval_games_per_side": int(eval_games_per_side),
        "eval_max_snapshot_opponents": int(max_snapshot_opponents),
        "start_pool_frac": float(start_pool_frac),
        "start_pool_capacity": int(start_pool_capacity),
        "start_pool_episodes": int(start_pool_episodes),
        "restart_pool_frac": float(restart_pool_frac),
        "restart_pool_capacity": int(restart_pool_capacity),
        "restart_turn_weights": restart_turn_weights,
        "restart_max_continuations": int(restart_max_continuations),
        "restart_max_age_steps": int(restart_max_age_steps),
        "restart_critic_weight": float(restart_critic_weight),
        "inject_dataset": inject_dataset,
        "inject_every": int(inject_every),
        "inject_weight": float(inject_weight),
        "gae_lambda": gae_lambda,
        "merged_influence": bool(merged_influence),
        "merged_influence_from_step": int(merged_from_step),
        "macro_influence": bool(macro_influence),
        "macro_influence_from_step": int(macro_from_step),
        "resume_grow_macro": bool(grow_macro),
        "description": description or f"Self-play RL training with arch={arch}, reward={reward_scheme}, budget={train_steps:,} steps.",
    }
    if in_place and os.path.isfile(metadata_path):
        with open(metadata_path, encoding="utf-8") as f:
            metadata_info = with_leg(json.load(f), metadata_info)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata_info, f, indent=2)
    tb.log_text("run/metadata", "```json\n" + json.dumps(metadata_info, indent=2) + "\n```", 0)

    # 1. Initialize Model
    if arch == "ladder":
        # The whole structure is in `ladder_config`, which train.py refuses to build unless
        # every axis was named. Nothing here supplies a default.
        if not ladder_config:
            raise ValueError("--arch ladder requires a ladder configuration; see "
                             "research/plans/P21_architecture_ladder.md")
        _aux = aux_own_coef > 0.0 or aux_vp_coef > 0.0
        model = create_ladder_net(dev, categorical_value=categorical_value,
                                  **{**ladder_config, "aux_heads": _aux, "card_aux": aux_card_coef > 0.0,
                                     "opp_legal_aux": aux_opp_legality > 0.0,
                                     **({"opp_card_aux": True} if aux_opp_card > 0.0 else {}),
                                     **({"opp_hand_aux": True} if aux_opp_hand > 0.0 else {}),
                                     "prior_gain": critic_prior_gain == "learned",
                                     **({"value_temp_inputs": True} if _row_temps else {}),
                                     "obs_features": int(obs_features)})
        # P67: with level 1 the token settings are its own (the plain network has no token path).
        _l1s = [m for m in model.modules() if isinstance(m, Level1)]
        set_age_count(model, _age_count)
        if token_chunk:
            if not (getattr(model, "token_layers", 0) or _l1s):
                raise ValueError("--ladder-token-chunk needs --ladder-token-layers or level 1")
            if _l1s:
                for _m in _l1s:
                    _m.token_chunk = int(token_chunk)
            else:
                set_on_every_copy(model, "token_chunk", int(token_chunk))     # a --ladder-side-nets copy reads its own
        if token_compile:
            if not (getattr(model, "token_main", False) or _l1s):
                raise ValueError("--ladder-token-compile needs --ladder-token-main or level 1")
            for _m in model.modules():
                if isinstance(_m, TokenTransformer):
                    _m.compiled = True
        if level1_skip_unread:
            if not _l1s:
                raise ValueError("--level1-skip-unread needs level 1")
            for _m in _l1s:
                _m.skip_unread = True
        if token_precision != "auto":
            if not (getattr(model, "token_layers", 0) or _l1s):
                raise ValueError("--ladder-token-precision needs --ladder-token-layers or level 1")
            if token_precision not in TOKEN_PRECISIONS:
                raise ValueError(f"--ladder-token-precision must be one of {TOKEN_PRECISIONS}, not {token_precision!r}")
            if _l1s:
                for _m in _l1s:
                    _m.token_precision = str(token_precision)
            else:
                set_on_every_copy(model, "token_precision", str(token_precision))   # a --ladder-side-nets copy reads its own
            print(f"[token path] arithmetic: {'bf16 autocast on every device' if token_precision == 'bf16' else 'float32'}"
                  f" (--ladder-token-precision {token_precision}; auto is bf16 on the GPU only)", flush=True)
        if is_side_split(model):
            _shared_n = sum(p.numel() for n, p in model.named_parameters()
                            if not n.startswith(tuple(f"{c}." for c in SIDE_COPIES)))
            _ussr_n = sum(p.numel() for p in model.parameters()) - _shared_n
            print(f"[side split] {'every head' if getattr(model, 'side_heads', False) else 'the whole network'} per side, "
                  f"routed by I_AM_US (global 61): {_ussr_n:,} parameters in the USSR copy beside {_shared_n:,} "
                  f"(--ladder-side-{'heads' if getattr(model, 'side_heads', False) else 'nets'})", flush=True)
    elif arch == "mlp":
        model = create_coldwar_net_mlp(dev, categorical_value=categorical_value,
                                       drop_static=drop_static)
    elif arch == "v2":
        model = create_coldwar_net_v2(dev, categorical_value=categorical_value,
                                      identity_dim=identity_dim,
                                      self_transform=self_transform,
                                      attn_readout=attn_readout,
                                      per_entity_heads=per_entity_heads,
                                      graph_layers=graph_layers)
    else:
        model = create_coldwar_net(dev)

    # Everything above consumed the INITIALISATION stream; everything below -- action sampling
    # via torch.multinomial, minibatch shuffling via torch.randperm -- draws from here. Reseeding
    # at exactly this point is what separates "unlucky starting weights" from "unlucky rollouts".
    if _seed_sampling is not None and _seed_sampling != _seed_init:
        torch.manual_seed(int(_seed_sampling))
        print(f"[seed] sampling stream reseeded to {_seed_sampling} after initialisation "
              f"(init used {_seed_init})", flush=True)

    # 2. Handle Warm-up
    # A path that was given and is not there is a typo, not a request for a cold start.
    for _flag, _path in (("--warmup-checkpoint", warmup_checkpoint), ("--warmup-dataset", warmup_dataset)):
        if _path and not os.path.exists(_path):
            raise FileNotFoundError(f"{_flag} {_path}: no such file")
    if warmup_checkpoint:
        print(f"Loading Warm-up Checkpoint from: {warmup_checkpoint}", flush=True)
        _warm = torch.load(warmup_checkpoint, map_location=dev, weights_only=True)
        check_state_obs_features(model, _warm, f"--warmup-checkpoint {warmup_checkpoint}")
        load_checkpoint_into(model, _warm)
        model.to(dev)
    elif warmup_dataset:
        warmup_save_path = os.path.join(out_dir, f"coldwar_net_{arch}_warmup.pt")
        run_behavioral_cloning_warmup(
            model=model,
            dataset_path=warmup_dataset,
            output_checkpoint_path=warmup_save_path,
            epochs=bc_epochs,
            device=dev,
        )
    else:
        print("No warmup checkpoint or dataset specified. Starting from fresh weights.", flush=True)

    # 3. Setup Reward Calculator & Vectorized Env
    is_curriculum = (reward_scheme == "curriculum")
    if target_region and (target_endings or reward_scheme != "terminal"):
        raise ValueError("--target-region replaces the terminal scheme's payoff and does not combine with --target-endings")
    if target_endings and reward_scheme != "terminal":
        raise ValueError(f"--target-endings replaces the terminal scheme's payoff; --reward-scheme {reward_scheme} would "
                         "ignore it")
    if is_curriculum or reward_scheme == "useful_actions":
        reward_calc = UsefulActionsReward()
    elif reward_scheme == "shaped":
        reward_calc = ShapedZeroSumReward()
    elif target_region:
        reward_calc = RegionTargetedReward(target_region, {"us": 1, "ussr": -1}.get(str(opponent_lock_side), 0),
                                           float(region_scale), int(num_envs), weight=float(region_weight),
                                           win_bonus=float(region_win_bonus), loss_share=float(region_loss_share),
                                           floor=float(region_floor), cap=float(region_cap),
                                           scale_ussr=None if region_scale_ussr is None else float(region_scale_ussr),
                                           control_win=float(region_control_win),
                                           dense_share=None if region_dense_share is None else float(region_dense_share),
                                           per_side=bool(per_player_gae))
        _seat = (f"the {opponent_lock_side} seat's" if opponent_lock_side else
                 "the exploiter's (both seats, drawn per game; US / USSR scale "
                 f"{region_scale:g} / {region_scale_ussr})")
        print(f"[reward] region-targeted ({target_region}): x = {_seat} net VP from it (in game "
              f"and final scoring) / {region_scale:g}, clipped to [{region_floor:g}, {region_cap:g}]; a win pays "
              f"{region_win_bonus:g} + {region_weight:g}x, a loss -1 + {region_loss_share * region_weight:g}x, a draw "
              f"{region_loss_share * region_weight:g}x; {reward_calc.dense_share * region_weight:g} x the change in x "
              f"paid at each scoring, the rest at the end"
              + ("; paid to the learner's seat alone, each side's rewards on its own per-player chain (per_side)"
                 if reward_calc.per_side else ""), flush=True)
    elif target_takes:
        reward_calc = TakeTargetedReward({"us": 1, "ussr": -1}[str(opponent_lock_side)], float(takes_scale),
                                         int(num_envs), weight=float(takes_weight), win_bonus=float(takes_win_bonus),
                                         loss_weight=float(takes_loss_weight), cap=float(takes_cap),
                                         target=str(target_takes))
        print(f"[reward] take-targeted ({target_takes}): x = the {opponent_lock_side} seat's takes (a battleground the "
              f"opponent held turned to its control by its own step; once per battleground and turn) / "
              f"{takes_scale:g}, clipped to [0, {takes_cap:g}]; a win pays {takes_win_bonus:g} + {takes_weight:g}x, a "
              f"loss -1 + {takes_loss_weight:g}x, a draw {takes_loss_weight:g}x (terminal only)", flush=True)
    elif target_endings:
        reward_calc = EndingTargetedReward(list(target_endings), {"us": 1, "ussr": -1}.get(str(opponent_lock_side), 0))
        print(f"[reward] ending-targeted: +1 for the {opponent_lock_side or 'exploiter (both seats, drawn per game)'} seat's wins by {sorted(target_endings)}, "
              f"-1 for any loss, 0 for any other win or a draw", flush=True)
    else:
        reward_calc = ZeroSumTerminalReward()
    if vp_potential:
        if is_curriculum:
            raise ValueError("--vp-potential does not combine with the curriculum scheme")
        reward_calc = VPPotentialShaping(reward_calc, vp_potential)
        print(f"[reward] VP potential shaping on {reward_scheme}: Phi = {vp_potential} x VP, "
              f"Phi(terminal) = 0", flush=True)
    # Mid-game start positions. Self-play from turn 1 reaches the late game rarely and
    # plays it badly, so a share of environments resume from saved turn-boundary positions
    # instead. The pool is rebuilt as the policy moves on; see ai/training/start_pool.py.
    start_pool: Optional[StartPositionPool] = None
    restart_pool: Optional[RestartPool] = None
    env_start_turns: List[Optional[int]] = [None] * num_envs
    if forced_opening:
        # Every game starts from a scripted setup (tools/lib/openings.py): each fresh deal has
        # its fifteen setup placements played by the named opening before the policy sees it, so
        # the learner never makes -- or is trained on -- a setup decision.
        if start_pool_frac > 0.0:
            raise ValueError("--forced-opening and --start-pool-frac are not combined: the start "
                             "pool's harvested games would still use the policy's own setup")
        if forced_opening not in OPENINGS:
            raise ValueError(f"unknown opening {forced_opening!r}; known: {sorted(OPENINGS)}")
        _opening_env: List[TsVectorizedEnv] = []

        def _opening_provider(env_idx: int) -> Optional[Any]:
            return play_scripted_setup(_opening_env[0].runner.get_state(env_idx), str(forced_opening))

        env = TsVectorizedEnv(num_envs=num_envs, base_seed=env_base_seed, game_seed=env_base_seed,
                              reward_calculator=reward_calc,
                              start_provider=_opening_provider)
        _opening_env.append(env)
        print(f"[forced opening] every game starts after the '{forced_opening}' setup: "
              f"USSR {OPENINGS[forced_opening]['USSR']}, US {OPENINGS[forced_opening]['US']}",
              flush=True)
    elif restart_pool_frac > 0.0:
        # P48b: a share of envs restarts from positions the run's own whole games pass through (restart_pool.py).
        if start_pool_frac > 0.0:
            raise ValueError("--restart-pool-frac and --start-pool-frac are two start pools; use one")
        if opponent_frac > 0.0:
            raise ValueError("--restart-pool-frac is built for pure self-play (--opponent-frac 0): its envs and a "
                             "pool's mixed envs would overlap")
        restart_pool = RestartPool(
            num_envs, frac=restart_pool_frac, capacity=restart_pool_capacity,
            turn_weights=parse_turn_weights(restart_turn_weights) if restart_turn_weights else None,
            max_continuations=restart_max_continuations, max_age_steps=restart_max_age_steps,
            critic_weight=restart_critic_weight, seed=env_base_seed + 7919)
        env = TsVectorizedEnv(num_envs=num_envs, base_seed=env_base_seed, game_seed=env_base_seed,
                              reward_calculator=reward_calc,
                              start_provider=restart_pool.provide)
        print(f"[restart pool] {int(restart_pool.restart_env.sum())}/{num_envs} envs restart from the pool; turns "
              f"{restart_pool.turn_weights}, capacity {sum(restart_pool.capacity.values())}, at most "
              f"{restart_max_continuations} continuations a position, {restart_max_age_steps / 1e6:.0f}M steps "
              f"old at most", flush=True)
    elif start_pool_frac > 0.0:
        mix = dict(DEFAULT_TURN_MIX)
        pool_turns = tuple(t for t in mix if t != 1)
        start_pool = StartPositionPool(turns=pool_turns,
                                       capacity_per_turn=start_pool_capacity)

        def _start_provider(env_idx: int) -> Optional[Any]:
            turn = env_start_turns[env_idx]
            if turn is None or start_pool is None:
                return None
            return start_pool.sample(turn)

        env = TsVectorizedEnv(num_envs=num_envs, base_seed=env_base_seed, game_seed=env_base_seed,
                              reward_calculator=reward_calc,
                              start_provider=_start_provider)
    else:
        env = TsVectorizedEnv(num_envs=num_envs, base_seed=env_base_seed, game_seed=env_base_seed,
                              reward_calculator=reward_calc)
    if isinstance(reward_calc, RegionTargetedReward):
        reward_calc.attach(env.runner)   # it reads the runner's per-step Event VP record

    # Curriculum timing configuration
    if is_curriculum:
        if curriculum_switch_steps is not None:
            curriculum_switch_at = float(curriculum_switch_steps)
        else:
            curriculum_switch_at = float(train_steps) * float(curriculum_switch_fraction)
        curriculum_switched = False
        print(f"[CURRICULUM] Active: Stage 1 = UsefulActionsReward (first "
              f"{curriculum_switch_at:,.0f} steps), Stage 2 = ZeroSumTerminalReward",
              flush=True)
    else:
        curriculum_switch_at = float("inf")
        curriculum_switched = False

    # P32: a frozen network for the search targets, under the same view checks as the teacher below.
    search_teacher_net: Optional[nn.Module] = None
    if search_teacher_checkpoint:
        search_teacher_net = NeuralAgent.from_checkpoint(search_teacher_checkpoint, device=dev).model
        check_obs_width(search_teacher_net)
        if model_obs_features(search_teacher_net) != model_obs_features(model):
            raise ValueError(f"search teacher {search_teacher_checkpoint} reads other observation features")
        if checkpoint_merged_influence(search_teacher_checkpoint) != bool(merged_influence):
            raise ValueError(f"search teacher {search_teacher_checkpoint} acts in another action view")
        print(f"[search teacher] the search targets come from frozen {search_teacher_checkpoint}", flush=True)

    # P32: a frozen teacher to distil in one seat. It must read the same observation and act in
    # the same action view, or its log-probabilities would be over different inputs and slots.
    teacher_net: Optional[nn.Module] = None
    # P39 arms 4 and 5: per-parameter learning-rate multipliers (muP's fan-in scaling against A8's widths, a slower
    # policy head). None keeps the single-group optimiser every earlier run has.
    _mup_mults: Optional[Dict[str, float]] = None
    if mup:
        if not isinstance(model, LadderNet):
            raise ValueError("--mup is built for --arch ladder")
        _base = base_shapes_for(model.ladder_config(), mup_base_proj_dim, mup_base_hidden_dim,
                                lambda **kw: create_ladder_net("cpu", **kw))
        _mup_mults = mup_lr_mults(model, _base, mup_base_hidden_dim)
        if not resume and not warmup_checkpoint:
            _zeroed = zero_output_layers(model)
        else:
            _zeroed = []
        print(f"[mup] rates against widths {mup_base_proj_dim} / {mup_base_hidden_dim}: {len(_mup_mults)} matrices "
              f"scaled ({min(_mup_mults.values(), default=1.0):.3f}-{max(_mup_mults.values(), default=1.0):.3f}); "
              f"readouts zeroed: {_zeroed or 'none (restored weights)'}", flush=True)
    # P46c: the prior-gain head may learn faster than the rest (the plan allows it; recorded in metadata).
    _gain_mults = ({n: float(critic_prior_gain_lr_mult) for n, _ in model.named_parameters()
                    if n.startswith("prior_gain_head.")} if critic_prior_gain_lr_mult != 1.0 else None)
    # P67: level 1's own peak rate (a multiple of --lr) and warm-up, when asked for.
    _l1_names = [n for n, _ in model.named_parameters() if ".level1." in f".{n}"]
    if (level1_lr_mult != 1.0 or level1_warmup_steps) and not _l1_names:
        raise ValueError("--level1-lr-mult / --level1-warmup-steps need a network with level 1 (--ladder-level1-layers)")
    _l1_mults = {n: float(level1_lr_mult) for n in _l1_names} if level1_lr_mult != 1.0 else None
    _lr_mults = combine_lr_mults(_mup_mults, policy_head_lr_mults(model, float(policy_head_lr_mult)), _gain_mults,
                                 _l1_mults)
    if _l1_names:
        print(f"[level 1] {len(_l1_names)} tensors at x{level1_lr_mult:g} the rate, warm-up "
              f"{int(level1_warmup_steps) if level1_warmup_steps else int(lr_warmup_steps):,} steps"
              f"{' (its own)' if level1_warmup_steps else ' (--lr-warmup-steps)'}", flush=True)
    _tok_names = [n for n, _ in model.named_parameters() if ".tok_" in f".{n}"]
    if mup and _tok_names:
        # P66: muP's base is this network at the base fusion and projection widths with its own token width, so no
        # parameter of the token path has a base fan-in other than its own: the whole path keeps the plain rate.
        _tok_scaled = sorted(n for n in _tok_names if (_mup_mults or {}).get(n, 1.0) != 1.0)
        print(f"[mup] token path: {len(_tok_names)} tensors, "
              + (f"{len(_tok_scaled)} off the plain rate: {_tok_scaled[:4]}" if _tok_scaled
                 else "every one at the plain rate (the base keeps the token width)"), flush=True)
    _no_decay: Optional[list[str]] = None
    if token_no_decay:
        _no_decay = token_vector_names(model)
        if not _no_decay:
            raise ValueError("--token-no-decay takes the main token path's identities, registers and norm gains out of "
                             "weight decay; this network has no main token path (--ladder-token-main)")
        print(f"[optimiser] --token-no-decay: {len(_no_decay)} token-path tensors out of weight decay "
              f"({sum(int(model.get_parameter(n).numel()) for n in _no_decay):,} values: identities, register vectors, "
              f"RMSNorm gains); every other parameter at weight decay {weight_decay:g}"
              f"{'' if decay_norms_biases else ' (norms and biases: 0, --no-decay-norms-biases)'}", flush=True)
    _hold_rate = parse_rate(hold_norms_rate or [])
    if _hold_rate and not hold_norms:
        raise ValueError("--hold-norms-rate is the rate of the layers --hold-norms holds; give both")
    if hold_norms and head_l2_init_coef > 0.0:
        raise ValueError("--hold-norms fixes the size of the heads' first layers, which --head-l2-init-coef pulls toward "
                         "their initial weights: the two are not defined together")
    _held = held_parameters(model) if hold_norms else None
    if adam_beta2 != 0.999 or adam_eps != 1e-8 or policy_head_lr_mult != 1.0:
        print(f"[optimiser] AdamW betas (0.9, {adam_beta2}), eps {adam_eps:g}, policy heads at x{policy_head_lr_mult} "
              f"the rate", flush=True)
    if teacher_coef > 0.0:
        if not teacher_checkpoint:
            raise ValueError("--teacher-coef needs --teacher-checkpoint")
        teacher_net = NeuralAgent.from_checkpoint(teacher_checkpoint, device=dev).model
        check_obs_width(teacher_net)
        if model_obs_features(teacher_net) != model_obs_features(model):
            raise ValueError(f"teacher {teacher_checkpoint} reads observation features "
                             f"{model_obs_features(teacher_net):#x}, the learner "
                             f"{model_obs_features(model):#x}")
        if checkpoint_merged_influence(teacher_checkpoint) != bool(merged_influence):
            raise ValueError(f"teacher {teacher_checkpoint} acts in another action view than "
                             f"the learner (merged influence {bool(merged_influence)})")
        print(f"[teacher] distilling {teacher_checkpoint} on the {teacher_seat} seat's own "
              f"decisions, coef {teacher_coef}", flush=True)

    # 4. Instantiate the NashPG trainer
    trainer = NashPGTrainer(
        active_net=model,
        env=env,
        num_envs=num_envs,
        buffer_size=buffer_size,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        decay_norms_biases=decay_norms_biases,
        adam_betas=(0.9, float(adam_beta2)),
        adam_eps=float(adam_eps),
        lr_mults=_lr_mults,
        no_decay=_no_decay,
        optimizer_apart=_l1_names if level1_warmup_steps else None,
        optimizer_held=_held,
        eta=eta,
        vf_coef=vf_coef,
        value_dist_coef=value_dist_coef,
        adv_filter_quantile=adv_filter_quantile,
        ent_coef=entropy_coef,
        gamma=gamma,
        gae_lambda=gae_lambda,
        num_epochs=int(ppo_epochs),
        clip_eps=float(clip_eps),
        ref_update_freq=ref_update_freq,
        max_grad_norm=1.0,
        # "auto" (None) means off. Global slicing measurably degrades the policy -- it strips
        # the outcome signal from clean wins too -- so it is opt-in for ablations only.
        slice_turn_boundaries=(False if slice_turn_boundaries is None else slice_turn_boundaries),
        same_perspective_bootstrap=same_perspective_bootstrap,
        per_player_gae=per_player_gae,
        search_ce_coef=search_ce_coef,
        search_sims=search_sims,
        search_subsample=search_subsample,
        search_node_filter=search_node_filter,
        search_gumbel_k=search_gumbel_k,
        search_prior_temperature=search_prior_temperature,
        search_teacher_net=search_teacher_net,
        search_value_beta=search_value_beta,
        search_rollout_horizon=search_rollout_horizon,
        search_rollout_k=search_rollout_k,
        search_rollout_worlds=search_rollout_worlds,
        search_rollout_stop=search_rollout_stop,
        search_rollout_leaf_side=search_rollout_leaf_side,
        predeal_value_coef=predeal_value_coef,
        afterstate_value_coef=afterstate_value_coef,
        afterstate_frac=afterstate_frac,
        update_bf16=update_bf16,
        bf16_fp32_heads=bf16_fp32_heads,
        afterstate_advantage=afterstate_advantage,
        afterstate_lambda_opp=afterstate_lambda_opp,
        setup_random_frac=setup_random_frac,
        searched_games_workers=searched_games_workers,
        searched_games_envs=searched_games_envs,
        searched_value_coef=searched_value_coef,
        searched_value_batch=searched_value_batch,
        search_workers=search_workers,
        search_teacher_policy=search_teacher_policy,
        teacher_net=teacher_net,
        teacher_coef=teacher_coef,
        teacher_seat={"us": 1, "ussr": -1, "both": 0}[teacher_seat],
        priority_alpha=priority_alpha,
        defcon_coef=defcon_coef,
        temperature_schedule=True,
        setup_explore_frac=setup_explore_frac,
        rollout_temps=rollout_temps,
        merged_influence=merged_influence,
        macro_influence=macro_influence,
        per_seat_adv_norm=per_seat_adv_norm,
        adv_norm_learner_only=adv_norm_learner_only,
        opponent_temperature=opponent_temperature,
        wolf_seat_weight=wolf_seat_weight,
        wolf_power=wolf_power,
        wolf_ema_games=wolf_ema_games,
        wolf_scope=wolf_scope,
        wolf_dead_zone=wolf_dead_zone,
        wolf_dead_zone_mode=wolf_dead_zone_mode,
        adv_norm_floor=adv_norm_floor,
        entropy_ceiling=entropy_ceiling,
        target_kl=target_kl,
        entropy_normalize=entropy_normalize,
        setup_entropy_floor=setup_entropy_floor,
        setup_entropy_lr=setup_entropy_lr,
        setup_entropy_max_coef=setup_entropy_max_coef,
        setup_mc_credit=setup_mc_credit,
        setup_script_frac=setup_script_frac,
        setup_script_openings=tuple(setup_script_openings or ()),
        play_mode_temp=play_mode_temp,
        play_mode_floor=play_mode_floor,
        floor_scope=floor_scope,
        floor_from=floor_from,
        floor_anneal_from=floor_anneal_from,
        floor_anneal_steps=floor_anneal_steps,
        seed_scenarios=tuple(seed_scenarios or ()),
        seed_frac=seed_frac,
        seed_scenarios_from=seed_scenarios_from,
        forced_openings_frac=forced_openings_frac,
        forced_openings_us=forced_openings_us,
        forced_openings_ussr=forced_openings_ussr,
        aux_opp_legality=aux_opp_legality,
        aux_opp_legality_frac=aux_opp_legality_frac,
        aux_opp_legality_min_batch=aux_opp_legality_min_batch,
        aux_opp_card=aux_opp_card,
        aux_opp_hand=aux_opp_hand,
        aux_opp_hand_frac=aux_opp_hand_frac,
        mode_cf_coef=mode_cf_coef,
        mode_cf_subsample=mode_cf_subsample,
        mode_cf_playouts=mode_cf_playouts,
        mode_cf_from=mode_cf_from,
        turn_credit_coef=turn_credit_coef,
        turn_credit_budget=turn_credit_budget,
        turn_credit_worlds=turn_credit_worlds,
        turn_credit_beta=turn_credit_beta,
        turn_credit_k=turn_credit_k,
        turn_credit_floor=turn_credit_floor,
        turn_credit_nested_p=turn_credit_nested_p,
        turn_credit_nested_share=turn_credit_nested_share,
        turn_credit_narrow_share=turn_credit_narrow_share,
        turn_credit_cap=turn_credit_cap,
        turn_credit_steps=turn_credit_steps,
        turn_credit_batch=turn_credit_batch,
        turn_credit_buffer=turn_credit_buffer,
        turn_credit_workers=turn_credit_workers,
        force_applicable_events=tuple(force_applicable_events or ()),
        force_event_frac=force_event_frac,
        force_events_from=force_events_from,
        force_event_credit=force_event_credit,
        floor_rows_kind=floor_rows_kind,
        setup_mc_coef=setup_mc_coef,
        setup_mc_min_batch=setup_mc_min_batch,
        aux_own_coef=aux_own_coef,
        aux_vp_coef=aux_vp_coef,
        aux_sample_frac=aux_sample_frac,
        aux_min_batch=aux_min_batch,
        aux_card_coef=aux_card_coef,
        aux_card_sample_frac=aux_card_sample_frac,
        aux_card_min_batch=aux_card_min_batch,
        aux_card_buffer=aux_card_buffer,
        aux_card_steps=aux_card_steps,
        aux_card_batch=aux_card_batch,
        compile_update=compile_update,
        z_loss_coef=z_loss_coef,
        logit_gap_coef=logit_gap_coef,
        zero_avoid_coef=zero_avoid_coef,
        zero_avoid_scope=zero_avoid_scope,
        head_l2_init_coef=head_l2_init_coef,
        value_selfplay_only=value_selfplay_only,
        value_learner_only=value_learner_only,
        update_learner_rows_only=update_learner_rows_only,
        side_independent_update=bool(side_independent_update),
        win_value_loss=win_value_loss,
        adv_filter_scope=adv_filter_scope,
        critic_prior=critic_prior_window > 0,
        critic_prior_gain=critic_prior_gain,
        critic_prior_gain_init=critic_prior_gain_init,

        logit_gap=logit_gap,
        setup_block_lambda=setup_block_lambda,
        block_lambda=block_lambda,
        phase_lock_path=phase_lock,
        rollouts_per_update=int(rollouts_per_update),
        temperature_pairs=_temp_pairs,
        zero_avoid_temp1_only=bool(zero_avoid_temp1_only),
        explore=_explore,
        policy_temp1_only=bool(policy_temp1_only),
        explore_cut=bool(explore_cut),
        overlap_rollout=bool(overlap_rollout),
        level1_groups=int(level1_groups),
        cuda_graphs=cuda_graphs,
        device=dev,
    )
    trainer.fast_host_copies = bool(fast_host_copies)
    trainer.restart_pool = restart_pool
    if learner_rule:
        # P58 (owner, 2026-11-29): a rule imposed on the learner as a restriction of its mask (tools/lib/learner_rules.py).
        # Nothing may force the learner's moves around it: a forced move outside the restricted mask would be stored
        # with a log-prob the restricted policy never gives.
        _lr = [n for n, on in (("--force-applicable-events", bool(force_applicable_events)),
                               ("--seed-scenarios", bool(seed_scenarios)),
                               ("--active-search-spec", bool(active_search_spec))) if on]
        if _lr:
            raise ValueError(f"--learner-rule {learner_rule} does not combine with {', '.join(_lr)}: they force the "
                             f"learner's moves around the restricted mask")
        trainer.learner_rule = RuleTracker(int(num_envs), str(learner_rule))
        print(f"[learner rule] {learner_rule}: at the learner's Ops influence placements of its own action round, a "
              f"battleground it held at the start of the opponent's last action round, now contested and back within "
              f"the points left (<= 3), is where the points go (the cheapest; the policy chooses among equals)"
              + ("; and Ops for influence / a card whose Ops cover it, at its play-mode and card choices"
                 if learner_rule == "repair_strong" else "")
              + " -- a mask restriction on every row the learner decides", flush=True)
    if active_search_spec:
        # P36's gated active search: the search CE weight is its own, so no queued searcher may be on.
        if search_ce_coef > 0.0 or search_value_beta > 0.0 or search_rollout_horizon > 0:
            raise ValueError("--active-search-spec takes no other search targets (--search-ce-coef, "
                             "--search-value-beta, --search-rollout-horizon)")
        trainer.active_search = ActiveSearch(
            model, active_search_spec, device=trainer.device, frac=active_search_frac,
            gate_every=active_search_gate_every_steps, gate_games=active_search_gate_games,
            gate_threshold=active_search_gate_threshold, gate_only=active_search_gate_only,
            refresh_every=active_search_refresh_steps, refresh_every_late=active_search_refresh_steps_late,
            late_from=active_search_late_from)
        trainer.search_ce_coef = float(active_search_ce_coef)
        print(f"[active search] {trainer.active_search.label}: a gate check every "
              f"{active_search_gate_every_steps / 1e6:.0f}M ({active_search_gate_games} games, root against the raw "
              f"snapshot, opens at {100 * active_search_gate_threshold:.0f}%)"
              + (", checks only (never joins)" if active_search_gate_only else
                 f"; once open, 1 in {1 / active_search_frac:.0f} learner entry decisions played by the root, "
                 f"search CE {active_search_ce_coef}"), flush=True)

    # Frozen-opponent sampling. A share of environments plays the learner against a past
    # snapshot instead of against itself, so the outcome depends on the learner's actions
    # again and the advantage signal has something to be non-zero about. See
    # ai/training/opponent_pool.py and research/archive/E3_ladder/plans/P10_opponent_sampling.md.
    _league_seen: Set[str] = set()

    def _league_scan() -> int:
        """P24: add the league directories' new snapshots to the pool; returns how many.

        Only the newest `league_pool_size` of what is new are loaded -- the league group keeps
        no more than that, so loading older ones would only evict them again. A snapshot that
        fails to load is left unseen, to be tried at the next scan.
        """
        pool = trainer.opponent_pool
        if pool is None or not league_dirs:
            return 0
        new = scan_league_snapshots(league_dirs, _league_seen)
        _league_seen.update(new)
        added = 0
        # P45: the newest `league_pool_size` of each seat (capacity holds per seat), oldest first.
        by_seat: Dict[Optional[int], List[str]] = {}
        for q in new:
            try:
                by_seat.setdefault(league_member_seat(q), []).append(q)
            except ValueError as exc:
                print(f"[league] refused {q}: {exc}", flush=True)
        take = sorted((q for qs in by_seat.values() for q in qs[-int(league_pool_size):]), key=new.index)
        for q in take:
            try:
                seat = league_member_seat(q)
                net = load_pool([q], dev)[0]
            except Exception as exc:
                print(f"[league] could not load {q} ({exc}); will retry at the next scan",
                      flush=True)
                _league_seen.discard(q)
                continue
            m = LEAGUE_SNAPSHOT_RE.search(os.path.basename(q))
            pool.add(net, int(m.group(1)) if m else 0, merged=checkpoint_merged_influence(q),
                     path=q, group="league", macro=_is_macro(net), seat=seat)
            print(f"[league] member {os.path.basename(q)} seat="
                  f"{ {1: 'us', -1: 'ussr', None: 'either'}[seat] }", flush=True)
            added += 1
        if added:
            print(f"[league] +{added} member(s); league group now "
                  f"{sum(g == 'league' for g in pool.groups)} of {len(pool.nets)}", flush=True)
        return added

    if opponent_frac > 0.0 and (opponent_checkpoints or opponent_self_pool or league_dirs):
        _lock = {"us": 1, "ussr": -1, None: None}[opponent_lock_side]
        # Defined for both branches: a fixed-checkpoint pool has no recorded state to restore,
        # and the code after the branch reads these unconditionally.
        _saved_pool: Optional[Dict[str, Any]] = None
        _seed_steps: List[int] = []
        _seed_paths: List[str] = []
        _seed_groups: Optional[List[str]] = None
        _seed_seats: Optional[List[Optional[int]]] = None
        if opponent_checkpoints:
            _seed_nets = load_pool(opponent_checkpoints, dev)
            _seed_merged = [checkpoint_merged_influence(p) for p in opponent_checkpoints]
            _seed_macro = [_is_macro(n) for n in _seed_nets]
            _src = f"{len(opponent_checkpoints)} fixed snapshot(s)"
            if _fixed_seats is not None:
                # --opponent-seat: each member plays its seat only, the learner the other in all their games.
                _seed_seats = list(_fixed_seats)
                _lock = -_fixed_seats[0]
                _src += f" seated {opponent_seat} (the learner plays {'ussr' if opponent_seat == 'us' else 'us'} in their games)"
        elif not opponent_self_pool:
            # P24: a pool made only of other runs' snapshots -- the main exploiter's, which plays
            # nothing but the main agent's newest. Everything already on disk is marked seen, so
            # only the newest `league_pool_size` are ever played and later scans add what is new.
            _found = scan_league_snapshots(league_dirs or [], _league_seen)
            if not _found:
                raise RuntimeError(
                    f"--league-dirs holds no snapshot to play against: {league_dirs}. A league-only "
                    "pool needs at least one snapshot_<n>steps.pt there before it starts.")
            _league_seen.update(_found)
            _per_seat: Dict[Optional[int], List[str]] = {}
            for q in _found:
                _per_seat.setdefault(league_member_seat(q), []).append(q)
            _new = sorted((q for qs in _per_seat.values() for q in qs[-int(league_pool_size):]), key=_found.index)
            _seed_nets = load_pool(_new, dev)
            _seed_merged = [checkpoint_merged_influence(p) for p in _new]
            _seed_macro = [_is_macro(n) for n in _seed_nets]
            _seed_groups = ["league"] * len(_new)
            _seed_seats = [league_member_seat(q) for q in _new]
            _seed_steps = [int(m.group(1)) if (m := LEAGUE_SNAPSHOT_RE.search(os.path.basename(q))) else 0
                           for q in _new]
            _seed_paths = list(_new)
            _src = f"{len(_new)} league snapshot(s) from {', '.join(league_dirs or [])}"
        else:
            # On RESUME, rebuild the pool from the snapshots this run already wrote. The resume
            # state carries the model, optimiser, pi_ref, step counts and RNG -- not the pool --
            # so without this a resumed self-pool run restarts with one copy of its current self.
            # That is nearly plain self-play, and it would take ~60M steps to return to capacity:
            # an "extension" of a pooled run would spend its first third not really pooled, and
            # nothing would report it. Spread the seeds across the run's history rather than
            # taking the most recent, which is what the pool's eviction rule aims for too.
            _run_dir = ""
            if resume:
                _src_file = resolve_resume(resume)
                _run_dir = os.path.dirname(os.path.abspath(_src_file))
                _snaps = []
                for _f in os.listdir(_run_dir):
                    # pool_<n>steps.pt: a pool member written between snapshots. Where both
                    # exist for one step they hold the same weights; the snapshot is kept.
                    _m = re.match(r"(snapshot|pool)_(\d+)steps\.pt$", _f)
                    if _m:
                        _snaps.append((int(_m.group(2)), _m.group(1) == "pool",
                                       os.path.join(_run_dir, _f)))
                _snaps = [(n, q) for n, _, q in sorted(_snaps)]
                _snaps = [x for i, x in enumerate(_snaps) if i == 0 or x[0] != _snaps[i - 1][0]]

                # The pool the run actually held, recorded in its resume state. Preferred over
                # any reconstruction: eviction is by spacing and depends on the order snapshots
                # arrived, so an evenly-sampled rebuild lands on a *different* pool that merely
                # looks similar -- and it zeroes the win/game record, which a PFSP draw needs.
                # Losing the recorded pool is a change to the experiment that has to be asked for
                # (--reset-opponent-pool), so a state that cannot be read here is an error.
                _b = torch.load(_src_file, map_location="cpu", weights_only=False)
                _resume_step = int(_b.get("total_env_steps", 0))
                if not reset_opponent_pool:
                    _saved_pool = _b.get("opponent_pool")
                    if _saved_pool is not None and "seed_pool" in seed_changes(_b, _src_file, _launch_seeds,
                                                                               bool(in_place)):
                        # A new --seed-pool: the members and their record are restored, the draw is not.
                        _saved_pool = {k: v for k, v in _saved_pool.items() if k != "rng_state"}
                del _b

                _have = {n: q for n, q in _snaps}
                _want = [int(x) for x in (_saved_pool or {}).get("steps", [])]
                if _want:
                    _seed_steps, _seed_paths = locate_pool_members(_saved_pool or {}, _have)
                    _missing = len(_want) - len(_seed_steps)
                    if _missing:
                        # Audit T-17: the step-0 member (the frozen initial policy the pool was seeded with) is
                        # recorded without a path, and snapshot_0s.pt is not matched by step -- in a branched run
                        # it holds the branch point's weights, not step 0's -- so it is dropped on every resume
                        # whose record still holds it. A warning, not an error: raising would block nearly every
                        # pooled resume (spread eviction keeps step 0).
                        # TODO(pool): record the seed member's file when the pool is seeded, before the opponent
                        # pool is used again.
                        _lost = sorted(set(_want) - set(_seed_steps))
                        print(f"[opponent pool] WARNING: {_missing} of {len(_want)} recorded members have no "
                              f"snapshot on disk and are DROPPED (steps {_lost}); the resumed pool is not the "
                              f"pool the run held.", flush=True)
                if not _seed_paths:
                    # No record, or none of it survives: spread evenly over the run's history,
                    # which is what the pool's own eviction rule aims for.
                    refuse_future_pool_snapshots([n for n, _ in _snaps], _resume_step, _run_dir)
                    if len(_snaps) > opponent_pool_size:
                        _idx = np.linspace(0, len(_snaps) - 1,
                                           opponent_pool_size).round().astype(int)
                        _snaps = [_snaps[int(i)] for i in sorted(set(_idx.tolist()))]
                    _seed_paths = [q for _, q in _snaps]
                    _seed_steps = [n for n, _ in _snaps]
                    _saved_pool = None

            if _seed_paths:
                _seed_nets = load_pool(_seed_paths, dev)
                if add_rule_bits:
                    # --resume-add-rules / --resume-add-features: the run's own past selves play the branch's rules
                    # and read its view too, so the pool keeps the learner's exact feature set (the weights are
                    # untouched, or for last_play widened by zero columns: each plays what it did).
                    _seed_nets = [add_feature_bits(_n, add_rule_bits) for _n in _seed_nets]
                # Each member keeps the action view it was trained in (P23): E4-era snapshots of
                # a lineage continued as E4.1 go on being shown E4 masks.
                _seed_merged = [checkpoint_merged_influence(p) for p in _seed_paths]
                _seed_macro = [_is_macro(n) for n in _seed_nets]
                _span = _seed_steps[-1] - _seed_steps[0]
                _how = "restored" if _saved_pool else "rebuilt"
                _src = (f"{len(_seed_nets)} snapshot(s) of this run, spanning "
                        f"{_span / 1e6:.0f}M steps ({_how} on resume)")
            else:
                # A fresh self-growing pool has nothing to play against at step 0, so it is
                # seeded with a frozen copy of the starting policy -- the run's own past self,
                # which is exactly what the pool is made of thereafter.
                _seed_nets = [_copy.deepcopy(model).to(dev)]
                _seed_merged = [bool(merged_influence)]
                _seed_macro = [bool(macro_influence)]
                _src = "self (seeded from the initial policy)"
                if resume and not reset_opponent_pool:
                    # For a RESUMED run this branch is never what anyone wanted: the run has a
                    # history of snapshots and should be playing them. Reaching here means none
                    # were found, and the last time that happened nothing said so --
                    # E3-29-28_20260917_074357 trained 5M steps against a single frozen copy of
                    # itself, winning 99.7%, and the resulting "collapse" cost two days of
                    # investigation aimed at the CE coefficient and the reference schedule.
                    # See research/archive/E3_ladder/log/P15_X4b_collapse_is_pool_starvation.md.
                    print("[opponent pool] WARNING: resuming a self-growing pool but found no "
                          f"snapshots in {_run_dir!r}, so the pool starts at ONE frozen copy of "
                          "the current policy. This is nearly plain self-play and the arm will "
                          "not be comparable to a pooled one. Pass --reset-opponent-pool if that "
                          "is deliberate; otherwise check that the resume path names a run "
                          "directory that holds snapshot_<n>steps.pt files.", flush=True)
        # A fixed opponent trained under other rule bits (e.g. an E8 network against an E8.1 learner) keeps
        # its own rules in its seat. One that reads other observation bits (2026-11-28: J1 / B6, 0x4 / 0xc, against
        # R185's 0x380c) is observed in its own set only under --per-player-gae --update-learner-rows-only, where no
        # learner target reads a value at its rows; OpponentPool refuses it otherwise.
        _opp_features: Optional[int] = None
        if opponent_checkpoints and not opponent_self_pool:
            _fs = {model_obs_features(n) for n in _seed_nets}
            if len(_fs) == 1 and next(iter(_fs)) != trainer.obs_features:
                _opp_features = next(iter(_fs))
        trainer.opponent_pool = OpponentPool(
            _seed_nets,
            num_envs=num_envs,
            frac=opponent_frac,
            seed=(_seed_pool or 0),
            lock_learner_side=_lock,
            capacity=opponent_pool_size,
            pfsp=bool(opponent_pfsp),
            pfsp_weighting=opponent_pfsp_weighting,
            pfsp_uniform_mix=opponent_pfsp_uniform_mix,
            merged=_seed_merged,
            macro=_seed_macro,
            seat_balance=seat_balance,
            seat_balance_max_frac=seat_balance_max_frac,
            fixed_env_sides=opponent_fixed_env_sides,
            groups=_seed_groups,
            league_capacity=int(league_pool_size) if league_dirs else 0,
            league_frac=league_frac,
            obs_features=trainer.obs_features,
            seats=_seed_seats,
            per_game_own=bool(opponent_per_game),
            prior_window=int(critic_prior_window),
            prior_turn_weight=(float(critic_prior_turn_weight[0]), float(critic_prior_turn_weight[1])),
            eviction=str(opponent_pool_eviction),
            opponent_obs_features=_opp_features,
            opponent_own_view=bool(per_player_gae and update_learner_rows_only),
        )
        if _opp_features is not None:
            trainer.seat_env(*trainer.opponent_pool.seat_features())
            _own = trainer.opponent_pool.observation_bits_differ
            print(f"[opponent pool] the fixed opponent's seat plays its own rule bits"
                  f"{' and is observed in its own observation bits' if _own else ''}: features "
                  f"{_opp_features:#x} against the learner's {trainer.obs_features:#x}"
                  + (f" (observation bits {_own:#x} differ; each seat's rows are built in its own set)" if _own else ""),
                  flush=True)
        if any(_seed_merged) or any(_seed_macro) or merged_influence or macro_influence:
            print(f"[opponent pool] action views (P23 / P42): learner "
                  f"{'E4.1' if merged_influence else 'macro' if macro_influence else 'E4'}, members "
                  f"{sum(_seed_merged)} E4.1 / {sum(_seed_macro)} macro / "
                  f"{len(_seed_merged) - sum(_seed_merged) - sum(_seed_macro)} E4", flush=True)
        if opponent_checkpoints and not opponent_self_pool:
            # The fixed members' files, recorded so a resume of this run finds the same members and keeps their
            # critic-prior table (OpponentPool.restore_prior; 2026-11-28).
            trainer.opponent_pool.paths = [os.path.abspath(q) for q in opponent_checkpoints]
            if critic_prior_window > 0 and resume:
                _pb = torch.load(resolve_resume(resume), map_location="cpu", weights_only=False).get("opponent_pool")
                _restored = _pb is not None and trainer.opponent_pool.restore_prior(_pb)
                _how_prior = ("restored from the resume state" if _restored else
                              "not in the resume state for these members: every member starts at 50%")
                print(f"[critic prior] the running scores per member and seat, and self-play's: {_how_prior}",
                      flush=True)
        if opponent_self_pool and not opponent_checkpoints and _saved_pool:
            trainer.opponent_pool.load_state_dict(_saved_pool, _seed_steps, _seed_paths)
        elif _seed_groups is not None:
            trainer.opponent_pool.steps = list(_seed_steps)
            trainer.opponent_pool.paths = list(_seed_paths)
        elif opponent_self_pool and not opponent_checkpoints and _seed_paths:
            # A rebuild has no record to restore, but its members' steps are known and must be
            # kept for the same reason: at step 0 they would be the first evicted.
            trainer.opponent_pool.steps = list(_seed_steps)
            trainer.opponent_pool.paths = list(_seed_paths)
        if reset_opponent_pool and resume:
            print("[opponent pool] --reset-opponent-pool: the recorded pool was discarded "
                  "deliberately.", flush=True)
        print(f"[opponent pool] {_src}, frac={opponent_frac}, capacity={opponent_pool_size}, "
              f"self-growing={bool(opponent_self_pool)}, learner side="
              f"{opponent_lock_side or ({1: 'us', -1: 'ussr'}[_lock] if _lock is not None else 'alternating')}, "
              f"draw={'PFSP-' + opponent_pfsp_weighting if opponent_pfsp else 'uniform'}"
              + (f" (uniform floor {opponent_pfsp_uniform_mix})" if opponent_pfsp else "")
              + (f", eviction={opponent_pool_eviction}" if opponent_pool_eviction != "spread" else "")
              + (f", seat-balance=on (max frac {seat_balance_max_frac})" if seat_balance else ""))
        if _fixed_seats is not None:
            _pool = trainer.opponent_pool
            for _k, (_oid, _path) in enumerate(zip(_pool.ids, opponent_checkpoints or [])):
                print(f"[opponent pool] member m{_oid}: {_path} seat={opponent_seat} "
                      f"(features {model_obs_features(_pool.nets[_k]):#x}, the learner's {trainer.obs_features:#x})",
                      flush=True)
        if league_dirs:
            print(f"[league] dirs={', '.join(league_dirs)}, capacity={league_pool_size}, "
                  f"share of draws={'by size' if league_frac is None else league_frac}", flush=True)
            if opponent_self_pool:
                _league_scan()
    if isinstance(reward_calc, (RegionTargetedReward, EndingTargetedReward)) and reward_calc.learner_side == 0:
        # One exploiter for both seats (owner, 2026-11-19): each game's seat is the pool's draw, and every env must be
        # against the fixed opponent (a self-play env has no exploiter seat to pay).
        _rp = trainer.opponent_pool
        if _rp is None or float(opponent_frac) < 1.0:
            raise ValueError("--target-region / --target-endings without --opponent-lock-side need --opponent-frac 1.0 "
                             "against fixed --opponent-checkpoints: the exploiter's seat is drawn per game by the pool")
        if not adv_norm_learner_only:
            # 2026-11-20: both seats against a frozen copy of itself, the advantages normalised over the opponent's
            # stored transitions too (roughly the negative of the learner's) collapse the learner -- recent win rate
            # 7.7% -> 0.4% in 40M steps, entropy 1.34 -> 1.37, with or without the region term; with the statistics over
            # its own transitions it holds 13-14% (the P24 loop, rollout_buffer.py).
            raise ValueError("a both-seat exploiter (no --opponent-lock-side) needs --adv-norm-learner-only: both seats "
                             "against a frozen opponent collapse without it")
        reward_calc.attach_sides(lambda: trainer.opponent_pool.learner_side)
    if isinstance(reward_calc, TakeTargetedReward):
        # Seat-locked: the pool's learner seat is checked against the lock at every step.
        _take_pool = trainer.opponent_pool
        if _take_pool is None:
            raise ValueError("--target-takes needs the fixed opponent (--opponent-frac 1.0 --opponent-checkpoints)")
        reward_calc.attach_sides(lambda: _take_pool.learner_side)
    if searched_opponent_spec:
        # P40 Arm S. Its block of envs sits after the pool's mixed ones, and nothing else may move
        # those games or reassign them: forced plays, the active search, seat balancing (which
        # redraws which envs are mixed) and per-player GAE (no pass-through for held rows).
        _pool = trainer.opponent_pool
        if _pool is None:
            raise ValueError("--searched-opponent-spec needs the opponent pool (invariant 14)")
        if seat_balance:
            raise ValueError("--searched-opponent-spec with --seat-balance: balancing redraws which envs are mixed, "
                             "so it could hand a searched env to the pool")
        _clash = [n for n, on in (("--active-search-spec", trainer.active_search is not None),
                                  ("--seed-scenarios", trainer.seeder is not None),
                                  ("--forced-openings-frac", trainer.opening_seeder is not None),
                                  ("--force-applicable-events", trainer.event_forcer is not None),
                                  ("--setup-script-frac", trainer.setup_script_frac > 0.0),
                                  ("--per-player-gae", bool(per_player_gae))) if on]
        if _clash:
            raise ValueError(f"--searched-opponent-spec cannot be combined with {', '.join(_clash)}")
        trainer.searched_opp = SearchedOpponent(
            model, searched_opponent_spec, device=trainer.device, num_envs=num_envs,
            share=searched_opponent_share, pool_mixed=int(_pool.is_mixed.sum()),
            refresh_every=searched_opponent_refresh_steps, batch=searched_opponent_batch,
            max_wait=searched_opponent_max_wait, scope=searched_opponent_scope,
            seed=int(seed if seed is not None else 0) + 13579)
        trainer.buffer.uses_hold = True
        print(f"[searched opponent] {trainer.searched_opp.label} at {searched_opponent_scope} decisions, on a "
              f"snapshot of the learner refreshed every {searched_opponent_refresh_steps / 1e6:.0f}M, greedy "
              f"elsewhere; envs {int(trainer.searched_opp.envs[0])}-{int(trainer.searched_opp.envs[-1])} of "
              f"{num_envs} (share {searched_opponent_share:g}); games held until {searched_opponent_batch} wait "
              f"or one has waited {searched_opponent_max_wait} steps", flush=True)
    if side_independent_update:
        print("[side-independent update] the two side networks as independent models: advantages normalised per "
              "seat, every loss a mean over its own side's rows, gradients clipped per network "
              "(--side-independent-update)", flush=True)
    elif per_seat_adv_norm:
        print("[advantages] normalised per seat (--per-seat-adv-norm)", flush=True)
    if adv_norm_learner_only:
        print("[advantages] mean and spread from the learner's own transitions "
              "(--adv-norm-learner-only)", flush=True)
    if opponent_temperature is not None:
        print(f"[opponent pool] opponents play at temperature {opponent_temperature:g} "
              f"({'greedy' if opponent_temperature <= 0 else 'sampled'}; --opponent-temperature)",
              flush=True)
    if wolf_seat_weight:
        print(f"[wolf] per-seat weights from the self-play USSR share on the {wolf_scope} "
              f"objective: power={wolf_power}, dead zone={wolf_dead_zone} ({wolf_dead_zone_mode}), "
              f"memory={wolf_ema_games:g} games "
              f"(--wolf-seat-weight --wolf-scope {wolf_scope})", flush=True)

    if adv_norm_floor > 0.0:
        print(f"[P25 3j] advantage-normaliser floor: divide by max(batch std, {adv_norm_floor:g} x EMA "
              f"of the batch std); EMA memory 20M steps, floor from 2M (--adv-norm-floor)", flush=True)
    if entropy_ceiling > 0.0:
        print(f"[P25 3k] per-seat entropy ceiling {entropy_ceiling:g} nats, one-sided: coefficient in "
              f"[-0.02, ent_coef], lr 0.01 per nat per iteration, from 5M steps (--entropy-ceiling)",
              flush=True)
    if z_loss_coef > 0.0:
        print(f"[z-loss] coef {z_loss_coef:g} on the policy logits' log-normaliser (--z-loss-coef)",
              flush=True)
    if opponent_per_game:
        print("[opponent per game] own-pool opponents are held for the whole game (--opponent-per-game, P45 L6)", flush=True)
    if critic_prior_window > 0:
        print(f"[critic prior] pool games' win value shifted by w(turn) * beta(opponent, seat), running scores over "
              f"{critic_prior_window} games, w {critic_prior_turn_weight[0]:g} -> {critic_prior_turn_weight[1]:g} over "
              f"turns 1-10 (--critic-prior-window, P46b)", flush=True)
        if critic_prior_gain == "learned":
            print(f"[critic prior] the gain is learned: g(s) = {'the turn line' if critic_prior_gain_init == 'line' else '0'} "
                  f"+ h(s), h a critic head on the trunk (prior_gain_head, zero at the start) at x{critic_prior_gain_lr_mult:g} "
                  f"the rate (--critic-prior-gain learned, P46c)", flush=True)
    if value_selfplay_only:
        print("[value self-play only] the value heads train on self-play games' rows only; pool games still enter "
              "GAE and the policy loss (--value-selfplay-only, P44 diagnostic)", flush=True)
    if head_l2_init_coef > 0.0:
        print(f"[head L2-init] coef {head_l2_init_coef:g} on sum ||theta - theta_0||^2 over the policy and value heads "
              f"(--head-l2-init-coef, P44)", flush=True)
    if zero_avoid_coef > 0.0:
        print(f"[zero-avoiding] coef {zero_avoid_coef:g} on KL(uniform || pi) over the legal moves, "
              f"{'the learner' + chr(39) + 's rows' if zero_avoid_scope == 'all' else 'only the learner' + chr(39) + 's setup placements'} "
              f"(--zero-avoid-coef / --zero-avoid-scope, P41)", flush=True)
        if zero_avoid_temp1_only:
            print("[zero-avoiding] on the rows sampled at temperature 1 only, its mean over them (each side's); rows "
                  "sampled below 1 carry no term (--zero-avoid-temp1-only, P64)", flush=True)
    if explore_cut:
        print("[explore cut] every return cut at each turn boundary that does not end the game (the step its pre-deal "
              "park is filed at) and continued from each side's pre-deal win / VP value at nobody's inputs, whatever "
              "the next turn's draw: the win and VP returns, the node chain and the afterstate / pre-deal targets "
              "(--explore-cut, P64 3c)", flush=True)
    if policy_temp1_only:
        print("[policy rows] the PPO surrogate, the KL to pi_ref, the --target-kl stop's measurement, the zero-avoiding "
              "term and the entropy bonus on the rows sampled at temperature 1 only, each a mean over each side's own "
              "such rows; the advantages normalised over them; the critic on every row (--policy-temp1-only, P64 3c)",
              flush=True)
    if logit_gap_coef > 0.0:
        print(f"[logit gap] coef {logit_gap_coef:g} on legal logits more than {logit_gap:g} below the "
              f"top (--logit-gap-coef / --logit-gap)", flush=True)
    if compile_update != "off":
        print(f"[P26] the update's forwards run under torch.compile ({compile_update}); the "
              f"rollout stays eager with CUDA graphs (--compile-update)", flush=True)
    if entropy_normalize:
        print(f"[entropy] the bonus rewards entropy / log(legal) per decision (--entropy-normalize), "
              f"coefficient {entropy_coef:g}", flush=True)
    if setup_mc_credit:
        if forced_opening:
            raise ValueError("--setup-mc-credit has no setup to credit under --forced-opening")
        print(f"[setup MC credit] the learner's setup placements are credited with the game result "
              f"(advantage = result - V), coef {setup_mc_coef:g}, trained in batches of >= "
              f"{setup_mc_min_batch} once their games end; dropped from the lambda-return surrogate",
              flush=True)
    if setup_entropy_floor > 0.0:
        print(f"[setup entropy floor] {setup_entropy_floor:g} nats on the learner's setup placements; "
              f"coefficient adapts at lr {setup_entropy_lr:g} within [0, {setup_entropy_max_coef:g}]",
              flush=True)
    if target_kl > 0.0:
        print(f"[P25 3l] per-seat KL early stop at approx KL {target_kl:g} from the rollout policy "
              f"(--target-kl)", flush=True)

    # Opponent agents for evaluation (starts with baselines, dynamically appends past snapshots)
    opp_specs = eval_opponents or ["random", "heuristic"]
    opponents: List[PlayerAgent] = []
    for spec in opp_specs:
        try:
            opponents.append(load_agent(spec, device=dev))
        except Exception as e:
            print(f"Warning: Could not load opponent \"{spec}\": {e}", flush=True)

    t_start = time.time()
    # Evaluation and pool refreshes are charged to their own clock, not to the training
    # budget. Previously they came out of the same wall clock as training: one 3-hour run
    # spent 61% of its budget evaluating and completed 473 iterations while its A/B partner
    # completed 1024, purely because the arm that plays longer games has costlier
    # evaluations. That made a wall-clock budget silently policy-dependent.
    overhead_seconds = 0.0
    # Everything about a run's schedule is stated in env steps. A wall-clock budget cannot make
    # two arms comparable, because steps/sec depends on the policy -- one 3-hour A/B ended 1024
    # iterations against 473 for exactly that reason. The snapshot interval used to be DERIVED
    # from two time flags as `train_steps // (duration_seconds // snapshot_interval_seconds)`,
    # which is how E3-22-28's first attempt came to snapshot every 26.7M steps where its baseline
    # snapshotted every ~5M. Snapshots feed the opponent pool, so that silently made the arm a
    # two-factor experiment. There is no time flag left to get wrong.
    step_budget = int(train_steps)
    # The denominators of the head-norm trajectory logged every iteration (P38), from a fresh network of the
    # model's shape; the caller's random stream is untouched.
    fresh_head_norms: Dict[str, float] = (fresh_policy_head_norms(model) if isinstance(model, ColdWarNetV2) else {})
    snap_every_steps = int(snapshot_every_steps)
    next_snap_steps = snap_every_steps
    # --snapshot-eval-every-steps: the snapshot evaluation (the probe suite and the matches against the eval opponents)
    # runs at the first snapshot at or past each multiple of this many steps, and only there; everything else a
    # snapshot does (the file, resume_state.pt, the tagged resume states, the start pool) keeps the snapshot interval.
    # The evaluated model joins the eval-opponent list, so with a coarser grid the recent snapshots each evaluation
    # faces are the previous evaluations' (--eval-max-snapshot-opponents of them, one eval interval apart). Unset:
    # every snapshot is evaluated, exactly as before the flag (2026-12-05).
    snap_eval_every: Optional[int] = None if snapshot_eval_every_steps is None else int(snapshot_eval_every_steps)
    next_snap_eval_steps = snap_eval_every or 0
    # The pool grows on its own schedule (5M, as it always has), not the snapshot's: snapshots
    # moved to 10M on 2026-09-24 because evaluating one costs ~17% of a run's wall time at 5M
    # (research/log/P26_quick_screen.md), and tying the pool to them would have halved its growth
    # rate -- a change to training, where the snapshot interval should be a change to reporting.
    # A pool member that falls between snapshots is written as pool_<steps>steps.pt, which a
    # resume finds as it finds snapshots.
    pool_every = int(pool_every_steps)
    next_pool_steps = pool_every
    next_league_scan = 0
    it = 0
    #: The learner's smoothed results against the opponent (vs_opp_win_rate_ema*), from the first iteration that has one.
    vs_opp_smoother: Optional[opponent_games.ResultSmoother] = None

    injector = None
    if inject_dataset and inject_every > 0:
        injector = _HumanInjector(inject_dataset, model, dev, inject_every, inject_weight,
                                  setup_only=inject_setup_only)
        print(f"Injecting human data from {inject_dataset} every {inject_every} "
              f"iterations at weight {inject_weight}; "
              f"{len(injector.train_idx):,} train samples, "
              f"{injector.held_out_games} games held out and never injected",
              flush=True)

    print("=" * 80, flush=True)
    print(f"STARTING GENERIC TRAINING PIPELINE ({train_steps:,} steps, "
          f"snapshot every {snap_every_steps:,} steps"
          + (f", evaluated every {snap_eval_every:,}" if snap_eval_every is not None else "")
          + f", pool member every {pool_every:,})",
          flush=True)
    num_baselines = len(opponents)
    budget_desc = f"{train_steps:,} steps"

    print(f"Arch: {arch} | Envs: {num_envs} | Budget: {budget_desc} | "
          f"Opponents to evaluate: {[o.name for o in opponents]} "
          f"(+ up to {max_snapshot_opponents} recent snapshots)", flush=True)
    print("=" * 80, flush=True)

    # A continuation in place adds to the run's report rather than replacing the earlier legs'.
    with open(report_path, "a" if in_place else "w", encoding="utf-8") as f:
        f.write(f"\n## Continued {timestamp}\n\n" if in_place
                else f"# Snapshot Tournament Evaluation Report ({arch.upper()})\n\n")

    # Initial Snapshot (0s / start)
    resume_path = os.path.join(out_dir, RESUME_FILENAME)
    resumed_elapsed = 0.0
    _ema_state: Optional[Dict[str, Any]] = None
    _held_targets: Optional[Dict[str, float]] = None
    if resume_widen_split is not None and not (resume and resume_widen):
        raise ValueError("--resume-widen-split sizes the split of --resume --resume-widen; give both")
    if resume_fresh_optimizer and not resume:
        raise ValueError("--resume-fresh-optimizer restarts a resumed run's optimiser; give --resume")
    if resume_reset_policy_head and not resume:
        raise ValueError("--resume-reset-policy-head re-initialises a resumed network's policy head; give --resume")
    if resume_rescale_norms_from and (not resume or resume_weights):
        raise ValueError("--resume-rescale-norms-from rescales a resumed state's own network; give --resume, and not "
                         "--resume-weights, which would replace it")
    if resume_attach_level1 and (not resume or resume_weights):
        raise ValueError("--resume-attach-level1 adds level 1 to a resumed state's own network; give --resume, and not "
                         "--resume-weights, which would replace it")
    if resume:
        src = resolve_resume(resume)
        attach_level1 = bool(resume_attach_level1)
        if attach_level1 and in_place:
            # As with the rescale below: level 1 was attached where the run branched, and its state has one since.
            with open(metadata_path, encoding="utf-8") as f:
                _first = (json.load(f).get("legs") or [{}])[0]
            if not _first.get("resume_attach_level1"):
                raise ValueError("--resume-attach-level1 on a run that did not start with it: branch the state into a run "
                                 "of its own instead")
            print("[resume attach-level1] already attached where this run branched; not attached again", flush=True)
            attach_level1 = False
        rescale_from = resume_rescale_norms_from
        if rescale_from and in_place:
            # The flag stays on a continuation's command (it is part of the recipe), but the rescale happened where the
            # run branched: doing it again would undo the growth since.
            with open(metadata_path, encoding="utf-8") as f:
                _first = (json.load(f).get("legs") or [{}])[0]
            if _first.get("resume_rescale_norms_from") != rescale_from:
                raise ValueError("--resume-rescale-norms-from on a run that did not start with it: branch the state into a "
                                 "run of its own instead")
            print("[resume rescale] already applied where this run branched; not applied again", flush=True)
            rescale_from = None
        state = load_resume_state(src, model, trainer, seed=seed, seeds=_launch_seeds,
                                  skip_current_leg=bool(in_place), widen=resume_widen,
                                  widen_split=SPLIT if resume_widen_split is None else resume_widen_split,
                                  grow_tokens=resume_grow_tokens, reset_head=resume_reset_policy_head,
                                  fresh_optimizer=resume_fresh_optimizer,
                                  grow_sphere=resume_grow_sphere, grow_macro=grow_macro,
                                  add_rules=add_rule_bits, rescale_from=rescale_from,
                                  attach_level1=attach_level1)
        trainer.level1_warmup_start = int(state["level1_warmup_start"])
        if level1_warmup_steps and trainer.level1_warmup_start:
            print(f"[level 1] its warm-up counts from {trainer.level1_warmup_start:,} steps, where it was attached: "
                  f"x{warmup_factor(int(state['total_env_steps']) - trainer.level1_warmup_start, int(level1_warmup_steps)):.3g} "
                  f"now", flush=True)
        _ema_state = state.get("ema_state_dict")
        _held_targets = state.get("held_norms")
        if _held_targets is not None and not hold_norms:
            print("[hold norms] the state's layers were held at fixed norms; this run has no --hold-norms and lets them grow",
                  flush=True)
        if rescale_from or resume_weights or (not in_place and (resume_widen or resume_reset_policy_head)):
            _held_targets = None          # those layers are not the state's any more: held at what they are now
        # --seed-env drives the game seeds: restore the generator a continuation saved; a state without one (written
        # before it existed, or a branch under another seed) keys a fresh one by the seed and the step, so two resume
        # points never replay each other's deals.
        if isinstance(env, TsVectorizedEnv):
            if state.get("env_game_rng_state") is not None:
                env.set_game_rng_state(state["env_game_rng_state"])
            else:
                env.reseed_games([int(env_base_seed), int(state["total_env_steps"])])
        check_side_only(state.get("side_only"), model, opponent_lock_side, opponent_frac, update_learner_rows_only)
        trainer.side_only = state.get("side_only")
        it = state["iteration"]
        resumed_elapsed = state["elapsed_seconds"]
        # Rewind the clock so elapsed keeps counting from where the run stopped rather than from
        # zero. Nothing is scheduled on it any more -- it is reporting and ETA only.
        t_start -= resumed_elapsed
        # Snapshots are due by step count, and those steps already happened.
        next_snap_steps = ((state["total_env_steps"] // snap_every_steps) + 1) * snap_every_steps
        if snap_eval_every is not None:
            # The evaluation grid likewise: a resume mid-grid next evaluates at the grid's next multiple.
            next_snap_eval_steps = ((state["total_env_steps"] // snap_eval_every) + 1) * snap_eval_every
        next_pool_steps = ((state["total_env_steps"] // pool_every) + 1) * pool_every
        print(f"Resumed from {src}: {state['total_env_steps']:,} steps, iteration {it}, "
              f"{resumed_elapsed:.0f}s of training already done", flush=True)
        if not model_obs_features(model) & OBS_FEATURE_BITS["leaky_stop"]:
            # 2026-12-15 (owner): the engine gates global 86 to the decider's view. A state trained before then read the
            # decider's value in every view, so where this run reads a non-decider's side its rows now differ there.
            print("[obs] global 86 (ALLOW_EARLY_STOP) is the decider's alone since 2026-12-15: rows read from a side "
                  "that is not deciding (the afterstate and pre-deal critic rows, a searcher's leaves) read 0 there, where "
                  "a state trained before then read the decider's value; --obs-features <the run's set> leaky_stop "
                  "--resume-add-features leaky_stop continues in that earlier view", flush=True)
        if resume_weights:
            # Continue a run's training state (step count, optimizer, opponent pool, RNG) from other
            # weights of the same architecture -- e.g. RL resumed from a soup, which has no state of its own.
            _sd = torch.load(resume_weights, map_location=dev, weights_only=False)
            if isinstance(_sd, dict) and "model_state_dict" in _sd:
                _sd = _sd["model_state_dict"]
            check_state_obs_features(model, _sd, f"--resume-weights {resume_weights}")
            model.load_state_dict(_sd)
            trainer.reference_net.load_state_dict(_sd)
            print(f"[resume weights] the network and pi_ref start from {resume_weights}", flush=True)
        if trainer.temp_pairs is not None:
            # P64: the pair the value heads are read at outside the training rows is this launch's sharp pair (under
            # --explore-windows nobody's), whatever the restored state recorded.
            _was = value_temp_play(model)
            trainer.set_play_pair()
            if max(abs(a - b) for a, b in zip(_was, trainer.temp_pairs.sharp)) > 1e-6:
                print(f"[temperature pairs] play pair {_was} in the restored state -> {trainer.temp_pairs.sharp}",
                      flush=True)
        record_start_steps(metadata_path, int(state["total_env_steps"]))
        if trainer.active_search is not None:
            trainer.active_search.restore(state.get("active_search"), int(state["total_env_steps"]))
            _as_open = trainer.active_search.state.open_step
            print(f"[active search] resumed: {len(trainer.active_search.state.checks)} gate checks so far, gate "
                  + (f"open since {_as_open / 1e6:.0f}M" if _as_open is not None else "closed"), flush=True)
        if trainer.searched_opp is not None:
            trainer.searched_opp.restore(state.get("searched_opponent"))

    # Restored before anything reads or writes the weights: snapshot_0s.pt claims to be
    # this run's starting point, and an eval of it costs real time, so both have to see
    # the resumed policy rather than a fresh initialisation.
    # P28 step 2. The schedule counts from where this run starts unless told otherwise, so a
    # schedule switched on at a resume point leaves the steps already trained as they were; an
    # unchanged continuation in place keeps counting from where its schedule began.
    try:
        with open(metadata_path, encoding="utf-8") as f:
            _legs = list(json.load(f).get("legs") or [])
    except (OSError, ValueError):
        _legs = []
    _lr_start = resolve_lr_schedule_start(lr_schedule_start, int(trainer.total_env_steps), _legs, bool(in_place))
    record_lr_schedule_start(metadata_path, _lr_start)

    # Switched on after every transform of the resumed state, so what is held is the network this run trains.
    hold: Optional[NormHold] = None
    if hold_norms:
        hold = NormHold(model, _held_targets)
        hold.attach(trainer.optimizer)
        hold.mark(int(trainer.total_env_steps))
        trainer.norm_hold = hold
        print(f"[hold norms] {len(hold.layers)} layers held after every optimiser step, out of weight decay, "
              f"{'at the norms the state was held at' if _held_targets is not None else 'at their norms now'}: "
              + ", ".join(f"{n} {v:.4g}" for n, v in hold.targets.items()), flush=True)
        print("[hold norms] their rate: " + ("the schedule's" if not _hold_rate else "the schedule's times "
              + ", ".join(f"{m:g} at {s / 1e6:g}M" for s, m in _hold_rate)
              + f" (log-log between, constant outside); now x{rate_multiplier(int(trainer.total_env_steps), _hold_rate):.4g}"),
              flush=True)

    def _lr_now_flat(steps: int) -> float:
        """The scheduled rate without the warm-up."""
        return scheduled_lr(steps, lr, lr_schedule, start=_lr_start, every=int(lr_schedule_every),
                            values=tuple(float(v) for v in lr_schedule_values),
                            span=int(lr_schedule_span), lr_min=float(lr_min))

    def _lr_now(steps: int) -> float:
        return scheduled_lr(steps, lr, lr_schedule, start=_lr_start, every=int(lr_schedule_every),
                            values=tuple(float(v) for v in lr_schedule_values),
                            span=int(lr_schedule_span), lr_min=float(lr_min)) * warmup_factor(steps, int(lr_warmup_steps))

    if lr_schedule != "constant":
        _plan = (f"x {list(lr_schedule_values)} every {int(lr_schedule_every):,} steps"
                 if lr_schedule == "step" else
                 f"cosine to {lr_min:g} over {int(lr_schedule_span):,} steps")
        print(f"[lr schedule] {lr_schedule}: {lr:g} from {_lr_start:,} steps, then {_plan}; "
              f"now {_lr_now(int(trainer.total_env_steps)):g}", flush=True)
    if lr_warmup_steps > 0:
        print(f"[lr warmup] linear from 0 to the scheduled rate over the first {int(lr_warmup_steps):,} steps; "
              f"now {_lr_now(int(trainer.total_env_steps)):g}", flush=True)
    _za_full = float(zero_avoid_coef)
    if zero_avoid_ramp_steps > 0:
        if _za_full <= 0.0:
            raise ValueError("--zero-avoid-ramp-steps ramps --zero-avoid-coef in; give a coefficient > 0.")
        print(f"[zero-avoiding] ramped linearly from 0 to {_za_full:g} over the first {int(zero_avoid_ramp_steps):,} steps; "
              f"now {_za_full * warmup_factor(int(trainer.total_env_steps), int(zero_avoid_ramp_steps)):g} "
              f"(--zero-avoid-ramp-steps)", flush=True)
    # The rated model: the weight average under --ema-weights, the live weights otherwise. It is
    # what snapshots, pool members and evaluations see; the live weights keep training.
    ema: Optional[WeightEMA] = None
    if ema_weights > 0:
        ema = WeightEMA(model, float(ema_weights), state=_ema_state)
        print(f"[ema weights] tau {ema_weights:,.0f} steps; snapshots, pool members and evals use "
              f"the average ({'restored' if _ema_state is not None else 'started from the weights'})",
              flush=True)
    rated = ema.model if ema is not None else model

    snap_0_path = os.path.join(out_dir, "snapshot_0s.pt")
    # snapshot_0s.pt is the run's untrained start; a continuation in place keeps it.
    if not in_place:
        torch.save(model.state_dict(), snap_0_path)
    evaluate_and_log_snapshot(
        model=model,
        merged_influence=merged_influence,
        macro_influence=macro_influence,
        forced_opening=forced_opening,
        opponents=opponents,
        elapsed_seconds=0,
        out_dir=out_dir,
        report_path=report_path,
        games_per_side=eval_games_per_side,
        device=dev,
        add_to_opponents_after=True,
        arch=arch,
        num_baselines=num_baselines,
        max_snapshot_opponents=max_snapshot_opponents,
    )

    def _refresh_start_pool(tag: str) -> Dict[str, float]:
        """Rebuild the pool from the current policy and re-draw which env starts where."""
        if start_pool is None:
            return {}
        stats = start_pool.harvest(model, num_envs=min(256, max(32, num_envs)),
                                   num_episodes=start_pool_episodes)
        for i in range(num_envs):
            env_start_turns[i] = None
        assignment = start_pool.assign_starts(num_envs, DEFAULT_TURN_MIX)
        for i, turn in enumerate(assignment):
            env_start_turns[i] = turn
        sizes = {t: start_pool.size(t) for t in sorted(start_pool.buckets)}
        resumed = sum(1 for t in assignment if t is not None)
        print(f"  start pool ({tag}): {sizes} | {resumed}/{num_envs} envs resume mid-game",
              flush=True)
        return stats.as_metrics()

    def _progress_label(train_elapsed: float, steps_done: int) -> str:
        """Show progress against the active budget, with a projected wall-clock finish.

        A step budget is what makes two arms comparable, but it says nothing about how long
        the run will take, so project the finish from the rate observed so far and include
        evaluation overhead measured to date.
        """
        rate = steps_done / max(train_elapsed, 1e-6)
        remaining = max(0, step_budget - steps_done) / max(rate, 1e-6)
        eta = int(train_elapsed + overhead_seconds + remaining)
        return f"{steps_done:,}/{step_budget:,} steps, ETA {eta}s"

    # Which auxiliary loss terms this configuration actually trains. Everything else would be a
    # constant zero series.
    active_aux_losses: List[str] = []
    if defcon_coef > 0.0:
        active_aux_losses.append("defcon_risk_loss")
    if injector is not None:
        active_aux_losses.append("inject_loss")
    if logit_gap_coef > 0.0:
        active_aux_losses.append("logit_gap_loss")
        active_aux_losses.append("logit_gap_frac")
    if zero_avoid_coef > 0.0:
        active_aux_losses.append("zero_avoid_kl")
    if head_l2_init_coef > 0.0:
        active_aux_losses.append("head_l2_init_dist")
    if teacher_coef > 0.0:
        active_aux_losses.append("teacher_kl")
        active_aux_losses.append("teacher_rows")
    if search_value_beta > 0.0:
        active_aux_losses.extend(["search_value_rows", "search_value_vs_return", "search_value_vs_critic",
                                  "search_value_bias", "search_value_bias_us", "search_value_bias_ussr"])
    # The trainer's coefficient, not the argument: --active-search-spec sets it from
    # --active-search-ce-coef with --search-ce-coef at 0, and P36's active-search runs logged none of these.
    if float(trainer.search_ce_coef) > 0.0:
        # P15-X4b. The CE term's magnitude and its share of the raw gradient. Registering them
        # here rather than unconditionally keeps them off every run that has no searcher, and
        # registering them at ALL is the point: the arm that collapsed at ~20M logged neither,
        # so the first visible symptom was kl_div reaching 30 with the policy already gone.
        active_aux_losses.append("search_ce")
        active_aux_losses.append("search_ce_grad_frac")
        # Target/mask alignment, which search_ce only reports by accident: mass on a masked
        # action shows up as an absurd CE because the mask fill is -1e9, while the same
        # misalignment on a legal action is silent. These two measure it directly.
        # Entropy of the search target, to be read beside the policy's own "entropy". The decline
        # signature is policy entropy RISING; whether the target's rises with it decides whether
        # the CE term is teaching that flattening or merely failing to prevent it.
        # The two norms behind search_ce_grad_frac plus the searched-row count. A falling share
        # can mean the CE gradient shrank, the rest of the update grew, or fewer rows were
        # searched; the ratio alone cannot tell those apart and they need different fixes.
        active_aux_losses.append("search_ce_grad_norm")
        active_aux_losses.append("total_grad_norm")
        active_aux_losses.append("search_ce_rows")
        active_aux_losses.append("search_target_entropy")
        active_aux_losses.append("search_target_illegal_mass_max")
        active_aux_losses.append("search_target_illegal_row_frac")
        # Written only by the queued searcher (`_flush_search_targets`); an active-search run has none, and
        # would log them as the flat zero line this guard exists to keep off the plots.
        if getattr(trainer, "_searcher", None) is not None:
            active_aux_losses.append("search_saturated_frac")
            # What the real mask rejected from the searcher's answer before it became a target. A
            # small nonzero rate is correct -- determinization makes some illegal actions look legal;
            # zero would mean the filter is not running.
            active_aux_losses.append("search_dropped_visit_frac")
            active_aux_losses.append("search_dropped_row_frac")

    # Seeded from the trainer, not from the loop variable, which does not exist yet -- and from
    # the clock as it stands, not from zero: a resumed run's elapsed already includes the previous
    # leg, so a zero baseline would divide the first iteration's steps by hours and report ~0.
    prev_steps = int(trainer.total_env_steps)
    prev_elapsed = time.time() - t_start - overhead_seconds

    # The step-tagged resume files sit on a grid of `resume_every_steps` (owner, 2026-11-27: branches are taken at
    # multiples of 800M, so a resume state must exist at each grid step): one is written at the first snapshot at or
    # past each multiple. `tag_from` is the step the grid is counted from -- this leg's start, so a resumed run does not
    # re-tag the step it resumed at.
    tag_from: int = int(trainer.total_env_steps)

    _refresh_start_pool("initial")

    while True:
        elapsed = time.time() - t_start - overhead_seconds
        if trainer.total_env_steps >= step_budget:
            break

        # Curriculum stage switch from UsefulActionsReward to the zero-sum terminal reward
        if (is_curriculum and not curriculum_switched
                and trainer.total_env_steps >= curriculum_switch_at):
            curriculum_switched = True
            trainer.set_reward_calculator(ZeroSumTerminalReward())
            trainer.set_slice_turn_boundaries(False if slice_turn_boundaries is None else slice_turn_boundaries)
            print(f"\n{'=' * 80}", flush=True)
            print(f"[CURRICULUM] STAGE 2 SWITCH: Replaced UsefulActionsReward with "
                  f"ZeroSumTerminalReward at {trainer.total_env_steps:,} / "
                  f"{step_budget:,} steps", flush=True)
            print(f"{'=' * 80}\n", flush=True)

        it += 1
        _cur_lr = _lr_now(int(trainer.total_env_steps))
        _held_mult = rate_multiplier(int(trainer.total_env_steps), _hold_rate)
        if lr_schedule != "constant" or lr_warmup_steps > 0 or level1_warmup_steps > 0 or _hold_rate:
            # P67: level 1's groups (`level1`) ramp on --level1-warmup-steps when it is given, from where level 1 began.
            _wf1 = warmup_factor(int(trainer.total_env_steps) - trainer.level1_warmup_start, int(level1_warmup_steps))
            for _g in trainer.optimizer.param_groups:
                if level1_warmup_steps > 0 and _g.get("level1", False):
                    _g["lr"] = _lr_now_flat(int(trainer.total_env_steps)) * _wf1 * float(_g.get("lr_mult", 1.0))
                else:
                    _g["lr"] = _cur_lr * float(_g.get("lr_mult", 1.0))
                if _g.get("held", False):
                    _g["lr"] *= _held_mult
        if zero_avoid_ramp_steps > 0:
            setattr(trainer, "zero_avoid_coef",
                    _za_full * warmup_factor(int(trainer.total_env_steps), int(zero_avoid_ramp_steps)))
        _steps_before = int(trainer.total_env_steps)
        iteration_metrics = trainer.train_iteration()
        if zero_avoid_ramp_steps > 0:
            iteration_metrics["zero_avoid_coef_now"] = float(getattr(trainer, "zero_avoid_coef"))
        if ema is not None:
            ema.update(model, int(trainer.total_env_steps) - _steps_before)
        iteration_metrics["lr"] = _cur_lr
        if injector is not None:
            iteration_metrics["inject_loss"] = injector.maybe_step(it)
        total_env_steps = trainer.total_env_steps
        episode_stats = summarize_completed_episodes(iteration_metrics.get("completed_episodes", []))
        # The learner's games against an opponent (pool, fixed exploit target, searched root), per learner seat:
        # vs_opp_* (ai/training/opponent_games.py). episode_stats above stays the self-play games alone.
        vs_opp_stats: Dict[str, float] = {}
        if trainer.has_opponent:
            if vs_opp_smoother is None:
                vs_opp_smoother = opponent_games.ResultSmoother()
                print("[metrics] the learner's games against the opponent: vs_opp_* in the JSONL, vs_opponent/* in "
                      "TensorBoard (lines per chart: pooled + learner_us + learner_ussr); endgame/* is self-play "
                      "games only", flush=True)
            vs_opp_stats = opponent_games.opponent_iteration_stats(
                iteration_metrics.get("opponent_episodes", []), vs_opp_smoother, target_endings)

        # Log training step metrics
        step_metrics: Dict[str, Any] = {
            "iteration": it,
            "elapsed_seconds": int(elapsed),
            "total_steps": total_env_steps,
            # Rate since the previous iteration, not total/elapsed. The lifetime average is
            # meaningless on a resumed run -- its clock is rewound to include the previous leg, so
            # a run actually doing 7,123 steps/s reported 9,930 -- and it is what a reader checking
            # throughput is looking at. The lifetime figure is kept beside it, named for what it is.
            "steps_per_sec": int((total_env_steps - prev_steps) / max(1e-6, elapsed - prev_elapsed)),
            "steps_per_sec_avg": int(total_env_steps / max(1.0, elapsed)),
            # Where an iteration's time goes (P61): its rollouts' (stepping the games and the rollout forwards), its
            # update's, and under --rollouts-per-update > 1 the store's (the extra rows' targets, copies to the host).
            **{_tk: float(iteration_metrics[_tk]) for _tk in ("rollout_time", "update_time", "rollout_store_time")
               if _tk in iteration_metrics},
            "loss": iteration_metrics["loss"],
            "policy_loss": iteration_metrics["policy_loss"],
            "value_loss": iteration_metrics["val_loss"],
            # Under --win-value-loss bce value_loss is the cross-entropy; this is the win value's squared error on the
            # same rows, the number value_loss is under mse.
            **({"win_value_mse": float(iteration_metrics["win_value_mse"])}
               if "win_value_mse" in iteration_metrics else {}),
            # P33's pre-deal critic: its value loss on the turn-end park rows, and how many it had.
            **({"predeal_value_loss": float(iteration_metrics["predeal_value_loss"]),
                "predeal_rows": int(iteration_metrics["predeal_rows"])}
               if "predeal_value_loss" in iteration_metrics else {}),
            # The critic on searched games: its loss, the replay store's size, rows and games so far.
            **({k: iteration_metrics[k] for k in ("searched_value_loss", "searched_rows", "searched_rows_added",
                                                   "searched_games")}
               if "searched_value_loss" in iteration_metrics else {}),
            "kl_div": iteration_metrics["kl_div"],
            "entropy": iteration_metrics["entropy"],
            "clip_frac": iteration_metrics.get("clip_frac", 0.0),
            "explained_variance": float(iteration_metrics.get("explained_variance", 0.0)),
            "adv_std": float(iteration_metrics.get("adv_std", 0.0)),
            "adv_std_raw": float(iteration_metrics.get("adv_std_raw", 0.0)),
            "adv_frac_near_zero": float(iteration_metrics.get("adv_frac_near_zero", 0.0)),
            # Importance-ratio health, on every run rather than behind a flag: the failure they
            # exist to catch took one iteration and left every other instrument looking fine.
            "logratio_max": float(iteration_metrics.get("logratio_max", 0.0)),
            "old_logprob_min": float(iteration_metrics.get("old_logprob_min", 0.0)),
            "ratio_negadv_max": float(iteration_metrics.get("ratio_negadv_max", 0.0)),
            # The objective actually differentiated, and the KL regulariser's share of it.
            # "policy_loss" above is the PPO surrogate alone, which is why E3-31-28 could run
            # with the KL term at 300x the surrogate and no logged series showing it.
            "policy_loss_total": float(iteration_metrics.get("policy_loss_total", 0.0)),
            "kl_term": float(iteration_metrics.get("kl_term", 0.0)),
        }
        # Only once enough games have finished for the tracker to report; logging a
        # placeholder 0.0 before then would draw a line that looks like a collapse.
        for _ck in ("critic_auc", "critic_auc_turn3", "critic_brier_skill",
                    "critic_base_rate", "critic_samples"):
            if _ck in iteration_metrics:
                step_metrics[_ck] = float(iteration_metrics[_ck])
        # Every opponent-pool metric, by prefix rather than by name. This was a fixed list of
        # three, so the per-opponent win rates added for PFSP were computed each iteration and
        # silently dropped here -- caught by a smoke run, not by any test, because stats() was
        # correct and only the forwarding was not. A prefix cannot go stale the same way.
        for _ok, _ov in iteration_metrics.items():
            # P46: the critic prior's metrics (prior_gain_*, prior_shift_*) by prefix too, for the same reason.
            # P48b: the restart pool's (restart/...) by prefix as well.
            if (_ok.startswith("opp_") or _ok.startswith("prior_") or _ok.startswith("restart/")
                    or _ok.startswith("afterstate") or _ok.startswith("setup_random")
                    or _ok.startswith("region/") or _ok.startswith("takes/")
                    or _ok.startswith("side_rewards/") or _ok.startswith("rule/") or _ok.startswith("tpair/")
                    or _ok.startswith("explore_")) \
                    and isinstance(_ov, (int, float)):
                step_metrics[_ok] = float(_ov)
        # Per-seat learning signal, by name pattern for the same reason: the buffer computed
        # adv_mean/std/n per seat on every iteration and this list dropped all six, so the
        # question every collapse raises -- is the losing seat still getting a signal? -- could
        # not be answered from any run's log.
        for _sk in ("adv_mean_us", "adv_mean_ussr", "adv_std_us", "adv_std_ussr",
                    "adv_n_us", "adv_n_ussr", "entropy_us", "entropy_ussr",
                    # P64 --temperature-pairs: the entropy each seat's moves were drawn at, and the update's (2026-12-07)
                    "entropy_tempered_us", "entropy_tempered_ussr", "entropy_tempered",
                    # P64 3c --policy-temp1-only: the update's share of rows in the policy terms, their clip fraction
                    "policy_rows_frac", "clip_frac_policy",
                    # with an opponent: the learner's rows in each seat (2026-11-26)
                    "clip_frac_us", "clip_frac_ussr", "kl_div_us", "kl_div_ussr",
                    # --adv-filter-quantile > 0: each seat's share of learner rows kept, and their mean |A| (2026-11-30)
                    "adv_filter_kept_frac_us", "adv_filter_kept_frac_ussr",
                    "adv_filter_kept_absadv_us", "adv_filter_kept_absadv_ussr",
                    "explained_variance_us", "explained_variance_ussr",
                    # each seat's learner rows alone, before and after normalisation (2026-11-26, R175)
                    *(f"adv_learner_{_q}_{_t}" for _q in ("mean", "std", "n", "mean_norm", "std_norm")
                      for _t in ("us", "ussr")),
                    "wolf_sp_ussr", "wolf_w_us", "wolf_w_ussr",
                    # P25 3j-3l. approx_kl_* is always present; the rest only with their lever.
                    "approx_kl_us", "approx_kl_ussr", "kl_stop_frac_us", "kl_stop_frac_ussr",
                    "ent_coef_us", "ent_coef_ussr", "entropy_setup", "setup_ent_coef",
                    "setup_mc_n", "setup_mc_ready", "setup_mc_pending", "setup_mc_result_mean",
                    "setup_mc_adv_mean", "setup_mc_adv_std", "setup_mc_clip_frac", "setup_mc_ratio_dev",
                    "setup_script_games_frac", "setup_script_lp_mean", "play_mode_event_frac", "setup_mc_adv_centre_us", "setup_mc_adv_centre_ussr",
                    # P29 bet 2's auxiliary targets
                    "aux_n", "aux_ready", "aux_pending", "aux_own_loss", "aux_own_acc", "aux_vp_loss",
                    "card_aux_n", "card_aux_ready", "card_aux_labelled", "card_aux_loss", "card_aux_r2", "card_aux_label_s",
                    # P31: the floor, the seeded games and the opponent-legality head
                    "floor_eps", "floor_row_frac", "floor_draw_frac", "seed_games_frac",
                    "forced_openings_moves", "seed_forced_subs", "seed_forced_chernobyl", "seed_forced_cmc_combo",
                    "opp_legal_n", "opp_legal_ready", "opp_legal_pending", "opp_legal_loss",
                    "opp_legal_acc", "opp_legal_copy_acc", "opp_legal_changed_frac",
                    # P59: the opponent heads (J2 / J3)
                    "opp_card_choices", "opp_card_targets", "opp_card_loss", "opp_card_acc", "opp_card_rows",
                    "opp_hand_loss", "opp_hand_prior_loss", "opp_hand_rows",
                    "mode_cf_n", "mode_cf_options", "mode_cf_spread", "mode_cf_taken_beaten_frac",
                    "mode_cf_plies", "mode_cf_seconds", "mode_cf_loss",
                    "tc_queue", "tc_priced", "tc_nested_found", "tc_nested_priced", "tc_narrow",
                    "tc_gain_mean", "tc_clear_frac", "tc_weight_mean", "tc_ready", "tc_seconds", "tc_loss",
                    "tc_wait_seconds", "tc_pricing_seconds",
                    "force_applicable_wargames", "force_forced_wargames", "force_applicable_arms_race",
                    "force_forced_arms_race", "force_applicable_one_small_step", "force_forced_one_small_step",
                    "force_applicable_wargames_branch", "force_forced_wargames_branch",
                    "adv_norm_divisor", "adv_norm_floor_bound", "adv_std_ema",
                    # the policy logits' level, and the z-loss that bounds it
                    "logit_lse_mean", "logit_lse_absmax", "z_loss",
                    # P28 step 2: the learning rate this iteration ran at
                    "lr"):
            if _sk in iteration_metrics:
                step_metrics[_sk] = float(iteration_metrics[_sk])
        # Auxiliary losses only where the term that produces them is switched on. Logged
        # unconditionally they are a flat zero line for the whole run -- five of them on an
        # ordinary v2 run -- which reads as "trained and converged" rather than "not present".
        for _aux in active_aux_losses:
            step_metrics[_aux] = float(iteration_metrics.get(_aux, 0.0))

        if trainer.has_opponent and episode_stats["episodes_completed"] == 0.0:
            # No self-play game finished (every game of a --opponent-frac 1.0 run): the self-play endgame figures are
            # placeholders, which read as a 0% win rate. Only the counts are kept.
            _held = episode_dependent_in(episode_stats)
            step_metrics.update({k: v for k, v in episode_stats.items() if k not in _held})
        else:
            step_metrics.update(episode_stats)
        step_metrics.update(vs_opp_stats)
        # P38: the policy heads' weight norms over a fresh head's of the same shape, every iteration -- P37a's
        # plasticity signature (20-50x at the A13+R48 plateau), as a trajectory instead of a probe.
        for _hn, _hv in policy_head_norms(model).items():
            if fresh_head_norms.get(_hn, 0.0) > 0.0:
                step_metrics[f"head_norm_over_fresh_{_hn}"] = _hv / fresh_head_norms[_hn]
        if hold is not None:
            step_metrics["held_lr"] = _cur_lr * _held_mult
            _turns = hold.turns(int(trainer.total_env_steps))
            if _turns is not None:
                _span = _turns.pop("span_steps")
                step_metrics["held_turn_span_steps"] = _span
                for _hl, _hv in _turns.items():
                    _hs, _hn = split_side(_hl)
                    step_metrics[f"held_turn_{_hs}_{_hn}"] = _hv
                print(f"[hold norms] turn over the last {_span / 1e6:.1f}M steps, rate {_cur_lr * _held_mult:.3g}: "
                      + ", ".join(f"{n} {v:.2f}" for n, v in _turns.items()) + " degrees", flush=True)
        if "entropy_fixed_probe" in iteration_metrics:
            step_metrics["entropy_fixed_probe"] = float(iteration_metrics["entropy_fixed_probe"])
        _as = trainer.active_search
        if _as is not None:
            step_metrics["active_search_joined"] = float(_as.joined)
            step_metrics["active_search_rows"] = float(_as.rows_rollout)
        if trainer.searched_opp is not None:
            # P40 Arm S: the root's calls and batches, its departures from the snapshot's greedy move, the
            # held rows, and the learner's results against it (the run's, per seat).
            for _sk, _sv in iteration_metrics.items():
                if _sk.startswith("searched_opp_"):
                    step_metrics[_sk] = float(_sv)

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(step_metrics) + "\n")
        if _as is not None:
            _rec = _as.poll(int(trainer.total_env_steps))
            if _rec is not None:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"iteration": it, "elapsed_seconds": int(time.time() - t_start),
                                        **gate_metrics(_rec)}) + "\n")
            if _as.gate_due(int(trainer.total_env_steps)):
                _as.start_check(int(trainer.total_env_steps), model, Path(out_dir))

        # Indexed by environment steps, not iteration. Runs are budgeted and compared by
        # --train-steps, and iteration count depends on --num-envs and rollout length, so two
        # otherwise comparable runs would sit on different x-axes.
        # The end-turn distribution, not just its mean: one mean end turn is either most games
        # ending near it or a mixture of early blowups and full-length games, and only the
        # second is what the human corpus looks like.
        _finished = iteration_metrics.get("completed_episodes", [])
        if _finished:
            tb.log_histogram("endgame/turn_distribution",
                             [float(e["turn"]) for e in _finished if "turn" in e],
                             total_env_steps)
            tb.log_histogram("endgame/ply_distribution",
                             [float(e["ply"]) for e in _finished if "ply" in e],
                             total_env_steps)

        tb.log_metrics(
            step_metrics,
            step=total_env_steps,
            skip_keys=(episode_dependent_in(episode_stats)
                       if episode_stats["episodes_completed"] == 0.0 else None),
        )
        prev_steps, prev_elapsed = total_env_steps, elapsed

        if it % 10 == 0:
            tb.flush()

        if it % 10 == 0:
            print(
                f"[{_progress_label(elapsed, total_env_steps)}] It {it:4d} | Steps: {total_env_steps:,} ({step_metrics['steps_per_sec']:,} st/s) | "
                f"Loss: {step_metrics['loss']:.3f} | KL: {step_metrics['kl_div']:.4f} | Ent: {step_metrics['entropy']:.3f} | Clip: {step_metrics['clip_frac']*100:.1f}% | "
                f"EV: {step_metrics['explained_variance']:+.3f} | Turn: {step_metrics.get('mean_turn', 0.0):.1f} "
                f"| Ply: {step_metrics.get('mean_ply', 0.0):.0f}/154"
                + (f" | vs opp: win {step_metrics['vs_opp_win_rate_ema']:.3f} (smoothed)"
                   if "vs_opp_win_rate_ema" in step_metrics else ""),
                flush=True,
            )

        # Snapshot Evaluation
        due = total_env_steps >= next_snap_steps
        # The snapshot evaluation: at every snapshot, or under --snapshot-eval-every-steps at the first snapshot at or
        # past each multiple of it.
        eval_due = due and (snap_eval_every is None or total_env_steps >= next_snap_eval_steps)
        snap_path = ""
        t_eval0 = time.time()
        if due:
            t_eval0 = time.time()
            snap_path = os.path.join(
                out_dir,
                # The exact step count, not millions: an interval below 1M would round every
                # snapshot to the same name and they would overwrite each other in silence.
                # Sort these numerically, not lexicographically.
                f"snapshot_{total_env_steps}steps.pt")
            torch.save(rated.state_dict(), snap_path)

        # Hand the policy to the opponent pool on the pool's own schedule, if it is growing from
        # the run's own history -- from the snapshot file when one was just written, otherwise
        # from a pool_<steps>steps.pt written here. A *copy* is loaded from the file rather than
        # the live model: adding the model under training would give the learner an opponent
        # whose weights move with it, which is ordinary self-play wearing a costume.
        if (opponent_self_pool and trainer.opponent_pool is not None
                and total_env_steps >= next_pool_steps):
            next_pool_steps += pool_every
            member_path = snap_path if due else os.path.join(
                out_dir, f"pool_{total_env_steps}steps.pt")
            try:
                if not due:
                    torch.save(rated.state_dict(), member_path)
                # deepcopy for the architecture, then overwrite with the snapshot's
                # weights. There is no model factory that reconstructs an arbitrary
                # configuration from metadata, and guessing one would be a way to build a
                # subtly different opponent.
                _opp = _copy.deepcopy(model)
                _opp.load_state_dict(torch.load(member_path, map_location=dev,
                                                weights_only=True))
                trainer.opponent_pool.add(_opp.to(dev), total_env_steps,
                                          merged=bool(merged_influence),
                                          path=os.path.abspath(member_path),
                                          macro=bool(macro_influence))
            except Exception as _e:
                # A pool that fails to grow is a degraded experiment, not a dead one --
                # say so loudly and keep training rather than losing the run.
                print(f"[opponent pool] FAILED to add snapshot at {total_env_steps}: {_e}",
                      flush=True)

        if league_dirs and total_env_steps >= next_league_scan:
            next_league_scan = total_env_steps + pool_every
            _league_scan()

        if due:
            # Beside the snapshot, not inside it: snapshot_*.pt stays a bare state dict because
            # load_agent, the tournament runner and every eval module read it as one.
            save_resume_state(resume_path, model, trainer, it, total_env_steps, elapsed,
                              seed=seed, ema=ema, seeds=_launch_seeds)
            # A step-tagged copy, so this point stays branchable after the next snapshot
            # overwrites resume_state.pt. Gated on its own interval rather than written at
            # every snapshot: a resume file is 48 MB against a snapshot's 13 MB, so at a 5M
            # snapshot interval writing one each time is 1.5 GB per 160M-step run and the
            # resume files become 80% of the directory. Branch points are wanted every tens of
            # millions of steps; snapshots are wanted far more often than that, because they
            # are what tournaments and probes read.
            if resume_every_snapshot and tagged_resume_due(tag_from, total_env_steps, resume_every_steps):
                save_resume_state(
                    os.path.join(out_dir, RESUME_AT_STEPS.format(steps=total_env_steps)),
                    model, trainer, it, total_env_steps, elapsed, seed=seed, ema=ema, seeds=_launch_seeds)
                tag_from = total_env_steps
            decisive: Dict[str, float] = {}
            if eval_due:
                decisive = evaluate_and_log_snapshot(
                    model=rated,
                    merged_influence=merged_influence,
                    macro_influence=macro_influence,
                    forced_opening=forced_opening,
                    opponents=opponents,
                    elapsed_seconds=int(elapsed),
                    out_dir=out_dir,
                    report_path=report_path,
                    games_per_side=eval_games_per_side,
                    device=dev,
                    add_to_opponents_after=True,
                    arch=arch,
                    num_baselines=num_baselines,
                    max_snapshot_opponents=max_snapshot_opponents,
                )
                if snap_eval_every is not None:
                    next_snap_eval_steps = ((total_env_steps // snap_eval_every) + 1) * snap_eval_every
            pool_metrics = _refresh_start_pool(f"@{int(elapsed)}s")
            if pool_metrics:
                decisive = {**(decisive or {}), **pool_metrics}
            if decisive:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"iteration": it, "elapsed_seconds": int(elapsed), **decisive}) + "\n")
                if tb is not None:
                    tb.log_metrics(decisive, total_env_steps)
            next_snap_steps += snap_every_steps
            overhead_seconds += time.time() - t_eval0

    if trainer.active_search is not None and trainer.active_search.pending is not None:
        _p = trainer.active_search.pending.proc
        if _p is not None:
            _p.wait()
        _rec = trainer.active_search.poll(int(trainer.total_env_steps))
        if _rec is not None:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"iteration": it, "elapsed_seconds": int(time.time() - t_start),
                                    **gate_metrics(_rec)}) + "\n")

    # Final Snapshot
    final_snap_path = os.path.join(out_dir, "snapshot_final.pt")
    torch.save(rated.state_dict(), final_snap_path)
    # And the resume state, which is otherwise only written at snapshot boundaries -- so a run
    # that ends between them leaves a resume point up to one interval behind its own final
    # weights, and picking it back up would silently repeat those steps.
    save_resume_state(resume_path, model, trainer, it, trainer.total_env_steps,
                      time.time() - t_start - overhead_seconds, seed=seed, ema=ema, seeds=_launch_seeds)
    evaluate_and_log_snapshot(
        model=rated,
        merged_influence=merged_influence,
        macro_influence=macro_influence,
        forced_opening=forced_opening,
        opponents=opponents,
        elapsed_seconds=int(time.time() - t_start),
        out_dir=out_dir,
        report_path=report_path,
        games_per_side=eval_games_per_side,
        device=dev,
        add_to_opponents_after=False,
        arch=arch,
        num_baselines=num_baselines,
        max_snapshot_opponents=max_snapshot_opponents,
    )

    tb.flush()
    tb.close()

    print(f"\n=== Training Complete. Final Checkpoint: {final_snap_path} ===", flush=True)

    # Post-training massive tournament
    if post_tournament:
        run_post_training_tournament(
            checkpoint_dir=out_dir,
            additional_models=post_tournament_models or ["random", "heuristic"],
            games_per_side=post_tournament_games,
            device=dev,
        )
