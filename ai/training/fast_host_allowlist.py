"""Which trainer configurations may take the rollout's fast host-copy path (ai/training/host_copies.py).

The fast path moves the rollout's per-step host data without host syncs: the runner's page-locked buffers copied
asynchronously, small arrays staged, one read back a step. That is only sound where nothing between one step's
env.step and the next rewrites the runner's buffers, or reads on the host a value the fast path now reads elsewhere.
So it is an ALLOW-LIST (2026-12-11 hardening), not a list of known-bad features:

* `SAFE` -- each rollout feature the loop branches on, with the one value the fast path has been checked at (the base
  recipe's, E9-A48-R219-S45): any other value takes the plain path.
* `REVIEWED` -- every attribute a trainer of the base recipe carries (taken from the real run after a rollout and an
  update). A trainer with any other attribute -- a feature added to NashPGTrainer later -- takes the plain path until
  someone has checked that feature against the rule above and added its name here (and to `SAFE` if the loop
  branches on it). The plain path is the old code, so an unreviewed feature can be slower, never different.

The rows stored are the same on either path, bit for bit (tests/training/test_host_copies.py, which must be run on
the GPU for any change to the rollout or the runner).
"""

from __future__ import annotations

from typing import Any, Dict, FrozenSet, List

#: Rollout features and the value the fast path is checked at (None: absent). Read with getattr, so a name a trainer
#: does not have counts as its safe value.
SAFE: Dict[str, Any] = {
    # objects that step, re-seat, restrict, re-view or search the runner, or read the critic's values on the host
    "opponent_pool": None, "searched_opp": None, "restart_pool": None, "learner_rule": None, "active_search": None,
    "seeder": None, "opening_seeder": None, "event_forcer": None, "mode_cf": None, "turn_credit": None,
    "temp_pairs": None, "explore": None, "_search_pool": None, "_searcher": None, "_opp_targets": None,
    "opponent_temperature": None,
    # switches and rates of the loop's other branches
    "setup_explore_frac": 0.0, "setup_random_frac": 0.0, "setup_script_frac": 0.0, "play_mode_floor": 0.0,
    "same_perspective_bootstrap": False, "setup_mc_credit": False, "critic_prior": False, "gain_learned": False,
    "value_selfplay_only": False, "value_learner_only": False, "explore_cut": False, "aux_targets": False,
    "aux_card_coef": 0.0, "aux_opp_legality": 0.0, "search_value_beta": 0.0, "_record_rngs": False,
    "rollouts_per_update": 1, "merged_influence": False, "macro_influence": False, "action_view": 0,
    # --overlap-rollout (2026-12-14) is NOT a SAFE entry: either value may take the fast path. Every fast-path copy, event
    # and read back is issued on the rollout's own stream (the current one while it collects), the runner and its pinned
    # buffers are touched by the main thread alone, and the update thread never reads them; checked bit for bit against
    # the serial plain path with the update running beside it (tests/training/test_overlap_rollout_gpu.py).
}

#: Every attribute of a base-recipe trainer (E9-A48-R219-S45's flags, after a rollout and an update, 2026-12-11), and
#: --overlap-rollout's two (`overlap_rollout`, `_overlap`: None with the flag off; 2026-12-14).
REVIEWED: FrozenSet[str] = frozenset({
    '_as_kind', '_as_obs', '_as_prior', '_as_prior_stats', '_as_rows', '_as_tgt', '_aux_pending', '_aux_ready',
    '_behaviour_w', '_card_label_seconds', '_card_labelled', '_card_ready', '_cf_adv', '_cf_has', '_cf_stats',
    '_compiled_methods', '_cut_keep', '_cut_rows', '_cut_vp', '_cut_win', '_dones_np', '_fast_host_noted', '_env_pair', '_ep_decisions',
    '_floor_stats', '_gain_stats', '_graphs', '_head_l2_pairs', '_info', '_learner_seat_rows', '_loader',
    '_masks_np', '_obs_np', '_ol_npend', '_overlap', '_ol_pending', '_ol_ready', '_openings_started', '_opp_targets',
    '_pair_table', '_pairs_checked', '_pairs_started', '_pd_gather', '_pd_obs', '_pd_prior', '_pd_tgt', '_pins',
    '_predeal_on', '_predeal_rows', '_prior_base_rows', '_prior_beta_rows', '_prior_rows', '_prior_step_beta',
    '_prior_step_seat', '_prior_step_turn', '_prior_turn_rows', '_readback', '_record_rngs', '_restart_judge',
    '_row_pair', '_row_t1', '_row_temp', '_row_vin', '_rs_game', '_rs_rng', '_script_cursor', '_script_games',
    '_script_open', '_script_rng', '_script_scripts', '_search_pool', '_search_queue', '_searcher', '_seed_started',
    '_selfplay_mask', '_setup_explore_env', '_setup_pending', '_setup_ready', '_setup_rng', '_sg', '_sg_cap',
    '_sg_next', '_sg_obs', '_sg_size', '_sg_tgt', '_shift_stats', '_side_params', '_staged', '_store',
    '_value_rows', 'action_view', 'active_net', 'active_search', 'adv_filter_quantile', 'adv_filter_scope',
    'afterstate', 'afterstate_advantage', 'afterstate_frac', 'afterstate_lambda_opp', 'afterstate_value_coef',
    'aux_card_batch', 'aux_card_buffer', 'aux_card_coef', 'aux_card_min_batch', 'aux_card_sample_frac',
    'aux_card_steps', 'aux_min_batch', 'aux_opp_card', 'aux_opp_hand', 'aux_opp_legality', 'aux_opp_legality_frac',
    'aux_opp_legality_min_batch', 'aux_own_coef', 'aux_sample_frac', 'aux_targets', 'aux_vp_coef', 'batch_size',
    'bf16_fp32_heads', 'buffer', 'buffer_size', 'clip_eps', 'compile_update', 'critic_prior', 'critic_prior_gain',
    'critic_prior_gain_init', 'critic_tracker', 'defcon_coef', 'device', 'ent_coef', 'ent_coef_seat',
    'entropy_ceiling', 'entropy_ceiling_grace_steps', 'entropy_ceiling_lr', 'entropy_ceiling_min_coef',
    'entropy_normalize', 'entropy_probe', 'entropy_probe_interval', 'env', 'env_temps', 'eta', 'event_forcer',
    'explore', 'explore_cut', 'fast_host_copies', 'floor_anneal_from', 'floor_anneal_steps', 'floor_from',
    'floor_rows_kind', 'floor_scope', 'force_event_credit', 'gae_lambda', 'gain_learned', 'gamma', 'head_init',
    'head_l2_init_coef', 'learner_rule', 'logit_gap', 'logit_gap_coef', 'lr', 'macro_influence', 'max_grad_norm',
    'merged_influence', 'mode_cf', 'mode_cf_coef', 'mode_cf_from', 'num_envs', 'num_epochs', 'obs_features',
    'opening_seeder', 'opponent_pool', 'overlap_rollout', 'opponent_temperature', 'optimizer', 'per_player_gae', 'phase_lock_path',
    'play_mode_floor', 'play_mode_temp', 'policy_temp1_only', 'predeal_value_coef', 'priority_alpha',
    'ref_update_freq', 'reference_net', 'restart_pool', 'rollouts_per_update', 'same_perspective_bootstrap',
    'search_ce_coef', 'search_gumbel_k', 'search_rollout_horizon', 'search_saturated_frac', 'search_teacher_policy',
    'search_value_beta', 'searched_games_envs', 'searched_games_workers', 'searched_opp', 'searched_value_batch',
    'searched_value_coef', 'seeder', 'setup_ent_coef', 'setup_entropy_floor', 'setup_entropy_lr',
    'setup_entropy_max_coef', 'setup_explore_frac', 'setup_mc_coef', 'setup_mc_credit', 'setup_mc_min_batch',
    'setup_random_forced', 'setup_random_frac', 'setup_random_games', 'setup_script_frac', 'setup_script_openings',
    'side_independent_update', 'side_only', 'slice_turn_boundaries', 'steps_since_ref_update', 'target_kl',
    'teacher_coef', 'teacher_net', 'teacher_seat', 'temp_pairs', 'temperature_schedule', 'total_env_steps',
    'total_iterations', 'turn_credit', 'update_bf16', 'update_learner_rows_only', 'value_dist_coef',
    'value_learner_only', 'value_selfplay_only', 'vf_coef', 'vp_coef', 'win_bce', 'win_value_loss',
    'wolf_dead_zone', 'wolf_dead_zone_mode', 'wolf_ema_games', 'wolf_power', 'wolf_scope', 'wolf_seat_weight',
    'wolf_sp_ussr', 'z_loss_coef', 'zero_avoid_coef', 'zero_avoid_scope', 'zero_avoid_temp1_only',
    # P67 (2026-12-21): inert without level 1 (False / None). With it, the step's level-1 pass reads the step's
    # observation tensor (the prefetch's device copy on the fast path) and writes only its own tensors -- nothing of the
    # runner's buffers -- and a host sync for the point count (ai/training/two_level.py KeptState.advance).
    'two_level', '_kept', '_row_plays', '_row_age', '_play_obs', '_play_kept', '_two_level_checked',
    # The seat of a frozen level-1 opponent: None without a pool, and `opponent_pool` (SAFE) refuses the path with one.
    '_opp_kept',
    # --level1-groups: read by the update only.
    'level1_groups', '_collect_after',
    # --hold-norms: scales the network's weights after an optimiser step; touches nothing of the rollout's.
    'norm_hold',
    # --resume-attach-level1: a step count set by every resume, read by the learning-rate loop between iterations only.
    'level1_warmup_start',
})


def blockers(trainer: Any) -> List[str]:
    """Why `trainer` may not take the fast path ([] if it may): each `SAFE` feature off its checked value, and any
    attribute not in `REVIEWED`."""
    out: List[str] = []
    for name, safe in SAFE.items():
        v = getattr(trainer, name, safe)
        if not ((v is None) if safe is None else (isinstance(v, (bool, int, float)) and v == safe)):
            out.append(f"{name}={v!r}")
    unknown = sorted(set(vars(trainer)) - REVIEWED)
    if unknown:
        out.append("unreviewed attributes: " + ", ".join(unknown))
    return out
