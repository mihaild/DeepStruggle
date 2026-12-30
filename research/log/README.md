# Experiment log — index

`research/log/` is the record of what was tried and what came out: one file per programme (one
question over several arms), named `PN_…` where a plan proposed it. Every measurement lands here
first and other documents link to it ([`../method/bookkeeping.md`](../method/bookkeeping.md)).
Results are not rewritten to match later belief: a correction is added next to the claim it
corrects, and withdrawn claims stay. Obsolete procedure (retired flags, layouts, stale status) is
trimmed; the earlier text is in git history. What is believed now is in
[`../findings/`](../findings/README.md); how to measure is in [`../method/`](../method/README.md).

An entry states the question, the setup, the result with its sample size and error, the verdict
and its caveats. Each file opens with a short **Conclusion**.

## Pre-E3: the first agents and the observation (the original `experiments.md` §1–§27)

Section numbers from the retired `experiments.md` (and `metrics.md`) are kept so old references
still resolve.

| file | § | what it records |
|:---|:---|:---|
| [`early_training_signal.md`](early_training_signal.md) | §1–§3 | blunder window kept; mid-game start sampling harmful (−115 Elo) |
| [`agent_deficiencies_and_decisiveness.md`](agent_deficiencies_and_decisiveness.md) | §4–§6 | forced-win floor, K=40 length-scaled reward adopted, the USSR imbalance, the dominance suite |
| [`engine_reanchor_and_human_control.md`](engine_reanchor_and_human_control.md) | §7–§8 | E1 re-anchor; E2: the human corpus clears the engine of a USSR bias |
| [`P7_human_bc_warmup.md`](P7_human_bc_warmup.md) | §9 | BC warmup on the human corpus, its washout, what the corpus carries |
| [`P7_human_injection_and_its_cost.md`](P7_human_injection_and_its_cost.md) | §10–§11, §20–§22 | human-data injection, and the ablation showing it cost 157–236 Elo |
| [`P7_replayer_conversion.md`](P7_replayer_conversion.md) | §8.6–§8.7, §9.6–§9.10 | converting the human logs: score reconciliation, hand reconstruction |
| [`critic_positional_value.md`](critic_positional_value.md) | §12–§14 | the critic prices control, not the road to it; the turn-2 event cards |
| [`critic_vs_policy_160M.md`](critic_vs_policy_160M.md) | §15–§18 | policy or critic, by card; the 160M run ties the previous best |
| [`observation_layout.md`](observation_layout.md) | §19, §23–§24 | dead history slice; v2.1 neutral; v2.2 +91.7 Elo (all retired since) |
| [`corrected_engine_arms_H_I.md`](corrected_engine_arms_H_I.md) | §25–§27 | arms H/H2 on v2.3; the KL penalty is worth 169 Elo; 240M → 480M |
| [`P9_architecture.md`](../archive/E3_ladder/log/P9_architecture.md) | — | archived (E3): identity embeddings → self-transform → per-entity heads → no map graph |

## Instruments and noise

| file | what it records |
|:---|:---|
| [`measurement_bugs.md`](measurement_bugs.md) | every instrument that reported confident nonsense, and what stops each recurring |
| [`variance_and_noise.md`](variance_and_noise.md) | tournament noise (~1.5 points), within-run oscillation, seed spread (~15 Elo) |
| [`seed_variance_and_pooling.md`](seed_variance_and_pooling.md) | the seed spread that withdrew the first pooling result; the US decay 80M → 160M |
| [`held_scoring_losses.md`](held_scoring_losses.md) | the zero-avoiding term doubles held-scoring losses in training games (J1 4-6% vs R95 2-3%) through sampling noise at the forced card choice; risk by scoring cards held and by the VP the card would cost |
| [`j5_attention.md`](j5_attention.md) | what J5's transformer attends to at 260M and 830M: regional layer 1, West Germany the layer-2 hub, by 830M the scoring cards (Europe Scoring above all) the deep layers' backbone |
| [`read_reliability_and_faster_reads.md`](read_reliability_and_faster_reads.md) | how much an early read predicts (ranks far-apart arms, not close ones: 3 of 9 pairs within 4 points at 800M reversed), J1/J5's non-transitive triangle, and a read protocol: matched-step head-to-head, own-past pace, margin-gated rules |

## E3

The P15 programme's logs are archived in [`../archive/E3_ladder/log/`](../archive/E3_ladder/README.md):
frozen anchors and the 24-model round robin (X0), a frozen exploiter (X1), a slow anchor (X2),
offline and online search distillation (X4a, X4b: **+165.6 Elo**), the X4b collapse traced to
opponent-pool starvation (24.0% → 90.0%), rollout temperature, KL domination, two-seat capacity,
per-seat control ratings, setup placement and temperature self-play.

| file | what it records |
|:---|:---|
| [`europe_control_and_held_scoring.md`](europe_control_and_held_scoring.md) | E3-15/17: an uncontested West Germany, and the critic collapsing to the base rate |
| [`search_cost_and_coverage.md`](search_cost_and_coverage.md) | what search costs per decision and how much coverage buys; re-measured on E4 and E5 |
| [`training_throughput_cpu.md`](training_throughput_cpu.md) | 39k → 70k steps/s on 1/8 of the CPU; two CUDA-graph hangs fixed |

## E4: the architecture ladder and training dynamics

| file | what it records |
|:---|:---|
| [`E4_architecture_ab_result.md`](E4_architecture_ab_result.md) | P19: the late-E3 architecture bundle is worth ~450 Elo at matched budget |
| [`P17_adapter_validation.md`](P17_adapter_validation.md) | P17: the same checkpoints score the same on both engines |
| [`P17_corpus_restoration.md`](P17_corpus_restoration.md) | P17: restoring the human corpus after the resolution merge |
| [`P17_ctx_stack_census.md`](P17_ctx_stack_census.md) | what `ctx_stack` holds, derived and censused |
| [`P21_M0_flat_mlp.md`](P21_M0_flat_mlp.md) | rung M0: a flat MLP beats the E4 default at 46% of its GPU time |
| [`P21_M1_grouped.md`](P21_M1_grouped.md) | rung M1: grouped input projections, +102 Elo, adopted |
| [`P21_M2_lookup.md`](P21_M2_lookup.md) | rung M2: the per-entity lookup, +362 Elo, reaches the anchor |
| [`P21_M2d_country_head_collapse.md`](P21_M2d_country_head_collapse.md) | the country head is the whole mechanism; the card head buys nothing |
| [`P21_M2abc_head_inputs.md`](P21_M2abc_head_inputs.md) | M2a/b/c: every input group of the country head pulls weight |
| [`P21_M2d_160M_slope.md`](P21_M2d_160M_slope.md) | M2d 80M → 160M: +159.8 Elo within seed; what a collapse costs |
| [`P21_M2d_240M.md`](P21_M2d_240M.md) | M2d to 240M: +31.9 Elo, still gaining slowly |
| [`P21_M2d_setup_west_germany.md`](P21_M2d_setup_west_germany.md) | the US setup flips West Germany on and off, following the critic |
| [`P21_identity_rungs.md`](P21_identity_rungs.md) | M2.5 / M2.5b / M2.5c: the identity vector is rejected |
| [`P22_width_probe_and_card_lookup.md`](P22_width_probe_and_card_lookup.md) | wider entity projections and the card lookup: neither beats M2d |
| [`P21_full_field.md`](P21_full_field.md) | every rung in one 41-model field |
| [`P21_ladder_status.md`](P21_ladder_status.md) | the ladder's standing state at 2026-09-21 |
| [`P23_E4_1_ab.md`](P23_E4_1_ab.md) | the E4.1 merged-influence view A/B from scratch |
| [`E4_collapse_attribution.md`](E4_collapse_attribution.md) | which randomness stream carries the M2d collapse: no single one |
| [`E4_collapse_is_recoverable.md`](E4_collapse_is_recoverable.md) | the census measured entry, not collapse: five of seven recovered |
| [`E4_collapse_census_per_seat.md`](E4_collapse_census_per_seat.md) | collapse census of the late-dynamics and E4.1 runs, read per seat |
| [`E4_round_robin_240M.md`](E4_round_robin_240M.md) | does the collapse show against a fixed reference? |
| [`E4_dynamics_ref_lambda.md`](E4_dynamics_ref_lambda.md) | a slower π_ref (−168) and λ 0.99 (−242) from scratch: both rejected |
| [`E4_late_dynamics.md`](E4_late_dynamics.md) | dynamics changes applied only after 160M |
| [`E4_clean_replicates.md`](E4_clean_replicates.md) | clean M2d replicates to 240M |
| [`E4_long_runs.md`](E4_long_runs.md) | M2d to 800M: TF32 drift of the logit level; centred per-entity heads adopted |
| [`E4_pool_starvation_recurrence.md`](E4_pool_starvation_recurrence.md) | E4-01-01 collapsed without an opponent pool: a launch error |
| [`E4_search_distillation.md`](E4_search_distillation.md) | online search distillation beats plain M2d on both seeds tried |
| [`E4_decision_stream_census.md`](E4_decision_stream_census.md) | how cards are played; merging the op mode would save 11% of decisions |
| [`E4_goal_probes.md`](E4_goal_probes.md) | the goal's acceptance probes on E4's best checkpoints |
| [`P25_pool_resume_bug.md`](P25_pool_resume_bug.md) | the opponent pool drained on every resume (fixed in `4eb58df`) |
| [`P25_stress_bench.md`](P25_stress_bench.md) | anti-collapse levers on the λ 0.99 recipe |
| [`P26_quick_screen.md`](P26_quick_screen.md) | what each throughput candidate is worth |
| [`P4_setup_arms.md`](P4_setup_arms.md) | setup credit (arm A) and a human setup anchor (arm B) |

## E5: setup credit and the league

| file | what it records |
|:---|:---|
| [`E5_01_engine_bump.md`](E5_01_engine_bump.md) | does the E4 → E5 rules change move training? |
| [`E5_06_rollout_temperature.md`](E5_06_rollout_temperature.md) | rollout temperature at the policy, from the plateau |
| [`E5_11_setup_lock_and_critic_views.md`](E5_11_setup_lock_and_critic_views.md) | a locked US opening that costs 5 points; the critic read from the wrong side |
| [`E5_11_selfplay_review.md`](E5_11_selfplay_review.md) | three self-play mistakes checked by playouts |
| [`E5_12_setup_credit_at_flat_temperature.md`](E5_12_setup_credit_at_flat_temperature.md) | per-side setup credit: no gain, and it locks the setup |
| [`E5_13_setup_entropy_floor.md`](E5_13_setup_entropy_floor.md) | a setup entropy floor keeps the opening moving, to worse places |
| [`E5_15_human_opening_resume.md`](E5_15_human_opening_resume.md) | the human opening on a trained model helps the US seat |
| [`E5_16_setup_mc_credit.md`](E5_16_setup_mc_credit.md) | setup credited by the game result repairs the US opening |
| [`E5_17_league_from_scratch.md`](E5_17_league_from_scratch.md) | the P24 league from scratch: level with E5-11 |
| [`E5_21_setup_credit_plus_league.md`](E5_21_setup_credit_plus_league.md) | game-result setup credit plus the league: the best E5 arm |
| [`P24_stage1_exploiter_collapse.md`](P24_stage1_exploiter_collapse.md) | the main exploiter collapses, and why |
| [`P27_ops_block_stage1.md`](P27_ops_block_stage1.md) | how the models spend an influence ops play |

## E6: strength recipes (SWA, soups, the shallow trunk)

| file | what it records |
|:---|:---|
| [`E6_01_finetune_check.md`](E6_01_finetune_check.md) | does a model that knows the corrected deck beat one that does not? |
| [`E6_04_league_seed44.md`](E6_04_league_seed44.md) | E5-21's recipe on E6, seed 44: it replicates |
| [`E6_04_43_seed43_replicate.md`](E6_04_43_seed43_replicate.md) | the adopted E6-04 recipe replicates on seed 43 |
| [`P28_step0_panel_and_E6_04_verdict.md`](P28_step0_panel_and_E6_04_verdict.md) | the E6 panel; E6-04-44 adopted |
| [`P28_step1_swa_and_search.md`](P28_step1_swa_and_search.md) | SWA beats every snapshot; search headroom shrinks |
| [`P28_step2a_lr_schedule.md`](P28_step2a_lr_schedule.md) | a stepped learning rate does not cut the spread |
| [`P28_step2b_ema_weights.md`](P28_step2b_ema_weights.md) | EMA weights beat raw snapshots; the window must be wide |
| [`E6_comprehensive_2026-09-29.md`](E6_comprehensive_2026-09-29.md) | every E6 arm on its snapshots and its 80M SWA |
| [`model_soups_2026-09-30.md`](model_soups_2026-09-30.md) | soups from a shared start: +45 over the best SWA |
| [`P29_bet1_wider_m2d.md`](P29_bet1_wider_m2d.md) | a 3.5× larger trunk is not better |
| [`P29_bet2_ownership_probes.md`](P29_bet2_ownership_probes.md) | the ownership target has not reached the trunk |
| [`P29_bet3_merged_view.md`](P29_bet3_merged_view.md) | the merged-influence view plays ~235 Elo weaker |
| [`P30_shallow_trunk.md`](P30_shallow_trunk.md) | M2d's residual blocks add nothing: the shallow net is stronger |
| [`P30_stage_A_trunk_probes.md`](P30_stage_A_trunk_probes.md) | the trunk drops much of the present; the critic is not short of it |
| [`P30_card_country_interaction.md`](P30_card_country_interaction.md) | card ↔ country interaction is learned, at about the right size |
| [`P30_card_board_targets.md`](P30_card_board_targets.md) | card × board targets: representable, not learned by RL |

## E7: the shallow line, its plateau, and search

**The line and its soups**

| file | what it records |
|:---|:---|
| [`E7_comprehensive_2026-09-30.md`](E7_comprehensive_2026-09-30.md) | 20 models on E7: the deep soup still leads |
| [`E7_02_44_saturation.md`](E7_02_44_saturation.md) | the shallow recipe to 1,200M: +110 Elo over 560M |
| [`E7_06_44_deep_to_saturation.md`](E7_06_44_deep_to_saturation.md) | the deep trunk saturates at ~560M, ~120 below the shallow one |
| [`E7_shallow_soup.md`](E7_shallow_soup.md) | the shallow soup at 1,200M: +61 over the deep soup |
| [`E7_line_to_2000M.md`](E7_line_to_2000M.md) | the seed-44 line to 4,800M: gains to ~3,700M, then a plateau |
| [`E7_league_from_2800M.md`](E7_league_from_2800M.md) | the P24 league from 2,800M adds nothing over its control |
| [`swa4720-4800_vs_soup1200.md`](swa4720-4800_vs_soup1200.md) | the 4,720–4,800M SWA beats the 1,200M soup 55.5% |
| [`E7_soup_4800M.md`](E7_soup_4800M.md) | a soup of three 4,800M branches: the strongest model at the time |
| [`E7_training_throughput_profile.md`](E7_training_throughput_profile.md) | where an iteration goes; the compile A/B (stays opt-in) |
| [`E7_shallow_setup_lock.md`](E7_shallow_setup_lock.md) | the USSR opening locks at Poland 6; unlocking attempts stopped |

**P30–P32 arms**

| file | what it records |
|:---|:---|
| [`P30_C4_ops_budget.md`](P30_C4_ops_budget.md) | C4: the ops budget in the observation |
| [`P30_C1_tokens.md`](P30_C1_tokens.md) | C1: card and country tokens with attention |
| [`P30_branch_arms_c2_play_mode_temp.md`](P30_branch_arms_c2_play_mode_temp.md) | C2's card-event head; exploration at play-mode decisions |
| [`P30_c2_card_probe_and_branch_soups.md`](P30_c2_card_probe_and_branch_soups.md) | C2's head reaches the trunk; soups of the branch arms |
| [`P30_win_only_and_vp_potential.md`](P30_win_only_and_vp_potential.md) | win-only reward and a small VP potential, from scratch |
| [`P30_oracle_critic_auc.md`](P30_oracle_critic_auc.md) | an oracle critic barely beats the honest one |
| [`P30_search_headroom_e7.md`](P30_search_headroom_e7.md) | what search adds on top of the best soup |
| [`P30_search_training_e7_18.md`](P30_search_training_e7_18.md) | search targets as a branch: strength moves from USSR to US |
| [`P31_branch_arms_B1_B2.md`](P31_branch_arms_B1_B2.md) | the play-mode floor and scenario seeding, from 4,390M |
| [`E7_league_exploiters_by_seat.md`](E7_league_exploiters_by_seat.md) | exploiting the heads plateau: one seat per exploiter |
| [`E7_cuban_missile_crisis_probe.md`](E7_cuban_missile_crisis_probe.md) | the heads soup does not understand Cuban Missile Crisis |
| [`E7_saturated_policy_and_caps.md`](E7_saturated_policy_and_caps.md) | a saturated policy cannot learn; the logit-gap loss (R33/R34) can |
| [`P32_cpu_checks.md`](P32_cpu_checks.md) | the forced-exit trap, Wargames at a lead of 6, Chernobyl off Europe |

**Search, leaks and the rollout root**

| file | what it records |
|:---|:---|
| [`search_performance_profile.md`](search_performance_profile.md) | what takes the time in search; the tree moved to C++ |
| [`E7_gumbel_headroom.md`](E7_gumbel_headroom.md) | a Gumbel root: +60 Elo at 64 evaluations, +10 more at 256 |
| [`E7_search_depth_and_value.md`](E7_search_depth_and_value.md) | search gains from depth; the critic cannot choose; the rollout root (+177) |
| [`E7_gchoice_distill.md`](E7_gchoice_distill.md) | one offline round of Gumbel-choice distillation: slightly weaker |
| [`E7_distill_ladder.md`](E7_distill_ladder.md) | the rollout root's corrections are local; an action-value head ranks them (r 0.80) and still cannot play them |
| [`R32_rollout_cpu_experiments.md`](R32_rollout_cpu_experiments.md) | R32 absorbed Gumbel's gain, not the rollout root's |
| [`E7_blunder_census.md`](E7_blunder_census.md) | engine-proven blunders are rare; the costly ones are late placements |
| [`E7_blunder_bank.md`](E7_blunder_bank.md) | 35 positions where the network's move costs 10+ points |
| [`E7_leak_by_kind_R34.md`](E7_leak_by_kind_R34.md) | where the R34 soup loses, by decision kind: placement 46% |
| [`E7_leak_by_kind_R39.md`](E7_leak_by_kind_R39.md) | R39: the leak halves; placement is 61% of it |
| [`E7_rollout_root_tuning_R39.md`](E7_rollout_root_tuning_R39.md) | the rollout root recovers the placement leak; 32 worlds and z2 (`4:32:4:z2`) |
| [`E7_rollout_race.md`](E7_rollout_race.md) | racing the worlds (16 for every candidate, then the challengers not trailing): 32 worlds' gain at 83% of the playouts; race 16 → 64 plays as 4:64 (+12 Elo over 4:32 on A13+R48) at ~1.5× 4:32's time |
| [`E7_searched_leak_R39.md`](E7_searched_leak_R39.md) | where R39 under the rollout root still loses |
| [`E7_searched_leak_A13_R48.md`](E7_searched_leak_A13_R48.md) | the same census on A13+R48 at 12,000M |
| [`E8_J1_census_and_leak.md`](E8_J1_census_and_leak.md) | J1's searched leak is level with R48's; engine-proven blunders are rare and cheap; its largest estimated rows are the Cuban Missile Crisis hole |
| [`E9_B6_J1_searched_leak_root64.md`](E9_B6_J1_searched_leak_root64.md) | under the 64-world raced root on E9 the B6 soup and J1 leak the same (+43.7 ± 5.1 and +42.0 ± 5.8 a game); card choice, about +20, is the largest kind in both and has not moved since R48 |
| [`P56_afterstate_advantage_probe.md`](P56_afterstate_advantage_probe.md) | one rollout of R169: where a step has an afterstate (30% of decisions) the dice and the opponent's turn are 90% of its variance; a decay there is mostly a shorter reach (0.5 = lambda 0.69) and 6-15% better than one at equal return error; the afterstate critic is as calibrated as the decision's, separates the policy's moves by 0.013 and agrees with its top move in 52%; played by itself (width network, 2026-12-24) the critic's best move scores 9.8% against the policy, and 33.5 / 43.5 / 48.4% when it replaces the greedy move only at a gap of 0.02 / 0.05 / 0.10 |
| [`P50_lambda_clock_and_own_view.md`](P50_lambda_clock_and_own_view.md) | one rollout of the base: lambda per card play is the same estimator as per decision (0.921 a play is 0.98 a decision; a play is 2-6 decisions); per-player GAE matches the default's reach at 0.96, advantages correlated 0.986; a side's value moves 0.075 when its own hidden hand is redealt, and 45% of the default's bootstrap weight sits on the view that cannot see it |
| [`P49_exploiter_cross_table.md`](P49_exploiter_cross_table.md) | four exploiters as the US against five networks: J1's exploit is its reward family's (66-68% against J1' and R98 unseen, 11-12% against the pure win/loss runs); the no-pool run's is its own and costs nothing elsewhere (67.8%, 44-55% against the rest); same-lineage exploiters find none; part of an exploit is the snapshot's |
| [`P44_checks_2026-11-12.md`](P44_checks_2026-11-12.md) | step 0a's league branch against J1's own continuation (54.7% head to head, 64.2 against 60.9% on the old reference); how the pool seated the exploiters (their untrained seat half the time, a new opponent every 128 steps); the head-norm arm 55.3% against the control at 3,200M; J1's step size flat across its plateau and 3-6 times larger in the distil-then-RL runs; the reported human games miss two thirds of the models' late wins; the E9 16B model 37.2% against J1 |
| [`E7_determinization_audit.md`](E7_determinization_audit.md) | determinization leaks nothing; a few deductions unused |
| [`P33_diagnostics.md`](P33_diagnostics.md) | the critic is the channel search keeps, blind where the searched player errs |
| [`P35_belief_vs_people.md`](P35_belief_vs_people.md) | the belief root against people on the site's games: worse than the uniform prior in log loss (−2.7 / −3.3%) where self-play gains +12.4 / +9.1%; it ranks the cards slightly better than random (+3% lift against +8-10%) but is overconfident |
| [`P35_hand_knowledge_ceiling.md`](P35_hand_knowledge_ceiling.md) | what the opponent's hand is worth to R185's search: +62 ± 5 Elo seen, +25 ± 6 guessed from this turn's moves; knowing it is worth as much at human positions, where the guess shows no gain and predicts the hand worse than a random deal |

**Behaviour probes**

| file | what it records |
|:---|:---|
| [`expert_review_E7.md`](expert_review_E7.md) | a strong player's review: board judgment strong, card play leaks |
| [`critic_handover_calibration.md`](critic_handover_calibration.md) | the soup's critic: calibrated overall, blind to DEFCON-1 endings |
| [`decisive_win_misses_e7.md`](decisive_win_misses_e7.md) | half of forced wins missed, costing ~10 Elo |
| [`event_census_soup.md`](event_census_soup.md) | per-card event rates of the shallow soup |
| [`event_census_E7-02-44_E7-08-43.md`](event_census_E7-02-44_E7-08-43.md) | a fifth of the event rates move between seeds |
| [`event_census_E7-21-44.md`](event_census_E7-21-44.md) | longer training and the league each move a fifth |
| [`kal007_south_korea_control.md`](kal007_south_korea_control.md) | South Korea's control moves the KAL-007 headline weakly |
| [`star_wars_event_vs_ops_E7-02-44.md`](star_wars_event_vs_ops_E7-02-44.md) | Star Wars ahead in space: mostly for Ops |
| [`marshall_plan_E7_line.md`](marshall_plan_E7_line.md) | the US stopped headlining Marshall Plan at ~3,300M |
| [`E7_five_year_plan_timing.md`](E7_five_year_plan_timing.md) | early Five Year Plan plays are not a leak |
| [`P36a_issue_bank_candidates.md`](P36a_issue_bank_candidates.md) | P36a: candidate positions for the issues bank, mined from 2,000 greedy self-play games of A13+R48, each with its proposed label source; nothing labelled yet (the owner chooses) |
| [`per_checkpoint/`](per_checkpoint/README.md) | generated behaviour reports, one per rated checkpoint (`tools/scripts/checkpoint_report.py`) |

The subdirectories `E7_blunder_bank/`, `E7_leak_by_kind_*/`, `E7_rollout_root_tuning_R39/`,
`E7_searched_leak_*/`, `E8_J1_census_and_leak/` and `E9_B6_J1_searched_leak_root64/` hold the generated tables
their notes link to.

## E8 / E9: placement order, throughput, the critics and the audit

| file | what it records |
|:---|:---|
| [`placement_order_redundancy.md`](placement_order_redundancy.md) | the problem behind P43: a run of placements reaches one board in many orders, the per-step gradient never picks one and the entropy bonus rewards spreading over them; three remedies |
| [`canonical_order_literature.md`](canonical_order_literature.md) | P43's literature review: how known systems order permutation-invariant multi-part actions |
| [`P51_P52_rollout_halves_and_bf16.md`](P51_P52_rollout_halves_and_bf16.md) | two throughput levers: the rollout in two halves is slower (reverted); the update in bf16 is faster |
| [`P53_compile_bf16.md`](P53_compile_bf16.md) | both extra critics on the fast update (compile + bf16): level with their control, both trail B6 at matched steps |
| [`P54_compile_alone.md`](P54_compile_alone.md) | compile alone costs nothing measurable (adopted for new launches); bf16 is what cost P53's arms |
| [`P55_critic_everywhere.md`](P55_critic_everywhere.md) | both extra critics on the compiled update (R169) are not weaker than compile alone or B6: the baseline since |
| [`audit_2026-11-22_verification.md`](audit_2026-11-22_verification.md) | the 2026-11-22 external audit checked finding by finding (what is true, what touches current runs, the proposed fixes), and the second external pass over the fixes ([`fix_verification.md`](../gemini_findings/fix_verification.md)) |
| [`P65_turn_history.md`](P65_turn_history.md) | P65 step 0, before any engine change: a turn's record holds 36 entries on average and at most 69-77 in 76,000 turns (cap 128); the rule misses a few public facts not derivable from card and board (fixed-target wars' dice, random discards, Missile Envy's automatic card), and seven public-or-private calls await the owner |
| [`../reports/robust_self_play_training_methods.md`](../reports/robust_self_play_training_methods.md) | a literature report (2026-12-11, owner's request): how self-play agents are made robust to play their own self-play never shows them -- every attacked agent fell to a cheap, weak adversary; leagues with standing exploiters are the best-demonstrated remedy; a defence holds only while its adversaries stay in training and does not reach fresh ones; candidate approaches for this project ranked (source notes beside it) |
| [`E9_search_held_scoring_worlds.md`](E9_search_held_scoring_worlds.md) | the search's uniform redeal gives the opponent scoring cards it could not hold: at the mover's last play of a turn 5.0% of worlds are forced held-scoring losses (truly 0.03%), 0.43% of worlds over all decisions; the remedy (deal only rule-consistent hands) not built |
| [`E9_training_throughput_profile.md`](E9_training_throughput_profile.md) | where the base recipe's 1.26 s an iteration goes (update GPU-bound, rollout CPU- and sync-bound with ~17 syncs a step): row-identical changes worth up to ~18-25%, the rollout overlapped with the update (a recipe change) ~55-60%; 16 engine threads is the optimum; training is not bit for bit reproducible (1-ulp roll probabilities) |
| [`E9_twin_game_correlation.md`](E9_twin_game_correlation.md) | twin games sharing the deal and keyed chance, both sides sampling: results correlate at 0.22-0.24 from the start (0.08 with one shared stream), 0.17-0.33 beyond the critic at turns 1 / 4 / 8 -- a twin baseline would remove 3-11% of the variance; not worth building |
| [`E9_action_value_advantage.md`](E9_action_value_advantage.md) | the action-value advantage estimator of a 2026 paper against the trainer's: no variance removed (0.994 of ours in its exact form) -- the afterstate node already holds the value of the move taken; the trace is what moves it (lambda 0.8: 0.18 of the variance, half the error against Monte Carlo, twice the bias), untrained below 0.96 |
| [`E9_decision_count_tax.md`](E9_decision_count_tax.md) | does the zero-avoiding term tax plays with many decisions: yes, 0.11 point of win probability for each own decision under sampled execution, as predicted -- and it flips 3.7% of near-ties beyond the null, costing a greedy player about 1.5 points a game at most; a curiosity, not a leak |
| [`P67_card_play_counts.md`](P67_card_play_counts.md) | a network run once at each card choice would run at 26% of training rows and 22-29% of the search's; what it keeps is out of date at 10.6% of a play's later decisions (64% in headlines, 26-44% where an opponent's Event or a realignment die intervenes, 0% in influence plays); 1.8% of rows cross a rollout boundary |
| [`P67_two_level_first_runs.md`](P67_two_level_first_runs.md) | the two-level network from scratch on our card: 18k steps a second against the wide network's 99k; ahead at equal steps (67.2% at 200M, 57.4% at 400M) and far behind after the same hours (26%); level 1 at a quarter of the rate; at 3,200M the lead is down to 52.9% (61.0% at 2,400M): it stood still while the wide network improved; running on |
| [`P68_rescaled_plateau_calibration.md`](P68_rescaled_plateau_calibration.md) | the base's 30,400M state with its normalised layers scaled back to their 600M norms: the same function, layers turning 3-5 times as fast; a control and a widened arm from it, to see whether a branch can show width's known gain: it cannot (49.6% ± 0.65 against the control at +2,400M; widened without the rescale 50.4% ± 0.63 against the base) |
| [`P69_hold_norms.md`](P69_hold_norms.md) | the wide network continued from 2,400M with its normalised layers held at their norm and the hidden decay of the rate made explicit: level with the plain run at 3,200M and 4,000M (50.4, 49.8%), 52.4% ± 0.45 at 4,800M, outside the rule's band, drift or a benefit not determined; the two sides' weights grew alike |
| [`E9_wide_seed_soup.md`](E9_wide_seed_soup.md) | the wide run branched at 32,000M with only the seed changed (S46, S47) and the average of the three seeds against the run's own 400M average; 51.0 ± 0.3%, worth having by the rule, at its line; registered greedy (1653) and searched (1771, first on the E9 board, 58.0% against R185 under the same search) |
| [`E9_long_weight_averages.md`](E9_long_weight_averages.md) | averages of a finished run's snapshots over 400M to 2,400M steps against its 80M average: about 1 point (7-8 Elo) at a rate of 1e-4, in by 400M, and none visible at 3e-5 |
| [`E9_wide_rate_drop.md`](E9_wide_rate_drop.md) | the width run from 30,400M at half its rate (R231) against its own last 2,400M: the plan and rule, written before launch |
| [`E9_weight_norms_and_effective_step.md`](E9_weight_norms_and_effective_step.md) | weight norms over the snapshots: the two-level run's transformer is steady (norms +4-7% in 600M, about 2 degrees of turn per 10M steps); the plain network's weights grow fivefold in 600M and 16-26 times over the wide run, and the turn per 10M steps falls from 20-40 degrees to half a degree -- an unscheduled decay of the effective step several times the scheduled one |
| [`E9_base_openings.md`](E9_base_openings.md) | the clean base's openings at 20,000M, greedy: the US sets up France before West Germany (3.5 points against 1.3; nothing in West Germany in 38% of games) and the USSR all six in Poland in 57%; where West Germany is left empty the USSR holds it in 29% of games by turn 4, against 2% where the US set up three or more |
| [`E9_do_people_use_history.md`](E9_do_people_use_history.md) | do people use what they remember against the model: nothing in the site games shows it -- no gain with more games against the same player; with a hidden hand valued in context by the critic, neither people nor the model press harder against a weak hand (correlation -0.013 ± 0.007 for both) and the hand is not readable from the turn's plays; coarse tests |
| [`P64_europe_and_late_war.md`](P64_europe_and_late_war.md) | P64's measuring kit, first readings: from 2,000 turn-8 positions the clean base is 50.5% ± 0.5 against R185; on turn-10 card choices the raw network gives up 1.9 points a decision and the 64-world root 0.47, the best line outside what the root reads in 0.8% of positions -- the wider root in the last rounds is dropped; the first temperature-pair arm (R220) fell to 44.7% by flattening, traced by a gradient check to the zero-avoiding term on sharp rows; with the term on temperature-1 rows only (R221) the arm is level with the base at 20,800M (49.5%, K1 50.6%) and the sharp rows' entropy holds; R221 stopped at 22,080M, level greedy and 14 points under the base with both sampling (its sampled play loses by its own DEFCON 2.5 times as often); a sampled headline costs the searched player 3.4 points; all games sharp with no zero-avoiding term (R222) 47.7% then 46.5%; exploring windows with returns cut at the turn (R223) 49.0%, 48.9%, 49.9% -- level, its sampled play at or above the base's; none of the four raises greedy strength in 2,400M; an in-place change of observation slot 7 on main found (half the base's games) and put behind the bit coup_loss_slot |
| [`E9_europe_control_and_the_late_war.md`](E9_europe_control_and_the_late_war.md) | Europe Control, the late war and the setup: against the models it is won by people (48 of 52), late (45 from turn 7, half at final scoring) and from either seat; in the main's own games it is 2.1%, almost never the US's, and a four-battleground hold entering turn 8 becomes Europe Control 9% of the time (USSR) or never (US) against people's 30%; the USSR takes Yugoslavia in 36% of games against people's 72% and gains nothing from it in self-play |
| [`E9_ames_census_and_site_games.md`](E9_ames_census_and_site_games.md) | the searched E9 main ("Ames") against people and in its leak census: fitted rating 1926 ± 30 on Playdek's scale (earlier searched players 1642-1800), 55% against people rated 1800-2000 (earlier 21-45%), leak 24.7 points a game (B6's soup and J1: 42-44); two thirds of what is left is in turns 8-10, losses come at final scoring and Wargames, Europe's scoring card still costs 2.3 VP a game, the habits around battlegrounds unchanged |
| [`P63_clean_base.md`](P63_clean_base.md) | the clean base from scratch (`E9-A48-R219-S45`) at matched steps against the old line: level at 20,000M (50.9% ± 0.8 against R185; 61.7% against B6's soup, 68.5% against J1's best), ahead by 2-3 points on the way and at the old line's final level by about 12,800M; the same curve, about 68 Elo a doubling |
| [`P62_attention_student.md`](P62_attention_student.md) | can attention learn what the search knows: no -- on unseen positions where the rollout root departs from R185, students play the root's move 14.8% (plain), 16.1% (per-card head), 17.7% (token attention), 19.2% (both), all below a random other move (27.7%) and the network's second choice (46.8%), every realised gain negative; the root repeats its own departure 63% of the time |
| [`P61_batch_and_lambda.md`](P61_batch_and_lambda.md) | the data per update, the win head's loss, the reach of credit: at lr 3e-4 four times the data is a head start, not a gain (D4: 53.4% then 50.8% ± 0.8 against T1, 48.8% against twice the data); a cross-entropy on the win head changes nothing (B2: 48.1% against E5); measured without training, an update's direction is almost all noise (cosine 0.06 between rollouts early, 0.01 late) and λ inside the 128-step rollout changes only the noise -- both λ 0.98 arms predicted level |
| [`P60_recipe_branches.md`](P60_recipe_branches.md) | the audit's recipe changes as branches of the main line: **twice the data per update leads where the line climbs** (T1 at 2,400M: 52-53% ± 0.8 on the same games through 5,600M, 56.6% on the same updates) **and does not lift the ceiling** (R185 at 19,200M: 49.1% ± 0.8 after 1,600M); entropy bonus off 51.2%, value-loss rows by share 50.2%, a slow reference 49.6% at the ceiling, the advantage filter 50.1% early -- each acts on the training and none moves the level |
| [`E9_headline_defectors.md`](E9_headline_defectors.md) | the headline and Defectors: unknown to the USSR, R185's policy and its 64-world search both headline them at people's rate (65-66% against 64.5%) and its USSR does not dump US cards; known to the USSR (1.8% of headlines, one game in six), the USSR dumps a US card 27-36%, the searched US drops Defectors to 16%, and the raw US policy cannot change -- its observation does not show that its own card is known |
| [`E9_plasticity_probe.md`](E9_plasticity_probe.md) | can the network at 20 billion steps still learn: R185's weights fit a new supervised target as fast as T1's at 2,400M (0.485 against 0.458 held-out R² after 8,000 steps), ~1% dead units, no loss of rank; the trunk's weights are 13-60x a fresh network's and still growing, which shrinks the relative step -- untested at lr 1e-4 |
| [`E9_training_audit_checked.md`](E9_training_audit_checked.md) | an outside audit of R185's recipe, checked: the regularisers are 0.17-0.19 of the PPO gradient a minibatch (not 7x) but steady and opposed to it, so they rival its repeating part; the win head never had a cross-entropy; a pre-deal row carries 31-38x a decision row's trunk gradient; `pi_ref` is refreshed every 64 optimiser steps; the head-norm and league claims do not hold |
| [`E9_grad_diag_R185.md`](E9_grad_diag_R185.md) | the gradient diagnostic behind the audit check: per-term gradient norms of R185's loss (PPO, entropy, zero-avoid, KL, the three critics) on trunk / policy / value heads, their directions, by |v_win|, per row kind, and the reference refresh cadence |
| [`P59_last_play_memory.md`](P59_last_play_memory.md) | the `last_play` block: a branch of R185 is level (51.0%), the block worth 0.8 points; from scratch (A43 against S2) the network depends on it (zeroing costs 2.4 / 3.2 / 4.4 points at 800 / 1,600 / 2,400M) and is +1.1 ahead (51.1% ± 0.8); on people's positions it answers 1.6-1.8 points and restores 0.9-1.7 points more often than its control, against gaps to people of 6-10 and 12-15 |
| [`P58_training_under_a_rule.md`](P58_training_under_a_rule.md) | exploiters trained with the repair rule imposed (R198 / R199): +3.9 / +3.6 over the main under the same rule, +2.7 / +1.7 over the main playing freely -- a plain exploiter's level; the same score with the rule off, and on people's positions their play is the main's |
| [`P49c_absorption_R193.md`](P49c_absorption_R193.md) | the first absorption run: R185's US with 15% of its games against two USSR Europe Control exploiters -- their Europe Control wins fall from 34% to 19-21% and their scores 11-13 points, level with the control head to head (48.9%), the critic undistorted; a fresh exploiter takes Europe 39% less often from the arm (21.9% of games against 36.0%) while its overall score is unchanged (45.8 against 47.4%); on people's positions the arm's play does not move (contested breaks restored 28.7% against 28.7%, people 49.6%) |
| [`P57_scoring_vp_exploiter.md`](P57_scoring_vp_exploiter.md) | the exploiters paid in scoring VP: the US one (R190) takes 23.7 scoring VP a game against 16.3 and fails the gate (44.7% against the main's own 49.6%); on human positions it uses its cards as people do but restores, answers and reinforces barely more than the main |
| [`E9_site_games_where_lost.md`](E9_site_games_where_lost.md) | 436 clean games people played against the searched models: the model loses the count of battlegrounds (Asia -1.2 to -1.3 in the games it lost, Europe behind even in the games it won) and about 2.9 VP a game on scoring cards (Europe -1.9); a person restores a broken battleground 62% of the time and the model 36%, while a break left alone is taken equally often by both |
| [`E9_play_triage.md`](E9_play_triage.md) | where a network's card play differs from a person's from the same position (25,581 action rounds of the human corpus): it adds to a battleground it already controls a fifth as often, attacks into the opponent's countries 40% more, answers the opponent's last move 40% less, puts 30% less into Europe |
| [`E9_battleground_repair.md`](E9_battleground_repair.md) | does the network take back a battleground whose control was broken: on the positions where a person broke one, the person facing it restored 50% of contested breaks with the next card and the networks 26-28% (R185, R187, R181, B6 alike; 22% against 54% in turns 8-10); in its own games a network restores 45-46%, but it breaks about twice as often as people and less selectively |
| [`E9_europe_control_exploiter.md`](E9_europe_control_exploiter.md) | T1's USSR Europe Control exploiter does win by Europe Control (82% as the USSR, 80% of games by Europe Control; the first read's 0 counted the wrong column), and against every network's US: 62-77% and Europe Control in 45-74% of games against S2, B6, its soup and J1, none of which it ever met |
| [`E9_base_regression.md`](E9_base_regression.md) | the E9 base's weak 950 -> 1,200M stretch hunted down (engine, fixes, resume, compile, GPU, toolchain all ruled out): a temporary dip of the kind both pooled and pure-self-play runs make (a census of R119 and B6 to 12B) |
| [`E9_T1_line_exploiters_zero_avoid.md`](E9_T1_line_exploiters_zero_avoid.md) | T1 -> R180 -> R181 to saturation (65.8% vs J1's best, 57.5% vs B6's soup); T1's Europe Control and West Germany exploits; the overcontrol runaway behind the latter (capped deficit slots); R181's exploiters (generic ones find little, Europe Control still 44%); the zero-avoid term degrading exploiters and, at 0.003 or 0, leaning +1.5 over R181 |
| [`E9_out_of_line_exploiters_R185.md`](E9_out_of_line_exploiters_R185.md) | per-seat exploiters of R185 from J1 and B6 (latest and ~4,000M states): every start climbs 10-14 points, then flattens below R185's own rate in its seat (42-48% vs 48-50%) -- no exploit |
