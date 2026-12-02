# An outside audit of the training recipe, checked (2026-11-29 / 30)

**Conclusion.** The audit's facts about the recipe hold; its headline inference does not. Per minibatch the three
policy regularisers together are 0.17-0.19 of the PPO gradient on the policy heads, not 7 times it. But they are
steady where the PPO gradient is mostly noise, and they point against it, so over many steps they rival the part
of it that repeats: the plateau policy sits where the regularisers hold it. Also confirmed: the win head has never
been trained with a cross-entropy; a pre-deal row carries 31-38 times a decision row's gradient on the trunk; the
reference policy is refreshed every 64 optimiser steps.

**The source.** `data/research/gemini_findings/training_plans.md` (untracked, 2026-11-29): a read-only audit of
R185's recipe with a proposed roadmap. Checked against R185's `metadata.json` and `training_metrics.jsonl`
(19,870-20,065M), the code on `experimental-main`, and a no-training gradient measurement by the running session (full report: [`E9_grad_diag_R185.md`](E9_grad_diag_R185.md))
(R185's 20,000M resume state, the trainer built from its own flags, one rollout of 138 games, 16 minibatches,
each term's gradient taken alone, no step).

## The claims

| claim | verdict | evidence |
|:---|:---|:---|
| `pi_ref` is refreshed every 4 iterations, so the KL anchor does little | true | `ref_update_freq` 200,000 against 65,536 steps an iteration: 64 optimiser steps a cycle; KL 0.0003 -> 0.0025 over a cycle; the term's gradient just before a refresh is about a tenth of PPO's on the heads |
| the entropy bonus (0.01) is still on beside the zero-avoiding term (0.003) | true | `metadata.json`; [`../plans/P41_jaxcalibur_ingredients.md`](../plans/P41_jaxcalibur_ingredients.md) recommended dropping it and this line never did |
| the regularisers outweigh the PPO gradient about 7 times | false as stated | loss values, not gradients (the surrogate's value is ~0 at ratio 1); measured below |
| sampled training play is far weaker than greedy | true | greedy beats sampled 81.2% (R181); 11.9% of sampled self-play games end at DEFCON 1 and 2.0% on a held scoring card |
| that explains the blind spots people use | not supported | R187 (entropy 0.54) restores human-chosen breaks as rarely as R185 (26.9% against 27.8%, [`E9_battleground_repair.md`](E9_battleground_repair.md)) |
| head norms have grown 16x and 40x | true | 16.6x and 40.6x in the metrics |
| the growth shrinks the step uncontrollably, and head normalisation was a missed gain | false | the per-update KL stayed flat while norms doubled, and the head-norm arm led at 3,200M and was level or behind later ([`P44_checks_2026-11-12.md`](P44_checks_2026-11-12.md)) |
| the extra critics are over-weighted per row | true | each is averaged over its own rows at full weight (`nash_pg.py`); measured below |
| a 128-step rollout forces heavy bootstrapping | largely true (corrected 2026-12-02; first marked misleading) | λ sets the furthest reach (25-50 decisions) but the rollout's end cuts on average 36% of a target's weight and replaces it with the critic's value there; the last decisions of a rollout are trained on the critic alone ([`../plans/P61_data_per_update_sweep.md`](../plans/P61_data_per_update_sweep.md), *The window*) |
| the league branch broke J1's plateau | misleading | that gain was later judged confounded with removing old pool members |
| a categorical win value was never tested | true | `--categorical-value` puts a cross-entropy on the VP head only (`_value_loss_sides`); the win head has always been tanh with squared error |
| the advantage filter is untested since E3 | true | `adv_filter_quantile` 0 on every E8 / E9 run |
| the sphere-trunk runs under `--mup` trained one layer four times slower | true | the 2026-11-22 audit's M-1 |
| the token transformer was dropped under confounders | mostly true | 195 tokens, shared weights, a step twice J1's, a reward switch at 930M; but a lower-rate branch was run later, and its lead was gone by 800M (level head to head) |
| the RL-trained trunk holds card-and-board interactions no better than an untrained one | true | 0.66 against 0.665, attention 0.90 ([`../findings/training/trunk_depth_and_state.md`](../findings/training/trunk_depth_and_state.md)), the gap largest on battleground counts |

Its statistics for R185 (policy loss -0.00489, KL 0.00143, clip fraction 1.46%, 139.6 games an iteration) match
the metrics file. Its later-step numbers for J1 against J1' were not checked.

## The gradients (the running session's measurement)

L2 norm of each term's gradient taken alone, US / USSR:

| term (with its weight) | trunk | policy heads | value heads |
|:---|---:|---:|---:|
| PPO surrogate | 0.094 / 0.098 | 0.174 / 0.118 | |
| entropy bonus x 0.01 | 0.0030 / 0.0030 | 0.022 / 0.012 | |
| zero-avoiding term x 0.003 | 0.0036 / 0.0037 | 0.023 / 0.014 | |
| KL to `pi_ref` x 0.1, just before a refresh | 0.005-0.006 | 0.007-0.017 | |
| value loss x 0.5 | 0.009 / 0.008 | | 0.008 / 0.007 |
| pre-deal value loss x 0.5 | 0.018 / 0.028 | | 0.021 / 0.018 |
| afterstate value loss x 0.5 | 0.009 / 0.010 | | 0.007 / 0.009 |

* The whole update is 0.19 / 0.16 against a clip of 1.0: gradient clipping never acts.
* **The regularisers against PPO:** 0.17 / 0.19 of it on the heads, about 0.09 on the trunk, a minibatch. Their
  cosine with the PPO gradient on the heads is -0.53 (US) and -0.20 (USSR) for the entropy bonus and the same for
  the zero-avoiding term: they pull against it.
* **PPO is mostly noise, the regularisers are not:** over the whole rollout the PPO gradient on the US heads is
  0.118 against 0.174 a minibatch, its repeating part about 0.09 (US) and about 0 (USSR), while the regularisers
  vary by 2% between minibatches. Summed over many steps they are of the size of PPO's signal.
* **Decided positions:** with |v_win| over 0.8 (20% of rows) the policy's entropy is 1.28 and its top probability
  0.58, against 0.67 and 0.76 under 0.5; the entropy bonus's gradient is 12-17% of PPO's there against 5-8%.
  P41's direction, smaller than claimed.
* **Rows:** 65,536 decisions, 17,838 afterstates, 2,095 pre-deal. A pre-deal row carries 31.5 times a decision
  row's weight in the value loss and 31-38 times its gradient on the trunk; an afterstate row about 4 times. The
  2,095 pre-deal rows put two to three times as much gradient on the trunk as the main value loss.

Not measured: how the terms share Adam's per-parameter scaling.

**Reading.** At a plateau the repeating part of the PPO gradient and the regularisers must roughly cancel, and
that is what the table shows: the policy is held where it is by the two terms that keep it flat. That makes the
entropy bonus the first thing to remove, and the pre-deal weighting the cheapest thing to correct.
