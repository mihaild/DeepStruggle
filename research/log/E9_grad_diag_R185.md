# R185 per-term gradient diagnostic (no training step)

Owner request 2026-11-29 (planning session), to test the claim in the audit's "Exp 1.0" / T-2 (`data/research/gemini_findings/training_plans.md`). The audit compared loss **values**; this measures **gradients**.

**Setup.** Run: `E9-A39-R169-S45@1600M+R170@10420M+R180@12700M+A40-R181@13540M+R185`, state `resume_20000014336steps.pt` (20,000M). `check_engine_fresh.sh` reported the engine fresh (b22d6f8e…). The trainer was built by `ai.training.train.main` with the run's `launch_flags.py` flags plus `--resume`. Two changes: `--compile-update off` (eager; the same maths) and a tmp `--output-dir`. `NashPGTrainer.train_iteration` was patched to do the following:

1. Collect 12 warm-up rollouts and throw them away. The policy does not change during them. They are needed because a resume restarts all 512 envs at the start of a game: the first rollout finished only 4 games and contained only openings.
2. Collect **one** rollout with the trainer's own `collect_rollouts`. It had 138 finished games, about the same as the 137 a typical training iteration logs.
3. Run train_step's loss construction (side_mean per side, pre-deal and afterstate chunks) over **16 minibatches (4 epochs x 4 batches of 16,384)**. Each term gets its own `autograd.grad`. **There is no `optimizer.step`.**

Because the run uses `--ladder-side-nets`, each side's network gets gradient only from its own rows. Parameter groups per side:
- trunk + input projections: 0.93M parameters
- policy heads (policy_head, pe_trunk, pe_country, branch, play_mode): 0.37M
- value heads (val_win, val_vp, defcon_risk): 0.19M

Every figure is a mean ± sd over the 16 minibatches. Epochs 2–4 reuse the same rows, so the 16 are not independent. Script: `tmp/graddiag/grad_diag.py`. Raw data: `tmp/graddiag/grad_diag_R185.json`.

**pi_ref.** At this state `steps_since_ref_update = 0` and pi_ref is bit-identical to pi. The KL gradient is therefore exactly zero (measured at 1e-9). The figures for the gradient just before a refresh use a *synthetic* pi_ref: theta minus c times a direction, with c chosen so that KL(pi‖pi_ref) = 0.0028 on the rollout, which is the pre-refresh value estimated in §5. Two directions were tried:
- (a) Adam's own momentum step m̂/(√v̂+ε) x lr: c = 23.9 steps
- (b) the first minibatch's total gradient preconditioned by v̂: c = 4.5 steps

## 1. Gradient L2 norm of each term alone (term includes its coefficient)

| term (coef) | loss value | US trunk | US policy | US value | USSR trunk | USSR policy | USSR value |
|:--|--:|--:|--:|--:|--:|--:|--:|
| PPO surrogate | 7e-7 * | 9.4e-2 ±1.1e-2 | 1.74e-1 ±4e-2 | – | 9.8e-2 ±0.9e-2 | 1.18e-1 ±2e-2 | – |
| entropy (x0.01) | -0.0161 | 3.0e-3 ±5e-5 | 2.23e-2 ±5e-4 | – | 3.0e-3 ±7e-5 | 1.21e-2 ±2e-4 | – |
| zero-avoid (x0.003) | +0.0177 | 3.6e-3 ±4e-5 | 2.29e-2 ±3e-4 | – | 3.7e-3 ±5e-5 | 1.39e-2 ±2e-4 | – |
| KL (x0.1), this state | 0 | ~1e-9 | ~5e-9 | – | ~2e-9 | ~3e-9 | – |
| KL (x0.1), pre-refresh (a) | 0.00057 | 5.1e-3 | 1.69e-2 | – | 6.0e-3 | 1.12e-2 | – |
| KL (x0.1), pre-refresh (b) | 0.00056 | 6.4e-3 | 1.26e-2 | – | 4.8e-3 | 0.69e-2 | – |
| main value (x0.5) | 0.0437 | 9.2e-3 ±1e-3 | – | 7.6e-3 | 8.0e-3 ±1e-3 | – | 7.0e-3 |
| pre-deal value (x0.5) | 0.0724 | 1.83e-2 ±4e-3 | – | 2.1e-2 | 2.81e-2 ±1e-2 | – | 1.8e-2 |
| afterstate value (x0.5) | 0.0519 | 8.6e-3 ±1e-3 | – | 6.8e-3 | 1.02e-2 ±2e-3 | – | 9.2e-3 |

\* At ratio 1 with per-side-normalised advantages the surrogate's value is about 0 by construction. The logged -0.0049 is its value after steps have moved the ratio. Its gradient is still the largest of all the terms, so comparing loss values says nothing about which term drives the update.

**Signal vs noise, from the mean gradient over epoch 1's 4 disjoint minibatches (the whole rollout).**
- PPO on the US policy heads falls from 0.174 per minibatch to 0.118. Separating the parts gives a coherent component of about 0.09 (policy heads) and 0.024 (trunk) for US, and about 0 (policy heads) and 0.012 (trunk) for USSR.
- The regularisers have almost no noise: sd/mean ≈ 2%, and the whole-rollout norm equals the per-minibatch norm.

**Clipping.** Total gradient norm per side network: US 0.186, USSR 0.159. Policy terms alone: 0.18 and 0.15. Value terms alone: 0.037 and 0.045. All are far below max_grad_norm 1.0, so clipping never acts.

## 2. Cosine with the PPO gradient, and the summed policy gradient

| | US policy heads | US trunk | USSR policy heads | USSR trunk |
|:--|--:|--:|--:|--:|
| cos(entropy, PPO) | -0.53 ±0.23 | -0.13 ±0.10 | -0.20 ±0.22 | -0.00 ±0.08 |
| cos(zero-avoid, PPO) | -0.52 ±0.22 | -0.15 ±0.08 | -0.19 ±0.20 | +0.01 ±0.07 |
| cos(KL pre-refresh (a), PPO) | +0.46 ±0.23 | -0.03 ±0.11 | +0.12 ±0.26 | +0.10 ±0.08 |
| cos(KL pre-refresh (b), PPO) | +0.17 ±0.17 | -0.19 ±0.15 | -0.03 ±0.19 | -0.13 ±0.12 |
| norm PPO alone | 0.174 | 0.0944 | 0.118 | 0.0982 |
| norm PPO+ent+ZA (KL = 0, this state) | 0.155 | 0.0937 | 0.116 | 0.0985 |
| norm PPO+ent+ZA+KL (a) | 0.160 | 0.0937 | 0.117 | 0.0993 |
| norm ent+ZA+KL (a), regularisers only | 0.030 | 0.0080 | 0.023 | 0.0093 |

Value terms on the trunk are about orthogonal to the policy terms. cos(policy terms, value terms) is -0.03 for US and +0.005 for USSR. cos(value / pre-deal / afterstate, PPO) lies in -0.04 to +0.03.

## 3. Rows binned by |v_win| (each side's own rows)

**Rows and policy shape per bin**

| bin | share US / USSR | entropy US / USSR | top-p US / USSR |
|:--|--:|--:|--:|
| <0.5 | 0.55 / 0.57 | 0.69 / 0.64 | 0.75 / 0.77 |
| 0.5–0.8 | 0.25 / 0.24 | 0.75 / 0.73 | 0.74 / 0.75 |
| >0.8 | 0.20 / 0.19 | **1.30 / 1.26** | **0.58 / 0.59** |

**Gradient norm per bin, policy heads (US / USSR)**

The first two columns are the bin's contribution to the term, normalised by all of the side's rows. The ratio column is the same quantity divided by the bin's row share (a per-row figure), entropy over PPO.

| bin | PPO | entropy | entropy/PPO per row | cos(entropy, PPO) |
|:--|--:|--:|--:|--:|
| <0.5 | 0.123 / 0.091 | 0.0092 / 0.0047 | 7.5% / 5.2% | -0.41 / -0.21 |
| 0.5–0.8 | 0.079 / 0.068 | 0.0060 / 0.0034 | 7.7% / 5.0% | -0.45 / +0.11 |
| >0.8 | 0.056 / 0.040 | 0.0096 / 0.0047 | **17% / 12%** | -0.28 / -0.29 |

Trunk, entropy over PPO per row: 1.8% / 1.8% in <0.5, against 4.9% / 6.1% in >0.8.

## 4. Row kinds and per-row trunk gradient

The rollout held these rows:
- 65,536 decision rows (US 33,028, USSR 32,508)
- 2,095 pre-deal rows (1,049 / 1,046)
- 17,838 afterstate rows (9,358 / 8,480). By kind: 12,583 after-decision, 5,255 after-roll, 0 before-roll (not trained under `--afterstate-advantage`).

Each minibatch carries 1/4 of the pre-deal and afterstate rows.

**Per-row trunk gradient** (24 random rows per kind per side on each of epoch 1's 4 minibatches, n = 96 per cell). A row's own contribution at its loss weight, US / USSR:

| row kind (term) | rows per minibatch per side | loss weight per row | trunk ‖g‖ per row, mean | median | vs decision value row |
|:--|--:|--:|--:|--:|--:|
| decision (value) | 8,260 / 8,130 | 6.1e-5 | 1.8e-5 / 1.9e-5 | 1.0e-5 / 0.9e-5 | 1x |
| decision (PPO) | same | 1.2e-4 (by \|A\|) | 2.5e-4 / 3.8e-4 | 0.6e-4 / 1.0e-4 | 14x / 21x |
| decision (PPO+ent+value) | same | – | 2.6e-4 / 3.9e-4 | 0.7e-4 / 1.1e-4 | – |
| pre-deal (value) | 262 / 262 | **1.9e-3 (31.5x)** | 6.9e-4 / 5.7e-4 | 4.2e-4 / 3.9e-4 | **38x / 31x** (median 41x / 44x) |
| afterstate (value) | 2,340 / 2,120 | 2.1e-4 / 2.4e-4 (3.5–3.9x) | 7.3e-5 / 7.7e-5 | 3.4e-5 / 4.7e-5 | 4.0x / 4.2x |

## 5. pi_ref refresh cadence and KL before a refresh

- **Gradient steps between refreshes.** One iteration is 512 envs x 128 steps = 65,536 env steps. `ref_update_freq` is 200,000, so the refresh comes after 4 iterations (262,144 ≥ 200,000; 3 iterations = 196,608 is not enough). Each iteration runs 4 epochs x 4 minibatches = 16 optimiser steps per side network. That is **64 steps per side network between refreshes**, about 3,800 refreshes per 1B steps.
- **KL source.** KL(pi‖pi_ref) comes from **the run's `training_metrics.jsonl`**, not a fresh measurement: measuring it fresh would need optimiser steps, and at this state KL = 0. The figures are kl_div by position in the 4-iteration cycle, over iterations 300,201–306,161 (n ≈ 1,490 each). Each value is the mean over that iteration's 16 minibatches.

| iteration in cycle | 1 | 2 | 3 | 4 |
|:--|--:|--:|--:|--:|
| mean kl_div | 0.000335 | 0.00108 | 0.00184 | 0.00248 |

KL grows linearly with steps, about 4.5e-5 per step, which is what a random walk gives: ‖Δθ‖² ∝ t, not coherent drift. Extrapolated to step 64, KL just before a refresh is **≈ 0.0028**. The approximate KL from the rollout policy stays at 0.00036 in every phase.

## Reading

1. Measured by gradient, PPO dominates. Each regulariser's gradient is about 10% of PPO's on the policy heads and 3–6% on the trunk. Together they are 0.17x / 0.19x PPO on the policy heads and 0.08x / 0.09x on the trunk (US / USSR). The audit's "regularisers ~7x PPO" compares loss values, and the PPO surrogate's value is about 0 by construction. The KL term has 1/30 of the entropy term's value, yet at its peak its gradient is about the same size.
2. But the regularisers have almost no noise, while PPO's minibatch gradient is mostly noise. The US policy heads' coherent PPO part is about 0.09, and the USSR's about 0. The regularisers point against PPO (cos -0.5 US, -0.2 USSR on the policy heads), so over many steps they are comparable to PPO's signal, and more so in decided states. There, entropy is twice as high (1.3 against 0.65), top-p is 0.58, and the entropy gradient per row is 12–17% of PPO's, against 5–8% elsewhere. This fits the audit's "flattens decided states" in direction, not its size.
3. The pi_ref anchor is weak by cadence, not by coefficient. It is refreshed every 64 steps. KL peaks at about 0.0028. Its gradient reaches about one regulariser's size at the peak, two-thirds of that averaged over the cycle, and it is 0 right after each refresh.
4. T-2 is confirmed at the row level, and its overall effect is small. A pre-deal row gets 31.5x a decision value row's loss weight and 31–44x its trunk gradient. The pre-deal term as a whole is the largest value-side trunk gradient (2–3x the main value loss) and the noisiest (sd 25–35%). Value-side gradients are about 0.2–0.3x the policy terms per side and nearly orthogonal to them on the trunk (|cos| < 0.05).
5. The gradient never reaches the clip (≤ 0.19 against max_grad_norm 1.0). So no term crowds another out through clipping; any crowding happens in Adam's per-parameter normalisation, which this table does not measure.
