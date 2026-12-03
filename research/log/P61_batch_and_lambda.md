# P61: the win head's loss, the data per update and the reach of credit (2026-12-01 / 02)

**Conclusion (so far).** At a fixed rate the best data per update is about twice today's: four times (D4) leads
T1 by 3.4 points after 800M of games and is level with it after 1,600M (50.8% ± 0.8), behind twice the data
(48.8% against E5) -- a head start that the smaller number of smaller steps gives back. A cross-entropy on the win
head changes nothing in the head and does not help play (B2: 48.1% ± 0.8 against E5 at 4,000M). A no-training
measurement of the gradient's noise says the update's direction is almost all noise early (two independent
rollouts' Adam-scaled gradients have cosine 0.06) and more so late (0.01), that within the 128-step rollout λ
changes only the noise and not the direction, and that the gradient the run trains on points where full-game
outcomes point, early and late (cosine 0.96 to 1.03 on 16.5M decisions at 20 billion steps). λ 0.98 late (LL) is
50.2% then 47.9% ± 0.8 against its control: the reach of credit is not what holds the level.

Plan: [`../plans/P61_data_per_update_sweep.md`](../plans/P61_data_per_update_sweep.md). Runs and reads by the
running session.

## The benchmark (idle GPU, T1's 2,400M state, ~48M steps each)

| four times the data, built as | steps a second | GPU peak | host memory | per-update KL / clip |
|:---|---:|---:|---:|---:|
| 1,024 games x 2 rollouts (rows on the host) | 75.4k | 10.8 GB | 9.5 GB | 0.00054 / 2.1% |
| 2,048 games x 1 rollout (rows on the device) | 106.2k | 20.1 GB | 6.2 GB | 0.00055 / 2.1% |
| 4,096 games (eight times) | out of memory (22.1 GB) | | | |

* The two forms give the same update, as they should for the same data; rows on the device are 41% faster. The
  sweep's arms use 2,048 games and take the rest as rollouts before the update.
* A 1,024-game trainer alone (B2) runs at 96-102k steps a second; the 67-76k quoted for E5 was beside another
  trainer.

## B2: a cross-entropy on the win head (R207)

E5's form exactly (T1 from 2,400M, 1,024 games, batch 32,768) plus `--win-value-loss bce`, alone, to 4,000M;
control E5. SWAs of the last 80M, greedy, 2,000 deals a side.

| window | against E5 (as US / as USSR) | against T1 | B6's soup: B2 / E5 / T1 |
|:---|---:|---:|---:|
| 3,200M | 51.6% ± 0.8 (45.8 / 55.6) | 51.7% | 38.9% / 35.9% / 37.5% |
| 4,000M | 48.1% ± 0.8 (43.0 / 51.4) | 53.2% (E5's own: 53.2%) | 41.7% / 42.4% / 40.6% |

**The head, both networks on the same 708,787 positions** (E5's play from its 4,000M state, 1,806 games, paired
bootstrap over games), E5 -> B2 at 4,000M:

| | US | USSR |
|:---|---:|---:|
| decision rows, all: AUC / log loss (at 3,200M) | 0.8413 -> 0.8416 / 0.4935 -> 0.4924 | |
| decision rows beyond ±0.8: log loss | 0.1370 -> 0.1376 (+0.0006 [-0.0027, +0.0038]) | 0.1368 -> 0.1383 (+0.0014 [-0.0022, +0.0051]) |
| the same: AUC | 0.9817 -> 0.9818 | 0.9816 -> 0.9814 |
| calibration error, ten bins | 0.0118 -> 0.0098 | 0.0141 -> 0.0119 |
| policy entropy beyond ±0.8 | 1.570 -> 1.607 (+0.038 [+0.032, +0.043]) | 1.564 -> 1.636 (+0.071 [+0.065, +0.079]) |
| policy top probability beyond ±0.8 | 0.494 -> 0.480 | 0.498 -> 0.476 |

* **The head is the same head.** Accuracy at the confident end, the claim under test, is unchanged; calibration
  is a little better. Squared error through the tanh had not left the head coarse where it is sure.
* **The policy is a little flatter in decided positions**, the opposite of the hoped effect, and the arm drifts
  from +1.6 to -1.9 against E5.
* **Gate: squared error.** The plan adopted the cross-entropy at 48% or over because it was expected to cost
  nothing; at the bar's edge and falling, with no gain in the head, there is no case for it. `--win-value-loss`
  stays built.

**What it does not show.** One seed, 1,600M from a network trained 2,400M on squared error; a head trained on
the cross-entropy from the first step is not tested.

## D4: four times the data per update (R208)

T1 from its 2,400M state, 2,048 games, batch 65,536, `--ref-update-freq 800000`, squared error, lr 3e-4, alone at
105k steps a second, to 4,000M. SWAs of the last 80M, greedy, 2,000 deals a side.

| window | against T1 (as US / as USSR) | against E5, twice the data | B6's soup: D4 / E5 / T1 |
|:---|---:|---:|---:|
| 3,200M | 53.4% ± 0.8 (50.3 / 54.8) | 52.6% ± 0.8 (48.3 / 55.0) | 39.9% / 35.9% / 37.5% |
| 4,000M | 50.8% ± 0.8 (50.0 / 50.3) | 48.8% ± 0.8 (46.0 / 50.4) | 40.7% / 42.4% / 40.6% |

Leg means over 3,200-4,000M, T1 / E5 / D4: per-update KL 0.0009-0.0010 / 0.0008 / 0.0006; clip fraction 4.2% /
3.3% / 2.6%; entropy 1.129 / 1.106 / 1.078; explained variance 0.855 / 0.861 / 0.866; KL to the reference 0.0031 /
0.0026 / 0.0022; DEFCON-1 endings 20.5% / 19.5% / 19.4%.

* **A head start, not a gain:** ahead of both after 800M of games, level with T1 and behind E5 after 1,600M. D4
  takes a quarter of T1's updates and each moves the policy about 0.6 as far, so per game the policy travels
  about a sixth as far as T1's: the cleaner update pays at once and the shorter road costs afterwards -- what a
  cut of the rate does. E5 kept its lead through 5,600M on half the updates at 0.8 of the step.
* D8 and D16 at this rate are not run. The open question is the step with the batch (D4's form at twice the
  rate), not more data at this rate.

## D4's form at twice the rate (R210)

D4 exactly with `--lr 6e-4`, alone, to 4,000M: the test of whether D4's fading lead was a step too small for its
batch. Its per-update KL came back to T1's (0.0008-0.0010 against D4's 0.0004-0.0006); the KL stop never fired.

| window | against D4 (as US / as USSR) | against E5 | against T1 | B6's soup: R210 / D4 / E5 / T1 |
|:---|---:|---:|---:|---:|
| 3,200M | 44.7% ± 0.8 (40.6 / 46.8) | 47.3% | 48.8% | 37.1% / 39.9% / 35.9% / 37.5% |
| 4,000M | 48.5% ± 0.8 (46.9 / 48.6) | 46.7% | 48.9% | 39.9% / 40.7% / 42.4% / 40.6% |

* **Raising the rate with the batch does not help.** It loses 5 points at once (the mirror of the gain a smaller
  step gives), recovers most of them, and ends behind D4, E5 and T1. D4's shortfall against E5 is not its step.
* **So at 2,400-4,000M the best point found is twice the data per update at lr 3e-4 (E5).** The prediction
  written beforehand was 46-50 against D4.

## The noise of the update and λ, measured without training

The running session, 85 minutes of CPU: T1 at 2,400M and 3,980M and R185 at 20,000M, 32 consecutive rollouts
each under the frozen networks, the PPO gradient of each rollout alone, per side; advantages by the trainer's own
`compute_gae` with only λ changed (0.96 reproduces the trainer's).

| | T1, 2,400M | T1, 3,980M | R185, 20,000M |
|:---|---:|---:|---:|
| batch at which noise equals signal, in T1's optimiser steps (16,384 rows), US / USSR: trunk, plain metric | 25.5 / 23.8 | 25.2 / 30.4 | 179 / 147 |
| heads and trunk, plain metric | 2.0 / 2.6 | 2.5 / 2.7 | 13.6 / 19.7 |
| heads and trunk, Adam's metric | 64 / 63 | 103 / 79 | 805 / 3,014 (not pinned) |
| cosine of the mean gradients of k rollouts and k others (Adam's metric, US), k = 1, 2, 4, 8, 16 | 0.06 / 0.11 / 0.20 / 0.33 / 0.50 | | 0.01 / 0.01 / 0.02 / 0.04 / 0.08 |

* **Early, the direction of an update is almost all noise**, and the cosine rises about 1.7 times with each
  doubling of the data up to sixteen rollouts; late, the signal is about seven times smaller against the same
  noise.
* **λ changes the noise, not the direction, inside the rollout:** cos(G_λ, G_1.0) = 1.000 ± 0.003 at T1; the
  advantage's standard deviation runs from 0.13 at λ 0.90 to 0.34 at 1.0, and 0.96 to 0.98 raises the batch at
  which noise equals signal by 1.45 to 1.7. The λ that maximises the predicted alignment is 0.90, the bottom of
  the grid, at every batch up to sixteen times.
* **Its blind spot:** every λ here bootstraps from the critic at the end of the 128-step rollout, so this says
  nothing about credit beyond that window or a bias the critic hides from itself; a gradient from full-game
  returns on the same data is being added.

**Against full-game returns** (the same stored rollouts stitched per game slot, about nine games each; every
decision whose game ends inside the data gets its real outcome minus the critic's value, no bootstrap; 1.83M
decisions a state, 1.31M of them more than 128 steps from their game's end). Only the plain metric over heads
and trunk is stable enough to read. Cosine of the training gradient (λ 0.96) with the full-game gradient:

| | all decisions | more than 128 steps from the end | reliability of the full-game gradient |
|:---|---:|---:|---:|
| T1, 2,400M: US / USSR | 1.06 ± 0.04 / 1.02 ± 0.07 | 1.08 ± 0.05 / 1.09 ± 0.29 | 0.92 / 0.88 |
| T1, 3,980M: US / USSR | 1.01 ± 0.04 / 1.04 ± 0.06 | 1.01 ± 0.07 / 1.18 ± 0.22 | 0.90 / 0.88 |
| R185, 20,000M, 32 rollouts: US / USSR | 1.23 ± 0.50 / 0.58 ± 0.17 | (1.87, no error) / 0.44 ± 0.26 | 0.55 / 0.48 (far: 0.41) |
| **R185, 20,000M, 252 rollouts** (16.5M decisions, 36,124 games ended): US / USSR | **1.020 ± 0.016 / 0.974 ± 0.038** | **1.028 ± 0.026 / 0.958 ± 0.068** | 0.77 / 0.61 (far: 0.70 / 0.47) |

* **Early the critic hides nothing from the 128-step estimator:** the gradient the run trains on points where
  the real outcomes point, also for the decisions the window never connects to an outcome. A longer reach has
  nothing to give there.
* **Late as well, on eight times the data:** the first read's 0.58 for the USSR was noise. On 252 rollouts the
  cosine is 0.97 ± 0.04 on all decisions and 0.96 ± 0.07 far from the end (US 1.02 ± 0.02 and 1.03 ± 0.03). At
  20 billion steps, as early, the 128-step λ 0.96 gradient points where full-game outcomes point: the critic
  hides no bias that a longer reach or a longer window would remove. (The full-game gradient's own reliability
  stayed at 0.6 for the USSR; the cosine's error is what answers the question.)
* The batch at which noise equals signal, λ 0.96 / 1.0 / full game, in T1's optimiser steps: 2.2 / 5.8 / 41 (US)
  and 2.7 / 8.5 / 110 (USSR) at 2,400M; 13 / 50 / 252 and 22 / 62 / 188 at R185.

## LL: λ 0.98 late (R209)

L5's form exactly (R185 from 19,200M, 1,024 games, batch 32,768) plus `--gae-lambda 0.98`, alone, to 20,800M.
SWAs of the last 80M, greedy, 2,000 deals a side.

| LL's window | against L5, same window (as US / as USSR) | against R185 at 20,000M |
|:---|---:|---:|
| 20,000M | 50.2% ± 0.8 (49.2 / 49.5) | 50.8% ± 0.8 |
| 20,800M | 47.9% ± 0.8 (46.4 / 48.2) | 49.6% ± 0.8 |

At 20,800M against the references: J1's best 67.6%, B6's soup 62.3%, R181's best 55.5% -- R185's own level.

* **A longer reach inside the 128-step rollout does not lift the level; if anything it costs a little** (2.1
  points under L5, 2.6 standard errors). The prediction written beforehand was 48-51.

## The window, predicted before its arm (W)

R185's stored rollouts re-cut into 512-step windows (four stitched rollouts, bootstrapped at the window's end,
seven windows), λ 0.96, plain metric over heads and trunk:

| | US | USSR |
|:---|---:|---:|
| cosine of the 512-step gradient with the 128-step one | 1.00 ± 0.00 | 0.99 ± 0.01 |
| the same on rows under 32 steps from a 128-step rollout's end | 1.04 ± 0.04 | 0.96 ± 0.09 |
| cosine with the full-game gradient: 512-step / 128-step | 1.26 ± 0.83 / 1.25 ± 0.82 | 0.67 ± 0.22 / 0.58 ± 0.23 |
| batch at which noise equals signal, 128 / 512 / full game (T1's optimiser steps) | 12 / 14 / 234 | 23 / 30 / 218 |

* The longer window changes the policy gradient only on rows near a 128-step end, in the same direction and at
  about three times the noise there; whatever separates the trained gradient from full-game credit is not the
  cut. **Predicted: W against L5 at 20,800M 46-51%.** What a frozen state cannot show is how the critic develops
  on the longer window's targets; that is what the arm is for.

**W itself (R213):** L5's form with `--num-envs 256 --buffer-size 512`, alone at about 70k steps a second, to
20,800M. SWAs of the last 80M, greedy, 2,000 deals a side.

| W's window | against L5, same window (as US / as USSR) | against R185 at 20,000M |
|:---|---:|---:|
| 20,000M | 50.7% ± 0.8 (49.2 / 51.1) | 50.2% ± 0.8 |
| 20,800M | 50.2% ± 0.8 (48.4 / 51.0) | 51.4% ± 0.8 |

At 20,800M against the references: J1's best 69.7%, B6's soup 61.3%, R181's best 55.7%. Leg means beside L5's:
per-update KL 0.0003 both; clip fraction 1.12% against 1.10%; entropy 0.813 against 0.787; DEFCON-1 endings
12.7% against 12.4%.

* **The rollout's length does not move the late level either**, as predicted (46-51).
* **The head, both networks on the same 700,548 rows** (L5's play from its 20,800M state, 1,702 games, paired
  bootstrap over games; both heads at AUC about 0.869 and Brier about 0.147): W minus L5 on decision rows is
  +0.0005 AUC and -0.0004 Brier for the US and +0.0004 / -0.0001 for the USSR. The one place it is distinguishable
  from zero is where the longer window replaces cut targets, 32 to 128 steps from the game's end (+0.0013 AUC
  [+0.0006, +0.0021] for the US, +0.0010 [+0.0002, +0.0018] for the USSR); nothing further than 128 steps from
  the end, and no gain in calibration. The cut costs the critic about a thousandth of AUC.

**Predictions written before the reads** (2026-12-02): D4's form at lr 6e-4 against D4 46-50 (the running
session notes this one rests on a wrong premise and is weakly founded); DL against D4 47-50 at both reads; LL against L5 48-51;
D8 against D4 48-52; D16 against D8 45-50. Against arms already read: E5 and D4 level-to-ahead early fits the
trunk and Adam scales; L5 level fits. It does not by itself say that D4's lead shrinks: it measures how clean a
step is, not how far a run travels on fewer steps.
