# An action-value advantage estimator against the trainer's own (2026-12-17)

**Conclusion.** The estimator of *GAE Falls Short in Imperfect-Information Self-Play Reinforcement Learning*
removes no variance here: in its exact form its variance is 0.994 of the trainer's (95% interval 0.969 to
1.019). Our afterstate node already holds the part of the idea that matters -- the value of the move actually
taken, exact over the dice. What moves the variance is the trace: at lambda 0.8 the trainer's own estimator has
0.18 of the variance it has at 0.96 and half the error against a Monte-Carlo advantage, at nearly twice the
bias. Whether that trade helps training is a question for an arm, not for this measurement.

The owner's go (2026-12-17) after the literature check
([`../reports/self_play_methods_2026_update.md`](../reports/self_play_methods_2026_update.md)). Measured by the
running session on the CPU; no trainer change.

## The two estimators differ by one term

Under `--afterstate-advantage` the trainer's advantage at a side's own decision is

    A_t = (U_t - V_t) + [(r + V_{t+1}) - U_post_t] + lambda * A_{t+1}

where U_t is the afterstate critic's average over the move's dice -- Q(s_t, a_t) in the decider's own
information -- and U_post the value once the dice have rolled. The paper's estimator, written the same way,
carries `A_{t+1} - (Q_{t+1} - V_{t+1})` instead of `A_{t+1}`: it subtracts each later own move's advantage,
which has mean zero under the policy. Ours also takes the dice's luck out at each step, which the paper's does
not. No new critic is needed to compute it.

## Setup

R226's 39,920-40,000M SWA at temperature 1 with R219's rollout options (afterstate advantage with roll faces,
per-player GAE at 0.96, the pre-deal capture), through the real trainer's rollout code. 2,000 (state, move)
pairs, 40 for each turn and kind of decision (card, play mode, coup or realignment target, influence point,
event choice), from 1,996 games; 8 sampled continuations from each, played to the game's end with the first
move forced. A copy of the advantage chain equals the trainer's bit for bit on every row; the variants change
only the carried term. Variance is taken within a pair; bias is a pair's mean against its 8-sample Monte-Carlo
advantage, with the sampling noise of 8 removed.

## Results

| estimator | variance, as a share of the trainer's | bias (RMS) | error against Monte Carlo |
|:---|---:|---:|---:|
| the game's result less the value (Monte Carlo) | 15.2 | | |
| **the trainer's, lambda 0.96** | 1 (0.0372) | 0.062 | 0.041 |
| one term subtracted where the row has an action value | 0.950 (0.920-0.983) | 0.099 | 0.045 |
| the same, also at rows without one | 0.877 (0.844-0.908) | 0.110 | 0.045 |
| the paper's exact form (the state's value as the policy's mean of action values; 500 pairs) | 0.994 (0.969-1.019) | 0.057 | |
| the trainer's, lambda 0.8 | 0.179 (0.159-0.201) | 0.113 | 0.019 |
| the trainer's, lambda 0.5 | 0.078 | | 0.021 |
| the trainer's, lambda 0 | 0.055 | | 0.024 |

* **The trainer's estimator already removes 93% of the result's variance.**
* **The exact form wins nothing.** The decision critic and the policy's mean of action values agree closely
  (correlation 0.998, RMS difference 0.040 over 428,000 rows), and the term the paper subtracts is small (RMS
  0.018). The 5 to 12% the cheap variants show comes from subtracting the critic's own inconsistency, which is
  not mean-zero, and they pay for it in bias.
* **By turn, kind of decision and the policy's entropy** the one-term variant stays between 0.92 and 0.98 of the
  trainer's; lambda 0.8 between 0.14 and 0.24.
* **Where the noise comes from** (500 pairs; one source redrawn at a time, the others held; not additive): all
  three redrawn 0.0402; chance alone 0.0313; the mover's own later sampling alone 0.0199; the opponent's
  sampling alone 0.0217.
* **A row's signal against its noise:** the true advantage varies by about 0.025 across rows against noise of
  0.037.

## The trace is the open lever

Only two traces have been trained: 0.98 late on the earlier line read 47.9% ± 0.8 against 0.96 at 20,800M
([`P61_batch_and_lambda.md`](P61_batch_and_lambda.md)), and a shorter reach past the opponent's reply was
stopped before a read. A trace below 0.96 has not been run. The superhuman Stratego agent uses 0.5.

**What it does not show.** An error against an 8-sample Monte-Carlo advantage at one position is not training
strength: a shorter trace swaps variance, which a batch averages away, for the critic's bias, which it does
not. One network, at the plateau.
