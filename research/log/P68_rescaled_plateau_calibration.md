# P68 — the rescaled plateau, calibrated on width (from 2026-12-24)

Plan and rule: [`../plans/P68_rejuvenated_plateau_branches.md`](../plans/P68_rejuvenated_plateau_branches.md). The build is
`--resume-rescale-norms-from <snapshot>` (`ai/models/rescale.py`): 16 linear layers a LayerNorm follows, weight and bias, scaled to
their norms in the base's 600M snapshot, in the network, the reference and Adam's moments.

## Checks before the runs

**The function is the same up to the LayerNorms' epsilon.** 2,000 positions of the K1 bank, 17,758 legal options, float64:

| | largest difference | same top move |
|:---|:---|---:|
| epsilon 1e-5 (as trained) | 3.5e-4 on a logit, 6.4e-5 on a probability, 3.8e-5 on the win value | 99.95% |
| epsilon 0 | 5.5e-14 | 100% |

Rescaled and then widened to 512 / 960 gives the same figures.

**The layers turn 3 to 5 times as fast.** Trainer on the CPU from the 30,400M state, 192 optimiser steps, the turn of each scaled
layer over the unscaled state's: 3.5-5.4 after 16 steps, 2.8-4.8 after 176, where the scaling alone would give 3.8-5.7. The widened
network's copied units agree with it (2.8-5.1 after 176). Layers left alone turn 0.56-0.93 as fast. Gradient norms before clipping rise
from a median of 0.11 to 0.30, at most 0.58, so the clip at 1.0 never acted.

**GPU smokes (8M steps each, medians)**

| | KL | clip fraction | value loss | explained variance | entropy | US win rate |
|:---|---:|---:|---:|---:|---:|---:|
| base, its last 45M | 0.0014 | 1.4% | 0.0851 | 0.878 | 0.866 | 48.8% |
| rescaled | 0.0035 | 4.8% | 0.0854 | 0.870 | 0.902 | 49.7% |
| rescaled and widened | 0.0033 | 4.6% | 0.0849 | 0.869 | 0.904 | 48.7% |

## The runs

| | run | launched |
|:---|:---|:---|
| control | `E9-A48-R219-S45@30400M+A52-R229` | 2026-12-24 23:57 UTC |
| arm | `E9-A48-R219-S45@30400M+A55-R229` | 2026-12-25 13:12 UTC |
| arm U | `E9-A48-R219-S45@30400M+A55-R230` | 2026-12-25 14:38 UTC |
| arm R | `E9-A48-R219-S45@30400M+A55-R232` | 2026-12-27 12:18 UTC |

Against the base, `launch_flags.py --diff` prints the rescale, `leaky_stop` (the view the base was trained in) and the run length;
for the arm also the two widths and `--resume-widen`.

## Reads

The control's rows: 80M SWAs, greedy, keyed chance, 1,000 deals a side. The base's own row is its 30,320-30,400M SWA in earlier matches.

**From arm U on, 400M averages for both networks of a pair (owner, 2026-12-25, before U's first read):** U against the base's
30,000-30,400M average, whose own figures at 1,000 deals a side are J1's best 71.6%, B6's soup 64.4%, R185 54.1%, and 50.9 / 49.1 by seat
against itself. Those three opponents keep their recorded windows. The +800M read gives the 80M figures beside them; the rule for U keeps its thresholds.

| | against the base's last SWA | J1's best | B6's soup | R185 | turn per 10M steps |
|:---|---:|---:|---:|---:|---:|
| base, 30,400M | | 71.1% | 63.6% | 52.6% | 0.4-0.7° |
| control, +800M | 43.1% ± 0.92 (US 40.8, USSR 45.5) | 64.7% | 57.7% | 47.5% | 1.8-2.8° |
| control, +1,600M | 44.6% ± 0.91 (US 43.4, USSR 45.8) | 65.1% | 59.0% | 48.9% | 1.7-2.6° |
| control, +2,400M | 44.2% ± 0.89 (US 43.5, USSR 44.8) | 65.9% | 58.4% | 49.4% | 1.6-2.4° |

**Control, +800M.** The expected dip: about 48 Elo under the base. Training is steady (explained variance 0.867, value loss 0.085,
entropy 0.91, US win rate 48.5% over the last 100M). The scaled norms have grown 6-15% since +45M and the turn has hardly moved.

**Control, +1,600M.** Up against all four opponents by 0.4 to 1.5 points, each within about one standard error of the difference: at
most a slow recovery, about 38 Elo under the base. Training steady (explained variance 0.867, value loss 0.085, entropy 0.90, US win
rate 48.2%).

**Control, +2,400M: no recovery beyond noise.** 43.1, 44.6 and 44.2% against the base's last SWA, about 40 Elo under it: restoring the step
does not by itself move the plateau, and at a constant 1e-4 costs strength for at least 2,400M. Explained variance 0.869, value loss
0.084, entropy 0.90, US win rate 47.9%. The scaled norms are up 17-44% since +45M and the turn is down by 3-25%.

**Arm, +45M: healthy, the same as the control.** KL 0.0029 against 0.0029, clip fraction 4.7% against 4.9%, value loss 0.0855 against
0.0856, explained variance 0.866 against 0.864, US win rate 48.4% against 47.6%.

## The widening's copies do not separate (2026-12-25)

`--resume-widen` gives each new unit an old unit's incoming weights and splits the old outgoing weight between the two, 1% apart
(`SPLIT` in `ai/models/grow.py`). The two then see nearly the same gradient and move together. Median angle between a unit's
incoming weights and its copy's, US network, beside the units' own turn since the first snapshot:

| | board | card | fusion | own turn |
|:---|---:|---:|---:|---:|
| arm, 30,450M | 0.061° | 0.054° | 0.080° | 3.8-5.2° |
| arm, 30,660M | 0.127° | 0.113° | 0.174° | 8.2-10.5° |
| December's width probe (A51), its end, 2,400M steps in | 0.032° | 0.025° | 0.035° | 1.8-2.6° |

So neither network has made use of its extra units. The December probe's level result (51.5, 49.2, 51.1%;
[`P63_clean_base.md`](P63_clean_base.md)) does not show that a plateau branch fails to use width, and no longer supports P68's premise
that small steps made it a false negative.

**Ways to widen, on the CPU** (trainer, from the rescaled 30,400M state; scratch code, nothing in the repo changed). Every form below
computes the old function at the start (float64, relative difference under 5e-15). Random new units with zero outgoing weights do not
(up to 0.70): they change the LayerNorm's mean and variance. "Mixed units" repair that: the new rows are Q W, Q a random
orthogonal matrix that keeps the all-ones vector, with zero outgoing weights.

| | steps | copies apart (board / card / fusion) | layer's turn, at step 48 or 176 | largest gradient norm | KL, US, last iteration | clip fraction, last iteration |
|:---|---:|---:|---:|---:|---:|---:|
| split 0.01 (now) | 64 | 0.005 / 0.004 / 0.007° | 0.38 / 0.29 / 0.48° | 0.37 | 0.0011 | 4.7% |
| split 1 | 64 | 0.35 / 0.32 / 0.45° | 0.39 / 0.31 / 0.46° | 0.41 | 0.0011 | 4.8% |
| split 3 | 64 | 0.91 / 0.80 / 0.72° | 0.49 / 0.39 / 0.38° | 1.00 | 0.0022 | 8.5% |
| split 1 | 192 | 0.75 / 0.66 / 0.88° | 0.93 / 0.75 / 1.00° | 0.55 | 0.0012 | 5.0% |
| mixed units | 192 | not copies | 2.08 / 1.81 / 1.64° | 1.88 | 0.0019 | 7.9% |

Split 1 separates the copies at about the rate the layers turn and trains like the present form. The mixed units turn faster (new
units 2.2-2.8°, old 0.7-0.9°) and are rougher on training; their outgoing weights are 0.5-2% of the old units' after 192 steps, so
they do little yet. Split 1 was chosen.

## The widened arm stopped, and the un-rescaled one launched first (2026-12-25)

The arm (`E9-A48-R219-S45@30400M+A55-R229`) was stopped on the owner's word at about 30,810M, before its first read. It is void for
the calibration: its copies were 0.1-0.2° apart, so it tested the old width. The folder is kept.

`--resume-widen-split` now sets the split, 1.0 by default; runs recorded before it are read as 0.01. A size other than 0.01 is
part of the recipe's code. At 1.0 about 29% of the weights cannot be split unevenly and still sum exactly in float32, and are split
evenly (the CPU test above included them); the other 71% separate the copies.

**Arm U, launched 14:38 UTC: `E9-A48-R219-S45@30400M+A55-R230`** (R230 = R219 with the split at 1.0). The owner asked for the new
widening without the rescale first. It is the base's 30,400M state widened to 512 / 960, nothing rescaled, at the schedule's constant
1e-4, for 2,400M steps. Reads at +800, +1,600 and +2,400M: against the base's last SWA (2,000 deals a side, keyed chance), J1's best,
B6's soup and R185, with the angle between the copies beside the units' own turn. No continued base exists to pair it with, so the
pre-registered rule, written for the rescaled pair, does not cover it.

**Rule for arm U**, proposed by the planning session and put to the owner; written down before the first read, in force unless the
owner changes it. Against the base's last SWA (30,320-30,400M), 2,000 deals a side, keyed chance: it works if it scores 52.5% or
more at +2,400M and more than at +800M; it fails at 51% or under at +2,400M; in between it goes on to +4,800M. With no pair, up to
about a point of any gain could be the base's own drift at 1e-4 (its last doubling gave 35 Elo), which is why the bar is 52.5%. In
the middle zone the cheaper way to settle it is the base itself continued 2,400M un-widened, as the pair; that needs the owner's word.

GPU smoke, 8M steps: KL 0.0016 against the base's 0.0014 over its last 45M, clip fraction 1.5% against 1.4%, explained variance 0.875
against 0.878, 101,000 steps/s against 117,000.

The rescaled arm with the new split comes after it, against the finished control, under the rule as registered.

## Arm U's result: no gain, it fails by its rule (2026-12-25)

400M averages, greedy, keyed chance; 2,000 deals a side against the base's last average (30,000-30,400M), 1,000 a side against the
others. That average scores 50.9 as the US and 49.1 as the USSR against itself.

| arm U at | vs the base's last average | as US / USSR | vs J1's best | vs B6's soup | vs R185 |
|:---|---:|---:|---:|---:|---:|
| the base, 30,400M | | | 71.6% | 64.4% | 54.1% |
| +800M | 49.8% ± 0.64 | 51.2 / 48.4 | 71.3% ± 0.86 | 64.6% ± 0.90 | 55.6% ± 0.91 |
| +1,600M | 50.5% ± 0.63 | 51.4 / 49.6 | 71.5% ± 0.87 | 64.7% ± 0.92 | 55.4% ± 0.90 |
| +2,400M | **50.4% ± 0.63** | 51.6 / 49.2 | 70.8% ± 0.89 | 65.5% ± 0.89 | 54.7% ± 0.93 |

At or under 51% at +2,400M is the rule's FAILS. The arm stopped at 32,800M as planned and is not continued.

Unlike the void arm and December's probe, this one did separate its extra units, though not far. Mean angle between the two copies of
a unit, with the units' own turn since the branch in brackets:

| | board | cards | fusion |
|:---|---:|---:|---:|
| +800M | 3.6° (4.5) | 2.8° (3.3) | 3.4° (3.9) |
| +1,600M | 5.0° (6.1) | 3.8° (4.4) | 4.6° (5.0) |
| +2,400M | 5.9° (7.1) | 4.7° (5.3) | 5.7° (5.9) |

So the result is about widening a network whose layers turn only 0.4-0.6° per 10M steps: over 2,400M steps at 1e-4 it gains nothing
measurable. It does not say what the same width does where the layers turn faster; that is arm R, still to run. Training was healthy
throughout (last 100M: KL 0.0015, clip fraction 1.4%, explained variance 0.879, US win rate 0.484, 99,800 steps/s).

## Arm R: how it is read (written 2026-12-27, before its first read)

Reads at +800M, +1,600M and +2,400M: 400M averages, greedy, keyed chance, 2,000 deals a side against the rescaled control at the same step
and against arm U at the same step. The rule is unchanged: 52.5% or more against the control at +2,400M and rising WORKS; 51% or under FAILS; in between
the arm goes on to +4,800M. Each read also gives:

- **The training US win rate of both branches** over the averaged window, by 100M block against the mean of the 1,000M before each block. A read is flagged
  if any block of either branch is 3 points or more away. Slides early in training pass 8 points
  ([P69](P69_hold_norms.md)), but at the plateau nothing has passed 1.6, so 8 would never flag anything here.
- **The fixed opponents for both branches** at the same step: J1's best, B6's soup, R185 (1,000 deals a side).
- **The mean of the reads so far** beside the last one.

A verdict resting on a flagged read is marked as such and not acted on without a further read.

**+45M: healthy.** KL 0.0030, clip fraction 5.0%, value loss 0.0846, explained variance 0.864, entropy 0.93, US win rate 48.0%, 99,800 steps/s;
the control had KL 0.0029, 4.9%, 0.0856 and 0.864. The scaled layers turn 1.8-2.6° per 10M steps in the figures logged. The copies of a unit are already
3.5-4.5° apart (arm U: 3.8-5.7° after 2,400M).

| arm R at | vs the control | as US / USSR | vs arm U | vs the base's last average | J1's best: R / control | B6's soup | R185 | flagged |
|:---|---:|---:|---:|---:|---:|---:|---:|:---|
| +800M | **50.8% ± 0.64** | 49.8 / 51.7 | 44.7% ± 0.63 | 45.5% ± 0.63 | 66.4 / 66.0% | 60.5 / 58.0% | 48.7 / 49.5% | no |
| +1,600M | **48.6% ± 0.63** | 48.2 / 49.0 | 43.9% ± 0.63 | 44.9% ± 0.63 | 66.7 / 67.5% | 61.3 / 59.6% | 48.4 / 47.9% | no |
| +2,400M | **49.6% ± 0.65** | 49.6 / 49.5 | 45.4% ± 0.64 | 44.9% ± 0.65 | 68.3 / 68.8% | 61.2 / 60.9% | 50.0 / 49.5% | no |

The control scores 51.0 / 49.0 by seat (US / USSR) against itself at +800M, 49.5 / 50.5 at +1,600M and 47.8 / 52.2 at +2,400M.

**+800M: no width gain yet.** 50.8% is 1.2 standard errors above level, and the fixed opponents give +0.4, +2.5 and -0.8 (each difference ± 1.3). The rescale's cost is still there: 5 points
behind arm U and 4.5 behind the base. The copies have separated well past arm U's: 12.9° on the board, 11.3° on the cards, 15.4° in the
fusion layer (arm U after 2,400M: 5.9, 4.7, 5.7). Training over the last 100M: KL 0.0034, clip fraction 4.3%, explained variance 0.866,
entropy 0.91, US win rate 47.7%.

**+1,600M: 48.6%, no width gain.** Mean of the two reads 49.7%. The deficit is 2.2 standard errors, but the fixed opponents do not repeat it
(-0.8, +1.7, +0.5, each ± 1.3), so this is level rather than behind. The gaps to arm U and the base have not closed. The copies keep separating (16.0° board, 14.3° cards,
19.9° fusion) while the turn per 10M steps slows by 1-11% in 800M steps. Training over the last 100M: KL 0.0031, clip fraction 3.9%, explained variance 0.867, entropy
0.91, US win rate 47.8%.

**+2,400M: 49.6%, arm R FAILS by its rule** (51% or under). The three reads average 49.6% and do not rise (50.8, 48.6, 49.6); the fixed opponents give -0.5, +0.3
and +0.5 (each ± 1.3). No read was flagged: neither branch's training US win rate left its running mean by more than 0.5 points in this window. The arm is still
4.6 points behind arm U and 5.1 behind the base, as at +800M. Training over the last 100M: KL 0.0029, clip fraction 3.6%, explained variance 0.871, entropy 0.90,
US win rate 47.9%. The arm stopped at 32,800M as planned.

## What the calibration says (2026-12-27)

- **A widened branch does not show the gain width has from scratch (+25-35 Elo, about 53.6-55%), with or without the rescale.** The likely reason differs from
  arm U's. There the copies of a unit stayed 5-6° apart; here they are 17.7° (board), 16.2° (cards) and 23.2° (fusion) apart, about 80-100% of each unit's own turn since the branch,
  so the added units did become different and still bought nothing measurable in 2,400M steps.
- **So a branch from a rescaled plateau is not a cheap test for a ceiling change.** It misses a gain known to exist, and a level result from it says nothing about the
  change. The rescale also costs about 5 points that 2,400M steps do not win back.
- It does not show that widening in place can never pay: 2,400M steps at 1e-4 were tested, not a longer run or the early rate of 3e-4.
