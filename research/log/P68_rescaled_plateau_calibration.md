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

Against the base, `launch_flags.py --diff` prints the rescale, `leaky_stop` (the view the base was trained in) and the run length;
for the arm also the two widths and `--resume-widen`.

## Reads

80M SWAs, greedy, keyed chance, 1,000 deals a side. The base's own row is its 30,320-30,400M SWA in earlier matches.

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
0.084, entropy 0.90, US win rate 47.9%. The scaled norms are up 17-44% since +45M and the turn is down by 5-24%.
