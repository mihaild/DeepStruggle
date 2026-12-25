# Longer weight averages of finished runs (2026-12-25, CPU, no training)

Owner's go. The rate drop from 1e-4 to 3e-5 gave the base about 20 Elo and the rescale, whose steps are larger, cost it about 40. If a
plateau network wanders around a better centre, an average of its weights over a long window should buy part of what the smaller step
buys. Uniform averages of the 10M-step snapshots (`tools/scripts/average_weights.py`), none missing in any window; the learning rate is
constant inside every window (1e-4 for the wide run and the base, 3e-5 for R226).

**Answer: a small gain at 1e-4, about 1 point (7-8 Elo), already there at 400M; none visible at 3e-5.**

## Against the run's own 80M average

Same last step, greedy, keyed chance (`keyedev`), 2,000 deals a side, paired standard errors. In brackets each seat against the 80M
average's own self-play in that seat.

| run, last step | rate | 400M | 1,200M | 2,400M | mean of the windows |
|:---|:---|---:|---:|---:|---:|
| wide `E9-A53-R219-S45`, 32,800M | 1e-4 | 51.2% ± 0.6 (US +1.9, USSR +0.5) | 50.9% ± 0.6 (+1.5, +0.3) | **51.9% ± 0.6** (+1.5, +2.1) | 51.3% ± 0.4 |
| base `E9-A48-R219-S45`, 30,400M | 1e-4 | 50.8% ± 0.6 (+1.3, +0.3) | **51.2% ± 0.6** (+0.1, +2.2) | 50.8% ± 0.6 (+1.0, +0.6) | 50.9% ± 0.4 |
| R226, 40,000M | 3e-5 | not played | 50.4% ± 0.6 (+1.0, -0.3) | 50.2% ± 0.6 (+1.6, -1.1) | 50.3% ± 0.5 |

* All six averages at 1e-4 are ahead; together 51.1% ± 0.3. No single one but the wide run's 2,400M is ahead by more than 2 standard errors.
* **The gain neither grows nor peaks measurably past 400M.** 2,400M against 400M: +0.7 ± 0.9 (wide), 0.0 ± 0.8 (base).

## The best window against the fixed opponents

1,000 deals a side, the same deals for both networks; the window was picked by the match above, so these are slightly flattered.

| | J1's best | B6's soup | R185 | mean change |
|:---|---:|---:|---:|---:|
| wide, 80M | 74.9% | 68.2% | 58.2% | |
| wide, 2,400M | 74.7% (-0.3 ± 1.1) | 69.4% (+1.2 ± 1.2) | 59.4% (+1.3 ± 1.2) | +0.7 ± 0.7 |
| base, 80M | 71.1% | 63.6% | 52.6% | |
| base, 1,200M | 71.4% (+0.4 ± 1.2) | 65.2% (+1.5 ± 1.2) | 55.1% (+2.4 ± 1.2) | +1.4 ± 0.7 |

The base's 80M rows were replayed on the CPU and gave the GPU's figures.

## Against the rate drop

R226 against the base's 30,320-30,400M average (plain chance, about ± 0.8; [`P63_clean_base.md`](P63_clean_base.md)): 51.4% at +1,600M,
the same step; 52.5% at +2,400M; 52.7-53.7% after it.

1. **How much of the drop's gain an average recovers at 1e-4:** about a third to a half of the 2.5 points at +2,400M (0.9 over the three
   windows, 1.2 for the best). The errors allow anything from almost nothing to nearly all of it.
2. **What is left at 3e-5:** nothing visible, 0.3 ± 0.5 points; more than about 1.3 is unlikely. So the two look like the same gain and
   not two that add up. Played directly on 2026-12-25, 400M averages for both: R226 reads 50.3% ± 0.63 at the same step and
   51.7% ± 0.63 at +2,400M ([`E9_wide_rate_drop.md`](E9_wide_rate_drop.md)).

## Checks before the matches

K1 bank, 8,270 positions with a choice, against the run's own 80M average. Every output was finite.

| | policy KL: 400M / 1,200M / 2,400M | same top move at 2,400M | mean win-value difference, largest | for scale, KL of an older 80M average |
|:---|:---|---:|---:|:---|
| wide | 0.020 / 0.037 / 0.045 | 87.5% | 0.002 | 0.095 (30,400M) |
| base | 0.019 / 0.035 / 0.044 | 86.7% | 0.004 | 0.114 (26,400M) |
| R226 | - / 0.011 / 0.014 | 92.3% | 0.001 | 0.033 (37,600M) |

The last single snapshot is 0.021 / 0.026 / 0.008 from its 80M average.

**Owner, 2026-12-25: reads and publishing switch to the 400M average**, from the next read on and for both networks of a pair
([`../method/running_experiments.md`](../method/running_experiments.md)); the trainer's own evaluations stay on the live network.

## What using one would take (written before the switch)

* **Published and rated networks: re-average the snapshots.** They are all kept, so a 400M or 1,200M average is one command and a few
  seconds, with no change to training. `tools/publish_hf.py` would need a line: of two averages ending at the same step it takes the
  shorter one. Figures against 80M averages would not be comparable with figures against longer ones, so the reads would have to switch
  at one point, for both networks of a pair.
* **The trainer's own evaluations** play the live network, not an average. An average kept during training is a second copy of the
  weights updated once an iteration, not used by the rollouts or the loss, saved in the resume state. At 131,072 steps an iteration, the
  mean age of a uniform 1,200M window is a decay of about 1 - 1/4,600. A fixed window is wrong early in a run, when the network moves
  fast; it would have to grow with the step count.
* Re-averaging is the cheaper of the two and enough for reads and publishing.

Networks: `data/scratch/long_average/{wide,base,r226}/`; matches: `data/reports/long_average/`.
