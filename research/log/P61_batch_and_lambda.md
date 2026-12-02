# P61: the win head's loss, the data per update and the reach of credit (2026-12-01 / 02)

**Conclusion (so far).** A cross-entropy on the win head changes nothing in the head and does not help play: B2
(E5's form with `--win-value-loss bce`) is 51.6% against E5 at 3,200M and 48.1% ± 0.8 at 4,000M, its head as
accurate as E5's to three decimals on the same positions, its policy a little flatter in decided positions. The
sweep runs on squared error. Alone on the GPU with the rows on the device, four times the data per update plays
106k steps a second, the speed of today's trainer.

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
