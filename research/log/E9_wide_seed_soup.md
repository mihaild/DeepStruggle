# A seed soup of the wide run (opened 2026-12-27)

Owner, 2026-12-27: "lets try seed soup of wide network before resuming transformer". Does averaging the wide run's plateau across seeds
buy strength that averaging along the one run does not?

## Setup

The wide run `E9-A53-R219-S45` is branched at its saved state at 32,000M (32,000,049,152 steps, exact), twice, with **only the seed
changed** (45 to 46, 45 to 47), for 800M steps each, one after the other and alone on the GPU: `E9-A53-R219-S45@32000M+S46` and `+S47`. The
weights, pi_ref, the Adam moments and the schedule (constant 1e-4 here) are the state's; action sampling, minibatch shuffling and the
games' seeds are reseeded. The run's own stretch from 32,000M to 32,800M is the third ingredient. `launch_flags.py --diff` against the run
shows the five seed flags and the length, nothing else.

| network | what it is |
|:---|:---|
| each seed's | the average of its snapshots over 32,400-32,800M (40) |
| **the soup** | the uniform average of the three: `E9-A53-R219-S45@32000M+(S45,46,47)@32400..32800M` |
| for comparison | the soup of the three 80M averages (the recipe of the record's soups); the two-seed soup, S45 and S46 |

Before any match of a soup: its policy and value on the K1 positions against each ingredient, outputs finite, and the angles between the
seeds' weights by layer group.

Matches, greedy, keyed chance, paired standard errors, by seat:

| match | deals a side | what it answers |
|:---|---:|:---|
| the soup against the wide run's own 400M average | 8,000 (± about 0.3) | the measurement |
| S46's and S47's 400M averages against S45's | 4,000 each | how far seeds spread at the plateau: the drift floor of plateau reads |
| the 80M soup and the two-seed soup against the soup | 4,000 each | the window, and the third seed |
| the soup and the wide run's 400M average against J1's best, B6's soup, R185 | 2,000 each | the same deals for both |

## Rule and expectation (written before the first match)

* **Worth having at 51.0% or more** against the wide run's own 400M average; **nothing at 50.4% or under**; in between, neither.
* Expectation: the long-average test ([`E9_long_weight_averages.md`](E9_long_weight_averages.md)) found a 1,200M window no better than a
  400M one, so a soup of 400M averages may add little beyond one seed's average, unless averaging across seeds does something that
  averaging along one run does not. The record's soups were made of 80M averages, so their gains included what a longer window gives.
* If it is worth having it is a candidate for the site's player and the leaderboard; it is registered or published only on the owner's word.

## Results (2026-12-28)

**Worth having by the rule, at its line: 51.0 ± 0.3% against the wide run's own 400M average** (51.02 unrounded, 8,000 deals a side).

Both branches trained healthily to 32,800M (explained variance, entropy, KL and US win rate level with the wide run's own). Before the matches:
all outputs finite, and the soup is in its ingredients' basin: its policy's KL to each seed is 0.019 against 0.055 between seeds, and it
shares the top choice on 92% of the K1 positions against 86% between seeds. The seeds' moves since 32,000M are about 80 degrees apart.

| match (greedy) | deals a side | score, % | as US | as USSR |
|:---|---:|---:|---:|---:|
| **the soup vs S45's 400M average** | 8,000 | **51.0 ± 0.31** | 52.3 | 49.7 |
| S46's 400M average vs S45's | 4,000 | 49.3 ± 0.45 | 50.6 | 48.1 |
| S47's 400M average vs S45's | 4,000 | 49.1 ± 0.44 | 49.3 | 48.8 |
| the soup of 80M averages vs the soup | 4,000 | 49.2 ± 0.43 | 49.9 | 48.4 |
| the two-seed soup (S45, S46) vs the soup | 4,000 | 49.7 ± 0.42 | 50.8 | 48.5 |
| S45's average against itself, for the seats | 1,000 | 50.0 | 49.5 | 50.5 |

| opponent (2,000 deals a side) | the soup, % | the wide run's 400M average, % |
|:---|---:|---:|
| J1's best | 75.5 ± 0.60 | 74.6 ± 0.60 |
| B6's soup | 69.7 ± 0.64 | 69.8 ± 0.63 |
| R185 | 60.7 ± 0.64 | 58.5 ± 0.63 |

* The gain over the control is in the US seat; the USSR seat is level within error.
* Seeds differ by under a point at the plateau, so a plateau read a point apart is within what a seed does.
* The third seed and the longer window each point the soup's way, neither beyond two standard errors.

Owner, 2026-12-27: measure it, register it on the leaderboard "both with and without search", then resume the transformer. Registered with
report null; its greedy player rates 1653 on the E9 board (R185 greedy 1584, B6's soup 1500).

The searched player is the site's present form (`~rollout(k=4,worlds=64,horizon=4,rule=z2,stop=earlier,leaf=own,chance=keyedev,aligned=true,box4=true,race=16)`),
1,000 deals a side, the tournament's default chance (`keyedev`). It rates **1771, first on the board** (R185 under the same search 1724, with
`keyed` chance 1726):

| the searched soup against | score, % | as US | as USSR |
|:---|---:|---:|---:|
| **R185 under the same search (Ames, `keyedev`)** | **58.0** | 56.2 | 59.8 |
| R185, greedy | 74.5 | 74.6 | 74.4 |
| B6's soup, greedy | 81.5 | 81.4 | 81.6 |

Nothing is published; the site's player is the owner's call.
