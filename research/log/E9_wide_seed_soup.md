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

## Results

None yet.
