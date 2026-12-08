# P64: Europe and the late war -- the measuring kit's first readings (2026-12-07 / 08)

**Conclusion (so far).** The two new instruments work and read the base level with R185, as the full matches do.
From 2,000 turn-8 positions the base scores 50.5% ± 0.5 against R185. On turn-10 card choices the raw network
gives up 1.9 points of win probability a decision and the 64-world root 0.47; the best line lies outside what the
root reads in 0.8% of positions, so a wider root in the last rounds has almost nothing to recover and that change
is dropped. What is left in turn 10 under the root is a wrong choice among moves it did read.

Plan: [`../plans/P64_europe_and_late_war.md`](../plans/P64_europe_and_late_war.md). Builds and readings by the
running session; files under `data/datasets/p64/` and `data/diagnostics/p64/` (untracked).

## K1: matches from turn-8 positions

`tools/tournament.py --write-start-bank` saves the state at turn 8's first headline decision from greedy
self-play (2,816 games of the base's 19,920-20,000M SWA gave 2,000 start positions, and 6,265 turn-10 card
choices for K2; 70 seconds); `--start-bank BANK --models A B` plays each position once with A as the US and once
as the USSR, from the same state and so on the same futures (20 seconds).

| A against B, 2,000 positions, greedy | A's score |
|:---|---:|
| the base (`E9-A48-R219-S45`, 20,000M) against R185 (20,000M) | 50.5% ± 0.5 |

## K2: last-turn regret

`tools/search_bank.py regret`: on turn-10 card choices of action rounds 5 to 7 (1,000 positions a side), every
legal card and mode played to the end on common futures, then the best line and the player's own on fresh ones.
Regret is the best line's lead over the player's, in points of win probability; a lower bound, valued by the
network's own playouts.

| | raw: regret / share over 5 points / own line was best | 64-world root: the same | the best line was one the root never read |
|:---|---:|---:|---:|
| the base, all | 1.89 ± 0.16 / 10.5% / 78% | 0.47 ± 0.08 / 4.5% / 79% | 0.8% |
| -- as the US / the USSR | 2.02 / 1.75 | 0.59 / 0.34 | 0.7% / 0.9% |
| -- action round 5 / 6 / 7 | 2.32 / 1.95 / 1.28 | 0.57 / 0.55 / 0.24 | 1.7% / 0.3% / 0.3% |
| R185, all | 1.71 ± 0.16 / 9.4% / 78% | 0.46 ± 0.08 / 4.0% / 79% | 0.8% |
| -- action round 5 / 6 / 7 | 1.88 / 1.91 / 1.25 | 0.62 / 0.47 / 0.24 | 1.7% / 0.3% / 0.3% |

* **The root removes three quarters of the raw regret** in turn 10 for both networks.
* **The wider root is not worth building for turn 10:** the best line is outside the root's four candidates and
  read modes in 0.8% of positions (1.7% at action round 5). The census's 50-point last-move miss is of that kind
  and rare. Change 1 of the plan is dropped.
* Regret falls from round 5 to round 7 with the number of legal lines (about 17.5 against 9.8).
* The base and R185 are level on both instruments, as in the full matches: a null for each.

## The temperature-pair arm, `E9-A48-R219-S45@20000M+R220` (launched 2026-12-08 09:21 UTC)

The base's flags from its 20,000M state plus `--temperature-pairs "1.0,1.0:0.4 1.0,0.3:0.15 0.3,1.0:0.15
0.3,0.3:0.3"`, alone, to 22,400M; `launch_flags --diff` against the base prints that flag and the step count
only. The control is the base's own 20,800M, 21,600M and 22,400M.

**The build on the GPU** (about 20M steps from the base's 20,000M state, eager | compiled): no error and no NaN;
the four pairs' metric groups present; per-update KL 0.00052 / 0.00054 | 0.00050 / 0.00052 (US / USSR); clip
fraction 1.74% | 1.69%; value loss 0.0856 | 0.0859; explained variance 0.881 | 0.882; entropy at temperature 1
1.020 | 1.024 and at the rows' own temperatures 0.673 | 0.678; 14.4 | 16.6 GB. As on the CPU.

**Its first 45M beside the base's:** no KL stop; value loss 0.0853 against 0.0850; per-update KL 0.00052 against
0.00036. By pair (US, USSR), the US's win rate and the games ending in a self-inflicted DEFCON 1: (1, 1) 47.4%
and 14.6%; (1, 0.3) 16.9% and 14.2%; (0.3, 1) 81.0% and 15.7%; (0.3, 0.3) 49.8% and **2.7%** (final scoring 37.0%
against 31.3%). A seat sampling at 0.3 beats one sampling at 1 about 82% of the time, and nearly all the
self-inflicted DEFCON losses of sampled games are the sampling.

**First read, 20,800M: clearly behind.** SWA of the last 80M, greedy, the base's same window as the control:

| | the arm | the base |
|:---|---:|---:|
| head to head, 2,000 deals a side | **44.7%** (as US 44.4, as USSR 45.1; against the base's own seat balance -5.0 / -5.5) | |
| J1's best / B6's soup | 64.4% / 59.3% | 70.4% / 61.8% |
| K1, 2,000 turn-8 positions | 47.9% ± 0.5 | |
| K6, greedy against its own play sampled at 1 | 87.4% | 75.1% |

Entropy by pair, at temperature 1 / as sampled, at 20,050M and at 20,800M: (1, 1) 0.99 to 1.06; (1, 0.3) 1.02 /
0.63 to 1.20 / 0.74; (0.3, 1) 1.06 / 0.66 to 1.28 / 0.80; (0.3, 0.3) 1.05 / 0.29 to **1.37 / 0.40**.

* **The network is flattening its logits where it samples sharply**, most on the rows of sharp games: the
  sampled distribution there is regaining the spread the temperature took away, the temperature-1 policy is
  getting noisier (K6's gap widened instead of closing), and greedy play is 5 points worse.
* For scale: doubling the learning rate on D4's form (P61's R210) also cost 5.3 points at +800M, and a row
  sampled at 0.3 carries its logit gradient multiplied by 1/0.3. Whether this is that -- a step too large on the
  sharp rows -- or the update pushing a near-deterministic policy back toward a mixture is not separated yet.

**How the critic uses the pair** (the arm's 20,720-20,800M SWA on 3,200 card-choice positions a side from its own
greedy games; a session probe; the two inputs are read as own and opponent's): told that its own seat samples at
1 and the opponent at 0.3, a network's win probability falls by 21 to 22 points on average, and rises by 22 the
other way; with both at 0.3 it moves by about 1. The shift follows the position: ±30 points in close positions
and in turns 1 to 3, ±5 to 6 in decided ones, ±9 to 10 in turns 8 to 10 (standard deviation over positions 11 to
12). That matches the games: the sharp seat wins about 82% from the start. A row given without the inputs is read
at (0.3, 0.3), exactly.

Reads: 21,600M and 22,400M to come; the plan's stop rule is under 48% at 21,600M.

**What it does not show.** Turn 10 only: the census's late leak covers turns 8 to 10, and K1 is the instrument
for the whole of it. Regret is measured against the network's own continuation.
