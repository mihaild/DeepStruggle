# P64: Europe and the late war -- the measuring kit's first readings (2026-12-07 / 08)

**Conclusion (2026-12-10).** The measuring kit works and reads the clean base level with R185. Four arms from
the base's 20,000M state that train on sharper play all end level with it or under it in greedy strength over
2,400M: games at pairs of temperatures (44.7% with the zero-avoiding term on every row, which flattens the
policy; 49.5% and 50.8% with it on temperature-1 rows, the sampled play 14 points worse), all games sharp with
no such term (47.7%, 46.5%), and exploring windows with returns cut at the turn (49.0%, 48.9%, 49.9%), the only
one that keeps its temperature-1 play at the base's level or above. On the way: a sampled headline costs the
searched player 3.4 points; the zero-avoiding term gives a worse move about `coef * sigma / (n * d)` and accounts
for the DEFCON suicides of sampled play, 70% of which are thrown from positions already under 10%; and an
observation slot changed in place on `main` altered half of the base's games and is now behind a feature bit.
The first readings of the kit: from 2,000 turn-8 positions the base scores 50.5% ± 0.5 against R185; on turn-10
card choices the raw network gives up 1.9 points of win probability a decision and the 64-world root 0.47, the
best line outside what the root reads in 0.8% of positions, so the wider root was dropped.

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

**Stopped at 20,980.7M (owner, 2026-12-08)**, before its 21,600M read, to try the corrected zero-avoiding term.

### Why it flattened: the zero-avoiding term on the sharp rows (a gradient check, no training)

The hypothesis (the planning session's own specification error): the arm applied the zero-avoiding term to the
temperature-1 distribution on every row, sharp rows included, where the policy update that normally opposes it
is nearly absent. Checked on the CPU from the arm's flags (12 warm-up and 8 measured rollouts a state): each loss
term's gradient against the gradient of the temperature-1 entropy on the (0.3, 0.3) rows, by the group of rows
the term comes from (x 1e-3, US / USSR; positive raises that entropy).

| rows the term comes from | policy update, at the arm's start | zero-avoiding, at the start | policy update, at 20,960M | zero-avoiding, at 20,960M |
|:---|---:|---:|---:|---:|
| (1, 1) | -20 / -22 | +20.2 / +18.2 | -72 / -67 | +39.1 / +36.2 |
| (1, 0.3) | -11 / -1.3 | +7.0 / +6.4 | -12 / -4 | +11.5 / +9.6 |
| (0.3, 1) | +0.2 / -6 | +6.9 / +6.2 | -5 / -10 | +9.0 / +9.7 |
| (0.3, 0.3) | -0.6 ± 2.4 / -1.5 ± 2.6 | +15.6 / +14.0 | -17 ± 10 / -18 ± 7 | +20.8 / +19.6 |
| all | -31 / -30 | +50 / +45 | -106 / -99 | +80 / +75 |

* **The hypothesis holds at the start:** on the sharp rows the zero-avoiding term raises the temperature-1
  entropy and their own policy update does nothing against it; over all rows the net is upward (per Adam step
  +0.0040 against -0.0024 nats). By 20,960M the policy update had grown and the net was slightly downward: the
  flattening was slowing, at an entropy of 1.48 from 0.92.
* **The network is shared, so the (1, 1) rows' term lifts the sharp rows too** -- by more than the sharp rows'
  own (+20 against +15.6); the term's gradient lies along the entropy's from every group (cosine 0.96 to 0.97).
  Removing the term from the tempered rows leaves about +27 / +25 against -31 / -30: balanced, not reversed.

## The fixed arm, `E9-A48-R219-S45@20000M+R221` (launched 2026-12-08 12:37 UTC)

R220's flags plus `--zero-avoid-temp1-only` (R221): the zero-avoiding term only on learner rows whose own seat
sampled at exactly 1. Off by default; with ordinary games only the run is bit for bit the same with and without
it, and with pairs the term's gradient is exactly zero on every tempered row. From the base's 20,000M state to
22,400M, alone; `launch_flags --diff` against the base prints the pairs, the switch and the step count. A
two-minute GPU run first: no error, no NaN, all four pairs, 12.9 GB.

**Its first 45M:** no KL stop; value loss 0.0863 (base 0.0850); per-update KL 0.00052 (base 0.00036); by pair as
R220's (a sharp seat beats a sampling one about 81%; self-inflicted DEFCON 1 2.8% in (0.3, 0.3) games against 16
to 18%). Entropy indistinguishable from R220's at that point.

**First read, 20,800M: level with the base.** SWA of the last 80M, greedy, the base's same window:

| | R221 (fixed) | R220 | the base |
|:---|---:|---:|---:|
| head to head against the base, 2,000 deals a side | **49.5%** (as US 48.6, as USSR 50.4; against the base's own seat balance -0.8 / -0.2) | 44.7% | |
| J1's best / B6's soup | 68.6% / 61.3% | 64.4% / 59.3% | 70.4% / 61.8% |
| K1, 2,000 turn-8 positions | 50.6% ± 0.5 | 47.9% | |
| K6, greedy against its own play sampled at 1 | 83.0% (as US 82.0, as USSR 84.1) | 87.4% | 75.1% |
| entropy at temperature 1 on (1, 1) rows, 20,790-20,800M | 1.055 | 1.061 | |
| the same on (0.3, 0.3) rows / as sampled | 1.073 / 0.310 | 1.371 / 0.395 | |
| on (1, 0.3) and (0.3, 1) rows | 1.056 and 1.100 | 1.200 and 1.280 | |

* **The fix removed the damage:** from 5 points behind to level, and the sharp rows' temperature-1 entropy rose
  0.04 over 800M against R220's 0.32. The (1, 1) rows drift as in R220 (about +0.06), as the gradient check
  said they would.
* **Level is not yet a gain.** The arm matches the base; whether sharp games buy anything shows at 21,600M and
  22,400M.
* **Its temperature-1 play is still relatively weaker than the base's** (K6 83.0% against 75.1%): greedy play
  is level, so the sampled play has lost about 8 points against it, part of it the (1, 1) rows' entropy rising
  from 0.99 to 1.06. The temperature-1 policy is what the arm explores with.

**Is greedy play learning to trap sampled play, or is the sampled play weaker?** (owner's question; two cross
matches at 20,800M, raw policy, 1,000 deals a side, against the base's own K6 of 75.1%.)

| | score | the sampling side's games lost by its own DEFCON 1, as US / as USSR |
|:---|---:|---:|
| R221 greedy against the base sampling at 1 | 75.1% (as US 74.8, as USSR 75.5) | 7.4% / 8.3% |
| the base greedy against R221 sampling at 1 | 84.2% (81.3 / 87.0) | 16.4% / 23.6% |

In the K6 matches the sampling side lost by its own DEFCON 1 in 8.7% of games for the base, 20.3% for R221 and
16.1% for R220.

* **No trap-setting:** R221's greedy play scores against a sampling opponent exactly what the base's does.
* **Its sampled play is 9 points weaker, and most of that is DEFCON suicide** -- 2.5 times the base's rate. A
  row sampled at 0.3 almost never draws a tail move, so nothing there teaches the temperature-1 distribution to
  keep such moves rare; only the (1, 1) and mixed games' sampling seats still do, in 55% of the rows.
* Not measured: whether a sampling seat suicides more against a sharp opponent (the trainer logs endings by
  pair, not by seat within it).

**Second read, 21,600M: still level; the stop rule not met.** SWA of 21,520-21,600M, greedy, the base's same
window:

| | R221 | the base |
|:---|---:|---:|
| head to head against the base, 2,000 deals a side | **50.8%** (as US 51.4, as USSR 50.2; against the base's own seat balance +1.3 / +0.3) | |
| J1's best / B6's soup | 69.5% / 61.1% | 69.7% / 63.9% |
| K1, 2,000 turn-8 positions | 49.9% ± 0.5 | |
| K6, greedy against its own play sampled at 1 | 84.2% | 75.7% |

Entropy at temperature 1 / as sampled at 21,590-21,600M: (1, 1) 1.058; (1, 0.3) 1.067 / 0.685; (0.3, 1) 1.096 /
0.697; (0.3, 0.3) 1.084 / 0.312 -- flat since 20,800M, so the drift stopped. Against the base 49.5% then 50.8%,
K1 50.6% then 49.9%: no movement outside the matches' error (± 0.8), and B6's soup is 2.8 points under the
base's reading. The arm runs on to 22,400M.

The cross matches again at 21,600M (the base's own K6 75.7%): R221 greedy against the base sampling 73.5% (as US
71.8, as USSR 75.1; the base's sampling side lost by its own DEFCON 1 in 6.4% / 12.6% of its games); the base
greedy against R221 sampling 85.8% (83.9 / 87.8; R221's sampling side 17.1% / 24.0%). Steady since 20,800M: the
arm's sampled play about 10 points weaker than the base's, through DEFCON suicide at 2 to 2.5 times the base's
rate, its greedy play no better against a sampling opponent.

**Both sides sampling at temperature 1** (owner's question; raw policy, 2,000 deals a side; the base against
itself, 1,000 a side, for the seat balance):

| | R221 against the base | as US / as USSR | the base's own balance, US / USSR | lost by its own DEFCON 1, as US / as USSR: R221 | the base against it | the base against itself |
|:---|---:|---:|---:|---:|---:|---:|
| 20,800M | **36.3%** | 35.2 / 37.4 | 48.4 / 51.3 | 11.7% / 14.4% | 2.4% / 3.9% | 4.1% / 4.8% |
| 21,600M | **35.6%** | 32.4 / 38.8 | 48.6 / 51.4 | 10.8% / 14.1% | 2.5% / 5.0% | 4.5% / 7.0% |

* **Sampled, the arm is 14 points under the base, where greedy it is level**, and it was already there after
  800M. Its sampling seats lose by their own DEFCON 1 2.5 to 3 times as often as the base's in sampled
  self-play; that is 7 to 9 of the 14 points, the rest weaker sampled play of other kinds.
* What this touches: the arm's own exploring games (the temperature-1 seats of 70% of its games). The rollout
  root does not sample its continuations (greedy play from each candidate), so the searched player is read by
  the greedy numbers.

**Stopped at 22,080M (owner, 2026-12-08)**, before its last read: level with the base greedy at two reads and
14 points under it sampled, so the form is set aside for exploring windows (sharp play by default, one seat
exploring a turn, the policy learning from its temperature-1 rows only). Folder and resume states kept.

## The all-sharp check, `E9-A48-R219-S45@20000M+R222` (launched 2026-12-08 23:07 UTC)

Owner's go (2026-12-08): before the exploring windows, an arm simply trained at lower temperature. Every game at
(0.3, 0.3) from the base's 20,000M state, the zero-avoiding term off (R222: `--temperature-pairs 0.3,0.3:1`,
`--zero-avoid-coef 0`), alone, to 21,600M; `launch_flags --diff` against the base prints those and the step
count. The GPU run before it (8M steps): no error, no NaN; per-update KL 0.00073 a side, clip fraction 2.5%,
value loss 0.081, entropy at temperature 1 0.897 and as sampled 0.257. Reads at 20,800M and 21,600M: greedy
against the base, J1's best, B6's soup, K1, and the sampled reads at the arm's own 0.3; the as-sampled entropy
every ten minutes (alert if it halves).

**Its first 45M beside the base's:** no KL stop; per-update KL 0.00066 / 0.00068 against 0.00036; clip fraction
2.4% against 1.4%; value loss 0.0807 against 0.0850; entropy at temperature 1 0.879 (the base's 0.879), as
sampled 0.250.

**First read, 20,800M: behind the base.** SWA of 20,720-20,800M against the base's same window:

| | R222 | the base |
|:---|---:|---:|
| greedy head to head, 2,000 deals a side | **47.7%** (as US 45.9, as USSR 49.6; against the base's own seat balance -3.5 / -1.0) | |
| J1's best / B6's soup | 67.1% / 61.1% | 70.4% / 61.8% |
| K1, 2,000 turn-8 positions | 49.7% ± 0.5 | |
| both sampling at 0.3, 2,000 deals a side | 47.0% (as US 45.7, as USSR 48.3; against the base's balance at 0.3 -5.4 / -0.1) | |
| greedy against its own play at 0.3 | 50.2% | 51.9% |
| self-play seat balance, US / USSR | 47.0 / 53.0 | 49.4 / 50.6 |

DEFCON 1 by loser in every match at 0.3: 1.9 to 2.9% of a side's games, the arm and the base alike -- against 11
to 30% in the matches sampled at 1. At 0.3 the base's sampled play is within two points of its greedy play.

Entropy at temperature 1 / as sampled: 0.896 / 0.256 at the start, 0.788 / 0.215 at 20,400M, 0.768 / 0.208 at
20,800M -- as sampled down 19%, the last 400M nearly flat. **The logits' scale** (the turn-8 bank's start
positions; a row's standard deviation over its legal moves, and the median gap between the top two; US | USSR):
the base at 20,800M 2.23 and 1.79 | 2.23 and 1.69; R222 2.49 and 1.82 | 2.61 and 1.90. With the zero-avoiding
term off the logits do spread, by 10% for the US and 17% for the USSR, most of it by 20,400M and slowly after;
the gap between the top two hardly moves, so it is the tail that falls away.

* **Sharp-only data is 2.3 points worse greedy after 800M (about three standard errors), all of it as the US**,
  and its own seat balance has moved three points toward the USSR.
* **The outputs do not run away:** a tenth to a sixth wider in 800M and slowing, as a push that fades with the
  probability it pushes on would give.

**Second and last read, 21,600M: further behind.** SWA of 21,520-21,600M against the base's same window:

| | R222 | the base |
|:---|---:|---:|
| greedy head to head, 2,000 deals a side | **46.5%** (as US 45.7, as USSR 47.2; against the base's own seat balance -4.4 / -2.7) | |
| J1's best / B6's soup | 66.0% / 60.0% | 69.7% / 63.9% |
| K1, 2,000 turn-8 positions | 49.3% ± 0.5 | |
| both sampling at 0.3 | 47.7% (as US 45.7, as USSR 49.7; against the base's balance at 0.3 -1.5 / -2.9) | |
| greedy against its own play at 0.3 | 51.2% | 50.3% |

Entropy at temperature 1 / as sampled 0.728 / 0.200 (as sampled down 22% from the start). The logits' standard
deviation 2.61 | 2.62 against the base's 2.38 | 2.27 (US | USSR), still creeping; the gap between the top two
1.97 | 1.90 against 1.98 | 1.66. The arm ended at its last step, under the 48% line: **47.7% then 46.5% greedy,
3 to 4 points under the base against both references, and level from turn 8 (49.7%, 49.3%).** Sharp-only games
with the zero-avoiding term off lose strength steadily, and in the first seven turns.

**Does it play longer plans?** (owner's question; 2,000 greedy self-play games of each 20,720-20,800M SWA on the
same deals, a session probe.)

| | R222 | the base |
|:---|---:|---:|
| ends at final scoring / by 20 VP / by Wargames | 39.1% / 38.8% / 14.5% | 34.0% / 42.9% / 16.2% |
| Europe battlegrounds held at the start of turn 2, US / USSR | 1.81 / 2.15 | 1.97 / 2.18 |
| the USSR holds four or more of Europe's five at turn 6 / turn 10 | 7.6% / 12.8% | 10.4% / 14.9% |
| games won by Europe Control (USSR) | 1.1% | 1.8% |

More of its games go the distance (5 points more end at final scoring, 4 fewer by 20 VP), and it builds no more
in Europe -- a little less in both seats. Nothing here or in the strength reads says that 800M of sharp-only
games made the policy plan further ahead; and at 0.3 it tries only moves it already rates within a fraction of
a point of its best, so a plan it does not already hold cannot be found this way.

## The exploring-window arm, `E9-A48-R219-S45@20000M+R223` (launched 2026-12-09 12:28 UTC)

The plan's change 3c on the owner's go of 2026-12-08: the base's flags from its 20,000M state plus
`--explore-windows --explore-headline draw --policy-temp1-only --explore-cut` (and `--zero-avoid-temp1-only`,
implied; the base's coefficient 0.01 stays), alone, to 22,400M; `launch_flags --diff` against the base prints
those and the step count. The GPU run before it (8M steps): no error, no NaN, all three draws; policy rows 33.1%
of the rows; cut boundaries 1.6% of rows and 3.1% of decision rows continuing from a cut value; clip fraction on
the policy rows 2.6%; per-update KL 0.00061 / 0.00062; value loss 0.045 (the base's 0.085 -- returns that end at
the turn are easier to fit, not a gain); entropy at temperature 1 0.858, as sampled 0.445.

**It runs on `main`'s rules and the base did not -- a small difference.** The running session's branch was
rebased on `main` before the launch, with three engine rule fixes inside E9 (Missile Envy with nothing to take
is still handed over; the China Card is not offered when the scoring cards held need every round left; an owed
Missile Envy may not be headlined). Measured directly (owner's question): the base's 20,720-20,800M SWA in 2,000
greedy self-play games on the same seeds, one game a seed, on the build before the fixes and on the build after.

| | before the fixes | after |
|:---|---:|---:|
| games identical (winner, ending, last turn, setup, Europe at every turn's start) | | **1,748 of 2,000 (87.4%)** |
| the others first differ at the start of turn 5 / 6 / 7 / 8 / 9 / 10 / only in the ending | | 6 / 32 / 54 / 57 / 59 / 33 / 11 |
| the US wins | 48.2% | 48.6% |
| 20 VP / final scoring / Wargames | 42.9 / 34.0 / 16.1% | 42.2 / 34.2 / 16.1% |
| DEFCON 1, opponent's decision / own / headline | 3.0 / 0.7 / 0.7% | 3.8 / 0.7 / 0.8% |

At least one game in eight changes (this record of a game is coarse, so the count is a lower bound: matched by
seed, 17.0% of the turn-8 bank's 1,960 common seeds have a different turn-8 position on the new build, and 40
more reach turn 8 on one build only), none before the mid war, and nothing in the totals moves. Which of the
three fixes accounts for it is being traced from the first differing decision.

**It is none of the three: it is an observation change that came with them** (owner's question, 2026-12-09). The
engine diff between the two builds also holds `a3ca5c9` (2026-12-07, "owner: fix in place"): board slot 7, "a coup
here would lose the game", was 1 for every battleground the mover can coup at DEFCON 2 and is now 0 for a US coup
while Nuclear Subs is active -- content changed at the same width, so every checkpoint trained before it reads
that slot differently. On the same 2,000 games, what each game met on the new build before its first seen
difference:

| | met in | of the 252 games seen to differ, met before the difference | of the 1,748 not seen to differ |
|:---|---:|---:|---:|
| the US decides under Nuclear Subs at DEFCON 2 (slot 7 changed) | 53.3% of games | **252 (100%)**, the only one met in 140 | 46.6% |
| the China Card held with scoring cards needing every round (no longer offered) | 43.2% | 112 (44%) | 42.5% |
| a headline by a player owing Missile Envy | 1 game | 0 | 1 game |
| Missile Envy against a hand with nothing to take | 0 | 0 | 0 |

The China Card's mask changes in two games of five and the greedy choice with it in none that shows; the two
Missile Envy rulings almost never arise. The slot changes the US's reading for a turn in half of all games. In
self-play the totals do not move (the US wins 48.2% before, 48.6% after), which does not measure what it does to
a pre-fix network against one trained on the new slot. R223 trains on the new slot from 20,000M; its control did
not.

**Confirmed decision by decision** (the running session's two-build trace, the pre-rebase build against the
rebased one on the bank's own greedy self-play, all 413 seeds that differ in any way):

| the first decision at which the two builds part | games |
|:---|---:|
| the same state and the same legal mask, another choice because the observation differs | **404** |
| -- at the 106 dumped, the only floats that differ: board slot 7, 1 on the old build and 0 on the new, the US to move, DEFCON 2, Nuclear Subs active, battlegrounds only | 106 of 106 |
| -- with every board slot 7 zeroed, the two builds' observations equal at the parting | 404 of 404 |
| the China Card withheld (193 times met) | 0 |
| Missile Envy with nothing to take / an owed Missile Envy at a headline | 0 / 0 |
| anything else (the deal, the dice, another slot, the same observation giving another action) | 0 |
| not differences (seeds the old bank never reached) | 9 |

The partings fall in turns 4 to 7 (101 / 89 / 109 / 96). `a3ca5c9`'s other engine changes are equivalent. One
side effect of the China Card rule: where the choice was the scoring card or the China Card and is now the
scoring card alone, the runner plays it without asking, and that decision leaves the decision stream (9 seeds) --
the game is the same, a `(seed, actions)` dataset written before it is not. **The only game-changing difference
between the builds is the observation's board slot 7 under Nuclear Subs.** Carrying it: R223 and all its reads
(arm and base); not R220-R222 or anything read before 12:23 UTC on 2026-12-09; the site, if deployed since
2026-12-07 (its engine is built from `main`); no leaderboard match yet.

**The slot and Cuban Missile Crisis** (owner's question, 2026-12-09). Neither form of the slot knows the crisis.
In the engine a coup by the side the crisis is in force against loses at once, battleground or not, unless it
holds the 2 influence that cancel it (Cuba; West Germany or Turkey); with them the coup cancels the crisis and
then lowers DEFCON as usual. So under an unpayable crisis the slot marks the battlegrounds (DEFCON is 2) and
leaves every non-battleground the side can coup reading safe, in both forms; and the `a3ca5c9` form adds one
case that the old form had right -- the US with Nuclear Subs under an unpayable crisis reads nothing marked
while every coup loses. On 2,000 greedy games of the base (20,720-20,800M SWA):

| a side decides in an action round under a crisis against it | decisions | games |
|:---|---:|---:|
| it can pay | 2,458 | 8.2% |
| it cannot: any coup loses (the slot marks 7.7 countries on average, battlegrounds only) | 2,187 | 5.5% |
| it cannot, and it is the US with Nuclear Subs (the new form marks nothing) | 3 | 1 game |
| it can, and it is the US with Nuclear Subs (the new form right, the old one wrong) | 34 | 5 games |

Two of the 2,000 games ended by a coup under the crisis. The slot as a whole statement would be: 1 where the
coup loses the game -- every country the mover can coup under an unpayable crisis, otherwise DEFCON 2 and a coup
that lowers it.

**Where the slot comes from** (owner's question, 2026-12-09). Added 2026-08-25 (`1f06456`, "optimize
observation features": the net realignment modifier, the "coup nuclear hazard", the stability deficits, in place
of redundant channels -- slot 7 had been "nobody controls it"). The reason on record is the architecture's, in
the E3 plan [`P9_graph_architecture.md`](../archive/E3_ladder/plans/P9_graph_architecture.md): the global block
(DEFCON among it) joins the countries only at the fusion trunk, so a country's own features could not hold "a
coup here takes DEFCON to 1", and the observation hands it over as a per-country flag -- "a computation the
architecture could not do, patched at the input". It is the product of what is elsewhere in the observation
(DEFCON, the battleground flag, "I can coup here", and for the corrected form the Nuclear Subs effect). The
change in place of 2026-12-07 was the review-fixes session's reading of the owner's "7. Fix." ("Since you said
'fix', I'll change the slot in place rather than add a new feature bit"), after it had itself listed the item as
changing the meaning of an observation slot.

**Does the corrected slot cost a network not trained on it strength, or only change its games?** (owner's
question; one seat of the same network observed with the bit `coup_loss_slot` -- the corrected slot, Cuban
Missile Crisis included -- and the other without.) R185's 19,920-20,000M SWA, raw policy, greedy, 4,000 deals a
side: the seat with the bit **49.5%** (as US 48.8, as USSR 50.2; standard error 0.56); the same network without
it on both seats, 1,000 a side, US 49.0 / USSR 51.0 -- so -0.2 as US and -0.8 as USSR against that balance. No
measurable cost for the raw network. **Ames with the bit against Ames without** (the same SWA under Ames' root,
1,000 deals a side, GPU): the seat with the bit **48.6%** (as US 47.2, as USSR 50.0; 21 drawn; standard error
1.1) -- 1.4 points under even, 1.3 standard errors, no ending standing out among its losses. Both lean the way
the owner expected, a small cost to a network reading a slot it was not trained on, and neither is significant.
(Played before the bit's last refinement, which differs only at an Event's narrower coup choice.)

**The bit accepted and merged** (the running session, 2026-12-09): `coup_loss_slot`, bit 16, no width. Without it
slot 7 equals the pre-rebase build's bit for bit (2,952 saved positions, five feature sets, both sides); with it
the slot is 1 exactly where the mover can coup and the coup ends the game (an unpayable Cuban Missile Crisis
against it, or DEFCON 2 and a coup that lowers it) -- 98,908 slot values checked against executing the coup on a
copy. The base's greedy games on the two builds again, all 2,826 seeds: 2,685 identical, 140 identical but for
the scoring card the China Card rule now plays without asking, and 1 that differs by that rule itself (turn 10,
the old build offered the China Card with scoring cards still held and the network played it). None parts on
slot 7. The turn-8 bank rewritten on the fixed build is identical by seed to the old build's.

**Decided (owner, 2026-12-09): the corrected slot becomes a feature bit** -- "We want this as observation, but
obviously we should never run model on observations it was not trained on." A seat without the bit reads the
slot as before `a3ca5c9`; new from-scratch runs take the bit by default; every existing checkpoint has none.
R223's run on the mis-read slot is stopped and is no result; the arm is relaunched from the base's 20,000M state
on the fixed build once the two builds' games agree seed by seed. **An earlier line of this
log read the fixes as large because the turn-8 bank, rewritten on the new build, shared only 5 of 2,000 positions
with the old one; that was a comparison of the two banks row by row** (rows are stored in collection order, so
one game that changes or no longer reaches turn 8 shifts every later row), **not the rules**: matched by seed,
83% of the turn-8 positions are identical. K1 uses the rewritten bank and is not comparable with R221's and R222's. The arm trains on the fixed
rules from 20,000M and its control, the base's same windows, trained on the old ones.

**Relaunched 2026-12-09 16:15 UTC on the fixed build** (owner: "Lets rerun it, on correct features"), folder
`..._20261209_161457`, the run of record: the base's 20,000M state and the base's feature set -- no
`coup_loss_slot`, so slot 7 reads as the base trained on it -- the same command and the same diff against the
base. The first folder (`..._122827`, 120M on the mis-read slot) is void; the paragraph below is from it. K1
uses a bank rewritten on this build, identical by seed to the one R221 and R222 were read on.

**The run of record, its first 45M beside the base's:** no KL stop, no alert. On the policy rows (33.2% of the
rows) per-update KL 0.00055 / 0.00055 against the base's 0.00036, clip fraction 2.34% against 1.44%; value loss
0.045 against 0.085 (cut returns); entropy at temperature 1 0.844 (the base 0.879), as sampled 0.439. By the draw
of the turn a game ended in (entropy at 1 / as sampled, the US's win rate, DEFCON 1 own / opponent's decision /
headline): nobody 0.852 / 0.246, 48.8%, 2.2 / 4.1 / 1.6%; the US explores 0.838 / 0.538, 40.8%, 7.4 / 5.3 / 1.4%;
the USSR explores 0.844 / 0.533, 58.5%, 9.1 / 7.3 / 1.4%. Within noise of the void launch's same check.

**Continued in place from 20,490.6M on a faster cut** (owner's request to the running session): the park rows
are read once a rollout on the device instead of twice a step through the host (28% of the rollout's time). The
cut values agree to 5e-4 (4e-7 in full precision), the run is bit for bit the same with the cut off, flags and
learning rate unchanged; 90.8k steps a second from then on, value loss and clip fraction continuous across the
stop.

**First read, 20,800M: level greedy, and its sampled play better than the base's.** SWA of 20,720-20,800M
against the base's same window, the values read at the "nobody" inputs:

| | R223 | R221 | R222 | the base |
|:---|---:|---:|---:|---:|
| greedy head to head, 2,000 deals a side | **49.0%** (as US 49.1, as USSR 49.0; against the base's own seat balance -0.3 / -1.6) | 49.5% | 47.7% | |
| J1's best / B6's soup | 67.8% / 62.4% | 68.6% / 61.3% | 67.1% / 61.1% | 70.4% / 61.8% |
| K1, 2,000 turn-8 positions | 49.3% ± 0.5 | 50.6% | 49.7% | |
| both sampling at 1 | **53.0%** (as US 53.6, as USSR 52.4; against the base's balance at 1 +6.4 / -0.9) | 36.3% | | |
| the base greedy against it sampling at 1 (the base against its own sampling 76.1%) | 71.8% | 84.2% | | |
| it greedy against the base sampling at 1 | 73.0% | 75.1% | | |
| K6 at 1, greedy against its own sampling | 71.2% | 83.0% | | 76.1% |
| both sampling at 0.3 | 48.5% (as US 49.8, as USSR 47.2; against the base's balance at 0.3 +1.0 / -4.0) | | 47.0% | |
| K6 at 0.3 | 50.2% | | 50.2% | 51.6% |

DEFCON 1 by loser, sampling at 1: R223's sampling side 10.2% / 19.9% (US / USSR) of its games against a greedy
opponent, the base's 11.6% / 17.5% -- level, not R221's doubling. Entropy by draw steady (nobody 0.835 at 1 and
0.242 as sampled; explorer turns 0.82 to 0.83 and 0.52 to 0.53), no alert. The logits (turn-8 bank; standard
deviation and top-two gap, US | USSR): 2.44 and 1.88 | 2.37 and 1.77 against the base's 2.23 and 1.79 | 2.23 and
1.69. The rules check that came with the read: the base's greedy self-play on the same seeds on the pre-rebase
build and this one has the same wins by seat, draws and average length; the endings differ by the new headline
label and by 4 games of the China Card rule.

* **Greedy it is a point under the base, within the matches' error** (± 0.8), 2.6 under against J1's best, 0.6
  over against the soup; level from turn 8.
* **Its temperature-1 play is the first of the three arms to gain: +3 against the base with both sampling, and 4
  points harder for a greedy opponent to beat.** The policy is taught only from its exploring rows, judged by
  sharp play after the turn; its temperature-1 distribution has tightened (a wider logit spread, K6's gap 5
  points narrower) without the tail R221 lost.

**Second read, 21,600M: a point under the base again; the stop rule not met.** SWA of 21,520-21,600M:

| | R223 at 21,600M | at 20,800M | the base |
|:---|---:|---:|---:|
| greedy head to head, 2,000 deals a side | **48.9%** (as US 49.0, as USSR 48.8; against the base's own seat balance -1.1 / -1.1) | 49.0% | |
| J1's best / B6's soup | 67.4% / 64.0% | 67.8% / 62.4% | 69.6% / 63.9% |
| K1, 2,000 turn-8 positions | 49.8% ± 0.5 | 49.3% | |
| both sampling at 1 | 50.6% (against the base's balance at 1 -0.6 / +1.8) | 53.0% | |
| the base greedy against it sampling at 1 (the base against its own 75.3%) | 73.3% | 71.8% | |
| K6 at 1 | 69.8% | 71.2% | 75.3% |
| both sampling at 0.3 | 48.6% (against the base's balance at 0.3 -2.1 / -0.7) | 48.5% | |
| K6 at 0.3 | 52.5% | 50.2% | 50.8% |

Entropy by draw unchanged from the start (nobody 0.830 at 1 and 0.241 as sampled; explorer turns 0.82 and 0.52
to 0.53); the logits' spread level with the base's now (2.40 | 2.21 against 2.38 | 2.27). DEFCON 1 when sampling
level with the base. **Greedy 49.0% then 48.9%: about a point under the base at both reads, each within one and
a half standard errors, 2 points under against J1's best, level against the soup and from turn 8.** The gain in
sampled play at 1 is smaller than at the first read (+0.6 against +3.0 with both sampling; 2 points harder for
greedy play to beat against 4). It runs on to 22,400M.

**Final read, 22,400M: level with the base; the plan's bars not met.** SWA of 22,320-22,400M:

| | 20,800M | 21,600M | 22,400M | the base at 22,400M |
|:---|---:|---:|---:|---:|
| greedy head to head against the base, 2,000 deals a side | 49.0% | 48.9% | **49.9%** (as US 49.0, as USSR 50.9; against the base's own seat balance +0.6 / -0.7) | |
| J1's best | 67.8% | 67.4% | 69.0% | 69.4% |
| B6's soup | 62.4% | 64.0% | 62.3% | 61.1% |
| K1, 2,000 turn-8 positions | 49.3% | 49.8% | 50.2% ± 0.5 | |
| both sampling at 1, against the base's own balance there | +3.0 | +0.6 | +1.8 (51.8%; as US +4.5, as USSR -0.9) | |
| the base greedy against it sampling at 1, under the base against its own | -4.3 | -2.0 | -1.9 | |
| K6 at 1 | 71.2% | 69.8% | 72.0% | 74.7% |
| both sampling at 0.3 | 48.5% | 48.6% | 49.4% | |

Entropy by draw flat through the run (nobody 0.839 at 1 and 0.243 as sampled at the end, 0.872 and 0.251 at the
start; explorer turns 0.83 and 0.53), no alert. The trainer ended at its last step.

**How it plays** (2,000 greedy self-play games of each 22,320-22,400M SWA on the same deals, a session probe):
endings as the base's (final scoring 34.9% against 35.9%, 20 VP 40.7% against 41.5%, Wargames 14.6% against
14.8%, Europe Control 2.0% against 1.9%); in Europe the US holds a little more and the USSR a little less
(battlegrounds at turn 10: US 2.04 against 1.86, USSR 2.47 against 2.61; the USSR holding four or more 14.4%
against 17.2%).

* **Exploring windows keep greedy strength level with the base over 2,400M** (49.0%, 48.9%, 49.9%; K1 49.3%,
  49.8%, 50.2%) **while the policy learns from a third of the rows, and keep the temperature-1 play at or above
  the base's**, where the pair arms lost 9 to 14 points of it. The plan's bars to continue (52% greedy or on K1)
  are not met.
* **None of the four ways of training on sharper play raised greedy strength from the base's 20,000M state in
  2,400M**: pairs with the zero-avoiding term everywhere 44.7% (stopped), pairs with it on temperature-1 rows
  49.5% and 50.8%, all games sharp with no such term 47.7% and 46.5%, exploring windows with the turn cut 49.0%,
  48.9% and 49.9%.

**Under search it is behind the base** (owner's request, 2026-12-10). Both 22,320-22,400M SWAs under Ames' root,
1,000 deals a side: R223 **47.2%** (as US 47.3, as USSR 47.1; 23 drawn; standard error 1.1) -- 2.8 points under
even, 2.5 standard errors, where the raw networks are level (49.9%). No ending stands out among its losses.

Is its critic the worse leaf evaluator? Not by what it predicts on the played path (a session probe: 800 greedy
self-play games of each network, both critics read at every decision with a choice against the game's result for
the mover):

| | the base's games: the base's critic / R223's | R223's games: the base's critic / R223's |
|:---|---:|---:|
| squared error, all turns (win-probability units) | 0.1568 / 0.1565 | 0.1525 / 0.1528 |
| correlation with the result, all turns | 0.598 / 0.599 | 0.618 / 0.616 |
| turns 1-3 / 4-7 / 8-10, R223's critic's error less the base's | -0.0005 / +0.0002 / -0.0008 | +0.0001 / +0.0005 / -0.0002 |

The two critics correlate 0.996 and differ by 2.0 points of win probability on average; R223's readings are a
little more spread (standard deviation 0.580 against 0.563). On the positions greedy play reaches they predict
the result equally well, so the search's loss is not in the critic's accuracy there. What is left -- the critic
off that path (after a candidate's first move), the four candidates the tighter policy offers, or chance at 2.5
standard errors on one match -- is not separated.

**(The void first launch) its first 45M beside the base's:** no KL stop, no alert. On the policy rows (33.2% of the rows) per-update KL
0.00055 / 0.00054 against the base's 0.00036 on all its rows, clip fraction 2.34% against 1.44%; value loss 0.045
against 0.085; entropy at temperature 1 0.840 (the base 0.879), as sampled 0.437. By the draw of the turn a game
ended in (entropy at 1 / as sampled, the US's win rate, DEFCON 1 endings own / opponent's decision / headline):
nobody 0.847 / 0.246, 48.5%, 2.1 / 4.2 / 1.5%; the US explores 0.833 / 0.534, 39.9%, 7.6 / 5.6 / 1.4%; the USSR
explores 0.840 / 0.533, 57.9%, 8.6 / 7.3 / 1.3%. The explorer loses the turns the game ends in by about nine
points, and its own-decision DEFCON endings are four times a nobody turn's.

## Exploring windows from the base's 10,400M state, `E9-A48-R219-S45@10400M+R223` (launched 2026-12-10)

Owner's go: the same recipe from an early state, since every late branch has ended level. The base's 10,400M
resume state, R223's command and the base's feature set, alone, to 12,800M; the learning rate at the schedule's
floor, 1e-4, as the base's there. The control is the base's own continuation; the scale is the base's own gain
over these steps, 51.3% for its 12,720-12,800M SWA against its 10,320-10,400M SWA (greedy, 2,000 deals a side).

**Its first 45M beside the base's:** no KL stop, no alert. On the policy rows (33.2%) per-update KL 0.00052
against the base's 0.00035, clip fraction 2.23% against 1.38%; value loss 0.045 against 0.085; entropy at
temperature 1 0.845 (the base 0.881), as sampled 0.438. By draw as at 20,000M: the explorer wins 40% and 43% of
the games that end in its turn. Reads at 11,200M, 12,000M and 12,800M.

**First read, 11,200M: the same picture as from 20,000M.** SWA of 11,120-11,200M against the base's same window:

| | the arm from 10,400M at +800M | R223 from 20,000M at +800M |
|:---|---:|---:|
| greedy head to head against the base, 2,000 deals a side | **49.1%** (as US 48.6, as USSR 49.6; against the base's own seat balance -0.4 / -1.4) | 49.0% |
| J1's best, under the base's score | -3.2 (62.3% against 65.5%) | -2.6 |
| B6's soup, against the base's score | -0.7 (57.5% against 58.2%) | +0.6 |
| K1, 2,000 turn-8 positions | 49.5% ± 0.5 | 49.3% |
| both sampling at 1, against the base's own balance there | +2.7 (52.7%) | +3.0 |
| K6 at 1, the arm / the base | 70.8% / 74.3% | 71.2% / 76.1% |

Entropy by draw steady, no alert; DEFCON 1 when sampling level with the base's.

**Second read, 12,000M: a point under the base again; the stop rule not met.** SWA of 11,920-12,000M: greedy
head to head **49.0%** (as US 47.7, as USSR 50.2; against the base's own seat balance -1.4 / -0.7); at equal
policy data (the base's 10,880-10,960M) 50.6%; J1's best 65.4% (the base 65.6%); B6's soup 58.4% (58.3%); K1
48.8% ± 0.5; both sampling at 1, +2.1 against the base's balance there (52.1%); K6 at 1 72.2% (the base 75.7%).
Entropy by draw steady, no alert. The series, equal compute / equal policy data / sampled at 1: 49.1% / 50.4% /
+2.7 at 11,200M, 49.0% / 50.6% / +2.1 at 12,000M.

**Final read, 12,800M: a point and a half under the base at equal compute, level at equal policy data.** SWA of
12,720-12,800M:

| | 11,200M | 12,000M | 12,800M |
|:---|---:|---:|---:|
| greedy head to head against the base's same window (equal compute) | 49.1% | 49.0% | **48.5%** (against the base's own seat balance -1.6 / -1.3) |
| against the base with the same policy data | 50.4% | 50.6% | **50.1%** |
| J1's best, against the base's score | -3.2 | -0.2 | -2.6 (64.3% against 66.9%) |
| B6's soup, against the base's score | -0.7 | +0.1 | -0.6 |
| K1, 2,000 turn-8 positions | 49.5% | 48.8% | 50.1% ± 0.5 |
| both sampling at 1, against the base's own balance there | +2.7 | +2.1 | +2.4 |
| K6 at 1, the arm / the base | 70.8% / 74.3% | 72.2% / 75.7% | 70.2% / 74.8% |

Entropy by draw flat throughout, no alert. Over the span the base itself gains 1.3 points. **From 10,400M the
recipe does what it did from 20,000M**: at equal compute it ends a point to a point and a half under the base,
which is about the base's own gain over the span; row for row of policy data it learns as much as the base
does; and its sampled play is two to three points better. Starting earlier changes nothing.

**At equal policy data, not only equal compute** (owner's request). The arm's policy learns from 33.2% of its
rows, so at a step it has had the policy data the base had a third of the way there from the branch; the arm
against the base's SWA nearest that point, greedy, 2,000 deals a side:

| the arm | at equal compute | at equal policy data (the base's window) |
|:---|---:|---:|
| R223 from 20,000M, at 20,800M | 49.0% | 49.3% (20,160-20,240M) |
| at 21,600M | 48.9% | 49.6% (20,480-20,560M) |
| at 22,400M | 49.9% | 49.3% (20,720-20,800M) |
| from 10,400M, at 11,200M | 49.1% | 50.4% (10,560-10,640M) |

The two footings give the same answer, level, because the base itself moves little over these spans.

## The Europe Control specialists against the base (change 2; launched 2026-12-10)

Owner's go ("lets try Europe specialist again"). One seat's network alone, started from the base's own 20,000M
network for that seat, against the base's 19,920-20,000M SWA played greedy, paid only for Europe Control wins;
400M each; the flags from the last healthy specialist (R186's), the base's feature set. The US one is
`E9-A48-R219-S45@20000M+A49-R224`, the USSR one `...+A49-R186` (started an hour later after a failed launch).

**The US specialist: a quarter of its games won by Europe Control.** 1,000 games as the US against the base:

| | +100M | +400M | the base's own US in self-play |
|:---|---:|---:|---:|
| games won by Europe Control | 5.1% | **25.1%** | 0.2% |
| its overall score | 45.6% | 40.1% | about 49% |
| its mean VP | -1.66 | -2.83 | |

Of the 251 Europe Control wins at +400M, 168 come during the game -- by turn: 2: 7, 3: 28, 4: 17, 5: 21, 6: 17,
7: 21, 8: 19, 9: 17, 10: 21 -- and 83 at final scoring. Its other endings: lost by 20 VP 368, lost at final
scoring 123, lost by Wargames 88, won at final scoring 60, won by 20 VP 28. In its training games the Europe
Control share rose 0.4%, 1.2%, 9.3%, 13.9%, 14.9%, 15.5%, 16.5%, 20.3% by 50M steps, its overall win rate
sliding from 33.9% to 31.8%.

* **The base's USSR can be beaten by Europe Control in one game in four by a US that plays for nothing else**,
  at a cost to that US of about 9 points of overall score; 35 of the wins come by turn 3. No fallback reward was
  needed: the rate left zero by 100M.

**How the base's USSR loses Europe** (the 168 Controls won during the game, from the 1,000-game log):

| | |
|:---|---:|
| the USSR controls none of Europe's five battlegrounds a turn before the Control | 111 of 168 (one 38, two 17, three 2) |
| the US holds, a turn before: France / Italy / West Germany / Poland / East Germany | 142 / 163 / 105 / 80 / 93 |
| the first USSR battleground to fall: to US influence bought with Ops | 115 (East Germany 97 of them) |
| -- to an Event | 51 (East European Unrest 36: headlined by the US 24, played by the USSR itself 11) |
| -- to a coup / to a realignment | 2 (Italy, turn 1 at DEFCON 5) / 0 |
| East Germany first lost in turn 1 / turn 2 | 91 / 43 |
| Poland first lost in turn 1 / 2 / 3 | 54 / 34 / 25 |

The USSR often retakes them (Poland falls more than once in 52 games, East Germany in 42). **The base as the USSR
loses Eastern Europe early and mostly to plain influence: the US buys into East Germany in turns 1 and 2** -- no
coups and no realignments -- with East European Unrest the main Event. Its setup leaves East Germany at its
starting three in 82% of games ([`E9_base_openings.md`](E9_base_openings.md)).

**The same specialist against R185's network** (Ames' network, raw, greedy; 1,000 games; never trained against
it): Europe Control wins **24.8%**, score 38.2%, 145 during the game (turns 1 to 3: 2, 13, 37) and 103 at final
scoring. The hole is not the clean base's alone. Not measured: against Ames under search.

**The USSR specialist at +100M: a third of its games won by Europe Control.** 1,000 games as the USSR against
the base: Europe Control wins **33.1%** (the base's own USSR about 1.9%), score 42.9%, mean VP -1.47; 272 during
the game -- by turn 2: 14, 3: 54, 4: 22, 5: 22, 6: 23, 7: 43, 8: 33, 9: 44, 10: 17 -- and 59 at final scoring.
Its other endings: lost by 20 VP 282, lost at final scoring 131, lost by Wargames 72, lost by its own DEFCON 1
58. In training the Europe Control share was 14.9% in the first 50M.

**The USSR specialist at +400M: 34.7%.** 1,000 games: Europe Control wins **34.7%**, score 41.5%, mean VP -1.74;
288 during the game (turns 1 to 3: 1, 14, 53; then 26 to 37 a turn) and 59 at final scoring; lost by its own
DEFCON 1 in 53 games. In training the share levelled near 31% from 300M.

| specialist against the base, 400M each | Europe Control wins | the base's own rate in that seat | its overall score |
|:---|---:|---:|---:|
| as the US (R224) | 25.1% | 0.2% | 40.1% |
| as the USSR (R186) | 34.7% | 1.9% | 41.5% |

**K3's first reading: the base loses to Europe Control in a quarter to a third of its games against a seat that
plays for nothing else and is 8 to 10 points weaker than it otherwise.** The same size as on the old line: R185's
US lost to two such USSR specialists in 34% of games before P49c's absorption
([`P49c_absorption_R193.md`](P49c_absorption_R193.md)), which brought that to 19-21% and a fresh specialist's to
21.9%, without moving its play on people's positions.

**Does the search close it? Partly** (owner's request). Each specialist, raw and greedy in its seat, against
Ames -- R185's 19,920-20,000M SWA under its exact root -- 1,000 games each:

| the specialist | against the base | against R185's network, raw | against Ames (searched) |
|:---|---:|---:|---:|
| as the US: Europe Control wins / its score | 25.1% / 40.1% | 24.8% / 38.2% | **14.2%** / 22.7% |
| as the USSR: Europe Control wins / its score | 34.7% / 41.5% | 32.0% / 40.8% | **19.6%** / 23.9% |

Against Ames the Controls still come early (US specialist: 19 by turn 3, 70 in turns 4 to 10, 51 at final
scoring; USSR: 34 by turn 3, 122 after, 40 at final scoring). **The search takes about 40% off the specialists'
Europe Control wins and beats them three games in four, and Ames still loses a sixth (as the USSR) to a fifth
(as the US) of its games to Europe Control** against a raw network that plays for nothing else -- where it loses
1 to 2% that way to itself and 2.5% to people on the site.

**Both seats' specialists as one run, `E9-A48-R219-S45@20000M+R225`** (owner, 2026-12-10: one network with a
specialist on each side; R186's recipe without the seat lock, each side on its own learner rows, 800M from the
base's 20,000M state). At +200M, about 100M a side, each seat against the base, 1,000 games: as the US 13.8%
Europe Control wins (score 40.3%; 103 of the 138 at final scoring), as the USSR 30.1% (score 38.1%; 67 by turn
3). The single-seat specialists at their +100M: 5.1% and 33.1%. On the same course a side.

**R225 at its end, 20,800M:** as the US **25.4%** Europe Control wins against the base (score 37.6%; 34 by turn
3, 139 in turns 4 to 10, 81 at final scoring), as the USSR **39.1%** (score 44.5%; 87 by turn 3). The single-seat
specialists ended at 25.1% and 34.7%: one run for both seats does as well.

## The recovery experiment, `E9-A48-R219-S45@20000M+R225@20800M+R219` (started 2026-12-10)

Owner's question: take a network trained for Europe Control for a while and tune it on self-play -- does it
recover its strength, and does it forget Europe? From R225's end, the base's own recipe (ordinary self-play and
reward) for 2,400M, read at +0, +100M, +400M, +800M, +1,600M and +2,400M.

**The starting point's own play** (R225's 20,720-20,800M SWA against itself, 1,000 greedy games, a session
probe), beside the base against itself:

| | the specialist against itself (+0) | the base against itself |
|:---|---:|---:|
| the US's setup: West Germany / France / Italy, mean points | 2.05 / 3.11 / 2.56 | 1.33 / 3.54 / 2.67 |
| the USSR's setup: Poland / East Germany added | 4.85 / 0.94 (Poland 5, East Germany 1 in 89.7%) | 5.27 / 0.18 |
| the USSR's first action round: a coup / its first target Italy | 55.6% / 53.7% | 45.6% / Iran first |
| West Germany at the start of turn 4: influence US / USSR; controlled by | 5.20 / 6.02; 26% / 45% | 3.63 / 1.60; 56% / 16% |
| France at the start of turn 4 | 5.77 / 6.03; 39% / 44% | 4.02 / 1.77; 72% / 13% |
| Italy at the start of turn 4 | 3.31 / 2.85; 56% / 38% | 3.17 / 1.22; 80% / 16% |
| East Germany at the start of turn 4 | 0.84 / 4.74; 5% / 88% | 0.03 / 4.29; 0% / 96% |

Against itself the specialist fights for Western Europe from the first action round: eleven points of influence
in West Germany and twelve in France by turn 4, against five and six in the base's games.

Launched 2026-12-10 21:46 UTC to 23,200M; against the base only the start state differs. In the GPU run before
it the critic re-calibrated within a few updates (value loss 0.049 rising to 0.116 at the fifth, then 0.089, the
base's level; no KL stop) and the entropy went from 0.44 to 0.84 in 8M steps.

**The reads** (SWA of the last 80M; greedy; the base is its 19,920-20,000M SWA, whose own seat balance is US
51.6 / USSR 48.4):

| | +0 (the specialist) | +100M | +400M | +800M | the base itself |
|:---|---:|---:|---:|---:|---:|
| **strength:** head to head against the base, 2,000 deals a side (as US / as USSR) | 43.5% (42.0 / 45.0) | 47.3% (47.4 / 47.2) | 50.6% (49.2 / 52.0) | 50.2% (48.8 / 51.6) | |
| J1's best / B6's soup | 61.2% / 57.0% | 67.5% / 60.1% | 68.6% / 62.3% | 67.5% / 61.9% | |
| K1, 2,000 turn-8 positions | 44.6% | 48.8% | 50.6% | 50.0% | |
| **Europe:** its Europe Control wins against the base, as US / as USSR | 26.2% / 37.5% | 1.8% / 9.5% | 0.8% / 4.1% | 0.4% / 4.1% | 0.2% / 1.9% |
| the US specialist (R224) winning by Europe Control against its USSR | 4.9% | 17.6% | 21.9% | 23.5% | 25.1% |
| the USSR specialist (R186) winning by Europe Control against its US | 33.2% | 28.6% | 33.2% | 32.0% | 34.7% |
| its own greedy self-play ending by Europe Control | 40.2% | 4.9% | 2.0% | 3.5% | about 2% |
| **its own play:** the US's setup in West Germany, mean points | 2.05 | 1.96 | 1.64 | 1.66 | 1.33 |
| the US sets up nothing in West Germany among its ten commonest setups | 2.9% | 12.0% | 14.3% | 21.2% | 27.2% |
| the USSR's setup: Poland 5, East Germany 1 / Poland 6 / Poland 3, Yugoslavia 3 | 87.9% / 0% / 0.9% | 79.8% / 4.8% / 8.8% | 41.9% / 9.3% / 37.2% | 51.2% / 4.5% / 32.6% | 18.1% / 56.5% / 15.9% |
| the USSR coups Italy in its first action round | 53.7% | 18.8% | 15.0% | 15.3% | about 6% |
| West Germany at the start of turn 4, influence US / USSR | 5.20 / 6.02 | 4.41 / 1.88 | 3.97 / 2.04 | 3.77 / 1.61 | 3.63 / 1.60 |
| France at the start of turn 4, influence US / USSR | 5.77 / 6.03 | 4.09 / 2.17 | 4.15 / 2.16 | 4.11 / 2.12 | 4.02 / 1.77 |

At the start it is 6.5 points under the base, its USSR already closed to the US specialist (4.9% against 25.1%;
it takes Europe Control from that specialist in 305 games of 1,000) and its US as open to the USSR specialist
as the base's.

**+100M: most of the lost strength back, and most of the Europe habit gone.** In 100M steps of ordinary
self-play it recovers 4 of the 6.5 points (43.5% to 47.3%; K1 44.6% to 48.8%) and stops winning by Europe
Control (as the US 26.2% to 1.8%, as the USSR 37.5% to 9.5%; 40.2% to 4.9% of its own games). Its USSR, closed
to the US specialist at the start, is half open again (4.9% to 17.6%, the base 25.1%). What stays so far is the
setup -- West Germany for the US, an extra point in East Germany for the USSR -- while the fight for Western
Europe after it is gone: the turn-1 coup of Italy falls from 54% to 19% of games and the influence in West
Germany and France by turn 4 is back near the base's.

**+400M: back at the base's strength, and the Europe play gone.** Level on every strength read (50.6% head to
head, K1 50.6%, J1's best 68.6%, B6's soup 62.3%). It wins by Europe Control as rarely as the base does (0.8% and
4.1% against it; 2.0% of its own games), and the two specialists beat it almost as often as they beat the base
(21.9% and 33.2% against 25.1% and 34.7%). The setups are drifting back more slowly: the USSR's extra point in
East Germany from 88% to 42% of games (the base 18%), with Yugoslavia 3 now in 37% -- more than the base's 16%;
the US's West Germany from 2.05 to 1.64 points (the base 1.33).

**+800M: flat since +400M.** Strength at the base's (50.2%, K1 50.0%), its own Europe Control wins at the base's
rates, the specialists beating it 23.5% and 32.0% of the time against the base's 25.1% and 34.7%. The play in
Western Europe by turn 4 is the base's again. The setups have stopped moving somewhere between the two: the
USSR keeps the extra point in East Germany in half its games and all but drops Poland 6 (4.5%, the base 56.5%).

**Stopped at 21,881.9M (owner, 2026-12-11)**, after the +800M read; the +1,600M and +2,400M reads were not
taken. Folder and states kept. **The answer to the owner's two questions: yes and yes.** A network trained for
Europe Control for 400M a side and then tuned on ordinary self-play is back at the base's strength within 400M
(43.5%, 47.3%, 50.6%, 50.2% against the base at +0, +100M, +400M, +800M) and has by then given up the Europe
play -- its own Europe Control wins (26% and 38% of games against the base, to under 1% and 4%), the fight for
West Germany and France after the setup, and nearly all of the hardening against the specialists (which beat it
23.5% and 32.0% of the time at +800M, the base 25.1% and 34.7%). What self-play leaves in place is what costs
nothing against itself: part of the setups.

Six replays with the full trace are in `data/replays/` as
`p64_ec_us_exploiter_vs_base_EC_{turn2_seed10132, turn3_seed10054, turn5_seed10223, turn6_seed10197,
final_scoring_seed10036, final_scoring_seed10048}.tslog.json`.

## The sampled headline costs the searched player 3.4 points (2026-12-08)

Owner's question: does the searched player need a random headline? `:hlsample` on the agent string: at a
headline the root still runs and the card played is drawn from the network's own policy at temperature 1; every
other decision is the root's, and each headline logs both picks. R185's 19,920-20,000M SWA under Ames' root
against the same player with the sampled headline, 1,000 deals a side (GPU, 3.0 h;
`data/reports/p64_headline_sample/`).

| | |
|:---|---:|
| the sampled-headline player | **46.6%** (915 / 1,050 / 35 drawn; as US 45.4, as USSR 47.9; standard error 1.1) |
| headlines where the sampled card is not the root's | 24.8% (as US 23.7, as USSR 25.9); turn 1 13.9%, turns 2-5 20 to 26%, turns 6-9 27 to 31% |
| the network's probability of the sampled card where they differ | 0.40 |
| Defectors as the US headline: the root's pick / the sampled card / both | 656 / 685 / 550 |

* **Sampling the headline costs about 3.4 points against the root's own pick**, three standard errors. The
  searched player keeps its pick; in the exploring-window arm the headline follows the turn's draw.
* **What the match cannot show:** the opponent here is the same network and does not adapt to a predictable
  headline, so the cost of sampling is measured and its benefit against a player who reads the headline is not.
* Not available: the split by whether the first three headlines differed (the per-headline log does not identify
  the game across seats).

## Replays of the base's sampled play ending at DEFCON 1 (owner's check, 2026-12-08)

The base's 21,520-21,600M SWA against itself at temperature 1 (`tools/play_match.py`, full trace): 49 games
played, 10 ended at DEFCON 1, six kept in `data/replays/` as `base21600M_sampled_defcon1_seed<n>.tslog.json`.
Read from their last decisions:

| seed | loser, when | what it did | the policy's probability of it |
|:---|:---|:---|---:|
| 123 | USSR, turn 8 | couped Angola (a battleground) at DEFCON 2 with Terrorism | the target 0.16% (Saharan States 88%); the coup 14% |
| 211 | USSR, turn 10 | couped Nigeria at DEFCON 2 | the target 0.8% (Colombia 86%) |
| 214 | US, turn 6 headline | couped Mexico at DEFCON 2 | the target 0.04% (Uruguay 99.7%) |
| 221 | USSR, turn 10 | played Grain Sales to Soviets at DEFCON 2; the US couped a battleground with the card it took | the card 4.5% |
| 223 | US, turn 4 | played "Lone Gunman" at DEFCON 2; the USSR couped a battleground with its Op | the card 7.6% |
| 226 | USSR, turn 9 | played Star Wars at DEFCON 2; the US took a DEFCON-lowering event from the discards | the card 11% |

* **Two kinds.** Three are a battleground drawn from the far tail of a coup's target list (under 1%). Three are
  a card whose event hands the opponent the kill, played with 5 to 11% -- not a tail; the opponent then takes the
  kill with nearly all its probability.
* The engine files the second kind's endings as "DEFCON 1 (opponent decision)" when the opponent makes the last
  choice (seeds 221, 223): counts of "own decision" alone leave those out.

The three coups in full (the policy's probability of the coup, of all battleground targets together given the
coup, and the critic's win probability for the mover before it): seed 123 14.1%, 1.37% over 11 battlegrounds of
16 targets, 6%; seed 211 75.6%, 8.0% over 10 of 17, 0.3% (the last action round of turn 10); seed 214 63.1%,
0.26% over 5 of 6 (Uruguay, the one safe target, 99.74%), 65%. The policy knows the battlegrounds are fatal
where the game is still open (214), and spreads onto them where it is already lost (211): **a count of suicides
overstates their cost**, which is to be read in value lost, not in endings.

### What the suicides cost: the loser's own critic before the fatal play (owner's request, 2026-12-08)

4,000 games of the base's 21,520-21,600M SWA against itself at temperature 1 (a session probe on the CPU). 758
(18.9%) end at DEFCON 1 -- 438 filed as the loser's own decision, 320 as the opponent's; the US loses 298, the
USSR 460. **Forced** (the card played is one of the audit's DEFCON-suicide cards and the hand held no card
outside them, `ai.eval.blunders.defcon_suicide_cards`): 15. **Unforced: 743, 18.6% of the games.** The value is
the loser's win probability by its own critic at the start of its final play (its card choice; before the mode
and the target).

| the loser's win probability before | unforced suicides | share |
|:---|---:|---:|
| under 2% | 363 | 48.9% |
| 2 to 10% | 159 | 21.4% |
| 10 to 30% | 91 | 12.2% |
| 30 to 50% | 48 | 6.5% |
| 50 to 70% | 39 | 5.2% |
| 70 to 90% | 32 | 4.3% |
| 90% or more | 11 | 1.5% |

| | games | mean / median win probability before | win probability thrown away, per game played |
|:---|---:|---:|---:|
| all unforced | 743 | 14.0% / 2.2% | 2.61 points |
| the loser made the last move itself | 471 | 12.5% / 1.8% | 1.48 |
| the opponent finished it | 272 | 16.6% / 2.9% | 1.13 |
| the US lost | 289 | 18.3% / 4.6% | 1.32 |
| the USSR lost | 454 | 11.3% / 1.2% | 1.29 |

* **Seven in ten are thrown from positions already under 10%, half from under 2%.** In 18.6% of sampled games a
  side ends the game this way, and what it gives up is 2.6 points of win probability a game -- about 1.3 points a
  side. The counts overstate the cost about sevenfold.
* **One in nine (82 games, 2.0% of all games) is thrown from a position over 50%**, and those carry most of the
  cost.
* The fatal move is usually not a far tail: the policy's probability of the loser's last chosen move has a
  median of 6%, and where the opponent finishes it 27% (the loser's last choice there is the card or its mode).
  Among the suicides from the best positions are headlines of Missile Envy played with up to 98% -- a gamble on
  the opponent's hand that greedy play makes too, not a sampling accident.
* By turn: 74 in turns 1-3, 240 in 4-7, 429 in 8-10; 69 in a headline.
* **A headline of Missile Envy against an unrevealed headline is not a deliberate suicide** (owner, 2026-12-08):
  30 of the 743 are that (the card's probability there has a median of 58%; mean win probability before 37%;
  0.28 of the 2.61 points). Without them: 713 games (17.8%), mean 13.1%, median 1.9%, 2.33 points a game, 71
  from a position over 50%. The ending's classification is to be corrected by the running session. The other 39
  headline endings (Lone Gunman 11, Summit 6, Duck and Cover 6, others) are not separated by whether they
  depended on the unrevealed headline.
* Limits: the critic is the base's own, trained on this sampled play; a low value before the play can already
  contain a hand that will have to give DEFCON away later, which the "forced" test (this play only) does not see.
  The earlier attribution of R221's sampled deficit to suicides "7 to 9 of the 14 points" was made from counts
  and is an upper bound by this reading.

### What the zero-avoiding term sets (a calculation, owner's question, 2026-12-08)

The term is `coef * KL(uniform || pi)` over a row's legal moves; the surrogate's advantages are normalised to
standard deviation 1 a side, and their raw standard deviation at the base's 20,000M is 0.193 in value units, 9.64
points of win probability. On one decision the update's stationary point is `pi(a) = coef / (n * (mu - A(a)))`,
so for a move worse than the best by d points among n legal moves

**p(a worse move) ~ coef * sigma / (n * d) = 9.64% / (n * d) at the base's 0.01** -- about 0.96% for one of
ten moves a point worse, 0.1% for one ten points worse.

Total probability on the worse moves, ten legal moves, each worse by d points (session script; the columns are
the base, the base's policy played at 0.3, a coefficient of 0.003, and the term's two forms on rows sampled at
0.3):

| d (points) | base, sampled at 1 | the same policy at 0.3 | 0.003, at 1 | on the played distribution (C; D is the 0.003 column): played / at 1 | on the temperature-1 distribution (R220's form): played / at 1 |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 67% | 6.0% | 25% | 67% / 85% | 6.8% / 68% |
| 0.5 | 17% | 0.003% | 5.2% | 17% / 74% | 1.9% / 59% |
| 1 | 8.6% | 0.0002% | 2.6% | 8.6% / 70% | 1.0% / 54% |
| 5 | 1.7% | ~0 | 0.52% | 1.7% / 58% | 0.27% / 44% |
| 10 | 0.87% | ~0 | 0.26% | 0.87% / 53% | 0.15% / 40% |
| 65 | 0.13% | ~0 | 0.04% | 0.13% / 39% | 0.03% / 28% |

The number of legal moves hardly matters to the total (at d = 1: 6.2% with three moves, 9.4% with forty), since
each move's share falls as 1 / n.

* **It agrees with the replays' fatal targets** (predicted against seen, per battleground): seed 214, six
  targets and 65 points to lose, 0.025% against 0.04 to 0.07%; seed 123, sixteen and 6 points, 0.10% against 0.05
  to 0.19%; seed 211, seventeen and 0.3 points, 1.8% against 0.3 to 1.6%. The suicides from lost positions are
  what the term asks for: a move's probability is in inverse proportion to what it costs.
* **A move's push is small, the sum is not:** sampling at 1 gives up `coef * sigma * (n - 1) / n`, about 0.09
  points of win probability, at every decision whatever the gaps. Over the 200 to 250 decisions with a choice
  that a side makes in a game that is of the order of 20 points -- the size of K6's gap (greedy 75% against the
  same policy sampled). A rough agreement, not a measurement.
* **Played at 0.3, the base's policy explores only near-ties:** a move 0.1 point worse keeps about 6% in
  total, one half a point worse 0.003%.
* **On rows sampled at 0.3:** with the term on the played distribution, the played spread goes back to the
  base's column and the temperature-1 distribution becomes very flat; with the term on the temperature-1
  distribution (R220), the played tail is about an eighth of the base's and the temperature-1 distribution
  flattens toward half its mass on worse moves -- the flattening R220 showed; with no term (the check now
  running) nothing holds a worse move's probability up, and one already under a percent at 1 is in effect never
  played at 0.3, so it is neither tried nor corrected.

**The DEFCON losses recounted as the loser of any DEFCON 1 ending** (the figures above this section count "own
decision" only; from the same logs, no new games; share of the sampling side's games, own + opponent's decision):

| the sampling side | against | 20,800M | 21,600M |
|:---|:---|---:|---:|
| the base | its own greedy play (K6) | 13.8% (8.7 + 5.2) | 14.4% (9.0 + 5.4) |
| R221 | its own greedy play (K6) | 27.6% (20.3 + 7.3) | 29.6% (23.0 + 6.7) |
| R220 | its own greedy play (K6) | 21.6% (16.1 + 5.5) | |
| the base, as US / as USSR | R221 greedy | 11.5% / 13.9% | 11.0% / 17.7% |
| R221, as US / as USSR | the base greedy | 21.7% / 30.9% | 24.0% / 33.4% |
| the base, as US / as USSR | R221 sampling | 5.0% / 7.2% | 5.0% / 8.0% |
| R221, as US / as USSR | the base sampling | 16.9% / 21.4% | 15.7% / 20.9% |
| the base, as US / as USSR | itself sampling | 7.0% / 9.1% | 7.6% / 11.0% |

The opponent-decision endings add about half again: against a greedy opponent the base's sampling seat loses 14%
of its games at DEFCON 1 and R221's 28 to 30%; the ratio between the two is as before. A greedy side loses this
way in about 1% of its games.

**What it does not show.** Turn 10 only: the census's late leak covers turns 8 to 10, and K1 is the instrument
for the whole of it. Regret is measured against the network's own continuation.
