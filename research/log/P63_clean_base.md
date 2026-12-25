# P63: the clean base from scratch, `E9-A48-R219-S45` (from 2026-12-03)

**Conclusion.** The clean recipe is as good as the old line and gets there sooner. At 20,000M it is 50.9% ± 0.8
against R185 at 20,000M, 61.7% against B6's soup (R185: 61.8%) and 68.5% against J1's best (66.5%), level in both
seats -- from scratch on one recipe and one schedule, with half the updates per game and no entropy bonus. It was
ahead of the old line at every read but one, by 2 to 3 points like for like, and reached the old line's final
level against the references at about 12,800M. Its curve is the old line's: about 68 Elo against the soup per
doubling of steps, with no change of slope to 20,000M. This is the base point. **Continued to 28,800M, the
slope has halved**: the doubling from 14,000M to 28,000M is worth 35 Elo where each of the four before it was
worth 71 to 79, and nothing has moved since 24,000M.

Plan: [`../plans/P63_clean_base_from_scratch.md`](../plans/P63_clean_base_from_scratch.md). Run and reads by the
running session.

**The run.** Launched 2026-12-03 22:27 UTC, alone, a cold start. `launch_flags --diff` against R185 prints the
twelve planned lines and nothing else: 1,024 games, batch 32,768, `ref_update_freq` 400,000; entropy bonus 0;
zero-avoiding term 0.01; lr 3e-4 on the cosine schedule (to 1e-4 between 4,800M and 9,600M); `own_known`. About
101-103k steps a second, 9.9 GB.

**Its first 40M beside S2's:** per-update KL 0.0022 against 0.0025; clip fraction 11.3% against 12.5%; entropy
1.38 against 1.47 at 20-40M; explained variance 0.75 against 0.73; the US's self-play win rate 0.452 against
0.483. (The reported value loss is about twice S2's because the side-independent update sums the two sides'
means.)

## Reads

SWA of the last 80M, greedy, 2,000 deals a side against the old line's SWA of the same window; the references
1,000.

| step | against the old line (as US / as USSR) | B6's soup: new / old | J1's best: new / old | the old line there |
|:---|---:|---:|---:|:---|
| 800M | 59.2% ± 0.8 (56.1 / 60.9) | 22.2% / 16.8% | 27.7% / 21.5% | S2 |
| 1,600M | 56.2% ± 0.8 (53.5 / 57.2) | 30.6% / 24.7% | 36.4% / 32.1% | S2 |
| 2,400M | 52.2% ± 0.8 (46.8 / 56.1) | 36.8% / 33.2% | 41.1% / 38.9% | T1 (the afterstate advantage since 1,600M) |
| 4,000M | 47.8% ± 0.8 (41.5 / 52.8) | 40.1% / 40.6% | 45.0% / 46.0% | T1 |
| 5,600M | 51.8% ± 0.8 (49.8 / 52.4) | 46.5% / 43.4% | 52.4% / 53.5% | T1 |
| 8,000M | 56.5% ± 0.8 (55.1 / 56.7) | 54.5% / 47.5% | 62.1% / 56.0% | T1 (lr 3e-4; the new run's cosine is at 1.5e-4) |
| 10,400M | 57.9% ± 0.8 (55.5 / 59.0) | 57.3% / 49.4% | 65.0% / 57.1% | T1, its last window before the rate cut (the new run at 1e-4 since 9,600M) |
| 12,800M | 52.8% ± 0.8 (51.9 / 52.4) | 59.7% / 57.5% | 67.0% / 64.8% | R181 (after the old line's rate cut; both at lr 1e-4) |
| 15,200M | 51.7% ± 0.8 (49.3 / 52.9) | 59.3% / 58.5% | 67.3% / 66.3% | R185 |
| 17,600M | 51.9% ± 0.8 (51.2 / 51.7) | 62.0% / 61.2% | 67.7% / 66.0% | R185 |
| **20,000M** | **50.9% ± 0.8** (50.0 / 50.4) | 61.7% / 61.8% | 68.5% / 66.5% | R185 (the base point; the run's planned end, 2026-12-07 18:40 UTC) |

**At 17,600M** (against R185's own seat balance, US 49.9 / USSR 50.1: +1.3 as the US, +1.6 as the USSR) the new
run is steadily about 2 points ahead head to head, and its score against the soup has moved again (59.3 to 62.0).
**In Elo against the soup the run is on a logarithmic line** (owner's point): -218 at 800M, -142, -94, -70, -24,
+31, +51, +68, +65 at 15,200M and +85 at 17,600M -- about 68 a doubling of steps over the whole run, the same as
the old line's 50 to 90; the flat step at 15,200M was one read below the line, not a ceiling.

**At 15,200M the two lines are converging** (against R185's own seat balance, US 48.6 / USSR 51.4: +0.7 as the
US, +1.5 as the USSR): the new run's scores against the references have not moved since 12,800M (59.7 to 59.3
against the soup, 67.0 to 67.3 against J1) while the old line closed from 2.2 behind to about 1. The clean
recipe reached this level some 5 billion steps sooner; so far it has not gone past it.

**At 12,800M, like for like** (both at lr 1e-4; against R181's own seat balance, US 48.9 / USSR 51.1: +3.0 as
the US, +1.3 as the USSR) the new run is 2 to 3 points ahead: the old line's cut closed most of the 8-point gap,
as expected, and what is left is about what twice the data per update gave (P60's E5). Against the references it
is at 59.7% and 67.0%, inside the band R185's late branches reached at 20,000M (60.5-63.4% and 66.5-69.7%): the
old line's final level at about two thirds of its steps.

**At 10,400M** (against T1's own seat balance, US 47.6 / USSR 52.4: +7.9 as the US, +6.6 as the USSR) the new run
is about 8 points over the old line against both references, and about 4 points under R185's level at 20,000M
(60.5-63.4% against the soup and 66.5-69.7% against J1 across R185's late branches) at half its steps. The old
line's own cut comes next, so the lead against it is expected to narrow at 12,800M.

**At 8,000M the lead has reopened**: against T1's own seat balance there (US 48.1 / USSR 51.9) +7.0 as the US
and +4.8 as the USSR, and 7.0 points over the old line against B6's soup. Part of it is the schedule doing what
it was written for: the new run's rate has come down from 3e-4 to 1.5e-4 while the old line stayed at 3e-4 until
its cut at 10,420M, which gave it 4 to 5 points at once. The like-for-like reads are from 10,400M, against R180
after that cut. For scale now: the new run's 54.5% against B6's soup at 8,000M is above the old line's 49.4% at
10,400M.

The run was restarted in place at 7,980M (the owner's go) with the per-snapshot evaluation every 80M instead of
every 10M: that evaluation had been costing about 19% of wall-clock (85k steps a second real against 103k
logged; about 99k after).

**At 5,600M it is ahead again** (against T1's own seat balance there, US 48.6 / USSR 51.4: +1.2 as the US, +1.0
as the USSR), 3.1 points over the old line against B6's soup. Its US seat recovered: sampled self-play US win
rate 0.435 over 4,000-4,800M and 0.459 over 4,800-5,600M, greedy self-play US 40.2% at 4,000M and 46.9% here.
The 4,000M read was a dip, not a trend; consecutive snapshots of one run differ by about a point and a quarter
beyond the read's own error (P60's step-to-step series), and one read should not have been read as a direction.
The cosine has begun (lr 2.8e-4 at 5,600M). Real progress is about 83k steps a second.

**At 4,000M the old line has caught up and passed it narrowly** (2.2 points; the stop rule needs more than 3 at
two consecutive reads). Against T1's own seat balance at that window (US 45.9 / USSR 54.1) the new run is -4.4
as the US and -1.3 as the USSR; against itself it is US 40.2 / USSR 59.8. Its sampled self-play US win rate by
800M window: 0.463 / 0.451 / 0.451 / 0.423 to 4,800M (T1: 0.462 / 0.462 / 0.458 / 0.470). Entropy 0.97 against
T1's 1.12-1.13; per-update KL 0.00096, T1's. For scale: E5, twice the data on T1 from 2,400M, was 53.2% against
T1 at this step, so the clean run stands about 5 points under where twice the data alone stood.

**The seats, read against the old line's own balance** (owner's rule: a seat's rate is compared with the old
line's rate in that seat against itself, not with 50%). T1's 2,320-2,400M SWA against itself, greedy, 2,000 deals
a side: US 48.9% / USSR 51.1%. So at 2,400M the new run is -2.1 as the US (46.8 against 48.9) and +5.0 as the
USSR (56.1 against 51.1). The new run against itself at that window: US 47.2% / USSR 52.8%. Later reads carry the
old line's own balance beside them.

At about 820M: per-update KL 0.0014, clip fraction 6.6%, entropy 1.02, explained variance 0.84, the US's
self-play win rate 0.45.

* What differs from S2 at this step is more than the five planned differences from R185: S2 had no afterstate
  advantage (the line took it at 1,600M), no per-side update and none of the three observation repairs (both at
  12,700M). The lead at 800M is all of them together from step 0.

**At 20,000M** (against R185's own seat balance, US 49.9 / USSR 50.1: +0.1 as the US, +0.3 as the USSR; the new
run against itself US 51.6 / USSR 48.4) the two lines are level: by the plan's bars, 48-52, the clean recipe is
as good and cleaner. The head-to-head series: 59.2 / 56.2 / 52.2 / 47.8 / 51.8 / 56.5 / 57.9 / 52.8 / 51.7 / 51.9
/ 50.9.

**Past the base point.** The run continued to 22,400M as P64's control and was stopped there (2026-12-08 09:10
UTC, owner). Its 22,320-22,400M SWA against R185's fixed 19,920-20,000M: 50.9% ± 0.8 (US 50.0 / USSR 50.5; its own
seat balance US 48.5 / USSR 51.5), B6's soup 61.1%, J1's best 69.5%. Kept: the resume states at 20,000M, 20,800M,
21,600M and 22,400M and the grid SWAs.

## Continued toward 40,000M: the slope has halved (reads to 28,800M, 2026-12-12)

The base was continued in place from 22,430M (owner, 2026-12-11; from 23,520M on the build with the
row-identical speed-ups and the padding fix, 117k steps a second). The running session's reads, greedy, 2,000
deals a side, the 80M SWA at each step:

| step | against its own 22,320-22,400M SWA (as US / as USSR; that SWA's own balance 48.4 / 51.6) | J1's best | B6's soup | K1 against the 22,400M SWA |
|:---|---:|---:|---:|---:|
| 20,800M | | 70.4% | 61.8% | |
| 21,600M | | 69.6% | 63.9% | |
| 22,400M | | 69.4% | 61.1% | |
| 24,000M | 52.0% (53.5 / 50.5) | 68.1% | 65.4% | 49.9% ± 0.5 |
| 26,400M | 51.5% (51.9 / 51.0) | 70.0% | 64.6% | 50.3% |
| 28,800M | 52.1% (52.0 / 52.3) | 70.9% | 63.0% | 51.0% |

**Elo for each doubling of steps** (owner's check, 2026-12-12; the 80M SWAs ending at each step, each adjacent
pair greedy over 2,000 deals a side, the later network's score as Elo, ± 6):

| the later against the earlier | score | Elo |
|:---|---:|---:|
| 1,750M against 875M | 60.6% | +75 |
| 3,500M against 1,750M | 60.1% | +71 |
| 7,000M against 3,500M | 61.2% | +79 |
| 14,000M against 7,000M | 60.4% | +73 |
| **28,000M against 14,000M** | **55.0%** | **+35** |

The 28,000M network against each earlier one: +333 (875M), +257, +174, +97 (7,000M), +35 (14,000M).

* **Four doublings at 71 to 79 Elo each, then one at 35**, six standard errors under them. The same bend shows
  against the soup: about +68 Elo at 12,800M to 15,200M, about +100 over the three reads at 24,000M to 28,800M --
  some 32 for the doubling, where the run's earlier line was 68. Against J1's best the score has not left 68 to
  71% since 20,800M.
* **Since 24,000M nothing has moved outside the reads' error**: 52.0%, 51.5%, 52.1% against its own 22,400M
  network over 4,800M steps.
* One thing differs between the last doubling and the earlier ones besides the step count: the learning rate
  fell from 3e-4 to 1e-4 between 4,800M and 9,600M and has been 1e-4 since, so the doublings to 7,000M and
  14,000M each contained a falling rate and the last one did not. Whether the earlier slope was partly the
  schedule's, and whether a further fall would restore it, is not separated.

**Stopped at 30,400M (owner, 2026-12-12)**, folder and states kept; its SWAs at 29,520-29,600M and
30,320-30,400M are the control for what follows.

## The learning rate at the plateau, `E9-A48-R219-S45@28800M+R226` (launched 2026-12-12 14:26 UTC)

Owner's go: is the bend the fixed learning rate? The base's 28,800M state with one change -- the rate at 3e-5,
constant, from the first update (R226: `--lr 3e-5`, the cosine schedule's flags dropped; the optimizer's moments
kept) -- alone, to 30,400M. `launch_flags --diff` against the base prints the learning-rate flags and the step
count only; the GPU run before it logged 3e-5 on every update. Reads at 29,600M and 30,400M against the base's
same windows, and each against the base's 28,720-28,800M SWA.

**Its first 45M beside the base's:** per-update KL 0.00009 against 0.00036, clip fraction 0.20% against 1.45%, no
KL stop; value loss 0.0848 against 0.0849, entropy 0.8631 against 0.8634. The step smaller by the ratio of the
rates, nothing else moved.

**First read, 29,600M (+800M): every measure in the arm's favour.** SWAs of 29,520-29,600M, greedy:

| | R226 (3e-5) | the base (1e-4) |
|:---|---:|---:|
| head to head, 2,000 deals a side | 50.5% (against the base's own seat balance +0.5 / +0.6) | |
| against the base's 28,720-28,800M SWA, 2,000 a side | 51.0% | 50.2% |
| J1's best, 1,000 a side | **72.7%** | 69.8% |
| B6's soup, 1,000 a side | **67.4%** | 63.3% |
| K1 against the 28,800M SWA | 50.6% ± 0.5 | 49.7% ± 0.5 |

Head to head it is within the match's error (± 0.8); against the two outside references it is 2.9 and 4.1
points ahead of the base at the same step (about 2 and 2.9 standard errors of the difference).

**Final read, 30,400M (+1,600M): the lead has grown.** SWAs of 30,320-30,400M, greedy:

| | R226 (3e-5) at 29,600M | at 30,400M | the base (1e-4) at 29,600M | at 30,400M |
|:---|---:|---:|---:|---:|
| head to head against the base's same window, 2,000 deals a side | 50.5% | **51.4%** (against the base's own seat balance +2.9 / -0.2) | | |
| against the base's 28,720-28,800M SWA, 2,000 a side | 51.0% | **52.8%** (about +19 Elo) | 50.2% | 49.7% |
| J1's best, 1,000 a side | 72.7% | 73.2% | 69.8% | 70.3% |
| B6's soup, 1,000 a side | 67.4% | 65.7% | 63.3% | 64.8% |
| K1 against the 28,800M SWA | 50.6% | 50.7% ± 0.5 | 49.7% | 49.9% |

* **Over the same 1,600M the base at 1e-4 gained nothing measurable from its 28,800M network and the arm at
  3e-5 gained about 19 Elo** (52.8% against 49.7%, 2.8 standard errors of the difference) -- for scale, the
  base's whole doubling from 14,000M to 28,000M was worth 35.
* Every measure at both reads favours the arm, and the head-to-head lead grew from 0.5 to 1.4 points between
  them. Against J1's best it is at 73%, where the base had not left 68 to 71% since 20,800M.
* **So the fixed learning rate was at least part of the bend.** What two reads cannot say is whether this is a
  step that will level off -- a lower rate settles the weights much as averaging snapshots does -- or a slope
  restored; the arm ended at 30,400M with its states kept.

**Correction (2026-12-25): these are 80M averages, and longer ones take back part of the lead.** A 400M average gives a network at 1e-4 about
a point and one at 3e-5 nothing visible ([`E9_long_weight_averages.md`](E9_long_weight_averages.md)). Both sides replayed on 400M averages,
2,000 deals a side, keyed chance, against the base's last network (30,400M):

| R226 | 80M averages | 400M averages |
|:---|---:|---:|
| at 30,400M (+1,600M, the same step) | 51.4% | 50.3% ± 0.63 |
| at 31,200M (+2,400M, the base 800M behind) | 52.5% | 51.7% ± 0.63 |

At equal steps the drop is no longer distinguishable from no gain, so do not quote the +19 Elo as what the lower rate itself adds. That
figure is another comparison (against the base's 28,800M average, 52.8%) and was not replayed; each fall in the table is within the noise of
two matches, so how much of the gain was averaging is not settled either.

**Continued in place toward 40,000M (owner, 2026-12-12): a step, not a slope.** The running session's reads, the
arm's 80M SWA at each step, greedy, 2,000 deals a side against the base's networks:

| step (from the branch) | against the base's 28,720-28,800M SWA | against the base's last, 30,320-30,400M | J1's best | B6's soup | K1 against the 28,800M SWA |
|:---|---:|---:|---:|---:|---:|
| 29,600M (+800M) | 51.0% | | 72.7% | 67.4% | 50.6% |
| 30,400M (+1,600M) | 52.8% | | 73.2% | 65.7% | 50.7% |
| 31,200M (+2,400M) | 51.9% | 52.5% | 72.5% | 64.9% | 50.8% |
| 33,600M (+4,800M) | 53.0% | 52.7% | 71.7% | 66.8% | 51.0% |
| 36,000M (+7,200M) | 53.0% | 52.8% | 73.1% | 68.0% | 51.8% ± 0.5 |
| 38,400M (+9,600M) | 53.9% | 53.2% | 72.9% | 66.9% | 51.9% |
| 40,000M (+11,200M, the end) | 53.3% | 53.7% | 72.2% | 66.8% | 50.9% |

The whole gain -- about 3 points, some 20 Elo -- was in by +1,600M, and the next 5,600M steps added nothing
against the base's networks or J1's best (the soup and K1 creep). The lower rate settled the network at a
slightly higher level and left it on a plateau again: two plateaus now, at 1e-4 from about 24,000M and at 3e-5
from about 30,400M. (At 38,400M it reads a point higher against the branch point, 53.9%, and K1 has crept from
50.7% to 51.9% over the 8,000M: a slow drift of about a point, inside two standard errors of any one read.)
**Ended at 40,000M**, folder and states kept: 53.3% against the branch point and 53.7% against the base's last
network, K1 back at 50.9% -- the drift did not continue. The line's last 9,600M added about a point at most.

## Two probes grown in place on the plateau (from R226's 36,000M state, 2026-12-14)

Step 0 of [`../plans/P65_turn_history.md`](../plans/P65_turn_history.md): does a settled network take up one play
of memory, or width? Each is grown onto R226's 36,000M state as the same function (checked exact on 8,257
positions) and run alone to 38,400M at R226's flags; the control is R226's own SWA at the same step. Greedy,
2,000 deals a side.

**(a) One play of memory**, `E9-A48-R219-S45@28800M+R226@36000M+A50` (A48 with `last_play`). At +45M every
training number equals R226's over the same steps, speed included (113.3k against 113.7k steps a second).

| step | against R226's same window | against R226's 36,000M SWA: probe / R226 | J1's best: probe / R226 | B6's soup: probe / R226 | K1: probe / R226 |
|:---|---:|---:|---:|---:|---:|
| 36,800M (+800M) | 50.2% | 49.7% / 50.3% | 72.0% / 72.8% | 66.9% / 67.2% | 50.5% / 50.7% |
| 37,600M (+1,600M) | 50.9% | 48.5% / 49.2% | 73.2% / 73.5% | 67.8% / 67.2% | 50.1% / 49.5% |
| 38,400M (+2,400M, the end) | 50.6% | 50.7% / 49.8% | 72.1% / 72.9% | 67.0% / 66.9% | 49.9% / 50.1% |

**Level: 50.2%, 50.9%, 50.6% against R226's same window, each with a standard error near 0.8.** With the block
zeroed at 38,400M, on 8,257 positions: mean KL 0.0012 (median 0.0002), the top choice changes in 1.9%, the value
moves by 0.0062 on average. The network has begun to read the block a little in 2,400M and nothing measurable
came of it: one play of memory does not move the plateau at this learning rate.

**(b) Width**, `E9-A48-R219-S45@28800M+R226@36000M+A51` (projections 256 to 512, the fusion trunk 480 to 960;
2.97M to 6.70M parameters; launched 2026-12-15 00:45 UTC after a first start that failed on a device mix-up in
the widening, fixed). The widened network equals the old one to 5e-14; at +45M every training number equals
R226's. Speed alone on the GPU: 99.9k steps a second against 113.7k, about 12% slower for 2.3 times the
parameters; 13.1 GB of GPU memory.

| step | against R226's same window | against R226's 36,000M SWA: probe / R226 | J1's best: probe / R226 | B6's soup: probe / R226 | K1: probe / R226 |
|:---|---:|---:|---:|---:|---:|
| 36,800M (+800M) | 51.5% | 50.3% / 50.3% | 71.8% / 72.8% | 65.9% / 67.2% | 50.1% / 50.7% |
| 37,600M (+1,600M) | 49.2% | 50.2% / 49.2% | 73.2% / 73.5% | 66.0% / 67.2% | 50.1% / 50.4% |
| 38,400M (+2,400M, the end) | 51.1% | 49.9% / 49.8% | 73.2% / 72.9% | 65.1% / 66.9% | 50.4% / 49.9% |

**Level: 51.5%, 49.2%, 51.1% against R226's same window (mean 50.6%, each with a standard error near 0.8).**
The one measure that leans the same way three times is B6's soup, 1.2 to 1.8 points lower at each read (about
2.4 standard errors together, the one picked out of five measures; J1 and K1 do not agree with it).

**Both probes: a settled network at 3e-5 takes up neither one play of memory nor twice the width in 2,400M.**
Neither says what a network trained from the start with them would do: the widened units begin as copies that
separate slowly at half the step, and the memory block begins as zero columns.

## Width from scratch, `E9-A53-R219-S45` (launched 2026-12-16 08:41 UTC)

The base's recipe from scratch at twice the width (projections 512, fusion trunk 960; 6.70M parameters), the
owner's go ([`../plans/P63_clean_base_from_scratch.md`](../plans/P63_clean_base_from_scratch.md)). Against the
base's recorded flags the run differs by the two widths and `coup_loss_slot`, and nothing else; it runs on the
merged engine (three short cuts deleted, the early-stop global gated). Under `--mup` the 16 matrices that read
the wider trunk step at 0.50 to 0.56 of the base's rate and the grouped projections at the full rate. Reads are
its 80M SWA against the base's at the same step, greedy, 2,000 deals a side.

At +45M the training numbers match the base's over the same steps (approximate KL 0.0024 against 0.0022, clip
fraction 0.120 against 0.113, explained variance 0.715 against 0.713), with self-play's US win rate at 51.8%
against the base's 47.1%.

| step | against the base's same window | J1's best: width / base | B6's soup: width / base | steps a second: width / base |
|:---|---:|---:|---:|---:|
| 800M | 48.2% | 25.0% / 27.6% | 21.3% / 22.2% | 98.7k / 98.3k |
| 1,600M | 50.4% | 38.0% / 36.4% | 31.3% / 30.6% | 99.5k / 106.7k |
| 3,200M | 52.4% ± 0.65 | 47.4% / 47.8% | 42.9% / 40.5% | 97.0k / 106.4k |
| 6,400M | 52.8% ± 0.64 | 58.4% / 56.5% | 50.5% / 49.1% | 96.7k / 104.4k |
| 8,800M | 52.2% ± 0.64 | 65.5% / 63.8% | 59.2% / 56.9% | 99.8k / 104.9k |
| 11,200M | 52.5% ± 0.63 | 67.9% / 66.1% | 62.3% / 60.1% | 98.9k / 101.1k |
| 13,600M | 53.1% ± 0.65 | 68.5% / 66.0% | 63.3% / 59.3% | 100.2k / 104.1k |
| 16,000M | 53.8% ± 0.64 | 71.5% / 66.4% | 64.5% / 60.9% | 98.5k / 103.0k |
| 18,400M | 54.3% ± 0.65 | 71.9% / 67.3% | 64.0% / 61.6% | 99.9k / 103.4k |
| 20,800M | 53.4% ± 0.65 | 71.5% / 69.4% | 65.0% / 61.6% | 99.6k / 103.6k |
| 23,200M | 54.6% ± 0.65 | 73.0% / 69.0% | 66.2% / 64.1% | 98.2k / 100.1k |
| 25,600M | 55.0% ± 0.63 | 73.1% / 68.0% | 66.7% / 62.9% | 99.3k / 116.1k |
| 28,000M | 55.0% ± 0.64 | 72.7% / 68.3% | 66.2% / 63.5% | 98.5k / |
| 30,400M | 53.4% ± 0.65 | 73.0% / 71.1% | 69.2% / 63.6% | 99.5k / |

**Against R185's 20,000M SWA, the network behind Ames** (owner, 2026-12-19; raw, greedy, in its own views; keyed
chance, 1,000 deals a side; the width run / the base at the same step):

| step | width | base |
|:---|---:|---:|
| 13,600M | 52.8% ± 0.91 | 47.3% ± 0.94 |
| 16,000M | 53.3% ± 0.93 | 51.1% ± 0.92 |
| 18,400M | 55.4% ± 0.94 | 50.3% ± 0.89 |
| 20,800M | 55.7% ± 0.94 | 49.3% ± 0.92 |
| 23,200M | 55.8% ± 0.93 | 52.4% ± 0.92 |
| 25,600M | 56.6% ± 0.94 | 52.3% ± 0.95 |
| 28,000M | 57.2% ± 0.88 | 53.6% ± 0.94 |
| 30,400M | 58.9% ± 0.91 | 52.6% ± 0.88 |

**The owner's stop rule at 30,400M (2026-12-21: stop if the read shows no improvement): not stopped.** The mean
of the three scores against the fixed opponents is 67.0% ± 0.5 against 65.4% at each of the two reads before
(B6's soup +3.0, R185 +1.7, J1 +0.3). The head-to-head against the base fell from 55.0% to 53.4%, part of it the
base's own last window rising (71.1% against J1 from 68.3%). The base ends at 30,400M, so the reads after it
are against the fixed opponents and the base's last SWA.

**Stopped at about 32,930M on the owner's word (2026-12-22 10:45 UTC), the state kept and loadable.** His rule
that morning: stop after a read no better against the base or against Ames's network than the one before. The
read at 32,800M against the one at 30,400M: 53.8% ± 0.66 against the base's final SWA (53.4%), 58.2% ± 0.89
against R185 (58.9%), 74.9% ± 0.87 against J1's best (73.1%), 68.2% ± 0.92 against B6's soup (69.2%) -- each
change within noise. The owner: "This run is cleanly more or less saturated, extra 1% is not that important if
transformer brings a lot, which we should hope for." **The wide network's level: about 25 to 30 Elo over the
base at equal steps, 74 to 75% against J1, 58% against the network behind Ames**; the fall of the learning rate
that gave the base its last 20 Elo has not been applied to it.

**Under search, against Ames as deployed** (owner's request, 2026-12-20): the width run's 23,120-23,200M SWA
under the raced 64-world root with the event-keyed mode, against the site's player (R185's SWA, `keyed`, the same
root), 2,000 deals a side, keyed chance for the match: **55.5% ± 0.66** (US 56.7% / USSR 54.3%) -- the raw lead
over R185 carried through the search.

The width run is past that network at 13,600M, where the base at equal steps is still under it.

From 3,200M the matches are played with keyed chance for a deal's two seatings (the tournament tool's default
since 2026-12-16; the same expectation, a smaller error) and carry the paired standard error; the reads at 800M
and 1,600M were plain. At 3,200M: ahead by 3.7 standard errors head to head (US 50.0% / USSR 54.9% against the
base window's own 47.9% / 52.1%), 51.4% ± 0.43 from the K1 positions against the base's same SWA, 2.4 points
up on B6's soup, level on J1. The window's speed includes 100 minutes of a searched match on the same GPU.

At 6,400M (the rule's first check, passed): US 50.0% / USSR 55.5% against the base window's own 46.8% / 53.2%,
so +3.2 and +2.3 a seat; 51.3% ± 0.44 from the K1 positions; ahead on J1 and on B6's soup by 1.9 and 1.4 points,
each within its error. The lead of 3,200M is held, not grown.
At 7,200M, the rule's second check: 52.0% ± 0.66 (US 51.3% / USSR 52.8%). Both checks passed; the run goes on to
the base's length.

**Stopped by a fault at 4,074M and resumed in place 22 minutes later (2026-12-16 21:19 to 21:41 UTC).** The
afterstate capture raised on a chance node with more than 512 distinct outcomes. Cause: the turn record
([`P65_turn_history.md`](P65_turn_history.md)) lies inside the bytes the capture compares to merge outcomes and
keeps each die's value, so faces that leave the same position were kept apart (up to 66 outcomes where 12 merge;
90% of chance nodes split). Fixed in the bindings: outcomes that differ only in the record are merged unless the
reader's features include the record; the merged outcomes equal the empty-record position's on over 500 nodes.
The run continues under the same name, folder and flags. The fault was present in every run with the capture on
since the record was merged -- the overlap test and this run's first 4,074M; that it changed work and not
values is the running session's reading, to be shown on the trainer's stored rows before it is relied on.

**Shown: the split never reached what the trainer stores.** The outcome rows are merged a second time by their
observation, and an observation without the record's bit does not read the record; so the rows, their number,
their order and their weights were the same, and only the crash was new. Through the real trainer at the base
recipe's options, the unfixed build against the fixed one on one seed, 16 iterations (131,072 decisions): 30,301
of 30,303 stored arrays identical bit for bit, the other two one probability and its average at a single node of
26,347, one unit in the last place, absorbed before the advantages -- every advantage, target and network after
every update identical; with the overlap's options all 30,312 identical. In the unfixed build 94% of chance
nodes held more distinct states than rows (up to 110). The overlap's verdict and this run's reads at 800M,
1,600M and 3,200M stand. A golden test of the trainer's stored arrays and of the outcome states a node now
guards the capture path, which seed-matched games do not exercise.

**How a chance node grew past 512 (owner's question; traced on the CPU).** Never one roll: a single die is 6
outcomes, a realignment or the Summit 11 (the dice's difference), Olympic Games 10. The large counts are chains
of up to four dice with no real choice between them, which the capture walks as one node, and with the record
keeping every die apart nothing merged. Two rules put dice back to back: an opponent's Event owed after Ops
fires in the same step as the coup or realignment die; and under Bear Trap or Quagmire with exactly one eligible
card the discard is forced and the escape die rolls at once. Headlines also resolve back to back. The crash's
own position was not saved; the kind was reproduced with this run's 3,990M network over 14.1M sampled
decisions:

| chain | where | outcomes, kept apart / merged |
|:---|:---|---:|
| a US realignment on the USSR's Korean War, the owed war roll, the USSR's forced Bear Trap discard and escape | turn 4, action round 4 | 396 / 16 |
| a US coup on a USSR war card, the owed war roll, the USSR's forced escape | seen five times | 216 / 24 |
| a USSR headline realignment, then the Summit headline | turn 8 | 121 / 33 |

Two-dice chains come 580 times a million decisions under the network and three-dice chains 0.7 times; none
passed 512 in the sample, so the crash was most likely a four-dice chain (a realignment, the owed war and both
sides' forced escapes: 1,296 or more). All of it is legitimate play. After the fix a legal chain stays under
484 merged outcomes by the rules and the largest seen is 33.

**What it does not show.** One seed; five differences from R185's line at once (each read alone in P60 and P61);
whether the bend at the last doubling is the network's ceiling, the fixed learning rate, or the recipe.
