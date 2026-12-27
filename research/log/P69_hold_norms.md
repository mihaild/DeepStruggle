# P69 — the wide network's weights held at their norm (from 2026-12-25)

The question (owner): can the wide network's strength be reproduced without its weights growing. A linear layer that a
LayerNorm follows computes the same function at any scale, and Adam's step has a roughly fixed size, so as such a layer
grows the same learning rate turns it less: growth is a hidden decay of the rate. The option `--hold-norms` (branch
`hold-norms`, not merged yet) scales each of these layers back to its starting norm after every optimiser step, and
`--hold-norms-rate` gives the held layers the decay as an explicit schedule instead.

## REPRODUCE, `E9-A53-R219-S45@2400M+R233` (2026-12-25 to 12-26)

The width run (`E9-A53-R219-S45`) from its own 2,400M state to 4,800M. Its 16 held layers stay at their 2,400M norms, and
their rate falls to 0.678 of the scheduled one by 4,800M, the mean of the width run's own growth. Everything else is the
width run's recipe. **Rule, written before the launch:** reproduced if the head-to-head is within 49.0-51.0% at 4,000M and
at 4,800M and the held layers turn within about 20% of the plain run's; anything outside is a finding to explain before the
improve arms.

400M averages of both networks, greedy, keyed chance; 4,000 deals a side head-to-head, 1,000 against the others:

| step | branch against the plain run (as US / USSR) | plain self-play (US / USSR) | J1's best: branch / plain | B6's soup: branch / plain | turn, branch over plain |
|:---|---:|---:|---:|---:|---:|
| 3,200M | 50.4% ± 0.45 (48.6 / 52.3) | 45.5 / 54.5 | 50.7% / 50.6% | 44.8% / 43.1% | 0.97-1.06, mean 1.00 |
| 4,000M | 49.8% ± 0.45 (47.1 / 52.6) | 45.2 / 54.8 | 53.0% / 51.8% | 47.8% / 48.8% | 0.95-1.06, mean 1.00 |
| 4,800M | **52.4% ± 0.45** (43.0 / 61.8) | 39.1 / 60.9 | 54.6% / 49.0% | 47.6% / 44.6% | 0.93-1.11, mean 1.01 |

**The result, as measured.** The layers turn as the plain run's do: 0.93-1.11 of it, mean 1.01. The two are level at 3,200M
and 4,000M (50.4, 49.8%). At 4,800M the branch scores 52.4%, outside the band. **Whether that is drift between two
continuations or a benefit of the held norms is undetermined**, and stays so until the plain stretch is repeated under
another seed (below; read 2026-12-27: two equal runs are as far apart as this at 4,800M). The layers that are not held have the same norms within about 2% (the USSR's `pe_country.2` within
6%), and the KL, clip fraction and explained variance agree.

**Does the plain run come out of its low point to where the branch already is?** Yes, against the fixed opponents (400M
averages, 1,000 deals a side, ± about 0.9; as US / USSR):

| step | plain run against J1's best | branch against J1's best | plain run against B6's soup | branch against B6's soup |
|:---|---:|---:|---:|---:|
| 3,200M | 50.6% | 50.7% | 43.1% | 44.8% |
| 4,000M | 51.8% | 53.0% | 48.8% | 47.8% |
| 4,800M | 49.0% (44.1 / 53.9) | 54.6% (50.0 / 59.3) | 44.6% | 47.6% |
| 5,600M | 57.3% (54.6 / 60.0) | | 49.8% (47.6 / 52.0) | |
| 6,400M | 60.1% (58.0 / 62.2) | | 52.0% (49.0 / 55.0) | |

The branch's 54.6% at 4,800M is on the straight line between the plain run's 4,000M and 5,600M reads (54.5%), and so is its
47.6% against B6's soup to within the noise (49.3%). The US win rate in training self-play, by 400M block:

| steps, M | 2,400-2,800 | 2,800-3,200 | 3,200-3,600 | 3,600-4,000 | 4,000-4,400 | 4,400-4,800 | 4,800-5,200 | 5,200-5,600 | 5,600-6,000 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| branch | 48.1 | 46.0 | 45.4 | 44.8 | 44.5 | 43.7 | | | |
| plain run | 46.8 | 45.5 | 45.5 | 45.8 | 43.6 | 40.8 | 42.4 | 43.7 | 45.1 |

Both fall; the plain run falls further over 4,400-4,800M and is back at the branch's 43.7 by 5,200-5,600M. This fits a
passing low point of the plain run, but it does not decide the question: its rate starts to fall at 4,800M, which may be part
of the recovery, and the branch was not trained past 4,800M, so it could have stayed ahead.

**What it means for the arms after it.** The ± of a head-to-head is the noise of the games only. If drift alone can move two
continuations by 2 points, one read at 51% or 49% does not separate a recipe from the drift.

## CONSTANT STEP, `E9-A53-R219-S45@2400M+R234` (from 2026-12-26)

REPRODUCE without its rate schedule (owner: does the rate change do anything at this stage?): the same layers held at their
2,400M norms at the unchanged 3e-4, so their turn per step stays where it was at 2,400M. Read at 3,200 / 4,000 / 4,800M against
REPRODUCE and the plain run (4,000 deals a side), and J1's best and B6's soup for all three. It stops at 4,800M.

**Noted before its first read:** the run's description gives lines at 4,800M against REPRODUCE (51.0% or more = the decay costs
learning speed, 49.0% or under = it already helps). **They are not to be applied as a verdict**: REPRODUCE's own 52.4% shows
that two runs from this state can differ by more than that for reasons not known. All three reads are taken together, with J1's
best and B6's soup beside the head-to-head.

400M averages, greedy, keyed chance; 4,000 deals a side head-to-head, 1,000 against J1's best and B6's soup; as US / USSR:

| step | against REPRODUCE | against the plain run | J1's best: constant / REPRODUCE / plain | B6's soup: constant / REPRODUCE / plain | turn over REPRODUCE's |
|:---|---:|---:|---:|---:|---:|
| 3,200M | 49.0% ± 0.46 (48.5 / 49.5) | 49.3% ± 0.45 (48.5 / 50.1) | 49.3 / 50.7 / 50.6% | 41.9 / 44.8 / 43.1% | 1.13-1.16, mean 1.15 |
| 4,000M | 47.7% ± 0.45 (46.8 / 48.7) | 48.6% ± 0.46 (47.8 / 49.5) | 53.1 / 53.0 / 51.8% | 45.4 / 47.8 / 48.8% | 1.26-1.32, mean 1.28 |
| 4,800M | 50.8% ± 0.46 (47.2 / 54.5) | 54.0% ± 0.46 (50.8 / 57.1) | 53.2 / 54.6 / 49.0% | 47.8 / 47.6 / 44.6% | 1.40-1.46, mean 1.42 |

At 3,200M REPRODUCE's self-play is 47.1 / 52.9 and the plain run's 45.5 / 54.5, so the constant arm's US seat is ahead of
both and its USSR seat behind both.
At 4,000M they are 46.8 / 53.2 and 45.2 / 54.8: the USSR seat is 4.5 and 5.3 points behind, the US seat level with REPRODUCE
and 2.6 ahead of the plain run.

The US win rate in training self-play was 46-49% to 3,900M, then 55.6% over 3,900-4,000M and 58.0% in the first part of the next
100M, with the entropy up from 0.985 to 1.021. The other two runs stay at 45% there and fall to 41-43% later. The cause is not known.
The 4,000M average holds only the first 100M of it.
It passed by itself: 59.4% over 4,000-4,100M, 53.5% over the next 100M, then 46-47% to 4,700M with the entropy back at 0.975, and
49.8% in the last 100M. Its cause is still not known.

At 4,800M the self-play is 39.0 / 61.0 for REPRODUCE and 39.1 / 60.9 for the plain run: the constant arm's US seat is 8.2 and 11.7
points ahead of theirs, its USSR seat 6.5 and 3.8 behind.

**The three reads together: no lasting gain or loss against REPRODUCE.** Head-to-head 49.0, 47.7 and 50.8%, mean 49.2%. Against
the fixed opponents, the mean of the three steps is 51.9 / 52.8 / 50.5% on J1's best and 45.0 / 46.7 / 45.5% on B6's soup (constant /
REPRODUCE / plain). On B6's soup it is 2.9 and 2.4 points behind REPRODUCE at the first two steps and level at the last. The 47.7%
at 4,000M is outside the match's own error, but by 4,800M it is gone, although the layers by then turn 42% more per step. The 54.0%
against the plain run is read where that run is low (REPRODUCE has 52.4% there), so it is not counted as a gain of this arm.
How far two equal runs differ is what the repeat measures; until then differences of this size cannot be put down to the
step size. The arm is stopped at 4,800M.

## The repeat, `E9-A53-R219-S45@2400M+S46` (2026-12-26 to 27, finished at 4,800M)

The direct measure of drift: the plain run's 2,400M to 4,800M again from the same saved state, nothing held, with seed 46 in
place of 45. On a resume that reseeds the action sampling and minibatch shuffling (torch, CUDA, numpy, Python) and the
environments' game seeds; the weights, `pi_ref`, the optimiser's state, the step count and the schedule are the state's, there
is no opponent pool, and every other flag is the same. Two things beside the seed: the games in progress at 2,400M are
dealt afresh, as on every resume (REPRODUCE's were too), and it runs on REPRODUCE's code, which is later than the plain run's.

Approved by the owner on 2026-12-26: it starts when the constant-step arm ends at 4,800M, and P68's arm R waits behind it.
Reads at 3,200 / 4,000 / 4,800M against the plain run, REPRODUCE and the constant-step arm.

**The later code trains the same.** The plain run's code was b7624af to 4,070M and b70d6c5 after (a7f19c8 on `main` since the rebase); the keyed-chance,
outcome-merge and pick-hook commits lie between those and today's. `tools/scripts/trainer_identity.py` on each pair, 16 updates,
30,287 recorded arrays: b70d6c5 against today's, every array bit for bit; b7624af against today's, all but two, which differ by
one unit in the last place in one afterstate's average (1.5e-8) and face probability (6.0e-8), the known effect of merging equal
outcomes. The network, buffer, advantages and returns are bit for bit equal after every update. So what the repeat
shows against the plain run is the seed and the fresh deals, not the code.

The plain run was itself resumed once inside this stretch, after the fault at 4,074M
([`P63_clean_base.md`](P63_clean_base.md)): its games in progress were dealt afresh there, which the repeat does not do.

400M averages, greedy, keyed chance; 4,000 deals a side head-to-head, 1,000 against J1's best and B6's soup; as US / USSR:

| step | against the plain run | against REPRODUCE | against the constant-step arm | J1's best: repeat / plain / REPRODUCE / constant | B6's soup: the same |
|:---|---:|---:|---:|---:|---:|
| 3,200M | 49.7% ± 0.45 (47.5 / 51.9) | 49.5% ± 0.45 (47.4 / 51.5) | 51.6% ± 0.45 (51.4 / 51.8) | 50.3 / 50.6 / 50.7 / 49.3% | 45.0 / 43.1 / 44.8 / 41.9% |
| 4,000M | 49.9% ± 0.44 (47.1 / 52.6) | 50.4% ± 0.44 (48.5 / 52.3) | 52.0% ± 0.44 (50.7 / 53.2) | 53.9 / 51.8 / 53.0 / 53.1% | 48.8 / 48.8 / 47.8 / 45.4% |
| 4,800M | **47.6% ± 0.44** (36.3 / 59.0) | 46.4% ± 0.45 (36.6 / 56.2) | 42.8% ± 0.47 (39.5 / 46.1) | 48.6 / 49.0 / 54.6 / 53.2% | 41.0 / 44.6 / 47.6 / 47.8% |

At 3,200M the two equal runs are level: 800M steps of drift do not show in this match. Their layers have the same norms (within
0.4%) and turn alike (ratio 0.99-1.01). The repeat's self-play is 46.3 / 53.7. The constant-step arm is behind all three others here,
by 0.7 to 1.6 points head-to-head and lowest on both fixed opponents; whether that is more than drift waits for the later reads.

At 4,000M the three are level again (repeat, plain and REPRODUCE within 0.4 points head-to-head; repeat's self-play 45.7 / 54.3, turn ratio
0.98-1.01). The constant-step arm is behind all three, by 1.4 to 2.3 points, while they do not differ among themselves by more
than the matches' error. So its deficit at this step is larger than the drift seen here, though it is one run, and it was in
the passing swing of its US win rate then. Against J1's best it is level with the others; on B6's soup it is 2.4 to 3.4 points lower.

**At 4,800M two equal runs are 2.4 points apart.** The repeat loses to the plain run 47.6 / 52.4, the same distance as REPRODUCE's
lead over it, so REPRODUCE's 52.4% alone is no evidence of a gain from holding the norms. The layers are the same size and turn alike (ratio
0.97-1.02). The repeat's self-play is 34.5 / 65.5.

The gap comes from a slide of the US side inside the averaged window. The US win rate in training self-play fell from 49% at
about 4,280M to 26% at 4,540M, was back above 40% from 4,600M and stood at 43% over the last 100M, with entropy, clip fraction and KL
normal throughout. The plain run had a smaller one (39% at 4,400-4,500M). It is mostly the US getting weaker: as the US the repeat scores 41.0% on J1's best and
36.1% on B6's soup, against REPRODUCE's 50.0 and 43.1%, while as the USSR it is within about 6 points of the others on both.

**What the four runs show together.** At 3,200M and 4,000M nothing separates REPRODUCE from the two plain runs. At 4,800M both runs with held
norms beat both without: REPRODUCE by 2.4 and 3.6 points, the constant-step arm by 4.0 and 7.2, and on the fixed opponents 53-55% against
49% (J1's best) and 48% against 41-45% (B6's soup). That is an observation at one step, two runs a side, with the plain run's average inside its
own dip and the repeat's inside its slide. **Undetermined**: no run with held norms has gone past 4,800M, and the plain run was at 57.3% on
J1's best by 5,600M.

### How often the seats slide (2026-12-27, training logs only)

The rollout US win rate by 100M block against the mean of the run's previous 1,000M (a branch takes its parent's blocks before the branch
point). An excursion is a stretch of blocks beyond the band; 20M blocks give the same excursions at 8 and 12 points.

| 2,400-4,800M | widest below / above | beyond 5 | beyond 8 | beyond 12 |
|:---|---:|---:|---:|---:|
| base | -2.9 / +1.6 | 0 | 0 | 0 |
| plain wide run | -6.3 / +0.8 | 1 down | 0 | 0 |
| seed repeat | -15.7 / +3.0 | 1 down | 1 down (4,400-4,600M) | 1 down |
| REPRODUCE (held) | -3.4 / +3.0 | 0 | 0 | 0 |
| constant-step arm (held) | -3.8 / +11.1 | 1 up | 1 up (3,900-4,100M) | 0 |

**Held norms do not prevent slides.** The constant-step arm had the second largest excursion of all, towards the US. An earlier version of this
section said neither held run had a slide; that was true only of slides against the US. In all, the two plain wide runs had one excursion beyond 8 points in 4,800M steps and the two held runs
had one in 4,800M.

**Nor is the lack of a US slide in the held runs surprising.** Beyond 5 points the plain runs had two in 4,800M; at that rate the held runs would have none 14% of the time (95%
interval on the rate: 0.07% to 79%). Beyond 8 points it is one, and 37% (0.4% to 98%). REPRODUCE dipped too, to 40% at 4,640-4,680M.

**Drift by stretch**, the two long runs (100M blocks, widest below / above):

| | 0-2,400M | 2,400-4,800M | 4,800-9,600M | 9,600-20,000M | after 20,000M |
|:---|---:|---:|---:|---:|---:|
| base | -3.6 / +0.7 | -2.9 / +1.6 | -0.7 / +2.5 | -0.5 / +0.6 | -0.5 / +0.6 |
| plain wide run | -3.5 / +3.3 | -6.3 / +0.8 | -0.9 / +3.1 | -0.5 / +0.8 | -0.5 / +0.6 |

Neither long run ever passed 8 points, over 62,000M steps, so a rate of such slides can only be given for 2,400-4,800M, from two events. The first 1,000M has no
running mean and is left out. The drift was already shrinking before the rate drops began at 6,571M (spread of 20M blocks around a centred
median: 1.0-1.2 points at 2,400-4,800M, 0.8-1.0 at 4,800-6,560M, 0.5 to 9,600M, 0.4 after), so the rate is not the only cause; step and rate
cannot be separated further with these runs.

**At the plateau the reads carry almost none of this.** Over their last 5,000M both long runs stay within 1.1 points by 20M block. Arm U stays within 0.6 by
100M block, the rescaled control within 1.6.

## The sides' weights grew alike

Asked by the owner (2026-12-26): had the two sides' weights grown differently in the plain wide run, holding them could act
differently on each. The held layers grew by the same factor on both sides (means 1.418 / 1.417 from 2,400M to 4,800M). The
win value's output layer, which is not held, has a norm of 14.0 on the US side against 1.7 on the USSR's at 4,800M. That is
one weight (-13.9) on a hidden unit that is practically always off: it moves the value before the tanh by more than 0.05 on
0.001% of decisions. Without it the norms are 1.62 / 1.67, and 2.31 / 2.31 at 32,800M. The base has the same in another US
unit. Self-play of 600 sampled games a snapshot, each decision with the decider's own critic, US / USSR:

| | spread (sd) of the win value | explained variance of the final result (± 0.02) |
|:---|---:|---:|
| wide, 4,800M | 0.505 / 0.500 | 0.254 / 0.254 |
| wide, 32,800M | 0.542 / 0.536 | 0.270 / 0.268 |
| base, 4,800M | 0.527 / 0.520 | 0.292 / 0.286 |
| base, 30,400M | 0.556 / 0.552 | 0.296 / 0.292 |

The branch head's output layer (`branch_head_net.2`, part of the policy) does grow more on the US side, in both runs: 13.2 /
10.9 at 4,800M and 42.4 / 24.1 at 32,800M in the wide run, 42.8 / 25.9 at 30,400M in the base.

**It is what each side has to choose, not an imbalance in play** (2026-12-26; 8,192 sampled self-play games a network, wide at
32,800M / base at 30,400M). The head corrects 20 outputs: the event branches, done, the DEFCON value (How I Learned to Stop
Worrying) and the region (Chernobyl). In the wide run the branch and done rows are the same size on both sides (4.2 / 4.2 /
4.2 US, 4.6 / 4.6 / 5.1 USSR). The squared gap is the DEFCON rows (about 55%; the US meets that choice 4 times as often) and
the region rows (about 45%), which are exactly zero for the USSR because Chernobyl's choice is always the US's. Two or more
of these options are open in 0.3% of decisions. Between the top two, in the wide run (base in brackets):

| choice | n | median logit margin | margin under 0.25 | mean probability of the top |
|:---|---:|---:|---:|---:|
| US, branch | 691 (660) | 4.64 (4.82) | 1.3% (1.4%) | 0.951 (0.957) |
| USSR, branch | 6,778 (6,925) | 4.46 (4.21) | 0.4% (0.3%) | 0.976 (0.972) |
| US, DEFCON value | 2,032 (1,786) | 4.65 (4.88) | 1.1% (1.4%) | 0.931 (0.935) |
| USSR, DEFCON value | 507 (455) | 2.30 (2.25) | 4.5% (9.9%) | 0.802 (0.781) |
| US, region | 1,625 (1,587) | 1.02 (0.88) | 13.9% (18.0%) | 0.602 (0.583) |

The logit spread (largest less smallest option, 10th / 50th / 90th percentile) over all of a side's choices is 2.0 / 6.0 / 7.9 for
the US and 3.3 / 4.5 / 5.5 for the USSR in the wide run. The US's branch choices are as decided as the USSR's; the near ties are Chernobyl's
region, about one choice in five games. It is unlikely to affect play noticeably; whether the close region choices are truly
close in value was not measured.
