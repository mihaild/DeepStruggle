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
another seed (below). The layers that are not held have the same norms within about 2% (the USSR's `pe_country.2` within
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

## The repeat, `E9-A53-R219-S45@2400M+S46` (prepared, not approved)

The direct measure of drift: the plain run's 2,400M to 4,800M again from the same saved state, nothing held, with seed 46 in
place of 45. On a resume that reseeds the action sampling and minibatch shuffling (torch, CUDA, numpy, Python) and the
environments' game seeds; the weights, `pi_ref`, the optimiser's state, the step count and the schedule are the state's, there
is no opponent pool, and every other flag is the same. Two things beside the seed: the games in progress at 2,400M are
dealt afresh, as on every resume (REPRODUCE's were too), and it runs on REPRODUCE's code, which is later than the plain run's.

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
10.9 at 4,800M and 42.4 / 24.1 at 32,800M in the wide run, 42.8 / 25.9 at 30,400M in the base. What that does to play was
not measured.
