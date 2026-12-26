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

**Not reproduced by the rule: 4,000M is inside the band and 4,800M is above it.** The layers turn as the plain run's do, the
layers that are not held have the same norms within about 2% (the USSR's `pe_country.2` within 6%), and the KL, clip
fraction and explained variance agree.

**The likely cause, not shown: the plain run is in a dip at 4,800M.** Against J1's best it goes 50.6, 51.8, 49.0% and then
58.4% at 6,400M (an 80M average, [`P63_clean_base.md`](P63_clean_base.md)); the branch's 54.6% is about where a straight
line from 4,000M to 6,400M passes. In training self-play the plain run's US wins 45.8, 43.6, 40.8, 42.4, 43.7, 45.1% over
the 400M blocks from 3,600M to 6,000M, and the branch's 44.8, 44.5, 43.7% over the first three; the branch's gain is mostly
in the US seat (+3.9 over the plain run's own self-play, +0.9 as the USSR). How far two identical continuations drift
apart was never measured, and a real gain from holding the norms would look the same on one read.

**What it means for the arms after it.** The ± of a head-to-head is the noise of the games only. If drift alone can move two
continuations by 2 points, one read at 51% or 49% does not separate a recipe from the drift.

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
