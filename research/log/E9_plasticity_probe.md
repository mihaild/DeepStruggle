# Can the network at 20 billion steps still learn? A plasticity probe (2026-11-30)

**Conclusion.** Yes, by this probe. Given a new supervised target, R185's weights at 20,000M fit it as fast as
T1's at 2,400M (slightly behind at 500 steps, ahead from 2,000 on, both seats), no units have died and the
trunk's output has not lost rank. What has changed is the size of the weights: the trunk's are 13 to 60 times a
fresh network's and still growing, which under layer normalisation shrinks the relative size of each step -- not
enough to slow this fit at lr 3e-4, untested at the 1e-4 the line trains at. So a late branch of R185 that stays
level can be read as a statement about the ceiling.

**Why.** P60's late branches ([`../plans/P60_early_branch_screen.md`](../plans/P60_early_branch_screen.md)) test
a change at 19,200M, where the line's level is its recipe's ceiling; the owner's caution was that a network there
may have lost the ability to learn, which would make a level result unreadable.

**The probe** (the running session; CPU, no training run). Networks: (a) T1 at 2,400M, (b) T1 at 9,600M, (c) R185
at 20,000M, and fresh networks of both architectures (A39, A40). Target: the engine-labelled card-and-board
labels of `tools/scripts/card_board_targets.py` (what a held card's event would do on this board), a fresh probe
head, the whole trunk trained, Adam at lr 3e-4, batch 512, 8,000 steps; 209,114 positions from 9,000 self-play
games (3,000 from each of a, b, c), each in its network's own observation; 20% of games held out, the same draw
for all.

Held-out within-card R² on event outcomes, after 500 / 2,000 / 8,000 steps:

| | US network | USSR network |
|:---|---:|---:|
| (a) T1, 2,400M | 0.274 / 0.441 / 0.458 | 0.263 / 0.416 / 0.428 |
| (b) T1, 9,600M | 0.254 / 0.450 / 0.480 | 0.248 / 0.434 / 0.444 |
| (c) R185, 20,000M | 0.264 / 0.464 / 0.485 | 0.248 / 0.438 / 0.453 |
| fresh | 0.301 / 0.418 / 0.376 | 0.320 / 0.400 / 0.348 |
| trunk frozen, head only, 8,000 steps: a / b / c / fresh | 0.390 / 0.417 / 0.428 / 0.29 | 0.368 / 0.392 / 0.408 / 0.29 |

The trained networks reach the same training fit (0.72-0.73); the fresh one fits the training set further
(0.88-0.89) and generalises worse.

The trunk's units and weights (16,384 rows a side; 1,120 units):

| | (a) | (b) | (c) | fresh |
|:---|---:|---:|---:|---:|
| units zero on every row, US / USSR | 7 / 7 | 14 / 9 | 13 / 14 | 4-5 |
| units active on under 1% of rows | 16 / 14 | 24 / 19 | 26 / 25 | 43-58 |
| effective rank of the trunk's output (participation ratio) | 202 / 216 | 224 / 228 | 232 / 237 | 222-224 |
| weight norm over fresh: board / card / global / fusion | 18 / 25 / 6 / 14 | 37 / 52 / 11 / 31 | 43 / 60 / 13 / 36 | 1 |
| head input layers over fresh | 13-17 | | 32-47 | 1 |

* **No loss of plasticity on this task:** (c) is 0.01-0.015 behind (a) at 500 steps and 0.02-0.03 ahead from
  2,000 on. About 1% of units are dead; the rank is a little higher late than early.
* **The weights keep growing**, and that is the one mechanism visible: during the fit (c)'s trunk weights moved
  12-20% against 27-37% for (a). Its output still moved as far (5.6 times its spread against 4.2), so the fit was
  not slowed -- at 3e-4. R185 trains at 1e-4, a relative step three times smaller again.
* **The trained trunk now holds more of this target than a fresh one**, and more late than early (frozen: 0.39,
  0.42, 0.43 against 0.29), where the E6 trunks held no more than an untrained one
  ([`../findings/training/trunk_depth_and_state.md`](../findings/training/trunk_depth_and_state.md)); the setups
  differ (head, positions), so the two numbers are not on one scale.

**What it does not show.** A supervised fit with a fresh optimiser at 3e-4 is not the RL update at 1e-4 with the
optimiser's own state: the probe says the weights can still be moved, not that the training in place moves them.
If L5 is level, the next test of that is the weights' growth itself (weight decay on the trunk, or a rescaling of
the trunk's weights that leaves the function unchanged), not another probe.
