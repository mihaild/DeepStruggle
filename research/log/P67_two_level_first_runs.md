# P67: the two-level network's first runs on our own card (2026-12-22)

**Conclusion so far.** From scratch the two-level network (size S) is ahead of the wide network at equal steps
-- 67.2% at 200M, 57.4% at 400M -- and runs at 18k steps a second against 99k, so after the same hours it is far
behind (26%). The lead at equal steps is real and shrinking; whether it turns into a higher level is what the
reads toward 3,200M are for. The run continues.

Plan: [`../plans/P67_two_level_network.md`](../plans/P67_two_level_network.md). Run by the running session on
the freed GPU after the width run was stopped at about 32,930M; read here from its logs
(`/home/claude/.claude/jobs/a922c15d/tmp/p67/`, runs under `/workspace/data/scratch/p66/smoke/`). The network:
the token transformer (3 blocks of width 128, 8 registers) once at each card choice, its output kept for the
play with the three inputs that say how old it is; the wide network (A53) deciding every step.

## Speed (the real trainer, minibatch 32,768)

| | steps a second | an update | GPU memory at its peak |
|:---|---:|---:|---:|
| the wide network (the width run) | about 99,000 | | |
| size S, 16-bit token blocks | 17,500 to 17,700 | 6.0 s | 12 to 15 GB |
| size S, 32-bit | 9,400 | 12.2 s | 13.8 GB |
| size M, 16-bit | 10,700 to 11,100 | 10.3 s | 13 to 17 GB |
| size M, 32-bit | 5,100 | 23.4 s | 14.1 GB |

A minibatch of 65,536 changes nothing. In the long run size S holds 18.1k to 18.4k; an iteration is about 1.5 s
of rollout and 6.8 s of update, so the update is four fifths of the time. The estimate before measuring was 18k
to 30k.

## The step size (30M steps an arm; level 2 at the base's rate, level 1 at a multiple of it after a 10M warm-up)

| level 1's rate | per-update KL, 20 to 30M | clip fraction | against the wide network at 30M |
|:---|---:|---:|---:|
| the wide network itself | 0.0023 | 0.121 | |
| x 1 | 0.0029 | 0.147 | 43.2% ± 1.0 |
| x 0.5 | 0.0027 | 0.136 | 47.9% ± 1.0 |
| x 0.25 | 0.0027 | 0.131 | 49.9% ± 1.0 |

A quarter of the rate was taken.

## From scratch, level 1 at a quarter rate

Greedy, keyed chance, against the wide network's and the base's own snapshots at the same step.

| step | against the wide network | against the base | J1's best: two-level / wide | B6's soup: two-level / wide | after the same hours, against the wide network |
|:---|---:|---:|---:|---:|---:|
| 200M | 67.2% ± 0.95 | 65.2% ± 0.96 | 12.1% / 9.3% | 8.2% / 5.3% | 26.4% ± 0.89 (the wide network then at 1,110M) |
| 400M | 57.4% ± 0.94 | 58.2% ± 0.93 | 17.5% / 15.8% | 12.7% / 10.2% | 26.1% ± 0.85 (at 2,210M) |

* Its training numbers sit on the wide network's: per-update KL 0.0020 to 0.0023 against 0.0018 to 0.0021, clip
  fraction 0.10 to 0.11, explained variance 0.80 to 0.81 against 0.81 to 0.82.
* Read against J1, the two-level network at 200M stands about where the wide one does at 290M, and at 400M
  about where the wide one does at 470M: an advantage in steps of roughly 1.45 falling to 1.2, at 5.4 times the
  cost of a step.
* The earlier transformer (J5) also led early and then stood still from 1,200M; the reads at 800M, 1,600M and
  3,200M are where this one is told from it. It is running on from 400M.

**What it does not show.** Anything past 400M; one seed; one size and one rate for level 1.
