# P59: the last-play block, the first run (a branch of R185, 2026-11-29)

**Conclusion.** Branched into the block at 19,200M and trained 800M, the network is level with its control (51.0%
± 0.8) and uses the block a little: zeroing it costs 0.8 points, and on people's positions it answers and restores
about one point more often than the control, a gain that disappears when the block is zeroed. The direction is the
one the plan expected; the size is a tenth to a fifth of the gap to people. The from-scratch run is the test of
what the information is worth.

Plan: [`../plans/P59_last_play_memory.md`](../plans/P59_last_play_memory.md).

**The run** (owner's form; the running session). Arm: `...+R185@19200M+A42`, R185 from its 19,200M state into
`last_play` (the new columns zero), 800M alone on the GPU. Control: R185's own 19,200-20,000M. SWAs
19,920-20,000M, greedy.

| | arm | control |
|:---|---:|---:|
| arm against control, 2,000 deals a side | 51.0% ± 0.8 (as US 49.1, as USSR 51.3) | |
| against J1's best | 68.2% | 66.5% |
| against B6's soup | 59.8% | 61.8% |
| against R181's best | 54.9% | 55.9% |
| the arm with the block zeroed at evaluation, against the arm | 49.2% ± 0.8 | |
| the zeroed arm against the control | 49.6% | |

**The habits on people's positions** (every second action round of the human corpus; the person's play, the
control's and the arm's from the same position, the arm deciding its own seat; the converter fills the record
from the log's previous board, and the block is non-zero at 71-77% of the arm's decisions; CPU; a session probe;
`data/reports/p59_habits_*.json`, untracked):

| | people | control | arm | arm, block zeroed |
|:---|---:|---:|---:|---:|
| US (7,632): answers where the opponent just added influence | 18.3% | 12.0% | 13.2% (+1.2 ± 0.3) | 12.5% |
| US: restores a battleground just broken | 34.2% | 20.9% | 22.1% (+1.2 ± 0.7) | 20.9% |
| US: places in a contested battleground (points) | 0.828 | 0.767 | 0.781 | 0.767 |
| US: adds to a battleground it already controls (points) | 0.092 | 0.020 | 0.024 | 0.023 |
| USSR (5,135): answers where the opponent just added influence | 19.8% | 10.5% | 11.5% (+1.0 ± 0.4) | 10.8% |
| USSR: restores a battleground just broken | 34.1% | 20.5% | 21.5% (+1.0 ± 0.9) | 20.1% |
| USSR: adds to a battleground it already controls (points) | 0.141 | 0.029 | 0.022 | 0.023 |

* The two habits that depend on the last play move in both seats and return to the control's level with the
  block zeroed; reinforcing a held battleground, which does not depend on it, does not move.
* The arm puts less into Europe as the US than the control (0.180 against 0.211 points a play), zeroed or not: a
  drift of the 800M, not the block's.

**What it does not show.** What a network trained with the block from the start does with it: this one met the
block at 19 billion steps and a low rate, with every weight already fitted to play without it.
