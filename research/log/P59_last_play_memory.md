# P59: the last-play block -- a branch of R185, then from scratch (2026-11-29 / 30)

**Conclusion.** A network trained with the block from the start comes to depend on it -- zeroing it costs 2.4,
3.2 and 4.4 points at 800M, 1,600M and 2,400M -- and is about one point ahead of the same recipe without it
(+0.6, +1.5, +1.1; 51.1% ± 0.8 at 2,400M). On people's positions it answers the opponent's last placement 1.6-1.8
points more often than its control and restores a just-broken battleground 0.9-1.7 points more often, against
gaps to people of 6-10 and 12-15 points: the same size as the late branch showed. So the information is used, and
it is not what separates these networks from people's play.

Plan: [`../plans/P59_last_play_memory.md`](../plans/P59_last_play_memory.md).

## Run 0: a branch of R185 at 19,200M

Level with its control (51.0% ± 0.8); zeroing the block costs 0.8 points; the two habits +1 point.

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

## Run 1: from scratch (`E9-A43-R169-S45`)

S2's recipe and seed with `last_play` added (A43), 2,400M; the control is S2 (`E9-A39-R169-S45`) at the same
windows. Strength reads by the running session, 2,000 deals a side, greedy:

| window | arm against S2 | as US / as USSR | the arm with the block zeroed, against S2 | cost of zeroing |
|:---|---:|---:|---:|---:|
| 720-800M | 50.6% ± 0.8 | 43.6 / 56.2 | 48.2% | 2.4 |
| 1,520-1,600M | 51.5% ± 0.8 | 49.0 / 52.2 | 48.3% | 3.2 |
| 2,320-2,400M | 51.1% ± 0.8 | 47.0 / 53.9 | 46.7% | 4.4 |

**The habits on people's positions**, the 2,320-2,400M SWAs (the same probe and positions as run 0; the block
non-zero at 76% of the arm's US decisions and 71% of its USSR ones; `data/reports/p59_scratch_habits_*.json`,
untracked):

| | people | S2 | arm | arm, block zeroed |
|:---|---:|---:|---:|---:|
| US (7,632): answers where the opponent just added influence | 18.3% | 12.4% | 14.1% (+1.6 ± 0.4) | 11.9% |
| US: restores a battleground just broken | 34.2% | 22.0% | 23.0% (+0.9 ± 0.9) | 20.7% |
| US: adds to a battleground it already controls (points) | 0.092 | 0.032 | 0.041 (+0.010 ± 0.003) | 0.042 |
| US: breaks the opponent's battleground, leaving it contested | 10.1% | 13.9% | 15.5% | 15.9% |
| US: placed in Europe (points) | 0.268 | 0.260 | 0.203 | 0.181 |
| USSR (5,135): answers where the opponent just added influence | 19.8% | 10.2% | 12.0% (+1.8 ± 0.5) | 9.6% |
| USSR: restores a battleground just broken | 34.1% | 19.3% | 21.0% (+1.7 ± 1.1) | 18.3% |
| USSR: adds to a battleground it already controls (points) | 0.141 | 0.064 | 0.054 | 0.062 |
| USSR: breaks the opponent's battleground, leaving it contested | 10.7% | 18.7% | 21.4% | 20.1% |

* **Answering and restoring move with the block and fall to or under S2's level without it**, in both seats;
  reinforcing a held battleground and the Europe share differ from S2's zeroed or not, so they are this run's
  drift, not the block's.
* **Dependence without a gain of its size:** the network loses 4.4 points without the block and is 1.1 ahead of
  one that never had it, so most of what it reads there replaces something S2 does another way.
* **It breaks more, not less:** the arm attacks the opponent's battlegrounds more often than S2 in both seats,
  further from people.

**What it does not show.** One seed, 2,400M, against a control of the same family: both are measured in
self-play, where seeing the last move has never been where the weakness shows. The opponent heads
(`--aux-opp-card`, `--aux-opp-hand`) are not run.
