# E9 log: the wide network's rate drop, as a rollback (written 2026-12-25, before launch)

**Owner, 2026-12-25:** run the wide network's rate drop after the current arm; a factor of 3 may be too aggressive; and instead of
continuing a run that has stopped improving, roll back the steps that did not improve, so that the drop has a control.

**The branch: `E9-A53-R219-S45@30400M+R231`.** The width run's saved state at 30,400M with one change, a constant learning rate of 5e-5
(half its 1e-4, where it has sat since 9,600M). Optimiser moments kept, the run's own flags and view, 2,400M steps to 32,800M, alone on
the GPU after P68's arm U. **The control** is the width run's own 30,400-32,800M at 1e-4, which gained nothing beyond noise against the
fixed opponents.

**Reads** at 31,200, 32,000 and 32,800M, 400M averages for both, greedy, keyed chance: the branch against the width run at the same step
(4,000 deals a side at the first two reads and 8,000 at the last, by seat), and both against J1's best, B6's soup and R185 (1,000 a side). With each: the training figures and the
layers' turn per 10M steps of both, and the branch against its own average 800M earlier.

**Provisional rule** (2026-12-25, replacing 51.5% / 50.7% on 2,000 deals): at 32,800M on 8,000 deals a side (standard error about 0.3) the
drop helped at 51.0% or more against the width run at the same step, did nothing at 50.4% or under, and is a small gain in between. The
final thresholds are set from the reference below and written here before the branch's first read.

**The reference: the base's threefold drop (R226, 3e-5 from 28,800M) on the new averages.** The first rule came from R226's 80M averages. A
400M average gives a network at 1e-4 about a point and one at 3e-5 nothing visible
([`E9_long_weight_averages.md`](E9_long_weight_averages.md)), so R226 was replayed, 2,000 deals a side, keyed chance (the 80M column's
matches were played earlier, their report records no chance mode):

| R226 against the base at 30,400M | 80M averages | 400M averages | 400M, by seat (US / USSR) |
|:---|---:|---:|---:|
| at 30,400M (+1,600M, the same step) | 51.4% | 50.3% +- 0.63 | 51.6 / 49.0 |
| at 31,200M (+2,400M, the base 800M behind) | 52.5% | 51.7% +- 0.63 | 52.5 / 50.9 |

At equal steps the threefold drop is no longer distinguishable from no gain. The second row is at the branch's own final distance,
+2,400M, but the base has no steps past 30,400M, so it equals an equal-step figure only if the base would have stood still for 800M. Each fall
from the 80M column (1.1 and 0.7 points) is within the noise of two matches; both have the expected sign.

**Checked before launch:** `launch_flags.py --diff` against the width run shows the rate's flags and the length only; the state loads and
its rate changes from 1e-4 to 5e-5. A GPU smoke test beside arm U ran out of memory, so the first updates are checked at launch.
Engine and bindings since the width run's last build: only a step counter was added.
