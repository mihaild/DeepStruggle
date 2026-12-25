# E9 log: the wide network's rate drop, as a rollback (written 2026-12-25, before launch)

**Owner, 2026-12-25:** run the wide network's rate drop after the current arm; a factor of 3 may be too aggressive; and instead of
continuing a run that has stopped improving, roll back the steps that did not improve, so that the drop has a control.

**The branch: `E9-A53-R219-S45@30400M+R231`.** The width run's saved state at 30,400M with one change, a constant learning rate of 5e-5
(half its 1e-4, where it has sat since 9,600M). Optimiser moments kept, the run's own flags and view, 2,400M steps to 32,800M, alone on
the GPU after P68's arm U. **The control** is the width run's own 30,400-32,800M at 1e-4, which gained nothing beyond noise against the
fixed opponents.

**Reads** at 31,200, 32,000 and 32,800M, 400M averages for both, greedy, keyed chance: the branch against the width run at the same step
(2,000 deals a side, by seat), and both against J1's best, B6's soup and R185 (1,000 a side). With each: the training figures and the
layers' turn per 10M steps of both, and the branch against its own average 800M earlier.

**Rule:** the drop helped if the branch scores 51.5% or more against the width run at 32,800M; it did nothing under 50.7%.

**Two limits known beforehand.** The 51.5% comes from the base's threefold drop (R226), which read 51.4% at equal steps on 80M averages.
A 400M average gives a network at 1e-4 about a point and one at 3e-5 nothing visible ([`E9_long_weight_averages.md`](E9_long_weight_averages.md)),
so the same drop may read lower here. And a match of 2,000 deals has a standard error of about 0.6 points, so the two thresholds are
little more than one standard error apart.

**Checked before launch:** `launch_flags.py --diff` against the width run shows the rate's flags and the length only; the state loads and
its rate changes from 1e-4 to 5e-5. A GPU smoke test beside arm U ran out of memory, so the first updates are checked at launch.
Engine and bindings since the width run's last build: only a step counter was added.
