# P60: the recipe changes as branches of the main line (2026-11-30)

**Conclusion (so far).** One change leads: twice the data per update, branched from T1 at 2,400M, is 53.2% ± 0.8
against T1 at 4,000M on the same number of games (half the updates), up from 49.4% at 3,200M, and 56.1% at the
same number of updates. Everything else is level: at the ceiling, the entropy bonus off 51.2%, the value-loss
rows weighted by their share 50.2% and a reference refreshed every 5 million steps 49.6% (each ± 0.8 against R185
at 20,000M), each doing what it was meant to do to the training; early, the advantage filter 51.1% at 3,200M and 50.1% at 4,000M.
It kept a lead of 2 to 3 points on the same games to 5,600M. **Its late twin does not lift the ceiling:** R185
from 19,200M on twice the data is 49.1% ± 0.8 against R185 at the same number of updates. The early critic arm
was dropped.

Plan: [`../plans/P60_early_branch_screen.md`](../plans/P60_early_branch_screen.md); the audit the changes come
from: [`E9_training_audit_checked.md`](E9_training_audit_checked.md). Runs and reads by the running session.

## The late branches: R185 at 19,200M, 800M, one change each

SWAs 19,920-20,000M, greedy; against R185's SWA of the same window 2,000 deals a side, the references 1,000.

| | change | against R185 (as US / as USSR) | J1's best | B6's soup | R181's best |
|:---|:---|---:|---:|---:|---:|
| R185 (control) | | | 66.5% | 61.8% | 55.9% |
| R200 | `--entropy-coef 0` (zero-avoiding term kept at 0.003) | 51.2% ± 0.8 (50.5 / 50.3) | 67.7% | 61.6% | 54.8% |
| R201 | `--predeal-value-coef 0.03 --afterstate-value-coef 0.27` | 50.2% ± 0.8 (50.1 / 48.9) | 66.5% | 60.5% | 54.3% |
| R202 | `--ref-update-freq 5000000` | 49.6% ± 0.8 (49.1 / 48.6) | 68.3% | 63.4% | 55.5% |

**R200, the entropy bonus off.** Training means over 19,600-20,000M beside R185's: policy entropy 0.638 against
0.788; per-update KL 0.0014 both; DEFCON-1 endings of the sampled games 10.3% against 12.1%; held scoring card
2.2% against 2.0%. Greedy against its own sampled play 64.0% ± 1.1 (R181: 81.2%). By how settled the game is
(|v_win| under 0.5 / 0.5-0.8 / over 0.8; one rollout each):

| | share of rows | entropy | top probability | PPO gradient on the policy heads (US) |
|:---|---:|---:|---:|---:|
| R185 | 55 / 25 / 20% | 0.69 / 0.75 / 1.30 | 0.75 / 0.74 / 0.58 | 0.123 / 0.079 / 0.056 |
| R200 | 53 / 26 / 21% | 0.55 / 0.60 / 1.00 | 0.80 / 0.79 / 0.67 | 0.121 / 0.074 / 0.040 |

* The policy sharpens by about a fifth in every bin; decided positions stay about 1.8 times flatter than close
  ones with or without the bonus, so that flatness is the positions' (many near-equal moves under win/loss), not
  the bonus's.

**R201, the extra critics by share of rows.** Over the leg, R201 against R185 at the same steps: main value loss
0.0825-0.0829 against 0.0825-0.0827; pre-deal 0.1266-0.1275 against 0.1260-0.1270; afterstate after a decision
0.0495-0.0499 against 0.0495-0.0496; main critic AUC 0.812-0.814 against 0.813-0.814; explained variance 0.878-0.880
against 0.879-0.880.

* **One head, not three critics** (a correction to this record's wording and the audit's): the decision, pre-deal
  and afterstate rows all fit each side network's one win head; the coefficients weight three kinds of row in its
  loss.
* **On the same games** (1,696 games of R185's play from its 20,000M state, both SWAs, paired bootstrap over
  games): R201 minus R185 is zero to three decimals on every kind of row, every interval within ± 0.002 AUC and
  ± 0.0005 Brier -- US decision rows AUC 0.846 / 0.846 (turns 1-3: 0.740 / 0.741), pre-deal 0.861 / 0.861,
  afterstate 0.856 / 0.856; USSR 0.844 / 0.845, 0.860 / 0.860, 0.854 / 0.854. The two networks' values correlate
  0.998.
* So a thirty-third of the weight on the pre-deal rows cost the head nothing and gave the decision rows nothing:
  at a converged state the weighting is harmless.

**R202, the slow reference.** Training means over 19,600-20,000M beside R185's: entropy 0.789 against 0.788;
per-update KL 0.00035 against 0.00036; clip fraction 1.42% against 1.46%; DEFCON-1 endings 11.9% against 12.1%.
KL to the reference through a cycle (77 iterations), by tenth: 0.0025 / 0.0057 / 0.0073 / 0.0084 / 0.0091 /
0.0098 / 0.0103 / 0.0107 / 0.0111 / 0.0114 (R185: 0.0003 to 0.0025 over its 4 iterations, linear).

* The distance from the reference grows fast and then flattens near 0.011: in 5 million steps the policy does not
  travel further than it does in its first million. No stall at any point.
* **Step to step** (each 80M SWA against the one before, 1,000 deals a side, nine steps over 19,280-20,000M):
  R202 51.3 / 52.2 / 49.5 / 50.8 / 51.0 / 51.3 / 50.8 / 50.3 / 50.7 (mean 50.9, sd 0.74); R185 49.0 / 49.2 / 49.1
  / 50.5 / 51.3 / 51.8 / 50.6 / 49.9 / 52.6 (mean 50.4, sd 1.27). A smaller spread under the slow reference, not
  separable from noise on nine reads (p about 0.15), and the step gains do not add up: R202 at 20,000M is 49.6%
  against R185 at 20,000M.

## The early branches: T1 at 2,400M, one change each

SWAs of the last 80M, greedy; against T1's SWA 2,000 deals a side (per seat raw), B6's soup 1,000.

| | change | window | against T1, same games (as US / as USSR) | against T1, same updates | B6's soup: arm / T1 same games |
|:---|:---|:---|---:|---:|---:|
| E5 (R205) | `--num-envs 1024 --batch-size 32768` (`--ref-update-freq 400000`) | 3,200M | 49.4% ± 0.8 (44.0 / 53.8) | | 35.9% / 37.5% |
| | | 4,000M | **53.2% ± 0.8** (48.0 / 56.9) | **56.1% ± 0.8** (52.0 / 58.2), T1 at 3,200M | 42.4% / 40.6% |
| | | 4,800M | 52.1% ± 0.8 (47.9 / 55.2) | | 45.6% / 41.3% |
| | | 5,600M | 52.1% ± 0.8 (49.4 / 53.2) | 56.6% ± 0.8 (54.4 / 57.4), T1 at 4,000M | 46.0% / 43.4% |
| E1 (R203) | `--adv-filter-quantile 0.5 --adv-filter-scope side` | 3,200M | 51.1% ± 0.8 (45.0 / 55.5) | | 36.5% / 37.5% |
| | | 4,000M | 50.1% ± 0.8 (46.0 / 52.6) | | 40.6% / 40.6% |

* **E5 keeps its lead to the end of its leg:** 2 to 3 points on the same games from 4,000M to 5,600M (49.4 /
  53.2 / 52.1 / 52.1), 6 to 6.5 on the same updates, and against the soup 1.8 to 4.3 over T1 at the same step. The
  lead appeared between 800M and 1,600M of games and then held; it did not keep widening. Over the leg beside T1:
  per-update KL 0.0008 against 0.0009-0.0010, clip fraction 3.3% against 4.2-4.4%, explained variance 0.861
  against 0.855, the US's self-play win rate 0.434 against 0.458 (the gain is mostly the USSR's).
* **E5 at first:** level after 800M of games on half the updates, ahead by 3.2 after 1,600M: an update on twice the data
  is worth more than two updates on half of it. Against the soup it stands where T1's curve would be some 400M
  later. GPU memory 11.3 GB; 67-76k steps a second beside another trainer (a 512-game trainer 45-66k).
* **E1:** over 2,400-3,200M beside T1 -- entropy 0.949 against 1.132, KL to the reference 0.0036 against 0.0032,
  clip fraction 4.9% against 4.4%, DEFCON-1 endings 15.1% against 20.9%; half of each seat's rows kept, their
  mean normalised advantage 1.12. A sharper policy at the same update size; level at 4,000M, the 3,200M lead not
  held: no gain in learning speed.

## The late twin of E5: R185 at 19,200M on twice the data (L5, R206)

`--num-envs 1024 --batch-size 32768 --ref-update-freq 400000`, all else R185's, to 20,800M (the control's 800M of
updates). SWAs of the last 80M, greedy, 2,000 deals a side.

| L5's window | against R185, same updates | against R185, same games |
|:---|---:|---:|
| 20,000M (800M of games) | 50.9% ± 0.8, R185 at 19,600M (50.0 / 50.3) | 50.8% ± 0.8 (50.6 / 49.9) |
| 20,800M (1,600M of games) | **49.1% ± 0.8**, R185 at 20,000M (48.1 / 48.9) | |

* **The ceiling does not lift.** Level after 800M of games and level after 1,600M, where E5 had its lead. At
  20,800M against the references: J1's best 67.7%, B6's soup 61.4%, R181's best 56.1% -- R185's own and the other
  late branches' numbers.
* Where the line still climbs (lr 3e-4, 2,400M) twice the data is worth 2 to 3 points; where it has flattened (lr
  1e-4, 19,200M) it is worth nothing. The rate cut at 10,400M had already bought what cleaner updates buy; the
  level at 20 billion steps is not held down by the noise of the update.

**Reading.** What the audit found is true of the recipe and does not hold the ceiling down: three of its changes,
each confirmed to act, are level within one standard error, and so is twice the data per update. More data per
update makes the climb cheaper (E5) without moving where it ends. By the plasticity probe
([`E9_plasticity_probe.md`](E9_plasticity_probe.md)) the network there can still learn, so these are statements
about the ceiling. They say nothing yet about learning speed, which the early branches measure.

**What it does not show.** 800M at lr 1e-4; one seed; no branch run past 20,000M.
