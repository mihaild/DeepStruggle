# P60: the recipe changes as branches of the main line (2026-11-30)

**Conclusion (the late branches so far).** Three recipe changes, each run 800M from R185's 19,200M state, leave
the level where it is: the entropy bonus off 51.2%, the extra critics weighted by their share of rows 50.2%, a
reference policy refreshed every 5 million steps 49.6%, each ± 0.8 against R185 at 20,000M. Each did what it was
meant to do to the training (a sharper sampled policy; the same critics at a thirtieth of the weight; an anchor
four times further away) and none of that moved strength. The early branches and the late twin on twice the data
are running.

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

**Reading.** What the audit found is true of the recipe and does not hold the ceiling down: three of its changes,
each confirmed to act, are level within one standard error. By the plasticity probe
([`E9_plasticity_probe.md`](E9_plasticity_probe.md)) the network there can still learn, so these are statements
about the ceiling. They say nothing yet about learning speed, which the early branches measure.

**What it does not show.** 800M at lr 1e-4; one seed; no branch run past 20,000M.
