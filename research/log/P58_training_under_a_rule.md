# P58 step A: exploiters trained under the repair rule (R198 / R199, 2026-11-29)

**Conclusion.** A player made to restore its just-broken battlegrounds, with 800M of training around the rule,
does not beat the model: +3.9 (US) and +3.6 (USSR) over the main under the same rule, +2.7 and +1.7 over the
main playing freely -- the level plain exploiters reach with no rule. The exploiters score the same with the rule
off, and with it off their play on people's positions is the main's: nothing of the habit was learned. Step B is
not run.

Plan: [`../plans/P58_training_under_a_rule.md`](../plans/P58_training_under_a_rule.md).

**The runs.** `...+R185@20000M+A41-R198` (US) and `+A41-R199` (USSR): the seat's network alone from R185's
20,000M state, every game against R185's 19,920-20,000M SWA greedy, plain win/loss, lr 1e-4, no zero-avoiding
term, the placement-only repair rule on the learner as a mask restriction, 800M each. Runs and reads 1-2 by the
running session (`tools/tournament.py --seat`, 1,000 deals, ± 1.6; the rule as a script on the agent).

## Reads 1 and 2: the score in the seat, the rule on and off

| | US greedy (sampled) | USSR greedy (sampled) |
|:---|---:|---:|
| R185's own network, rule off | 46.7 (30.8) | 49.9 (30.9) |
| R185's own network, rule on (the entry point) | 45.5 (30.8) | 48.0 (35.5) |
| the exploiter at +400M, rule on | 49.1 (41.5) | 52.8 (44.9) |
| the exploiter at +400M, rule off | 50.4 (42.1) | 51.2 (46.9) |
| the exploiter at +800M, rule on | **49.4** (45.0) | **51.6** (43.4) |
| the exploiter at +800M, rule off | 49.3 (42.6) | 50.7 (45.6) |

In the plan's bands: over the entry point by 3.9 and 3.6 -- between "+5 or more" and "within 2". The plain
exploiters of R181 (R182 / R183, no rule) reached +5.7 (USSR) and 0 (US).

## Read 3: play on people's positions, the rule off

The person's play, the main's and the exploiter's from the same position (the exploiter decides its own seat's
decisions, the main the other's); CPU; a session probe; `data/reports/p58_read3_r198_us.json`,
`p58_read3_r199_ussr.json` (untracked).

| | people | main | exploiter |
|:---|---:|---:|---:|
| US (7,632 action rounds): restores a battleground just broken | 34.2% | 20.9% | 20.6% |
| US: answers where the opponent just added influence | 18.3% | 12.0% | 12.7% |
| US: adds to a battleground it already controls (points) | 0.092 | 0.020 | 0.021 |
| US: card used for influence | 49.8% | 39.7% | 38.7% |
| USSR (12,786 action rounds): restores a battleground just broken | 33.6% | 18.8% | 19.0% |
| USSR: answers where the opponent just added influence | 19.4% | 11.7% | 11.8% |
| USSR: adds to a battleground it already controls (points) | 0.127 | 0.029 | 0.035 |
| USSR: breaks the opponent's battleground, leaving it contested | 11.1% | 15.0% | 15.8% |

No feature moves by more than a tenth of the main's gap to people.

**Reading.** The rule was followed while it was imposed and left nothing behind; the gain is ordinary exploiter
training. Holding as a habit, for a player that sees only the current board, is not what beats this model.

**What it does not show.** The rule is the mild one (about three placements a game); 800M at lr 1e-4; one
network. A player that holds *and* can see what was just done has not been tried: that is P59.
