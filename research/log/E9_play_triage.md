# Where a network's card play differs from a person's, from the same position (2026-11-27)

**Conclusion.** From the same positions, R185 differs from people most in these ways, each many standard errors
wide:

* **it almost never adds to a battleground it already controls** (0.024 points a play against 0.112, a fifth; a
  tenth in turns 1-3);
* **it attacks where people consolidate:** 40% more points into countries the opponent controls, 44% more plays
  that break an opponent's battleground and leave it contested, 18% more coups, 19% more Events; 19% fewer cards
  used for influence;
* **it answers the opponent's last move less:** it places where the opponent just added influence in 11.5% of plays
  (people 19.0%) and restores a battleground just broken in 19.5% (people 34.9%);
* **it puts less into Europe** (0.159 points a play against 0.228), least in turns 1-3;
* **late (turns 8-10) it places less everywhere:** half as many points into contested battlegrounds, and it loses
  control of a battleground in its own play 2.8 times as often.

**Question** (owner, 2026-11-27): triage -- find where the network differs from people without naming the quirk in
advance, then price each difference before any GPU is spent on it.

**Instrument, step 1.** Every action round of every human game of the corpus that converts (262 games, 25,581
action rounds): the position the person faced at the card choice (the converter's state, hands solved; its board
equal to the log's), what the person's card play did to the board (the log), and what the network's card play does
from the same position (greedy, played out to the end of the play). Both plays are reduced to the same features.
R185 (snapshot at 15,330M), CPU, the running worktree's engine build; a session probe;
`data/reports/play_feature_triage_r185.json` (untracked). Points are influence points a play; the other rows are
the share of plays.

| feature of a card play | people | R185 | network - people | ratio |
|:---|---:|---:|---:|---:|
| adds to a battleground it already controls (points) | 0.112 | 0.024 | -0.087 ± 0.003 | 0.22 |
| card used for influence | 47.4% | 38.4% | -9.1 ± 0.3 | 0.81 |
| places where the opponent controls (points) | 0.449 | 0.628 | +0.179 ± 0.009 | 1.40 |
| places in a contested battleground (points) | 0.808 | 0.659 | -0.149 ± 0.008 | 0.82 |
| breaks the opponent's battleground, leaving it contested | 10.9% | 15.7% | +4.8 ± 0.3 | 1.44 |
| answers where the opponent just added influence (n 15,221) | 19.0% | 11.5% | -7.5 ± 0.3 | 0.60 |
| restores a battleground just broken (n 3,889) | 34.9% | 19.5% | -15.4 ± 0.7 | 0.56 |
| card played as an Event | 23.1% | 27.5% | +4.4 ± 0.3 | 1.19 |
| takes control of a battleground | 34.3% | 29.5% | -4.8 ± 0.3 | 0.86 |
| placed in Europe (points) | 0.228 | 0.159 | -0.069 ± 0.005 | 0.70 |
| card used for a coup | 18.2% | 21.4% | +3.2 ± 0.3 | 1.18 |
| removes opponent influence from a battleground | 13.0% | 15.9% | +2.9 ± 0.2 | 1.22 |
| loses control of a battleground in its own play | 1.5% | 2.8% | +1.3 ± 0.1 | 1.88 |
| placed in Africa (points) | 0.336 | 0.277 | -0.058 ± 0.007 | 0.83 |
| placed in South America (points) | 0.246 | 0.287 | +0.041 ± 0.005 | 1.17 |
| card used for the Space Race | 8.4% | 9.9% | +1.5 ± 0.2 | 1.18 |
| influence placed (points) | 1.653 | 1.572 | -0.081 ± 0.011 | 0.95 |

Level within noise or under 5%: placements in Asia, the Middle East and Central America, realignments, taking
control of a non-battleground.

By phase and seat, the largest:

| | people | R185 |
|:---|---:|---:|
| turns 1-3: adds to a battleground it already controls (points) | 0.087 | 0.008 |
| turns 1-3: removes opponent influence (points) | 0.268 | 0.427 |
| turns 1-3: card used for a coup | 15.8% | 21.9% |
| turns 1-3: placed in Europe (points) | 0.306 | 0.207 |
| turns 8-10: places in a contested battleground (points) | 0.609 | 0.319 |
| turns 8-10: answers where the opponent just added influence | 23.5% | 9.4% |
| turns 8-10: restores a battleground just broken | 40.6% | 16.8% |
| turns 8-10: loses control of a battleground in its own play | 1.9% | 5.2% |
| USSR: places where the opponent controls (points) | 0.479 | 0.707 |
| USSR: breaks the opponent's battleground, leaving it contested | 11.1% | 17.1% |

**What step 1 does not show.** That people are right. The positions are people's, which a network seldom reaches
by itself; the corpus is a mixed field with report bias; one network.

## Step 2: nudging the network toward what people do, and pricing it (2026-11-27)

**Verdict: none of the nudges is worth anything against the network itself or against the Europe Control
exploiter.** Reinforcing a held battleground is free for the US (-0.4 / +0.6 points) and leans positive for the
USSR (+2.8); answering the opponent's last move, favouring contested battlegrounds and favouring influence each
cost 3 to 6 points. No nudge lowers the exploiter's Europe Control wins (38.6% -> 39-45%). The differences from
people in step 1 are real and, against the opponents we have, not weaknesses.

**Instrument.** R181 (13,440-13,520M), greedy, 1,000 games a matchup on the same deals, CPU; one seat nudged, the
other the unmodified network or R186's USSR. A nudge adds 1.5 to the logits of one class of moves while the side
is the phasing side, so the network keeps its own ranking inside the class and moves only where it was close
already. `data/reports/soft_bias_r181.json` (untracked). One standard error of a score is 1.6; the deals are
shared.

| class nudged (+1.5) | moves changed a game | US nudged vs itself: US score | US nudged vs the exploiter: US score | USSR wins by Europe Control | USSR nudged vs itself: USSR change |
|:---|---:|---:|---:|---:|---:|
| none | | 53.7% | 54.4% | 38.6% | |
| battlegrounds it already controls | 4.5 | 53.3% | 55.0% | 39.4% | +2.8 |
| Europe's battlegrounds it already controls | 2.2 | 51.7% | 54.2% | 38.9% | |
| battlegrounds held at exactly control with the opponent present | 1.7 | 52.9% | 54.0% | 40.4% | +1.9 |
| the same, Europe only | 0.5 | 52.6% | 53.8% | 39.4% | |
| where the opponent just added influence | 3.6 | 50.1% | 51.3% | 41.3% | |
| contested battlegrounds | 10.8 | 50.0% | 50.0% | 44.1% | |
| minus 1.5 on countries the opponent controls | 2.7 | 52.2% | 54.9% | 39.4% | |
| Ops for influence, at the mode choice | 7.8 | 49.0% | 48.8% | 44.7% | |
| held battlegrounds + answer + minus the opponent's countries | 9.4 | 51.7% | 51.2% | 42.2% | +0.5 |

**Reading.** Played against this network, people's habits do not beat it; whatever strong people do to beat it is
not one of these habits taken alone. And note the unmodified US already beats the exploiter overall (54.4%):
since R181 the Europe route replaces other USSR wins more than it adds to them.

**What it does not show.** One strength of nudge, one network, greedy; a habit could matter in combination with a
plan, or against an opponent that plays as people do.

## The searched player on the same positions (2026-11-27)

**Verdict: search shares the network's habits.** On every feature where the network differs from people, the
rollout root's card play is the raw network's to within a few percent of the gap. So search cannot teach these
behaviours however well it distils; it does not have them.

7,964 of the positions above (every third action round), R185 at 15,330M: the person's play (the log), the raw
network's (greedy), and the rollout root's on the same network (`rollout:<checkpoint>`, the measured player:
4 candidates, 16 worlds, horizon 4, rule z2), each card play played out to its end. CPU;
`data/reports/search_triage_r185.json` (untracked).

| feature of a card play | people | raw network | searched | searched - raw | share of the gap to people closed |
|:---|---:|---:|---:|---:|---:|
| adds to a battleground it already controls (points) | 0.113 | 0.025 | 0.023 | -0.003 ± 0.002 | -3% |
| card used for influence | 47.5% | 38.2% | 38.8% | +0.6 ± 0.3 | +7% |
| answers where the opponent just added influence | 19.7% | 12.0% | 12.6% | +0.5 ± 0.2 | +7% |
| restores a battleground just broken | 35.7% | 19.3% | 20.5% | +1.2 ± 0.6 | +7% |
| breaks the opponent's battleground, leaving it contested | 10.1% | 15.4% | 15.1% | -0.3 ± 0.3 | +5% |
| places where the opponent controls (points) | 0.449 | 0.614 | 0.601 | -0.013 ± 0.008 | +8% |
| places in a contested battleground (points) | 0.808 | 0.671 | 0.666 | -0.004 ± 0.006 | -3% |
| card played as an Event | 23.1% | 27.6% | 26.7% | -0.9 ± 0.3 | +20% |
| card used for a coup | 17.9% | 21.0% | 20.5% | -0.5 ± 0.2 | +16% |
| placed in Europe (points) | 0.240 | 0.163 | 0.162 | -0.002 ± 0.004 | -2% |
| takes control of a battleground | 32.9% | 28.6% | 28.8% | +0.2 ± 0.3 | +4% |

The root takes its candidates from the network's four most probable moves and plays them out with the network on
both sides, so it can re-rank what the network already considers against an opponent that plays as the network
does; it has no way to arrive at a habit neither has.

**Where this leaves the triage.** Self-play does not produce these behaviours, the plain exploiters do not punish
their absence, search does not show them, and nudged in they gain nothing against the opponents we have. Either
they are not weaknesses, or the only opponents that make them matter are people.
