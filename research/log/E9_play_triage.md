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
