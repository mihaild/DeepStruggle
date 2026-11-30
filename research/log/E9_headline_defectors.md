# The headline and Defectors: what the main's policy does on people's positions (2026-11-30)

**Conclusion.** While the USSR cannot tell whether the US holds Defectors, R185 plays them as people do -- its
policy 65.0% and its 64-world search 66.4% of the positions where the US holds them (people 64.5%), decided by
the hand -- and its USSR does not headline US cards to be cancelled (1-2%). **Once the USSR knows the US holds
them, the pieces disagree:** the USSR headlines a US card 27-36% of the time; the searched US, answering that,
headlines Defectors 16% of the time; the raw US policy does not change at all, because the US's observation does
not show that its own card is known. The searched USSR assumes a US that headlines Defectors 65% and would meet
one that does so 16%. In R185's own games the USSR knows the US holds Defectors at 1.8% of headlines, about one
game in six.

**The question** (owner): the headline is where it matters that the USSR cannot predict Defectors; a greedy or
searched US that always takes its most likely headline is predictable, and a searched USSR that expects
Defectors headlines a strong US card, which is very bad when it is not cancelled.

**The probe** (a session script, CPU; `data/reports/headline_defectors_r185.json`, untracked). Every headline
decision of the human corpus that converts (2,034 a side), the position rebuilt, R185's 19,920-20,000M SWA's
policy read there (no search), beside the card the person headlined.

| the headline in general | US | USSR |
|:---|---:|---:|
| policy entropy | 0.42 | 0.50 |
| top probability, mean | 0.85 | 0.81 |
| top probability over 0.9 / under 0.6 (share of headlines) | 56% / 14% | 47% / 19% |
| the greedy card is the person's card | 58.7% | 52.3% |

| the US holds Defectors (262 positions) | people | network, mean probability | network, greedy |
|:---|---:|---:|---:|
| headlines Defectors | 64.5% | 65.0% | 67.6% |
| turns 1-3 (159) | 69.8% | 73.8% | 76.1% |
| turns 4-7 (71) | 57.7% | 54.4% | 57.7% |
| turns 8-10 (32) | 53.1% | 44.8% | 46.9% |

* The network's probability of Defectors is under 10% in 19.5% of these positions, over 90% in 46.9% and between
  in 33.6%; its greedy choice and the person's agree on Defectors-or-not in 72.5% (both yes 52.3%, neither 20.2%,
  the person only 12.2%, the network only 15.3%).

| the USSR headlines a US-side card (holding one) | n | people | network, mean probability | network, greedy |
|:---|---:|---:|---:|---:|
| Defectors in the US hand | 260 | 5.0% | 2.0% | 0.8% |
| Defectors in the deck | 807 | 1.2% | 1.5% | 0.4% |
| Defectors discarded or removed | 655 | 0.9% | 1.0% | 0.2% |
| Defectors in the USSR's own hand | 295 | 3.7% | 4.4% | 3.4% |

* People dump a US card into the headline four times as often when the US really holds Defectors as when they
  are in the deck, so they infer it; the network barely distinguishes the two.

## The searched player, and Defectors known to the USSR

The engine marks a hand card the opponent knows (a hand revealed by an event; the draw deck running out). The
converted human games carry no such mark (0 of 4,068 headline decisions), so each position where the US holds
Defectors was read twice: as it is, and with Defectors marked known to the USSR. The search is the rollout root
on the same network, 4 candidates, 64 worlds, horizon 4 (`rollout:<checkpoint>:4:64:4:z2`), uniform redeals.

| the US holds Defectors (262): headlines them | policy, mean | policy, greedy | searched |
|:---|---:|---:|---:|
| Defectors unknown to the USSR | 65.0% | 67.6% | 66.4% |
| -- the 88 positions where the policy is mixed (10-90%) | 55.1% | | 61.4% |
| Defectors marked known | 65.0% | 67.6% | **16.0%** |
| -- the same 88 positions | 55.1% | | 4.5% |

| the USSR headlines a US-side card | policy, mean | policy, greedy | searched |
|:---|---:|---:|---:|
| the US holds Defectors, unknown (260) | 2.0% | 0.8% | 1.2% |
| the US holds Defectors, marked known | 29.9% | 28.5% | **35.8%** |
| Defectors in the deck (262) | 1.6% | 0.4% | 0.4% |

* **Unknown: search changes nothing.** It does not turn a preference into a certainty; the mixed positions go
  from 55% to 61%.
* **Known: each side answers a model of the other that the other does not follow.** The root plays the opponent
  from the raw policy. The USSR's root therefore expects Defectors 65% of the time and dumps a US card into the
  headline in a third of positions; the US's root expects that dumping and stops headlining Defectors. Root
  against root, the dumped card fires for the US five times in six.
* **The raw US policy is identical in both rows, to the decimal:** marking Defectors known changes 0 floats of
  the US's observation and 2 of the USSR's. The US is not shown which of its cards the opponent knows.

## How often, in the main's own games

2,000 games of R185 against itself, greedy (19,532 US and 17,644 USSR headline decisions;
`data/reports/headline_selfplay_r185.json`, untracked):

| | share of headlines | US headlines Defectors (policy mean / greedy) | USSR headlines a US-side card (policy mean / greedy) |
|:---|---:|---:|---:|
| the US holds Defectors, unknown to the USSR | 10.4% | 60.3% / 62.6% | 4.6% / 3.5% |
| the US holds Defectors, known to the USSR | 1.8% (355, about one game in six) | 44.6% / 45.4% | 26.6% / 24.3% |
| Defectors in the deck | | | 4.4% / 3.3% |

* At least one US hand card is known to the USSR at 36.6% of US headlines: card counting is common, not a corner.
* The US headlines Defectors less in the known positions (45% against 60%) although it cannot see the mark: what
  it can see goes with it (when the deck has run out it sees the USSR's hand too).

**What it does not show.** What the right frequencies are: the known case is a small game of matching, and
neither 45% against 27% (the two policies, trained on each other) nor 16% against 36% (the two roots) is shown to
be its equilibrium. Nor what people do there: the corpus positions carry no mark. Only Defectors was looked at;
any other headline whose value depends on the opponent's (and any other known card) has the same structure.
