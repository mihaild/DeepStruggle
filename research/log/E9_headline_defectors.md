# The headline and Defectors: what the main's policy does on people's positions (2026-11-30)

**Conclusion.** R185's own policy plays Defectors at people's rate (65.0% of the positions where the US holds
them, people 64.5%) and decides by the hand: near-certain yes in 47% of those positions, near-certain no in 20%,
mixed in 34%. Its USSR does not headline US cards in the expectation of being cancelled (2.0% where the US holds
Defectors, people 5.0%). So neither half of the worry -- a US that always headlines Defectors, a USSR that counts
on them -- is in the network's policy. The searched player was not measured, and that is where the worry applies.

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

**What it does not show.** The searched player: a root that best-responds to the network's prediction of the
opponent's headline, on a belief that is overconfident against people, is where a certainty could be made out of
a 65% habit; these positions under the 64-world root would say. Nor the case where the USSR knows by counting
that the US holds Defectors: the engine marks no such position (0 of 262), and it is the one where a fixed
choice per hand hides nothing.
