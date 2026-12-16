# Twin games that share the deal and the dice: how alike they end (2026-12-16)

**Conclusion.** Two sampled games on the same deal and the same chance end alike with a correlation of 0.22 to
0.24, so a twin's result used as a baseline would remove about 5% of the variance of a game's result; beyond
what the critic already explains the correlation is 0.17 to 0.23 at turns 1 and 4 and 0.33 at turn 8, about 3
to 11% of what is left. Not worth building.

**The question** (owner, 2026-12-16, from the outside notes on training signal,
`research/gemini_findings/signal.md` on `main`): pair the training environments into twins that share the deal
and every chance outcome, and use the twin's result as a baseline beside the critic. If the two results
correlate at rho, the best such baseline removes a share rho squared of the variance.

**Setup.** Measured by the running session on the CPU while the width run trained: R226's 39,920-40,000M SWA
playing both sides at temperature 1, as training does, on the merged engine. Chance is keyed with the search's
own function (`ts.keyed_key`, `bindings/keyed_chance.hpp`), no engine change: before every step the random
stream is set from the world's key and the situation, so two games that reach the same situation roll the same
die, and each world deals from one deck order. Result: US win +1, loss -1, draw 0. Bootstrap standard errors.

## From the game's start (2,000 pairs an arm)

| pairs | correlation of the result | of the VP margin | dealt cards also dealt to the twin | the same die at the same event |
|:---|---:|---:|---:|---:|
| independent games | +0.010 ± 0.022 | -0.002 | 13.6% | 1 in 6 |
| the same seed, one shared stream | +0.083 ± 0.022 | +0.107 | 19.6% | 57% |
| keyed chance (`keyed2`) | +0.220 ± 0.022 | +0.243 | 67.3% | 66% |
| keyed chance (`keyedsym`) | +0.235 ± 0.022 | +0.270 | 67.4% | 65% |

* **The twins part at once:** at the first or second sampled setup placement. After that only about 5% of one
  twin's rolls meet the same event in the other.
* The shared stream's 0.08 is the opening deal; keying adds about 0.14, mostly from later deals coinciding.
* On an early network (the base at 1,600M) the coupling is weaker: 0.113 keyed, 0.054 shared stream.

## From a common position, beyond the critic (1,000 states a turn)

Two sampled continuations from the start of a turn. The residual is the result less the critic's win value at
that side's headline decision; the correlation of the two continuations' residuals is what a twin would add to
the baseline training already has. US critic / USSR critic; standard errors 0.03 to 0.04.

| turn | continuations | correlation of the result | of the residuals |
|:---|:---|---:|---:|
| 1 | independent | +0.091 | +0.063 / +0.069 |
| 1 | keyed (`keyedsym`) | +0.229 | +0.201 / +0.211 |
| 4 | independent | +0.277 | +0.008 / +0.009 |
| 4 | keyed (`keyed2`) | +0.477 | +0.231 / +0.227 |
| 8 | independent | +0.562 | +0.130 / +0.139 |
| 8 | keyed (`keyed2`) | +0.658 | +0.328 / +0.337 |

* A shared plain stream adds nothing to independent continuations in the middle of a game.
* Independent continuations are not at 0 at turn 8 (0.13): the critic's own error at the state, which any second
  sample picks up. Net of it the twin removes about 9% of the post-critic variance there, and 3 to 5% at turns 1
  and 4.
* The advantages training uses are per decision, and the twins part within one to three decisions, so they
  would couple less than whole-game results do.

## Follow-up: a better keying, for the search and for matches (owner's go, 2026-12-16)

The measurement shows where today's keying loses its coupling: a coup at one country agrees with its twin only
56% of the time because the key holds the card and the steps left; a random discard shares an index, not a
card; a deal runs down one deck order alternately, so one missing card shifts every later one. A new mode,
beside the existing ones, built in the bindings with no rule change:

* **dice keyed by the event alone** -- the kind of roll, its target, the roller, the turn and which occurrence
  of that event it is this turn (from the turn record), so a coup paid with a different card rolls the same die;
* **random picks keyed by card** -- each candidate card a priority from the world, the event and its
  occurrence, the top one present taken. Owner: different worlds must still get different cards, "so we don't
  get that say grain sales always draws the same card whenever ussr has it" -- uniform over the candidates
  across worlds and independent between occurrences in one world, by test;
* **deals stable under small differences**, with exactly the distribution of a uniform shuffle.

It is for the search (candidates compared in the same worlds) and for evaluation matches (a deal's two seatings
staying close), not for a training baseline. To be measured before anything changes mode: the spread of the
difference between the search's top two candidates at 64 worlds, and the correlation between the two games of a
seat-swapped pair in a greedy match of two close networks.

**What it does not show.** One network at the plateau and one early; whole-game results, not the per-decision
GAE advantages; nothing about a baseline learned from the shared chance by other means.
