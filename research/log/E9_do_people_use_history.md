# Do people use what they remember against the model? (2026-12-08)

**Conclusion.** Nothing in the site games shows people using memory against the model. Across games they do not
score better against a model player the more they have played it (second half minus first half: -2.7 points, 95%
-8.4 to +4.2, 25 pairs, 550 games). Within a game, with the quality of a hidden hand taken in context from the
critic (its value with the actual hand against hands redrawn from the unseen cards), neither side plays more
aggressively when the other's hand is weak (correlation of pressure with the opponent's hand quality -0.013 ±
0.007 for people and the same for the model), and that quality is not readable from the simple facts of what the
opponent has played in the turn (correlations under 0.03). The tests are coarse: they do not rule out the
specific readings a strong player makes.

The question (owner): the model has no history input, so it cannot see when it is being read or use what an
opponent's play has shown -- for one, that not answering a threat suggests a hand that cannot, which should be
pressed. How would we know whether people use their memory against it?

Source: the site export of 2026-12-07 (1,037 games), aggregates only, no logins; the within-game part on the
clean games of the searched players against people rated 1700 or more, re-driven (both hands are in the record).
Session scripts, CPU.

## Across games: does a person learn a model?

Every pair of a person and a model player with ten or more games between them, in the order played:

| | pairs | games | the person's second half minus first half | pairs better / worse later | slope a doubling of games played |
|:---|---:|---:|---:|---:|---:|
| 10 or more games | 25 | 550 | -2.7 points (95% -8.4 .. +4.2) | 11 / 11 | +0.4 points (-2.5 .. +3.4) |
| 20 or more | 10 | 354 | -8.4 (-14.2 .. -2.3) | 2 / 6 | -1.3 (-5.2 .. +2.2) |

By game number in the pairs with twenty or more: games 1-5 52%, 6-10 54%, 11-15 48%, 16-20 53%. Ames alone (seven
pairs with eight or more games, 133 games): -4.2 points.

## Within a game: an unrepaired break

7,547 contested breaks of a battleground where the owner had a next card in the same turn.

| | the person's battleground, broken by the model (5,155) | the model's, broken by the person (2,392) |
|:---|---:|---:|
| restored with the next card | 61.6% | 35.2% |
| the owner could afford the repair with one card: among those who restored / who did not | 99% / 89% | 99% / 90% |
| total Ops in hand: restored / not | 10.7 / 9.4 | 10.6 / 9.9 |
| scoring cards held: restored / not | 0.34 / 0.39 | 0.33 / 0.43 |
| cost of the repair: restored / not | 1.62 / 2.04 | 1.63 / 1.99 |
| after no repair, the breaker's next card adds there / controls it | 39.4% / 25.7% (the model) | 32.8% / 25.8% (the person) |
| -- where the owner could not have afforded the repair | 48.6% / 34.3% | 45.8% / 31.4% |
| -- where it could have | 38.3% / 24.7% | 31.6% / 25.3% |

* By Ops, not repairing looks like a choice (nine in ten could have afforded it). **That count is the wrong one**
  (owner, 2026-12-08): what ties a hand is the opponent's cards whose events hurt, not Ops. Recounted below.

### The same breaks, by what the held cards would do

For the owner's hand at its next card, every opponent's card whose event would fire, and what the event would
cost the owner (`ai.training.card_event_targets`: the event played on a copy of the position; VP, half the
scoring margins, battlegrounds and a fifth of the influence).

| | the person's battleground, broken by the model | the model's, broken by the person |
|:---|---:|---:|
| opponent's cards in hand whose event would fire: restored / not | 2.24 / 2.12 | 2.38 / 2.23 |
| of them, events costing 2 or more: restored / not | 1.00 / 0.97 | 1.13 / 1.04 |
| summed cost of those events: restored / not | 5.90 / 5.93 | 6.06 / 6.19 |
| restored, by such cards in hand: none / one / two / three or more | 57.9 / 57.8 / 63.0 / 63.7% | 30.7 / 33.0 / 33.6 / 38.4% |
| the card played when it did not restore: own / neutral / the opponent's / scoring | 32 / 19 / 34 / 14% | 29 / 21 / 36 / 13% |
| the card played when it did | 39 / 29 / 32 / 0% | 42 / 23 / 35 / 0% |

After no repair, the breaker's next card takes control of the battleground:

| | the model, against a person | a person, against the model |
|:---|---:|---:|
| all | 25.7% (1,719) | 25.8% (1,403) |
| the owner's card in between was the opponent's or a scoring card | 25.3% (802) | **30.1%** (668) |
| it was a card of its own or a neutral one | 26.1% (917) | **22.0%** (733) |
| the owner's unseen hand: summed event cost 5 or more / under 2 | 27.5% / 25.3% | 28.0% / 24.0% |

* **The unseen hand does not separate those who repair from those who do not**: the same number of the
  opponent's cards that would fire and the same cost. An opponent's card still carries its Ops, so a hand full of
  them can repair.
* **What does differ is seen on the table:** a seventh of the unrepaired breaks were followed by a scoring card,
  none of the repaired ones.
* People take the battleground with their next card 8 points more often when the owner's card in between was a
  forced kind (30.1% against 22.0%); the model's rate is the same in both cases. **The reading first put on this
  -- that people use the previous play as evidence -- is withdrawn** (owner, 2026-12-08): an unrepaired
  battleground is to be taken whatever was played instead, so the difference is not an inference about the hand,
  and what it reflects is not established.

### The owner's hypothesis, tested as stated

*Seeing the opponent play poor cards where better ones would have been very useful says its hand is poor, and
calls for aggressive play; what is a good or a bad card depends on the position.* So the hand is valued in
context, by R185's critic: its win probability from the hand's owner's view with the actual hand, minus the mean
over 12 hands redrawn from the cards the other side cannot see (standard deviation 6.3 points; it correlates
+0.40 with the hand's mean Ops, as it should). 43,025 action-round card plays.

| | a person to play, the model's hand unseen (21,150) | the model to play, a person's hand unseen (21,875) |
|:---|---:|---:|
| the hand's quality against what its owner has played this turn: mean Ops / share of low cards / share of the other side's cards | +0.018 / +0.013 / +0.004 | -0.002 / +0.003 / +0.027 |
| pressure on the other side (points placed where it stands, plus its influence removed): its hand weak / middle / strong | 1.494 / 1.406 / 1.472 | 1.516 / 1.465 / 1.418 |
| correlation of that pressure with the hand's quality, turn, VP and the position's value taken out | -0.013 ± 0.007 | -0.013 ± 0.007 |
| breaks or takes one of its battlegrounds: weak / middle / strong | 15.7 / 15.2 / 15.5% | 25.8 / 27.0 / 25.1% |

* **The hand is not readable from these simple facts of the turn's plays** (correlations under 0.03).
* **Neither people nor the model press harder against a weak hand**, and the two are the same.
* What this cannot see: the cases the hypothesis is about are specific -- a poor card played where a good one was
  plainly called for -- and neither the features nor the critic's valuation single them out.

## What is already known beside it

* In the model's own family the history is worth something to a search: the belief root (the opponent's hand
  inferred from its past moves) was about 35 Elo over the plain root.
* Against people the belief root is the weaker player on the site: 1770 ± 32 against the plain root's 1819 ± 32
  on the same network -- its beliefs are fitted to how the model plays.
* One play of memory in the observation (`last_play`, P59) was used by the network and worth about a point in
  self-play; it shows the opponent's last card play and how the card was used -- the signal above -- and was
  never read against people.

**What it does not show.** People who exploit a habit within their first few games; inferences finer than
"could it afford the repair" (which cards the model must hold for what it did); and what a model could gain by
reading people, which is the other direction.
