# Do people use what they remember against the model? (2026-12-08)

**Conclusion.** Not in what the site games can show. People do not score better against a model player the more
games they have played against it (second half minus first half of a person's games against one player: -2.7
points, 95% -8.4 to +4.2, over 25 pairs and 550 games). And within a game the owner's example carries little: a
battleground left unrepaired is weak evidence about the hand (89% of the people who did not restore could have
afforded to with one card), and the model presses on an unrepaired break as often as people do (25.7% against
25.8% control it with the next card).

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

* **Not repairing is mostly a choice.** It raises the chance that the owner could not afford the repair from
  about 4.5% of all breaks to 11%; the hands differ by about one Op in ten.
* **The model presses as people do**, and both press more where the owner in fact could not have repaired --
  which goes with a costlier break, visible on the board.

## What is already known beside it

* In the model's own family the history is worth something to a search: the belief root (the opponent's hand
  inferred from its past moves) was about 35 Elo over the plain root.
* Against people the belief root is the weaker player on the site: 1770 ± 32 against the plain root's 1819 ± 32
  on the same network -- its beliefs are fitted to how the model plays.
* One play of memory in the observation (`last_play`, P59) was used by the network and worth about a point.

**What it does not show.** People who exploit a habit within their first few games; inferences finer than
"could it afford the repair" (which cards the model must hold for what it did); and what a model could gain by
reading people, which is the other direction.
