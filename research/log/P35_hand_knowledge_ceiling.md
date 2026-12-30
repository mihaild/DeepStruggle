# What knowing the opponent's hand is worth to the search: R185, in self-play and against people's hands (2026-12-30)

**Conclusion.** For R185 under the site's search, seeing the opponent's real hand is worth **+62 ± 5 Elo**. That is
the most any reading of the hand, from history or otherwise, could add to this search. Guessing the hand from the
opponent's moves this turn, which the belief root already does, gets **+25 ± 6** of it and leaves about 37. At
positions from human games, knowing the hand is worth as much as in self-play. The guess shows no gain there, and as
a prediction of the hand it is worse than dealing at random. The check on human positions is too coarse to rule out
a small gain or a small loss.

## Question

The next experiments under discussion include history ([P65](../plans/P65_turn_history.md)). One thing history could
give is a better guess of the opponent's hand. How much is there to gain, and does it carry over to people, who do
not play like the network?

P35 item 3 asked the first half on A13+R48 under the 16-world root
([plan](../plans/P35_capacity_belief_dynamics.md), *Runs*). This repeats it on R185 with 64 worlds and adds people.

## Setup

* **Network:** R185's SWA, 19,920-20,000M (sha256 `ca4ae4ee…`).
* **Search:** `rollout:…:4:64:4:z2:earlier:own:keyedev:aligned:box4:race16`. The arms differ only in the opposing
  hands of its 64 worlds:
  * **plain:** dealt at random from the cards the searcher cannot see;
  * **belief:** drawn from 2,048 hands weighted by how well each explains the opponent's moves this turn, taking the
    opponent to play like the network (`belief2048`, `ai/search/belief.py`);
  * **oracle:** the real hand in every world. Dice, deck order and an unrevealed headline stay unknown.
* **Matches:** each arm against plain, temperature 0, paired deals.
* **Positions** (`ai/eval/hand_knowledge_probe.py`): at sampled decisions every arm picks a move. Where the picks
  differ, each is played out 128 times from the true position, paired, with the network playing both sides without
  search. 13,435 positions from 253 human games (the ts-replayer corpus) and 12,770 from 780 of R185's own games.

## Matches

| against plain | games | score | as US | as USSR | Elo |
|:---|---:|---:|---:|---:|---:|
| oracle | 4,000 | 58.8% ± 0.7 | 58.9% | 58.7% | **+62 ± 5** |
| belief | 2,000 | 53.6% ± 0.9 | 53.8% | 53.4% | **+25 ± 6** |

On A13+R48 the same two matches gave about +53 and +35 Elo. The ceiling has not moved much, and neither has the
belief's part of it (the two belief reads differ by about one standard error).

## Positions

Points a game are the mean gain of a decision, in points of win probability, times the 220 decisions a side makes.
Errors are a bootstrap over games.

| | R185's own games | human games |
|:---|---:|---:|
| oracle: picks another move than plain | 24% | 25% |
| oracle: points a game | +59 ± 7 | **+63 ± 6** |
| belief: picks another move than plain | 12% | 12% |
| belief: points a game | +7.2 ± 4.5 | **−2.7 ± 4.0** |
| belief: log loss of the hand, against a random deal | 14% better | **4.4% ± 0.3 worse** |
| belief: expected share of the hidden hand right (random deal: 22%) | 30% | 24% |

* **Knowing the hand is worth the same against people:** 1.06 ± 0.17 times its self-play value. If Elo scales with
  it, the ceiling against people is about 65 ± 12.
* **The guess does not carry over.** It finds a person's cards slightly more often than a random deal, but it is
  overconfident. That agrees with the site's games ([`P35_belief_vs_people.md`](P35_belief_vs_people.md)).
* **Whether it helps or hurts play against people is not settled.** The gap to self-play is 9.9 ± 6.0 points, about
  1.6 standard errors.
* **Using only card and play-mode choices** (`belief_choices`) is no worse than a random deal against people (log loss
  0.1% ± 0.2 better) and gains nothing in play (−3.8 ± 4.1; self-play +2.8 ± 3.8).

## What this means for history

* **In self-play,** about 37 Elo of hand knowledge remains above the belief root. No real guess reaches all of it.
* **Against people,** the room is as large, but the guess has to come from a model of how people play. The network's
  own play is the wrong model. [P57](../plans/P57_belief_against_people.md) is about that.

## What it does not show

* **History for the network without search.** Every arm here searches. A network that reads history might gain the
  belief's part without paying for it at play time.
* **Any use of history besides the hand,** for example the opponent's plans.
* **An Elo for the guess against people.** Points a game are not match points: summed over single decisions they come
  out several times larger, and not by one factor. The belief has 40% of the oracle's gain in matches and 12% by
  positions, where even its self-play gain is only 1.6 standard errors. A small gain against people could be missed.
* **How people play on.** The playouts are the network's.
* One network, one search. One of the 40 self-play parts is missing: its runner hung in setup before playing.

## Reproduce

GitHub Actions on `JamesYouL2/DeepStruggle`: matches 52662886910 (oracle) and 52662925705 (belief), workflow
`searcher-tournament`; positions 52662899851 (human) and 52662913214 (self-play), seed 2, on the branch
`exp/hand-knowledge`.

```bash
PYTHONPATH=.:build/release python -m ai.eval.hand_knowledge_probe run --checkpoint swa.pt --source human \
    --every 8 --seed 2 --part 1/40 --out human-1.jsonl.gz        # self-play: --source selfplay --games 800 --every 28
PYTHONPATH=.:build/release python -m ai.eval.hand_knowledge_probe report human-*.jsonl.gz selfplay-*.jsonl.gz
```
