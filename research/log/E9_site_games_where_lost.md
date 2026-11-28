# Where the models lose to people: the site's games (2026-11-27)

**Conclusion.**

* **Against people the model loses the count of battlegrounds, in Europe always and in Asia decisively.** In the
  games it lost it is 1.2 to 1.3 battlegrounds behind in Asia from turn 4, about 0.5 behind in Europe throughout
  and 1.2 behind in South America by turn 8; even in the games it won it is behind in Europe. It is ahead only in
  Central America.
* **Its scoring cards bleed about 2.9 VP a game,** Europe the most (-1.9 a game, -1.0 a scoring), then Asia
  (-1.0), South America (-0.7) and Africa (-0.6); Central America pays +1.3.
* **The habits found on the corpus are here too, and the people who win have more of them:** a person restores a
  battleground just broken in 49% of plays where it applies (winners 54%, losers 41%), the model in 25%; answers
  where the opponent just added influence in 30% (winners 33%, losers 25%) against 18%; adds to a battleground it
  already controls three times as often.
* **The exchange is lopsided, not the follow-through:** the model breaks a person's battleground 12 times a game
  and the person takes it back 62% of the time; the person breaks the model's 7 times a game and the model takes
  it back 36% of the time. A break left alone is taken by the breaker about equally often (26% and 28%).

**Question** (owner, 2026-11-27): which of the differences from people cost games? Analysis of the games people
played against the models on the site; nothing is trained on them.

**Data.** The stats database as last exported on 2026-11-23 (546 submissions; no fresh export was possible from
this session). Each game re-driven with the project's verifier (`tools/lib/game_stats.verify`, seats as the page
seated them; model files from disk or the local cache only): 507 replay (all recorded on earlier engine builds,
matching on winner, margin and end turn), 39 do not. 436 are clean person-against-model games, started 2026-10-23
to 2026-11-22, the model always a rollout root over one of four networks. Aggregates only; logins are not read.
A session analysis (not in the repository).

**Read with care.** People abandon games they are losing and those are not submitted, so every "the person scores"
below is too high. The features compare each side's plays from its own positions in these games, not from the
same positions. Who is ahead has more to reinforce and to restore, so "winners do it more" is not a cause.

## 1. Results

| | games | the person scores | as US | as USSR |
|:---|---:|---:|---:|---:|
| all clean games | 436 | 56.2% | 45.3% (243) | 67.9% (193) |
| rating under 1500 | 36 | 22.2% | | |
| 1500-1699 | 106 | 36.3% | | |
| 1700-1899 | 259 | 66.6% | 56.6% (122) | 73.0% (137) |
| 1900 and over | 35 | 74.3% | | |

How the model's losses end: as the US (131) 20 VP 59%, final scoring 15%, DEFCON 1 by the opponent's decision
9%, Wargames 8%, Europe Control 6%; as the USSR (110) 20 VP 42%, final scoring 22%, **Europe Control 14%**,
Wargames 13%.

## 2. Battlegrounds controlled, the model minus the person, at the start of a turn

| games the model lost (241) | Europe | Asia | Middle East | Africa | Central America | South America |
|:---|---:|---:|---:|---:|---:|---:|
| turn 2 | -0.50 | -0.41 | -0.14 | -0.11 | -0.08 | 0.00 |
| turn 4 | -0.56 | -1.18 | -0.32 | -0.48 | +0.50 | -0.15 |
| turn 6 | -0.53 | -1.19 | -0.05 | -0.58 | +0.27 | -0.69 |
| turn 8 | -0.43 | -1.33 | -0.20 | -0.74 | +0.06 | -1.20 |
| turn 10 | -0.82 | -1.26 | -0.50 | -0.64 | +0.26 | -1.26 |

| games the model won (187) | Europe | Asia | Middle East | Africa | Central America | South America |
|:---|---:|---:|---:|---:|---:|---:|
| turn 2 | +0.17 | +0.39 | +0.26 | -0.11 | +0.04 | +0.01 |
| turn 4 | -0.27 | 0.00 | +0.53 | +0.31 | +0.69 | +0.78 |
| turn 6 | -0.33 | -0.21 | +0.19 | +0.53 | +0.76 | +0.79 |
| turn 8 | -0.36 | -0.62 | +0.01 | +0.38 | +0.72 | +0.24 |
| turn 10 | -0.29 | -0.53 | 0.00 | +0.87 | +0.68 | +0.63 |

## 3. The model's net VP from scoring cards

Plays in which exactly one scoring card was played; Southeast Asia counted with Asia.

| region | scorings a game | net VP a scoring | in games it lost | in games it won | net VP a game |
|:---|---:|---:|---:|---:|---:|
| Europe | 1.88 | -1.01 ± 0.17 | -2.01 | +0.40 | **-1.89** |
| Asia | 2.60 | -0.37 ± 0.13 | -1.47 | +1.17 | -0.96 |
| Middle East | 1.92 | -0.01 ± 0.13 | -0.70 | +0.97 | -0.03 |
| Africa | 1.04 | -0.58 ± 0.24 | -1.72 | +1.27 | -0.61 |
| Central America | 1.03 | +1.26 ± 0.19 | +0.47 | +2.51 | +1.30 |
| South America | 1.07 | -0.65 ± 0.25 | -2.35 | +2.10 | -0.69 |

## 4. Features of a card play, each side from its own positions (20,682 and 20,722 plays)

| | person | model | person: won / lost | model: won / lost |
|:---|---:|---:|---:|---:|
| restores a battleground just broken | 49.2% | 25.2% | 54.1 / 40.7% | 29.8 / 22.6% |
| answers where the opponent just added influence | 29.9% | 17.7% | 33.1 / 24.7% | 18.2 / 17.3% |
| adds to a battleground it already controls (points) | 0.093 | 0.029 | 0.109 / 0.069 | 0.032 / 0.028 |
| breaks the opponent's battleground, leaving it contested | 9.8% | 19.1% | 9.3 / 10.6% | 17.2 / 20.1% |
| places where the opponent controls (points) | 0.371 | 0.598 | 0.374 / 0.365 | 0.581 / 0.607 |
| places in a contested battleground (points) | 1.023 | 0.724 | 1.058 / 0.963 | 0.838 / 0.651 |
| takes control of a battleground | 43.6% | 31.6% | 45.3 / 40.9% | 36.0 / 28.9% |
| card used for influence | 52.9% | 46.9% | 52.9 / 52.9% | 47.0 / 46.9% |
| influence placed (points) | 1.736 | 1.547 | 1.781 / 1.662 | 1.650 / 1.481 |
| card used for a coup | 14.1% | 17.0% | | |

## 5. A break, the answer, the follow-through

| | breaks a game (contested) | contested: restored with the next card | repair costs 1 / 2 / 3+ Ops | left alone: taken by the breaker after its next play |
|:---|---:|---:|:---|---:|
| the person's battleground, broken by the model | 12.2 (9.3) | 61.8% | 72.2 / 59.5 / 41.5% | 26.1% |
| the model's battleground, broken by the person | 7.4 (4.7) | 35.8% | 46.8 / 27.3 / 23.2% | 28.2% |

**Reading.** The person's side of the exchange holds and the model's does not: over a game the model's breaks are
mostly undone and the person's mostly stand, and the count of battlegrounds drifts to the person in the regions
that pay (Europe, Asia). This is the channel the in-house opponents do not have: a network restores 45% against
itself and breaks as often as it is broken, so nothing drifts.
