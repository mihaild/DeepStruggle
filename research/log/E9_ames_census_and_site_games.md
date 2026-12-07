# Is the searched E9 main ("Ames") better than the earlier players, and where does it still lose? (2026-12-05)

**Conclusion.** Yes, by every measure taken. Against people on the site its fitted rating on Playdek's scale is
1926 ± 30, where the earlier searched players sit at 1642 to 1800; against people rated 1800 to 2000 it wins 55%
of its games, the earlier ones 21 to 45%; and its searched-leak census is 24.7 ± 4.9 points of win probability a
game against 42 to 44 for B6's soup and J1. What is left is late: two thirds of its remaining leak is in turns 8
to 10, its losses to people end at turn 9 to 11 and 43-52% of them at final scoring, and it still gives up 2.3 VP
a game on Europe's scoring card. Its habits around battlegrounds are those of the earlier players (it restores a
just-broken battleground half as often as people do); it wins with them.

"Ames" is the owner's name for R185's 19,920-20,000M SWA under the 64-world rollout root (the site's player and
the leaderboard's). Sources: the owner's export of the site's database (`data/sql_games.txt`, 940 games,
2026-10-18 to 2026-12-04; aggregates only here -- no logins, and nothing per person) and the owner's leak census
(`data/reports/r185_census/`, untracked), beside the censuses of B6's soup and J1 under the same root
(`research/log/E9_B6_J1_searched_leak_root64/`, main checkout). Session scripts, CPU.

## Against people

**Rating fit** (`tools/game_stats.py rating`: Elo on the opponents' Playdek ratings, clean games re-driven on
this build, 95% interval a bootstrap over people):

| player (under search unless said) | games | people | model's W-D-L | mean opponent | rating | 95% |
|:---|---:|---:|:---|---:|---:|:---|
| **R185, root 64 (Ames)** | 151 | 24 | 92-1-58 | 1837 | **1926 ± 30** | 1773-2003 |
| B6's soup, root 64 | 92 | 29 | 60-2-30 | 1654 | 1800 ± 40 | 1687-1896 |
| B6's soup, belief root | 109 | 13 | 52-1-56 | 1769 | 1756 ± 34 | 1654-1843 |
| J1, root 64 | 34 | 6 | 11-0-23 | 1831 | 1702 ± 63 | 1538-1992 |
| R98 (the old reference), root 64 | 79 | 13 | 24-1-54 | 1785 | 1642 ± 43 | 1359-1837 |
| E7 soup, root 32 | 247 | 43 | 115-5-127 | 1663 | 1653 ± 24 | 1566-1719 |

**By the person's rating** (all submitted games; the model's win rate, games in brackets):

| player | 1600-1800 | 1800-2000 | 2000+ |
|:---|---:|---:|---:|
| R185, root 64 (Ames) | 57.1% (42) | **54.9% (113)** | 66.7% (12) |
| B6's soup, root 64 | 62.8% (78) | 31.2% (16) | |
| B6's soup, belief root | 56.0% (50) | 41.2% (68) | |
| J1, root 64 | 64.3% (14) | 20.7% (29) | |
| R98, root 64 | 11.4% (44) | 45.2% (42) | |
| E7 soup, root 32 | 43.9% (173) | 31.3% (67) | |

* Ames is level across the seats (57.0% as the US, 58.6% as the USSR).
* **Cautions.** The games are concentrated: two people account for 74 of Ames's 178 games, and its win rate
  averaged over the 17 people with three or more games is 52.5%. Only finished games are submitted, for every
  player alike. The raw R185 network has four games.

## The leak census (points of win probability a game the searched player gives away to the best move, both sides)

| | Ames | B6's soup | J1 |
|:---|---:|---:|---:|
| all decisions | **24.7 ± 4.9** | 43.7 ± 5.1 | 42.0 ± 5.8 |
| which card to play in an action round | 11.9 | 20.8 | 20.1 |
| influence targets | 4.6 | 11.0 | 11.9 |
| headline | 4.5 | 3.7 | 4.4 |
| play mode | 2.7 | 6.2 | 4.2 |

By stage, Ames against B6's soup: card choice in turns 1-3 3.6 against 5.8, in turns 4-7 **2.4 against 8.8**, in
turns 8-10 6.0 against 6.3; influence targets in turns 8-10 5.1 against 8.0; play mode in turns 8-10 2.8 against
2.7; headline in turns 4-10 4.3 against 3.1.

* **Turns 8 to 10 are about 17% of Ames's decisions and about 16 of its 24.7 points.** The early and middle game
  were repaired; the end was not.
* Its costliest positions are late and arithmetical: the last action of turn 10 placed in South Korea where
  Malaysia won the game outright (a 50-point decision -- the root reads only the network's four candidates, and
  the winning one was not among them); turn-10 card and mode choices worth 5 to 10 points; and the wrong country
  inside Africa and South America (Libya for Sudan, Angola for South Africa).
* The headline is the one kind that did not improve.

## Its games against people rated 1700 or more, re-driven (138 clean games; the earlier searched players: 375)

**How it loses.** As the US (28 losses): final scoring 43%, Wargames 21%, 20 VP 18%, median end turn 9. As the
USSR (27): final scoring 52%, 20 VP 19%, Wargames 15%, median end turn 11. The earlier players lost by 20 VP
(55% as the US, 36% as the USSR) and by Europe Control (9-12%), earlier.

**The model's net VP from each region's scoring card, a game:**

| | Europe | Asia | Middle East | Africa | Central America | South America | all |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Ames | **-2.32** | +0.66 | +1.19 | +0.41 | +1.01 | -0.76 | **+0.19** |
| the earlier searched players | -2.71 | -1.26 | -0.62 | -0.62 | +1.18 | -1.36 | -5.39 |

* Scoring cards cost the earlier players 5.4 VP a game and cost Ames nothing overall. **Europe is the exception:
  -1.26 ± 0.34 VP a scoring, as before**, and it is behind in Europe's battlegrounds by 0.3 to 0.7 from turn 4
  even in the games it wins.

**Battlegrounds controlled, the model minus the person, in the games Ames lost** (turns 4 / 6 / 8 / 10): Asia
-1.11 / -1.46 / -1.36 / -1.69; Europe -0.38 / -0.67 / -0.66 / -0.55; Africa -0.47 / -0.77 / -0.48 / -0.59; South
America +0.18 / -0.12 / -0.70 / -0.90. In the games it won, Asia is -0.1 to -0.2. Losing Asia's battleground
count goes with losing the game, as it did for the earlier players.

**Its habits are unchanged.** The model / the person, in these games (the earlier players' own numbers in
brackets): restores a battleground just broken 26.6% / 48.2% (24.0% / 51.0%); with its next card when the break
left the country contested 39.0% / 58.7% (33.9% / 63.0%); answers where the opponent just added influence 17.8%
/ 28.4% (17.6% / 30.7%); adds to a battleground it already controls 0.025 / 0.105 points a play (0.027 / 0.101);
breaks the opponent's battleground 17.9% / 9.1% (19.7% / 9.4%).

## Reading

* The gain is general strength, not a changed style: the same habits, far fewer errors in the early and middle
  game, and scoring that no longer bleeds outside Europe.
* What is left has an address. **The end of the game** (the census's late turns; final scoring and Wargames as
  the ways it loses to people), where the root's four candidates and a critic that is coarse on exact scores are
  the limits and where a wider root in the last rounds is a play-time fix. **Europe** (2.3 VP a game on its
  scoring card). **Asia's battlegrounds** in the games it loses. **The headline** in the census.

**On the export of 2026-12-07** (1,037 games; Ames 204, 172 of them clean): its fitted rating is 1923 ± 28
(1786-2002), B6's soup under the root 1819 ± 32, under the belief root 1770 ± 32; people rated 1700 or more
score 39.9% against it; its losses are at final scoring 39-52% and Wargames 14-19%; Europe's scoring card costs
it 2.09 VP a game and all scoring cards together give it +0.27; it restores a just-broken battleground 26.9% of
the time against the person's 48.3%. Nothing above changes.

**What it does not show.** The people are few and self-selected, and the two measures share the root's own
continuation as their yardstick. Per-person counts and ratings are in the private export only.
