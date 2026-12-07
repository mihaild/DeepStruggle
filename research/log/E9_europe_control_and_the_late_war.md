# Europe Control, the late war and the setup: is it one weakness? (2026-12-07)

**Conclusion.** The parts of the owner's chain that can be read from games hold. Europe Control against the
models is won by people (48 of 52), late (45 of 52 from turn 7, half of them at final scoring) and from either
seat (26 as the US, 26 as the USSR). In the main's own greedy games it is rare (2.1%), almost never the US's
(0.2%), and a side holding four of Europe's five battlegrounds entering turn 8 turns that into Europe Control 9%
of the time as the USSR and never as the US, where people against the models do it 30% of the time. The USSR's
setup takes Yugoslavia in 36% of the main's games (27% of the searched main's games against people), where
people take Yugoslavia or Austria in 72%, and in self-play taking it changes nothing. What games cannot show is
the direction of cause -- that the weak late war is why Europe is not prepared for.

The question (owner): the USSR not taking Yugoslavia, weaker play in the late war, little Europe Control in
self-play and losses to it against people may be one thing -- Europe Control is a late-war win, above all for the
US with its late events, so a model that plays the late war poorly never collects on Europe and has no reason to
set up for it.

Sources: the site export (`data/sql_games.txt`, aggregates only, no logins), its games re-driven; 2,000 greedy
self-play games of R185's 19,920-20,000M SWA (`data/reports/europe_selfplay_r185.json`, untracked). Session
scripts, CPU.

## Europe Control against people (940 site games)

| | games | end by Europe Control | won by the person |
|:---|---:|---:|---:|
| all model players | 940 | 52 (5.5%) | 48 |
| E7 soup, root 32 | 294 | 17 (5.8%) | 17 |
| B6's soup, belief root | 125 | 13 (10.4%) | 12 |
| R98, root 64 | 86 | 7 (8.1%) | 5 |
| J1, root 64 | 44 | 4 (9.1%) | 4 |
| B6's soup, root 64 | 138 | 3 (2.2%) | 3 |
| R185, root 64 ("Ames") | 178 | 4 (2.2%) | 4 |

End turn of the 52: turn 3 seven, turns 7 to 10 nineteen, final scoring twenty-six. Winner's seat: US 26, USSR
26. Against people rated 1800 or more it is 9.1% of the models' losses.

## The main against itself (2,000 greedy games)

| ending | USSR wins | US wins |
|:---|---:|---:|
| Europe Control | 37 (1.9%): turn 3 eight, turns 5-8 sixteen, turns 9-10 six, final scoring seven | 5 (0.2%): turn 9 one, final scoring four |
| for scale: 20 VP | 492 (24.6%) | 316 (15.8%) |
| final scoring | 287 (14.3%) | 426 (21.3%) |
| Wargames | 145 (7.2%) | 122 (6.1%) |

Europe's battlegrounds held at the start of a turn, US / USSR: 2.1 / 2.2 at turn 2, 2.1 / 2.5 from turn 4 to 8,
2.05 / 2.3 at turn 10. A side holds four or more: the USSR in 6 to 11% of games from turn 4, the US in under 1%
until turn 9 (3.4% at turn 10).

## Holding four of the five entering turn 8, and what comes of it

| who holds 4+ | games | wins | by Europe Control |
|:---|---:|---:|---:|
| people, against the earlier searched players (rated 1700+) | 23 | 78% | 7 (30%) |
| the earlier searched players, against people | 14 | 36% | 0 |
| people, against Ames | 3 | 2 | 2 |
| Ames, against people | 3 | 2 | 0 |
| the main's USSR, against itself | 128 (6.4% of games) | 58% (44% of all games reaching turn 8) | 9% |
| the main's US, against itself | 8 (32 at turn 10) | 88% (69%) | 0 |

* The models hold such a position about as often as people do and do not finish it; against people they lose
  most of those games.

## The setup

| the USSR has influence in Yugoslavia or Austria | |
|:---|---:|
| people rated 1700+ on the site, by the start of turn 2 | 72% of 253 games |
| the earlier searched players against people, the same | 55% of 194 |
| Ames against people, the same | 27% of 71 |
| the main against itself, at setup | 36% (Yugoslavia, 2.9 points when taken; Austria never) |

In the main's own games the USSR wins 51.0% with Yugoslavia at setup and 51.1% without; Europe Control 2.1%
against 1.7%; Europe's battlegrounds at turn 4 2.41 against 2.46. (The choice depends on the hand, so this is not
a controlled comparison.)

## What it does and does not show

* Shown: Europe Control is a late, convertible win that people take from either seat and the models from
  neither; the main prepares for it less than people do and, in its own games, gains nothing when it does.
* Not shown: that the late war is the cause. Three tests would say: how much a Europe lead at turn 7 predicts
  the result in the main's own games against games where the opponent can convert (people, the Europe Control
  exploiter); the main's play from a four-battleground hold under a wider or deeper root; and the forced human
  USSR setup against the main's own, in matches.
