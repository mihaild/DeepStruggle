# Europe Control, the late war and the setup: is it one weakness? (2026-12-07)

**Conclusion.** One weakness, with two links of the chain corrected. Europe Control against the models is won
by people (52 of 57), late (49 from turn 7, half at final scoring) and from either seat. The main does not take
the actions that lead to it: from the positions of people's own run-ups it puts 0.32 points a play into Europe
where the person put 0.80, raw or searched alike; from the start of the turn in which a person first reached
Control of Europe it reaches Control in 15% of futures; and from its own positions a Europe Control exploiter
holds Control in 27 to 46% of futures where the main's USSR does in 1 to 2%. But (first correction) Europe is not
unimportant in its own games -- a battleground lead there predicts the result as strongly as against people --
and (second) against its own US the lines it leaves are not better than what it plays: the exploiter scores 6.5
to 8 points less than the main's USSR from the same positions. What the main is missing is the threat and, on
the other side of the board, the defence: its US lets a determined USSR take Control of Europe in two fifths of
games. For such a player the human USSR setup is worth nothing (50.1% with its own, 49.3% with the human one):
the setup is a consequence, and forcing it fixes nothing.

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

## Three tests of the chain (2026-12-07)

**1. Does a lead in Europe predict the result?** The side's win rate by its lead in Europe's battlegrounds at the
start of turn 8:

| lead | the main's US, own games | the main's USSR, own games | people as the US, against the searched players | people as the USSR |
|:---|---:|---:|---:|---:|
| -2 or worse | 41% | 29% | 64% | 75% |
| -1 | 50% | 37% | 46% | 49% |
| +1 | 63% | 50% | 61% | 75% |
| +2 or more | 71% | 59% | 69% | 67% |
| slope, points of win rate a battleground | +6.1 | +6.1 | +1.8 | +3.2 |
| with +2 or more: wins by Europe Control | 0% | 6% | 20% | 21% |

In the main's own games Europe counts at least as much as against people; what differs is the route. (A
correlation: a side ahead in Europe is often ahead elsewhere.)

**2. Does the main take the actions that lead to Europe Control?** (The owner's definition of failing to
convert.) The Europe Control exploiters that would have been the witness were deleted with the short arms, so
people are the witness. The person's 836 card plays in the last three turns of 45 games the person won by Europe
Control, the main put in the person's seat at each position:

| a card play | the person | the main, raw | the main, 64-world root |
|:---|---:|---:|---:|
| points placed in Europe | 0.795 | 0.318 | 0.322 |
| any point in Europe | 34.1% | 14.6% | 14.8% |
| takes control of a Europe battleground | 18.3% | 7.4% | 8.4% |
| gain in the Europe battleground margin | +0.256 | +0.104 | +0.109 |
| as the US (475 plays): points in Europe | 0.709 | 0.242 | 0.253 |
| as the USSR (361): points in Europe | 0.909 | 0.418 | 0.413 |

(People's and the models' averages over whole games are 0.28 and 0.23 points a play.) The main playing both seats
on from the first play of each run-up, eight futures: the person's side wins 61% of futures, 4% by Europe Control
(US 1%, USSR 7%).

**The turn itself** (owner's variant; the updated export, 49 games): the turn in which the person first held
Control of Europe is turn 8, 9 or 10 in 37 games; at its start the person stood at Domination in 34 and at
Presence in 15. The main (raw, both seats) from the start of that turn, eight futures a game:

| the person's seat | games | the main's side reaches Control within the turn | in at least one future | in most futures |
|:---|---:|---:|---:|---:|
| US | 28 | 13% of futures | 32% of games | 4% |
| USSR | 21 | 17% | 29% | 14% |

With the 64-world root in both seats (two futures a game): 16% of futures (US 12%, USSR 21%) -- the root does
not change it. Its best status in those turns (raw): Control 15%, Domination 73%, Presence 12%. The positions are selected on the
person's success, the defender is the main's raw network (the people faced older searched players of about that
strength), and each future has its own headline and dice.

**The exploiter as the witness** (the owner recovered the Europe Control exploiters; read in place from
`data/checkpoints.old/`). 600 greedy games of R185's 18,320-18,400M SWA against itself; from the position at the
start of turns 4, 6 and 8 the USSR is played on by the main and by the fresh USSR exploiter of that state (P49c's
read 5: paid only for Europe Control wins), each against the main's US on the same two futures
(`data/reports/europe_takeover_r185.json`, untracked):

| from the start of | positions | USSR = the main: score / wins by Europe Control / holds Control at some point | USSR = the exploiter |
|:---|---:|---:|---:|
| turn 4 | 589 | 48.5% / 0.6% / 2.2% | 40.4% / 25.2% / 45.8% |
| turn 6 | 512 | 45.2% / 0.4% / 1.3% | 38.3% / 22.8% / 39.4% |
| turn 8 | 421 | 42.9% / 0.4% / 1.3% | 36.4% / 13.1% / 26.6% |

By the USSR's battlegrounds in Europe at the start (pooled), score / Europe Control wins: with two, the main
43.1% / 0.1% and the exploiter 35.2% / 17.5%; with three, 51.6% / 1.2% and 45.2% / 26.2%; with four or five,
56.9% / 0.5% and 47.1% / 34.3%.

* **The lines exist from the main's own positions, in number:** a USSR that goes for it holds Control of Europe
  at some point in 27 to 46% of futures and wins by it in 13 to 25%, from positions where the main's own USSR
  does so in 1 to 2% and under 1%. In 53% of positions the exploiter reaches Control in at least one of two
  futures.
* **Against the main's own US, taking them is the worse policy:** the exploiter scores 6.5 to 8 points less than
  the main's USSR from the same positions, and in the positions where it reached Control in one future it scores
  54.8% in the other against the main's 64.2%. Choosing between the two USSRs position by position (chosen on one
  future, scored on the other) gives 45.2% ± 0.9 against the main's 45.8%: this witness finds no set of positions
  where going for Europe Control beats what the main does.
* **So what the main lacks against itself is not a missed win but a missing threat, and what it lacks against
  people is the defence:** its US lets a determined USSR take Control of Europe in two fifths of games from turn
  4, which costs little against an opponent that gives up everything else for it and a great deal against one
  that does not have to.

The exploiter is a narrow player (one seat, 400M, no reward for any other win), so its score understates what a
player that takes Europe Control only where it is cheap would get; no such player has been made.

**3. The human USSR setup, forced** (`tools/tournament.py --seat ussr`, greedy, 2,000 deals, the same deals;
R185's USSR against R185's US):

| the USSR's setup | W-L-D | score | USSR wins by Europe Control |
|:---|:---|---:|---:|
| its own | 984-979-37 | 50.1% | 26 |
| Poland 4, East Germany +1, Yugoslavia 1 | 972-1001-27 | 49.3% | 32 |
| the same with Austria | 972-998-30 | 49.4% | 30 |

**The updated export** (1,037 games to 2026-12-07) changes none of it: 57 Europe Control endings, 52 won by the
person (US 30, USSR 27), 49 from turn 7; Ames 5 of 204; people holding four of the five entering turn 8 against
the earlier searched players win 20 of 26, 7 by Europe Control, the players in that position against people 9 of
20, none by it.

## Where in the game the difference is made (site games against people rated 1700+)

Points put into Europe a card play, and how often a play takes control of a Europe battleground:

| | turns 1-3 | turns 4-7 | turns 8-10 |
|:---|---:|---:|---:|
| people, against Ames (153 games) | 0.366 / 7.8% | 0.164 / 4.0% | 0.378 / 8.8% |
| Ames | 0.252 / 5.5% | 0.153 / 1.7% | 0.364 / 5.3% |
| people, against the earlier searched players (432) | 0.411 / 9.0% | 0.173 / 3.8% | 0.434 / 11.1% |
| the earlier searched players | 0.280 / 6.0% | 0.153 / 2.3% | 0.371 / 4.6% |

* **The gap in investment is in the early war, not the late:** in turns 1 to 3 the models put a third less into
  Europe than people; in turns 8 to 10 Ames puts in as much (0.364 against 0.378) and takes a battleground with
  it three fifths as often.
* **Marshall Plan** as the US, headlines included (corrected 2026-12-07: the first count took action rounds
  only and read 62% against 2%; the model's event plays of this card are nearly all headlines, as its own
  behaviour report says -- 25% of holdings, all headlined, in 16,384 self-play games). Of all its plays of the
  card on the site (clean games against people rated 1700+, 585 games):

  | | plays | headline | event in a round | Ops (influence / coup / realign) | as the event in all |
  |:---|---:|---:|---:|---:|---:|
  | people as the US | 193 | 113 (59%) | 50 (26%) | 30 / 0 / 0 (16%) | **84%** |
  | the searched models as the US | 192 | 40 (21%) | 3 (2%) | 133 / 14 / 2 (78%) | **22%** |

  The same count for other US cards that move Europe: East European Unrest 27% (people) against 17%, Chernobyl
  30% / 16%, Special Relationship 23% / 17%, Solidarity 52% / 43%; level or the model's higher on John Paul II
  (64% / 66%) and Tear Down this Wall (77% / 85%). The models' USSR uses its own Europe events more than people
  do: Willy Brandt 51% against 27%, Suez Crisis 56% / 39%, Socialist Governments 73% / 67%, De Gaulle 50% / 45%.

So Europe Control is collected late, but what separates people from the models on the way to it starts in the
first three turns. The late-war weakness the leak census measures (the last turns' arithmetic, Africa and South
America, the card choice) is a different thing from this one.

## What the Europe Control endings themselves cost against people -- a bound (2026-12-10)

Owner: the model's neglect of Europe is the largest worry; what does it cost against people? The part that can
be bounded from the site export (1,037 games, aggregates only): a searched player's Europe Control losses,
replaced by its score in its other games. An upper bound on that part -- the person might have won those games
anyway -- and it leaves out what Europe costs short of Control (the scoring card, 2.1 VP a game for Ames).

| searched player | games | its score | Europe Control endings (lost / won) | of its losses | bound if those went as its other games |
|:---|---:|---:|---:|---:|---:|
| Ames (R185, root 64) | 204 | 58.8% | 5 / 0 | 6.0% | +1.5 points (+11 Elo) |
| -- against people rated 1800 or more | 138 | 55.4% | 3 / 0 | 4.9% | +1.2 points |
| B6's soup, root 64 | 187 | 61.2% | 6 / 1 | 8.5% | +2.0 points |
| B6's soup, belief root 64 | 138 | 50.4% | 12 / 1 | 17.6% | +4.8 points |
| the E7 soup, root 32 | 295 | 46.9% | 17 / 0 | 11.1% | +2.9 points |
| J1, root 64 | 44 | 36.4% | 4 / 0 | 14.3% | +3.6 points |

For Ames the endings themselves are worth at most a point and a half; it loses fewer games this way than its
predecessors did. The larger part of what Europe costs it is not in this table: the Europe scoring it concedes
without ever losing Control, which the export gives in VP and not in games.

## What it does and does not show

* Shown: Europe Control is a late, convertible win that people take from either seat and the models from
  neither; the main prepares for it less than people do and, in its own games, gains nothing when it does.
* Not shown: how often the Europe line was the best one where it existed (the main wins 61% of those futures
  another way), and what the setup is worth to a player that does follow through.

**Where a fix would act.** Not the setup. The plan itself is missing from the main's experience: its US wins by
Europe Control in 0.2% of its own games, and the root's four-round horizon from the network's four candidates
does not find it. Candidates, none run: sharper play in the late game so that a many-step plan can succeed in
training; a Europe Control exploiter in each seat as a regular opponent (the US one was never trained, and the
USSR ones no longer exist); a wider root in the last turns.
