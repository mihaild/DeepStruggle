# The first absorption run: R185's US against its Europe Control exploiters (R193, 2026-11-28)

**Conclusion.** Training the main's US against two fixed Europe Control exploiters made it harder to beat by
Europe Control **in general, at no visible cost, and changed nothing else.**

* **It learned from the opponents it was shown:** their Europe Control wins fall from 34% of games against the
  control to 19-21% against the arm, their scores by 11-13 points.
* **It generalised on that threat:** a fresh Europe Control exploiter trained against the arm wins by Europe
  Control in 21.9% of games, one trained against the control in 36.0% -- 39% fewer.
* **The fresh exploiter's overall score did not fall** (45.8% ± 1.6 against 47.4% ± 1.6): it makes up the lost
  Europe wins at final scoring, by 20 VP and at Wargames. The hole is closed; the total a best-responder of this
  recipe takes is unchanged.
* **It cost nothing that can be seen:** 48.9% ± 0.8 against the control, the references split two up and one
  down, the critic not distorted.
* **Its play on people's positions did not move:** contested breaks restored 28.7% against the control's 28.7%
  (people 49.6%); points into Europe 0.194 against 0.190 (people 0.257).

**The run.** `...+R185@17600M+R193`: R185 from 17,600M to 18,400M, 15% of its games against the two USSR Europe
Control exploiters with A40's observation bits (R181's, 13,860-13,940M, and R185's, 15,480-15,560M), fixed, always
the USSR, greedy; only the US network learns from those games; the per-opponent critic prior on (P46 extended to
the afterstate and pre-deal critics, window 1,000, the gain learned from zero; owner). Control: R185 continued.
A first try without the prior (R192) was stopped at 17,811M. Design:
[`../plans/P49_absorb_tactics.md`](../plans/P49_absorb_tactics.md), section P49c, as sent to the running session
on 2026-11-27. Runs and reads 1, 2 and 4 by the running session; SWAs 18,320-18,400M.

## Read 1: the exploiters against the US (`--seat ussr`, 1,000 deals, greedy)

| exploiter | vs the arm: score | Europe Control wins | vs the control: score | Europe Control wins |
|:---|---:|---:|---:|---:|
| R181's | 29.6% | 19.3% of games | 43.1% | 34.1% |
| R185's | 31.9% | 20.9% | 41.9% | 34.5% |

Europe Control losses down about 42%; the bar set in advance was "under half the control's", which it misses.

## Read 2: strength

| | arm | control |
|:---|---:|---:|
| arm against control, 2,000 deals a side | 48.9% ± 0.8 (as US 49.1, as USSR 47.6) | |
| against J1's best | 67.2% | 65.3% |
| against B6's soup | 58.7% | 61.0% |
| against R181's best | 54.8% | 53.0% |

## Read 3: the human positions (CPU; the probes of [`E9_battleground_repair.md`](E9_battleground_repair.md) and [`E9_play_triage.md`](E9_play_triage.md))

Contested breaks restored with the next card, the person's and each network's from the same position (2,729
breaks, both seats):

| | people | arm | control |
|:---|---:|---:|---:|
| all contested breaks | 49.6% | 28.7% | 28.7% |
| the US broken (1,537) | 51.9% | 29.1% | 29.0% |
| the USSR broken (1,192) | 46.7% | 28.1% | 28.4% |
| Europe's battlegrounds (452) | 55.3% | 26.5% | 25.7% |
| repair costs 1 Op (1,238) | 61.1% | 37.4% | 36.9% |
| turns 8-10 (705) | 54.5% | 23.5% | 21.6% |

Features of a US card play (12,795 US action rounds):

| | people | control | arm | arm - control |
|:---|---:|---:|---:|---:|
| restores a battleground just broken | 35.9% | 20.3% | 20.5% | +0.2 ± 0.5 |
| answers where the opponent just added influence | 18.7% | 11.5% | 11.9% | +0.5 ± 0.2 |
| adds to a battleground it already controls (points) | 0.096 | 0.021 | 0.025 | +0.004 ± 0.001 |
| placed in Europe (points) | 0.257 | 0.190 | 0.194 | +0.004 ± 0.004 |
| card used for influence | 48.6% | 39.2% | 40.4% | +1.2 ± 0.3 |
| breaks the opponent's battleground, leaving it contested | 10.6% | 14.4% | 13.7% | -0.7 ± 0.2 |

Every difference is in people's direction and none closes more than a fifth of the gap.

## Read 4: the critic

The US network's value at the first decision of turn 3 against the US's score in 16 main-against-main
continuations, 600 games a pair, the same deals for both networks (critic minus continuations, points):

| positions from games against | arm | control |
|:---|---:|---:|
| R181's exploiter | -2.7 ± 0.6 | -2.6 ± 0.6 |
| R185's exploiter | -3.1 ± 0.5 | -1.8 ± 0.6 |
| the two pooled | -2.9 ± 0.4 | -2.2 ± 0.4 |
| itself | -1.0 ± 0.7 | -1.5 ± 0.7 |

Within the 3 points allowed; the arm and the control differ by -0.7 ± 0.6. Where the USSR already has Europe
Control at turn 3 the arm reads -12 ± 4 (19 positions) against the control's -1 ± 4 (36): too few to call.

## Read 5: a fresh exploiter of each

A new USSR Europe Control exploiter of the arm and one of the control, each from its network's 18,400M state
against that network's 18,320-18,400M SWA (R186's recipe: the USSR network alone, lr 1e-4, no zero-avoiding term,
400M); read at 18,720-18,800M, `--seat ussr`, 1,000 deals. By the running session.

| the fresh exploiter of | greedy: score | wins by Europe Control | sampled: score | wins by Europe Control |
|:---|---:|---:|---:|---:|
| the control | 47.4% ± 1.6 | 36.0% of games | 40.2% | 31.7% |
| the arm | 45.8% ± 1.6 | 21.9% | 40.4% | 16.8% |

The arm's exploiter's other greedy wins: final scoring 126, 20 VP 59, Wargames 35. For the record: it needed two
fixes to start -- the arm's resume state carries its opponent pool (the network was extracted from a copy without
it), and the extracted USSR network carried the critic prior's gain head (those four parameters and their Adam
moments were stripped from that one state); a failed launch directory is marked `_VOID`.

**What would overturn the reading.** One arm, one seat, one seed; the exploiters' scores are 1,000 deals each
(± 1.6), so "the overall score did not fall" is a difference of 1.6 points that could be 0 to 4.

## How the fresh exploiter's games split, and the US's opening (2026-11-28, the owner's two questions)

*"Even 20% of Europe Control wins is too high"* and *"a side that pursues Europe Control should be easier to beat
on other conditions, yet the exploiter loses little overall."* Each network's US against its own fresh exploiter,
greedy, 1,000 games a matchup on the same deals, CPU; a session probe; `data/reports/opening_probe_r193.json`
(untracked).

| matchup | US score | USSR wins by Europe Control (median turn) | USSR wins of the other games | Europe battlegrounds, US - USSR, turn 4 / turn 6 | USSR influence into Europe, turns 1-3 (US) |
|:---|---:|---:|---:|---:|---:|
| control US vs its exploiter | 55.2% | 34.3% (turn 8) | 15.7% | -1.99 / -2.84 | 14.4 (9.5) |
| ... the human opening (WG 4, Italy 3, Iran 2) forced on the US | 54.8% | 35.1% | 14.5% | -1.69 / -2.67 | 13.0 (9.9) |
| arm US vs its exploiter | 53.3% | 22.8% (turn 9) | 30.1% | -0.84 / -1.36 | 7.6 (7.0) |
| ... the human opening forced | 54.8% | 20.1% | 30.0% | -0.79 / -1.26 | 7.2 (8.3) |
| ... WG 4, Italy 4, Iran 1 forced | 52.4% | 18.8% | 34.5% | -0.32 / -0.91 | 5.1 (6.6) |
| arm vs itself | 48.9% | 1.0% | 50.2% | -0.29 / -0.29 | 5.2 (6.4) |
| arm US with the human opening vs its own USSR | 48.7% | 1.2% | 50.2% | -0.29 / -0.35 | 5.3 (7.9) |

* **The exploiter is much easier to beat when Europe does not fall:** it wins 16% of the other games against the
  control and 30% against the arm, where the network's own USSR wins 50%. Its overall score holds because Europe
  pays: 34 + 10 points against the control, 23 + 23 against the arm. The arm's US gave back in the rest of the
  board what it gained in Europe.
* **The opening is not the leak:** the standard human US opening changes the Europe Control rate by 1 to 3 points
  and costs nothing against the network's own USSR.
* **Europe is lost over the mid war, not at the end:** against the arm the exploiter spends no more in Europe than
  the US in turns 1-3 (7.6 against 7.0 points, and as much in Asia and the Middle East as the network's own USSR),
  is 0.84 battlegrounds ahead there at turn 4 and 1.36 at turn 6, and wins when Europe Scoring comes round, at a
  median turn 9. The US's own setups, in order: West Germany +3, France +3, Italy +2, Iran +1 (35%); West Germany
  +4, France +3, Italy +2 (20%); Italy +3, France +3, West Germany +2, Iran +1 (18%).
* So the 20% is the count of battlegrounds drifting to a USSR that leans on Europe a little harder than the
  network's own USSR does, with the US not holding what it has -- the channel of
  [`E9_site_games_where_lost.md`](E9_site_games_where_lost.md), in one region.
