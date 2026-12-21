# P67 step 0: how many decisions are card choices, and how often a play is interrupted (2026-12-21)

**Conclusion.** A network run once at each card choice would run at 26% of training rows and 22 to 29% of the
search's rows, as the plan estimated. What it keeps is out of date at 10.6% of a play's later decisions,
concentrated in headlines and in plays where the opponent's Event or a realignment die intervenes; in the plays
that place influence it is never out of date. Only 1.8% of rows would need their card-choice observation carried
across a rollout.

Plan: [`../plans/P67_two_level_network.md`](../plans/P67_two_level_network.md). Counted by the running session
on the CPU: the first 20,000 games of the P65 set (R226's last network sampling at temperature 1; 9.28M
decisions, replayed with no mismatch) and 1,000 greedy games of the same network, whose figures are close. A
play runs from one card choice of a side to its next; the expensive network's points are every action-round
card choice, every headline choice and each side's first setup placement.

## Where the decisions are

A game is 463.8 decisions, 457.2 of them not forced.

| | a game | share |
|:---|---:|---:|
| action-round card choices | 102.1 | 22.0% |
| headline choices | 16.1 | 3.5% |
| each side's first setup placement | 2.0 | 0.4% |
| **points where the expensive network would run** | **120.2** | **25.9%** (26.3% of rows; by side and game 16 to 35%) |
| influence points and targets in the mover's own play | 186.0 | 40.1% |
| play-mode choices | 92.5 | 19.9% |
| answers inside the opponent's play | 30.3 | 6.5% |

A play holds 3.61 of the mover's own decisions on average (median 4, at most 13): placing influence 4.5 to 4.7,
an Event 4.0, a coup 3.0, the Space Race 2, a headline 2.2, an opponent's card played Event first then influence
5.3.

## How often what was kept is out of date

Of the 311 decisions a game that follow a card choice inside the same play, 10.6% come after something other
than the mover's own step: an opponent's decision 8.0%, a card moving 4.1%, a realignment die 1.9%, a coup die
1.1% (overlapping). No play crosses an action round.

| play | later decisions made after an interruption |
|:---|---:|
| influence by Ops, own or opponent's card | 0.0% |
| the Space Race | 0.0% |
| a coup | 1.1 to 2.3% |
| an Event on an own or neutral card | 2.8% |
| an opponent's card, Event first, then a coup / influence / realignment | 26.0% / 34.9% / 44.1% |
| a realignment | 38% |
| a headline | 64.3% |

At such a decision 1.2 countries have been changed by others since the card choice (none at 43% of them, five or
more at 2.4%); DEFCON differs at 10.5% and VP at 6.0%. The 30 answers a game a side gives inside the opponent's
play are all of this kind: what the side kept is then 8.8 decisions old, one opponent card choice old in 90%.

## The trainer and the search

* **Rollout boundaries** (128 steps an environment): 1.79% of rows have their card choice in an earlier rollout.
* **The search** (the rollout root's own rows at 394 positions): card choices are 21.4% of its network rows; a
  further 0.9% are worlds that need a pass of their own because the card choice before the root was the
  opponent's, made on a hand the world has redealt; paying a pass at every leaf read would add up to 6.2% -- 22%
  of rows, 29% at most.

**What it does not show.** That what is kept is worth having at the later decisions; only how often it is
current.
