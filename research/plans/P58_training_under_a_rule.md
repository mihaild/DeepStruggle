# P58 — training under a rule: put an agent on the holding side and let RL re-optimise there (owner, 2026-11-29)

**Proposed, step A approved by the owner (2026-11-29, replacing the running out-of-line exploiters):** an
exploiter of the current main trained with one rule imposed on it -- a battleground of its own that was just
broken is restored when it can be -- to find out whether a player that holds, with the rest of its game
re-optimised, beats this model.

## Why

* The models do not hold their battlegrounds: on the same positions a person restores a broken one in 50% of
  contested cases and every network in 26-28%; against people the model's breaks are undone 62% of the time and
  the person's 36%, and the count of battlegrounds drifts to the person
  ([`../log/E9_battleground_repair.md`](../log/E9_battleground_repair.md),
  [`../log/E9_site_games_where_lost.md`](../log/E9_site_games_where_lost.md)).
* A small step from the model's play toward a person's is not an improvement against the model: forcing the repair
  gains -0.1 / +0.5 points, nudging in the other habits 0 to -5
  ([`../log/E9_play_triage.md`](../log/E9_play_triage.md)). So self-play, exploiters grown from the main's weights
  (plain +5.7 / 0, scoring VP -5, take-battleground +2 / +2), and learning-rate changes all stay where the model
  is; search has the same habits.
* What has not been tried is an agent *placed* on the other side and then trained: the rule holds it there, RL
  adapts everything else. The rule's cost on entry is about zero, so there is no valley to climb first.

## The rule

At a placement decision of the learner's own action round, while it is placing influence: if a battleground it
controlled at the start of the opponent's last action round is now contested (nobody controls it) and the points
it has left (at most 3) can control it again, the legal moves are restricted to such battlegrounds (the cheapest;
the policy chooses among equals). Imposed as a restriction of the mask, so the sampled move, its stored
probability and the update all see the same distribution. Nothing else is forced.

Measured on R185 (15,330M, greedy, 2,000 deals, the other seat unmodified): US -0.1 points, USSR +0.5; about 3
placements a game changed; contested breaks restored with the next card 48% -> 58% (people on the site: 62%).

A stronger form, priced before it is used: the play mode forced to influence when the card's Ops cover the repair
(-1.1 / 0.0 on entry), and the card choice restricted to a card that covers it.

**The three strengths priced on entry (2026-11-29).** R185 at 18,320-18,400M, greedy, 2,000 games a matchup on the
same deals, the other seat unmodified (base: US 49.5%); `data/reports/repair_rule_entry_r185_18400.json`
(untracked). One standard error is 1.1.

| the rule on one seat | US: change | contested breaks restored | USSR: change | restored |
|:---|---:|---:|---:|---:|
| none | | 47% | | 42% |
| placement only | +0.6 | 56% | -1.6 | 50% |
| ... and the mode forced to influence when the card covers the repair | -1.0 | 57% | -2.3 | 51% |
| ... and the card choice restricted to one that covers it | -6.4 | 64% | -7.3 | 58% |

The card-level form is not a clean rule: it makes the US lose 12.6% of games on a held scoring card, because it
takes the card slot a scoring card needed. **Step A uses the placement-only rule**: free on entry, and it brings
the restore rate to within reach of people's (62% on the site) by itself.

## Step A: the test (two runs)

| | |
|:---|:---|
| learner | the seat's network alone (A41) from the main's latest grid state, as R182 / R183: plain win/loss, lr 1e-4, no zero-avoiding term |
| opponent | every game against the main's latest 80M SWA, greedy, no rule on it |
| the rule | on the learner for the whole run, in training and in the reads |
| seats | US and USSR |
| steps | 800M each, reads at +400M and +800M |

**Reads.**

1. Its score in its seat against the target with the rule on (`tools/tournament.py --seat`, the rule as a script
   on the agent, 1,000 deals, greedy and sampled), beside the main's own network in the same cells with the rule
   on (the entry point) and off.
2. The same with the rule off: what it does when nothing forces it.
3. How its play moved around the rule: breaks made a game, battlegrounds controlled by region at the start of
   turns 4, 6 and 8 against the main beside main against main, and (rule off) the human-position reads --
   contested breaks restored (the main 27-29%, people 50%), points added to a held battleground, answers.

**Judged.** With the rule on, the main's own rate in that seat plus 5 points or more in a seat: a player that
holds, re-optimised, beats the model -- the opponent we lacked exists, and step B is worth its cost. Within 2
points in both seats: holding with 800M of adaptation is not better against this model; the plain twin is not
needed and step B is not run on this evidence. Between: the plain twin (the same run without the rule) says how
much is the rule's.

**Prediction.** I do not have one I trust; R182 / R183 found +5.7 / 0 with no rule, so a gain has to clear that.

## Step B, only if A is positive (not approved)

The main in self-play with both sides under the rule, then the rule released over a few hundred million steps;
read on whether it still restores once released, head to head against the main, the human-position reads and the
references. A break that is always repaired stops paying, so the policy should stop making the pointless ones;
the question is whether the play it settles into keeps itself in place without the rule.

## Not in this plan

Human games (the owner's "not yet"); the "last play" block in the observation (an observation change, the
owner's); the out-of-line exploiters from J1 and B6, which this replaces in the queue.
