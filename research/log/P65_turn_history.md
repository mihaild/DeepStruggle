# P65: the turn's record -- how long it gets and what its rule misses (2026-12-14)

**Conclusion (step 0, before any engine change).** Under the plan's rule a turn holds 36 entries on average and
never more than 69 to 77 in 76,000 turns, so a cap of 128 is nearly twice the longest seen. The rule as written
misses a handful of public facts that cannot be worked out from the card and the board -- the dice of the
fixed-target wars, the random discards of Five Year Plan and Terrorism, the card Missile Envy takes without a
choice -- and the public-or-private call needs the owner's eye in seven places. The engine work waits for those
answers.

Plan: [`../plans/P65_turn_history.md`](../plans/P65_turn_history.md) (approved to build and measure, owner,
2026-12-14). Measured by the running session on the CPU from the engine's own decision stream: R226's
38,320-38,400M SWA against itself, 4,000 greedy games (33,517 turns) and 4,000 sampled at temperature 1 (32,479
turns), and the 1,286 games against people in the site export that verify on this build, re-driven (10,026
turns; aggregates only).

## Entries a turn

The plan's rule: a card played; influence placed, one entry a country a play; a coup; a realignment attempt,
failed ones included; a choice inside an Event (removals merged by country a play); a Space Race attempt; dice
ride on their entry; the record cleared at the turn's start, so the headlines count in their turn.

| | greedy | sampled | against people |
|:---|---:|---:|---:|
| mean | 35.8 | 37.6 | 35.7 |
| 99th percentile | 51 | 54 | 52 |
| 99.9th percentile | 56 | 59 | 58 |
| **maximum** | **64** | **69** | **65** |
| maximum with no merging (one entry a point) | 75 | 76 | 77 |
| maximum with every item below as its own entry | 68 | 72 | 71 |

Flat across turns (means 34.4 to 39.2). By kind in greedy play, a turn: cards 14.7, influence 13.3, choices
inside Events 3.0, coups 2.6, realignments 1.06, Space Race 1.06. The headline phase alone: about 4, at most 17.
The largest single play: 12 entries. The engine's raw decisions for comparison: 55 a turn, at most 97. The
longest turn seen (69) held two long headlines, a Marshall Plan played Event first, De-Stalinization, two coups
and a war.

A long run plays several hundred million turns, so turns rarer than any in this sample will come; what the
engine does when the record is full has to be decided, not left to chance.

## Public facts the rule misses

| | a game (greedy) | follows from the card and the board? |
|:---|---:|:---|
| scoring VP | 7.7 | no -- could ride in the scoring card's entry |
| VP and DEFCON amounts of Events | 7.9 / 3.5 | partly -- could ride in the card's entry |
| influence moved by Events with no choice (Panama Canal, Nasser, Marine Barracks, ...) | 13 country changes | yes |
| **the fixed-target wars' die and result** (Korean, Arab-Israeli) | 1.5 | **no** |
| trap escape rolls | 1.6 | no -- could ride in the trap card's entry |
| Olympic Games and Summit dice | rare | no -- could ride in the card's entry |
| **random discards** (Five Year Plan 0.66, Terrorism 0.10) | 0.76 | **no** |
| **the card Missile Envy takes when there is no tie** | up to 0.16 | **no** |
| a headline cancelled by Defectors | | no -- a "cancelled" use on that card's entry |
| coup side effects (DEFCON, military operations), the China Card passing, space moved by Events | | yes |
| declines and early stops (an Event's placements stopped short, a second coup declined) | | shown by absence only |
| the turn's start and end (DEFCON +1, the military-operations VP, final scoring) | | outside the plays |

## Public or private: the cases that needed judgement

Plainly public when made: every use and mode, every placement and removal, every die, the card played and a
trap's discard, the discards of Blockade and Latin American Debt Crisis, UN Intervention's paired card, SALT's
card from the discards, Star Wars' card, Aldrich Ames' discard. Always private: deals, redraws, peeks. Judged:

1. **Headlines** are private until both are chosen: both entries written at the second choice, never between.
   (The box-4 holder's early sight is `headline_reveal`'s business.) A headline Defectors cancels is still shown.
2. **Our Man in Tehran:** the five drawn are private to the US, its discards public, the returned ones private.
3. **Ask Not:** each discard public, the redraws private.
4. **Grain Sales:** the card drawn is public to both; played, it is a card entry; returned, a choice naming it.
5. **The Eagle/Bear Has Landed discard** at the turn's end: public, counted in its turn.
6. **Hand reveals** (CIA Created, Lone Gunman, Aldrich Ames, The Cambridge Five): public, but state, not
   actions -- already in the known-card slots.
7. **Five Year Plan and Terrorism discards:** public, but nobody's decision, so the rule misses them.

**Noted on the way, not looked into:** four Muslim Revolution picks that changed nothing (a removal chosen in a
country with no US influence) -- possibly the mask offering a choice that does nothing.

## The record as the engine's own stream (owner's direction, 2026-12-14)

The hand-made kinds above are withdrawn: the record is the turn's public micro-actions exactly as the engine
encodes them, and it must not show whether a player had a choice. Read from the code and the same 76,000 turns
by the running session, no change made:

* **One place writes it.** Every applied micro-action -- chosen, forced, single-legal, a chance step, a search
  copy's, the page's -- passes `StateMachine::step`; the record is written there. Positions built by setters do
  not pass it, so the replay converter fills the record and the save format has to carry it.
* **Publicity depends on context in one case only, the headline:** both cards are committed at the second
  choice and both entries are written there. Every other decision type is public when applied; the private
  things (the deal, Our Man in Tehran's peek, Ask Not's redraws) are draws inside handlers, not steps.
* **Every die is already a step** (coups, realignments, the Space Race, the wars, the fixed-target ones included,
  traps, Olympic Games, Summit); the entry takes the realised dice.
* **What has no step of its own:** effects that follow from public facts and the recorded actions (fixed
  influence, VP, DEFCON, military operations, the China Card: nothing to record); random picks drawn inside
  handlers, all public (Five Year Plan 0.66 a game, Terrorism 0.10, Grain Sales' draw 0.37: an entry in a card
  choice's form); and **three outcomes that would have been a decision with another hidden hand** -- Missile
  Envy with one highest card (0.27 a self-play game automatic against 0.07 asked), Blockade and Latin American
  Debt Crisis with no card to discard (0.11 and 0.04) -- which get an entry in the chosen form. Those three are
  exactly what the rule bit `ALWAYS_ASK_DISCARD` asks a person.
* **Entries a turn under this rule** (every player micro-action, every die, the synthetic entries):

| | greedy | sampled | against people |
|:---|---:|---:|---:|
| mean | 60.8 | 61.5 | 59.7 |
| 99th / 99.9th percentile | 84 / 93 | 85 / 92 | 84 / 95 |
| **maximum** | **107** | **103** | **108** |

  Four bytes an entry (the micro-action itself, who acted in a spare bit); a fifth, the card being resolved,
  would make each entry self-describing. A cap of 128 is only 1.19 times the longest turn seen; 160 is 1.48
  times (640 bytes), 192 is 1.78 times (768 bytes).

**Decided by the owner (2026-12-14):** the cap is 192; on overflow the record stops for that turn and a flag
shows it, no failure; a fifth byte names the card being resolved; the record replaces the unused
`ActionHistoryBuffer`.

**"Always ask" is deleting three short cuts, not a second implementation** (owner's question; the running
session, from the code and an experiment). The asked handlers of Missile Envy, Blockade and Latin American Debt
Crisis already run whenever there is a real choice; the automatic branches are short cuts beside them. All 8,000
logged self-play games re-driven with the question always asked: 4,391 extra questions (Missile Envy 2,942,
Blockade 1,165, Latin American Debt Crisis 284; 0.55 a game), every one with exactly one legal action, which the
engine plays without asking the network; the same random draws; the result identical in 8,000 of 8,000 and the
legal mask identical at every step. Two leftovers reach the observation, both Missile Envy's, in about 0.18 of
the decider's observations a game: the card's own slot reads "suspended" under the taken card's Event, and one
global (steps remaining) reads 1/7 where the short cut leaves 0 -- to be normalised if existing networks are to
read what they read today. It would invalidate stored `(seed, actions)` datasets and self-play replays (they
hold forced steps and would lack the new one) and move the behaviour digest; the belief sampler's inference
"asked, so there was a choice" has to go; the replay converter and older human logs need the one-answer step
handled.

**The short cuts deleted (owner, 2026-12-14: "we need to fix leak"); built and passing, merged after the two
plateau probes.** The leak confirmed from the code: at every parting below the decider is the Missile Envy
player, at its own choice of how to spend a taken opponent's card or inside the taken card's Event, and its
observation today differs by whether the giver had a tie. Asked always, both slots are uniform. Greedy self-play
on 2,000 seeds, the current build against the new one:

| | games that part | first difference: steps-remaining global / Missile Envy's own slot | the action at the parting unchanged | results that differ |
|:---|---:|---:|---:|---:|
| the base, 30,320-30,400M SWA | 295 of 2,000 | 265 / 30 | 292 | 3 |
| R226, 38,320-38,400M SWA | 285 of 2,000 | 253 / 32 | 280 | 6 |

Every parting starts at an identical decision where exactly one observation slot differs, always one of those
two, and no mask differs. The formerly automatic cases, now one-answer questions the engine plays: Missile Envy
0.39 a game, Blockade 0.14 to 0.15, Latin American Debt Crisis 0.03 to 0.04. The rule bit `ALWAYS_ASK_DISCARD`
is retired (reserved, accepted as a no-op so old records replay); every stored site game verifies as before; all
300 corpus games convert. To rebuild with it: every `(seed, actions)` dataset, self-play replays, the human
dataset, the K1 bank.

**The record built with raw facts ("level 1", owner 2026-12-14); passing, not merged.** One writer, right after
a step succeeds; both headline cards at the reveal; the dice as rolled; the three random picks as card-choice
entries; overflow stops the turn's record, sets a flag and counts, never fails. It replaces the action-history
ring and the turn aggregates, both written and never read. No rule change: 2,000 seed-matched greedy games
(926,378 decisions) identical in observation and result to the build without it, the digest unchanged, the
engine's speed within noise. The record equals the micro-action stream of 150 random games stepped one action at
a time; in a 400-game run, 61,875 entries, 1,302 failed coups and 3,708 realignments that moved nothing are all
present. Three things are proposals for the owner:

* **The packing.** Ten bytes an entry with every influence exact (the engine's own byte) puts the state at
  exactly 4,096 bytes, no headroom; nine bytes with influences capped at 127 (the largest seen is 42) frees 192.
* **DEFCON and VP taken after the step**, so a scoring card's VP and a coup's DEFCON drop sit on their own
  entry; the value before is the previous entry's.
* **The observation block:** 192 rows of 14 numbers and a two-number tail, 2,690 floats (+70% on the base's
  3,824) -- who, the micro-action's fields and its card as raw integers for an encoder to embed, the country,
  the four influences, DEFCON, VP. A seat without the bit reads today's floats.

**The layout decided (owner, 2026-12-14: nine bytes, DEFCON and VP after the step, the block accepted for the
offline comparison) and rebuilt; passing, not merged.** Nine bytes an entry, influences in 7 bits; the record is
1,730 bytes and the state 3,904, 192 under the limit. The fuzzer exits if any influence anywhere reaches 127 or
the count passes the cap, and played 3,000 games and a million steps without meeting it (largest influence seen:
42 in 9,286 games). The behaviour digest unchanged.

**What the float block costs a rollout** (CPU, the base recipe's shape; the copy to the GPU estimated from
bytes, the GPU being busy):

| | without the block | with it |
|:---|---:|---:|
| floats a row | 3,824 | 6,514 (+70%) |
| observation build a row | 3,343 ns | 3,625 ns (+8%) |
| rollout buffer's observations on the device | 2.61 GB | 4.45 GB |
| host to device a step | 20.4 MB | 34.7 MB |
| rollout time, estimated | 533 ms an update | about +92 ms (+17%), twice that on a slow copy |

The record at a decision holds 29 entries on average, so most of the 192 rows are empty. As bytes the record is
1,730 a row against 10,760 as floats: a byte side channel expanded on the GPU would cut the added transfer about
six times. That is the transport question, to be settled before a training run reads the block.

**Found on the way (2026-12-15): the early-stop global showed the non-decider the mover's hand; gated by the
owner's decision, built and passing, not merged.** Global 86 (whether the mover may stop early) copied the
decider's mask into every perspective. Redealing the hidden cards at 72,409 decisions finds that slot and no
other: 48 times at UN Intervention's card choice, 3 at an action-round card choice where a pass is legal only
with no playable card. With the gate the non-decider reads 0 there (4.95% of decisions differ, at that slot
only) and the redeal changes nothing in either view.

* **In play it changed nothing.** A raw network reads the decider's view; the deployed search reads every leaf
  at the root mover's own next decision (0 non-decider leaves of 67,251 in six games); 1,024 seed-matched games
  identical. So the matches the owner asked for would be identical by construction, and the existing networks
  stay a valid baseline for play and search. No stored leaderboard game played the leak.
* **Where it acted: the afterstate critic's rows in training.** Zeroing the slot where it was 1 changes 1.8% of
  R226's afterstate rows (913 of 50,331 from 300 sampled games); the win value moves by 0.030 on average, 0.065
  at the 90th percentile, 0.161 at the 99th, at most 0.966, on a scale of -1 to 1.
* **The gate is the engine's default;** a feature bit, `leaky_stop`, restores the old view bit for bit (checked
  on 488,045 decisions against the build before). Only the form of the slot that reads the mask is gated; older
  networks' form of it is a public flag that a redeal never moves.
* **Owner (2026-12-15):** the matches are skipped, and gating only the leaking form is accepted. The overlap's
  from-scratch test names `leaky_stop` so that it trains on the base's own view; later runs take the gate.

**A context stamp fits** (owner: the state when the action was performed matters -- a point that changes a
region's score is not a point that over-controls). Four bytes an entry: both sides' influence in the country
before (6 bits each), who controls it after, the region's scoring status for each side before and after, DEFCON,
VP. With the five-byte core that is 9 bytes an entry, 1,730 bytes at 192 entries; the state ends at 3,968 of the
4,096 allowed. For a coup or a realignment the stamp belongs on the dice entry, where the result is. Cost: about
100 ns a stamped step, some 1.5% of the engine's time a decision.

## What the turn's plays say about the hidden hand (step 3's references, 2026-12-15)

**The turn's plays hold six times what the position alone gives.** On 4,000 held-out positions (one opponent
card play a game, seen from the other seat) from 200,000 sampled games of R226's last network -- 92.7M
decisions, stored as `(seed, actions)` -- three readers of the opponent's hand: the prior (every unseen card
equally likely), a small probe on the observer's whole observation, and the exact posterior given every
opponent decision this turn (2,048 hands weighted by R226's own policy). Log-loss a hidden card, and the
log-probability of the true hand:

| | positions | prior | observation only | this turn's posterior |
|:---|---:|---:|---:|---:|
| headline | 583 | 0.5079 / -14.31 | 0.5082 / -14.32 | 0.5050 / -14.22 |
| action round 1 | 551 | 0.4439 / -12.24 | 0.4420 / -12.18 | 0.4303 / -11.83 |
| action rounds 2 to 4 | 1,604 | 0.3837 / -9.62 | 0.3782 / -9.47 | 0.3478 / -8.64 |
| action round 5 on | 1,262 | 0.2423 / -5.60 | 0.2341 / -5.38 | 0.1971 / -4.44 |
| **action round 2 on** | 2,866 | 0.3228 / -7.85 | 0.3161 / -7.67 | **0.2829 / -6.79** |

* From action round 2 the observation gains 0.0067 a card on the prior and the turn's plays 0.0399: 0.87 nats
  a hand, the true hand 2.4 times as likely. The room above a reader of the observation is 0.033 a card, so the
  rule's fifth of the gap is 0.0066.
* **The opponent's next card** (cross-entropy, from action round 2): 2.687 without the turn's plays, 2.252 with
  the posterior, 0.802 knowing the hand -- the turn's plays remove 0.44 of the 1.89 nats there are.
* At the headline the record is empty and offers nothing, as it should.

These are the floor and the ceiling the fits are read against, on the same positions. They say how much the
record holds about a hand played by a network that does not itself read history, not what that is worth in
strength.

**What it does not show.** Anything about what the record is worth; the fit of the hidden hand and the next move
(the plan's step 0 proper) comes after the record exists.
