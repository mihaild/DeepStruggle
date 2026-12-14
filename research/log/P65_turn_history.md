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

**What it does not show.** Anything about what the record is worth; the fit of the hidden hand and the next move
(the plan's step 0 proper) comes after the record exists.
