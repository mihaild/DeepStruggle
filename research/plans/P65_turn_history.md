# P65 — the turn so far in the observation (proposal for the owner, 2026-12-14)

**Proposed, nothing approved or built.** An observation block that shows each side what has been played this
turn -- which cards, by whom, used how, and where the influence moved -- and who played each card now in the
discards. It changes the observation and the engine's state, so the layout, the size and whether to build it at
all are the owner's.

## Why now

* **The line is on a plateau twice over.** The base's doubling from 14,000M to 28,000M gave 35 Elo where each of
  the four before gave 71 to 79; a lower learning rate gave one step of about 20 Elo and nothing after
  ([`../log/P63_clean_base.md`](../log/P63_clean_base.md)). More than fifteen recipe changes branched late were
  level. What is left to change is what the network reads and what the network is.
* **History before the rest** (owner, 2026-12-14): exploiters, pools and their shares are tuned to a
  representation, so the representation moves first. And between history and architecture, history first: it is
  information no capacity recovers, and a list of past plays decides what front end is wanted.
* **What the network is blind to.** It reads the board, its hand and the card locations. It cannot tell a card
  the opponent played this turn from one discarded three turns ago, nor who played it, nor whether its Event was
  taken or its Ops spent; it cannot tell a battleground broken this round from one long contested. The one-play
  block of P59 (`last_play`, 176 floats) was read by the network and worth about a point; people answer and
  press on the previous play where the network does not
  ([`../log/E9_do_people_use_history.md`](../log/E9_do_people_use_history.md),
  [`../log/P59_last_play_memory.md`](../log/P59_last_play_memory.md)).
* **What to expect, honestly.** The measured value of history so far is modest: about a point for one play of
  memory, about 35 Elo in the search for a hand inferred from past play. This is a bet on a class of
  information, not a measured gain.

## The block: `turn_history` (the next free `obs_features` bit)

For the decider D with opponent O. Everything in it is public. Three parts, each joining the rows the network
already reads (card rows, country rows), so it needs no sequence model.

| part | floats | content |
|:---|---:|:---|
| A. per card, this turn | 110 x 5 = 550 | for a card played this turn, headline included: its use as one of four -- its Event alone / its Ops alone / its Ops with its Event (an opponent's card) / the Space Race -- each +1 if D played it, -1 if O did; and its place in the turn's order of plays, / 16. Zeros for every other card |
| B. per country, this turn | 84 x 2 = 168 | the change of D's influence and of O's influence since the turn began, / 4, signed, no cap |
| C. per card, this deck | 110 x 1 = 110 | for a card in the discards, removed or in play as an ongoing Event: +1 if D played it there, -1 if O did (kept until the reshuffle; removed and ongoing cards keep it) |
| | **828** | +21.7% on the 3,824 base floats |

* `last_play` stays what it is, a separate bit: the single last play's country-by-country changes are not in
  this block (B is the turn's total). The two together are 1,004 floats.
* **A play** is as in P59: a side's action round from its card choice to the round's end, and each headline.
  The record of a play is written when it completes.
* **Smaller forms, if 828 is too many** -- each is whole in itself, so none is a partial feature:

| form | floats | what it holds |
|:---|---:|:---|
| S | 168 | B alone: where the turn's fight has been |
| M | 608 | A in three floats a card (who, Event taken or not, order) + B + C |
| L (proposed) | 828 | A in five + B + C |

**In the engine (needs the owner's approval; no rule changes).** `GameState` gains, for the turn, one byte a
card (who, use, order: 110 bytes) and the board at the turn's start (168 bytes), and for the deck two bits a card
(28 bytes): about 310 bytes, 2,496 to about 2,800 of the 4,096 allowed. It lives in the state, as P59's record
does, so search copies, dealt worlds, saved positions and the page carry it; games and the behaviour digest are
unchanged; a seat without the bit reads exactly what it reads today. The replay converter fills it, checked
against the log.

**In the network.** A's five and C's one join each card's row (14 to 20 floats a card), B's two join each
country's row; a new A code. `--resume-add-features turn_history` widens the projections with zero columns, as
`last_play` does, so a trained network can be branched into it unchanged at step 0.

**Cost, to be measured before any run:** P59's 176 floats cost the rollout's forward 13% and the update 8%; this
is 4.7 times as many input columns, so of the order of a quarter to a half slower on those two parts unless the
card projection is restructured. A number to have before choosing L over M.

## What is left out, on purpose

* **Earlier turns as sequences.** C keeps who played what; the order and the use of plays in past turns are not
  kept. A full event list (the last 16 events as tokens, P41's J6) needs the token path, which has ended level
  three times; it would be the step after this one, not part of it.
* **Anything hidden or inferred.** No belief, no estimate of the opponent's hand: the block is facts on the table.
* **A change to the base's 3,824 floats.** Appended, as every block.

## How it would be tested

0. **How much the turn says about the hand, before building anything in the trainer** (CPU and a short GPU fit):
   on self-play rows, fit the opponent's hidden hand from the observation with and without the block's facts
   (computed offline from logged games), and read the gain in log loss. It bounds what the block can give for
   hand reading; it does not bound what it gives for answering plays.
1. **In place at the plateau:** R226's 36,000M state branched into the block, 2,400M, against R226's own
   continuation -- beside the `last_play` and width probes now queued. A gain there is evidence; none is not
   conclusive, a settled network may not take up new columns.
2. **From scratch:** the base's recipe with the block, the `coup_loss_slot` bit and a learning rate that goes on
   falling to 3e-5, read against the base's own networks at each doubling (875M, 1,750M, ... all on disk), so
   the first comparison comes two hours in and the plateau's height in about three days.
3. **Beside strength:** whether it does what the block is for -- presses after a forced play (people 30% against
   22%, the network 25 to 26% either way), restores a battleground just broken (people 50%, the network 27%),
   and how much its choices move when the block is zeroed.

## What it does not show

That history raises the ceiling: step 2 answers that and nothing shorter does. One seed.
