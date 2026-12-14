# P65 — the turn so far, play by play, as tokens (proposal for the owner, revised 2026-12-14)

**Approved to build and measure, not to run (owner, 2026-12-14).** The approval covers the record in the engine's
state, its observation block, the offline fit and the encoder's cost measurement; the in-place probe and the
from-scratch run each need his word. The engine records the turn's public actions in order -- who did what,
with which card, to which country, and how it came out -- and the network reads them as a short sequence of
tokens through a small attention encoder. It changes the engine's state, the observation and the network; any
question of layout that comes up in the build goes back to the owner.

**Revised the same day on the owner's reading of the first draft** (a per-card and per-country summary of the
turn, 828 floats): the order of the plays matters and a turn total loses it; "an opponent's card played for Ops
with its Event" need not be a category, it follows from whose card it is; earlier turns give almost nothing
(there is almost always at most one held card), so the deck-long part goes; and coups and realignments cannot be
read back from influence changes -- an attempt that fails leaves no trace, and the choice of target is the
signal -- so targets are recorded as actions with their outcomes. A record of that kind points at cards and
countries by identity, which a flat vector spells out badly and a token sequence carries directly: history and
attention are one proposal.

## Why now

* **The line is on a plateau twice over** ([`../log/P63_clean_base.md`](../log/P63_clean_base.md)): 35 Elo for
  the doubling from 14,000M to 28,000M where each of the four before gave 71 to 79; a lower learning rate, one
  step of about 20 Elo and nothing after. More than fifteen late recipe changes were level.
* **History before exploiters and pools** (owner): those are tuned to a representation, so it moves first.
* **What the network is blind to.** It cannot tell a card played this turn from one discarded three turns ago,
  who played it or how; a battleground broken this round from one long contested; a coup that failed from no
  coup. The one-play block of P59 was read by the network and worth about a point.
* **What to expect, honestly.** The measured value of history so far is modest (about a point for one play of
  memory; about 35 Elo in the search for a hand inferred from past play). This is a bet on a class of
  information and on a form of network, not a measured gain.

## Why attention has not helped so far (from the record)

* **Only one attempt was a test, and its cause was never found.** J5 (A35, the token transformer as the main
  path) learned about twice as fast as its control to 1,200M (53.1% head to head, 54.2% at 2,000M), then stood
  still for 1,600M while the control climbed (45.7% at 2,400M, 44.2% at 2,800M), and was stopped at 2,853M
  ([`P41_jaxcalibur_ingredients.md`](P41_jaxcalibur_ingredients.md)). Three causes were named -- its step, a
  private meta, 128-wide tokens; only the second was tested, and excluded.
* **Its step was twice the control's and never touched.** It ran the control's recipe unchanged: 3e-4 constant,
  no warm-up; per-update KL 2.3 times the control's by 400M and about twice through 2,400M. A lower-rate branch
  was proposed three times and not launched.
* **It pooled.** The trunk read the global token and the means of the country tokens and of the card tokens --
  the read-out the project's own early finding called the bottleneck, and the one M2 gained by removing.
  No reinforcement-learning run with attention had a per-card head.
* **It was 16 times slower a step** (6.5k steps a second against 107k), so it could never be taken to the 20,000M
  this line needed to plateau.
* **The other attempts were screens:** attention beside the trunk judged at 400M (A6: 57% at 240M, level at
  400M -- a read the record later disowned), grown onto a saturated network for 400M (A14, A18: level), paused
  at 180M and never read (A33), or fitted offline (A17; P62, where the search's departures themselves had little
  to learn).

So the record does not say attention cannot help here. It says the one full form was untuned, pooled and too
slow to run out, and that the rest were never run long enough to count.

## The record: the engine's own public micro-actions, in order

**Owner (2026-12-14), on the first measurement of a hand-made list of entry kinds:** "we should do something way
more systemic. Can't we just record all public microactions exactly as chosen on engine output?" So the record is
not a taxonomy of ours. It is the turn's stream of the engine's micro-actions -- decision type, id, sub-choice,
flags, and who acted -- the public ones, exactly as the engine encodes them, in order, cleared at the turn's
start.

* **It must not show whether a player had a choice** (owner: "the fact that there was no choice for Missile Envy
  is not public"). A public outcome appears in the same form whether it was chosen, forced, or produced inside a
  handler with no decision at all -- wherever the existence of a choice depends on a hidden hand.
* **Public facts only:** a choice the other side cannot see is not in its view; the two headline cards are
  written together at the reveal.
* **Chance that is public** -- dice, a random discard -- is in the stream as the engine's own step where it has
  one, and as an entry of the same form where it does not.
* **What follows from a card and the board is not repeated:** an Event that moves fixed influence adds nothing
  beyond the card's own action.
* **Size:** the engine's raw decisions are 55 a turn on average and at most 97 in 76,000 turns, private ones
  included ([`../log/P65_turn_history.md`](../log/P65_turn_history.md)); the count under this rule, the cap and
  what happens on overflow are being settled before any engine change.
* **No rule changes;** games and the behaviour digest unchanged; it lives in the state, as P59's record does, so
  search copies, dealt worlds, saved positions and the page carry it; the replay converter fills it.

## How the network reads it

* **In the observation:** an appended block (a new `obs_features` bit), one slot an entry holding the
  micro-action's own fields and who acted. A seat without the
  bit reads exactly what it reads today.
* **A small encoder, beside the grouped trunk, not in place of it.** Each entry becomes a token: its decision type,
  who, its place in the order, its sub-choice, and the embedding of the card or country it points at, taken from
  that card's or country's own row of the current observation -- nothing in the token is specific to one kind
  of action. Two attention layers among the turn's tokens only -- at most
  128 tokens of width 64 to 96, against J5's 195 tokens through three layers for every decision.
* **Two read-outs, neither a mean:** a few learned queries attend over the tokens and join the trunk's input;
  and each country's head receives the tokens that point at that country, so "couped here by the opponent two
  plays ago" reaches the head that decides about that country.
* **Its own step.** A warm-up and a lower rate for the new path, and per-update KL watched against the control
  from the first read -- the two things J5 lacked.
* **Zero-initialised read-ins**, so a trained network can be branched into it unchanged at step 0.
* `last_play` is contained in it and is not used with it.

**Cost, to be measured before any run:** the rollout's forward and the update with the encoder at widths 64 and
96, one and two layers, on the base's recipe; the bar is that a from-scratch run to the plateau stays within
about a week of the GPU.

## What is left out, on purpose

* **Earlier turns** (owner: almost nothing in them).
* **Anything hidden or inferred:** no belief, no estimate of the opponent's hand.
* **A full transformer over the board and the cards.** The encoder is over the turn's actions; J5's open
  questions (its step, its read-out) can be asked of it later and separately.
* **A change to the base's 3,824 floats.** Appended, as every block.

## How it would be tested

0. **What the record says about the hand and the next move, before any trainer work:** on logged self-play, fit
   the opponent's hidden hand and its next action from the observation with and without the turn's actions. It
   bounds what the block can give; the fit with tokens also sizes the encoder.
1. **In place at the plateau:** R226's 36,000M state branched into it, against R226's own continuation, beside
   the `last_play` and width probes now queued. A gain there is evidence; none is not conclusive.
2. **From scratch:** the base's recipe with it, the `coup_loss_slot` bit and a learning rate that goes on
   falling to 3e-5, read against the base's own networks at each doubling (875M, 1,750M, ... all on disk).
3. **Beside strength:** whether it presses after a forced play (people 30% against 22%, the network 25 to 26%
   either way), restores a battleground just broken (people 50%, the network 27%), and how its choices move when
   the tokens are removed.

## What it does not show

That history raises the ceiling: step 2 answers that and nothing shorter does. One seed.
