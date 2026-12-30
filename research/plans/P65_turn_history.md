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
  information and on a form of network, not a measured gain. (2026-12-30, R185 under the site's search: the
  inferred hand +25 ± 6 Elo, the real hand +62 ± 5, the most a better guess could give that search --
  [`../log/P35_hand_knowledge_ceiling.md`](../log/P35_hand_knowledge_ceiling.md).)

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

## Decided by the owner (2026-12-14)

* **The record** is the engine's public micro-actions as encoded, five bytes an entry (the micro-action and the
  card being resolved), at most 192 a turn; past that the record stops for the turn and a flag in the
  observation shows it, with no failure; it replaces the unused `ActionHistoryBuffer`.
* **The three short cuts are deleted** (Missile Envy with one highest card, Blockade and Latin American Debt
  Crisis with nothing to discard): the asked path is the only one, its sole answer played by the engine. Today
  the taker's observation differs by whether the giver had a choice, which is not public; this closes it.
* **Raw facts with each entry, no judgements of ours** ("level 1"): both sides' influence in the country the
  entry points at, just before and just after, and DEFCON and VP at the time. A derived stamp (who controls,
  the region's status) was refused: the network is to work out what a point meant, which needs the history and
  the position to meet inside it.
* **The layout as built** (the same day): nine bytes an entry with influences capped at 127 (192 bytes of the
  state kept free; a test fails if the cap is ever reached); DEFCON and VP taken after the step; the observation
  block of 192 rows by 14 numbers, 2,690 floats, accepted for the offline comparison, its transport to be decided
  before any training run reads it.
* **The order of experiments below is agreed**, the overlap test included.
* **A memory the network writes itself** (a recurrent state) is the fully learned form and is not taken now: it
  needs sequence training, the network run on the opponent's moves, and a memory in every dealt world of the
  search.

## The network: history and position together

* **Full attention over everything is out of reach.** J5 ran 195 tokens and was 16 times slower than the base;
  with up to 192 history tokens the attention work is about four times that.
* **A bounded form:** a small set of learned summary tokens (about 32) reads all the inputs -- the countries,
  the cards, the globals and the turn's entries -- attention runs among the summary tokens only, and each
  country's decision queries them. The cost grows with the number of inputs, not its square; nothing is
  averaged, which was J5's read-out.
* **The modest form:** the present network with a small encoder over the turn's entries beside it, read by
  learned queries and by each country's head. It can be grown onto a trained network.
* Either takes its own warm-up and step, with per-update KL watched against the control -- what J5 lacked.

## The order of experiments

| | what | where | decides |
|:---|:---|:---|:---|
| 0 | the two in-place probes already queued at the plateau: one play of memory, and width | GPU, about 12 h | whether a settled network takes up either at all |
| 1 | the engine: the short cuts deleted, the record with its raw facts, the observation block; each accepted on games identical by seed | CPU | nothing runs on it before that |
| 2 | playing the next rollout while the update runs (the profile's +55 to 60%), on the base's recipe from scratch to 1,750M or 3,500M against the base's own networks at those steps | GPU, 4 to 8 h, while 1 is built | whether every later run is a third cheaper |
| 3 | an offline comparison on tens of millions of logged rows with the record: the game's outcome, the opponent's hidden hand and its next move on held-out games, and the cost of a forward, for the present network, the modest form and the bounded form at one or two sizes | GPU and CPU, hours | which form goes to training; a form that does not beat the present network there is dropped |
| 4 | if the modest form survives: grown onto the plateau network, 2,400M against the line's own continuation | GPU, about 6 h | whether history moves a plateau |
| 5 | one run from scratch of the chosen form with the record, the `coup_loss_slot` bit and a learning rate falling to 3e-5, read against the base at each doubling from 875M | GPU, days | the ceiling; stopped if behind the base at 7,000M |
| 6 | after the representation is settled: the fresh-exploiter measure and the standing exploiter loop | | |

**Step 0 done (2026-12-15): both level.** Over 2,400M from R226's 36,000M state, one play of memory read 50.2%,
50.9%, 50.6% against R226's same windows and twice the width 51.5%, 49.2%, 51.1%; the memory block was read a
little (the top choice changes in 1.9% of positions when it is zeroed); the wider network costs 12 to 14% of
speed for 2.3 times the parameters ([`../log/P63_clean_base.md`](../log/P63_clean_base.md)). A settled network
takes up neither in place, so step 4 is expected to show little and the weight rests on steps 3 and 5.

**Step 1 done (2026-12-15):** the short cuts deleted and the record merged, the engine rebuilt, the K1 bank
rewritten (1,991 of 2,000 start rows identical to the old bank's).

**Step 3 as briefed** (built on the CPU while step 2 has the GPU; the fits run after it):

* **Data:** about 50,000 sampled self-play games of R226's last network on the merged engine, stored as
  `(seed, actions)` and streamed with the record's block rebuilt on the fly; a tenth of the games held out.
* **Targets, each from one side's view:** the game's outcome; the opponent's hidden hand; the opponent's next
  play (card and use), seen from the other seat just before it. Not the mover's own next move: the network that
  played the data chose it without history, so history cannot help there by construction.
* **Candidates, each from scratch on the same rows and budget:** the present network; the present network at
  twice the width, the control for capacity; the modest form (an encoder over the entries beside the trunk); the
  bounded form (about 32 summary tokens reading every input) at two sizes.
* **Measures:** held-out loss by target as a learning curve; the cost of a forward and of a training step; for
  the two history forms, the same with the record zeroed.
* **Rule:** a form goes forward only if it beats both the present network and the capacity control on the
  hidden hand and the opponent's next play by more than the spread between two seeds, at no less than half the
  base's speed.

**Step 3 corrected after a review against the code (2026-12-15; the build started on the CPU):**

* **What it can show.** R226 plays without history, so on its own games history can predict the outcome and the
  next play only through the hidden hand: the hand is the primary target, and each form is read as the share it
  closes of the gap between the capacity control and the best the information allows (the particle tracker's
  posterior; P35a: log-loss 0.336 against 0.384 for the prior and 0.371 from the observation). It cannot show
  what history is worth against an opponent that itself reads history.
* **Data:** 200,000 games at temperature 1 (about 96M decisions), split by game 85 / 5 / 10; 50,000 was too few
  (each game's rows share one outcome). Replay of `(seed, actions)` reproduces every observation bit for bit,
  the record included.
* **The value target** is win or loss only and is out of the rule; the next play is scored as the card at the
  opponent's card choice and the use given the card.
* **A fifth candidate:** the present network with the one-play block from scratch -- does a fixed summary
  already get the gain.
* **The rule, fixed before the fits:** a form's worse seed beats the better seed of the present network and of
  the capacity control on the hand from action round 2 on, closes at least a fifth of the gap from the control
  to the posterior, the next play agreeing, at a predicted trainer speed of at least half the base's.
* **Cost** is measured in the trainer (minutes of the trainer a form on an idle GPU), since the rollout's
  forward runs at batch 1,024 under fixed shapes.
* **GPU: 10 to 12 hours** with contingency, after the overlap test.
* **Found on the way:** one global (whether the mover may stop early) is copied into the non-mover's view
  whatever the perspective, and its value can depend on the mover's hand (UN Intervention's card choice; a pass
  legal only with no playable card -- about 0.4 times a game). **It is read today**, contrary to the first
  report: the afterstate critic's rows are observed from the side that has just acted, and the rollout root's
  leaves from the root mover's side, often at the opponent's decision; so are the tree searches' leaves and
  three evaluations. In 30,519 decision states the non-decider's slot is 1 in 5.6%, nearly all of it public
  structure. The fit zeroes it on non-mover rows. A gate in the engine would change what trained critics and
  the search read, so it needs a feature bit; the owner's call.
  **Owner (2026-12-15): the non-decider reads 0 there, and the fix is made whatever it costs -- "current model
  essentially cheats".** Built as a feature bit of no width, the default for new from-scratch runs; its effect
  measured by two searched matches, one side with the bit and one without (the site's search player, and R226's
  last network under the same search). Raw-network play reads only the decider's view and cannot change.
  **Clarified the same day: the gate is on by default everywhere, existing networks included;** the matches
  decide only whether those networks remain a valid baseline with it on or a baseline trained with it is needed.
  **Where the true hand shows:** in training only. The search redeals the hidden cards in every world before
  its leaves are read, so there the slot reflects a sampled hand; the afterstate critic's rows are real
  self-play states, so there it reflects the real one. In play it is a mismatch between what the critic was
  trained on and what the search shows it, not hidden information.

**Step 2 done (2026-12-15): the overlap is not adopted.** From scratch on the base's recipe it read 40.0% at
800M and 43.2% at 1,600M against the base at the same steps, at 1.4 to 1.5 times the speed, and was stopped
under its rule ([`../log/E9_training_throughput_profile.md`](../log/E9_training_throughput_profile.md)).

**Step 3 built (2026-12-15); two cheaper readers added before the cost bench.** All 200,000 games replay on
the merged engine (134.8M rows); the record at a row is 30 entries at the median, 72 at the 99th percentile, 114
at most, so the readers take one static bucket of 128 entries, which cuts no row seen. In a CPU smoke the
attention forms ran at 5 to 7% of the present network's speed, so the rule's cost line may stop them at the
bench; two readers without attention join the candidates under the same rule:

* **entity scatter:** each entry embedded (its fields, its position in the turn, its raw numbers) and summed
  into the row of the country it points at and of the card it names; those rows enter beside the board's and
  the cards' projections. Linear in the entries; no mean.
* **recurrent:** one GRU layer over the entries in order, its final state read into the trunk.

The training options for any record form, and the block's training name, are not added before the owner's word
on a run.

Between runs, when the GPU has a gap: the search dealing only hands the rules allow (a match of about 35
minutes), and a Europe specialist switched to the plain reward against the frozen base (about an hour).

## What it does not show

That history raises the ceiling: step 2 answers that and nothing shorter does. One seed.
