# P59 — memory: the opponent's last card play in the observation, and two heads about the opponent (owner, 2026-11-29)

**Approved to build, not to run (owner, 2026-11-29).** An appended observation block that shows each side what
the opponent's last card play did, country by country; and, as a second arm that changes no observation, the two
training-only heads about the opponent that P41 queued and never ran.

> **Built as specified, nothing run (2026-11-29, the running session; branch `p59-last-play`, to be merged after
> P58's reads).** `A42` = A40 + `last_play` (bit 14, 176 floats, opt-in); `--resume-add-features last_play` widens
> with zero columns (the same function to ~1e-6). `GameState` 1,664 -> 2,496 bytes (1,600 under the limit): the
> two records in int16, never clipped, and a board snapshot at the card choice -- more storage than the ~350 bytes
> estimated here, no change of shape. Games identical (the E9 behaviour digest unchanged); observations without
> the bit unchanged float for float. Cost, measured on the CPU only while the GPU was busy: rollout forward x1.13,
> update x1.08, +88K parameters (+3%), the batch runner 1-5% slower. The converter fills the record (checked
> against the next board; the whole-corpus test passes). The heads: `--aux-opp-card`, `--aux-opp-hand`, per side,
> learner rows. Edge cases as built: a headline cancelled by Defectors is a play that changed nothing; a trap
> discard records no use; a Cuban Missile Crisis payoff at the head of a round is outside the play.

## Why

* Every system the project measures itself against gives its policy the game so far or a model of the opponent
  (AlphaStar a recurrent core and a league; Ataraxos a belief network; Jaxcalibur the last 16 events as tokens
  and heads for the opponent's next action and hidden attributes, the two ingredients its authors credit most --
  [`../method/references.md`](../method/references.md), [`P41_jaxcalibur_ingredients.md`](P41_jaxcalibur_ingredients.md)).
  Ours reads the current board and its own hand and nothing of what was just done.
* In a game with hidden hands the opponent's past choices are evidence about its hand, so a policy of the current
  position alone is a restricted class -- and the main, every exploiter and the search's playouts are all in it.
  That fits what we see: nothing we train finds a hole in the main, and people do.
* The habits that separate the networks from people depend on the last play: answering where the opponent just
  added influence (network 11.5%, people 19%), restoring a battleground just broken (27% against 50%)
  ([`../log/E9_play_triage.md`](../log/E9_play_triage.md), [`../log/E9_battleground_repair.md`](../log/E9_battleground_repair.md)).
  From today's observation a fresh break and an old contested battleground are the same input.
* P41's history tokens and opponent heads were ordered behind the token transformer and never run.

## The block: `last_play` (the next free `obs_features` bit, 14)

For the decider D with opponent O, appended after the base and the earlier blocks, 176 floats (+4.6%):

| part | floats | content |
|:---|---:|:---|
| per country | 84 | the change of O's influence there during O's last completed card play, / 4, signed, no cap |
| per country | 84 | the change of D's influence there during that play (a coup, a realignment, an Event), / 4, signed, no cap |
| global | 5 | how the card was used: Event only, Ops for influence, coup, realignment, the Space Race (one-hot; an opponent's card played for Ops counts as its Ops) |
| global | 1 | the card's Ops / 4 |
| global | 1 | whose Event the card carries, from D's side: +1 mine, -1 the opponent's, 0 neutral |
| global | 1 | 1 if that play was in the current turn, 0 if it is the previous turn's last |

* **A card play** is one side's action round from its card choice to the round's end, everything inside it
  included (its Events, the other side's forced answers), and each side's own headline. The record is written when
  the play completes; while a play is in progress the board already shows it and the record still holds the play
  before. Zeros before a side's first play.
* **All of it is public:** influence changes and how a card was used are open information.
* **Not a default.** Opt-in by name (`--obs-features ... last_play`) until its runs are read.

**In the engine (the owner's approval covers it; no rule changes).** `GameState` carries, per side, the influence
changes of both sides during that side's last completed play (2 x 84 x 2 bytes) and the six facts of the global
part: about 350 bytes inside the 4 KB limit. It lives in the state so that the observation stays a function of
the state: search copies, determinized worlds, saved positions and the page all carry it. Games are unchanged.

**In the network.** The two per-country floats join the country rows wherever those are read (the grouped board
projection and the per-country head); the eight join the global group. A new A code on the per-side form. A
branch of an existing network starts with the new columns at zero, so it computes the same function at step 0.

**Elsewhere.**

* Saved positions and replays carry the record (zeros when read from an older save).
* The human-log converter fills it for each rebuilt entry from the log's previous board, so the positions it hands
  out show the opponent's last play as the person saw it.
* The WebAssembly build stays bit-identical with the native one.

**Tests.** The record equals the board's difference across a play on driven games (both sides, headlines, a play
with an Event inside an Event, a play that changes nothing); D's block is O's record seen from D; a network
without the bit gets the observation and plays the games it did before; the state stays under 4 KB; the stubs,
the replay schema and the wasm parity test pass.

## The second arm: two heads about the opponent (no observation change)

As P41's J2 and J3, on the current per-side recipe; the policy reads nothing new.

* **The opponent's next card play:** at a learner's card choice, a head on the trunk predicts the card the
  opponent plays at its next card choice; cross-entropy against the rollout's own record, at a weight; rows with
  no such decision in the rollout masked.
* **The opponent's hand:** a head predicts, for every card not seen, whether the opponent holds it; the true hand
  from the engine state as the target (a training target only); logged against P41's reference numbers (the prior
  0.3914, the public probe 0.3780).

## The runs, when the owner says (not now)

1. **From scratch with the block,** the recipe and seed of `E9-A39-R169-S45`, to 2,000M, against that run's own
   snapshots at matched steps.
2. **A branch of the current main into the block,** 800M beside its control.
3. **The heads,** from scratch the same way, and both together if each is at least level.

**Reads.** (1) Is the block used: the play and the score with the block zeroed at evaluation. (2) The
history-dependent habits on human positions: answers where the opponent just added, contested breaks restored.
(3) Strength at matched steps head to head and against the references. An addition of information is judged on
a gain: (3) at 52% or over against the control at matched steps, or (2) moving clearly with (3) level.

## Considered and not first

| | what it adds | why later |
|:---|:---|:---|
| the opponent's whole turn so far, per country | 168 more floats | the natural second step if the last play alone helps |
| the last 16 decisions as coded tokens | 48 floats, order kept | this network has no layer that reads a sequence, and a per-country change is read more directly than a code |
| a recurrent core | real memory | hidden state through training, search and the page: far beyond a first test |
| who played each discarded card, and how | 330 floats | a weaker link to what was measured |
