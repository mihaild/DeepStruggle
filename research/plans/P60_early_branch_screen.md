# P60: recipe changes screened where the line still climbs (owner, 2026-11-30)

**What this is.** The recipe changes of the checked audit
([`../log/E9_training_audit_checked.md`](../log/E9_training_audit_checked.md)), each run as a branch of the main
line at 2,400M, where the line gains about five points per 800M, instead of at 20,000M, where it gains under one.
Plus one arm of a different kind: the same recipe on twice the data per update, which asks whether more compute
buys anything at all.

## Why early

A branch of R185 at 19,200M can show a change that moves the level at once (the learning-rate cut did, +4-5
points in 400M). It cannot show a change in how fast the network learns: R185 gains about 0.7 of a point per
800M there, so learning 30% faster is 0.2 of a point, and the three unrelated branches read so far landed at
50.5-51.6% against it. Four of the five changes are of the second kind. 10,000M is no better: the line gained
under 2 points against B6's soup from 8,000M to 10,400M and saturated at its rate there. From 2,000M to 4,000M
it gained 10 (30.6% to 40.6%); 30% faster is about 3 points over the leg, and the advantage filter's claimed
2.5x would be unmistakable.

**What is being looked for is a higher ceiling** (owner, 2026-11-30), and a higher ceiling need not come with a
steeper early line; whether the two go together is not known. So the early branch is one of two instruments and
it can only say yes: a change that leads here learns faster, and a change that is level here may still end
higher. The other instrument is the late branch: at 19,200M the line's level is its recipe's ceiling, so a change
that raises the ceiling shows there as a branch climbing above its control (the learning-rate cut did, within
400M). Each change is read on both before it is dropped. Early leads have vanished before (the head-norm arm, the
token transformer), so the early read is the lead at two points and its direction.

## The form

* **Parent:** T1, `E9-A39-R169-S45@1600M+R170`, from its 2,400M resume state (a grid point). T1's flags
  unchanged except the arm's (`launch_flags.py --diff` shows only the named lines): lr 3e-4, entropy bonus 0.01,
  zero-avoiding term 0.01, `ref_update_freq` 200,000, T1's observation (`headline_reveal`, `opp_event_gated`),
  no side-independent update.
* **Leg:** 1,600M, to 4,000M. **Control:** T1 itself, which exists (SWAs at 3,200M, 4,000M, 4,800M, 5,600M ...).
* A new R code each; one arm per GPU slot.
* **Everything per side** (owner): the two networks share nothing but the games they play against each other, so
  any filter, threshold or normalisation an arm adds is taken per seat (`--adv-filter-scope side` in E1).

## The arms

| arm | change | kind |
|:---|:---|:---|
| E1 | `--adv-filter-quantile 0.5` (the policy update on the half of rows with the larger advantage; the value loss on all) | learning speed |
| E2 | the critic side together: `--predeal-value-coef 0.03 --afterstate-value-coef 0.27` (weights by share of rows) and `--win-value-loss bce` | what the trunk learns |
| E3 | `--entropy-coef 0`, the zero-avoiding term kept at T1's 0.01 | the policy's sharpness |
| E4 | `--ref-update-freq 5000000` | stability |
| E5 | **twice the data per update:** `--num-envs 1024 --batch-size 32768`, everything else T1's (the same 64 optimiser steps an iteration, the same rate), run to 5,600M | does compute convert |

* **E2 is dropped for now (owner, 2026-12-01), not run:** its late form (R201) left the win head unchanged to
  three decimals, and the GPU goes to P61's sweep. The cross-entropy on the win head (`--win-value-loss bce`)
  stays built and untested.
* **As first planned -- E1 and E2 first, side by side.** E2 groups two corrections on one side of the network to halve the cost; if
  it wins, the two are split afterwards.
* **E3 and E4 after**, and only if the late branches leave the question open: R200 (entropy off at 19,200M) is
  read -- no level shift, the policy sharper; R202 (slow reference) is running.
* **E5 is approved (owner, 2026-11-30)** and takes the first pair with E1 (it is the longest leg: 3,200M). Two reads: at 4,000M against T1's 4,000M
  (matched games played -- half the updates, each on twice the data) and at 5,600M against T1's 4,000M (matched
  updates -- twice the games). The diagnostic says a minibatch's PPO gradient is mostly noise (its repeating
  part about half of it for the US, about none for the USSR), which predicts a clear lead at matched updates. If
  that lead is there, the limit is gradient noise and more hardware turns into strength in proportion; if E5 at
  matched updates is level with T1, more data per update buys nothing and the limit is in the signal or the
  network, not in compute.

## The reads

At 3,200M and at 4,000M, the SWA of the last 80M, greedy:

1. Head to head against T1's SWA of the same window, 2,000 deals a side, per seat.
2. Against B6's soup (the scale the line's curve is drawn on) beside T1's own number.
3. Training metrics over the leg beside T1's: entropy, per-update KL, clip fraction, explained variance, the
   sampled endings, seat balance; E1 also the share of rows kept; E2 the three critic losses and AUC.

**The bars.** A change leads when it is at 53% or over against T1 at 4,000M **and** its lead at 4,000M is not
smaller than at 3,200M; a lead that shrinks is recorded as a head start. A change that leads is run on to 4,800M
against T1's 4,800M. **A change that is level here is not rejected**: it goes to its late branch.

## The late branches (the ceiling)

Branches of R185 at 19,200M against R185's own continuation, read head to head at matched updates; 53% or over is
a raised ceiling.

| late branch | change | state |
|:---|:---|:---|
| R200 | entropy bonus off | read: 51.2% ± 0.8, no change of level in 800M; the sampled policy sharper |
| R201 | extra critics by share of rows | running |
| R202 | slow reference | running |
| L1 | the advantage filter, per side | proposed, after E1's read |
| L5 | twice the data per update (`--num-envs 1024 --batch-size 32768 --ref-update-freq 400000`), 1,600M (the control's 800M of updates) | **approved (owner, 2026-11-30)** |

L5 is the direct question about the ceiling and compute: if the line at 20 billion steps is held down by the
noise of its updates, twice the data per update lifts it as the rate cut did, and four times lifts it again --
strength bought with hardware. If L5 is level, the ceiling is not a matter of noise.

**Can a network at its ceiling still move? (owner's caution.)** A late branch that stays level has two readings:
the change does not raise the ceiling, or the network at 20 billion steps no longer learns what it is given. What
is known: the line still moved at 10,400M (the rate cut, +4-5 points in 400M) and R185's exploiters still gain
3-6 points in 800M from its 20,000M state; but the `last_play` block was worth 0.8 points to a network that met it
at 19,200M and 2.4 to one that had it for its first 800M (at three times the rate, so not a clean comparison),
and the head norms are 16 and 40 times a fresh network's. So L5 is read with two supports:

* **A plasticity probe, no training run** (the running session, CPU): from the weights of T1 at 2,400M, T1 at
  9,600M, R185 at 20,000M and a fresh network, fit the same new supervised target with the same optimiser and
  step count -- the engine-labelled card-and-board targets of `tools/scripts/card_board_targets.py`, the whole
  trunk trained -- and compare the loss after a fixed number of steps; beside it the share of units that never
  fire on a rollout and the effective rank of the trunk's output. A late network that fits as fast as the early
  one is plastic, and a level L5 then means what it says.
  **Run (2026-11-30): plastic.** R185 at 20,000M fits as fast as T1 at 2,400M, about 1% of units dead, no loss
  of rank; the trunk's weights are 13-60 times a fresh network's and growing
  ([`../log/E9_plasticity_probe.md`](../log/E9_plasticity_probe.md)). A level L5 reads as the ceiling.
* **A mid-line twin if L5 is level and the probe says the late network is stiff:** the same change on T1 at
  9,600M, where the line was at its ceiling for lr 3e-4 and is known to have been able to move (the rate cut at
  10,420M is the positive control, and R180's curve the comparison).

## What follows

The changes that count, together with the entropy bonus off and the `last_play` block if the owner keeps it,
make the next from-scratch recipe; E5's answer says whether that recipe is worth more hardware.

**The next from-scratch arm also fixes an observation gap (owner, 2026-11-30): a side is not shown which of its
own cards the opponent knows.** `observation.cpp` gives every card in the observer's hand the slot `MY_HAND`
whether its location is `HAND_*_UNKNOWN` or `HAND_*_KNOWN`; only the opponent's known cards are marked
(`KNOWN_OPPONENT_HAND`). Marking Defectors known changes 0 floats of the US's observation and 2 of the USSR's, so
the US cannot play differently when it is read, while the USSR does (it headlines a US card 27% of the time when
it knows the US holds Defectors, 5% otherwise). At 37% of US headlines the USSR knows at least one US hand card,
and it knows the US holds Defectors at one headline in 55, about one game in six
([`../log/E9_headline_defectors.md`](../log/E9_headline_defectors.md)).

* **The fix, decided (owner, 2026-11-30: form A), to build with that arm:** a feature bit of no width (as `headline_reveal` is) under
  which a card in my hand that the opponent knows carries `MY_HAND` **and** `KNOWN_OPPONENT_HAND`, so that slot
  reads "a hand card whose holder is public" on both sides. No floats added; a network without the bit sees what
  it sees now, so every existing checkpoint is unaffected, and the bit cannot be added to a trained network
  without retraining what it reads from those rows -- hence from scratch. Read the two slots as
  "I hold it" and "the other side knows who holds it": mine and hidden is the first alone, mine and known is
  both, the opponent's and known is the second alone. Not chosen: an appended 110-float block (the same
  information for 110 floats) and a ninth location slot in each card's row (a new base layout, every checkpoint
  refused).
  **Checked against everything that reads those slots (the running session, 2026-11-30): nothing breaks.** The
  network takes the eight location slots as plain inputs; the belief tracker's hypothesised cards are exactly the
  ones not known, so they carry `MY_HAND` alone (one condition to test when built: its `place_hand` puts them in
  `HAND_*_UNKNOWN`); the rollout root's worlds are engine states and follow the marks; `headline_reveal` writes
  that slot on the opponent's card only; the web page takes its observations from the same engine. Two probe
  scripts that decode a card's location as one-hot (`trunk_state_probe.py`, `card_country_interaction_probe`)
  need adjusting before they are run on such a network. The rule is one sentence -- the mark follows whether the
  card's holder is public -- and two cases follow from it: **the China card is in** (its holder is always public, so my China row carries both slots -- a
  constant, and the rule stays one sentence); **the mark is written after the headline override**, so a card of
  mine committed and revealed carries both (it is public) and a known card does not lose its mark during the
  headline. While the other side is still picking, a committed card keeps its hand location, so nothing of the
  first pick is shown.
  **Built (the owner's word to the running session, 2026-11-30), not run:** `obs_features` bit 15, `own_known`,
  no width, not in the default set; with the bit off every observation and digest is unchanged. It also marks my
  headline once it is shown early to an opponent with the space-race lead (the same rule: that opponent knows the
  card). The next from-scratch arm passes `own_known`.
* **With it, check the search at the headline:** the rollout root plays the opponent from the raw policy, and
  where a card is known the two roots answer models the other does not follow (searched US 16% Defectors against
  a searched USSR dumping a US card 36%). Whether that survives a US policy that can see the mark is read on the
  new network before anything is built for it.
* **The human-game converter carries no known marks** (0 of 4,068 headline decisions), so reads on people's
  positions show the network no card counting; to be fixed where the converter deals the hands, separately.

## What it does not show

The level a change saturates at: the screen measures slope between 2,400M and 4,000M at lr 3e-4. T1's early
observation and its shared update differ from R185's, so a change that depends on the three observation fixes or
on the side-independent update is not tested here.
