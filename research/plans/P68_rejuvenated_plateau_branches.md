# P68 — a cheap test for ceiling changes: branches from a rejuvenated plateau (owner's go, 2026-12-24)

**Approved to build and to calibrate on width** (owner: "lets try to pause transformer, in favor rescaling build
and width calibration. After that we will see, if we need to continue transformer from scratch, or can try to
add it inplace"). The plateau network's weights behind a normalisation are scaled back down, which leaves its
play unchanged and restores the size of its steps; a control and an arm are branched from that state and compared
at equal steps. If the pair reproduces the one ceiling result we know -- width -- it becomes the standard cheap
test; if not, it is dropped after a day.

**Answer, 2026-12-27: it does not reproduce width's gain, so the method is dropped as a test.** The rescaled and widened arm reads 49.6% ± 0.65
against its control at +2,400M, a fail by the rule ([log](../log/P68_rescaled_plateau_calibration.md)).

## Why

* **Branches from the plateau have given false negatives.** Width grown in place read level over 2,400M (50.6%)
  where width from scratch gained 25 to 35 Elo ([`../log/P63_clean_base.md`](../log/P63_clean_base.md)); a test
  from scratch that can see a ceiling costs three to four days.
* **A likely cause is measured.** The plain network's weights grow 16 to 26 times over a run and every later
  update turns them less: half a degree in 10M steps at the plateau where a young network turns seven
  ([`../log/E9_weight_norms_and_effective_step.md`](../log/E9_weight_norms_and_effective_step.md)). What is
  added to such a network is attached to something that hardly moves.
* **Cost is a constraint** (owner, 2026-12-23): ideas should be tested without a full run from scratch where
  that can be made to work.

## The rescaling

* **Which weights:** every linear layer followed by a LayerNorm (the two input projections, the global
  projection, the fusion, the first layer of each head that has a norm), weight and bias together, each side's
  network and the reference alike. Scaling them leaves the output unchanged up to the norm's epsilon.
* **To what:** each layer's own norm at the base's 600M snapshot. With the plateau's learning rate of 1e-4 that
  gives a turn of about 2 degrees in 10M steps, a network of about 4,800M.
* **The optimiser:** the gradient of a scaled layer grows as the weights shrink, so Adam's first moment is
  divided by the layer's factor and its second by the factor squared; nothing else is touched.
* **Not rescaled:** layers with no norm after them (the heads' output layers, the per-country head).
* **Checked before any run:** outputs before and after equal on the K1 positions in 64-bit; the first updates'
  turn at the expected size.

## The calibration on width

Both from the base's last state (`E9-A48-R219-S45`, 30,400M), the base's recipe and view, the learning rate
1e-4, alone on the GPU, 2,400M each (about 7 hours).

| | what |
|:---|:---|
| control | the rescaled network, nothing added |
| arm | the rescaled network widened in place to 512 / 960 as the same function (the earlier probe's widening) |

Reads at 800M, 1,600M and 2,400M: the arm against the control at the same step (2,000 deals a side, keyed
chance), and each against the base's last SWA, J1's best and B6's soup.

* **The method works** if the arm is at 52.5% or more against the control at 2,400M and rising across the
  reads: the size the run from scratch showed from 3,200M on.
* **It fails** at 51% or under, where the un-rescaled probe read; in between, both go on to 4,800M.
* **A second answer for nothing:** the control against the base's last SWA says whether restoring the step alone
  moves the plateau. Both branches are expected to dip first, the step being larger; only the pair counts.

## After it

If it works: the transformer level added to the rescaled wide network against that network's own rescaled
control, in place of days of the run from scratch; then the other candidates that can be switched at a branch
(a shorter trace, the exploration term, the learning-rate schedule). If it fails: the transformer run from
scratch resumes from its saved state.

## What it does not show

What a run from scratch reaches: a change that helps a rejuvenated mature network still needs one long run to
confirm. The rescaling's own effect on strength is confounded with the larger step.
