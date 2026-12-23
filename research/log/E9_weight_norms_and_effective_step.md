# Weight norms and the effective step: the transformer part is steady, the plain network's step decays (2026-12-23)

**Conclusion.** The two-level run's transformer shows no early sign of losing plasticity: its weight norms have
grown 4 to 7% in 600M steps and it turns by about 2 degrees every 10M steps, steadily. The sign is in the plain
network instead, in both runs alike: its weights grow fivefold in 600M steps and the same 10M steps turn them
six times less than at the start. Over the wide run's 32,900M the norms grew 16 to 26 times and the turn per
10M steps fell from 20-40 degrees to about half a degree, of which the scheduled fall of the learning rate
accounts for a factor of three.

**The question** (owner, 2026-12-23): measure the current transformer run for early symptoms of plasticity
loss. The mechanism looked for: behind a normalisation a weight matrix can grow without changing the output,
and the larger it is the less an update of fixed size turns it -- the effective learning rate decays with no
schedule asking for it (Lyle et al. 2024, [arXiv 2407.01800](https://arxiv.org/abs/2407.01800)).

**Setup.** Weights only, read in place from the snapshots every 10M steps: the two-level run
(`/workspace/data/scratch/p66/smoke/fast_start_p67_S_x0.25_*`, 0 to 600M) and the width run
(`E9-A53-R219-S45`, 0 to 32,930M) as the control for the plain network. For each group of matrices: the norm,
and the angle between its weight vector at consecutive snapshots (from the relative change; a direct cosine
loses the small angles to rounding). US network; no activations were read, so dead units and the rank of the
features are not here.

## The first 600M steps

| | norm at 10M | at 600M | turn per 10M steps at 10M | at 600M |
|:---|---:|---:|---:|---:|
| transformer: attention matrices | 22.6 | 23.5 | 1.9° | 2.0° |
| transformer: its MLPs | 34.0 | 36.5 | 3.0° | 2.3° |
| transformer: token inputs | 11.4 | 12.0 | 2.4° | 1.7° |
| transformer: identities and registers | 3.2 | 5.3 | 6.0° | 5.6° |
| the read-ins into the plain network | 0.9 | 21.3 | | 9.5° |
| plain network: input projections | 25.7 | 126.5 | 40° | 6.5° |
| plain network: fusion | 19.0 | 55.1 | 19° | 7.6° |
| plain network: policy heads | 24.5 | 57.2 | 21° | 6.3° |
| the wide run's input projections / fusion (control) | 25.9 / 19.0 | 123.9 / 55.6 | 41° / 19° | 6.6° / 7.8° |

* The transformer's turn dipped to 1.2° around 100M and has risen since; nothing in it is slowing.
* The read-ins have grown from nothing to a norm of 21: the plain network is using what the transformer hands
  it.
* The plain network behaves the same with and without the transformer beside it.
* Consecutive changes are slightly opposed in every group (cosine -0.03 to -0.10) after the first 100M: a
  wander around a slowly moving point, in both runs.
* The stable rank of the weights falls everywhere (the transformer's last block: 54 to 35 for attention, 45 to
  26 for its MLP; the fusion 70 to 27, against 75 to 33 in the wide run); it falls as structure is learned and
  is noted, not read as a fault.

## The wide run's whole length

| step | learning rate | norm: input projections / fusion | turn per 10M steps: input projections / fusion |
|:---|:---|---:|---:|
| 10M | 3e-4 | 26 / 19 | 41° / 19° |
| 600M | 3e-4 | 124 / 56 | 6.4° / 7.7° |
| 3,000M | 3e-4 | 299 / 139 | 2.8° / 3.6° |
| 4,800M | 3e-4 | 390 / 184 | 2.2° / 2.8° |
| 9,600M | 1e-4 | 510 / 239 | 0.65° / 0.76° |
| 20,000M | 1e-4 | 583 / 272 | 0.56° / 0.62° |
| 32,900M | 1e-4 | 666 / 310 | 0.49° / 0.51° |

At a constant learning rate, from 600M to 4,800M, the turn falls about threefold on its own; from the start,
about fifteen-fold. The fusion's stable rank goes from 75 to 9.6.

## What it means, and does not

* For the transformer: no early symptom. The watch is worth keeping, since the earlier attempt stalled after
  1,200M.
* For the plain network: the recipe carries a learning-rate decay nobody scheduled, of the size of the
  scheduled one several times over. This does not say it hurts: a smaller step at the plateau gave the base its
  last 20 Elo. It does fit two things in the record -- a plateau network that fits new targets far worse than
  fresh weights, and additions grown onto a mature network reading level where the same addition from scratch
  gained -- and it bears on any plan to add the transformer to the mature wide network, whose weights now turn
  half a degree where a young network turns seven.

**What it does not show.** Activations (dead units, feature rank); whether the decay costs strength -- that
needs a run with the norms held, which has not been made.
