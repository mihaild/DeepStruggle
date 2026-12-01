# P62: can attention learn what the search knows? An offline student test (owner, 2026-12-01)

**What this is.** P36c's test repeated on the current main with the one student it never had: the network with
attention over country and card tokens. No training run; about an hour of GPU for labels and short supervised
fits.

## Why

Where the main line ends has not moved with recipe details, the noise of the update, data per update, memory or
exploiters ([`../log/P60_recipe_branches.md`](../log/P60_recipe_branches.md)); attention in training has ended
level or behind three times (A6, A18, A35 -- faster early, the same or a lower end), each under shared weights
and other confounders, at 9 to 16 times the compute. The one thing that reliably adds strength is the rollout
root at play time, about 146 Elo on the same network, and P36c found that this network family does not absorb
it: a student plays the root's move at 15-25% of the unseen positions where the root departs from the network,
where the network's own second choice is the root's move 51% of the time; a deep student of 8.7 times the
parameters memorised the same and generalised no better
([`P36_issue_bank_and_distillation_test.md`](P36_issue_bank_and_distillation_test.md),
[`../log/E7_distill_ladder.md`](../log/E7_distill_ladder.md)). Every student there was a plain projection
network. Whether a network that can relate countries to each other and cards to countries generalises those
corrections is not known, and it is the cheapest evidence there is on whether the network's form is worth
GPU-days.

## The test

**Labels.** `tools/distill_targets.py` as P36c ran it, on R185's 19,920-20,000M SWA and the current engine (the
P36c file, `data/datasets/p36c/targets.npz`, holds game states of the old size and cannot be read): 200,000
entry decisions from 2,000 greedy games, about a tenth held out by game; the measured root's improved policy and
pick (4 candidates, 64 worlds, horizon 4, rule z2, keyed chance, aligned), the held-out rows searched twice so
that the root's agreement with itself is the ceiling.

**Students** (`tools/train.py --mode policy-fit`, the value path frozen, to convergence as P36c: 60 epochs; per
side, as the networks are):

| student | what |
|:---|:---|
| S0 | R185 fine-tuned, lr 1e-3 -- P36c's best form, the baseline on today's network |
| S1 | R185 with two token-attention layers grown at identity beside its trunk (`--resume-grow-tokens`, A18's form: it starts as R185 exactly), fine-tuned the same way |
| S2 | S1 plus a per-card head grown at identity (`--ladder-head-entities both`, its last layer zero): each card's logit also read from that card's own token after it has attended to the board -- the form aimed at the card choice |
| S4 | R185 with the per-card head alone, no token layers (each card's logit from its own row and the trunk's context): what a per-card path gives without attention |
| S3 | R185's shape from scratch -- the memoriser, for the training-fit ceiling |

If growing either form onto the per-side networks or under policy-fit does not work as built, report it; do not
adapt the form silently.

**Why these students (revised 2026-12-01).** The labels are entry decisions -- which card to play -- and the
searched-leak census on B6 and J1 (`research/log/E9_B6_J1_searched_leak_root64/leak_B6.md` and `leak_J1.md`, in the main checkout)
puts 48% of what raw play loses to the best move there, on 23% of the decisions (influence targets 25-28%, play
mode 10-14%, headline 8-10%). The network has no per-card path: the 110 card logits come from the 480-wide trunk
vector alone, where the country logits have a head that reads each country's own row. The first draft's region
attention acts on the country logits only and cannot change a card choice, so it is dropped from this test; S2
and S4 separate "a per-card path" from "a per-card path that has looked at the board".

**Readings**, each per side, on the held-out departures (positions where the root's top move is not the
network's argmax): the student's training fit on departures; its held-out agreement with the root's move; its
held-out agreement overall; and, as the distillation ladder's standing check, the realised gain of the student's
argmax as the root values it on seeds it never saw, with the student's departure rate. Beside them: uniform over
the other legal moves, the network's own second choice, and the root's agreement with itself.

**What it decides.**

* S1, S2 or S4 at ten points or more above S0 on the held-out departures, with a realised gain above zero at a
  departure rate of 5% or more: attention generalises what the plain network does not. The network's form is then
  worth a design for the scale we can afford (fewer tokens, the heavy part once per card play) and a run.
* Within three points of S0: attention does not help the network absorb lookahead at this amount of data, and
  with its three level runs in training it is closed at any size one GPU affords.
* Between: more data on the best form once (400,000 decisions) before either reading.

## Cost

Labels about an hour of GPU (in the wait for B2's reads, when the card is otherwise idle); S0, S3, S4 under an
hour each, S1 and S2 several times that; no run to launch after it without the owner's word.

## What it does not show

A student fitted to 200,000 positions says whether the form generalises a fixed teacher's corrections, not what
the form reaches in self-play.
