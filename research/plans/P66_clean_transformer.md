# P66 — the token transformer, run cleanly (proposal for the owner, 2026-12-20; code work approved 2026-12-21)

**The code work is approved (owner, 2026-12-21: "Yes, lets do the cpu code work"); the day on our card and the
rented run are not.** One from-scratch run of the token transformer as the network's main path, with
the four handicaps of the only earlier attempt removed, on a rented H100; before it, a day on our own card that
checks the code, sets its step size and looks for the earlier attempt's fast start. It follows the width run
([`P63_clean_base_from_scratch.md`](P63_clean_base_from_scratch.md)): twice the width is worth about 25 Elo at
equal steps, a modest gain inside one family of network, and the transformer is the one other family the record
has seen learn differently.

## What the earlier attempt was, and what is changed

J5 (A35, [`P41_jaxcalibur_ingredients.md`](P41_jaxcalibur_ingredients.md)): 195 tokens -- one global, 84
countries, 110 cards -- each a linear read of its own slots plus a learned identity; 3 pre-RMSNorm blocks of
width 128, 4 heads, full self-attention, an MLP of twice the width with its own weights for each kind of token;
the trunk read the global token and the means of the country and the card tokens. It learned about twice as
fast as its control to 1,200M (21.1% against 11.8% on the reference at 200M), then stood still to 2,853M, at
6.5k steps a second against 107k.

| | J5 | this run |
|:---|:---|:---|
| what the trunk reads | the global token and two means | the global token and 8 register tokens, concatenated; no mean |
| the two sides | one network | a network a side (`--ladder-side-nets`), as the base |
| step size | the control's 3e-4, no warm-up; per-update KL 2.3 times the control's | a warm-up (`--lr-warmup-steps`) and a peak rate chosen so the per-update KL matches the base's at the same steps |
| recipe | the E8 one (16k batch, entropy 0.01) | the base's, R219, unchanged otherwise |
| heads | per-country and per-card | per-country only (`--ladder-head-entities country --ladder-head-center`); the play-mode and branch heads read the active card's token |
| arithmetic | 32-bit | 16-bit in the token blocks where the card gains from it |

## The network, exactly

* **Tokens (203):** 1 global (a linear read of the 100 globals), 8 registers (learned vectors, the same for
  every position), 84 countries and 110 cards (each a linear read of its own slots plus a learned identity). The
  observation is the width run's: A48's bits with `coup_loss_slot`, on the gated engine.
* **Blocks:** pre-RMSNorm; full self-attention over all 203; an MLP of twice the width with its own weights for
  the global and register tokens, for the countries and for the cards. After the last block one RMSNorm.
* **Two sizes, chosen by the benchmark:**

| | blocks | width | heads | parameters a side | arithmetic a row, against J5 |
|:---|---:|---:|---:|---:|---:|
| S | 3 | 128 | 4 | about 1.7M | 1.0 |
| M | 4 | 192 | 6 | about 4.5M | about 3.1 |

  S is J5's own size, so a difference from J5 is the changes above and not capacity; M is taken only if it
  runs at 20k steps a second or more on the rented card.
* **Read-out:** the global token and the 8 registers, concatenated (9 times the width), through the present
  fusion layer to the 480-wide trunk and the present heads. The per-country head reads its own token, its raw
  slots and the trunk's context, as now.
* **Left out of the first run:** the turn's record. It enters as a second step, as read-only memory tokens --
  each entry embedded with its position in the turn, given to every block as keys and values and never updated
  (the layout the module already has for cards) -- so that the first run answers one question.

**To build (CPU):** the register tokens and the read-out behind a flag; the token path with a network a side
(a test that the pair runs and exports); the optimiser leaving identities and gains out of weight decay; a
check that `--mup`, which knows nothing of token width, leaves the token path at the plain rate.

## A day on our own card before any rental

After the width run ends, or in a pause of it; the card alone.

| | what | time | passes if |
|:---|:---|:---|:---|
| 1 | speed in the real trainer, S and M, 32-bit and 16-bit, compiled, at batches of 32,768 and 65,536 | 30 min | it runs; the figures set the rental's budget (an H100 is expected at 2 to 2.5 times a 4090 on this work) |
| 2 | the step size: 30M steps at three peak rates (3e-4, 1.5e-4, 7.5e-5), each with a 10M warm-up | about 4 h at S | the rate whose per-update KL and clip fraction match the base's over the same steps (0.0022 and 0.11) is taken |
| 3 | the fast start: that rate from scratch to 400M, read at 200M and 400M against the base's own snapshots at those steps (they exist every 10M) and against J1's best | about 17 h at S | at 200M it is clearly ahead of the base at 200M, as J5 was of its control |

Step 3 cannot show the stall, which came after 1,200M; it shows that the cleaned form still has J5's early
lead and that nothing is broken, for a day and no money.

## The rented run

One H100, alone. A half-day benchmark first (S and M at large batches; the current network for comparison),
then the run from scratch to 3,200M, read at 800M, 1,600M, 2,400M and 3,200M against the base and the width
run at the same steps and against J1's best, B6's soup and R185's 20,000M network.

* **Stop at 3,200M** if it repeats J5 -- ahead early, level with or behind the base by 3,200M.
* **Go on to 20,000M** only if at 3,200M it is ahead of the width run at 3,200M and has gained between 1,600M
  and 3,200M about what the base did.
* **Cost** at $1.7 to $2.9 an hour: the benchmark $20 to $70; to 3,200M at 20k to 40k steps a second, 22 to 44
  hours, $40 to $130; to 20,000M, 140 to 280 hours, $240 to $810.

## The code is built; what it corrected in this plan (2026-12-21)

Built by the running session on the CPU, on a branch, not merged: register tokens, the choice of read-out, the
token path with a network a side (one fault fixed: chunked token passes inside the side-split compiled update),
identities, registers and norm gains out of weight decay behind a flag, the smoke driver written and not run.
Every default reproduces the earlier function; J5's own checkpoints no longer exist, so that is pinned against
the code before the change. The code contradicts this plan in five places:

* **J5 had no per-card head** (its recorded flags name the country head only). That row of the table above is
  wrong: nothing changes there.
* **J5's token blocks already ran in 16-bit on the GPU.** 16-bit is not a new gain, so the rented card's
  expected speed is its 2 to 2.5 times over our card and no more: about 13k to 16k steps a second at size S
  against J5's 6.5k, not the 20k to 40k assumed. At 15k the read at 3,200M takes about 59 hours ($100 to $170)
  and 20,000M about 15 days ($630 to $1,070).
* **Sizes:** S is 1.99M parameters a side (the wider read-out) and M 3.89M; an update of M costs about 2.5
  times one of S.
* **A 32,768-row minibatch needs the token pass chunked**, recomputation the estimates did not include; GPU
  memory is not measured.
* **Two of the four handicaps remain:** the read-out and the single network. The step size and the recipe are
  the other real differences.

**The cost at play time**, measured: rows a second at batch 128, one thread in the browser's runtime -- the
present network 4,337, size S 73, size M 28. A decision of about 1,800 rows takes the network 0.4 s today, about
25 s at S (about 12 s if the page ran each row through its own side's network only) and 65 s at M. Natively on
four threads: 26,133 against 495 and 209.

## What it does not show

That attention wins here: under noisy policy-gradient targets it is a hypothesis, and the earlier stall may not
have been the handicaps. A network 5 to 16 times slower a row also slows the search at play time, in the
browser above all, and has to be that much stronger raw to be worth deploying. One seed.
