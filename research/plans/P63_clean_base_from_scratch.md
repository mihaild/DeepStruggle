# P63: a clean base from scratch (owner, 2026-12-03)

**What this is.** One run from step 0 on the recipe the last two weeks settled, with every schedule written down
before it starts, to replace a main line whose settings were changed five times on the way. It is the new base
point: later changes are measured against it, and it carries the one observation fix that can only go in from
scratch.

## Why

R185 is S2's recipe to 1,600M, the afterstate advantage from there, a rate cut at 10,420M, three observation
bits and the per-side update at 12,700M and a smaller zero-avoiding term at 13,540M: each change was justified
when made, and none was scheduled. P60 to P62 then read every recipe change proposed against it
([`../log/P60_recipe_branches.md`](../log/P60_recipe_branches.md),
[`../log/P61_batch_and_lambda.md`](../log/P61_batch_and_lambda.md),
[`../log/P62_attention_student.md`](../log/P62_attention_student.md)): one moves anything -- twice the data per
update, while the line climbs -- and the level at 20 billion steps moves with none of them. So the recipe is
settled enough to run clean, and a clean run is what a from-scratch change (a network form, an observation
block) can later be compared with at matched steps.

## The recipe

R185's flags as `tools/scripts/launch_flags.py` reads them from its run, from step 0, with these differences
and nothing else:

| | value | why |
|:---|:---|:---|
| observation | A40's bits plus `own_known` | the owner's fix: a side is shown which of its own cards the opponent knows; from scratch only |
| data per update | `--num-envs 1024 --batch-size 32768 --ref-update-freq 400000` | E5: 52-53% against T1 on the same games through 5,600M; four times is not better |
| entropy bonus | `--entropy-coef 0` | level late (R200), a sharper sampled policy; the bonus opposes the PPO gradient |
| zero-avoiding term | `--zero-avoid-coef 0.01` throughout | the value with entropy off that has run from scratch (J1'); late, 0, 0.003 and 0.01 are level |
| learning rate | 3e-4 to 4,800M, then a cosine to 1e-4 at 9,600M, 1e-4 after (`--lr-schedule cosine --lr-schedule-start 4800000000 --lr-schedule-span 4800000000 --lr-min 1e-4`) | below |
| everything else | R185's: per-side networks and the side-independent update, per-player GAE λ 0.96 with the afterstate advantage, squared error on the win head, 128-step rollouts, `--compile-update max-autotune`, pure self-play | each was read and left where it is |

Not in: `last_play` (the owner, 2026-12-03: memory is a separate, large research subject, not part of the base;
from scratch it read +1.1 ± 0.8); a per-card
head or attention (P62: no transfer); λ, the window, the advantage filter, the win head's cross-entropy, the
slow reference, the value-loss row weights (all level). Seed 45, as the line.

**The learning rate, scheduled instead of cut.** The line's one cut (3e-4 to 1e-4 at 10,420M) was made when its
curve had been nearly flat for 2,400M (47.5% to 49.4% against B6's soup from 8,000M) and gave 4 to 5 points in
400M; at 20,000M a further cut in noise (twice the data, L5) gave nothing, so 1e-4 is not too high there; and
between 2,400M and 4,000M twice the data helped while four times, or the rate doubled with it, did not, so with
this run's batch 3e-4 is about right early. The schedule joins those three points smoothly and starts before the
old line stalled. It is fixed before launch; the run is not retuned by hand. Confirmed by the owner (2026-12-03);
the run is `E9-A48-R219-S45`.

## Reads

At 800M, 1,600M, 2,400M, 4,000M, 5,600M, 8,000M and then every 2,400M (SWA of the last 80M, greedy, 2,000 deals a
side), each beside the old line at the same step (S2 to 1,600M, T1 to 10,400M, R180 / R181 / R185 after): head
to head against the old line's SWA of the same window, and both against B6's soup and J1's best. Training means
beside the old line's. The noise measurement of P61 (split cosine of rollout gradients, CPU) at 2,400M, 4,800M,
9,600M and 19,200M from the saved states, as the record a later schedule can be chosen from.

**Bars.**

* On course: level with or ahead of the old line at every read from 2,400M (E5's margin, 2 to 3 points, is the
  expectation through 5,600M).
* A problem: more than 3 points behind the old line at two consecutive reads after 2,400M, or either seat's
  network stalling (its self-play win rate under 40% for 800M). Then stop and diagnose before spending more.
* The base point: its level at 20,000M against R185's (53% or over = the clean recipe is better; 48-52 = as
  good, and cleaner).

## After it starts

* With `own_known` in, the headline under search where a card is known (the Defectors case of
  [`../log/E9_headline_defectors.md`](../log/E9_headline_defectors.md)) is read on the new network at 4,000M.
* Past 20,000M the run continues on the same schedule toward the next doubling; the owner's target of 75%
  against J1's best is expected near 40,000M at the old line's rate.

## For the next from-scratch run (owner, 2026-12-09)

It takes the corrected "a coup here loses the game" slot (the feature bit decided 2026-12-09: board slot 7 marks
every coup by the mover that would end the game -- under an unpayable Cuban Missile Crisis every country it can
coup, otherwise a battleground at DEFCON 2 unless Nuclear Subs spares a US coup), for consistency; this base and
everything branched from it read the slot as it was
([`../log/P64_europe_and_late_war.md`](../log/P64_europe_and_late_war.md)).

## Cost

About 100k steps a second alone: 20,000M in about 2.3 days of the GPU, reads on CPU.

## Continued to 40,000M (owner, 2026-12-11)

The base is running on in place from 22,430M toward 40,000M (since 2026-12-11 01:05 UTC; alone, 102.8k steps a
second -- 0.68 s of rollout and 0.58 s of update for each 131,072 steps), read at 24,000M and then every 2,400M
against its own 22,320-22,400M SWA, J1's best, B6's soup and K1.

## A projection to 2100 on Playdek's scale (owner's question, 2026-12-11)

An estimate, not a measurement. Ames (R185 at 20,000M under the root, level with this base at that step) is
fitted at 1923 ± 28 on the site; 2100 is 177 points more. Two numbers carry it, both wide:

* **points on the site for a point of our own Elo:** about 1.2 to 1.5 from the two pairs there are (Ames over
  B6's soup under the root, 104 ± 43 on the site for 84 of ours; over J1, 221 ± 69 for about 145), taken as 1.3,
  with 1.0 as the cautious case;
* **our Elo for a doubling of steps:** 68 on this base (50 to 90 over the lines measured), assumed to go on --
  it has been followed to 22,400M only.

| case | site points per Elo | Elo a doubling | steps in all | beyond the base's 22,400M | at 97k steps a second, alone and awake |
|:---|---:|---:|---:|---:|---:|
| hopeful | 1.5 | 90 | 50,000M | 27,000M | 3.2 days |
| central | 1.3 | 68 | 80,000M | 58,000M | 6.9 days |
| cautious | 1.0 | 68 | 121,000M | 99,000M | 11.8 days |
| poor | 1.0 | 50 | 233,000M | 210,000M | 25 days |

**Overtaken (2026-12-12):** the doubling from 14,000M to 28,000M measured 35 Elo, not 68
([`../log/P63_clean_base.md`](../log/P63_clean_base.md)); at that rate, or a falling one, every case in the table
is far too hopeful -- the central case alone would need about four more doublings.

On a rented H100 the run would not be much faster as it stands: one trainer holds the 4090 at 96% utilisation
and half its power, the network being small and the time going to many short calls and to the engine on the CPU
(0.73 s of rollout and 0.61 s of update for each 131,072 steps), so the hours are about the same -- 165 for the
central case -- and the cost is the hourly price: listed on-demand rates on 2026-12-11 run from about $1.7
(marketplaces) through $2.9 to $3.8 (specialist clouds) to $7 to $12 (the large clouds), so roughly $280 to
$630 for the central case at the first two, $1,150 to $2,000 at the last, and three and a half times that for
the poor case. What it leaves out: whether people rated 2000 and over use the Europe hole the specialists
found, and what a larger search budget adds at play time without any training.

## Width from scratch (owner's go, 2026-12-16)

**The one clean test of capacity: the base's recipe from scratch at twice the width.** Grouped projections 256
to 512 and the fusion trunk 480 to 960 (2.97M to 6.70M parameters; about 12 to 14% slower), seed 45, R219's
recipe and learning-rate schedule unchanged, alone on the GPU.

* **Why now.** The line stands on a plateau that late recipe changes, a lower learning rate, one play of memory
  and width grown in place all failed to move ([`../log/P63_clean_base.md`](../log/P63_clean_base.md)); the
  overlap was rejected; the turn record's readers cost more than half the training speed
  ([`P65_turn_history.md`](P65_turn_history.md)). Width trained from the start has never been run on this
  recipe: the in-place probe began from copies at half the step, and the earlier wide runs were on an old one.
* **What differs from the base besides width** (owner: "all recent changes are included as needed"): the merged
  engine (three short cuts deleted), the early-stop global gated to the decider, and `coup_loss_slot`. Raw play
  reads the decider's view, which the gate leaves alone; the slot's change is expected to be small against an
  effect worth having.
* **Reads:** its 80M SWA against the base's at the same step at 800M, 1,600M, 3,200M, 6,400M and every 2,400M
  after, with J1's best and B6's soup for both.
* **Rule:** stopped if clearly behind at 6,400M or 7,200M (under 45%); otherwise run to the base's length. The
  question is the doubling from 14,400M to 28,800M, where the base gained 35 Elo after about 75 a doubling.
* **Not in it:** the overlap, any memory or record reader, the fall to 3e-5 (to be applied at its plateau, as
  R226 did, so that reads at equal steps stay like for like).

**Its end (owner, 2026-12-21):** if the read at 30,400M shows no improvement on the last two, the width run is
stopped there and the GPU goes to the two-level network's tests ([`P67_two_level_network.md`](P67_two_level_network.md)).
Taken as: stop unless the mean of its three scores against the fixed opponents reaches 66.4% (65.5% and 65.4% at
25,600M and 28,000M) or the head-to-head against the base 56.3% (55.0% at both).

## What it does not show

One seed. A run that differs from R185 in five ways at once says whether the clean recipe is at least as good,
not which difference did what; each was read alone in P60 and P61.
