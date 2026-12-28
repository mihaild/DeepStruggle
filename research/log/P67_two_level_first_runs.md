# P67: the two-level network's first runs on our own card (2026-12-22)

**Conclusion so far.** From scratch the two-level network (size S, the run `E9-A54-R228-S45`) is still ahead of the wide
network at equal steps at 3,200M, **but its lead has nearly gone, because it stood still from 2,400M to 3,200M while the wide network
improved**: head to head 61.0% at 2,400M and 52.9 ± 0.65% at 3,200M (400M averages for both). Against J1's best and B6's soup it moved
-0.9 and +0.3 points (each change ± about 1.3), the wide network +4.5 and +3.3. A step costs it about 5 times as much. One read
does not separate a plateau from a pause; the 4,800M read does more. The run continues, watched for degradation.

Plan: [`../plans/P67_two_level_network.md`](../plans/P67_two_level_network.md). Run by the running session on
the freed GPU after the width run was stopped at about 32,930M; read here from its logs
(`/home/claude/.claude/jobs/a922c15d/tmp/p67/`, legs 1 and 2 under `/workspace/data/scratch/p66/smoke/`, assembled at
800M into the run directory `E9-A54-R228-S45_20261222_143203`). The network:
the token transformer (3 blocks of width 128, 8 registers) once at each card choice, its output kept for the
play with the three inputs that say how old it is; the wide network (A53) deciding every step.

## Speed (the real trainer, minibatch 32,768)

| | steps a second | an update | GPU memory at its peak |
|:---|---:|---:|---:|
| the wide network (the width run) | about 99,000 | | |
| size S, 16-bit token blocks | 17,500 to 17,700 | 6.0 s | 12 to 15 GB |
| size S, 32-bit | 9,400 | 12.2 s | 13.8 GB |
| size M, 16-bit | 10,700 to 11,100 | 10.3 s | 13 to 17 GB |
| size M, 32-bit | 5,100 | 23.4 s | 14.1 GB |

A minibatch of 65,536 changes nothing. In the long run size S holds 18.1k to 18.4k; an iteration is about 1.5 s
of rollout and 6.8 s of update, so the update is four fifths of the time. The estimate before measuring was 18k
to 30k.

**`--level1-skip-unread` (on in the run since 840M, owner, 2026-12-23).** Nothing reads the 110 cards' outputs of level
1's last block, so that block now computes only the 93 tokens that are read. In the run: 18,390 to 19,700 steps a second
(+7%), an update 5.78 to 5.29 s, the rollout unchanged at 1.33 s; training stood still for under two minutes. Checked on
the GPU at the resume, one iteration from the same state and seed:

* The update on the same rollout: the first gradient differs from the one without the flag by 0.4% in level 1 and 0.04%
  in level 2. That is the 16-bit arithmetic of the token blocks: both forms stand equally far from the 32-bit gradient
  (1.50% in level 1, 0.75% in level 2). After the 16 steps the two weight changes differ by 6.4 / 5.2%, and two runs
  without the flag by 6.0 / 4.8%, the GPU's own spread.
* The rollout: the moves are not all equal. In 4 of 1,024 games a move sampled on a near tie came out differently, and
  those games went on differently (138 of 131,072 moves); without the flag a repeat gives every move again. Where the
  positions are the same the log probabilities differ by 7e-5 on average. In 32-bit on the CPU every move is equal and
  the gradient within 7e-7.

## The step size (30M steps an arm; level 2 at the base's rate, level 1 at a multiple of it after a 10M warm-up)

| level 1's rate | per-update KL, 20 to 30M | clip fraction | against the wide network at 30M |
|:---|---:|---:|---:|
| the wide network itself | 0.0023 | 0.121 | |
| x 1 | 0.0029 | 0.147 | 43.2% ± 1.0 |
| x 0.5 | 0.0027 | 0.136 | 47.9% ± 1.0 |
| x 0.25 | 0.0027 | 0.131 | 49.9% ± 1.0 |

A quarter of the rate was taken.

## From scratch, level 1 at a quarter rate

Greedy, keyed chance, against the wide network's and the base's own snapshots at the same step.

| step | against the wide network | against the base | J1's best: two-level / wide | B6's soup: two-level / wide | after the same hours, against the wide network |
|:---|---:|---:|---:|---:|---:|
| 200M | 67.2% ± 0.95 | 65.2% ± 0.96 | 12.1% / 9.3% | 8.2% / 5.3% | 26.4% ± 0.89 (the wide network then at 1,110M) |
| 400M | 57.4% ± 0.94 | 58.2% ± 0.93 | 17.5% / 15.8% | 12.7% / 10.2% | 26.1% ± 0.85 (at 2,210M) |
| 800M | 62.5% ± 0.9 | 61.4% ± 0.9 | 31.0% / 22.4% | 25.1% / 18.2% | 36.6% ± 0.94 (at 4,210M) |
| 1,200M (80M averages) | 63.2% | 62.1% | 42.8% / 31.6% | 36.7% / 26.1% | not played |
| 1,600M (80M averages) | 60.1% | 61.0% | 46.6% / 38.0% | 40.4% / 31.3% | not played |
| 2,400M (80M averages) | 55.6% ± 0.94 | 59.9% ± 0.91 | 50.5% / 42.8% | 45.0% / 37.4% | not played |

* Its training numbers sit on the wide network's: per-update KL 0.0020 to 0.0023 against 0.0018 to 0.0021, clip
  fraction 0.10 to 0.11, explained variance 0.80 to 0.81 against 0.81 to 0.82.
* Read against J1, the two-level network at 200M stands about where the wide one does at 290M, and at 400M
  about where the wide one does at 470M: an advantage in steps of roughly 1.45 falling to 1.2, at 5.4 times the
  cost of a step.
* With 80M weight averages in place of single snapshots, at 800M: 61.5% against the wide network (US 62.0, USSR 61.1),
  61.6% against the base, 35.2% / 25.0% against J1's best and 28.5% / 21.3% against B6's soup. The wide network's own
  reads reach those two scores at about 1,420M and 1,380M: an advantage in steps of roughly 1.75, up from 1.2 at 400M.
* At 1,200M (80M averages, asked for by the owner beside the planned reads), US / USSR: 64.5 / 61.8 against the wide
  network, 62.6 / 61.6 against the base, 40.4 / 45.2 against J1's best, 36.9 / 36.5 against B6's soup. Since 800M it
  gained 7.6 and 8.1 points against the last two, the wide network 6.5 and 4.8. The wide network reaches its scores at
  about 2,420M and 2,340M (interpolated between reads at 1,600M and 3,200M): roughly twice the steps.
* At 1,600M (80M averages), US / USSR: 59.1 / 61.1 against the wide network, 61.0 / 61.1 against the base, 45.4 / 47.9
  against J1's best, 40.8 / 40.0 against B6's soup. Since 1,200M it gained 3.8 and 3.7 points against the last two, the wide
  network 6.4 and 5.2: it still improves, but its lead narrowed (11.2 to 8.6 and 10.6 to 9.1 points; 63.2 to 60.1% head to
  head). Each score is +-1 point or so, so one read does not settle whether the lead is shrinking. The wide network reaches
  its scores at about 3,080M and 2,860M (interpolated).
* At 2,400M (80M averages), US / USSR: 51.4 / 59.8 against the wide network, 59.5 / 60.2 against the base, 49.7 / 51.4
  against J1's best, 45.7 / 44.4 against B6's soup. Since 1,600M it gained 3.9 and 4.6 points against the last two, the
  wide network 4.7 and 6.1. **The head-to-head fall from 1,600M is 4.5 points, over three standard errors (1.3).** The
  wide network against itself scores 47.8 / 52.2 there, so the lead is 3.6 points as US and 7.6 as USSR. Against the
  base the lead holds (62.1, 61.0, 59.9). The wide network reaches its scores at about 4,120M and 4,110M (interpolated
  between reads at 3,200M and 6,400M).
* Health at 2,400M (US / USSR; wide in brackets), no alerts: trunk rank 118 / 115 (129 / 123), level-1 rank 55 / 31,
  dormant level-2 units 26 / 25 (14 / 13), top move changed without level 1 in 34 / 36% of positions (36 / 38% at
  2,000M), explained variance 0.848 (0.854), training entropy 0.928 (0.982).
* The weights, 820M to 2,400M (US; the USSR's are alike; method in
  [`E9_weight_norms_and_effective_step.md`](E9_weight_norms_and_effective_step.md)). The transformer is not slowing: its
  attention matrices turn 2.0 to 2.3 degrees per 10M steps and its MLPs 2.4 to 2.5, with norms up 11% and 24%. The parts
  that slow are its token identities and registers (4.8 to 3.1 degrees), the read-ins into the plain network (7.8 to 4.5,
  their norm doubling from 26 to 51), and the plain network itself (input projections 5.5 to 3.1, fusion 6.8 to 4.0), which
  matches the wide run's at the same steps (3.2 and 4.2 at 2,400M). So the weights give no sign that explains the
  shrinking lead. Taken again at each read.
* Health at 1,600M (US / USSR; wide in brackets), no alerts: trunk rank 108 / 108 (120 / 117), level-1 rank 49 / 29,
  dormant level-2 units 16 / 37 (8 / 13), top move changed without level 1 in 33 / 37% of positions, explained variance
  0.847 (0.851), training entropy 0.962 (1.001).
* Health at 1,200M (US / USSR; wide in brackets): trunk rank 102 / 103 (111 / 104), level-1 rank 43 / 25, dormant level-2
  units 18 / 35 (9 / 11), top move changed without level 1 in 30 / 34% of positions, explained variance 0.839 (0.839),
  training entropy 0.978 (1.018).
* Health at 800M (US / USSR), the wide network's in brackets: trunk rank 93 / 95 (96 / 103), level-1 rank 38 / 23,
  dormant level-2 units 10 / 28 of 2,944 (8 / 9), dormant level-1 units 0 / 1 of 2,304; the top move changes without
  level 1 in 27 / 32% of positions. Per-update KL 0.0017 / 0.0018 (0.0015 / 0.0016), clip fraction 0.083 (0.074),
  entropy 1.045 (1.045), explained variance 0.839 (0.832).
* The earlier transformer (J5) also led early and then stood still from 1,200M; the reads at 1,600M, 2,400M and 3,200M
  are where this one is told from it.

**What it does not show.** Anything past 2,400M; one seed; one size and one rate for level 1.

## What it opens with, and what level 1 attends to (2026-12-24, the 1,520-1,600M SWA)

Openings: 512 setups a network, greedy. Attention: 2,500 card-choice positions a side (`health_positions.npz`). The knock-outs
give the KL of the policy from the intact network's and how often its top move changes; an attention weight alone does not
show use. The US and USSR networks are separate, so their head numbers do not correspond.

**Openings are the wide and base networks' own.** USSR: Poland 3 / Yugoslavia 3 in 63%, Poland 6 in 18%. US: France 3 / West
Germany 3 / Italy 2 / Iran 1 in 37%, France 3 / Italy 3 / West Germany 2 / Iran 1 in 25%. The hand moves them: with Europe
Scoring the USSR played Poland 3 / Yugoslavia 3 in 111 of 111.

**Two links carry most of what attention does**, one main head each on each side:

| knocked out | US: KL, top move changed | USSR: KL, top move changed |
|:---|---:|---:|
| all of level 1's output | 0.482, 34.5% | 0.551, 38.9% |
| countries reading their own region's scoring card | 0.176, 19.1% | 0.156, 17.1% |
| countries reading other regions' scoring cards | 0.004, 3.0% | 0.008, 3.6% |
| global and registers reading battlegrounds | 0.432, 32.7% | 0.399, 31.7% |
| global and registers reading non-battlegrounds | 0.027, 5.6% | 0.020, 5.1% |
| countries reading their neighbours | 0.014, 3.9% | 0.005, 2.8% |
| anything reading the registers | at most 0.002 | at most 0.005 |
| the scoring head alone (US L2H2, USSR L1H3), mean-ablated | 0.171, 20.4% | 0.129, 16.4% |
| the summary head alone (L3H3), mean-ablated | 0.203, 24.0% | 0.222, 22.9% |
| any other single head, mean-ablated | at most 0.030 | at most 0.031 |

- *Scoring head.* Each country puts 35-86% of the head's attention on its own region's scoring card. For Mid War regions the
  card draws less before it enters the game (US 22-26% against 53-74% in the deck; USSR Africa is an exception).
- *Summary head.* 82% / 86% of the global token's attention in it is on battlegrounds. Against each battleground's own average:
  uncontrolled with influence in it 3.0 / 3.3, the opponent's by the bare margin 1.1 (stability 1: 3.6), the opponent's with 2+ to
  spare 0.2, mine 0.1-0.2.
- *Not found:* links between an event and the country it names (AUC about 0.3-0.65), or between related cards (lift about 1.0).
  The same network untrained shows none of these patterns (lifts about 1, attention near uniform).

## Paused at 2,780M (2026-12-24, 23:51 UTC)

On the owner's word, to give the card to P68's calibration ([`P68_rescaled_plateau_calibration.md`](P68_rescaled_plateau_calibration.md)).
Stopped right after a save: `resume_state.pt` and the last metrics row are both at 2,780,037,120 steps, so no steps were lost. The last
strength read is 2,400M; the 3,200M read is due 420M steps after a restart. After the calibration the owner chooses between resuming
this run from that state and adding level 1 to a rescaled wide network in place.

**Resumed 2026-12-28, 10:07 UTC**, from the 2,780,037,120-step state, in place, after the wide seed soup was measured and registered (owner,
2026-12-27: "Then resume transformer"; [`E9_wide_seed_soup.md`](E9_wide_seed_soup.md)). Same flags as the leg before it; only the description
changed. Reads at 3,200M, 4,800M, 6,400M, then every 2,400M, on 400M averages for both networks, with the health watch and the weights by side
at each. It stops only if it is under 47% against the wide run at the same step at two reads running, or on a training fault.

### The 3,200M read (2026-12-28)

400M averages for both networks, greedy, keyed chance; 2,000 deals a side against the wide network, 1,000 the others. The 2,400M read is
replayed on the same averages, so the two are comparable (the table above has it on 80M averages: 55.6%).

| step | against the wide network | against the base | J1's best: two-level / wide | B6's soup: two-level / wide | R185: two-level / wide |
|:---|---:|---:|---:|---:|---:|
| 2,400M | 61.0% ± 0.65 (US 59.5, USSR 62.6) | 61.1% ± 0.88 | 54.3% / 46.1% | 45.5% / 39.9% | not played |
| **3,200M** | **52.9% ± 0.65** (US 53.4, USSR 52.4) | 55.8% ± 0.93 | 53.4% / 50.6% | 45.8% / 43.1% | 35.3% / 34.1% |

* Matches against the fixed opponents are ± about 0.95 each.
* **Training health: no alert, one number to watch.** The US network's trunk rank is 113 against the wide network's 142 (118 against 129 at
  2,400M): it has not grown since 2,400M, the wide one's has, and the alert is at three quarters (106). USSR 120 against 128. Entropy, KL,
  dormant units and explained variance are steady; level 1 is still used (without it the top move changes on 33 to 37% of rows).
* The weights turn per 10M steps as the wide network's do (level-2 input projection 2.7 against 2.8 degrees, US).
* The stretch from 2,780M is after the pause. The training numbers are the same on both sides of it, so nothing points at the resume.
* The stop rule (under 47% against the wide network at two reads running) is not touched.

## Checks on the 3,200M ranking (owner, 2026-12-28)

**Does it hold when both sides sample? Yes.** The two-level network against the wide one, both 400M averages at 3,200M, both sides at the
same temperature, 2,000 deals a side, keyed chance:

| both sides play | two-level's score | as US | as USSR |
|:---|---:|---:|---:|
| greedy (the read above) | 52.9% ± 0.65 | 53.4 | 52.4 |
| temperature 0.5 | 54.1% ± 0.67 | 55.2 | 52.9 |
| temperature 1 | 55.9% ± 0.67 | 54.2 | 57.6 |

At temperature 1 the two-level network loses more games to its own DEFCON decisions (227 against the wide network's 129) and leads all the same.

**Is one rating number enough? On the leaderboard's records, to about 1-2 points of score.** No new games: every recorded pairing against
what the fitted ratings predict.

| epoch | players | pairings | typical miss (rms) | largest | A beats B beats C beats A |
|:---|---:|---:|---:|---:|---:|
| E9 | 10 | 15 | 1.5 points | 3.4 | 0 of 6 triples |
| E8 | 13 | 23 | 1.2 | | 0 of 13 |
| E7 | 31 | 165 | 1.7 | 5.7 | 0 of 432 |

The misses are larger than the matches' own errors (chi-squared 34 on 6 degrees of freedom in E9, 490 on 135 in E7), so the ratings order the
players but do not give a pairing exactly. The largest are a searched player against its own greedy network, where the search does better
than the ratings say (by 1.4 points on average in E9, 3.3 in E7). A difference under about 2 points needs a direct match. The two-level
network is not on the board, so this says nothing about it. Errors here are over games, not paired over deals.

**Was the drop from 61.0% to 52.9% partly a wrong input in the matches? No.** The first of the three age inputs says whether the opponent has
moved since the pass. The trainer's afterstate capture makes the runner apply forced steps and dice itself, and those are not counted; the
matches counted them. So every match of this network before 2026-12-28 (all figures above, the temperature table included) set the input
in positions where training does not: 3.3% of greedy decisions, changing the greedy move about 0.23 times a game. Matches now count as
training did (owner, 2026-12-28; branch `two-level-seat`, a856829): the run's `metadata.json` names its count (`level1_age_count`, here
`decisions`; the old matches' is `applied_steps`), and a match refuses a two-level network without that record. Replayed on the same
averages and deals, US / USSR in brackets:

| match | as first played | as trained | change, paired over deals |
|:---|---:|---:|---:|
| the wide network, 2,400M | 61.0% (59.5 / 62.6) | 61.1% (59.8 / 62.4) | +0.06 ± 0.17 |
| the wide network, 3,200M | 52.9% (53.4 / 52.4) | 52.8% (53.3 / 52.3) | -0.08 ± 0.18 |
| the same at temperature 1 | 55.9% (54.2 / 57.6) | 55.9% (54.0 / 57.8) | +0.05 ± 0.96 |
| J1's best, 2,400M | 54.3% (55.0 / 53.6) | 54.4% (55.0 / 53.8) | +0.03 ± 0.18 |
| J1's best, 3,200M | 53.4% (55.1 / 51.8) | 53.2% (54.9 / 51.5) | -0.22 ± 0.20 |
| B6's soup, 2,400M | 45.5% (44.9 / 46.1) | 45.7% (45.4 / 46.1) | +0.20 ± 0.26 |
| B6's soup, 3,200M | 45.8% (47.5 / 44.1) | 46.4% (48.2 / 44.5) | +0.55 ± 0.26 |

The earlier figures stand. 2,000 deals a side against the wide network, 1,000 the others. The sampled match draws other moves once one
differs, hence its wider error. The matches against the base and R185, the reads before 2,400M and temperature 0.5 were not replayed. Every read from
4,800M on uses the corrected count.

**How exploitable is each? Built, waiting for 4,800M.** The trainer can now seat a frozen two-level network as the opponent (a856829). At 4,800M the
run is paused, its read is played, then a plain wide network trains 400M steps against each network's 4,400-4,800M average in turn.

## Level 1 attached to a trained plain network (built 2026-12-26, nothing launched)

`--resume-attach-level1` (branch `attach-level1`, da54507) puts a fresh level 1 in front of a plain run's resume state. On the wide run's
32,800M state, 2,000 positions of the K1 bank in float64: the network and `pi_ref` give the plain ones' outputs bit for bit.
(The bank was played on an earlier engine; the identity needs only real rows.) Every saved Adam moment stays with its
parameter. Level 1's start fresh, in an optimiser group of its own with `--level1-lr-mult`, and `--level1-warmup-steps`
counts from the branch point. Whether it is used is the owner's decision after P68's arm R.
