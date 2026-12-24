# The afterstate critic inside the advantage: what one rollout says (2026-11-21)

**Conclusion.**

* **What a side does not control is 90% of the variance of a step that has an afterstate:** its own move changes
  the critic's value by 0.042 (SD), its dice by 0.040, the opponent's turn by 0.097.
* **Only 30% of decisions have an afterstate;** the rest lead straight to the side's own next decision, a step of
  0.034.
* **A separate decay at the afterstate is mostly a much shorter reach:** at lambda 0.96, `lambda_opp` 0.8 / 0.5 /
  0 takes the advantage's SD from 0.231 to 0.130 / 0.078 / 0.052, as the plain chain does at lambda 0.88 / 0.69 /
  below 0.6.
* **It is a little better than a shorter lambda:** at equal return error its spread is 6% lower at
  `lambda_opp` 0.8, 11% at 0.65, 15% at 0.5 -- the first estimator measured here that leaves the common
  frontier of [`P50_lambda_clock_and_own_view.md`](P50_lambda_clock_and_own_view.md).
* **The afterstate critic is as calibrated as the critic at decisions** (result against value, RMSE 0.849
  against 0.851), and its own error is a small part of what a move changes: cov(d1, d2) is -0.00024 against
  var(d1) 0.00172.
* **Between the moves the policy considers, the afterstate critic separates little:** 0.013 (SD, weighted by the
  policy) over 18 legal moves, against 0.029 by which the moves' mean differs from the decision's own value. Its
  best move is the policy's top move in 52% of decisions and holds 0.42 of the policy's probability.

**Question** (owner, 2026-11-21, through the running session). Split each side's own step at the afterstate and
give what follows it its own decay: is it sound, and is it worth an arm. Plan:
[`../plans/P56_afterstate_advantage.md`](../plans/P56_afterstate_advantage.md).

**Instrument.** Self-play of `E8.1-A8-R169-S45` (SWA 1,120-1,200M: B6's recipe with the afterstate and pre-deal
critics trained from scratch), sampled at temperature 1, 300 games, 127,853 decisions, CPU, the running
worktree's engine build. A session probe (not in the repository);
`data/reports/p56_afterstate_adv_r169_1200M.json` (untracked). The afterstate is the first moment
`ai.training.afterstate_critic.walk_afterstates` returns after the action taken (right after the action, before
any die), read from the mover's view with the same network; "after its dice" is the walk's last moment. Each
side's own chain, gamma 1:

```
d1 = V_after - V(s)                 d2 = V(the side's next decision) - V_after      (the result where the game ends)
A  = d1 + lambda_opp * (d2 + lambda * A_next)          no afterstate:  A = step + lambda * A_next
```

`lambda_opp` 1 is per-player GAE.

## 1. The parts of a step

| | SD |
|:---|---:|
| d1, the move's own effect (decisions with an afterstate, 30.0%) | 0.0415 |
| the side's dice (0.0636 where a die is rolled; a die follows 11.7% of decisions) | 0.0398 |
| the opponent's turn, to the side's next decision | 0.0967 |
| d2, the two together | 0.1042 |
| the whole step, d1 + d2 | 0.1100 |
| a step with no afterstate (70.0%) | 0.0344 |

cov(d1, d2) -0.000241 (correlation -0.056); var(d1) 0.001721. An error of the afterstate critic that the
decision's value does not share enters d1 and d2 with opposite signs, so minus the covariance estimates its
variance: about a seventh of var(d1).

| decision type | decisions | with an afterstate | SD d1 | SD d2 | corr(d1, d2) | result - V_after, mean |
|:---|---:|---:|---:|---:|---:|---:|
| card | 35,128 | 18.7% | 0.0498 | 0.1028 | -0.033 | -0.021 ± 0.011 |
| play mode | 26,306 | 20.1% | 0.0420 | 0.1011 | -0.088 | -0.003 ± 0.012 |
| point | 62,289 | 42.2% | 0.0390 | 0.1052 | -0.057 | -0.003 ± 0.005 |

Result against value, RMSE, at the afterstate / at the decision: US 0.849 / 0.851, USSR 0.847 / 0.847; turns 1-3
0.932 / 0.932, 4-7 0.822 / 0.822, 8-10 0.740 / 0.744; a die follows 0.832 / 0.833, none 0.858 / 0.859. (The
errors quoted are per row; the rows of one game share its result, so the per-seat means of this sample, -0.078
and +0.074, are 300 games' luck and the same at both nodes.)

## 2. The advantage over lambda_opp, lambda 0.96

| lambda_opp | advantage SD | return RMSE | correlation with lambda_opp 1 | the plain chain's SD at the same return RMSE (its lambda) |
|---:|---:|---:|---:|:---|
| 1.0 | 0.2313 | 0.7638 | 1.000 | 0.2313 (0.96) |
| 0.9 | 0.1653 | 0.8074 | 0.957 | |
| 0.8 | 0.1299 | 0.8258 | 0.885 | 0.139 (0.88) |
| 0.65 | 0.0979 | 0.8395 | 0.771 | 0.110 (0.81) |
| 0.5 | 0.0777 | 0.8468 | 0.659 | 0.092 (0.69) |
| 0.3 | 0.0609 | 0.8527 | 0.499 | |
| 0.0 | 0.0523 | 0.8583 | 0.214 | |

The plain chain (lambda_opp 1) at lambda 0.9 / 0.8 / 0.6: 0.1482 / 0.8215, 0.1074 / 0.8411, 0.0811 / 0.8510; the
last column interpolates between them. Return RMSE measures how far the target leans on the result, not quality.

## 3. Every legal move's afterstate

On 3,188 decisions (2.5% sampled; 18.2 legal moves on average), each legal move's afterstate valued (the side's
next decision where the move leads straight to it, the result where it ends the game).

| | all | card | play mode | op mode | point |
|:---|---:|---:|---:|---:|---:|
| decisions | 3,188 | 887 | 683 | 102 | 1,506 |
| sum over the policy of V_after, minus V(s): mean | +0.0006 | +0.0014 | -0.0001 | +0.0065 | 0.0000 |
| the same, SD | 0.0288 | 0.0303 | 0.0243 | 0.0286 | 0.0291 |
| SD of V_after over the moves, weighted by the policy | 0.0128 | 0.0124 | 0.0176 | 0.0166 | 0.0105 |
| the critic's best move is the policy's top move | 51.7% | 47.0% | 62.7% | 84.3% | 47.1% |
| the critic's best move over the policy's mix, by the critic | +0.0114 | +0.0125 | +0.0118 | +0.0047 | +0.0111 |

Unweighted, the SD of V_after over the legal moves is 0.047; the critic's best move holds 0.42 of the policy's
probability; the correlation of log-probability with V_after over a decision's moves is 0.65.

**What these do not show.** Whether the moves the afterstate critic prefers are better: that is a match between
the player that picks the critic's best move and the policy, not run here (run on 2026-12-24 with the width network, last section: the critic's moves score 9.8%). Whether a shorter reach trains a
stronger network: nothing shorter than lambda 0.97 has been trained
([`E4_late_dynamics.md`](E4_late_dynamics.md)). One rollout of one network at 1,200M, far from its plateau.

## 4. Is the critic before a die roll the average of the critic after it? (2026-11-21, the owner's question)

**No.** Unbiased on average, but position by position it differs from the rolls' average by 0.052 (SD), against
0.064 of luck in the roll itself; and it sees about a sixth of what the move changed.

The same network, 200 games; 4,993 moments right before a roll that follows the mover's action (half sampled),
each rolled 30 times from the same position with the random state reseeded, the value after the roll read from
the mover's view (the result where the roll ends the game, 0.9% of rolls).
`data/reports/p56_dice_consistency_r169_1200M.json` (untracked).

| | all | card | play mode | point |
|:---|---:|---:|---:|---:|
| rolls | 4,993 | 268 | 925 | 3,784 |
| V_before - mean V_after: mean | -0.0002 | -0.0027 | +0.0034 | -0.0009 |
| the same, SD net of the 30-roll sampling error | 0.0517 | 0.0369 | 0.0380 | 0.0555 |
| luck: RMS over positions of the SD of V_after over the rolls | 0.0638 | 0.0718 | 0.0485 | 0.0665 |

The move's effect, measured from the decision's own value: by the rolls' average SD 0.0562, by the critic before
the roll SD 0.0271; the regression slope of the second on the first is 0.17 (correlation 0.36). The first also
carries the after-roll critic's own error, which lowers the slope, so 0.17 is a floor; the critic before a roll
stays close to the value at the decision whatever the move.

**What follows.** For a move followed by a die (a coup, a realignment, the Space Race, a war: 39% of the
afterstates), the afterstate's value should be the rolls' average of the value after the roll, in the advantage
and as the before-roll row's training target. The roll's own step, the value after the actual roll minus that
average, then has mean zero by construction whatever the critic's quality, and can be left out of the advantage
with no bias.

## 5. The approved plan's checks 1 and 2, on the build (2026-11-21, the running session)

**Verdict: both pass.** T1's flags cost 11% of throughput, and leaving the roll's luck out of the advantage
biases no kind of move.

**Check 1, throughput.** R169's configuration, 60M steps from scratch, an idle GPU, one engine build
(`1d2cae4`).

| | steps a second | rollout | update |
|:---|---:|---:|---:|
| the baseline | 100.4k | 335 s | 251 s |
| T1's flags (`--per-player-gae --gae-lambda 0.96 --afterstate-advantage`) | 89.4k (-11%) | 409 s | 252 s |

The first build read 77k (-23%); the difference is one batched value read a rollout, a pinned fetch of the
outcomes, no re-extraction of a position already seen, and the per-player pass on the host (it was 12% of the
rollout as small GPU operations, so most of P50's 14% slowdown was probably that loop, not measured alone). On
trained play at 512 envs: 201 afterstate rows and 212 distinct outcomes an env step, from 54 rolls.

> **Update, the same day (`fc65976`): the cost is 4.5%, not 11%.** The same probe on the later build: the baseline
> 98.6k steps a second (rollout 343 s, update 255 s), T1's flags 94.1k (rollout 376 s, update 251 s). What
> changed: a realignment, the Summit and the Olympics enumerate the 11 differences of the dice, weighted
> (6 - |d|) / 36, instead of 36 pairs (the owner's point: they depend on the dice only through the difference;
> equal to the 36-pair enumeration on 2,246 rolls); a dynamic parallel schedule; one gather for the afterstate
> rows and the outcomes; per-player GAE in C++ (equal to the numpy loop within 5e-7). No result changes.

**Check 2, the new advantage on one rollout.** `E8.1-A8-R169-S45` at 2,010M (`snapshot_final`), the trainer's
own code path on the CPU: 1,024 games warmed through 4 x 256 steps, then one recorded rollout of 262,144 rows;
lambda 0.96, `lambda_opp` 1. The kind of move is the walk's first moment and its roll.

| kind of move | rows | advantage SD, luck kept | dropped | mean, kept | dropped | paired difference |
|:---|---:|---:|---:|---:|---:|---:|
| all | 262,144 | 0.2275 | 0.2185 (-4%) | +0.0016 | +0.0017 | +0.0001 ± 0.0001 |
| no afterstate (70% of rows) | | 0.2206 | 0.2119 | | | |
| an afterstate, no die | 48,563 | 0.2398 | 0.2323 | +0.0001 | +0.0002 | +0.0001 ± 0.0003 |
| coup | 12,443 | 0.2416 | 0.2275 (-6%) | +0.0080 | +0.0080 | +0.0000 ± 0.0008 |
| realignment | 5,824 | 0.2564 | 0.2470 (-4%) | +0.0005 | +0.0018 | +0.0013 ± 0.0011 |
| the Space Race | 4,732 | 0.2393 | 0.2275 (-5%) | +0.0041 | +0.0053 | +0.0012 ± 0.0011 |
| a war | 2,370 | 0.2514 | 0.2129 (-15%) | +0.0028 | +0.0031 | +0.0003 ± 0.0028 |
| other dice (the Olympics, the Summit, a trap) | 3,793 | 0.2669 | 0.2589 | +0.0001 | -0.0000 | -0.0001 ± 0.0012 |

* Every paired difference is within 1.2 standard errors of zero.
* Rows with no die of their own shrink too: the luck of later rolls sits in their chain.
* Outcomes read after merging, on trained play: 110,219 for 26,464 rolls, 4.16 a roll (2.9 on random play).
* With the luck kept, T1's advantage equals the plain per-player chain at 0.96 exactly (0.2275 both).

**The baseline for read 3.** The critic before a roll against its outcomes' exact average, R169 at 2,010M: 0.0293
mean absolute (signed mean -0.0048). Section 4's 0.052 is an SD at 1,200M by 30 sampled rolls; its mean absolute
was 0.0285, so the two agree and the gap has not closed by itself between 1,200M and 2,010M.

**The plain per-player chain's spread over lambda** (the same rollout): 0.50: 0.0805, 0.62: 0.0881, 0.70: 0.0961,
0.78: 0.1088, 0.82: 0.1185, 0.86: 0.1321, 0.90: 0.1532, 0.94: 0.1916, 0.96: 0.2275, 0.98: 0.2969. L8
(`lambda_opp` 0.8, luck dropped) has SD 0.1318, the plain chain's at 0.86; L5 0.0839, the plain chain's at 0.56;
T1 0.2185, between 0.95 and 0.96. Section 2's 0.88 and 0.69 were matched on return error on a network at 1,200M;
these are matched on spread on the baseline itself and are the ones the arms use.

**What the dice removal is worth.** 4% of the advantage's spread overall, 15% on wars: the dice are a small part
of what a side does not control (section 1: 0.040 against the opponent's 0.097). Step 1's case is that it is
exact and that the before-roll value gets a correct target, not the size of this number.

## 6. Pair 1: step 1 (T1) against the baseline continued (C), +800M (2026-11-22)

**Verdict: T1 meets its rule with room to spare (53.7% ± 0.8 against C, the references above C's); whether the
margin is more than one recipe's own noise waits for C'.** The one read that failed its prediction, the critic
before a roll, failed for a reason found the same day: the observation does not show which roll is pending.

Both from `E8.1-A8-R169-S45` at 2,010M to 2,810M in the two slots. C: R169 continued in its own directory. T1:
`E8.1-A8-R169-S45@2010M+R170` (`--per-player-gae --gae-lambda 0.96 --afterstate-advantage`, the only lines
`launch_flags.py --diff` shows). SWAs 2,720-2,800M, greedy, `tools/tournament.py`, per seat from the JSON. Runs,
matches and reads 3-4 by the running session.

| read | T1 | C |
|:---|:---|:---|
| 1. T1 against C, 2,000 deals a side | **53.7% ± 0.8** (as US 50.3, as USSR 56.0) | |
| 2. against J1's best, 1,000 deals a side | 43.1 ± 1.1 (42.0 / 43.0) | 41.4 ± 1.1 (40.3 / 41.0) |
| 2. against A13 | 52.9 ± 1.1 (50.4 / 54.3) | 50.3 ± 1.1 (45.7 / 53.5) |
| 3. the critic before a roll against its outcomes' exact average, mean absolute (signed) | 0.0282 (-0.0021) | 0.0277 (-0.0016) |
| 3. the before-roll row's training loss | 0.0088 (target: the average) | 0.0560 (target: the lambda-return) |
| 3. critic AUC, T1 - C over 161 windows of 5M | +0.0008, 95% CI [-0.0003, +0.0019] | |
| 3. critic Brier skill, T1 - C | +0.0013, CI [-0.0005, +0.0032] | |
| 4. entropy / clip fraction / KL / explained variance | 1.126 / 0.0375 / 0.0029 / 0.849 | 1.129 / 0.0369 / 0.0029 / 0.845 |
| 4. value loss / self-play US win rate / advantage SD | 0.0438 / 0.466 / 0.201 | 0.0440 / 0.469 / 0.211 |

Health was level at +20M, +100M and +400M as well. The commonest opening setup's share was not measured.
T1 differs from C by per-player GAE (P50: 51.5% ± 0.8 on the earlier base) and by step 1 together; the run does
not say how the 3.7 points divide.

### Why the critic before a roll did not move: the observation cannot tell which roll is pending

The plan predicted that training the before-roll row on its outcomes' exact average would close its 0.029 gap.
It did not. On R169's SWA at 2,000M (40 self-play games, a quarter of the decisions sampled, CPU; a session
probe), at 447 decisions with two or more legal moves each followed at once by a roll, the mover's observation of
the before-roll moment was compared between those moves:

| | |
|:---|---:|
| decisions where the before-roll observation is identical for every such move | 74.9% |
| the same, target choices (`point`, 408 decisions) | 82.1% |
| pairs of such moves with identical observations | 84.8% |
| SD of the network's before-roll value over a decision's roll moves | 0.0037 |

A coup or a realignment in one country and in another are the same observation before the die: the pending
target is not in it. So the critic there can learn only the average over the targets the policy picks, which is
close to the decision's own value -- the slope of 0.17 in section 4, and the low training loss beside an unmoved
gap in the table above.

**What follows.**

* **For the advantage, nothing is lost:** T1 does not read the network before a roll; the node's value is the
  outcomes' average of the values *after* the roll, where the board shows what happened.
* **Read 3's first line is withdrawn as a criterion.** It cannot move without the observation showing the pending
  target, which is a change of the observation and the owner's alone; nothing here asks for it.
* **Anything that reads the critic at a before-roll moment is reading a blind value:** the critic's-best-move
  player and a search leaf that stops there should take the outcomes' average too.

> **Walk fix, 2026-11-22 (fix verification V-4).** A die rolled right after another -- an Ops-first coup or
> realignment on Korean War or Arab-Israeli War followed by the war's own roll, two immediate-roll headlines back to
> back, a coup then the Summit -- had no before-roll row and no outcomes of its own: the walk kept a before-roll
> moment only after a forced step or at the decision itself, so the second roll's luck stayed in the advantage (about
> 1% of die rolls, despite audit T-1's later-roll term). Both walks (the runner's and `walk_afterstates`) now keep
> the first roll's after-state again as the second roll's before-roll row, with its outcomes, and `node_tensors`
> pairs it as any later roll. The numbers above and pair 1's runs were taken before it, with that 1% left in.

> **Exact chance, 2026-11-22 (owner's ruling: never train or read the critic directly at a state waiting on a die;
> always the probability-weighted average over the roll's outcomes).** Under `--afterstate-advantage` the runner now
> walks exactly (`bindings/chance_outcomes.hpp`, `walk_afterstates_exact`; `afterstate_critic.walk_afterstates(exact=True)`
> the reference):
>
> * **No before-roll row is trained on or read.** A state waits on a die when it is at one or reaches one through
>   single-choice steps alone; the before-roll rows are exactly those (kept at the die), and no other row is one.
>   They are the advantage's nodes, valued by their outcomes' average; the value loss drops them
>   (`afterstate_trained_before_roll` 0, the capture count unchanged).
> * **Compound nodes.** A die right after another is one chance node: its outcomes are the second die's outcomes of
>   each outcome of the first (probabilities multiplied, outcome states deduplicated, then merged by observation as
>   before), the row after it is the state after the last die, and the state between is no row (V-4's extra row is
>   gone under the flag). Equal to the nested brute force over every face (36 pairs for two dice) on every compound
>   tested. A chain past 4 dice or 512 outcomes raises. Measured on the CPU:
>
>   | play | decisions | dice kept | compound | share of rolls | outcome states (mean / max) | after merging (mean / max) |
>   |:---|---:|---:|---:|---:|---:|---:|
>   | random | 192,000 | 34,655 | 312 | 0.90% | 10.6 / 27 | 6.8 / 12 |
>   | R169 (E9) at 1,220M, sampled self-play | 96,000 | 11,118 | 71 | 0.64% | 16.7 / 41 | 9.2 / 12 |
>
>   No chain of three dice was met. A plain roll reads 2.9 (random) / 4.1 (trained) outcomes after merging, as before.
> * **Cost.** The runner's capture with faces, CPU, 256 envs, per env step: 2.0 us against 1.7 us for the first walk
>   (the extra is the probe of whether each outcome waits on another die), on a step of ~0.7 us alone.
> * **Readers outside training.** The critic's-best-move player reads right after the move, so before a die: it takes
>   the exact average behind `critic:<checkpoint>[:worlds]:exact` (default unchanged). The rollout root's leaves
>   (`bindings/rollout_batch.cpp` `advance`: `Engine::auto_advance_step`, which rolls every die, or the turn-end park,
>   which rolls none), the Gumbel root and MCTS (`settle` after every child step, forced by both search specs), PIMCTS
>   (`drain_chance_nodes` before `_evaluate`) and the web page (its board is drained; its rollout is the same C++
>   batch) never read at a die. Left as they are: in chance-only settle mode (PIMCTS, MCTS with `auto_advance=False`,
>   the web board) a read can sit at a single-choice decision whose forced step leads to a die -- no leaderboard
>   player does. The E9 behaviour digest is unchanged.
> * R169 and every run without the flag train bit-identically (CPU, R169's flags, same seed, 4 updates: identical
>   metrics, weights, optimizer, torch / numpy / game RNG states).

## The VP head's target under `--per-player-gae` (2026-11-24)

The owner's principle for T1: no target or advantage may combine critic values from different sides. The advantage
and the win return were per player; the auxiliary VP head's target `returns_vp` (`vp_coef` 0.05,
`F.mse_loss(cur_v_vp, b_ret_vp)`; the categorical value head's two-hot target is the same return) was still made by
the interleaved pass (`RolloutBuffer._gae_backward`): `next = sign x returns_vp[t+1]` across a change of mover, and at
the rollout's end `last_v_vp`, the v_vp of whichever side moves next, negated for the other side. Each side's VP head
was so partly trained on the other side's VP estimate at the rollout's end -- under A39 another network's.

**Now, under `--per-player-gae` only** (`RolloutBuffer._vp_returns_per_player`, C++ `ts.vp_returns_per_player`): the
interleaved trace's step, unchanged -- at a done the mover's VP / 20, else 0.1 x it + 0.9 x the next return -- with
"next" the mover's next OWN decision's return. Where something else comes first: a done after the decision gives the
game's final VP in the side's frame (`vps` is the VP after the step; the interleaved trace reached the same fact
through the opponent's rows; a fact, not a critic value); a `--slice-turn-boundaries` cut gives nothing (the trace's
`non_terminal = 0`); the buffer's end gives the side's OWN VP estimate -- `last_v_vp` for the side to move, and for
the other its own v_vp at the last captured moment of its last decision (`last_moment_vp_values`: the moment
`last_moment_values` reads for v_win, its observation read through the network, so the side's own copy under A39).
A side not to move with no such moment while its chain reaches the end stops the run, as for v_win
(`missing_last_moments`), never the negated v_vp of the side to move. A moment waiting on a die is no VP estimate
(its v_win is the outcomes' average with a finished face counting its result, and a finished face has no VP here);
it cannot be the one needed -- a walk ends at a die only when the state after it is not kept, which is the game over
(a done) or the side's own next decision (so it is the side to move, or the decision is not its last) -- and would
stop the run if it were. Held rows (P40's searched opponent) have no per-player counterpart; `compute_gae` refuses
the pair as before. One difference by construction: the trace's 0.9 now decays per own decision, not per decision of
either side, so the VP target reaches about twice as many game moves.

**`defcon_risk_target`**, the other target the interleaved pass still makes under the flag (T-4(3)), needed nothing:
it is built from engine facts alone -- `defcon_blunder` (the side whose own choice lost the game to DEFCON 1 or a
Cuban Missile Crisis coup), dones and movers -- and reads no critic value. Nothing else the trainer trains on comes
from that pass under the flag (the advantage and `returns_win` are the per-player pass's).

**Tests** (`tests/training/test_per_player_vp_return.py`): on a real CPU rollout (8 envs x 160, an untrained
network's games, terminal rows, both sides' chains reaching the end) the return equals a plain-Python forward-scan
recomputation within 2e-6, with and without turn slicing; perturbing every VP estimate of one side (its bootstrap
past the buffer, its per-row v_vp) leaves the other side's returns bit for bit (the interleaved trace moves under
the same perturbation), while its own estimate moves its own; a missing own estimate is refused; without the flag
`returns_vp` is the interleaved pass's and the new argument is not read. Before/after the change, a CPU trainer
(3 rollouts and updates, same seed) without the flag gave identical losses, weights and targets.

**Cost.** The C++ pass: 0.27 ms on a 128 x 512 buffer (the per-player win pass 0.71 ms, the interleaved pass, still
run, 10 ms; CPU). The v_vp read: one forward over at most two rows an env per rollout, 5 ms of a 626 ms CPU rollout
(128 envs, the small test network; 0.8%); on the GPU one ~1,000-row batch beside the rollout's 128 batches of 512.

**T1 (`E9-A39-R169-S45@1600M+R170`) was launched before this change** and trains its VP head on the old target; a
continuation on this code changes that (a run-code question for the owner, as any flag-behaviour change).

## The critic's best move against the policy, played (2026-12-24, the owner's request)

**Answer: choosing each move by the critic is far weaker than the policy it was trained with: 9.8% ± 0.6.**

The width run's last average (`E9-A53-R219-S45`, 32,720-32,800M) against itself: one side `critic:<swa>:4:exact`
(every legal move tried in four reshuffles of the hidden cards, dice averaged exactly, the best-valued position
taken), the other its policy at temperature 0. 1,000 games a side, keyedev; the error is over deals.

| the critic's seat | score | wins - losses - draws |
|:---|---:|:---|
| US | 9.7% | 94 - 900 - 6 |
| USSR | 9.8% | 97 - 901 - 2 |

* **How it loses (1,801 losses):** 20 VP 893 (50%), final scoring 254 (14%), DEFCON 1 285 (16%; 202 on the opponent's
  decision, 77 on its own, 6 in the headline), held scoring card 173 (10%), Wargames 168 (9%), Europe Control 28.
* **Sudden losses are not the whole of it:** counting every DEFCON and held-scoring-card loss as a win would still
  leave it at 33%.
* **The two agree on 60.1%** of the 396,242 decisions with a choice.
* **The player reads the critic correctly.** On 4,487 decisions of 60 greedy self-play games the critic's value of
  the position and of the position after the policy's move correlate at 0.999, with the same means in both seats
  (mean absolute difference 0.015). Where the two moves differ, the critic rates its own higher by 0.012 on average.

**Reading (not tested).** Its preferences between moves are about as small as its own step-to-step movement, so the
maximum over many moves would pick up its errors, some 200 times a game. That fits a critic that is accurate about who
is winning and poor at ranking neighbouring moves; the match does not separate this from other causes, such as what
one move of lookahead cannot see. This is one network; `lambda_opp` 1, which this recipe uses, does not lean on that
ranking, and this is evidence against lowering it.

JSON and report: `data/reports/critic_argmax/width_32800_critic4_vs_greedy.*`.

### Switching only when the critic clearly disagrees (2026-12-24, the owner's question)

**Answer: no margin tried helps.** `critic:<swa>:4:exact:margin=<m>` plays the greedy move unless the critic values its
own best move higher by at least `<m>` (win value in [-1, 1]). Same network, opponent, deals and settings as above.

| margin | switches a game | score | US | USSR | points lost a switch |
|---:|---:|---:|---:|---:|---:|
| none | 79 | 9.8% ± 0.6 | 9.7 | 9.8 | |
| 0.02 | 16.7 | 33.5% ± 0.9 | 35.5 | 31.4 | 1.0 |
| 0.05 | 3.4 | 43.5% ± 0.8 | 42.8 | 44.1 | 1.9 |
| 0.10 | 0.7 | 48.4% ± 0.5 | 48.6 | 48.2 | 2.2 |

* The score climbs towards 50% as the switches become rare and does not pass it.
* **The critic's large claims are not its reliable ones.** A gap of 0.10 claims at least 5 points of win probability;
  those switches lose about 2 points each on average (score lost / switches, a rough average: switches in one game are
  not independent, and the loss cannot keep growing in a lost game).
* The margin is on the size of the gap, not in standard errors over the sampled worlds as in the search's z2 rule.
* Not tested: why. Most such moves are ones the policy almost never plays (median probability 0.5% at 0.10, from five
  positions), so the critic has seldom seen what they lead to; choosing the largest of many gaps also selects its errors.

JSON and reports: `data/reports/critic_argmax/width_32800_critic4_m{0.02,0.05,0.10}.*`.
