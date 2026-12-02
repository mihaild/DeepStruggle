# P61: how much data per update -- play first, then update (owner, 2026-12-01)

**What this is.** A trainer option that plays several rollouts before each update, so that an update can stand on
any amount of data at the memory of today's trainer, and a sweep of 4, 8 and 16 times the data per update on
branches of T1, beside T1 (1x) and E5 (2x), which exist. To run after P60's open checks finish.

## Why

P60's one change that leads is twice the data per update: from T1's 2,400M state, level with T1 after 800M of
games on half the updates and 53.2% ± 0.8 after 1,600M, 56.1% on the same number of updates
([`../log/P60_recipe_branches.md`](../log/P60_recipe_branches.md)). The gradient diagnostic says why it could: a
minibatch's PPO gradient is about half noise for the US and nearly all noise for the USSR, and E5's gain is mostly
its USSR's. Twice is the most that fits beside another trainer when the games run in parallel (11.3 GB); the
question -- how strength per game changes as an update is given more data, and where that stops -- needs 4x to
16x.

**The policy does not change while games are played, so more games in parallel and the same games played longer
before the update give the same kind of data.** Nothing is lost on-policy, memory stays flat, a billion steps
costs the same GPU time; what falls is the number of updates per hour, in proportion.

What the sweep answers: the data per update at which a game teaches most (the setting worth giving hardware to),
and, read with P60's late twin, whether the ceiling moves with it. It cannot make games faster; that is what
hardware buys.

## The build (approved; no run until it is tested)

`--rollouts-per-update K` (the name is the running session's to choose), default 1 and then bit-identical to
today:

1. **Play.** K consecutive rollouts of `--buffer-size` steps from the same `--num-envs` games under the frozen
   networks, the games continuing between rollouts; each rollout's returns and advantages computed as today
   (same bootstrapping at its end, same per-player GAE and afterstate advantage). The rows are kept where they
   fit (off the GPU or in half precision); report the memory.
2. **Update.** The same number of optimiser steps per update as with K = 1 (16 at T1's settings), each on K
   times the rows: the gradient accumulated over K chunks of `--batch-size` rows, then one step. The accumulated
   gradient must be the gradient of the loss on the whole large minibatch -- every mean in the loss (per side
   where the recipe is per side), the advantage normalisation and any quantile taken over the whole collected
   set or the whole large minibatch as today's code takes it over the small one, not chunk by chunk.
3. **Counters.** `--ref-update-freq` is counted in game steps, so a run multiplies it by K to keep the reference
   at the same number of optimiser steps (as E5 did); the KL early stop, the step clip and the learning rate are
   per optimiser step and unchanged; snapshot, SWA and resume cadences stay in game steps.
4. **Tests.** K = 1 bit-identical (parameter hashes after two updates). The accumulated gradient against one
   large minibatch on the same rows, equal to float tolerance, plain and per-side. K = 2 on 512 games against
   E5's form (1,024 games, batch 32,768) over a short stretch from the same state: the same per-update KL, clip
   fraction and losses within noise.

## First: the win head's loss (owner, 2026-12-01 -- before the sweep, and the sweep on the new loss if it holds)

The head the advantages are taken from is a tanh output fitted by squared error to a bootstrapped return: the
PPO and AlphaZero default, never chosen against the alternative here and never tested against it. Squared error
through a tanh carries the factor (1 - v²), so where the head is confident -- 20% of decisions sit beyond ±0.8 --
it is corrected at a third of the strength or less and tells 95% from 99% poorly; a log loss corrects in
proportion to the error and resolves in log-odds. Those are the positions the model plays loosely. The systems
this project compares itself with have mostly moved to a cross-entropy on the outcome (Leela Chess Zero, KataGo,
MuZero, Ataraxos). `--win-value-loss bce` is built (the same weights and the same v_win for GAE and search; equal
gradient at even positions) and has not been run.

**B2: one arm, alone on the GPU, before the sweep.** E5's form exactly (T1 from its 2,400M state, 1,024 games,
batch 32,768, `--ref-update-freq 400000`) plus `--win-value-loss bce`, to 4,000M. Its control is E5, which
exists; its difference from E5 is the one flag.

* **Reads** at 3,200M and 4,000M: against E5's SWA of the same window, 2,000 deals a side; T1's same window and
  B6's soup beside it. On one set of games (E5's play at 4,000M, both networks' heads on the same rows): AUC,
  Brier and log loss overall and by |v| (under 0.5 / 0.5-0.8 / over 0.8), and a calibration table in ten bins --
  the claim is about the confident end. The policy's entropy and top probability by the same three bins.
* **What decides the sweep's loss.** The cross-entropy is the principled form, so it does not have to win to be
  adopted: at 48% or over against E5 with a head that is no worse at the confident end, the sweep runs on it and
  B2 is its 2x point (D4 against B2, D8 against D4, D16 against D8). Under 48%, or a worse head, the sweep runs
  on squared error as written and the result is recorded.

## The sweep

**Form, as E5:** from T1's 2,400M resume state, T1's flags, 1,600M to 4,000M.

**One arm at a time, alone on the GPU, with as many games in parallel as it holds (owner, 2026-12-01).** There is
one GPU, not two slots: two trainers side by side make about what one makes alone, and a large-batch trainer
uses the card better the more of it it has. So each arm runs alone, takes as much of its data per update as fits
in parallel on the device (the forward batches of play grow with the games, and rows on the device are not
copied in for every pass) and takes only the rest as rollouts before the update. Before the first arm, on the
idle GPU and for a few minutes each: steps a second and memory at 1,024, 2,048 and 4,096 games (K chosen to make
4x), and the split the timings favour is the one all three arms use.

| arm | data per update | how |
|:---|:---|:---|
| T1 | 1x | exists |
| E5 (R205) | 2x | exists (1,024 games in parallel), read to 5,600M |
| D4 | 4x | the largest number of parallel games the idle GPU favours (2,048 if it fits), K for the rest |
| D8 | 8x | the same games, twice the K |
| D16 | 16x | the same games, four times the K |

Batch per optimiser step and `--ref-update-freq` scaled with the data, the rate unchanged (lr 3e-4), everything
else T1's. D4, D8, D16 in that order, each alone; each one's reads are in hand before the next ends.

**Reads**, at 3,200M and 4,000M (SWA of the last 80M, greedy, 2,000 deals a side): against T1's same window; each
arm against its neighbour (D4 against E5, D8 against D4, D16 against D8); B6's soup beside each; the training
means beside T1's and E5's (per-update KL, clip fraction, entropy, explained variance, sampled endings, the US's
self-play win rate).

**What the curve says.**

* Strength per game keeps rising or holds as the data grows: updates are the cheap part, and N times the hardware
  gives the same strength in a N-th of the time at least. The arm that is best per game runs on to 5,600M and
  beyond beside E5.
* Strength per game turns down at some multiple: there the run has too few updates per game. Before that
  multiple is called the limit, the arm is repeated once with twice the rate (larger batches are usually run with
  a larger step), since at a fixed rate sixteen times fewer updates also means the policy travels less.
* One seed each: a trend across four points is the evidence, not any single difference.

**The ceiling.** If P60's late twin (R185 at 19,200M on twice the data) lifts the level, the same multiples are
run there (4x, 8x from R185's 19,200M state, the control's 800M of updates each); if it is level, they are not.
Written here so the decision is made on that read, not approved in advance.

## The reach of credit: λ with the larger batch (owner, 2026-12-01)

**Batch size and λ are established before the network's form is changed** (owner).

λ sets how far an outcome is credited back: a higher λ leans on what happened later in the game and less on the
critic's estimate -- less bias from the critic's errors, more noise from dice, deals and later play. A larger
batch averages noise and leaves bias where it was, so the best λ rises with the data per update; four times the
data pays for about four times the reach at the same gradient noise. Today credit reaches 25 to 50 of a side's
~220 decisions a game (per-player λ 0.96, P50), so anything paid later -- a battleground held until its region is
scored -- reaches the policy through the critic alone. P50 compared forms of the estimator at one reach; the
reach itself has not been varied in training. And at the ceiling the noise of the update is not what binds (the
late twin, [`../log/P60_recipe_branches.md`](../log/P60_recipe_branches.md)), which leaves the critic's short
view as the candidate that more data could not test and a longer reach can.

One flag, `--gae-lambda 0.98` (per player; about twice the reach; the critic's own targets move with it), all
else the control's:

| arm | form | control (exists when it runs) |
|:---|:---|:---|
| LL (late) | L5's form: R185 from its 19,200M state, 1,024 games, batch 32,768, `--ref-update-freq 400000`, squared error, to 20,800M | L5 (R206) at the same steps; R185 at 20,000M |
| DL (early) | D4's form and loss: T1 from its 2,400M state, 2,048 games, four times the data, to 4,000M | D4 at the same steps |

* **Reads.** LL at 20,000M and 20,800M against L5's SWA of the same window and against R185's 19,920-20,000M
  (2,000 deals a side), J1's best, B6's soup and R181's best beside the last. DL at 3,200M and 4,000M against
  D4's same window, T1's and B6's soup beside it. For both, over the leg beside the control: explained variance
  and critic AUC (the targets get noisier, so explained variance is expected to fall; AUC is the fair read),
  per-update KL, clip fraction, entropy, sampled endings.
* **Bars.** LL at 53% or over against L5 at 20,800M: the ceiling moves with the reach of credit, and the next
  step is the reach again (0.99) there. DL as P60's early bars against D4. Level in both: λ stays at 0.96.
* **Order, each alone on the GPU:** B2, D4, **LL**, **DL**, then D8 and D16. LL comes before DL because it asks
  about the ceiling and its control exists now. Whether D8 and D16 run is decided on D4's reads (if four times
  the data is not ahead of twice, sixteen times is not expected to be).
* **Revised on D4's reads and the noise measurement (owner, 2026-12-02):** D8 and D16 are not run (at lr 3e-4
  four times the data is a head start, behind twice the data at 4,000M) and **DL is replaced by D4's form at
  twice the rate** (`--lr 6e-4`, all else D4's, to 4,000M, read against D4, E5 and T1). D4 takes a quarter of
  T1's updates at 0.6 of the step: the batch grew and the step did not. The measurement predicts both λ 0.98 arms
  level (inside the 128-step rollout λ changes the noise and not the direction); LL runs on as the test of what
  the measurement cannot see, and whether a longer reach has anything to give is first read from a gradient on
  full-game returns, then tested, if at all, with longer rollouts
  ([`../log/P61_batch_and_lambda.md`](../log/P61_batch_and_lambda.md)).
* Not planned: λ at T1's own batch (the interaction with the batch); it is run only if DL leads and the owner
  wants to know whether the batch was needed for it.

## The window: the rollout's length (owner, 2026-12-02)

A rollout is 128 decisions of each game (both sides' decisions in turn; a game is about 440), and every return
is computed inside it: where the game has not ended by the rollout's last step, the critic's value of that last
position stands in for everything after. So a decision's target depends on where in the block it falls. The last
decision's target is the critic's own value one step later; with λ 0.96 per player (about 0.98 a step) a
decision d steps from the end has 0.98^d of its target's weight cut there, which averages 36% over a 128-step
rollout and 10% over a 512-step one, and the average number of real steps a target sees is 32 against 45 (50
uncut). Raising λ inside a short window is partly spent on the cut (57% at 0.99 a step), which is one reason LL
is predicted level. The length is PPO's default and was never chosen or varied here. What the cut buys is
updates on fresher games and less noise; what it costs is that reliance on the critic, unevenly by position.
Early the gradient the run trains on already points where full-game outcomes point; late there is one weak hint
that it does not, for the USSR ([`../log/P61_batch_and_lambda.md`](../log/P61_batch_and_lambda.md)).

**W: the window alone, late, one arm.** L5's form with the rollout four times longer and a quarter of the games,
so the data per update is L5's: R185 from its 19,200M resume state, `--num-envs 256 --buffer-size 512
--batch-size 32768 --ref-update-freq 400000`, λ 0.96, lr 1e-4, squared error, alone, to 20,800M. Control: L5
(R206, 1,024 games x 128 steps), which exists; R185 at 20,000M beside it.

* **What else changes with it, unavoidably:** the rows of an update come from 256 games instead of 1,024 (more
  alike), and play runs on smaller forward batches (speed to be measured in the first minutes).
* **Before it is read, from the stored rollouts of the noise measurement** (32 consecutive rollouts stitched per
  game slot, CPU): the same gradient quantities for λ 0.96 with the returns computed over 512-step windows --
  noise scale, cosine with the 128-step gradient and with the full-game gradient -- and a dated prediction.
* **Reads** at 20,000M and 20,800M: against L5's SWA of the same window and R185's 19,920-20,000M (2,000 deals a
  side), J1's best, B6's soup and R181's best beside the last. The head on one set of games (as R201's read:
  both networks' win heads on the same rows, AUC, Brier and log loss, overall, by turn and by distance of the
  row from its game's end) -- the window changes the critic's targets most, and explained variance against its
  own targets is not comparable across windows.
* **Bars.** 53% or over against L5 at 20,800M: the level moves with the window; then the window with a longer
  reach (λ 0.99) there, and the window early. Level: the window stays, and the from-scratch recipe may still
  take the longer one if the head reads better.
* **Order:** after D4's form at twice the rate (R210), before P62's fits.

## Cost

1,600M a leg; alone, at the rate the benchmark gives (a 512-game trainer alone makes about 107k steps a second,
or 4 hours a leg; the large-batch arms to be measured).

## What it does not show

More data per update on one GPU is slower learning per hour than the same data on more hardware; the sweep
measures per game. It is read between 2,400M and 4,000M at lr 3e-4.
