# Where the base recipe's time goes, and what could be had (2026-12-11)

**Conclusion.** Alone on the machine the base recipe runs 103-104k steps a second: 0.67 s of rollout and 0.58 s
of update for each 131,072 steps. As in the E7 profile the update is GPU-bound (its kernels busy 89-92% of it)
and the rollout is CPU- and sync-bound (the GPU busy 300 of 763 ms, 189 of them copies; about 17 host syncs a
step). Changes that leave every stored row identical are worth up to about 18% together, 20 to 25% with one-byte
observations; playing the next rollout while the update runs, a recipe change never tried, about 55 to 60%. The
engine's pool is best left at its 16 threads. Found on the way: training is not bit for bit reproducible.

Owner's request (2026-12-11: "ok to do more"; "for clean profile we need to stop training temporarily"). The
base was paused at 23,060M for 24 minutes (10:11-10:35 UTC) and resumed in place; the profile is a throwaway
side run of its recipe from its 22,400M state, alone on the GPU -- CUDA-synchronised timers, py-spy, the torch
profiler and a thread sweep, by the running session. Earlier work: [`P26_quick_screen.md`](P26_quick_screen.md),
[`E7_training_throughput_profile.md`](E7_training_throughput_profile.md),
[`P51_P52_rollout_halves_and_bf16.md`](P51_P52_rollout_halves_and_bf16.md), [`P54_compile_alone.md`](P54_compile_alone.md).

## Share of wall (1,024 envs x 128 steps; iteration 1.372 s under the timers, 1.26 s without)

| the update, 601 ms | share |
|:---|---:|
| backward | 20.5% |
| forward + loss (compiled, split by side, 16 minibatches of 32,768) | 15.6% |
| optimizer, clip, zero_grad | 2.4% (19.8% of the host's time: waits on syncs) |
| the reference's log-probabilities | 2.3% |
| pre-deal and afterstate critic rows (eager) and their targets | 3.1% |

| the rollout, 763 ms | share |
|:---|---:|
| other Python: sampling, per-seat statistics, pre-deal rows, buffer, GAE | 16.8% |
| the C++ step and observation | 13.0% (1.39 ms a step) |
| afterstate capture | 9.0% |
| network forwards (CUDA graph) | 7.1% (0.66 ms a step) |
| the observation's copy to the GPU (15.7 MB a step, pageable) | 7.0% (0.75 ms a step) |
| the rest of `env.step` in Python | 3.3% |

About 248 kernels a rollout step (178 in the forward's graph) and 16.7 host syncs -- 13 small pageable copies
to the GPU, each waiting for the stream to drain, and 2 reads back. An update launches 20,050 kernels and makes
3,209 syncs, 3,072 of them AdamW's `step.item()` (its step tensors sit on the GPU after a resume). An
observation holds 131 distinct values a step, so one byte a float would do.

**Threads.** The engine uses torch's pool, 16 threads by default of 24: 104.2k steps a second; at 24, 101.3k; at
8, 99.6k. The C++ step alone is 17% faster at 20 to 24 and the whole loses.

## What could be had

| | change | estimate | stored rows |
|:---|:---|---:|:---|
| A1 | the runner's observation and mask buffers pinned, the next step's copy issued without waiting | +8 to 11% | identical (prototyped: sha256 over 1,500 stored tensors of a fixed rollout) |
| A3 | pre-deal rows through a pinned buffer, copied without waiting | +4 to 5% | identical |
| A4 | the per-step small copies in one pinned staging copy; one read back a step | syncs 16 to about 1 | identical |
| | A1 + A3 + A4 together (the floor is the CPU's share of the rollout, 0.45 to 0.5 s) | up to +18% | |
| A2 | one-byte observation codes from C++ (the search's codebook), for step, afterstate and pre-deal rows | +3 to 5% more; the buffer 2 GB to 0.5 GB | identical; a bindings change |
| A5 | AdamW's step tensors on the CPU after a resume | +1 to 2% | identical on the real resume state |
| B1 | the next rollout played while the update runs (data one update stale) | **+55 to 60%** | a recipe change; an old branch had an intermittent CUDA race |
| B2 | 2,048 envs | +10 to 18% | a recipe change (twice the data an update) |
| B3 | the update in bf16 | +16% | postponed (P52-P54: it moves the gradient) |
| | per-side rollout graphs at exact sizes, compiled critic rows, fused AdamW | about +1 to 1.5% each | not identical (logits move up to 2.5e-3) |

## What the row-identical changes gave (2026-12-11, merged; the base on them from 23,520M)

A1, A3, A4 and A5, with the padding fix below, verified on one fixed rollout and one fixed update from the
base's resume state under deterministic kernels: 2,011 sha256 -- every rollout tensor, afterstate and pre-deal
row, parameter of the network and the reference, the optimizer's state, the update's metrics -- equal with the
changes on and off. (Deterministic kernels were needed: the plain update is not reproducible run to run on the
GPU.) Timed alone on the idle GPU with the base's flags, the items switched on in blocks of 25 iterations:

| | steps a second | rollout s | update s |
|:---|---:|---:|---:|
| none | 106.3k | 0.644 | 0.581 |
| + A1, pinned buffers and the copy not waited for | 111.7k (+5.1%) | 0.585 | |
| + A3, pre-deal rows pinned | 112.0k (+0.3%) | | |
| + A4, the small copies as one | 116.6k (+4.1%) | 0.536 | |
| + A5, AdamW's steps on the CPU | **117.1k** (+0.5%) | | 0.562 |

**About +10% end to end**, under the +18% estimated. Syncs a rollout step 15.7 to 1.7; pageable copies a rollout
1,685 to 148; syncs an update 3,209 to 137; kernels unchanged. The optimizer's waiting moved into the compiled
forward's sync, so the update's GPU time is as it was.

**A2, one-byte observations: measured before it was built out, and not worth it.** With A1 to A5 in, the
observation's copy is already off the critical path: taking the step observations' transfer away entirely saves
2 to 4% of the rollout (1 to 2% of an iteration), and the C++ encoding costs 0.31 ms a step on the pool, about
0.04 s an iteration on the critical path -- more than it saves. The three getters and their bit-for-bit test are
parked on a branch, unmerged, with no trainer integration; what is left of the case is GPU memory (the rollout
buffer's observations 2.0 GB to 0.5 GB). **Dropped (owner, 2026-12-11).**

**What holds the fast copies safe, and its hardening.** The copy is issued without waiting and the engine's next
step is the only writer of the buffer it reads; a read back later in the same step, waited for, comes between
them. That rests on stream ordering and on a list of features for which the fast path is off -- stated in
comments, asserted nowhere -- and the on/off identity test needs the GPU, so the routine suite, run without one,
skips it. Asked for, none changing a result: a wait on the copy itself immediately before the engine's step;
the list turned into an allow-list; the test's roll-face comparison made exact; the GPU-gated tests made part of
the acceptance for any change to the rollout.

## Found on the way: training is not bit for bit reproducible

Four identical launches differ in about 6 of 37,020 roll-face probabilities a rollout by one unit in the last
place (0.18518516 against 0.18518515), at different steps each time; the difference reaches the afterstate
averages and so the advantages. It comes from the engine or bindings side; nothing was changed for it.

**Traced (the running session, 2026-12-11): uninitialised padding, not floating point.** `ts::GameState` is
aligned to 64 bytes: 2,496 bytes, of which the members take 2,472. Assigning a state, or building an outcome
from one, copies the member bytes only, so the last 24 are whatever was on the stack. In
`bindings/chance_outcomes.hpp` the outcomes of a roll are merged where their states compare equal over the
whole 2,496 bytes; with the garbage included, equal outcome states sometimes fail to merge there, are merged
later by equal observation, and the probabilities are summed in another grouping -- one to three units in the
last place. Evidence: 7,745 unmerged pairs over 1,500 states differed only in bytes 2,472 to 2,495; no
denormals, no fast-math, no unordered container. One thread does not remove it (a changed command line or an
extra import changes the stack). **The games are never affected**: over 17 launches at 1 to 8 threads the masks,
deciders, actions, observations, turns, VP, results and the faces' own states hashed the same every time; the
probabilities are computed on copies and only exported. In training they reach the afterstate averages and so
the advantages, from which later rollouts drift.

The smallest fix, prototyped and not applied: compare the member bytes only, in that header's two comparisons
-- about ten lines under `bindings/`, nothing under `engine/`; 0 differences over 30,000 states in three call
orders, the same hashes at every thread count, games and the behaviour digest unchanged. With it the merging is
always the fullest, so a resumed run will not match its old advantages to the last bit. Two other places read a
state's raw bytes over its full size (the anomaly fingerprint in `engine/src/invariant.cpp`, the state-to-bytes
export in the bindings) and carry the same garbage, harmlessly for games.

## B1 built (2026-12-14): the next rollout played while the update runs

Agreed by the owner as the test that runs while the turn record is finished
([`../plans/P65_turn_history.md`](../plans/P65_turn_history.md), the order of experiments). Built by the running
session behind `--overlap-rollout`; CPU proofs done, the GPU acceptance and soaks wait for a free GPU, nothing
merged or launched.

* **The old attempt's race, found.** It alternated two rollout buffers; the second one's GAE graph was captured
  the first time it filled, in the rollout thread, beside the first update, in the capture mode where any CUDA
  sync from another thread invalidates the capture. It struck once a process, about half the time. Now one
  buffer ever computes GAE, every graph is captured in the serial first rollout, and a capture during the
  overlap raises.
* **What changes in the training.** Update k starts from the weights after update k-1 on data played by the
  weights before it: the data is one update stale, so the PPO ratio starts off 1 and the clip band covers two
  updates; the stored values and bootstraps are one update older. Nothing is recomputed.
* **Proved on the CPU:** with the flag off the run is bit for bit today's (every stored tensor, the network, the
  reference, the optimizer, every metric over four iterations); with it on, the threaded run equals its two
  phases run one after the other, and each rollout equals one collected by the weights of one update earlier.
* **Expected:** about 0.7 to 0.8 s an iteration against 1.12 s, +40 to 60% on 117k steps a second; about 4 GB
  more GPU memory, so one such run at a time.
* **It needs a change in the bindings' C++** (the batch step releases the GIL while the environments step); not
  in the WebAssembly build.
* **The test:** the base's recipe from scratch with this one change, to 4,000M, read against the base's own
  networks at 800M, 1,600M, 2,400M and 4,000M; adopted at 49% or over at the last two.

**GPU acceptance and soaks passed, merged (2026-12-15).** The old race reproduced on the GPU exactly as traced
(the capture invalidated by the other thread's sync; clean with thread-local captures); the threaded run equals
the serial one bit for bit at learning rate 0 in all four combinations of fast copies and compilation; 3,000
iterations at the base's shape with no CUDA error and the actor exact in every window. One real fault found by
the GPU tests and fixed: with the device given as plain "cuda" no overlapped update ran on the GPU at all.

* **Speed, measured: 1.30 to 1.42 times the serial rate** (112.2k against 79.2k to 86.2k steps a second in the
  soak harness, whose serial rate is below the trainer's 117k, so the ratio is the reading), not the 1.55 to
  1.6 estimated. The rollout, slowed by sharing the GPU and the GIL with the update, is the whole critical path
  (1.155 s of a 1.16 s iteration; the update takes 0.84 s and always finishes first).
* **Memory:** 17.5 GB allocated and 22.6 GB reserved against 12.0 and 14.7 serial: one such run fits the card.
* **The test launched:** `E9-A52-R227-S45`, the base's recipe and training view from scratch with the overlap,
  to 4,000M. The base itself ran before the three short cuts were deleted, so its view is matched up to that
  (about 0.15 observations a game).

**The from-scratch test, `E9-A52-R227-S45`: clearly behind at equal steps at 800M.** Greedy, 2,000 deals a
side, its 80M SWA against the base's at the same step:

| step | against the base's same window | J1's best: B1 / base | B6's soup: B1 / base | steps a second: B1 / base |
|:---|---:|---:|---:|---:|
| 800M | 40.0% | 20.9% / 27.6% | 18.6% / 22.2% | 148.6k / 98.3k |
| 1,600M | 43.2% | 32.2% / 36.4% | 25.8% / 30.6% | 149.6k / 106.7k |

About 70 Elo behind at equal steps, both seats alike (-10.5 as US, -9.6 as USSR against the base's own balance).
Over 0 to 800M its approximate KL an update is 0.0076 against the base's 0.0017 and its clip fraction 0.230
against 0.087, with the KL to the reference equal (0.0055 / 0.0056): a quarter of the rows give no policy
gradient while the policy is moving fastest. The speed ratio of 1.51 is against the base's early rate, which
predates the 10% of speed-ups. The rule's stop check is at 1,600M (under 45%).

**At equal training time it is about level:** its 800M SWA against the base's 480-560M SWA, where the base
stood after the same hours at the measured speeds, 49.0% (US 45.5% / USSR 52.5%). That uses the base's old rate;
today's serial trainer is about 10% faster and would stand near 585M, so against it the overlap is a little
behind at equal time. The speed pays for the staleness, roughly, and no more.

**Stopped at 1,600M under the rule (under 45%); not adopted (2026-12-15).** The owner judges it at equal steps
only: a comparison at equal time complicates things for no benefit. Over 800 to 1,600M the clip fraction was
still 0.202 against the base's 0.059. `--overlap-rollout` stays in the code behind its flag, off by default; the
folder and states are kept. P65's step 2 is closed: later runs are not cheaper by this route.

**What it does not show.** The estimates are single measurements on one machine, the combined ones sums of
parts; B1's and B2's effect on what the network learns is not measured here (twice the data an update read level
late in [`P61_batch_and_lambda.md`](P61_batch_and_lambda.md)).
