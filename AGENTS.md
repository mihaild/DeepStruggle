# Twilight Struggle AI: Project Guide & Agent Instructions

This repository contains the AI, simulation engine, web workbench, and training infrastructure for
the Deluxe Edition of **Twilight Struggle** (110 cards).

`CLAUDE.md` is the short, canonical version of the build, test and launch commands and of every
rule; this file adds the architecture, the directory map and the full text of the invariants.
Per-directory guides: [`engine/AGENTS.md`](engine/AGENTS.md), [`bindings/AGENTS.md`](bindings/AGENTS.md),
[`bot/AGENTS.md`](bot/AGENTS.md), [`web/server/AGENTS.md`](web/server/AGENTS.md),
[`web/ui/AGENTS.md`](web/ui/AGENTS.md); the CLIs are documented in [`tools/README.md`](tools/README.md)
and the research record in [`research/README.md`](research/README.md).

---

## 1. Project Architecture & Components

```mermaid
graph TD
    subgraph WebWorkbench ["Web Workbench (web/) -- runs in the browser"]
        UI["Vite + TypeScript + SVG Deluxe Map (web/ui/)"]
        Session["Game session: stepping, undo, log, links (web/ui/src/game/)"]
        Analysis["Model analysis + rollout root: ONNX in onnxruntime-web (web/ui/src/analysis/)"]
        Wasm["ts_engine as WebAssembly (bindings/wasm/)"]
        Server["Local files server: checkpoints -> ONNX, replays (web/server/)"]
        UI <--> Session
        Session <--> Wasm
        Analysis <--> Wasm
        Analysis <-->|HTTP: .onnx| Server
    end

    subgraph NeuralAI ["Networks, RL & search (ai/)"]
        Models["LadderNet (current) / ColdWarNet V1, V2 (ai/models/)"]
        NashPG["NashPG Trainer (ai/training/)"]
        Search["Rollout root, Gumbel/MCTS, PIMCTS (ai/search/)"]
        Rewards["Reward schemes (ai/rewards/)"]
        Probes["Evaluation probes (ai/eval/)"]
    end

    subgraph Bot ["Bots (bot/)"]
        BaseBot["BaseBot (bot/base_bot.py)"]
        Baselines["Random / Heuristic / HeuristicMCTS / Exploratory / Strategic / EventHeavy / Human"]
        BaseBot --> Baselines
    end

    subgraph Tools ["CLIs & shared library (tools/)"]
        TrainRunner["tools/train.py"]
        TourneyRunner["tools/tournament.py"]
        Leaderboard["tools/leaderboard.py, leaderboard_play.py"]
        MatchRunner["tools/play_match.py"]
        SharedLib["tools/lib/"]
        Agents["NeuralAgent / OnnxAgent / searchers (tools/lib/player_agent.py: load_agent)"]
    end

    subgraph Bridge ["Python bindings (bindings/)"]
        Nanobind["nanobind module ts_engine"]
        ActionCodec["Flat ActionEncoder (bindings/action_encoder.py)"]
        VecEnv["Vectorized batch runner wrapper (bindings/ts_env.py)"]
    end

    subgraph CoreEngine ["C++ simulation core (engine/)"]
        Core["ts::Engine (C++20, zero allocation, >2M step/s per core)"]
        State["ts::GameState (<= 4 KB, trivially copyable)"]
        Mask["ts::ActionMask (220-slot flat action space)"]
        Obs["ts::Observation (3,824 floats + optional appended blocks)"]
    end

    Wasm <-.->|same C++, bit-identical games| CoreEngine
    Nanobind <--> CoreEngine
    VecEnv <--> Nanobind
    VecEnv <--> NashPG
    NashPG <--> Models
    Search <--> Nanobind
    Rewards <--> NashPG
    Models --> Agents
    SharedLib <--> Models
```

---

## 2. Directory Structure

```
.
├── CMakeLists.txt              # Root CMake: orchestrates engine/ and bindings/; clang only
├── pyrefly.toml / pytest.ini   # Static typing and test configuration
├── BUGS.md                     # Open defects (TEST-*, CONV-*, BIND-*)
│
├── engine/                     # C++20 simulation engine (engine/AGENTS.md)
│   ├── include/ts/             # Headers: GameState, MicroAction, ActionMask, CachedState, ...
│   ├── src/                    # Rules: state machine, ops, scoring, space race, events/{early,mid,late}_war.cpp
│   └── tests/                  # ts_tests, ts_fuzz, ts_fuzz_events, ts_benchmark
│
├── bindings/                   # nanobind bridge + Python env wrappers (bindings/AGENTS.md)
│   ├── ts_bindings.cpp         # module: ts_engine, VectorizedBatchRunner, BatchedSearch, RolloutBatch
│   ├── batched_search.hpp      # C++ MCTS tree for ai/search/batched_mcts.py
│   ├── rollout_batch.{hpp,cpp} # the rollout root's worlds and playouts, shared with the WebAssembly build
│   ├── playout_labels.{hpp,cpp} # P34's labeller: positions played to the game's end in N worlds, outcomes captured
│   ├── gomp_parallel.hpp       # gomp_parallel_for: the one OpenMP pool, shared with torch
│   ├── state_json.{hpp,cpp}    # display state + save as JSON, shared with the WebAssembly build
│   ├── selftest.hpp            # whole-game digest compiled into both builds (parity check)
│   ├── wasm/ts_engine_wasm.cpp # the engine's C API for the browser (Emscripten, build_web.sh)
│   ├── ts_engine/              # GENERATED stub package; overrides in ts_engine.pyi.pattern
│   ├── action_encoder.py       # flat action <-> MicroAction codec
│   ├── settle.py               # SettleMode: the one rule for advancing past uncontrolled nodes
│   └── ts_env.py               # single and vectorized environments for RL
│
├── ai/
│   ├── models/                 # ladder_net.py (LadderNet, --arch ladder: the current lineage);
│   │                           # coldwar_net_v2.py (V2 + ColdWarNetMLP), coldwar_net.py (V1),
│   │                           # kept so older checkpoints load; grow.py (in-place widening of
│   │                           # the projections and the fusion trunk, --resume-widen, each
│   │                           # side's network alike, --resume-widen-split the size that
│   │                           # separates the copies; the token / sphere / macro growers);
│   │                           # rescale.py (--resume-rescale-norms-from: every Linear a LayerNorm
│   │                           # follows scaled back to its norm in an earlier snapshot, with its
│   │                           # Adam moments -- same function, larger turn per step);
│   │                           # hold_norms.py (--hold-norms: the same layers scaled back to a fixed
│   │                           # norm after every optimiser step, so the learning rate alone sets
│   │                           # how far they turn);
│   │                           # level1.py (P67: a token transformer run once a card play, read
│   │                           # through zero read-ins; --resume-attach-level1 puts it in front of
│   │                           # a trained plain network); token_transformer.py (P66: the token path
│   │                           # itself -- register tokens, the readout, --ladder-token-precision,
│   │                           # chunked and compiled runs of the same function);
│   │                           # head_registry.py (the one list of policy / value heads that muP,
│   │                           # head L2, the head reset, head norms and grow all read, and the
│   │                           # side copies of --ladder-side-heads / --ladder-side-nets: a USSR
│   │                           # copy under ussr_heads. / ussr_net., rows routed by I_AM_US)
│   │                           # record_encoder.py (P65: the turn record's readers -- the modest form's
│   │                           # attention encoder, the bounded form's summary path, the entity scatter
│   │                           # and the GRU; one static record bucket, set_record_bucket)
│   ├── training/               # train.py (CLI behind tools/train.py), nash_pg.py, rollout_buffer.py,
│   │                           # rollout_store.py (--rollouts-per-update K > 1: K rollouts' rows on the
│   │                           # host, read back a chunk at a time by ChunkLoader),
│   │                           # two_level.py (P67: each side's kept level-1 output, its age, the plays
│   │                           # the update recomputes it on; --level1-groups, --level1-skip-unread;
│   │                           # the age's named count, recorded as level1_age_count in metadata.json;
│   │                           # the seat of a frozen opponent with a level 1, the pool's only member),
│   │                           # temperature_pairs.py (P64 --temperature-pairs: per-game (US, USSR)
│   │                           # sampling temperatures; the value heads told the pair; 3c's
│   │                           # --explore-windows, each turn's explorer, and the headline detector),
│   │                           # opponent_pool.py, behavioral_cloning.py, warmup_dataset_loader.py,
│   │                           # human_corpus_dataset.py, search_workers.py, start_pool.py,
│   │                           # restart_pool.py (P48b: restarts from the run's own positions),
│   │                           # afterstate_critic.py (the critic after a decision / around its rolls;
│   │                           # under --per-player-gae it captures every decision's walk, each side's
│   │                           # own last moment being its end-of-rollout bootstrap, v_win and v_vp
│   │                           # alike), training_rng.py
│   │                           # (preserves_training_rng: evaluations and the start-pool harvest leave
│   │                           # the rollout's random streams alone), side_split.py (a side-split
│   │                           # network's compiled update and rollout CUDA graphs split the batch by
│   │                           # side outside the fixed-shape region: one copy per row, not both),
│   │                           # history_rows.py / history_fit.py (P65 step 3: the offline history
│   │                           # comparison's replayed rows and its several-students fit, --mode history-fit), ...
│   ├── rewards/                # reward_calculator.py: perspective-aligned zero-sum reward schemes;
│   │                           # the exploiters' region_reward.py (one region, or every one: P57's
│   │                           # scoring-VP reward), take_reward.py; a `per_side` reward pays each side
│   │                           # its own, which --per-player-gae takes densely, each side's rewards on
│   │                           # its own chain (rollout_buffer._gae_per_player_both)
│   ├── search/                 # rollout_root.py, gumbel_root.py, batched_mcts.py, dmcts.py,
│   │                           # pimcts.py, heuristic_mcts.py; critic_argmax.py (no search: the move
│   │                           # whose position the critic likes best, spec critic:...; margin=<m> keeps
│   │                           # the policy's move unless the critic's is better by m)
│   └── eval/                   # probe suite: calibration, ablations, behaviour, human-corpus agreement, ...
│                               # playout.py (the one batched self-play loop, in the model's own view:
│                               # model_view/make_env/make_runner/Sampler/play_out) and loading.py
│                               # (load_for_eval -> model, features, action view) are what probes build on;
│                               # both refuse a macro-view (P42) network, which no probe supports
│
├── bot/                        # BaseBot and baselines (bot/AGENTS.md)
│
├── web/
│   ├── ui/                     # the browser workbench and the leaderboard page (web/ui/AGENTS.md)
│   ├── server/                 # local files server + replay writer (web/server/AGENTS.md)
│   └── stats_worker/           # Cloudflare Worker + D1: games people played against the models
├── deploy/web/                 # Dockerfile (+ compose, README) deploying the workbench from GitHub
│
├── tools/                      # CLIs (tools/README.md)
│   ├── train.py, tournament.py, play_match.py         # the three unified CLIs (invariant 9)
│   ├── leaderboard.py, leaderboard_play.py           # Elo leaderboard: register, play, fit, show
│   ├── publish_hf.py, export_onnx.py                 # Hugging Face publishing; ONNX export
│   ├── generate_dataset.py, build_human_dataset.py   # demonstration datasets
│   ├── download_ts_replayer.py, fetch_acts_corpus.py # human game corpora
│   ├── inspect_checkpoints.py, behavioral_test.py, annotate_replay.py, ...
│   ├── lib/                    # shared backend: ts_replayer_{parse,convert,hands}.py (corpus conversion),
│   │                           # self_play.py (the replay writer), player_agent.py / player_spec.py,
│   │                           # game_ending.py, batch_tournament.py, parallel_tournament.py,
│   │                           # leaderboard.py, action_view.py, data_root.py, corpus_paths.py,
│   │                           # engine_fingerprint.py (sources -> stale build), engine_behaviour.py
│   │                           # (what the engine does -> leaderboard epoch), checkpoint_utils.py, ...
│   └── scripts/                # check_engine_fresh.sh, launch_flags.py, run_codes.py, watch_run.py,
│                               # build_web.sh, install_emsdk.sh, install_clang_userspace.sh,
│                               # run_asan.sh, check_doc_links.py, cloud/ (remote GPU runs), probes
│
├── tests/                      # pytest, split by what is under test (CLAUDE.md "Tests")
│   ├── conftest.py             # --run-fuzz; ignores tests/differential at collection;
│   │                           # generated_replay_dir, corpus and converted_game fixtures
│   ├── bindings/  engine_logic/  replayer/  training/  web/  docs/  lint/
│   └── differential/           # cross-engine fuzzing vs external/struggler -- WIP, not run (BUGS.md TEST-1)
│
├── leaderboard/                # Elo records: networks.json, players.json, epochs.json, matches/<epoch>.jsonl
│                               # (append-only); ratings are fitted at page build, never committed
├── research/                   # the research record (research/README.md)
├── docs/                       # standalone notes (behavioural test claims, struggler comparison, ...)
├── rules/                      # formal spec the engine implements; Rules_Final.pdf is git-ignored
├── external/struggler/         # reference engine (git submodule) for differential testing
├── data/                       # [GIT IGNORED] checkpoints, replays, datasets, corpora
└── build/, build_san/          # [GIT IGNORED] release and sanitizer builds
```

---

## 3. Workflows

### 3.1 Build, test, type-check

The commands are in `CLAUDE.md` ("Build & environment setup", "Tests & type checking"). For a CUDA
build of PyTorch, install `torch` from pytorch.org first; the rest of `requirements.txt` installs on
top of it.

`tools/scripts/check_engine_fresh.sh` (invariant 13) hashes the `engine/` and `bindings/` sources
and compares them with the stamp written beside the built module: exit 0 when they match, rebuild
and exit **1** when not, so a chained command stops. It hashes content rather than comparing mtimes
because a branch checkout rewrites mtimes without changing anything. The CLIs and analysis scripts
that produce numbers from the engine also call `tools.lib.engine_fingerprint.require_fresh()` after
parsing their arguments, so a stale or unstamped build exits non-zero even when launched without
the script.

### 3.2 Training

```mermaid
graph TD
    subgraph Phase0 ["Optional: supervised BC warmup (not used by the ladder)"]
        Demonstrations["Demonstration dataset (rebuild after every engine change)"]
        Streamer["WarmupDataset.stream_batches (bounded memory)"]
        Demonstrations --> Streamer --> WarmupModel["warmup checkpoint"]
    end

    subgraph Phase1 ["RL: vectorized NashPG (tools/train.py)"]
        VecEnv["C++ VectorizedBatchRunner (--num-envs 512)"]
        ActiveNet["Active policy π_θ"]
        Pool["Optional opponent pool (off in the flagship pure self-play, --opponent-frac 0; when used, the full 30% pool -- invariant 14)"]
        RefNet["Frozen reference π_ref (KL anchor)"]
        Rollout["RolloutBuffer (envs × 128 steps)"]
        GAE["Alternating zero-sum GAE (λ=0.98, γ=1.0)"]
        NashLoss["PPO loss + η·D_KL(π_θ || π_ref) - c_ent·H(π_θ)"]
        ActiveNet <--> VecEnv
        Pool -.->|optional| VecEnv
        VecEnv --> Rollout --> GAE --> NashLoss --> ActiveNet
        ActiveNet -.->|periodic snapshot| RefNet
    end

    subgraph Phase2 ["Evaluation"]
        Snapshots["snapshot_<N>steps.pt every --snapshot-every-steps"]
        LiveEval["Live evals vs heuristic / random / given checkpoints"]
        Leaderboard["Leaderboard (tools/leaderboard_play.py) / tournaments (tools/tournament.py)"]
        Snapshots --> LiveEval
        Snapshots --> Leaderboard
    end

    WarmupModel -.-> ActiveNet
    ActiveNet --> Snapshots
```

How to launch: `CLAUDE.md` ("Running training ..."): derive the flags from a healthy run with
`tools/scripts/launch_flags.py`, never from a template (invariant 15). Two A/B rules: every budget
is in env steps (there is no wall-clock flag, since steps/sec depends on the policy), and both arms
must share `--train-steps` **and** `--pool-every-steps`, which sets how fast the opponent pool grows.
`--snapshot-every-steps` is reporting only: evaluation restores the RNG streams it draws from.
`--snapshot-eval-every-steps N` evaluates only at the first snapshot at or past each multiple of N
(`tools/README.md`); snapshots, resume states and the pool keep their own intervals.
Training pools reject members whose observation feature bits differ from the learner's, including
equal-width feature sets and newly added league members. One exception (owner, 2026-11-17): fixed
`--opponent-checkpoints` with no self pool that differ from the learner in *rule* bits only
(`ts.OBS_FEATURES_RULES`: no width, no observation content), with `--opponent-lock-side` and
`--opponent-frac 1.0` -- the opponent's seat plays its own rules, as in a tournament (an E8
network exploited by an E8.1 learner). Under `--per-player-gae --update-learner-rows-only` it may differ in
*observation* bits too (2026-11-28, the J1 / B6 exploiters of R185: 0x4 / 0xc against 0x380c): the runner builds every
row in the set of the seat it is read for, so each network reads its own view, and those two flags guarantee no
learner target reads the learner's critic at the opponent's rows (`OpponentPool.opponent_own_view`; NashPGTrainer
refuses it otherwise, and `seat_env` re-reads the first step's rows after the env is re-seated).
**Games at pairs of temperatures** (P64, `--temperature-pairs`, 2026-12-07): each game draws a (US, USSR) pair of
sampling temperatures by share when it starts (torch's CPU stream) and keeps it; a row stores its decider's temperature
and the log-probability at it, and the update reads each row's policy and pi_ref at that temperature (surrogate, KL
stop, KL to pi_ref) while the zero-avoiding term, the entropy bonus and the logit terms stay at temperature 1. The
critic is told the pair: LadderNet's `ValueTempInputs` adds (1 - own, 1 - opponent's) temperature to the win and VP
heads' first layers through zero-initialised weights; callers give a row's inputs as two columns after the observation
(`with_value_inputs`, stripped to a contiguous copy before the trunk), and a row without them is read at the network's
recorded play pair (`value_temp.play`, the run's sharp pair -- each seat's lowest temperature). Not an observation bit
and not the engine. A resume grows the inputs onto a state without them (same logits and values); "1.0,1.0:1" is
today's training bit for bit (`tests/training/test_temperature_pairs.py`). `--zero-avoid-temp1-only` (2026-12-08) puts
the zero-avoiding term on the rows sampled at temperature exactly 1 only, its mean over them (each side's): R220 had it
on every row, and on rows sampled at 0.3 it lifted rare moves the surrogate almost never saw, so the logits flattened.
**Exploring windows** (P64 change 3c, `--explore-windows`, 2026-12-08): every move sampled at 0.3, except that each
turn draws its explorer (nobody / US / USSR, a third each) whose moves that turn sample at 1; headline card choices at 1
for both seats (`--explore-headline t1`, found from the observation and mask by `headline_choice_rows`, held to the
rollout root's `is_headline_choice`). Built on the pairs' plumbing: the three draws are three pairs, redrawn at each
turn's pre-deal park (the turn boundary; it needs `--predeal-value-coef`) instead of once a game, so a row's value
inputs say who explores this turn (the pre-deal row the next turn's) and the play pair is nobody's. With
`--policy-temp1-only` the policy terms (surrogate, KL to pi_ref, the KL stop's measurement, zero-avoid, entropy bonus)
read only the rows sampled at 1, each side's mean over its own, the advantages normalised over them; the critic every
row (`tests/training/test_explore_windows.py`). `--explore-cut` (part 2, owner 2026-12-08) cuts every return at each turn
boundary that does not end the game -- the row of the move ending the turn, where the pre-deal park is filed -- and
continues each side's chain from its pre-deal win / VP value at nobody's inputs (0.7, 0.7), read by the rollout
network in a few batches after the rollout's last step (one host copy a rollout, not a forward a step: 2026-12-09),
whatever the next turn's draw: `ts.gae_per_player` / `ts.vp_returns_per_player`'s `cut_boot`, and the afterstate rows'
targets (`next_decision_targets`' `cut_boot`); the pre-deal rows keep the next turn's first return, itself cut at that
turn's end (`tests/training/test_explore_cut.py`).
**One iteration is one update.** By default it collects one rollout (`--num-envs` x `--buffer-size` steps) and
updates on it. `--rollouts-per-update K` (P61, 2026-12-01) collects K consecutive rollouts from the same games under the
frozen networks first -- each GAE'd exactly as a single rollout, its rows then copied to the host
(`ai/training/rollout_store.py`; the last one's observations stay in the device buffer) -- normalises the advantages
over all K rollouts' rows, and takes K = 1's number of optimiser steps, each on K x `--batch-size` rows accumulated
over K chunks with every mean, filter threshold and KL-stop decision taken over the whole K-chunk minibatch (`StepDen`
in `nash_pg.py`; `tests/training/test_rollouts_per_update.py` holds the accumulated gradient to the one-minibatch
gradient). Everything counted in iterations then counts updates (metrics rows, the fixed-probe entropy interval, the
reference-refresh check); everything counted in env steps (`--ref-update-freq`, snapshots, SWA windows, the resume
grid, the pool cadence, the lr schedule) is unchanged, so a run scales `--ref-update-freq` by K itself to keep the
reference at the same number of optimiser steps.
**The rollout's fast host copies** (2026-12-11, the trainer profile's A1 / A3 / A4; `ai/training/host_copies.py`):
on CUDA the rollout copies the runner's page-locked observation / mask buffers asynchronously (the next step's copy
issued right after `env.step`, guarded by a CUDA event waited on before the next `env.step`), stages the small per-step
arrays in one copy and reads back once a step; a resumed run's Adam steps go back on the host (`steps_to_host`, A5).
Every stored row and every update is the plain path's bit for bit, and `--no-fast-host-copies` gives the plain path,
which is the old code. **It runs only for allow-listed configurations** (`ai/training/fast_host_allowlist.py`): each
rollout feature at the value it was checked at (the base recipe's) and no trainer attribute the list has not reviewed,
so a new feature takes the plain path until someone checks it against the rule there (nothing between one step's
`env.step` and the next may rewrite the runner's buffers or read on the host what the fast path reads elsewhere) and
adds it deliberately. **`tests/training/test_host_copies.py` is part of the acceptance of any change to the rollout or
the runner**: most of it needs a GPU, so the routine suite (CUDA hidden) skips it -- run it on the GPU, one pytest at a
time. **Dropped (owner, 2026-12-11): one-byte observation codes for the trainer (A2).** With A1 the observation copy is
already off the critical path: removing the step observations' transfer altogether saved at most 0.016-0.036 s a
rollout (contended A/B, rollout 0.872 -> 0.856 s mean, 0.897 -> 0.860 s median), while coding them cost 0.31 ms a
step (~0.04 s an iteration) of CPU on the critical path. The runner code getters and their bit-for-bit tests are parked,
unmerged, on branch `train-speed-a2` @ 7c28cf2 -- do not rebuild it for speed.
**The overlapped rollout** (B1, `--overlap-rollout`, owner 2026-12-14; `ai/training/overlap.py`): rollout k+1 is
collected on the main thread -- by the actor, a frozen copy of the learner's weights from before update k, on its own
high-priority CUDA stream, sampling from its own generator -- while update k runs on one persistent worker thread on
the rollout collected during update k-1, so every update trains on data exactly one update stale (the PPO ratio against
the stored behaviour log-probabilities; values, GAE and the afterstate / pre-deal targets from that rollout's critic).
What the update reads from the rollout -- the buffer (copied for it), the afterstate and pre-deal rows -- and the
`active_net` the rollout acts with are `PhaseScoped` trainer attributes, which a thread may hold its own value of; every
other option is on an allow-list at the base recipe's value (`overlap.SAFE` and the fast host path's `REVIEWED`
attributes) and anything else is refused. No CUDA graph is captured while both run (`graphed_forward.forbid_captures`):
**the first attempt's intermittent "capture/reset" failures** (branch `wip/overlap-rollout`, 104d464) came from its
second rollout buffer capturing its GAE graph (`RolloutBuffer._gae_backward_graphed`, default "global" capture mode) in
the rollout thread while the update ran, where any sync or `cudaMalloc` of the update thread breaks the capture. The
threaded run equals its two phases run one after the other in either order, and its rollouts equal the pre-update
learner's own collection, bit for bit (`tests/training/test_overlap_rollout.py`; on the GPU
`tests/training/test_overlap_rollout_gpu.py` and `tools/scripts/overlap_soak.py`, run alone). `step_flat_all` releases
the GIL for it. Off: today's iteration bit for bit. **Off by default and not adopted** (R227, 2026-12: 43.2% at equal
steps after 1,600M, under the arm's own bar of 45%); the flag is kept.
Every `training_metrics.jsonl` metric is mirrored to `<run-dir>/tb` for TensorBoard
(`.venv/bin/python -m tensorboard.main --logdir <run-dir>/tb`; `--no-tensorboard` to skip).
How to run and rate an arm, and how to record it: `research/method/running_experiments.md`,
`research/method/bookkeeping.md`.

### 3.3 The web workbench

`tools/scripts/build_web.sh`, then `PYTHONPATH=.:build/release .venv/bin/python -m web.server.main
--port 8000` and open `http://localhost:8000/`. Everything runs in the page: watching replays (with
the model's policy and critic per step when traced), playing either side to test the engine (forced
dice, debug overrides, undo, export), analysing positions with a model (local checkpoint exported
to ONNX, a Hugging Face repo, or a dropped `.onnx`; policy argmax or the rollout root), and playing
one side against the model with the other side's private information hidden. The address bar is
the share link. **The page restates no rule:** legal targets are the engine's mask, region scores
are the engine's scoring (`ts_region_scores_json`), and every enum, card id and table it names
comes from the engine's layout export (`web/ui/src/engine/layout.ts`). The page and the
leaderboard support English and Simplified Chinese (i18next, `web/ui/src/i18n/`): messages are readable
ids in an English JSON catalog that a language's catalog mirrors, and only what is shown is
translated -- engine names, saves, replays, links and the stats record stay as they are. Details:
[`web/ui/AGENTS.md`](web/ui/AGENTS.md). Deployment: GitHub Pages with no
server (`.github/workflows/pages.yml`), or `deploy/web/Dockerfile` (`deploy/web/README.md`).

A finished game can be submitted to the **stats database** with the player's Playdek login and
rating: the page sends the game's compact record (seed, steps, who made each move and under which
settings, the build's commit) to a Cloudflare Worker that keeps it in D1
([`web/stats_worker/README.md`](web/stats_worker/README.md)). The page is the only writer; nothing
is hosted here. `tools/game_stats.py` exports the table, re-drives each game in the engine with each side
seated as the page seated it (a model's rule bits from its checkpoint, a person's from the build), and
fits each model player's rating on Playdek's scale from the clean games
([`tools/README.md`](tools/README.md) §2d).

A game between people on **twilightstruggle.app** (the site built on this engine) comes as its TSN
export. `tools/tsn_to_replay.py` (`tools/lib/tsn.py`) re-drives the file's own decision stream -- the
seed, every move and the RNG key the site re-seeded with before it -- both seats under the person
rules, checks every line of the notation against the result (hands, cards, dice, influence, draws, VP,
DEFCON, the Result tag) and writes a `.tslog.json` ([`tools/README.md`](tools/README.md) §2e).

### 3.4 CLIs

The three unified CLIs are `tools/train.py`, `tools/tournament.py` (two models: a head-to-head with
loss causes; more or a directory: a round robin with Bradley-Terry Elo) and `tools/play_match.py`
(any two agents, `--us human` for terminal play, `.tslog.json` replays). The human corpus is
downloaded by `tools/download_ts_replayer.py` and converted, verified entry by entry against the
log's own boards, by `tools/lib/ts_replayer_*.py`; every game converts in full. Everything else,
with flags: [`tools/README.md`](tools/README.md).

---

## 4. Key Maintenance Invariants for Agents

Numbered as in `CLAUDE.md`.

1. **Zero heap allocations in the engine core.** `ts::GameState` stays trivially copyable
   (`std::is_trivially_copyable_v<GameState>`) and within 4 KB, so states copy as bytes in search
   and batches.
2. **One flat action space.** Every policy head and mask uses the flat space of
   `bindings.ActionEncoder` / `ActionMask::generate_flat_mask_212` (220 slots since P17; the name is
   historical). The E4.1 merged-influence view (P23) is not a second encoding: same slots, composed
   actions *defined* as the E4 steps they name. P42's macro view is not one either: slots 220..303
   (304 wide in all) are "until control in country c", *defined* as the one-point steps they expand into,
   and a base network's 220 logits are padded to the mask. A checkpoint's view is read from its run directory
   (`tools/lib/action_view.py`; the macro view also from its weights, a 304-wide policy), and every harness builds
   masks in the deciding agent's view. `tools/train.py --macro-influence --resume <base state>` grows a base network
   into it in place (`ai/models/grow.py`: new rows at bias -12, every base logit unchanged).
3. **NashPG reference regularization.** The active policy is regularized against a frozen snapshot
   π_ref with fixed η; the reference update is never coupled to the active policy's gradient step,
   which is what keeps the dynamics from cycling.
4. **Deterministic PRNG.** All simulation randomness uses `state.rng_state` with SplitMix64
   (`ts::Prng`), so any game replays bit for bit from its seed. An Event's random card pick goes through
   `chance::pick` (`engine/include/ts/chance.hpp`), which always draws from it; a harness may name the
   index only through `ScopedPickHook`, a guard around one step (keyedev's; `engine/AGENTS.md` §31).
5. **Strict type annotations.** All Python is annotated (`TypedDict`s in
   `web/server/replay_types.py` for every serialized structure), and after any Python change
   `.venv/bin/pyrefly check ai tools tests web bindings` returns 0 errors — with explicit paths,
   since a bare run can match zero files and pass.
6. **One replay writer.** All self-play and `.tslog.json` recording goes through
   `tools.lib.self_play.generate_self_play_replay`, so every replay follows `ReplayLogDict`. A step
   may carry a **trace** (`policy` before the move, `critic` after it; `ai/eval/policy_readout.py`,
   `web/server/AGENTS.md`). Two rules hold for any writer: **recording a belief must not change
   what is played** (`read_policy` consumes the torch RNG exactly as `sample_action`;
   `tests/training/test_policy_readout.py`, `test_replay_trace.py`), and **every reader treats the
   trace blocks as optional**.
7. **Checkpoint directories are named from the run name.** `tools/train.py --run-name
   E<n>-A<n>-R<n>[-V<n>]-S<n>[@<step>M+<changes>]` builds `<name>_<date>_<time>` and records the name in
   `metadata.json` (`research/method/run_nomenclature.md`; the A/R codes are
   `research/architectures_and_recipes.md`); `tools/scripts/run_codes.py --run <dir>` checks the
   name against the recorded flags. An unchanged continuation (`--resume` of the run's own
   directory under the same name) writes into that directory and records the leg under `legs`.
   Directories from before 2026-10-07 keep their old names (`research/run_name_map.md`). No step
   count in the name: one directory holds a lineage's every budget. `run_<arch>_<date>_<time>` is
   the fallback for smoke runs outside a lineage. Ad-hoc names are forbidden because they do not
   say which engine or seed produced the run.
8. **Bounded dataset streaming.** Demonstration data is read with `WarmupDataset.stream_batches` /
   `stream_transitions`, never loaded whole into memory, which would exhaust RAM on
   multi-million-transition sets.
9. **No ad-hoc scripts.** Never write one-off code to run behavioural cloning, training,
   tournaments or matches: training (BC warmup or RL) is `tools/train.py`, evaluation is
   `tools/tournament.py` (or the leaderboard CLIs), matches and replays are `tools/play_match.py`.
10. **Commit and record before training.** Commit the code locally first (never push), and pass
    `tools/train.py --description "..."`, which writes the commit hash, mode and description into
    the run's `metadata.json`, so every run can be traced to its code.
11. **Never change the C++ engine (`engine/`) without the owner's prior approval**, without
    exception: an engine change moves the decision stream under every checkpoint and dataset.
12. **Human replay conversion is never approximated.** The corpus trains a model of how people
    play, so a decision the log does not determine is never invented, defaulted or filled by a
    heuristic: it is a failure to diagnose. The same holds for the engine: report a "safety net"
    fallback instead of relying on it, and fail loudly. The two approved, narrow exceptions are the
    cards Our Man in Tehran looks at, and the individually diagnosed log errors in `_KNOWN_SCORE` /
    `_LOG_MISCOUNTED` / `_INVALID_PLAYS` (`tools/lib/ts_replayer_convert.py`). Cite the exact
    replay, turn and action round for a mismatch, and propose engine fixes rather than making them.
13. **Never measure against a stale engine.** Every artifact — checkpoint, dataset, Elo anchor,
    diagnostic, converted replay — is relative to the engine that produced it. Run
    `tools/scripts/check_engine_fresh.sh` first, and treat anything measured before a rebuild as a
    different game until re-taken. Both failure modes are silent: `(seed, actions)` datasets
    truncate each game at its first newly-illegal action (biasing what remains toward openings),
    and old checkpoints keep loading and running.
14. **No opponent pool is the flagship recipe; a pool, when used, is the full pool** (`--opponent-frac 0.3
    --opponent-self-pool --opponent-pool-size 12`). Without one, E3 and E4 runs lost a seat and the critic's
    skill twice (`research/archive/E3_ladder/log/P15_X4b_collapse_is_pool_starvation.md`,
    `research/log/E4_pool_starvation_recurrence.md`); P47 found the E3 spread pool biased at 11-14B steps, and B6
    (R132, `--opponent-frac 0` from scratch) trained cleanly and ahead of the pooled control
    (`research/plans/P47_pool_composition.md`). Since 2026-11-15 the owner's flagship line (R132, R139, R155,
    R164-R171) is pure self-play; dropping the pool from a recipe that has one is the owner's call. The pool,
    the restart pool and the start pool are unmaintained since: the combinations the 2026-11-22 audit found
    corrupting silently refuse or warn, and `TODO(pool)` marks what must be fixed before one is used again.
15. **Derive a launch command from a healthy run** with `tools/scripts/launch_flags.py <reference>
    --diff <yours>`, before and after launching; four lineage-critical flags drifted when copied
    from templates (`research/findings/training/e4_architecture_discontinuity.md`).

Also the owner's: **never change the observation without asking** (`CLAUDE.md` "Architecture",
`engine/AGENTS.md` §6a, which lists every `obs_features` bit; bit 16 `coup_loss_slot` (2026-12-09, a default
of new runs) reads board slot 7 as the coup plays it -- Nuclear Subs and the Cuban Missile Crisis included,
`engine/AGENTS.md` §28; since 2026-12-15 `honest_context`'s global 86, "may the mover stop or pass", is the decider's
alone in every network's view, and bit 18 `leaky_stop` only reproduces the earlier view, `engine/AGENTS.md` §30). And: **a per-side network's two sides are two independent models** (owner, 2026-11-26):
no searcher reads one side's critic for the other side's decisions. Each side's moves come from its own network
(every row is observed from its decider's side); the rollout root reads leaves with the mover's critic
(`leaf=mover` / `own`; `leaf=decider` is refused), a tree search values every node with the searching side's
critic (`value_side="searcher"`, player ids `value=searcher`; `value=mover` is refused), and one side's network
alone is refused by every searcher (`tools/lib/side_nets.refuse_side_only`). `tools/README.md` §2b.

### Test data that is not in the repository

The replay and checkpoint trees under `data/` are git-ignored, so **no test may assume either holds
anything**, and none may skip when its input is missing: a skipping check passes everywhere while
verifying nothing, this repository's most repeated bug. Use the `generated_replay_dir` fixture
(`tests/conftest.py`): it writes a replay with `generate_self_play_replay` (an untrained network if
no checkpoint) into a temp dir and points the server at it through `TS_REPLAYS_DIR`, in about a
second. Schema changes are caught by `tests/bindings/replay_schema.golden.json`, regenerated
deliberately with `PYTHONPATH=.:build/release .venv/bin/python tests/bindings/test_replay_schema_golden.py`.
For workbench replays during development, generate them:
`PYTHONPATH=.:build/release .venv/bin/python tools/play_match.py --us heuristic --ussr strategic --game-id scratch`.

---

## 5. Run Test Suites

Which groups to run for which change, the commands, the human corpus the replayer tests need, and
the pyrefly and differential-suite rules are in `CLAUDE.md` ("Tests & type checking"). In short:
pick the groups by what you touched; never run the whole of `tests/web` for AI or tools changes;
a missing corpus fails rather than skips; `tests/differential/` is not run. The `converted_game`
session fixture (`tests/conftest.py`) memoizes `convert_game` by replay id for tests that want it.

---

## 6. Keep Documentation Synchronized

`engine/AGENTS.md`, `bindings/AGENTS.md`, `bot/AGENTS.md`, `web/server/AGENTS.md` and
`web/ui/AGENTS.md` each require their own file **and this one** to be updated when behaviour in
that directory changes; this file carries the same duty in reverse. A change to an interface, an
invariant, a CLI flag or a directory's contents is not finished until the documentation says so in
the same change. `README.md` and `CLAUDE.md` are published, so what they claim must be true of the
code as it stands, with experiment history and private artifacts left out.
