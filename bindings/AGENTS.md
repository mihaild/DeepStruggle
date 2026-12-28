# Python Bindings & Environment Wrappers (`bindings/`)

The Python extension module `ts_engine` (built with **nanobind**), the WebAssembly entry point, and
the environment wrappers and action codec that bridge the C++20 core with Python. Section numbers
are cited from elsewhere; keep them.

---

## 1. File Overview

- [`CMakeLists.txt`](CMakeLists.txt): the nanobind module target, linked against `ts_engine_core`
  (under `emcmake` it builds `ts_engine_wasm` instead).
- [`ts_bindings.cpp`](ts_bindings.cpp): the module definition. Exposes:
  - Enums: `Player`, `Phase`, `DecisionType`, `Resolution`, `TimingBranch`, `OpMode`, `CardLocation`, `WarEra`, `Region`, `RegionalStatus`, `RollType`.
  - Structs: `MicroAction`, `CountryState`, `DecisionContext`, `GameState` (`raw_bytes()` for exact equality tests).
  - Engine API: `init_game()`, `step()`, `step_flat()`, `try_step()`, `try_step_flat()`,
    `auto_advance_step()`, `is_terminal()`, `get_terminal_utility()`, `get_legal_action_mask()`,
    `get_flat_action_mask()`, `get_legal_action_indices()`, and the held-scoring predicates.
  - RL: `extract_observation()`, `decode_flat_action()`, `encode_micro_action()`, `ActionMask`,
    `VectorizedBatchRunner` (contiguous multi-game simulation). `decode_flat_action` raises
    `ValueError` outside the flat space and `encode_micro_action` for a MicroAction no slot encodes
    (the engine returns NONE / -1 there; nothing is aliased to CONFIRM_DONE). The slots themselves
    are exported as `ts.FLAT_*` (`FLAT_CARD`, `FLAT_RESOLUTION`, ..., `FLAT_ACTION_SPACE_SIZE`), and
    `bindings/action_encoder.py` reads them rather than keeping a copy.
  - **Fail loudly at the boundary** (2026-10-28): `ts.anomalies_reported()` counts this thread's
    engine anomalies (a caller that must not continue past one checks it around a step);
    `state_from_save_dict/json` refuse out-of-range enums, DEFCON, VP, turn, tracks and card
    locations (a save that round-trips is not therefore a position; `action_round` runs to 9,
    which is the turn's cleanup after a US eighth round, not a round); the rollout entry points
    (`RolloutBatch.step/set_leaf_values`, the playout labeller's `step`, `rollout_candidates`,
    `rollout_decide`) refuse NaN; `VectorizedBatchRunner.reset_game` raises on a bad index;
    the runner's views (`get_observations`, `get_action_masks`, `get_predeal`, `get_step_track_vp`) own
    their storage, so neither dropping the runner nor a reallocation (`set_obs_features` widening the
    rows, `set_capture_*`) leaves one reading freed memory -- an old view goes stale instead (audit
    S-10, 2026-11-22); `BatchedSearch.set_buffers` keeps the arrays it is given alive, and keeps its
    own buffers when a view of them was handed out; `GameState.ctx_stack_depth` is read-only (ctx()
    indexes the 6-frame stack with it; S-12). A `BatchedSearch` node expanded with an
    empty mask is reported as an anomaly before being valued 0.
  - **The merged-influence view** (P23 / E4.1, [`engine/AGENTS.md`](../engine/AGENTS.md) §4):
    `merged_influence=False` on `get_flat_action_mask`, `ActionMask.generate_flat_mask`,
    `Engine.step_flat` / `try_step_flat`, plus `ActionMask.is_merged_influence_action(state, idx)`.
    The runner holds the view **per env and side** (`set_merged_influence(us, ussr)`,
    `set_merged_influence_env(i, us, ussr)`) because a tournament can seat an E4 and an E4.1 agent in
    one game; its cached mask is built for whoever decides next. Off everywhere by default (exactly
    E4); `TsVectorizedEnv` keeps the flags across `reset_all(base_seed)`.
  - **The macro view** (P42, [`engine/AGENTS.md`](../engine/AGENTS.md) §4): `macro_influence=False` beside
    `merged_influence` on the same calls, `ActionMask.is_macro_action`, `FLAT_BASE_SIZE` (220) and `FLAT_MACRO_NODE`.
    Every mask is **304** wide (`ActionEncoder.FLAT_ACTION_SIZE`; `BASE_ACTION_SIZE` is 220); a base network still
    outputs 220 logits and `pad_to_mask` fills the rest with the mask's fill, so base checkpoints run unchanged.
    The other way round, a 220-wide mask given to a macro network is padded with False (`pad_mask`, audit M-7).
    Stored dataset masks stay 220 bits. The runner's per-env, per-side view is an int (0 E4, 1 merged, 2 macro):
    `set_action_views(us, ussr)` / `set_action_views_env(i, us, ussr)`; `set_merged_influence*` remain as wrappers.
  - **Game seeds** (`TsVectorizedEnv`): `base_seed` seeds each env's first game; every later game's seed comes
    from `next_game_seed()` -- the env's own generator when it was built with `game_seed` (training passes
    `--seed-env`; `game_rng_state` / `set_game_rng_state` carry it through a resume), else the global numpy RNG,
    as every evaluation tool still uses.
  - **Reward hooks around a step** (`TsVectorizedEnv.step`; 2026-11-27): a reward calculator with
    `before_step(runner)` is called with the runner just before `step_flat_all`, while the cached observations still
    hold the positions about to be played (the take-battleground exploiter, `ai/rewards/take_reward.py`, reads each
    env's control there and again after the step); one with `episode_stats(env)` adds its per-game record to the
    finished game's `completed_episodes` entry. Calculators without them are untouched. A calculator with
    `per_side = True` (P57, 2026-11-27) is asked `compute_side_rewards(...)` instead of `compute_step_rewards`: (2, N),
    each side's own reward; `info["side_rewards"]` carries it and the returned `rewards` are the mover's own.
  - **Holding a game** (`TsVectorizedEnv.step(actions, hold=)`, P40 Arm S's searched opponent): a held env is
    sent a card slot its mask refuses, which `StateMachine::step` rejects before touching the game (by the mask
    at a card choice, by the decision-type check elsewhere): the observation, RNG and mask are unchanged and only
    the display-only last-roll record is cleared, as every step clears it. A held env the engine accepts raises;
    its reward is 0, it is never done, and the step is not counted in its episode length. Python only.
  - **Page-locked runner buffers** (`TsVectorizedEnv.host_pins`, 2026-12-11): the trainer page-locks the runner's
    observation and mask buffers in place (`cudaHostRegister`, ai/training/host_copies.PinnedHostArrays) so its
    copies of them are asynchronous. The views `get_observations()` / `get_action_masks()` hand out do not keep the
    runner alive and its buffers move when the feature set changes, so the env releases the registration
    (`release_host_pins()`) before `set_obs_features`, before `reset_all(base_seed)` replaces the runner, and in
    `__del__`; the trainer registers the buffers again where they then are. Python only.
  - **Observation feature blocks** ([`engine/AGENTS.md`](../engine/AGENTS.md) §6a):
    `extract_observation_features(state, perspective, features)` — the base plus the requested
    `OBS_FEATURE_*` blocks; `features` has no default and unknown bits raise. `obs_size_for(features)`
    is the width, `OBS_FEATURES_ALL` every known bit. The runner holds a set per env and side
    (`set_obs_features(us, ussr)`, `set_obs_features_env(i, us, ussr)`), writes each row in its
    decider's set and zero-pads to the widest (`obs_width`); `TsVectorizedEnv.set_obs_features`
    keeps the sets across `reset_all`, and `ts_env.model_obs_features(model)` reads a model's set
    from its weights.
  - **Rule bits** ([`engine/AGENTS.md`](../engine/AGENTS.md) §19): an `obs_features` bit in
    `OBS_FEATURES_RULES` (`OBS_FEATURE_OPP_EVENT_GATED`, ENG-9; `OBS_FEATURE_CANONICAL_FIRST` /
    `OBS_FEATURE_CANONICAL_LAST`, `OBS_FEATURE_CANONICAL_LEARNED`, P43, §21 -- every placement run in
    non-decreasing country rank; for LEARNED the rank is the deciding network's own priority, which the harness
    gives at each run's first decision: `GameState.run_priority_wanted()` / `set_run_priority(ranks)`, and per
    env `VectorizedBatchRunner.priority_wanted()` / `set_run_priority(env, ranks)`; `ts_env.give_run_priorities`,
    `give_state_priority` and `TsVectorizedEnv.give_run_priorities` do it from logits, and the trainer, the match
    runner and `NeuralAgent` call them; searches, ONNX agents and the page refuse a LEARNED network for now) is the rule a seat plays, held
    per seat in the state (`GameState.seat_obs_features(player, features)`, `seat_plays_rule`); an
    unseated side plays the rule from before every bit. **A seat plays the rule bits of the feature
    set it is observed in**: the runner seats both sides of an env from its per-side sets
    (construction, `set_obs_features`, `reset_game`, `set_state`), and
    `ts_env.legal_mask(state, merged_influence, features)` seats the decider (`None`: nobody, for a
    caller listing a position's actions). **A search plays both sides of its tree under its network's
    rules**, whatever the real opponent plays: `BatchedSearch.reset` and `RolloutBatch.add` seat both
    sides of their root copies, and the Python trees (`batched_mcts`, `pimcts`, the Gumbel root) call
    `ts_env.seat_tree`; `seat_decider` seats the real position's decider. `(seed, actions)` datasets
    record `us_obs_features` / `ussr_obs_features`, which `WarmupDataset` seats (absent: 0). The wasm
    build exports `ts_seat_obs_features`, `ts_seat_rules` and `ts_obs_features_rules`, the rules a
    person plays: `OBS_FEATURES_PERSON_RULES`, every rule bit but the canonical orders
    (`OBS_FEATURE_OPP_EVENT_GATED`, and `OBS_FEATURE_OWN_EVENT_GATED`, a person's rule with no training name,
    [`engine/AGENTS.md`](../engine/AGENTS.md) §22). `OBS_FEATURE_ALWAYS_ASK_DISCARD` (bit 10) is retired
    (2026-12-14: every seat is asked its questions) and kept reserved: accepted by `seat_obs_features`, a no-op.
    `OBS_FEATURE_UNCAPPED_DEFICIT` (bit 11), `OBS_FEATURE_HONEST_CONTEXT` (bit 12) and `OBS_FEATURE_RELATIVE_EFFECTS`
    (bit 13, with `OBS_RELATIVE_EFFECT_PAIRS`, `OBS_RELATIVE_ATTEMPT_BITS`, `OBS_GLOBAL_EFFECT_BITS`), all 2026-11-26,
    are observation bits of no width, not rules: base board slots 24-25 without their cap; the decision-context slots
    80-82, 86, 87 as the state says; the effect bits in the observer's frame ([`engine/AGENTS.md`](../engine/AGENTS.md) §6a). The runner and the
    wasm page observe each seat in its own model's set, so a model with it plays one without it; a training pool
    still refuses an opponent whose observation bits differ from the learner's (`OpponentPool`).
    `OBS_FEATURE_OWN_KNOWN` (bit 15, P60, owner 2026-11-30) is an observation bit of no width: card slot 2
    (`KNOWN_OPPONENT_HAND`) also on the reader's own cards whose holder is public, so such a row carries both
    ([`engine/AGENTS.md`](../engine/AGENTS.md) §26); `hypothesis_rows` / `place_hand` need nothing new, since the hands
    they deal are the hidden cards.
    `OBS_FEATURE_COUP_LOSS_SLOT` (bit 16, owner 2026-12-09) is an observation bit of no width: board slot 7 ("a coup
    here loses the game") is `Operations::coup_loses_game` among the coups the mover may make now (at its own coup-target
    choice only the targets it offers, `ActionMask::coup_choice_targets`) -- an unpaid Cuban Missile Crisis against the
    mover marks every one, otherwise a DEFCON-lowering coup at DEFCON <= 2 (Nuclear Subs spares the US's); clear, the slot
    every network before 2026-12-07 read ([`engine/AGENTS.md`](../engine/AGENTS.md) §28). The wasm page exports it by
    name with the other bits and observes each model in its own recorded set.
    **HONEST_CONTEXT's global 86 is the decider's alone** (owner, 2026-12-15; [`engine/AGENTS.md`](../engine/AGENTS.md)
    §30): every path here that reads a side that is not deciding -- the runner's afterstate rows (`keep_afterstate`) and roll-outcome
    faces, `RolloutBatch::fill_leaves` / `fill_leaves_codes` (the leaf side is the root mover), `BatchedSearch`'s
    searcher rows, `hypothesis_rows` -- reads 0 there, through `extract_observation_features`, with no change of its
    own (without HONEST_CONTEXT the slot is the frame's own flag, the same in every view, and unchanged).
    `OBS_FEATURE_LEAKY_STOP` (bit 18, no width) is the OFF switch: the decider's value in every view, as before the
    gate. `RolloutBatch.leaf_stop_counts()` -> `(leaves, non_decider, parts)` counts, over the rows valued as
    leaves, those read from a side not deciding and those of them whose global 86 the decider reads as 1 -- the leaves
    the switch changes, whichever way the batch is set (`RolloutRoot.leaf_stop` sums them; `tools/tournament.py`
    prints and records them as `leaf_stop`).
    `OBS_FEATURE_LAST_PLAY` (bit 14, P59, owner 2026-11-29) is a block of 176 floats, the opponent's last completed
    card play ([`engine/AGENTS.md`](../engine/AGENTS.md) §6a, §25), with its offsets `OBS_LAST_PLAY_*` (inside the block)
    and `OBS_LAST_PLAY_WIDTH`. `GameState.last_play_record(player)` reads a side's record (card, use as
    `PLAY_USE_*`, turn, `own_delta` / `other_delta` over the 84 countries), `set_last_play_record(...)` writes one (for
    a position not driven through its plays), `open_play_owner` names the play in progress. The save
    (`to_save_json`) carries `last_play` / `open_play` once there is a play, and a save without them loads with none;
    `to_dict()` carries `last_play.US/USSR` (card_id, use, turn, `changes` as `[country, own, other]`).
    `VectorizedBatchRunner.get_opponent_targets_into(choices, hands)` writes, per env, whether its decision opens a
    card play (`last_play::opens_card_play`) and the cards its decider's opponent holds -- P59's opponent heads' targets
    (`ai/training/opponent_heads.py`), the true hand a training target only.
  - **For pages that mirror a game played elsewhere** (Twilight Struggle /ai, the analysis board): the wasm
    build also exports `ts_step_dice` (a click with both dice of an opposed roll forced), `ts_first_headline_json`
    (a copy of the game stopped between the two headlines, its decision cleared to `NONE`: nobody decides there), `ts_card_location` / `ts_set_card_location` and
    `ts_set_rng` (put a real deal or draw on the board), and `ts_rollout_leaf_features` /
    `ts_rollout_leaf_feature_count` (Europe at each rollout leaf). `ts_step` accepts UN Intervention played on the
    card Grain Sales drew, the one action `StateMachine::step` takes for another decision type. The display
    state says, per card in hand, whether its Event would happen now (`event_ready`), who owes Missile Envy's Ops
    (`MISSILE_ENVY_US` / `_USSR` in `flags`), Chernobyl's region (`chernobyl_region`), whether "done" is legal
    (`legal_actions.can_decline`) and, at Grain Sales' card, whether UN Intervention is (`legal_actions.un_intervention`).
  - **`BatchedSearch`** ([`batched_search.hpp`](batched_search.hpp)): the C++ tree behind
    `ai/search/batched_mcts.py` (`backend="cpp"`), Python-only. Up to `capacity` PUCT searches in
    lockstep, split into `num_groups` evaluation groups: `reset(roots, simulations, rng_state,
    num_groups)` (one budget or one per tree, so the Gumbel root's candidates share rounds), then per
    group `select_leaves(g)` → the network → `expand_and_backup(g, probs, values)` until
    `group_has_budget(g)` is false; the driver evaluates one group on the GPU while the tree selects
    the other's. `set_buffers(obs, masks)` writes leaves into caller-owned (page-locked) arrays.
    `root(i)` returns `(terminal, mover, value_us, actions, priors, visits, value_sums)`;
    `set_root_priors(i, priors)` takes root noise. **It is the Python tree bit for bit, random draws
    included**: chance seeds come from a C++ copy of CPython's MT19937 in the Python tree's order
    (`mt_state()` hands the state back), descents and backups run across `gomp_parallel_for` with
    only the seeds handed out serially, so nothing depends on the thread count. The grouping is part
    of the search's semantics (a row's network output depends on its batch), so
    `batched_mcts.search_groups` is the one rule both trees follow. Also takes the model's
    `obs_features`, `merged_influence` and `fpu_reduction` (0 = the original rule).
    `tests/training/test_batched_search_cpp.py` holds the two trees to identical visits and states.
    **Per-side critics** (`BatchedMCTSConfig.value_side="searcher"`, owner 2026-11-26): `set_searchers(sides)`,
    after `reset` and before the first `select_leaves`, gives each tree the side (US 1 / USSR -1) every leaf is
    valued from; after each `select_leaves(g)`, `searcher_rows(g, obs, masks, rows)` writes the pending leaves
    another side moves at, observed from the searcher's side, and the driver hands `expand_and_backup` the
    searcher's network's value for those rows. The priors stay each mover's. Not called: the tree as it always
    was. The Python tree evaluates the same rows in the same order
    (`tests/training/test_side_split_search.py`).
  - Hand-knowledge helpers over `CardLocation`: `in_hand_of()`, `known_to_opponent()`, `hand_of()`,
    `hand_holder()`, `revealed()`, `reveal_hand()` / `reveal_both_hands()`. Use them instead of
    comparing a location to a hand constant ([`engine/AGENTS.md`](../engine/AGENTS.md) §7).
  - Metadata helpers: `MapData`, `CardData`, `StateMachine`, `Operations`, `Scoring`,
    `CardHandlers`; the `EffectBits` submodule (named 64-bit continuous-effect flags).
    `Operations.get_effective_ops(state, card, player)` is a card's Ops as that player would play
    it (Containment / Brezhnev Doctrine / Red Scare/Purge; `target_region=ASIA` adds the China Card and
    Vietnam Revolts bonuses) -- the value Missile Envy compares in its giver's hand.
  - Serialization: `state_to_dict()` / `GameState.to_dict()` (the display state),
    `GameState.to_display_json()`, `GameState.to_save_json()` (byte for byte
    `json.dumps(to_save_dict(), sort_keys=True, separators=(",", ":"))`), `state_from_save_json()`;
    `game_ending_reason(state)` (`tools/lib/game_ending.classify_game_ending_reason`
    delegates to it) and `selftest_digest(games)`, the whole-game digest the WebAssembly build must
    reproduce. Of the DEFCON-1 endings, `DEFCON 1 (headline)` (owner, 2026-12-08) is an unprovoked one
    lost in the headline (`action_round` 0) by the player whose own headline is Missile Envy -- the card
    it takes fired at once, or its Ops couped at DEFCON 2: simple on purpose, it does not tell the two
    apart. Read from the loser's `headline_us_card` / `headline_ussr_card`, not `headline_first_card` /
    `headline_second_card`, which an Event that ends the game without a decision leaves cleared at stage 3
    (`tests/engine_logic/test_missile_envy_headline_ending.py`). Only the label: the game, the rewards
    (`ENDING_FAMILY` maps it to `defcon`) and the behaviour digest are unchanged, and
    `ts_env.credits_defcon_blunder` credits exactly the `own decision` endings.
  - **Save format** `ts_save_v2`: `GameState.to_save_dict()` / `state_from_save_dict()`, named
    fields (unknown keys ignored, missing ones defaulted) so a save opens in another build. It
    restores the board, tracks, card locations, RNG, headline owners, die-roll record **and the
    decision state machine** (`ctx_stack`, `ctx_stack_depth`): without the stack (v1) a state saved
    mid-decision restored at a different decision — 91 of 97 positions on one seed — with every
    visible field matching. The turn record (P65, engine/AGENTS.md section 29) is saved as `turn_record`
    (each entry's 9 bytes and the overflow flag) once it holds anything; a save without it loads empty.
    `GameState.turn_record()` decodes it (a tuple per entry), `turn_record_overflow` and
    `ts.turn_record_overflow_drops()` report overflow, `OBS_FEATURE_TURN_RECORD` / `OBS_TURN_RECORD_WIDTH` /
    `OBS_TURN_RECORD_FIELDS` / `TURN_RECORD_CAPACITY` name its block.
    Both loaders reject a supplied `ctx_stack_depth` unless it is an integer inside the six-entry
    stack. Missing depth still defaults; an invalid Wasm load leaves the live position intact.
- [`state_json.hpp`](state_json.hpp) / [`state_json.cpp`](state_json.cpp): **the display state, the
  save and its loader, and the ending reason, written once** as a dependency-free JSON value tree,
  converted to Python objects here and printed by the WebAssembly build — two hand-kept copies
  would drift.
- [`wasm/ts_engine_wasm.cpp`](wasm/ts_engine_wasm.cpp): the engine for the **browser workbench**, a
  flat C API compiled by Emscripten (`tools/scripts/build_web.sh`, into `web/ui/public/engine/`):
  new game, raw-bytes undo snapshots, display/save JSON, loading a save (refused unless it
  round-trips), stepping with the workbench's forced-die drain, masks in both action views, decode,
  observations (the base layout, and a model's view under its obs_features bits:
  `ts_observation_features`, `ts_obs_size_for`, which refuse an unknown bit), names, debug setters, the action layout, the engine fingerprint baked in at build,
  and the rollout root's playouts (`ts_rollout_*`). **The page restates no rule and keeps no copy of
  an engine enum or table**, so `ts_action_layout_json` carries, besides the flat offsets, the
  DecisionType / Resolution / OpMode / Region names, the `ts::card_ids` the page words on its own,
  the rollout root's stop rules and leaf sides in enum order (`ts_rollout_reset` takes the index),
  and the Space Race track (`SpaceRace::get_box_info`), with `space_perks` (`SpaceRace::has_*` at every pair of
  track positions, so the page re-derives no perk), `action_flags` (the MicroAction flags such as CONFIRM_DONE) and
  `obs_features` (the feature bits by name); `ts_encode_flat` encodes a MicroAction with the engine's own
  `encode_micro_action_212` (the page's trace once kept a copy that misplaced Summit's and How I Learned's DEFCON
  choices and Chernobyl's region); and `ts_region_scores_json` scores any
  display state the page draws (its countries and flags; the flag names are read off the display
  writer itself) with `Scoring::evaluate_region` / `score_southeast_asia`: per region each side's
  status, the counts the scoring counted (Shuttle Diplomacy's left-out USSR country found by
  re-scoring the board without it, never by restating the card), the standing's VP, VP, net and
  whether the scoring ends the game. Numbers from the page (logits, leaf values, log-likelihoods)
  are refused when NaN (-inf, a masked logit, passes), and `ts_decode_flat` refuses an index
  outside the flat space. The export list is `TS_WASM_EXPORTS` in `bindings/CMakeLists.txt`. For the page's action log, a
  click also keeps what it did before the roll-less chance steps after it (`ts_settled_display_json`:
  the state after its action or its last die roll -- the turn's cleanup, resolved in the same click,
  clears the roll record) and every die it rolled, in order (`ts_click_rolls_json`), and what each
  Event it resolved did to VP and DEFCON, over the same steps (`ts_click_event_tracks_json`, from
  `GameState::last_event_tracks`; `engine/AGENTS.md` §6c). Display only: the game is stepped
  exactly as before.
  The display state writes that record as `event_tracks` (with card names) and the save as
  `last_event_tracks` (`state_json.cpp`), next to `die_roll` / `last_roll`.
- [`selftest.hpp`](selftest.hpp): one whole-game digest (full save, both observations, the mask,
  every position) compiled into both builds; `tests/web/test_wasm_engine.py` compares them.
- [`rollout_batch.hpp`](rollout_batch.hpp) / [`rollout_batch.cpp`](rollout_batch.cpp): **the rollout
  root's playouts, written once for both builds.** `ts::rollout::determinize` is the C++ port of
  `ai/search/dmcts.determinize` (the opponent's unknown hand and the draw deck reshuffled from a
  SplitMix64 state, every count and seen card kept, an unrevealed opposing headline forgotten).
  `RolloutBatch` holds the worlds of one or more decisions — each candidate move in each sampled
  world, one dice stream per world (`shared_dice`) — and plays them greedily with the DEFCON-2
  suicide guard, marking terminal rows with their result and stopped rows as leaves. `Config::stop`
  chooses where a playout stops: `kBoundaries` (the default and the measured root: a horizon of
  action-round boundaries), `kTurnEnd` (the first position in another turn), `kLater` (the later
  of the two), `kEarlier` (the earlier: the turn's end when it comes within the horizon), `kPredeal`
  (the turn-end park after the last action, before the deal -- `at_turn_cleanup`, nobody's decision,
  read from the mover's side) or `kEarlierPredeal` (the earlier of the horizon and that park; P33).
  Turn 10 has no park (final scoring follows, no deal: the playout plays to the end), and a park whose
  deterministic turn-end checks -- military ops, a held scoring card -- end the game takes that exact
  result as a terminal row instead of the critic's reading (audit S-8, 2026-11-22; `park_or_end`).
  Python: `RolloutBatch(..., stop="boundaries"|"turn"|"later"|"earlier")`; the page passes
  `ts_rollout_reset`'s seventh argument (0 / 1 / 2 / 3; 4 / 5 for the pre-deal stops, Python
  `"predeal"` / `"earlier_predeal"`). The batch runner records the same park from both sides when
  `set_capture_predeal(True)` (read with `get_predeal()` after each step) -- the rows P33's pre-deal
  critic trains on; the decision stream is unchanged. With `set_capture_tracks(True)` it also records,
  per env and card, the VP each Event moved during the last `step_flat_all` (`GameState::last_event_tracks`,
  which the engine resets at every micro-step, summed over the action, the forced moves and the chance nodes
  after it; auto-advance then runs one micro-step at a time, so the stream is unchanged): `get_step_track_vp()`,
  a `(num_envs, 111)` int16 view, overwritten by the next step. The per-region exploiters' reward reads it
  (`ai/rewards/region_reward.py`; owner, 2026-11-19); `tests/bindings/test_step_track_vp.py` holds it to a
  hand-stepped game. With `set_capture_afterstates(True)` the runner also records the afterstate critic's rows
  (`ai/training/afterstate_critic.py`; in the runner since 2026-11-20, 2x the trainer's speed at every decision):
  for the envs `set_afterstate_envs(pick)` names before a `step_flat_all`, it walks its own game one node at a time
  after the decider's action and keeps each moment -- right after the action, before and after each die roll, not
  the decider's own next real decision or a finished game -- observed from the decider's side in its feature set (a
  die rolled right after another keeps the first roll's after-state again as its own before-roll row, so each roll
  has one and its luck is dropped; fix verification V-4, 2026-11-22);
  `get_afterstates()` returns `(envs, sides, kinds, observations, walks cut)`. The stream is unchanged (the bulk
  advance is the same single steps), and `tests/training/test_afterstate_critic.py` holds the rows to the Python
  reference walk (`walk_afterstates`) bit for bit. `get_afterstates_into(out)` writes the same rows into a buffer
  the caller owns (the trainer's pinned one, copied to the device without blocking) instead of a new array. The env
  step reads every env's decider, turn, VP, terminal flag and utility with one `get_env_scalars()` call. P67 (owner, 2026-12-21, "make it exact"): `get_applied_steps()` returns, per env, every step `step_flat_all` has applied since the runner was made -- each accepted action, then each auto-advanced forced step and die (`CachedState::auto_advance`'s count, the predeal / track loops' single steps, the chance `refresh_single` drains), under plain and keyed chance alike -- as a uint64 numpy array (monotonic; a caller reads differences; `reset_game` / `set_state` add nothing). The two-level trainer's kept-output age reads it (`ai/training/two_level.py`), and for a row captured inside a step that moment's own count (2026-12-26): `get_afterstate_applied()`, aligned with the afterstate rows, and `get_predeal_applied()`, aligned with the pre-deal rows, are the count at the captured moment -- its env's steps up to it, the deciding action included, the dice, forced steps and deal after it not (the count after the step, read for them before, showed the row steps that had not happened yet). The stream and every other output are unchanged. `tests/training/test_two_level.py` holds it to `Engine.auto_advance_step`'s stream (plain) and to the envs' visible PRNG draws (keyedev / keyedsym). P56: with
  `set_capture_afterstates(True, roll_faces=True)` each before-roll row also gets its die's distinct outcomes
  (`get_afterstate_faces()`: row, probability, finished game, result, observation from the decider's side): every face
  -- for a realignment, the Summit and the Olympic Games each of the 11 dice differences, weighted (6 - |d|) / 36, as
  they depend on the two dice only through it -- is stepped on a copy with the forced die
  `ROLL_DIE` carries (primary_id the roller's, secondary_id the opponent's; no engine change), an Olympics tie pair is
  no outcome (re-rolled when rolled, given to the opponent when forced), and outcomes with identical observations (or
  the same finished-game result) are merged -- a failed coup is one row, ~2.9 outcomes a roll on average. The same
  enumeration standalone: `ts.roll_outcomes(state, side, features, compound=False, forced=True)`. **With roll faces the
  walk is exact** (`walk_afterstates_exact`; owner, 2026-11-22: the critic is never trained or read at a state
  waiting on a die, as the observation does not show the pending roll): `bindings/chance_outcomes.hpp` defines a
  state that waits on a die (at one, or forced, through single-choice steps alone: `ts.die_ahead(state, forced)`) and
  enumerates a *compound* chance node -- an outcome that waits on another die is that die's outcomes, recursively,
  probabilities multiplied, outcome states deduplicated (`ts.roll_outcomes(..., compound=True)`, `ts.roll_chain`; two outcomes that differ only in the turn record are merged unless the reader's feature set has TURN_RECORD -- the record keeps each die's value, and keeping them apart split ~90% of nodes and pushed a long chain past kMaxCompoundOutcomes, 2026-12-16) --
  and the walk keeps a before-roll row only at a die not already covered by a compound node, never a row that waits
  on a die otherwise; the row after a compound node is the state after its last die, the states between are not kept
  (no V-4 row). A chain past `ts.MAX_ROLL_CHAIN` (4) dice or `ts.MAX_COMPOUND_OUTCOMES` (512) outcomes, or a die
  with no outcome, makes `step_flat_all` raise after its parallel loop (never truncated). Compounds are ~0.6-0.9% of
  rolls (at most 41 outcome states measured); the exact walk costs ~0.3 us an env step more than the first walk with
  faces on the CPU (2.0 against 1.7 us of capture+faces, 2026-11-22). Without roll faces the first walk is unchanged.
  **Outcome states are compared by their member bytes** (`kStateBytes`, up to the end of `rng_state`; 2026-12-11): the
  dedup used to memcmp `sizeof(GameState)`, whose 24-byte tail padding assignment leaves as stack garbage, so equal
  states merged or not by what ran before and the probabilities' float sums regrouped -- a 1-ulp difference between
  identical training launches. A static_assert (a class derived from GameState placing its first member at the end of
  rng_state) fails the build if a member is ever added after rng_state; `tests/bindings/test_chance_outcomes_padding.py`
  pins call-order independence.
  `get_afterstates_with_faces_into(out)` gathers the rows and the outcomes in one parallel
  call into one (pinned) buffer. `ts.gae_per_player(...)` is the per-player GAE pass (plain and P56 node chains), each
  env's backward scan in parallel; `ts.vp_returns_per_player(...)` the auxiliary VP head's return along each side's own
  chain under `--per-player-gae` (2026-11-24), the same shape of scan. `gomp_parallel_for` hands indices out from a shared counter (dynamic schedule), so a
  thread holding a few long walks no longer holds up the team; every body writes only its own index. `Config::leaf` chooses whose side a leaf's
  critic is read from: `kMover` (the default and the measured root: the root mover's at every leaf) or
  `kDecider` (the leaf's decider's, the side the critic is trained on, its value negated into the
  mover's frame where that is the opponent) or `kOwn` (past the stop, play on to the root mover's next
  decision and read it from the mover's side: on-distribution and with the mover's own hand; P33).
  `add`, `race`, `fill_live`, `step` and `fill_leaves` release the GIL around their engine work, so two
  rollout searchers in one tournament decide side by side, one thread each (`RolloutRootAgent.
  concurrent_decisions`, `tools/lib/batch_tournament._choose_all`): one's engine work runs while the other's
  network is on the GPU. Each builds the batches it builds alone, so the picks are bit for bit those of
  deciding in turn (`tests/training/test_rollout_root.py`); splitting one searcher's batch instead would
  not be, since a different batch size picks different GPU kernels (logits differ by ~3e-5).
  **Coded rows** (native only, 2026-12-09): `fill_live_codes(book, codes, masks, chunk, side_slot)` and
  `fill_leaves_codes(...)` write fill_live's / fill_leaves' rows into the caller's (pinned) buffers with each
  observation float as its one-byte code in a `ts.ObsCodebook` (`playout_labels.hpp`; exact, a quarter of the
  upload), and list them as a side-split network's batch is split (`RolloutBatch::list_live_by_side` /
  `list_leaves_by_side`): each run of `chunk` rows of fill_live's order with its US rows first, then the USSR rows,
  each part in order -- `LadderNet._routed`'s index_select order -- returning each chunk's US count, so the caller
  splits on the host with no device sync; `side_slot` (I_AM_US) checks every row's observation against its listing
  and raises on a disagreement. `step` / `set_leaf_values` then read their inputs in that listing; the rows and what
  is done to them are fill_live's, so a batch plays bit for bit the same (`test_coded_rows_are_fill_lives_rows_
  listed_by_side`). `ai/search/rollout_root._ExactPlies` drives the plies with them (the GPU default; `:eager` in a
  spec for the plain forward): each side's network at the eager batch size, captured as a CUDA graph per exact size
  from its second occurrence (at most 3,000 a network, for the most used sizes, and none below 2 GB of free device
  memory: a graph holds ~0.6 MB) and checked against the eager forward at every capture. It pipelines a ply's chunks
  with `list_live(chunk)` (the listing alone), `fill_listed_codes(book, codes, masks, lo, hi, chunk, us_rows,
  side_slot)` (rows [lo, hi) of it; `fill_listed(obs, masks, lo, hi)` writes them as floats instead, for a chunk
  whose values overflow the 256 a codebook holds -- the root starts a book every ply, which holds ~115 values on the
  measured player), `step_range(logits, lo)` and `finish_step()`: chunk c is coded while chunk c - 1
  is on the GPU, and stepped while chunk c + 1 is (`test_a_listing_filled_and_stepped_a_range_at_a_time_plays_the_
  rows_fill_live_plays`). A fill keeps the masks it writes (`live_mask`) and `step` reads them instead of generating
  each row's mask again; `race` and `decide` read a decision's own rows (`position_rows`: one contiguous run per
  stage) instead of scanning the whole batch for each decision, which was quadratic in a tournament's batch.
  Python `leaf="mover"|"decider"|"own"`, the page's eighth argument (0 / 1 / 2). `Config::aligned`
  (Python `aligned=True`, the page's tenth argument, the spec's `:aligned`, the player id's
  `aligned=true`; off by default, so every measured player keeps its count) counts every candidate's
  horizon from the end of the mover's own action round: without it a candidate that leaves choices
  inside the round (Ops points, an event's choices) counts the round's end as its first boundary and
  one that ends the round inside its own settling (space, a decision-free event) does not, so the two
  are read an action round apart (the owner's Decolonization replay, 2026-10-19). It also counts the
  whole headline as one boundary: the headline's events set the phasing side to their owners, so one
  that stops for a choice added boundaries and one that resolved at once did not -- at a headline
  choice the candidate itself decided how far its playout read. `Config::box4` (Python `box4=True`, the
  page's eleventh argument, `:box4`, `box4=true`; off by default) keeps the opponent's headline in every
  world at the headline choice of the side holding Man in Earth Orbit alone (Space Race box 4: the opponent
  chose first and revealed it; `revealed_headline`, `determinize(..., keep_revealed)`), the rest of the
  hand redealt around it; off, the world forgets it and asks it again. The belief tracker's `reveal`
  (`BeliefTracker(..., reveal=True)`, `ts_belief_reset`'s fifth argument) draws every hand holding it.
  No observation slot shows the revealed card to the network. The network stays outside: the caller loops
  `fill_live` → logits → `step` until `all_done`, then `fill_leaves` → critic → `set_leaf_values`,
  then reads `values`. The root's choice is here too: `top_candidates` (the k most probable legal
  moves), `parse_rule` (argmax / z<x> / kl<t>) and `decide` (each candidate's mean value, its paired
  lead over the network's own move with its standard error, the pick). `race(position, worlds[, hands])`
  races a position once its rows are valued: a challenger whose paired lead over candidate 0 is below
  0 leaves the race, and `worlds` more worlds (continuing the batch's stream, or from `hands`) are
  played by candidate 0 and the challengers left; `decide` then picks among those over every world
  (a dropped one keeps its statistics on its own worlds and is never picked; `in_race(position, c)`).
  Python's root takes it as `RolloutConfig.race` (spec `:race<n>`, player id `race=<n>`; off by
  default, so every measured player is unchanged), the page as `ts_rollout_race(position, worlds,
  belief)` / `ts_rollout_in_race`; with every challenger kept, a raced batch of one position is the
  unraced one at the full world count, row for row (in a batch of several, a race's worlds are drawn
  after every position's first ones, so they are other worlds). A survivor's statistics include the
  worlds that kept it in the race (its lead reads a little high), so `RolloutTeacher` refuses a race. `step`, `fill_live` and
  `fill_leaves` run across the OpenMP team (`gomp_parallel_for`) from 32 rows up, rows listed
  serially first, so results are bit-identical at any thread count
  (`test_a_batch_plays_the_same_rows_on_one_thread_and_on_many`); the WebAssembly build stays
  serial. Python drives it from `ai/search/rollout_root.py` (`ts.RolloutBatch`, `ts.determinize`,
  `ts.rollout_candidates`, `ts.rollout_decide`, `ts.rollout_parse_rule`), the page from
  `web/ui/src/analysis/rollout.ts` — the same C++, so the two searchers differ only in the network's
  arithmetic. Held bit-identical across builds by `tests/web/test_wasm_engine.py`, covered by
  `tests/bindings/test_rollout_batch.py`, and the page's loop is checked against Python's by
  `tests/web/test_e2e_workbench.py`.
- [`playout_labels.hpp`](playout_labels.hpp) / [`playout_labels.cpp`](playout_labels.cpp): **P34's
  playout labeller** (native only; `tools/value_labels.py` drives it). `PlayoutLabels` takes queued
  positions (raw `GameState` bytes, `state_size()` each, with `ts.state_from_raw_bytes` the inverse
  for the same build), deals each into `worlds` worlds from the mover's view (`rollout::determinize`,
  fresh dice per world, from a stream seeded by (seed, id) so a position's labels do not depend on
  the batch around it), and plays every world greedily to the game's end under
  `paired_playouts.play_safe`'s rule (in the position's own action round, at DEFCON 2 or below, no
  option that loses on the spot while another exists). Per world, from the mover's side: the score,
  the VP track at the end, VP and DEFCON as the position's turn ends, and each region's swing at its
  next scoring through `ts::ScoringTap` (engine, `scoring.hpp`: a thread-local, inert unless set).
  `take_positions()` returns the sums per position. Queued with candidates (the sibling slice) each
  candidate plays in the same worlds on the same dice and the row's leaf -- the mover's next
  decision, or with `leaf_horizon` the rollout root's stop=earlier, leaf=own -- comes back raw from
  `take_siblings()`. Batching is continuous (a finished world frees its row, the queue refills it),
  the loops hand out row blocks from a shared counter (unequal cores), and `fill_live_codes` writes
  each observation float as its one-byte code in `codebook()` -- exact, a quarter of the upload --
  for the GPU to decode (the table is `ObsCodebook`, also bound alone: `encode_raw(states)` codes
  stored states' observations for the value fit). `world(base, id, w)` reproduces a world, which is how
  `tests/bindings/test_playout_labels.py` holds every world equal to a step-by-step Python
  `play_safe` playout of it.
- [`keyed_chance.hpp`](keyed_chance.hpp): **keyed chance**, both batches' `keyed=True` (off by
  default; the rollout player's `chance=keyed`). Before every engine step `rng_state` is set to
  hash(world key, situation) -- turn, action round, phasing side, phase, decision, staged roll with
  its target and roller, steps left, resolving card -- so a world's candidates draw the same dice and
  event cards wherever they reach the same situation; at the turn's end the next deal is forced
  (the engine's forced-deal slots) from one card priority order per world, with one card in reserve
  per hand for the Eagle/Bear Has Landed discard. A single continuation plays the same game distribution; only
  the coupling between continuations changes. Measured on P34's sibling slice: two candidates'
  results in one world correlate at 0.39 keyed against 0.22 with the shared stream.
  **Three packings.** `keyed` widens the player fields as signed bytes: USSR is -1, so it sets every
  higher bit of its word, and whenever the USSR is phasing the turn and action round drop
  out of the situation (the phase, packed below the player, stays) (and the decision type and staged roll when it decides or rolls) -- two USSR
  draws of one world can reuse a die across turns. It is kept bit for bit, so every keyed player
  measured with it (the leaderboard's `chance=keyed`, the web default, the 0.39 above) stays one
  searcher. `keyed2=True` (both batches; `chance=keyed2`, the agent string's `:keyed2`, the web
  spec's `:keyed2`) narrows each player field to its byte first, so every field separates
  situations; it implies keyed, and keys exactly as `keyed` does wherever no player field is the
  USSR. Its play is not yet measured against `keyed`'s. `keyedsym=True` (both batches;
  `chance=keyedsym`, the agent string's `:keyedsym`, the web spec's `:keyedsym`, the wasm reset's
  keyed=3) makes keyed's accident symmetric, at the owner's request (2026-11-22): any side (US or
  USSR) in a player field is ORed in as all ones, so the same fields drop out for both sides -- a
  coup's die does not depend on the turn or action round, which pairs "coup X now, Y later" with
  "Y now, X later" -- and a fourth word, `(u8(phasing) << 16) | (u8(decision_player) << 8) |
  u8(roll_actor)`, keeps the US's situations apart from the USSR's. It implies keyed and is
  exclusive with keyed2 (both at once is refused). `keyed` and `keyed2` key bit for bit as before
  (`tests/bindings/test_keyed_chance.py` pins them); the leaderboard's behaviour digest
  (`tools/lib/engine_behaviour.py`) does not play keyedsym.
  `ts.keyed_key(state, key, keyed2=False, keyedsym=False)` is the keying step, for references and tests.
  **keyedev** (`RolloutBatch(keyedev=True)`, the rollout agent string's `:keyedev`, `ts.keyed_step(...,
  keyedev=True)`; the owner, 2026-12-16; `keyed_chance.hpp`'s `ev`): no situation at all -- each chance
  EVENT keyed by itself, for the search and evaluation matches, not as a training baseline. A die: the
  stream reset to hash(world key, roll kind, the event's fields, turn, occurrence), the fields a coup's or
  realignment's (target, roller), a war's (card, target, roller), a space attempt's or trap escape's (roller),
  the Olympics' (sponsor), the Summit's none -- never the card or Ops, the steps left or the action round, so
  a 4-Ops and a 3-Ops coup at one country roll the same die -- and the occurrence the count of this turn's
  earlier record entries (`GameState::turn_record`) the same event could have written (a superset per kind,
  so two dice of one event always differ; under an overflowed record a hash of the state's members stands in -- member by member, no padding byte: the hash of the whole object also read its padding, which a copy leaves as it finds, so equal states got different keys, 2026-12-26).
  Every random pick -- Five Year Plan's, Terrorism's and Grain Sales' from a hand, Our Man in Tehran's five and
  Ask Not's replacements from the deck, a pick fired inside another's step included: the candidate of lowest
  priority hash(world key, event, turn, occurrence, card), named through the engine's pick hook
  (`ts/chance.hpp`, engine/AGENTS.md §31) set by a scoped guard around that one step only -- so two
  continuations take the same card whenever both hold it, uniformly over the candidates across worlds (several
  draws of one event: a uniform subset). A deal: per deck segment (the deck, and
  after a mid-deal reshuffle the pile) the top cards by priority(world, turn dealt, segment, card), split
  between the hands by a second priority, through the forced-deal slots at the step that deals: exactly a
  uniform shuffle's law, and a missing card costs one replacement. Every draw is coupled: the stream a step
  starts from decides nothing unless a planned deal is refused (`ts.keyedev_stats()` counts it; never seen),
  and under an overflowed turn record a state hash replaces the occurrence (keys distinct, coupling lost there).
  In matches: `VectorizedBatchRunner.set_chance('keyedev' | 'keyedsym' | 'plain')` and `set_world_key(env, key)`
  (`ts.match_world_key(pair seed)`, tools/tournament.py `--chance`) key every real step of an env -- the decision
  step and every auto-advance and chance drain -- and then set its rng_state from the deal's own plain stream, so a
  player never receives a value derived from the key; E4 view only, not with the afterstate capture; plain is the
  runner as it was (`tests/bindings/test_runner_chance.py`).
  The web build plays it too (the wasm reset's keyed=4) and the page's built-in default search is keyedev since
  2026-12-16. Not in the playout labeller. `tests/bindings/test_keyedev.py` holds the laws
  (uniform dice, picks and deals, no shared key in fuzzed play, the plain game distribution).
- **The oracle's worlds** (`RolloutBatch(oracle=True)`, `ts.determinize(..., keep_hand=True)`; the
  rollout agent string's `:oracle`): every world keeps the opponent's true hand and reshuffles only
  the draw deck, so the deck order, the dice and an unrevealed headline stay unknown. Not a
  deployable player -- the ceiling on what any belief over the opponent's hand could give the root
  (P35 item 3). Python-only; the browser build constructs the default (honest) worlds.
- **A belief's worlds** (P35 3b, `ai/search/belief.py`): `ts.place_hand(state, me, held)` splits
  `me`'s hidden pool as a 110-byte mask says (opponent's unknown hand / deck), `RolloutBatch.add(...,
  hands=)` deals each world's opposing hand from a worlds x 110 array instead of at random (with
  determinize's forgetting of forced deals and an unrevealed headline), and
  `ts.hypothesis_rows(state, me, held, features)` builds a past opposing decision's observation and
  mask under n hypothesised hands in one parallel call -- the policy-likelihood belief's inner loop,
  held equal to the Python rebuild by `tests/training/test_belief.py`.
- [`belief.hpp`](belief.hpp): **the belief tracker** (`ts.BeliefTracker`, compiled into
  `ts_rollout_batch` so the browser build has it too). Per game it keeps the turn's decisions; at a
  root decision it records the opponent's decisions that fit the hand -- never an opposing headline
  chosen but not yet revealed, which stays in the hand until both sides have chosen and would deal
  itself into every world (2026-11-01; every belief number before it carries that leak) -- draws `particles` hands keyed by
  the seed and the position (a game's worlds do not depend on the batch -- tested), lists the rows
  (`rows_patch` for a device, `hypothesis_rows` per decision for a full build), takes the caller's
  log-probabilities at every temperature of `kTemperatures`, weighs the hands and the temperatures
  (model averaging by each side's evidence of its opponent across the game) and resamples the root's
  worlds. Belief state is per (game, side). The rollout spec's `:belief<N>` and the player id's
  `belief=<N>` name it. A decision leaves the record when a card entered the decider's hidden pool
  since, a card the opponent held then is in the decider's hand now (a Missile Envy gift; the count
  test alone passed when that matched a deck discard -- audit S-3, 2026-11-22) or is back in the deck
  (Our Man in Tehran's reshuffle, the same false match -- V-9), or the hand count does not close. A
  record that loses a decision the turn's evidence weighs folds that evidence into the finished turns'
  and spends its decisions: a spent decision still on the record keeps weighing the hands and only leaves
  the temperature evidence (V-9: it used to leave both), so a reshuffle or an event's draw erases nothing
  and counts nothing twice. Evidence is summed in double. A job `prepare` listed deals no world until
  `set_log_likelihoods` weighs it.
  **Every particle is consistent with the record** (audit S-1, 2026-11-22; owner: "every single
  possible hand works correctly"). A hand is consistent with an opposing decision on the record (every one,
  whatever `all_decisions` -- that only picks the likelihood's decisions) when, placed into the decision's
  position, the engine's legal mask allows the move, and -- where the decision would not have been asked
  otherwise -- offers two moves or more: at every decision when the stream is auto-advanced
  (`auto_advanced`, the tournament's `auto_advance` through `new_games(auto_advance)`: a trapped discard
  then shows the hand held another eligible card). No question is asked only when the hand allows a choice:
  Blockade's / Latin American Debt Crisis's discard and Missile Envy's exchange, asked so unless a seat
  played `ALWAYS_ASK_DISCARD` until 2026-12-14, are asked whatever the hand since (engine/AGENTS.md §22), and
  the sampler no longer weighs them as choices. The real hand always is consistent. The sampler (belief.cpp
  `draw`) targets the uniform prior restricted to consistent hands: rejection from the prior first (exact; its first round is the old uniform draw, so
  beliefs where every prior hand was consistent are unchanged), and where that cannot fill the particles a
  stratified proposal -- count vectors over scoring / 1 / 2 / 3 / 4+ effective Ops at the most rejecting
  decision, each weighed by its prior mass times its tried consistent fraction plus a floor, so every hand
  keeps positive probability -- with balance-heuristic importance weights over both steps (`Job::log_weight`,
  `job_log_weights`; a duplicate's weight is split) and the estimated prior mass of consistent hands
  (`job_log_mass`, in the evidence). A hand inconsistent with a decision is never a particle, so it has
  weight exactly zero, and every log-likelihood the caller returns is finite: `set_log_likelihoods` refuses
  NaN and +-inf (both builds), the callers no longer clamp to -1e9. If no consistent hand is found (a correct
  record never does that) the position **falls back to the uniform prior and still plays** (owner,
  2026-11-22: the root plays people on the site and must never refuse): `exhausted()` names the position and
  the decisions no drawn hand satisfies, Python logs it (`ai.search.belief` logger) and counts it
  (`BeliefTracker.stats["exhausted"]`, printed by the tournament per matchup), the page `console.warn`s it
  and shows it under the search (`ts_belief_exhausted`); `strict=True` (the binding and the Python
  wrapper) makes it an error, which the tests use. `stats()` counts positions, draws, guided positions and
  `first_round_empty` (no consistent hand among the first `particles` prior draws: what the old sampler
  weighed at -1e9 each). Measured 2026-11-22 on 160 self-play games of B6's soup (T = 1, 2,048 particles,
  18,630 positions with a record): `first_round_empty` 0 -- the old sampler never exhausted there -- and 8
  positions where the prior could not fill the particles (the guided proposal; none exhausted); the
  auto-advanced choice rule rejects 0.8% more prior draws than legality alone. Tests: `tests/bindings/test_belief_consistency.py` (a trap's scoring escape with
  seven cards; every belief over random self-play, both sides, both stream kinds, holds the real hand and
  weighs only consistent hands; the fallback and strict; the record's edges). The binding refuses 0
  particles, a `None` state, an unknown feature bit (both builds) and non-finite log-likelihoods; a belief
  root refuses an opponent deciding in the merged or macro view (`tools/lib/batch_tournament.py`), whose
  actions are not the E4 actions its hypothesis masks read.
- [`gomp_parallel.hpp`](gomp_parallel.hpp): `gomp_parallel_for`, the one OpenMP pool (§3).
- [`settle.py`](settle.py): `SettleMode`, the one rule for how far past decisions nobody controls
  the engine is advanced. Settlers that stop at different depths put two components on different
  decisions while both believe they are synchronised; a settle mode is a property of the
  measurement, so state it when it matters.
- [`ts_engine/`](ts_engine/__init__.pyi): **generated** type stub package (`__init__.pyi` plus one
  file per submodule), regenerated by the build from the module just built; never hand-edit it.
  What introspection cannot recover goes in [`ts_engine.pyi.pattern`](ts_engine.pyi.pattern).
- [`action_encoder.py`](action_encoder.py): the codec between the flat action space (220 slots) and
  `ts::MicroAction`.
- [`ts_env.py`](ts_env.py): `TsVectorizedEnv`, the batch-runner environment for PyTorch RL loops;
  `check_obs_width(model)`, `model_obs_features(model)`, and the view helpers every harness builds a
  model's inputs with: `observe(state, player, features)` (the observation in a feature set),
  `legal_mask(state, merged_influence, macro_influence=False)` (the mask in an action view) and `agent_view(agent)` ->
  `AgentView(features, merged_influence, macro_influence)`. A bare `ts.extract_observation` is the feature set 0 and
  nothing refuses it for a featured model: `HEADLINE_REVEAL` (the E8 default) has no width, so the
  base observation loads, runs and misreads. Per env and side, `TsVectorizedEnv.set_obs_features`,
  `set_merged_influence` and `set_capture_predeal` survive `reset_all(base_seed)`, and
  `observations_for(players)` builds each row in that side's feature set.
  - `TsVectorizedEnv.step` returns an `info` dict whose `completed_episodes` entries carry `turn`
    (reads 11 for a completed game, since `finish_end_turn` increments before testing its bound),
    `ply` (game length in [`ai/game_length.py`](../ai/game_length.py)'s numeration, 1 = the USSR's
    turn-1 headline, 154 = all ten turns; prefer it to `turn`) and `ending_reason` (one of
    `ENDING_REASON_KEYS`: `20vp`, `europe_control`, `final_scoring`, `defcon1_self`,
    `defcon1_provoked`, `defcon1_headline`, `held_scoring`, `wargames`). The same values are per-env in
    `info["terminal_turns"]` / `["terminal_plies"]` / `["ending_reasons"]`.
  - **`step_flat_all` releases the GIL** while the envs step (2026-12-14, for the trainer's `--overlap-rollout`, whose
    update thread runs Python beside the rollout): the step is pure C++ -- the actions are converted before and the
    results after -- so nothing changes for a single-threaded caller; one runner must still be stepped by one thread at
    a time, and its numpy views (observations, masks) are read only between steps by that thread.
  - **The runner's cached observation and mask**: `step_flat_all` rebuilds each env it steps,
    `reset_game` the env it resets, and `set_state` nothing — whoever calls it must refresh.
    `TsVectorizedEnv` refreshes only after `_apply_start_position` actually injects a start position
    (an observation costs ~7.9 µs against ~0.8 µs for a step; `tests/training/test_env_refresh.py`).
  - **Each env's state lives in a `ts::CachedState`** ([`engine/AGENTS.md`](../engine/AGENTS.md)
    §6b), so **`get_state(i)` returns a copy**: writing to it does not reach the runner; put a
    position back with `set_state(i, state)` and refresh. `BatchedSearch` nodes hold `CachedState`
    the same way.
  - A `start_provider` returns a mid-game pool position (stored pre-deal one turn before its target,
    so `start_turn` is `state.turn + 1`) or, for `--forced-opening`, a fresh deal whose setup a script
    has played (`tools/lib/openings.play_scripted_setup`, `start_turn` 1;
    `tests/training/test_forced_opening.py`).

**`step()` raises; `try_step()` returns a bool.** `step` validates against the same mask a caller
samples from, so a refusal means the action was chosen against a different state — a caller bug.
`step()`/`step_flat()` raise `RuntimeError` naming what the engine was asking for;
`try_step()`/`try_step_flat()` keep the bool for callers that genuinely probe legality (fuzzers,
mask-vs-step sweeps). Prefer `tools.lib.game_step.step_checked`. **The two mask spaces are not
interchangeable**: `get_legal_action_indices` is the 128-wide per-decision mask, while `step_flat`
reads the flat space of `get_flat_action_mask` (feeding one to the other once froze four tests on a
refused state).

---

## 2. Mandatory Documentation Maintenance Rule for Agents

> [!IMPORTANT]
> **Keep Python Bindings Documentation Synchronized**:
> Whenever adding or changing exported types, updating nanobind signatures, or altering serializer dictionaries, you **MUST** update this file and root [`AGENTS.md`](../AGENTS.md).

---

## 3. How to Compile & Test

**Threads: one OpenMP pool per process, torch's.** The batch runner's, `BatchedSearch`'s and
`RolloutBatch`'s parallel loops go through `gomp_parallel_for` ([`gomp_parallel.hpp`](gomp_parallel.hpp)),
which calls libgomp's `GOMP_parallel` directly, and the extension links GCC's `libgomp.so.1` by
exact file; torch ships libgomp and the loader shares it by soname, so there is one runtime, one
pool and one `OMP_WAIT_POLICY` (`tools/train.py` and `tools/tournament.py` set PASSIVE). Do **not**
go back to `#pragma omp`: under clang it links LLVM's libomp, a second pool of spinning workers
(measured 5-7% slower on a rollout loop), and clang's `-fopenmp=libgomp` compiles the loops
*serially* without a warning. `tests/bindings/test_build_toolchain.py` catches a non-clang engine
(`ts_engine.BUILD_COMPILER`), a second pool, and loops that do not spread across threads.

```bash
cmake -B build/release -S . -DPython_EXECUTABLE=$(pwd)/.venv/bin/python3   # clang, found by CMake
cmake --build build/release -j
PYTHONPATH=.:build/release .venv/bin/python -m pytest -q tests/bindings    # python -m pytest, never .venv/bin/pytest
```

## Audit fixes in the bindings (2026-11-22)

* `RolloutBatch` (search): the z rule leaves candidate 0 only on a lead measured in at least four valued worlds
  (`kMinZWorlds`; audit S-6); the suicide guard also guards Che's and Ortega's target choices and any decision while
  the Cuban Missile Crisis stands against the acting side, and its probe keys the dice stream before each roll under
  keyed chance (S-7).
* `ts.gae_per_player` takes each side's bootstrap separately (`last_v_us`, `last_v_ussr`) and the afterstate node's
  later-roll terms (`extra`, `ntgt`; training audit T-1 / T-4). P57 (2026-11-27): `side_rewards` (2, T, N), each side's
  own reward per step joined to its own open transition in place of the zero-sum `rewards` x mover ((0, 0, 0): none),
  and `moment_boot` (2, N), the sides whose bootstrap is a captured moment of their own last decision -- its value
  holds that decision's step reward and every later one, which the scan then does not add again ((0, 0): none; with a
  terminal-only reward it changes nothing, bit for bit).
* `ts.vp_returns_per_player(players, cuts, dones, vps, last_vp_us, last_vp_ussr, ret)` (2026-11-24): the VP head's
  return per side (`RolloutBuffer._vp_returns_per_player`), so under `--per-player-gae` no side's VP target reads
  the other side's VP estimate.
* P64 3c part 2 (`--explore-cut`, owner 2026-12-08): both kernels take an optional trailing `cut_boot` (2, T, N)
  float32 (None by default: exactly the scan without it, bit for bit). At a row where it is finite -- the row whose
  move ends a turn that does not end the game -- both sides' chains are cut as at a done (the row's own reward kept;
  a done at the same row wins) and each continues from its own `cut_boot` value instead of from nothing: the plain
  and node chains' carried state in `gae_per_player`, the next VP return in `vp_returns_per_player`. Arithmetic only,
  no game rule; not part of the WebAssembly build. Reference loops: `tests/training/test_afterstate_advantage.py`
  (`_gae_numpy`) and `tests/training/test_per_player_vp_return.py` (`_reference`).
* `GameState.headline_first_owner` / `headline_second_owner` are exposed read-only; `EffectBits.HELD_SCORING_LOSS`.

## Engine tables Python reads instead of copying (review fixes, 2026-12-07)

* `space_box_info(box)`: the Space Race track as the engine plays it (Ops needed, highest successful roll, VP first
  and second). `tests/bindings/test_rules_spec_matches_engine.py` holds `rules/rules.json`'s track to it, and
  `rules/cards.json` / `rules/map.json` (which the page bundles) to `CardData` / `MapData`.
* `OBS_BOARD_FEATURES`, `OBS_CARD_FEATURES`, `OBS_GLOBAL_OFFSET`, `OBS_GLOBAL_CONTEXT`, `OBS_CARD_MY_HAND`,
  `OBS_CARD_ACTIVE`: the base layout's blocks and named slots, so no module writes `84 * 26 + 110 * 14`. The global
  slots the engine writes as literals (turn, action round, phasing, phase, decision type, control) are pinned against
  real observations by `tests/bindings/test_obs_slot_constants.py`.
* `ACTION_FLAG_CONFIRM_DONE`: the MicroAction flag the bots set to close a node (`bot/base_bot.CONFIRM_DONE_FLAG`).
* `bindings/engine_ids.py`: `card_id(name)` / `country_id(name)` (raising on an unknown name, where the engine's own
  lookups answer card 0 or country 255) and `REGION_SCORING_CARD`, the one Python table of scoring cards by region.
  A module that names a specific card or country uses these, never a bare id.
* `ai.training.warmup_dataset_loader.replay_games`: the one loop that replays `(seed, actions)` games, seating each
  side with the feature set its record names; `strict=True` raises on a desynchronised game.
