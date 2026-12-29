# Twilight Struggle AI: C++ Simulation Core Guide

This directory contains the zero-allocation, high-throughput simulation engine for the Deluxe
Edition of **Twilight Struggle** (110 cards). Section numbers are cited from elsewhere; keep them.

---

## 1. Core Architectural Pillars

1. **Zero heap allocation in the simulation core**: `GameState`, `DecisionContext` and `MicroAction` are fixed-size; `GameState` is trivially copyable and `sizeof(GameState) <= 4096`.
2. **Micro-decision state machine**: every multi-step action (Ops, multi-target events, headlines, space race) is a sequence of atomic steps (`DecisionType`).
3. **Throughput**: over 2,000,000 steps/second on one desktop core (`ts_benchmark` reports the machine at hand), which is what makes RL-scale self-play affordable.
4. **Bit-for-bit determinism**: all randomness comes from the SplitMix64 `Prng` in `state.rng_state`; only a pick hook set by `ScopedPickHook` around one step may name a random pick's index (§31).
5. **Uniform sub-decisions**: `SELECT_OP_MODE`, `POINT_NODE`, `CHOOSE_BRANCH`, ... are handled the same way in `Phase::HEADLINE` and `Phase::ACTION_ROUND`.

---

## 2. Mandatory Documentation Maintenance Rule for Agents

> [!IMPORTANT]
> **Keep Engine Documentation Synchronized**:
> Whenever adding or modifying card handlers (`events/*.cpp`), updating `GameState`, adding tests in `tests/`, or adjusting fuzzer/sanitizer flags, you **MUST** update this file and root [`AGENTS.md`](../AGENTS.md).
>
> **Mandatory Engine Change Rule**:
> Agents must **NEVER make any changes to the C++ engine (`engine/`) without explicitly asking the user and obtaining prior confirmation**.

---

## 3. Directory Structure

```
engine/
├── CMakeLists.txt              // ts_engine_core plus ts_tests, ts_fuzz, ts_fuzz_events, ts_benchmark
├── include/ts/
│   ├── types.hpp               // Enums: Player, Phase, WarEra, CardLocation, DecisionType, ActionType, Region, SubRegion, Resolution, TimingBranch, OpMode
│   ├── constants.hpp           // Country IDs, Card IDs (1..110), 64-bit effect flags, bit masks
│   ├── micro_action.hpp        // 4-byte packed MicroAction (alignas(4))
│   ├── game_state.hpp          // trivially copyable GameState; obs_flags / obs_features bits
│   ├── prng.hpp                // SplitMix64 PRNG
│   ├── map_data.hpp            // 84 countries, adjacency as 128-bit masks
│   ├── card_data.hpp           // 110 cards (Ops, side, era, asterisk, scoring)
│   ├── scoring.hpp             // region scoring (Presence/Domination/Control), victory checks;
│   │                           // ScoringTap: a thread-local report of each region's scoring (P34's labeller)
│   ├── ops.hpp                 // influence, coups, realignments, dynamic costs
│   ├── defcon.hpp              // DEFCON-1 game end, provoked/unprovoked classification
│   ├── space_race.hpp          // space race tracks, rewards, abilities
│   ├── card_handlers.hpp       // event handlers and sub-decision dispatch
│   ├── war_events.hpp          // shared helpers for the five war cards
│   ├── invariant.hpp           // invariant_failed(): abort naming what broke
│   ├── action_mask.hpp         // per-decision masks and the flat mask (220 slots; the _212 names are historical)
│   ├── state_machine.hpp       // turn / action-round lifecycle, headline resolution
│   ├── last_play.hpp           // each side's last completed card play: open / note / close (§25)
│   ├── observation.hpp         // observation extractor (ObservationBufferV23, the one layout)
│   ├── serialization.hpp       // binary snapshot and JSON serialization
│   ├── engine.hpp              // ts::Engine public interface
│   └── cached_state.hpp        // CachedState: a state that keeps its own legal mask (§6b)
├── src/                        // implementations of the above; events/early_war.cpp (cards 1-35, 103-106),
│                               // events/mid_war.cpp (36-81, 107-108), events/late_war.cpp (82-102, 109-110),
│                               // card_dispatcher.cpp (event dispatch, sub-decision router, mask filters)
└── tests/
    ├── test_framework.hpp, game_test_wrapper.hpp, test_main.cpp
    ├── test_map.cpp, test_scoring.cpp, test_ops.cpp  // topology, scoring formulas, Ops/coups/NATO
    ├── test_cards_{early,mid,late}.cpp, test_card_interactions.cpp, test_card_edge_cases.cpp
    ├── test_bugs_regression.cpp // one regression per fixed card bug
    ├── test_rules_audit.cpp    // one regression per rule fixed by the 2026-09-28 audit (§12)
    ├── test_defcon_suicide.cpp, test_reentrancy.cpp, test_state_lifecycle.cpp, test_states.cpp
    ├── test_full_game.cpp      // full games to final scoring
    ├── test_auto_advance.cpp   // Engine::auto_advance_step: forced decisions taken without asking
    ├── test_cached_state.cpp   // CachedState against the plain engine, byte for byte (§6b)
    ├── test_fuzz_influence_placement.cpp
    ├── test_fuzz.cpp           // ts_fuzz: invariant fuzzer (--games <N>, --steps <N>, --seed <S>)
    ├── test_fuzz_events.cpp    // ts_fuzz_events: same, biased toward events (--event-bias)
    └── test_benchmark.cpp      // ts_benchmark
```

---

## 4. Micro-Decision Pipeline & Action Representation

The engine splits turns into a stream of 4-byte `MicroAction`s:

```cpp
struct alignas(4) MicroAction {
    DecisionType decision_type; // SELECT_CARD, SELECT_PLAY_MODE, SELECT_OP_MODE, POINT_NODE, CHOOSE_BRANCH, ROLL_DIE
    uint8_t      primary_id;    // Card ID (1..110), Country ID (0..83), Branch ID (0..7), Resolution, OpMode, or CONFIRM_DONE (0x80)
    uint8_t      secondary_id;  // sub-choice / quantity / manual die roll
    uint8_t      flags;         // modifiers / opponent manual die roll
};
```

**P23 / E4.1: the merged-influence view.** `ActionMask::generate_flat_mask_merged` and the
`merged_influence` overloads of `Engine::get_flat_action_mask` / `Engine::step_flat` offer, at the two
op-choice nodes (`SELECT_PLAY_MODE`, `SELECT_OP_MODE`), "ops for influence, first point in X" as the
NODE slot X, and "ops for influence, place nothing" as `OPS_INFLUENCE`. Both are **defined** as the
two E4 steps they name (`OPS_INFLUENCE` then X, or then `CONFIRM_DONE`): the mask is read off a copy
of the state after `OPS_INFLUENCE` and a composed step is applied atomically, so no rule, `GameState`
field or observation slot changes, and with the view off everything is bit-identical to E4.
`tests/bindings/test_merged_influence.py` pins the definition. Where the commit itself ends the game
(a We Will Bury You penalty falling due, §9a) the view offers `OPS_INFLUENCE` as the bare commit;
anywhere else a commit that does not reach the mover's placement offers no influence and calls
`report_anomaly` — it composes, it never substitutes (never seen over 96,010 influence-legal nodes).

**P42: the macro (until-control) view.** The flat space is **304** wide (`flat_slots::SIZE`; the base views use
slots 0..219, `flat_slots::BASE_SIZE`, and never offer the rest). In `ActionView::MACRO` slot `220 + c`
(`flat_slots::MACRO_NODE + c`) means "place influence in country c, point by point, until the mover controls it or
the placement ends" — **defined** as repeated one-point `POINT_NODE c` steps through `StateMachine::step`
(`ActionMask::apply_macro_expansion`), stopping at game end, at a change of decision type or decider, or at control.
`generate_flat_mask_macro` offers it at a legal node only where that expansion places **at least 2 points** (where
one point controls, the base slot already says it). `Engine::step_flat(state, idx, auto_advance, ActionView::MACRO)`
expands it, restores the state on any refusal, then auto-advances. Exclusive with E4.1. No rule, `GameState` field or
observation slot changes, the replay records the base steps, and with the view off everything is bit-identical to
E4 (`tests/test_macro_view.cpp`: base views never offer 220..303; every macro step equals its base steps).

**`ROLL_DIE` is the one decision whose `primary_id` is data, not an index**: the acting player's
forced die, `secondary_id` the opponent's, **0 meaning "roll normally"**. So the flat mask cannot
constrain it — the range is checked in `StateMachine::step` beside the `decision_type` guard; it is
decoded first, because the 255 "no selection" sentinel would read as a forced 255; and
`generate_flat_mask_212` has an explicit `ROLL_DIE` case, because its "ensure one legal action"
fallback would otherwise supply a wrong-but-accepted confirm. Prefer a real case to that fallback.
Chance nodes in `Engine::auto_advance_step` and the batch runner are resolved with an explicit
`{ROLL_DIE, 0, 0, 0}`.

**`step` returns `[[nodiscard]] bool`, and ignoring it does not compile** (`StateMachine::step`,
`Engine::step`, `Engine::step_flat`; `-Werror=unused-result`, MSVC `/we4834`), so every unchecked
call site fails at build time rather than only those a test reaches. Throwing was rejected: `step`
is `noexcept`, runs inside the batch runner's parallel loops where an escaping exception is
undefined behaviour, and the batch path needs a per-game verdict. (Adding it found a production
loop that would have spun forever on a refused `ROLL_DIE`.)

---

## 5. How to Build, Test, and Benchmark

The root `CMakeLists.txt` builds `engine/` and `bindings/` into `build/release`. **The engine is
built with clang** and CMake refuses any other compiler (+20% over GCC, identical games; install
with `apt-get install clang llvm lld` or `tools/scripts/install_clang_userspace.sh`). The root
`CMakeLists.txt` is part of the engine fingerprint, so a change of compiler or flags marks every
build stale.

Native builds use `-O3 -march=native` and **thin LTO** (`TS_LTO`, on; `TS_LTO_MODE` thin or full,
measured the same; `-DTS_LTO=OFF` disables), so calls across source files can be inlined (~9% off a
single-threaded search's tree time). Static libraries then hold LLVM bitcode, archived with
`llvm-ar` or GNU `ar` through LLVM's gold plugin. The browser build has neither LTO nor `-march`;
`tests/web/test_wasm_engine.py` holding the two to identical games shows LTO changed only speed.

```bash
cmake -B build/release -S . -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=$(pwd)/.venv/bin/python3
cmake --build build/release -j

./build/release/engine/ts_tests
TS_TEST_FILTER=RulesAudit ./build/release/engine/ts_tests         # tests whose name contains a substring
./build/release/engine/ts_fuzz --games 10000                       # invariant fuzzer
./build/release/engine/ts_fuzz --steps 5000000 --seed 42
./build/release/engine/ts_fuzz_events --steps 1000000 --event-bias 95
./build/release/engine/ts_benchmark
```

The sanitizer build (ASan + UBSan, `build_san/`) is in `CLAUDE.md`; run `ts_tests` and `ts_fuzz`
from it the same way, with `ASAN_OPTIONS=detect_leaks=0`.

**Any change to `GameState`'s bytes** (a member added, moved or resized, even one no rule or observation reads)
is checked against the build before it in three ways, beside the behaviour digest:
the seed-matched network games; `tests/training/test_trainer_identity.py` (what the trainer stores from the
engine, pinned in a golden file: every stored array, and per chance node the outcome rows and the distinct outcome
states); and `tools/scripts/trainer_identity.py pair <worktree before> <worktree after>` (seed-matched trainer
iterations on both builds, every stored rollout array, target and network compared, with the largest difference
where one exists). P65's turn record (§29) moved none of the games but split every roll's outcome states, up to 110
per node against 12 merged, until a long compound chain stopped the width run at ~4,074M; `chance_outcomes.hpp` now
merges outcomes that differ only in the record (a7f19c8).

---

## 6. Guidelines for Extending the Engine

1. **Never allocate heap memory in state types**: `static_assert(std::is_trivially_copyable_v<GameState>)` must pass.
2. **Deterministic PRNG**: dice and shuffles use `Prng::roll_d6(state.rng_state)` / `Prng::random_index(state.rng_state, n)`; an Event's random card pick uses `chance::pick(state, site, cands, cnt)` (§31), never `random_index` directly (the deal is not a pick site).
3. **Pass / confirm**: multi-step cards (*Suez Crisis*, *Muslim Revolution*, *Independent Reds*, *Special Relationship*, ...) must accept an early pass (`primary_id == 0` or `CONFIRM_DONE`) when no eligible target remains.
4. **Influence Ops are spent in full** (2026-09-26): an influence play opens with
   `allow_early_stop = 0`, and the mask offers `CONFIRM_DONE` (`DecisionContext::is_ops_influence_play`)
   only once no country can take the next point. Realignment keeps its stop; a coup never had one.
   **The observation keeps the old value**: `ctx_slots::ALLOW_EARLY_STOP` reads 1 throughout an
   influence play, as every checkpoint saw it, until the observation is next revised.
5. **Passing an action round**: a player holding cards must play one; `SELECT_CARD` offers the pass
   (mask index 0, flat 211) only to a player with none. Exceptions: a holder whose only playable card
   is the China Card is offered both it and the pass, and the eighth action round (North Sea Oil,
   Space Station) is always declinable. A player with an empty hand is passed by
   `advance_after_action_round` without reaching the mask.
6. **The China Card can be raced**: `SELECT_PLAY_MODE` offers Operations and, where the box's Ops
   requirement is met, the Space Race (a poor play, not an illegal one; ts-replayer game 247, turn 10
   AR4). Either way it passes face down to the opponent, so `SpaceRace::attempt_space` sets
   `china_card_holder` / `china_card_playable`; its Asia bonus pays nothing on the space track.
7. **Headline cards leave hand on commitment**: once both are selected each becomes
   `CardLocation::HEADLINE_COMMITTED`, so a hand-reading card (Cambridge Five, Missile Envy, Grain
   Sales, Lone Gunman, CIA Created, Aldrich Ames, Five Year Plan, Blockade, Latin American Debt
   Crisis) never finds it in a hand. It is a waypoint overwritten by the post-resolution cleanup,
   deliberately not the discard pile, which Star Wars and SALT read.
8. **Ops spent in a headline discard their own card**: `advance_after_ops` relocates
   `pending_op_card` in the HEADLINE phase, since the headline machinery clears only the two
   headline cards — a card played *through* one (Grain Sales) would otherwise stay in hand.
9. **Traps judge a card on its effective Ops**: Quagmire / Bear Trap eligibility is
   `Operations::get_effective_ops(state, card, p)` with no target region (Containment, Brezhnev
   Doctrine, Red Scare/Purge move it), and the mask and the `SELECT_CARD` handler must agree. A
   trapped round is a discard or a scoring card: the handler refuses any other card rather than
   playing it normally. **Missile Envy owed under a trap** (owner, 2026-11-18) is the discard at the
   first opportunity; when Red Scare/Purge makes it 1 Op the trap outranks the force and defers it
   (as held scoring does): the player discards another eligible card or plays scoring, and Missile
   Envy stays owed until they escape, Red Scare/Purge ends, or Containment / Brezhnev Doctrine lifts
   it to 2. Before this the forced-play mask offered it alone and it was played for Ops -- a trapped
   US couped with it. **The obligation ends when Missile Envy leaves its holder's hand** (Five Year
   Plan, Terrorism, Blockade, Latin American Debt Crisis, Aldrich Ames, Ask Not, a trap, or drawn by
   Grain Sales, even if handed back): cleared once, in `StateMachine::step`, not at each site.
   Pinned by `TrapAndMissileEnvy_*` / `MissileEnvy_*Ends*` in `tests/test_card_interactions.cpp`.
   **Missile Envy's "highest Ops card" is the giver's effective Ops** too (owner, 2026-11-18):
   `highest_takeable_ops` / `missile_envy_may_take` value each card as
   `get_effective_ops(state, card, giver)`, no target region, so under Purge a 2 and a 1 tie, under
   Brezhnev Doctrine or Containment a 4 and a 3 tie, and the giver chooses; Vietnam Revolts (Ops spent in
   Southeast Asia, not on the card) does not count. The Ops the taker then gets carry the *taker's*
   modifiers (`grant_card_ops_to_ctx`). Until then the printed value decided and those ties were never
   offered. The behaviour digest did not move (E8). The replayer's hand cap (`_seed_missile_envy_hand`,
   `_cap_draw_deck`) values cards the same way, through `ts.Operations.get_effective_ops`. Pinned by
   `Card49_MissileEnvy_Giver*` / `_TakerModifiers*` / `_VietnamRevolts*` in `tests/test_cards_mid.cpp`.
   **Missile Envy with nothing to take is still handed over** (owner, 2026-12-02): when the opponent's
   hand is empty or holds only scoring cards, the player gets nothing, but the card goes to the opponent,
   who owes it on their next action round as usual. `trigger_missile_envy` used to return without the
   hand-over, leaving the card in the player's own hand -- where `keeps_own_card_location` (any hand, so
   that a pending tie choice keeps it) kept it, playable as an Event again every round. Pinned by
   `MissileEnvyWithNothingToTakeIsStillHandedOver` in `tests/test_bugs_regression.cpp`.
   **Owed Missile Envy may not be headlined** (owner, 2026-12-03): the force binds action rounds only,
   but while a player owes Missile Envy (`forced_card_player`, the card still in their hand -- the
   page's `MISSILE_ENVY_US/USSR` flag) the headline's `SELECT_CARD` leaves Missile Envy out, since it is
   owed for Operations and a headline plays it as its Event. The case is a Missile Envy played on the
   last action round: the recipient holds it through the next turn's headline and plays it on AR1.
   Pinned in `ForcedPlayBindsOnlyMissileEnvyAndOnlyInAnActionRound`.
   **The China Card is not offered when it strands a scoring card** (owner, 2026-12-02): when the scoring
   cards held are as many as the action rounds left, this one included (`scoring_cards_need_every_round` in
   `action_mask.cpp`, the same count that makes held scoring outrank the Missile Envy force and a trap's
   discard), the China Card is left out of `SELECT_CARD`. It was offered unconditionally, and played on the
   last round with a scoring card in hand it lost the game at the turn's end. Pinned by
   `ChinaCardIsNotOfferedWhenItStrandsAScoringCard`.
10. **A card in play is not in hand**: an Ops card stays in its owner's hand until the play finishes,
   so Grain Sales, Five Year Plan, Terrorism and Missile Envy skip whatever `resolving_card` names.
11. **Cancelling Cuban Missile Crisis is a choice, at two moments**: at the head of the payer's own
   action round (declining allowed and usual) and inside a coup they make (declining loses the game).
   Both are a `POINT_NODE` with `resolving_card == CUBAN_MISSILE_CRISIS` (US: West Germany or Turkey;
   USSR: Cuba); the coup's is asked before its die, and `ctx().pending_roll == RollType::COUP` tells
   the two apart. With one payer or none, `execute_coup` settles it inline.
12. **An opponent's card owes its Event in a headline too**: since P17 retired
   `CHOOSE_TIMING_BRANCH`, `Resolution::EVENT` on an opponent card means event-first and any `OPS_*`
   ops-first; `timing_branch` survives as internal state. `advance_after_ops` fires the owed Event on
   the headline path as well as the action round's (ts-replayer game 137, turn 4: Grain Sales takes
   Willy Brandt, whose Event must follow). A headlined card itself is excluded: it was played as its
   Event.
13. **Shuttle Diplomacy removes a battleground, and a country with it**, from USSR totals in Asia or
   Middle East scoring — only if there is a battleground to take (game 323, turn 10 AR1: Lebanon only,
   worth 5 to the US, not 8). Final scoring is exempt.
14. **Defectors cancels the USSR headline however it reaches the table**: the headlined case is
   settled by the check on `headline_us_card` in `step`; any other route (Five Year Plan, Grain Sales,
   Star Wars) fires it after commitment, so `trigger_defectors` cancels the *second* headline card
   where the USSR owns it and `headline_stage < 2` (game 313, turn 2).
15. **Each headline card resolves in its own frame**: `advance_headline_step` gives the second card a
   fresh `DecisionContext`, so per-event state such as the one-per-country visited bitmap does not
   carry over; lasting effects live in the state (game 92, turn 7: Colonial Rear Guards then
   Decolonization).
16. **A trap never holds a scoring card past the turn**: a scoring card is playable out of a trap when
   nothing in hand is eligible or the player holds as many scoring cards as action rounds left
   (game 63, turn 4 AR7).
17. **A headline ends with the stack empty**: `advance_after_ops` unwinds the stack on the HEADLINE
   path before advancing the headline, stopping at a frame holding an unanswered `SELECT_OP_MODE`
   (Ops still owed inside the headline).
18. **Always update tests when changing card logic**: add cases in `engine/tests/` for every new behaviour, interaction or edge case.

---

## 6a. The observation is not yours to change

Adding a feature, removing one, changing what a slot means or changing the width are representation
decisions that belong to the project owner. (An `obs_features` bit may also be a *rule bit*,
`obs_features::RULES`: no width and no change to the observation, but the rule a model's seat plays,
recorded with the model like any feature -- section 19.) Ask first. A network reads fixed slices, so a changed
observation never raises — the checkpoint loads and misreads, and a content change at unchanged
width slips past the width checks — and every checkpoint and `(seed, actions)` dataset is
invalidated (`CLAUDE.md`, "Never change the observation without asking"). Two standing
preferences: no large vector for a rare mechanism (a per-country or per-card bit for one card costs
84 or 110 floats), and a partial feature is worse than none.

**An approved addition is an appended block, not an edit of the base.** `obs_features`
(`include/ts/game_state.hpp`) names each optional block by a bit and gives its width
(`extra_width`); `extract_observation_features` (`src/observation.cpp`) writes the base — the same
code as `Observation::extract` — then each requested block in bit order. Bit 0 is retired with
`STAGED_CARDS` and never reused. A new block takes the next bit, appends after the existing ones,
and is mirrored in `ai/models/ladder_net.OBS_FEATURE_WIDTHS` (a test compares the two).

| bit | name | width | contents |
|:---|:---|---:|:---|
| 1<<1 | `OPS_BUDGET` | 3 | at SELECT_PLAY_MODE, `Operations::grant_ops_for_card(pending_op_card, decider)/5`, else 0; my per-card Ops modifier; the opponent's (Containment/Brezhnev +1, Red Scare/Purge −1, summed) |
| 1<<11 | `UNCAPPED_DEFICIT` | 0 | **no block: edits base board slots 24 and 25** (owner, 2026-11-26): the influence each side lacks to control the country, / 5 (`influence_deficit`), written without the base's cap of 2.0 (`BOARD_DEFICIT_CAP`, 10 points). Under the cap a margin past 10 froze the slot while slot 0 (my influence / 10) kept rising, and every network's placement probability climbed back to ~1 at 40-80 influence (runaway stacking). Clear, the base bit for bit (`ObservationFeatures.*` in `tests/test_observation_features.cpp`). In the default `--obs-features` of every new run since 2026-11-26; a trained state is branched into it with `--resume-add-features uncapped_deficit` |
| 1<<12 | `HONEST_CONTEXT` | 0 | **no block: edits base globals 80-82, 86, 87** (owner, 2026-11-26). OP_MODE (80-82) is the op mode's one-hot only in a frame spending Ops (`pending_op_card` set, no `resolving_card`, at a POINT_NODE or a coup/realignment die), 0 before the mode is chosen (SELECT_CARD, SELECT_PLAY_MODE, SELECT_OP_MODE) and in an Event's own placements; TIMING_OPS_FIRST (87) is 1 only there and only while `fire_owed_event`'s test holds (ops first on an opponent's card, not suppressed; the spender is the decider, or the roller at a die) -- the base reads `DecisionContext`'s default 0 as "ops first" on every fresh frame; ALLOW_EARLY_STOP (86) is the flat mask's CONFIRM_DONE (the base keeps a compatibility 1 in every influence Ops play), in the decider's view only since 2026-12-15 (section 30: 0 in the other view unless `LEAKY_STOP`). The engine's `DecisionContext` is unchanged. Tests: `ObservationFeatures.HonestContextSaysWhatTheStateSays` tracks every choice of 60 random games and checks the three at every decision type |
| 1<<13 | `RELATIVE_EFFECTS` | 0 | **no block: edits base globals 12-56** (owner, 2026-11-26): the effect bits in the observer's frame. The mirrored pairs `RELATIVE_EFFECT_PAIRS` (US's bit, USSR's): Containment / Brezhnev (6, 18), Red Scare/Purge (7, 8), CMC (11, 12), Quagmire / Bear Trap (14, 15), Death Squads (22, 23) read mine in the US's slot, so a USSR observer's are swapped; slots 12+43 / 12+44 read the observer's own first / second space attempt (the base shows the US's, and the USSR's 45/46 never). A US observer's view is unchanged. `--resume-add-features relative_effects` permutes an A39 state's USSR network's global input columns to match (`ai/training/feature_branch.py`) |
| 1<<14 | `LAST_PLAY` | 176 | **the opponent's last completed card play** (owner, 2026-11-29, P59; opt-in, not a default): for the perspective D with opponent O, read from `GameState::last_play[seat_index(O)]` (section 25): 84 floats, the change of O's Influence in each country during that play / 4, signed, uncapped; 84, the change of D's Influence during it, the same way; 5, how the card was used, one-hot (`PlayUse` EVENT, INFLUENCE, COUP, REALIGN, SPACE; an opponent's card played for Ops counts as its Ops mode, either order); the card's printed Ops / 4; whose Event it carries from D's side (+1 D's, -1 O's, 0 neutral); 1 if the play was made this turn. All zero before O's first play; a play in progress is not shown (the record holds the one before). Offsets `LAST_PLAY_*`. LadderNet joins the per-country parts to each country's row (26 -> 28 slots) and the 8 to the global group (`ai/models/ladder_net.py`, `_split_input`); `--resume-add-features last_play` widens a trained state by zero columns. Tests: `LastPlay.*` (`tests/test_last_play.cpp`) |
| 1<<15 | `OWN_KNOWN` | 0 | **no block: edits base card slot 2** (`KNOWN_OPPONENT_HAND`; owner, 2026-11-30, P60 form A; opt-in, not a default): slot 2 reads "a hand card whose holder is public" on both sides, so a side sees which of its own cards the opponent knows. Mine and known carries `MY_HAND` and slot 2, mine and hidden `MY_HAND` alone, the opponent's and known slot 2 alone (as in the base). Section 26 |
| 1<<16 | `COUP_LOSS_SLOT` | 0 | **no block: edits base board slot 7** (`BOARD_COUP_LOSES`, "a coup here loses the game"; owner, 2026-12-09): 1 exactly where a coup the perspective may make now would end the game in its loss as the coup plays it, `Operations::coup_loses_game` (at its own choice of a coup target only the targets that choice offers, `ActionMask::coup_choice_targets`; else `can_coup`) -- every country it can coup under a Cuban Missile Crisis it cannot pay off, otherwise a coup that lowers DEFCON (`coup_lowers_defcon`: Nuclear Subs spares the US's) at DEFCON <= 2. Clear, the slot every network before 2026-12-07 read: 1 for every battleground the mover can coup at DEFCON <= 2. In the default `--obs-features` of every new run since 2026-12-09; `--resume-add-features coup_loss_slot` branches a trained state into it. Section 28 |
| 1<<17 | `TURN_RECORD` | 2690 | **the turn record** (owner, 2026-12-14, P65 "Level 1"; the layout decided the same day; opt-in, not a default, no training name yet): `GameState::turn_record` (section 29) from the perspective D, 192 rows of 14 floats, then 2. A row per entry: present; who (+1 D, -1 the opponent, 0 nobody); the decision type, primary, secondary, flags and card being resolved as raw integers (identities an encoder embeds, unscaled); the country (raw, -1 none); D's influence there before, the opponent's before, D's after, the opponent's after (/ 10); DEFCON after / 5; VP after from D's side / 20. Rows past the count are 0; then the count / 192 and the overflow flag. Clear, nothing is appended. `ai/models/ladder_net.py` reads it only through a record reader (`ai/models/record_encoder.py`, P65 step 3's offline forms: the attention encoder `--ladder-record-*`, the summary path `--ladder-summary-tokens`, the entity scatter `--ladder-record-scatter-dim`, the GRU `--ladder-record-gru-dim`), never as numbers, and refuses the bit without one |
| 1<<18 | `LEAKY_STOP` | 0 | **an OFF switch** (owner, 2026-12-15; section 30): since then `HONEST_CONTEXT`'s global 86 (ALLOW_EARLY_STOP, the mask's CONFIRM_DONE) is the decider's alone and reads 0 in every other view, since whether the mover may stop or pass can turn on its hidden hand. Set, global 86 is the decider's value in every view, as every engine before then wrote it: only to reproduce that view (comparisons, old records). Training name `leaky_stop`, never a default |
| 1<<2 | `HEADLINE_REVEAL` | 0 | **no block: edits the base's card rows** (owner, 2026-10-20). While the side holding Man in Earth Orbit alone chooses its headline, the opponent's -- chosen first and revealed (`SpaceRace::revealed_headline`) -- shows as `KNOWN_OPPONENT_HAND` with `ACTIVE_CARD` = `ACTIVE_NEXT`, as the second headline does while the first resolves; the base layout leaves it hidden. The first bit that changed base slots (bits 7, 8, 11-13, 15, 16 and 18 do too), so a model reads it only if trained with it and every other model's view is unchanged. A new network reads it by default since E8 (`tools/train.py --obs-features`) |

**The extractor computes each country's control once** (2026-10-06) and reads it everywhere —
control features, realignment neighbour counts (from a list of the 112 borders), regional scoring
(`Scoring::evaluate_region_with_control`) — takes placement and coup legality from
`Operations::placeable_countries` / `coupable_countries`, and copies static board features from a
per-side table: 7.7 → 4.6 µs per observation, bit-identical on 318,198 observations. Any change here
must stay bit-identical: `tests/engine_logic/test_observation_golden.py` pins it.

---

## 6b. A state that keeps its legal mask: `CachedState` (2026-10-06)

`include/ts/cached_state.hpp` keeps a state's flat mask with it, for the C++ containers that own
states (the search tree, the batch runner), so validating a step, auto-advance and the next
decision share one mask generation (3.15 → 1.19 per search node).

* **The state is private.** `state()` is a const reference; the only mutable access is `modify(f)`,
  which invalidates the mask before and after `f`; `step`, `step_flat` and `auto_advance` go through
  it, so a write that skips invalidation does not compile.
* **One write keeps the mask: `set_rng`.** The mask reads neither the RNG nor the three die-roll
  fields `step` clears before validating (`CachedState.MaskIgnoresRngAndLastRolls`), which lets a
  search child be validated against its parent's mask.
* `StateMachine::step(state, action, legal)` validates against a mask the caller holds for exactly
  this state (the two-argument form generates it); `Engine::auto_advance_step(state, max,
  final_mask, &valid)` hands back the mask of the decision it stops at.
* **Checked as well as argued.** `set_mask_cache_checks(true)` regenerates the mask on every cached
  read and aborts on a difference; the engine's CachedState tests and `tests/conftest.py` (the whole
  Python suite) turn it on, and `CachedState.PlaysExactlyAsThePlainEngine` plays 100 random games
  side by side byte for byte.

Python's `GameState` is the plain struct with no cache, so nothing Python writes can leave one stale.

---

## 6c. What each Event did to VP and DEFCON: `last_event_tracks` (2026-10-19)

A step can resolve several Events -- the second headline commit resolves both headlines, Missile
Envy fires the card it takes -- and a log that compares the state before and after the step sees
only their sum. At turn 8's headline of the workbench game `nuclear_test_ban`, Nuclear Test Ban's
+1 VP for the US and Pershing II's +1 VP for the USSR netted to nothing and neither was logged.

* `GameState::last_event_tracks` (with `last_event_track_count`) holds one `EventTrackRecord`
  (card, VP delta toward the US, DEFCON delta) per Event of the current step that moved either
  track, in the order each finished. `StateMachine::step` clears it with `last_roll`; like the
  die-roll fields, the mask never reads it, so `CachedState` validation is unaffected.
* It is written in one place: the public `CardHandlers::trigger_event` and `handle_event_step`
  run their private bodies (`run_trigger_event`, `run_event_step`) and record the change. An
  Event that set off another is recorded **net** of it -- the inner one recorded itself first --
  so Missile Envy taking Nuclear Test Ban records Nuclear Test Ban's VP once.
* Display only: no rule and no observation reads it, and games are bit-identical. A change outside
  an Event (Flower Power's charge, U-2 Incident's rider, the turn's cleanup) has no record.
* Six slots, the depth `ctx_stack` nests Events to; a seventh is reported through
  `report_anomaly` rather than dropped silently. Tests: `StateLifecycleTest.HeadlineState_EachEventRecordsItsOwnTrackChange`,
  `StateLifecycleTest.EventTracks_NestedEventIsRecordedOnce`.

## 7. Why hand knowledge lives in `CardLocation`

`card_locations` distinguishes `HAND_US_KNOWN` from `HAND_US_UNKNOWN` (and the USSR pair) rather
than carrying a parallel "known" bitset, and the bare `HAND_US` / `HAND_USSR` names deliberately do
not exist:

```
UNAVAILABLE=0  DRAW_DECK=1  HAND_US_UNKNOWN=2  HAND_US_KNOWN=3  HAND_USSR_UNKNOWN=4
HAND_USSR_KNOWN=5  DISCARD_PILE=6  REMOVED_FROM_GAME=7  ONGOING_EVENT=8  PEEKED_TEMP=9
HEADLINE_COMMITTED=10
```

A holder always knows their own hand, so "known" can only mean known to the non-holder; one field
costs no bytes and makes knowledge monotone for free (every write that moves a card out of a hand
overwrites its knownness, where a bitset would need clearing at a hundred-odd sites).

Access goes through `is_in_any_hand`, `in_hand_of`, `known_to_opponent`, `hand_of`, `hand_holder`
and `revealed`, never a bare comparison: removing the bare names turned ~50 sites that would have
silently treated a known card as not in hand into compile errors. **Do not reintroduce them.**

A known hand card behaves identically to an unknown one in **every rule** and differs **only in the
observation**: an opponent-held card is `KNOWN_OPPONENT_HAND` when known and folds into
`DECK_OR_HIDDEN` when not (anything else would leak the hand); to its holder both are `MY_HAND`.

---

## 8. Free-coup events must go through `Operations::can_coup`

An event that grants a coup outside the ordinary Operations path gets no target validation for
free: `can_coup_or_realign` (`src/ops.cpp`) holds the opponent-influence requirement, the DEFCON
regional restrictions, NATO and The Reformer. Ortega Elected in Nicaragua (#91) and Che (#107) once
built their own target lists and offered illegal coups (one took DEFCON to 1 and won); both now call
`Operations::can_coup` at the target mask and where the target is applied
(`tests/engine_logic/test_free_coup_target_legality.py`). Any new free-coup event must do the same.

Unrelated and correct: `resolve_defcon_one_loss` (`include/ts/defcon.hpp`) makes the **phasing**
player lose regardless of who drove DEFCON down. That is the rule.

---

## 9. Fixed: UN Intervention's companion mask was unfiltered (ENG-1)

The companion decision offers only opponent-associated, non-scoring cards (a `UN_INTERVENTION` case
in `get_event_action_mask`'s `SELECT_CARD` switch); since the audit (§12) UN Intervention is not
offered as an Event at all without such a card. History: ENG-1, in `BUGS.md`'s history.

## 9a. Not an issue: "UN Intervention for Ops dead-ends the game" (retracted 2026-09-23)

A P23 census reported an empty mask after `OPS_INFLUENCE` for UN Intervention (seed 231357, turn 4,
AR 5). **The game had ended**: a pending We Will Bury You pays the USSR 3 VP on any non-Event play,
taking -18 to -20, and the census had not checked `is_terminal`. The engine is correct. It did
expose a merged-view defect, fixed: "the commit ends the game" now offers `OPS_INFLUENCE` as the
bare commit (`tests/bindings/test_merged_influence.py`, `p23_wwby_pending_position.json`).

## 10. The era transitions do not reshuffle the discard (fixed in E6, 2026-09-28)

`StateMachine::finish_end_turn` adds the Mid War cards at turn 4 and the Late War cards at turn 8
with `add_era_cards_to_deck` and nothing else (rule 4.4: the discards stay in the discard pile); the
discard is reshuffled only when a draw runs the deck out (§13). Until E6 both transitions
also reshuffled the discard, so every pre-E6 checkpoint trained on that deck; the converter missed it
because it sets hands from the log. Held by `EraTransitionKeepsTheDiscard.*`
(`tests/test_bugs_regression.cpp`) and
`test_the_era_transitions_leave_the_discard_pile` (`tests/engine_logic/test_hand_knowledge_triggers.py`).

## 11. A card's Event handler does not place the card (fixed in E6, 2026-09-29)

Where a played card goes is decided in one place: every site that fires an Event asks
`CardHandlers::event_has_effect`, and `relocate_played_card` removes a starred card whose Event
happened and discards everything else. Prerequisites live in `can_trigger_event`, board conditions
(Kitchen Debates, Our Man in Tehran) in `event_has_effect`; a handler never writes its own
`card_locations` entry. (Kitchen Debates broke this until E6 and the E5 models learned to replay it;
`KitchenDebates_*`, `test_kitchen_debates_*`.) A special case in `relocate_played_card` belongs in
`event_has_effect` instead.

---

## 12. Rules audit, 2026-09-28

Every card handler, the Ops/coup/realignment/war code, scoring, the space race and the turn sequence
were read against `rules/cards.json`, `rules/rules.md`, the FAQ and struggler's rulings table; the
map and card table match struggler's field by field. Each change is pinned by
`tests/test_rules_audit.cpp` (or the test named) and shown to fail with its fix reverted:

| rule | before | source |
|:---|:---|:---|
| A war's defender's **superpower** counts as an adjacent controlled country (-1) | only the 84 countries were counted: a USSR Brush War on Mexico, a US one on Afghanistan, rolled a point too high | Rule 2.1.5 (superpower spaces count for "events and realignments"); FAQ under Brush War (a reversal of an earlier ruling) |
| The region-bonus ladder falls back to the event's **modified grant**, not the card's printed Ops | an Olympic boycott under Vietnam Revolts fell to the card's printed 2 on leaving Southeast Asia, losing two of the event's four Ops | `DecisionContext::ops_plain`, set by `Operations::grant_*_ops_to_ctx`. Rule 7.4.3 for "modified" |
| **UN Intervention** is an Event only with an opponent-associated card in hand | offered and fizzled, which cancelled a pending We Will Bury You for nothing | Card text; FAQ card #32 |
| **We Will Bury You** settles on a trapped US round | a Quagmire discard round skipped the check and the 3 VP waited for the next card play | Card text: UN Intervention was not played in that round |
| **NORAD** arms on DEFCON *moving* to 2 | Cuban Missile Crisis or How I Learned setting 2 at 2 armed it | Card text: "moved to 2" |
| **U-2 Incident** reaches UN Intervention played through Grain Sales | the route paid nothing | Card text |
| **Summit** counts regions without Shuttle Diplomacy or Formosan Resolution | both scoring-only effects moved Summit's die | FAQ card #73; card #35 "for scoring purposes only". `Scoring::dominates_or_controls` |

**Checked and left as it was: event-granted Ops take the Ops modifiers** (Containment, Brezhnev
Doctrine, Red Scare/Purge apply to Ops from CIA Created, Lone Gunman, ABM Treaty, the Olympic
boycott, Grain Sales, KAL-007, Glasnost, and to the coups of Junta, Che, Ortega and Tear Down This
Wall). Deluxe rule 7.4.3 and 7.4.2's Example 3 say so; the FAQ line "Ops from events are not
affected" is contradicted by the rulebook, which outranks it. The `*_OpsModifiers_Suite` tests in
`test_card_edge_cases.cpp` pin this reading.

These fixes define engine **E7** (`research/findings/engine/engine_revisions.md`); each is on a rare
situation. The human corpus (`tests/replayer`) passes with them.

---

## 13. A draw that runs the deck out reshuffles there, inside an Event too (ENG-4, 2026-10-19)

Three places draw from the deck: the deal (`StateMachine::deal_cards_to_hands`), Our Man in
Tehran's five (`trigger_our_man_in_tehran`, `src/events/mid_war.cpp`) and Ask Not's replacements
(its confirm in `src/card_dispatcher.cpp`). All three treat the deck running out the same way: a
draw that finds it empty, or takes its last card, reshuffles the discard pile into it **at that
moment** (`StateMachine::reshuffle_discard_into_draw`; rules.md's Reshuffle Invariant), and the
draws still owed come from the new deck. Until ENG-4 the two Events drew at most what the deck held
and left the reshuffle to the next deal: in the human corpus, at turn 7 AR2 of ts-replayer game 207
(Tehran, two cards in the deck), turn 7 AR6 of game 314 (Tehran, three), turn 6 AR4 of game 156
(Tehran, exactly five) and turn 7 AR7 of game 272 (Ask Not, two from two), the log prints
`*RESHUFFLE*` inside the Event.

* **Tehran's peek stays out of the new deck.** The cards already drawn are at `PEEKED_TEMP`, not
  in the pile; Tehran itself is still in hand or `HEADLINE_COMMITTED` (§11). **Ask Not's own
  discards go in**: they are in the pile when the deck runs out, and the Reshuffle Invariant makes
  no exception for cards discarded this turn.
* **The empty deck reveals what it reveals at the deal.** At the deal both hands become public:
  every card not in a hand is. Ask Not does the same (`reveal_both_hands`). Tehran reveals the USSR
  hand only: the US sees the peek and can name the USSR hand, but the USSR cannot tell the US hand
  from the cards being looked at. A card drawn after the reveal is hidden again, as at the deal.
* **Aldrich Ames is a standing reveal, the others are one-offs.** It shows the US hand "for the
  remainder of the turn", so a card the US draws while `ALDRICH_AMES_ACTIVE` is set -- Ask Not's
  replacements -- enters `HAND_US_KNOWN`. Every draw takes its location from
  `drawn_hand_location`; the flag is in `TURN_CLEANUP_MASK`, cleared before the next turn's deal,
  so that deal is hidden. Cards the USSR saw and the US keeps stay known, like any seen card.
  Tests: `test_hand_knowledge_triggers.py::test_ask_not_replacements_under_aldrich_ames_are_known`,
  `::test_aldrich_ames_does_not_reach_the_next_turns_deal`.
* **The PRNG stream is untouched unless the deck runs out.** The pool is rebuilt only after a draw
  empties it, so a deck holding more than Tehran's five, or more than Ask Not's redraws, is drawn
  exactly as before. This still moves the engine's behaviour digest (`runner`, `rollout` and `mcts`
  sections; `tools/lib/engine_behaviour.py`), so it defines engine **E8**
  (`research/findings/engine/engine_revisions.md`).

Held by `Card108_OurManInTehran_ShortDeckReshufflesMidDraw`, `_DeckOfFiveReshufflesAfterTheDraw`,
`_LongDeckLeavesThePileAlone`, `Card77_AskNot_RedrawEmptiesTheDeck` and
`_DeckRunsOutBetweenRedraws` (`tests/test_cards_mid.cpp`).

## 14. The deal alternates, the USSR first (ENG-5, 2026-10-22)

`StateMachine::deal_cards_to_hands` deals one card at a time, USSR then US, and a hand already at
the target (8 on turns 1-3, 9 after) sits out. Until ENG-5 it filled the USSR hand completely and
then the US hand. The rules do not name an order ("deal" each player up to the hand size, §4.2 of
`rules/rules.md`), and the order is invisible unless the deck runs out partway through the deal --
which happens on **every turn 3**, when the last few Early War cards are dealt before the
reshuffle. Filling the USSR first gave the USSR nearly every card left in the old deck; the US drew
almost entirely from the reshuffled discard pile. That made a card the USSR missed on turn 2 near
certain to reach it on turn 3, so the bots valued the USSR's turn-2 draws at almost nothing
(an Op +0.05 pp, against about 1.3 pp on every other turn).

* **The human games alternate.** In the ts-replayer corpus all 274 games that reach turn 4
  reshuffle at turn 3. Of the 9.2 Early War cards on average not yet discarded at that deal (the
  hands' kept cards and the deck), the US's turn-3 hand holds 3.8 (at least 3 in 247 games) and the
  USSR's 4.3; a USSR-first fill leaves the US only the one or two cards it kept from turn 2. The USSR's half-card excess is what a USSR-first alternation gives an odd
  number of cards. The reference engine (`external/struggler`, `_deal_to_limit`) alternates USSR
  first too.
* **Every seed deals different hands.** The PRNG draws the same number of times, but the draws
  alternate between the hands, so from turn 1 a seed's hands are not E8's. The distribution of a
  deal is unchanged except when the deck runs out partway through it. The behaviour digest moves in
  every section (`runner`, `state`, `rollout`, `mcts`), so this needs a new engine epoch.
* **A forced deal is still per player** (`GameState::set_forced_deal`): each hand's queue is drawn
  in order whenever that hand's turn comes, so a recorded deal is replayed whatever the interleaving.

Held by `CardEdgeCasesTest.Deal_AlternatesSoAShortDeckIsShared`, `Deal_USSRDrawsFirst` and
`Deal_AFullHandSitsOut` (`tests/test_card_edge_cases.cpp`).

---

## 15. Review fixes (2026-10-28)

* **One VP award** (`award_vp`, `include/ts/victory_points.hpp`): clamps to [-20, 20], ends the
  game at either end, and leaves a finished game's score alone. Every event, scoring and space
  award goes through it -- about 40 sites used to clamp by hand, and some forgot the game end.
  Two rare bookkeeping changes follow: Flower Power's penalty on the war that just won the US the
  game no longer leaves 18 VP under GAME_OVER, and Special Relationship's winning 2 VP no longer
  opens a placement in a finished game.
* **We Will Bury You settles on the US's next action round, however it goes**
  (`settle_we_will_bury_you`, `src/state_machine.cpp`): a card played, a trapped discard, a pass
  holding only the China Card, or a round started with an empty hand (which used to be skipped,
  leaving the 3 VP for whenever the US next played a card). Only UN Intervention's Event answers
  it (owner, 2026-10-28). Its DEFCON-1 loss goes through `resolve_defcon_one_loss`, so a US forced
  into it off this card's Ops is recorded as provoked like every other forced DEFCON loss.
* **Out of range is refused, never a confirm.** `encode_micro_action_212` returns -1 for anything
  no slot encodes (an out-of-range id, `NONE`, the retired `CHOOSE_TIMING_BRANCH`), and
  `decode_flat_action_212` returns a `NONE` action for an index outside the space; both are refused
  by `StateMachine::step`, and `Engine::step_flat` checks the bound itself. A failed placement in
  Canada (id 0) is refused rather than read as "stop the Ops".
* **`RegionScoreSummary` reports what a scoring counted**: `ussr_*_scored` and
  `shuttle_diplomacy_applied` beside the board's counts, so the page shows Shuttle Diplomacy's
  adjusted counts from the engine instead of re-scoring the board to find them.
* **`anomalies_reported()`** (`include/ts/invariant.hpp`) counts this thread's `report_anomaly`
  calls, so a caller that must stop at one (the human-replay converter) can check it.
* Shared instead of copied: the Ops-budget ladder (`withdraw_conditional_ops_bonus`),
  `SpaceRace::advance_to`, Muslim Revolution's targets (`MUSLIM_REVOLUTION_TARGETS`) and the
  forced-removal auto-advance (`forced_event_target`). Dead: the `CHOOSE_TIMING_BRANCH` step handler
  (the mask cases stay, empty), `war_helpers::is_war_card`, `CardInfo::requires_context_push` /
  `switches_priority`, and the unused `forced_roll` of `CardHandlers::trigger_event`.
  `GameState::pop_context` on an empty stack is an invariant failure.

The behaviour digest is unchanged except for the We Will Bury You DEFCON-1 classification (its
`runner` section hashes each game's ending reason); no decision or result moved. Tests:
`tests/test_review_fixes.cpp`.

## 16. A card played on a pushed frame (ENG-6, E8 in place, 2026-11-02)

Events nest on `ctx_stack`, and Ops finishing on a pushed frame were taken to be Ops an Event granted.
Grain Sales fired through another card's Event breaks that: the card it draws is played on the frame
pushed for Grain Sales, a real play. The drawn card used for Ops stayed in the US hand, playable again;
an opponent's card's Event never fired, behind the depth guard; and a card played as its Event or for
Space went on to the next action round with the frame still pushed. In stats game b97d05b2, at turn 10's
headline, the US headlines Star Wars, takes Grain Sales, draws NORAD and places three Influence, and
NORAD was still in hand at the end of the game.

`advance_after_ops` now settles such a card first (`settle_card_played_on_pushed_frame`): still in a
hand is what separates it from granted Ops, whose card is placed as soon as its Event is triggered --
the same test the base frame uses. `finish_play_without_ops` unwinds the Event and Space endings. The
depth guards on the base frame's owed Event stay: a pushed frame starts zeroed, which reads as
OPS_FIRST. Tests: `PushedFrame.*` in `engine/tests/test_rules_audit.cpp`.

A Coup or a Realignment finishes from the die roll, whose `decision_player` is `NONE`, and
`is_opponent_card(card, NONE)` is false: the drawn card's Event was dropped and the card discarded
unplayed, where the same Ops as Influence fired it (the USSR's Grain Sales, the US coups with the
drawn Quagmire: no Quagmire, NORAD stays, no forced discard; T8 AR1 of a twilightstruggle.app game).
The spender is now `roll_actor` when the decision is nobody's. Tests:
`tests/engine_logic/test_grain_sales_drawn_card_event_after_roll.py`.

**Who spends the Ops is the player whose hand holds the card (`ops_spender`, 2026-11-19).** The
three places that decide whether a card played for Ops owes its Event, or whether it leaves the
game -- the pushed-frame settle above, the action-round and the headline branches of
`advance_after_ops` -- each took the spender from a different field (the decision player, the
phasing player), and each was wrong for a card Grain Sales moved into the US hand during the USSR's
round or headline. Played by the **USSR for Ops** (Ops first, its Event after) or **headlined** by
the USSR, the drawn USSR card's Event was dropped in every Ops mode, Influence included, and a
starred US or neutral card the US played for Ops was removed from the game as if its Event had
occurred (Marshall Plan under a USSR headline of Grain Sales). Played by the US itself, or by the
USSR for its Event, they were already right (the Event-first Coup/Realign case is the fix above).
All three now ask `ops_spender(state, card)`: the hand's owner, the phasing player for a card in no
hand (the China Card, one already placed). The Event itself is fired by one function,
`fire_owed_event(state, card, spender)`, which the three places call after their own guards (depth,
headline cards) instead of each carrying a copy of the conditions. A US or neutral card the US plays for Ops fires no
Event, and a starred one is discarded, not removed, in every path. Flower Power was right in all of
them and is pinned: the US pays 2 VP for a drawn war card played for anything but the Space Race.
Tests: `tests/engine_logic/test_grain_sales_drawn_card_by_trigger.py`.

## 17. Eagle/Bear Has Landed may not discard a scoring card (ENG-7, E8 in place, 2026-11-04)

Space Race box 6 lets its holder discard a held card at the end of the turn, and the discard runs
before the held-card check (`end_turn`, then `finish_end_turn`). Its mask offered every card in the
hand, scoring cards included, so a player holding one threw it away instead of losing for holding it.
E8's top network had learned to: holding a scoring card at that decision, it discarded it 29 times of 30
(4,000 sampled self-play games, 0.73% of them; none after the fix). Scoring cards may never be
held (rules.md, the held-card invariant), so the mask now leaves them out; holding only a scoring card,
the pass is all there is, and the check then ends the game. The step refuses one too, since the mask
decides legality. Tests: `SpaceRace_Box6_EagleBearHasLanded_*` in `engine/tests/test_card_edge_cases.cpp`.

## 18. An event-first Event opens nothing to the Ops after it (ENG-8, E8 in place, 2026-11-06)

Influence placed by Operations goes in, or next to, a country holding friendly Influence at the start
of the action round (rules.md, Adjacency Requirement). `begin_op_mode` took that snapshot
(`DecisionContext::start_influence_nodes`) when the Ops began, which on an opponent's card played
event-first is after the Event, and `Operations::can_place_influence` tested the target country against
the current board. So the USSR playing The Iron Lady event-first, with nothing in or next to Argentina,
could stack all its Ops there and reach Chile, Uruguay and Paraguay off the Event's own point.

Now the event-first branch of `SELECT_PLAY_MODE` takes the snapshot on the Ops frame before it pushes
the Event, and `begin_op_mode` keeps it, dropping any country the Event emptied: the fix withholds what
the Event gave and gives back nothing it took, so removal Events play as before. The target country,
like a neighbour, must hold friendly Influence now *and* in the snapshot. Bits above country 83 mark
the snapshot's owner (an unmarked one, from an older save, gates neighbours only) and a *pending* one,
taken before the Event: it answers its owner at once but gates the other side's question -- the
observation asks both -- only once the Ops begin, when a snapshot always has. The observation therefore
moves only where an Event gave the phasing player Influence; `test_observation_golden.py` is unchanged.
1 of 2,000 seeded random games plays differently. Tests: `Card83_TheIronLady_*` in
`engine/tests/test_cards_late.cpp`.

## 19. An opponent-held card's Event is offered only where it can fire -- a rule bit (ENG-9, 2026-11-06)

Before ENG-9 the play-mode mask offered EVENT on an opponent's card unconditionally, so one whose
prerequisite is unmet (NATO before Warsaw Pact Formed or the Marshall Plan, Solidarity, the flag-gated
Events, The Cambridge Five in the Late War, Star Wars with the US not ahead) fizzled into an
event-first Ops play. The fix asks `can_trigger_event` for the player the Event fires for.

It is a **rule bit**, `obs_features::OPP_EVENT_GATED` (bit 3, no width, in `obs_features::RULES`):
every earlier network plays the fizzle (about once a game) and chooses its Ops differently without it,
so a network plays the rule it was trained with. Each seat's rule bits live in
`GameState::seat_rules`, which every mask, step validation and auto-advance reads
(`seat_obs_features`, `seat_both`, `seat_plays_rule`). **Zero is the rule from before every rule
bit**: a bare state and every pre-bit network play it, and the unseated engine's digest is E8's.

Who sets the seats: a harness seats each model from its feature set (`bindings/AGENTS.md`); a
**search plays both sides of its tree under its own network's rules** -- `BatchedSearch::reset` and
`RolloutBatch::add` `seat_both` the roots they copy, the Python trees `ts_env.seat_tree` -- since the
network models both players, so an old and a new model can search against each other; the web page
seats a person's side with every rule bit (the current rules) and only the auto-play side with its
model's (`web/ui/AGENTS.md`).

Tests: `*OpponentEvent*`, `*NATOEvent*`, `*Solidarity*`, `UnseatedStatePlaysThePreFixRule` in
`engine/tests/test_bugs_regression.cpp`; `tests/bindings/test_obs_rule_bits.py`,
`tests/training/test_search_mixed_rules.py`.

## 20. A region bonus pays only for Ops spent in its region (ENG-10, E8 in place, 2026-11-07)

The China Card's Asia bonus and Vietnam Revolts' Southeast Asia bonus are granted up front and
withdrawn on the first Op spent outside their region -- the ladder: all in Southeast Asia keeps both,
elsewhere in Asia forfeits Vietnam Revolts, outside Asia forfeits the China Card's too. The withdrawal
ran only *after* the Op was spent, and the masks checked the ladder only in part: the influence mask
asked the China Card's rule *or* Vietnam Revolts', never both, and the realignment mask asked neither.
So the last bonus Op could go anywhere -- with the China Card under Vietnam Revolts, five Ops in
Southeast Asia and the sixth in India; a realignment's final bonus roll in Iran.

The ladder is now one function, `Operations::budget_if_spent_in(state, player, country)`, which the
withdrawal (`withdraw_conditional_ops_bonus`) applies and `Operations::mask_region_budget` asks for
every influence and realignment target: a target is offered only if the Ops already spent plus its
cost (its Influence cost, or 1 for a roll) fit the budget spending there keeps. 19 of 2,000 seeded
random games play differently. Tests: `RegionBonusBudget.*` in `engine/tests/test_bugs_regression.cpp`.

## 21. Canonical placement order -- two rule bits (P43, owner 2026-11-07)

A run of one side's placements reaches the same board in many orders, so a per-step policy has no
pressure on order (`research/plans/P43_canonical_placement_order.md`). `obs_features::CANONICAL_FIRST`
and `CANONICAL_LAST` (bits 4 and 5, no width, in `obs_features::RULES`, at most one per seat) make a
seat place every **placement run** in non-decreasing rank of its order, so every board a run can reach
has one action sequence. The helpers are `ts/canonical.hpp`.

* **The runs** (`canonical::run_order`): the setup's three (USSR 6; US 7; US 2), every Ops influence
  play (`DecisionContext::is_ops_influence_play`), and the event runs of `canonical::EVENT_CARDS` --
  placement and removal runs each verified to reach exactly free order's boards. Coups, realignments
  and every other event stay in free order.
* **The order** (`MapData::placement_rank`, the important-last rank, a permutation of 0..83): regions
  from least to most scoring weight (Africa, South America, Central America, Asia, the Middle East,
  Europe), non-battlegrounds before battlegrounds within each, Europe's battlegrounds last as Italy,
  France, West Germany, East Germany, Poland; ties by id. CANONICAL_FIRST is its reverse (83 - rank).
* **The floor** (`DecisionContext::canon_floor`, `canon_tag`, `canon_left`): 1 + the rank of the last
  country placed, the run it belongs to (`canonical::run_tag`, constant through a run) and the points it
  left. `StateMachine::step` (around `step_impl`) writes them after a placement in a covered run and
  clears them after anything else in the frame; only for a seat playing a canonical bit, so every game
  without one is unchanged (the behaviour digest did not move). A save writes them only when set.
* **The dead-end release** (owner): where a run has points left and free order has a target but none is
  at or above the floor -- an Ops point that would cost 2, a capped event run that jumped too high --
  the mask offers free order's targets for that choice, and the run goes on canonically from the
  country chosen. So a run reaches exactly free order's boards, never more and never fewer; a board
  reached through a release may also have a canonical sequence (uniqueness is lost only there).
  CONFIRM_DONE still follows free order.
* **V3, a learned order** (`obs_features::CANONICAL_LEARNED`, bit 6, owner 2026-11-07): the run's order is
  the deciding network's own priority, its logits over the 84 countries at the run's first decision,
  highest first. The engine cannot compute it, so the harness gives it: `canonical::priority_wanted` says a
  LEARNED run is opening without its order, `canonical::set_run_priority` stores the ranks in
  `GameState::canon_prio` (tagged with the run, cleared when it ends; saved only when set). A placement in a
  LEARNED run without its order is **refused** unless it is forced (one legal target), so a harness that forgets
  fails loudly instead of playing some order nobody gave.
* **Seeing the run's order** (owner): `obs_features::PLACEMENT_LEGAL` (bit 7) puts the decider's legal mask in
  slot 19 during its placement decisions -- correct, but it changes the slot at 71% of them and made V1 worse at
  400M. `PLACEMENT_ORDER` (bit 8, 2026-11-08) keeps slot 19 as access and marks only the countries the run's order
  blocks now as 0.5 (0 no access, 1 access), while a floor is in force and not released. Both edit a base slot at no
  width, so only a model trained with the bit reads them so.
* **A person plays none of them** (`obs_features::PERSON_RULES` for the page's current rules: ENG-9's bit and §22's
  `OWN_EVENT_GATED`).

Tests: `CanonicalPlacement.*` in `engine/tests/test_canonical_placement.cpp` -- every setup board reached
by exactly one sequence, exhaustively, for both orders; and on Ops plays and covered event runs from 120
random games, the boards a canonical seat reaches equal free order's, exhaustively per run, for both
orders. `tests/bindings/test_canonical_placement.py`.

## 22. A person's rules: events that would do nothing, and discards that tell (owner 2026-11-11)

A **rule bit** of no width, in `obs_features::RULES` and `PERSON_RULES` (a person plays it; no training
name, so no network does), and a retired one whose rule every seat now plays. Unseated, `OWN_EVENT_GATED`
is the rule from before it.

* **`OWN_EVENT_GATED`** (bit 9): a seat's own or neutral card offers its Event only where
  `CardHandlers::event_has_effect` says something would happen. That already covered Our Man in Tehran and
  Kitchen Debates; for a seat playing the bit it also covers **One Small Step** (only behind in space) and
  **Wargames** (only at DEFCON 2), whose Events are nothing but their "If ...". Played anyway (a headline),
  such a card did not occur, so a starred one is discarded rather than removed (`relocate_played_card`).
  Without the bit both cases return true, as before: offered, nothing happens, removed.
* **Discards that tell: always asked** (bit 10, `ALWAYS_ASK_DISCARD`, retired 2026-12-14). Blockade and Latin
  American Debt Crisis ask the US whether to discard a card of 3+ effective Ops even when it holds none; its one
  legal answer is then CONFIRM_DONE (West Germany cleared; the USSR's doubling). Resolving at once told the USSR
  the US hand held no such card, which at a table nobody learns. Missile Envy's giver is asked even when only one
  non-scoring card has the highest Ops: the `SELECT_CARD` a tie gets, its one legal answer that card (no "done");
  exchanging at once told the Missile Envy player there was no tie. From 2026-11-11 (Missile Envy 2026-11-18) this
  was a rule bit a person played, read on either seat; since 2026-12-14 (owner: "Delete shortcuts") the automatic
  branches are gone and every seat is asked (`trigger_blockade`, `trigger_latin_debt_crisis`,
  `trigger_missile_envy`; the answers are `CardHandlers::handle_event_step`'s). With auto-advance the game is the
  same as on the old automatic path, one forced micro-step longer, except two context slots the asked path leaves
  set, which the observation reads while the taken card resolves: Missile Envy's question frame stays under the
  taken card's Event (card 49's ACTIVE_CARD slot "suspended", observation.cpp's chain), and `remaining_steps` 1
  survives into the `SELECT_OP_MODE` of an opponent's card taken for its Ops (global REMAINING_STEPS 1/7). Under the
  automatic path those slots differed with whether the giver had a tie, so they told the Missile Envy player what
  the question now hides; asked always, they are uniform. The bit stays reserved and is never reused: it is outside
  `RULES` and `PERSON_RULES`, still accepted by `seat_obs_features` (in `ALL`) as a no-op so records of builds that
  seated it replay, and read by nothing. Records of builds that did not ask are answered by the replay
  (`tools/lib/game_stats.py` `_unasked_answer`); the belief sampler no longer reads "asked, so the hand allowed a
  choice" off these questions (bindings/AGENTS.md).

The page also has a display-only hook here: `StateMachine::pause_between_headlines` (thread-local, off
except inside the wasm `ts_first_headline_json`) stops a copy of the game between the two headlines, so the
first headline's VP can be shown alone. The paused copy stands on no decision: the pause leaves the first
headline's last frame in place, so `ts_first_headline_json` sets it to `DecisionType::NONE` before building the
display state -- which builds the legal masks, and on a spent `POINT_NODE` reported a false "POINT_NODE with no
legal target" anomaly with the whole state (2026-12-02).

Tests: `OwnEventGated*`, `BlockadeAsksWithNothingToDiscard`, `LatinAmericanDebtCrisisAsksWithNothingToDiscard`,
`MissileEnvyAsksWithOneCandidate` in `engine/tests/test_bugs_regression.cpp`.

## 23. Star Wars may not take UN Intervention in a headline (2026-11-18)

UN Intervention "cannot be played during the Headline Phase", and a card the US comes by during its
headline is played in that headline. Grain Sales already refused it (its drawn UN Intervention offers only
CONFIRM_DONE, the hand-back; `SELECT_PLAY_MODE` in `action_mask.cpp`), but Star Wars' discard pick
(`get_event_action_mask`, `SELECT_CARD`) checked only `can_trigger_event`, which for UN Intervention asks
whether the US holds a USSR card. So a US that headlined Star Wars -- or a Star Wars Grain Sales drew in a
headline -- could take UN Intervention from the discard and name a companion in the headline. The pick now
skips UN Intervention while `current_phase == HEADLINE`; in an action round both routes offer it as before
(Event or Ops on Grain Sales' draw, the Event through Star Wars). No game of the human corpus took it.

Tests: `RulesAudit.StarWarsHeadline_*`, `StarWarsActionRound_*`, `GrainSalesHeadline_*`,
`GrainSalesActionRound_*` in `engine/tests/test_rules_audit.cpp`.

## 24. The 2026-11-22 audit fixes -- engine E9 (owner, 2026-11-22)

An external audit's engine findings were verified one by one (`research/log/audit_2026-11-22_verification.md`) and
every true one fixed, with a new engine epoch, **E9** (owner: "fix everything in engine, and with all new fixes update
engine letter to E9"). E9 is E8.1's rules plus these; runs on it are named `E9-...` (it plays `opp_event_gated` by
default; no minor version). The leaderboard has an E9 epoch with its own behaviour digest and no matches yet.

* **E-1** Olympic Games' sponsor is the participant's opponent, kept in `roll_actor` at Participate -- not
  `phasing_player`, which it is not when a USSR Grain Sales draws it for the US.
* **E-2** Star Wars runs the chosen card's Event as written: a USSR card's (Korean War, Arab-Israeli War) as the
  USSR's. **E-10** Flower Power charges the US 2 VP for a USSR war card it plays as an Event (a headline, Star Wars):
  `CardHandlers::charge_flower_power_for_us_event`; wars the US rolls are still charged inside the war, Ops plays by
  `charge_flower_power_for_ops`.
* **E-3** We Will Bury You settles only on the US's own action round at the top frame (not a play mode a USSR Grain
  Sales hands the US), and only UN Intervention's Event answers it.
* **E-4** Only Missile Envy itself discharges a Missile Envy obligation (`clear_force_for_card`).
* **E-5** Five Year Plan places the discarded US card after its Event, so Shuttle Diplomacy lands in play.
* **E-6** `GameState::card_in_play`: a card being played for its Ops on any open frame (`pending_op_card`) is never
  found by an event scanning a hand (Grain Sales, Five Year Plan, the random discards, Blockade and Latin American
  Debt Crisis, their masks too). A lower frame's resolving card is not excluded: Missile Envy hands itself over and
  Five Year Plan may then discard it (game 206). **Fix verification V-1 (2026-11-22):** a card played as its own
  Event keeps the `pending_op_card` its selection set (the observation's op-mode slot reads it, so it stays), and
  Missile Envy handed to the opponent stayed marked in their hand -- Grain Sales, Terrorism, Five Year Plan, Blockade
  and Latin American Debt Crisis could not find it (game 161, turn 9 AR6: Five Year Plan discarded South America
  Scoring where the log has Missile Envy). `GameState::release_handed_over_card` unmarks it on every frame where
  Missile Envy changes hands (the direct and the tie path).
* **E-7** The headline card ids are cleared when both headlines resolve, and the in-hand test alone keeps a headline
  card out of the Ops cleanup; Missile Envy spent for Ops in a headline (drawn by Grain Sales) is relocated
  (`Handover::Ignore`). **V-2:** the "in the spender's own hand" test that chose Ignore was tautological (the spender
  is read off the hand holding the card), so Missile Envy drawn by a headline Grain Sales, played as its Event and
  handed over was discarded out of its recipient's hand when the Ops its taken card granted were spent; with V-1's
  release a handed-over Missile Envy holds no `pending_op_card` there, and the cleanup always ignores handovers. **E-13** an Ops decline in a headline goes through
  `advance_after_ops`, which relocates the card.
* **E-8** Grain Sales' `allow_early_stop` goes with its frame when the drawn card is played.
* **E-9** `fire_owed_event` clears the Ops' start-of-round influence snapshot and op mode: the opponent's "can place"
  observation slot was wrong in 2.4% of decisions. An observation-content change, approved with E9.
* **E-11** a headlined Missile Envy that takes UN Intervention uses it for Ops (section 23's rule).
* **E-12** a trapped or Missile-Envy-forced player may still pass an eighth action round.
* **E-14** Our Man in Tehran's peeked cards read as deck to the USSR (cards drawn in the open stay peeked to both).
  **E-15** `extract_observation_features` resolves `Player::NONE` before its optional blocks.
* **E-16** the first headline picker sees its own committed card (ACTIVE_NOW) before the other side picks.
* **E-17** under a canonical order, auto-advance's forced Suez / East European Unrest target is one the order allows;
  a run's given priority is also cleared when its frame pops.
* **E-18** the macro (until-control) expansion runs only over placements, inside one frame, Event stage and op mode,
  and takes no step that does not place.
* **E-19** the held-scoring loss is recorded where Phase F declares it (`effect_bits::HELD_SCORING_LOSS`, bit 50, not
  observed); `Engine::is_held_scoring_game_over` reads it instead of guessing from the action round.
* Minor: Missile Envy's tie path runs the taken card's Event on its own frame, as the direct path does; the decline
  diagnostic snapshots its context byte for byte (`memcpy`). Summit's forced-dice convention (`primary_id` the US die)
  is kept: the human-replay converter relies on it.

The fuzzer's stack-depth bound is the stack's capacity (it was 2 from when the stack held three frames; Five Year Plan
discarding Grain Sales whose drawn card is played Event-first reaches depth 3). Tests: the full C++ suite, the fuzzer,
the whole human corpus, the observation golden (regenerated for E-16), the WebAssembly parity suite.

**Added to E9 the same day (owner, 2026-11-22):**

* **Europe Control reads 100 VP** (`effect_bits::EUROPE_CONTROL_VP`), an amount that always means an instant win:
  the observation's Europe region slot shows +/-5.0 (100 / 20; only that slot's clamp is widened, nothing else
  reaches beyond about 0.5), the per-Event VP record (`last_event_tracks`, read by the region reward) books +/-100 for
  the Event that wins by it (audit T-13: it booked 20 - the score before), and the scoring tap reports +/-100.
  It read 40 (+/-2.0) until E9's base reached 550M; the owner raised it to 100 in place, the same epoch, and the
  base resumed on it. The VP
  track itself still ends at +/-20.
* **The ending is classified from what the engine recorded** (`state_json::ending_reason`, audit T-10): CMC
  suicide, DEFCON 1 (own decision / opponent's -- unchanged; since 2026-12-08 also `headline`, a headlined Missile
  Envy's player, `bindings/AGENTS.md`), `held scoring card` (`HELD_SCORING_LOSS`, a new
  reason), Europe Control, `wargames` (`effect_bits::WARGAMES_END`, bit 51, set by Wargames' end), `final scoring`
  (turn > 10, whatever the score -- it clamps to +/-20 and was called "20 VP"), else `20 VP`.

## 25. Each side's last card play -- a record for the observation (P59, owner 2026-11-29)

`GameState` carries, per side, its **last completed card play** (`last_play[seat_index(p)]`, a `LastPlayRecord`) and
the play in progress (`open_play`, an `OpenPlay`). It exists for the `LAST_PLAY` observation block (section 6a) and
lives in the state so the observation stays a function of the state: a copy, a determinized world, a search leaf, a
save and the page all carry it. **No rule reads it**: the behaviour digest is unchanged (E9's, `leaderboard/epochs.json`,
no `also_accepts` entry), and every observation without bit 14 is bit for bit what it was.

* **A card play** is one side's action round from its card choice to the round's end -- every Event inside it, the
  other side's answers it asked for, NORAD's placement at its end -- or that side's own headline. A Cuban Missile
  Crisis payoff offered at the head of a round comes before the card choice and is in no play; a pass and an empty
  hand's skipped round are no play (the record keeps the play before).
* **The record** (`include/ts/last_play.hpp`): `own_delta[84]` / `other_delta[84]`, the change of the player's own and
  the other side's Influence in each country across the play (`int16_t`, exact: a removal of a stack of 200 fits),
  the card, its `PlayUse` and the turn. Written when the play completes; zero before a side's first play.
* **The hooks** (`src/state_machine.cpp`): `last_play::begin` at the round's card choice (`SELECT_CARD` on the base
  frame by the phasing side, no play open) and at each headline's resolution (the first when both are committed, the
  second at `headline_stage` 2 -- recorded even when Defectors cancelled its card, as a play that did nothing, through
  `OpenPlay::next_headline_card`); `last_play::note_use` at the play mode (EVENT for an own or neutral card, SPACE, the
  Ops mode; an opponent's card played event first is `PENDING_OPS` until its `SELECT_OP_MODE` on the base frame names
  the mode -- read as EVENT if its Ops were declined); `last_play::close` where `advance_after_action_round` ends the
  round (after NORAD) and where each headline ends. A scoring card is EVENT, a trap's discard NONE. A play the game
  ends inside never completes.
* **Size**: `last_play` 680 bytes, `open_play` 174 (its start board is a copy of `countries`); the state went from
  1,664 to 2,496 bytes, 1,600 under the 4 KB limit.
* **Saves** (`bindings/state_json.cpp`): `last_play` (two records) and `open_play`, written once there is a play, so
  a save before any play is unchanged; a save without them loads with none. The display state names each side's play
  (`last_play.US/USSR`: card, use, turn, and `changes` as `[country, own, other]`).
* **The human-log converter** drives every entry from the log's previous board and checks it against the next, so a
  completed play's record is the log's change across its entry; where a listed invalid play's board is put back from
  the log, the record is put back with it (`tools/lib/ts_replayer_convert._last_play_to_log`).
* Tests: `LastPlay.*` in `tests/test_last_play.cpp` (every action round's record against the board's change across
  it, headline pairs against the headline's change, Comecon / Truman Doctrine headlines one by one, Five Year Plan's
  Event inside an Event, an opponent's card event first taking its Ops mode, a Space Race play that changes nothing,
  the block against the record, the observation unchanged without the bit), `tests/bindings/test_last_play.py`
  (copies, saves, the runner), `tests/replayer/test_replay_last_play.py`.

## 26. Which of my cards the opponent knows -- `OWN_KNOWN` (P60 form A, owner 2026-11-30)

The base view marks only the opponent's known cards (`KNOWN_OPPONENT_HAND`, card slot 2); every card in my own hand is
`MY_HAND` whether its location is `HAND_<me>_UNKNOWN` or `HAND_<me>_KNOWN`, so a side cannot see that the other knows
it holds, say, Defectors ([`P60`](../research/plans/P60_early_branch_screen.md), *What follows*). Under
`obs_features::OWN_KNOWN` (bit 15, training name `own_known`, no width) slot 2 also goes on **every card of mine whose
holder is public**, written in `extract_observation_features` after the base (and so after its headline override):

* a hand card at `HAND_<me>_KNOWN` (`known_to_opponent`);
* the China card when I hold it (`china_card_holder`; its holder is always public, so the row is a constant both-set);
* my headline once both are revealed: both cards reach `HEADLINE_COMMITTED` together, only when both are chosen
  (`state_machine.cpp`), so a committed card is always revealed. Nothing new in the state is needed: before the
  commit a chosen card keeps its hand location, and so its known mark, while the other side picks;
* my headline chosen and revealed to an opponent holding Man in Earth Orbit (`SpaceRace::revealed_headline(state,
  opponent)`), which is public by the rules though this side makes no decision before the reveal.

Such a row carries `MY_HAND` and `KNOWN_OPPONENT_HAND` together; mine and hidden stays `MY_HAND` alone; the opponent's
rows are the base's. Nothing else moves, and clear the observation is the base bit for bit (no digest, golden or rule
changes: no rule reads observations). The belief tracker's hypothesised cards are exactly the hidden ones (`place_hand`
puts them in `HAND_*_UNKNOWN`), so its device rebuild (`ai/search/belief.py`, `_hypothesis_obs`) stays
`ts.hypothesis_rows` exactly. Probes that decode a card's location by argmax or rewrite it one-hot
(`tools/scripts/trunk_state_probe.py`, `card_country_interaction_probe.py`) read `MY_HAND` first. A trained network can
be branched into it (`--resume-add-features own_known`, weights unchanged), though the plan is a from-scratch arm.
Tests: `ObservationFeatures.OwnKnown*` (`tests/test_observation_features.cpp`: each case, the headline, and every
position of 20 random games against the rule), `tests/training/test_belief.py`, `tests/web/test_wasm_engine.py`.

## 27. One statement of two rules the observation and the mask also read (review fixes, owner 2026-12-07)

* **Which coups lower DEFCON** is `Operations::coup_lowers_defcon` (a battleground, unless Nuclear Subs spares a
  US coup). `execute_coup` applies it, and board slot 7 ("a coup here takes DEFCON to 1") reads it, through
  `Operations::coup_loses_game`, under `obs_features::COUP_LOSS_SLOT` (section 28). The slot used its own copy without Nuclear Subs, so under Nuclear
  Subs at DEFCON 2 the US was told its battleground coups lost the game on exactly the turns they were safe. This
  change was first made to the base slot in place, which changed the observation of every existing checkpoint at
  the same width; on 2026-12-09 the owner moved it into a bit (section 28), and the base slot is the old one again.
* **How many action rounds a side gets this turn** is `StateMachine::action_rounds_this_turn` (6 in turns 1-3, 7
  after, 8 from turn 4 for North Sea Oil's US or a Space Station's holder). The turn's sequencing
  (`advance_after_action_round`) and the held-scoring-card mask (`action_rounds_left`) each had a copy; a new
  source of an eighth round now has one place to go. Behaviour unchanged.

## 28. Board slot 7 as the coup plays it -- `COUP_LOSS_SLOT` (owner 2026-12-09)

Board slot 7 (`obs_features::BOARD_COUP_LOSES`) is 1 where a coup by the observer would end the game in its loss. The
base writes it as every network trained before 2026-12-07 read it: 1 for every battleground the observer can coup
(`Operations::coupable_countries`, i.e. `can_coup`) at DEFCON <= 2, Nuclear Subs and the Cuban Missile Crisis ignored.
Under `obs_features::COUP_LOSS_SLOT` (bit 16, training name `coup_loss_slot`, no width) the slot is
`Operations::coup_loses_game`, the coup's own outcome as `execute_coup` plays it, among the coups the observer may make:

* a country it may not coup now reads 0 (owner, 2026-12-09: never "you can't coup here, but if you could, it would
  lose you the game"). At its own choice of a coup target that is what the choice offers,
  `ActionMask::coup_choice_targets` -- an Ops coup's targets (`can_coup`, a region-locked free coup -- Junta, Tear Down
  This Wall -- kept to its region) or an Event's own coup's (Che, Ortega Elected in Nicaragua:
  `CardHandlers::get_event_action_mask`); the mask's coup-target generation is the same code (`ops_coup_targets` in
  `src/action_mask.cpp`). At any other decision, the opponent's included, it is `can_coup`;
* a Cuban Missile Crisis is in force against it (`cuban_missile_crisis_against`: CMC_ACTIVE_US for a USSR coup,
  CMC_ACTIVE_USSR for a US one) and it cannot pay it off (`can_pay_off_cuban_missile_crisis`: 2 USSR Influence in Cuba;
  2 US Influence in West Germany or else Turkey): 1, every coup target, Nuclear Subs or not (CMC_SUICIDE_LOSS);
* otherwise 1 where DEFCON is at 2 or below and the coup lowers it (`coup_lowers_defcon`: a battleground, unless
  Nuclear Subs spares a US coup). A crisis it can pay is paid by the coup automatically (never a decision, or the US's
  choice of country, which pays either way), which then lowers DEFCON as usual.

Free coups from Events go through `execute_coup` too, so the statement holds at an Event's coup decision. A coup that
ends the game by VP (Yuri and Samantha) is deliberately out (owner: too exotic, with We Will Bury You and Flower Power
interacting).
`execute_coup` reads the same two crisis helpers (`include/ts/game_state.hpp`), so the rule and the slot are one
statement. The rewrite runs only where it can differ from the base -- a crisis against the observer, or the US under
Nuclear Subs; elsewhere the base slot is already the rule. A coup that ends the game some other way (Yuri and
Samantha's VP to the USSR's 20) is not named; the random-games test counts such coups (none in its games).

Why a bit (owner, 2026-12-09: "we should never run model on observations it was not trained on"): commit a3ca5c9
(2026-12-07) made the base slot read Nuclear Subs in place, a content change at the same width that no check sees.
Every existing network then misread the slot whenever Nuclear Subs was in force at DEFCON 2 with the US to move: in
greedy self-play of `E9-A48-R219-S45`'s 19,920-20,000M SWA from seeds 640000+, 395 games parted from the earlier build
at that slot alone. With the bit clear the observation is the earlier build's bit for bit, so every existing
checkpoint, the batch runner, the searchers and the page (each model observed in its own recorded set) read what they
were trained on. It is in the default `--obs-features` of every new run since 2026-12-09 (an A code names it, so
earlier runs keep their codes), a trained state can be branched into it (`--resume-add-features coup_loss_slot`,
weights unchanged), and an evaluation can add it to a network's view (`tools/lib/player_agent.py`,
`obsbits:+coup_loss_slot:<spec>`, a network or a rollout root). No rule, mask, game or digest reads it.
Tests: `ObservationFeatures.CoupLossSlot*` (`tests/test_observation_features.cpp`: Nuclear Subs; the unpaid crisis on
either side, with Nuclear Subs, and a paid one with and without it; Che's and Ortega's coup choices, nothing marked
outside their targets and the fatal ones inside; every position of 16 random games, as played and in three variants --
Nuclear Subs at DEFCON 2, both crises as the board stands, both crises payable with Nuclear Subs -- and every
coup-target choice of 400 random games, both sides, against the coup made on a copy among the targets the decision's
mask offers), `tests/bindings/test_observation_coup_loses.py`,
`tests/web/test_wasm_engine.py`, `tests/training/test_obs_bits_wrapper.py`.

## 29. The turn record -- the turn's public micro-actions (P65 "Level 1", owner 2026-12-14)

`GameState::turn_record` (`include/ts/game_state.hpp`, written by `include/ts/turn_record.hpp`) holds the current
turn's **public** engine micro-actions in order, each with raw local facts. It replaces the action-history ring and
the turn aggregates, which nothing read. **No rule reads it**: games, masks and every observation without bit 17 are
unchanged, and the behaviour digest is the same.

* **One writer**: `StateMachine::step`, right after `step_impl` succeeds (`record_step` in `state_machine.cpp`).
  Every path that applies an action ends there -- `Engine::step` / `step_flat` (both views; a composed or macro
  action is its E4 steps), `auto_advance_step` (chance, forced targets, single-legal), `CachedState::step` (the
  search trees), the rollout batch, the runner, the page -- so a forced step is written exactly as a chosen one.
  Cleared at the top of `start_turn`, so the headline is the turn's first; the setup is not recorded.
* **What**: each step's micro-action as applied (decision type, primary, secondary, flags), who acted, and the card
  being resolved (the frame's `resolving_card`, else its `pending_op_card`). The **headline**: nothing at the first
  choice; at the second ("Both headlines selected") both cards, the first chooser's then the second's -- never a card
  before it is revealed (Man in Earth Orbit's early sight is `HEADLINE_REVEAL`'s, not the record's). A **die**
  (`ROLL_DIE`): the realized dice in the forced form that replays it -- the acting side's die then the opponent's (a
  realignment's: `last_roll` holds the US die first, so a USSR roll is swapped), the Summit's US then USSR die, the
  Olympic Games' sponsor's raw die then the opponent's; who = the roller. **Handler draws** with no decision of their
  own -- Five Year Plan's discard (who: the USSR), Terrorism's (the side discarding), Grain Sales' draw (the US) -- are
  staged by the handler (`turn_record::stage_draw`) and written after the step's own entry as the `SELECT_CARD` a
  choice of that card would be, the drawing card as the card resolved. **Not written**: the turn's cleanup (a "die"
  that rolls nothing), a step that ends the turn (the Eagle/Bear Landed discard: the record is cleared inside it;
  since 2026-12-29 also when a held scoring card then loses the game, where the turn never advances -- its resolving
  id 250, no card, was written as 122 and the loader refused the finished game's save).
* **Facts** (raw, no judgement): for an entry that points at a country -- a `POINT_NODE` on 0..83, or the die of a
  coup, a realignment or a war (its `roll_target`, where the result is) -- both sides' influence there before and after
  the step; DEFCON and VP after the step on every entry. "After" is the end of the step: in about 1.3% of
  country-pointing steps the step went on into automatic effects (the last Ops point firing an owed Event, NORAD).
* **Packing** (owner: 9 bytes, the headroom kept): `TurnRecordEntry`, 9 bytes -- byte 0 the decision type (bits
  0-2), who (3-4) and the flags 0x20/0x40/0x80 in place; bytes 1-8 a 64-bit field: primary (8 bits), secondary (3,
  capped at 7: the engine reads it only on a die, 0..6), the card being resolved (7), the four influences (7 bits each,
  **capped at `turn_record::INFLUENCE_CAP` = 127**), the country (7, 127 none), DEFCON (3), VP (6, signed, the engine's
  -20..20), 2 unused (`turn_record::encode` / `decode`). The engine holds up to 255 per side and country; the largest
  seen in 9,286 games is 42. **The cap is never met silently**: `ts_fuzz` exits on an influence at or past it, and
  `tests/engine_logic/test_turn_record.py` asserts it on every step of its games. 192 entries and a 2-byte header:
  1,730 bytes; `sizeof(GameState)` is 3,904 (192 bytes under 4 KB; 2,184 without the record).
* **Overflow**: a full record (192) stops recording for the turn, sets `overflow` (the observation's last float), and
  counts the drop (`turn_record::overflow_drops`, `ts.turn_record_overflow_drops()`); never a failure. Measured turns
  peak at 108 public micro-actions (research/plans/P65's sizing).
* **Carried** by the save (`state_json` `turn_record`: each entry's 9 bytes and the flag, only when non-empty; a save
  without it loads empty), so the page and saved positions have it; the human-log converter fills it by driving its
  decisions (its board repairs between entries are setters and write nothing).

Tests: `tests/engine_logic/test_turn_record.py` (the record against the decision stream of 150 random games stepped
one micro-action at a time, dice and draws included; the headline only at the reveal; a failed coup and a realignment
that moved nothing on their dice; overflow; every position of 63 random games saved and loaded, and a game lost on
the Eagle/Bear Landed discard; the block), `tests/replayer/test_turn_record_converted.py`.

## 30. Global 86 is the decider's alone -- the gate and its OFF switch `LEAKY_STOP` (owner 2026-12-15)

Under `HONEST_CONTEXT` global 86 (`ctx_slots::ALLOW_EARLY_STOP`) is whether the flat mask offers CONFIRM_DONE: may the
mover stop or pass. That can turn on the mover's **hidden hand** -- UN Intervention's card choice (pass when no card
qualifies), an action-round card choice where passing is legal only with no playable card -- and the slot was written
the same in every view, so a view from the side not deciding showed it. Such views are read by the afterstate critic's
rows (`VectorizedBatchRunner::keep_afterstate`, the roll-outcome faces), the rollout root's leaves (`leaf_side`, the
root mover), a tree search's nodes valued by the searcher (`BatchedSearch` searcher rows, `batched_mcts.py`,
`pimcts.py`, `critic_argmax.py`), the belief's hypothesis rows and the evaluations (`critic_consistency`,
`replay_critic`, `value_residual`). Found by a redeal test (`ts.determinize(keep_revealed=True)` of the cards a side
cannot see): in R226's own games the non-decider's view changed at global 86 alone, at those two choices. Owner: "we
should actually do fix regardless, as current model essentially cheats"; then "this feature bit should be turned on by
default".

**The gate is the engine's behaviour, everywhere** (`extract_observation_features`, `src/observation.cpp`): under
`HONEST_CONTEXT` every view but the decider's (`ctx().decision_player`; `reads_stop_slot`) reads 0 there. The decider's
own view is unchanged, so **no game a network plays changes** (play reads only the decider's rows); a node nobody
decides reads 0 in every view as before. **Without `HONEST_CONTEXT` nothing changes**: the base slot is the frame's own
flag (`allow_early_stop || is_ops_influence_play()`), the same in both views and public -- a redeal of 75,360 decisions
never moved it -- so networks trained before 2026-11-26 (B6, the E7/E8 soups) read exactly what they did.
`allow_early_stop_slot(state, honest)` is the one statement of the slot's value (`include/ts/observation.hpp`).

**`obs_features::LEAKY_STOP` (bit 18, training name `leaky_stop`, no width) is the OFF switch**: global 86 is the
decider's value in every view again, bit for bit the view every engine before the gate wrote. It exists only to
reproduce that view: `obsbits:+leaky_stop:<spec>` plays a network or a rollout root (its root, playouts and leaves) in
it, `--obs-features <set> leaky_stop --resume-add-features leaky_stop` continues a run in it (weights unchanged). No
default names it. Since an existing network's recorded set lacks the bit, every existing network reads the gated view
from this build on -- its searches' leaves, the afterstate rows of a resumed run (which prints an `[obs]` line saying
so), the page at its next deploy.

Proofs (R226's 39,920-40,000M SWA, greedy, 1,024 seeds from 640000, both views hashed at every one of 488,045 decisions,
against a 3b3e834 build): with `LEAKY_STOP` every view is the earlier engine's; with the gate the decider's views, the
games and the results are the earlier engine's, and the non-decider's view differs only at global 86 (24,170 decisions,
4.95%), where it reads 0; with one seat in `LEAKY_STOP` (either) the games are the same. With the gate a redeal of
72,409 decisions of R226's sampled games moves no observation of either side, in four feature sets (the turn record and
last play included); in the leaky view it moves global 86 alone (51 times). The behaviour digest is unchanged (it
observes no `HONEST_CONTEXT` set), so E9 keeps its digest.

**The deployed rollout root never reads a non-decider's view.** Under `leaf=own` (`Leaf::kOwn`, every leaderboard
root's and `rollout:<net>:4:64:4:z2:earlier:own:keyed:aligned:box4:race16`) a playout reaching its stop plays on to the
root mover's own next decision and is read there, from the decider's side; its root and playout rows are deciders'
too. So such a root plays the same games gated and leaky (measured: 0 non-decider leaves of 2,052 on K1 bank
positions and of 67,251 in six whole games of R226's root gated against leaky (8 worlds), and on the bank
positions, picks identical), and none of the stored leaderboard games played the leak: every E9 searched player is a
`leaf=own` root, and the E7/E8 `leaf=mover` roots and Gumbel players read networks without `HONEST_CONTEXT`. The gate
matters where a non-decider's row is read: `leaf=mover` / `decider` roots, the tree searches, the afterstate critic,
the belief and the evaluations.

`RolloutBatch::leaf_stop_counts` (`ts.RolloutBatch.leaf_stop_counts()`, summed in `RolloutRoot.leaf_stop`, printed and
recorded as `leaf_stop` by `tools/tournament.py`) counts, over the leaves a batch valued, those read from a side that
is not deciding and those of them whose decider reads global 86 as 1 -- the leaves the switch changes, the same count
whichever view the batch reads.
Tests: `ObservationFeatures.StopSlotIsTheDecidersAlone`, `ObservationFeatures.HonestContextSaysWhatTheStateSays`
(`tests/test_observation_features.cpp`), `tests/bindings/test_observation_stop_gate.py`,
`tests/training/test_obs_bits_wrapper.py`, `tests/web/test_wasm_engine.py`.

## 31. Random picks through one function, with a scoped hook -- `ts/chance.hpp` (owner, 2026-12-16)

The five places the engine picks a card at random -- Five Year Plan's discard (`events/early_war.cpp`),
Terrorism's discard(s) (`events/late_war.cpp`), Grain Sales' draw and Our Man in Tehran's five draws
(`events/mid_war.cpp`), Ask Not's replacements (`card_dispatcher.cpp`) -- call `chance::pick(state, site,
cands, cnt)` instead of `Prng::random_index(state.rng_state, cnt)`. It draws first, exactly as before, so
`rng_state` advances the same whatever is chosen; with no hook set it returns that draw, so **with no hook every
game is bit for bit the engine's** (the behaviour digest's four sections, `selftest_digest`, ts_fuzz and
seed-matched network games were compared against the build before it: identical). The deal is not a pick site
(keyed chance drives it through the forced-deal slots).

The hook (`PickHook`: a function of the state, read-only, the site and the candidates in the site's order,
returning an index) is thread-local state outside `GameState`, so it is set only by `ScopedPickHook`, a guard
around **one** step on the calling thread: it refuses to nest, and its destructor clears it on every exit. An
index out of range fails loudly. The batch runner's step loop asserts on entry, on every worker thread, that
no hook is set (`chance::require_no_hook`). Its one user is keyed chance's keyedev (bindings/keyed_chance.hpp),
which names the lowest-priority candidate, in the Python module and in the browser build alike (the page's default search is keyedev). Tests: `engine/tests/test_chance.cpp`
(no hook = `random_index`, the stream advances alike under a hook) and `tests/bindings/test_keyedev.py` (the guard
cleared on a throw, plain games beside keyed ones in the parallel loop see no hook and play their lone game).
