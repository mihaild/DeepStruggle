# Frontend & Web Workbench Developer Guide (`web/ui/`)

The interactive web client and development workbench for **Twilight Struggle**, built with
**Vite + TypeScript + vanilla CSS + SVG**. It runs entirely in the browser -- the engine as
WebAssembly, models as ONNX -- so `dist/` works from GitHub Pages as well as from the local server
(`web/server/main.py`), which adds this machine's checkpoints and replays.

---

## 1. Architecture & Component Structure

```
web/ui/
├── index.html                  # Workbench layout (Top Bar; cards | SVG Map | HUD rail; Bottom Drawer)
├── leaderboard.html            # The Elo leaderboard page (src/leaderboard_page.ts, src/leaderboard.css)
├── package.json                # Dependencies and build scripts
├── vite.config.ts              # base path (TS_WEB_BASE, for Pages), /api proxy, the two pages,
│                               # the build's commit and the stats endpoint (TS_STATS_ENDPOINT)
├── tsconfig.json
├── src/
│   ├── main.ts                 # TSApp coordinator: boot, refresh(), links, auto-play, Action Stream
│   ├── engine/wasm_engine.ts   # the WebAssembly engine (public/engine/, built by build_web.sh)
│   ├── engine/layout.ts        # the engine's own enums, card ids, rollout stop/leaf names, Space Race
│   │                           # track and privileges, MicroAction flags and obs_features bits
│   │                           # (ts_action_layout_json), and its flat encoding (encodeFlat,
│   │                           # ts_encode_flat), set by every engine that loads
│   ├── html.ts                 # escapeHtml / num: untrusted text (replays, traces, logs) into innerHTML
│   ├── game/                   # session.ts (stepping, undo, log, export), describe.ts (log lines),
│   │                           # log.ts (a log line: a Message by id, rendered where shown),
│   │                           # log_view.ts (the log grouped into plays),
│   │                           # names.ts (flat action names), position.ts (link tokens),
│   │                           # branches.ts (what an event's branch choice means: HUD and log),
│   │                           # view.ts (the US / USSR player views: what the other side hides),
│   │                           # last_turn.ts (what the other side's latest turn did to the map),
│   │                           # rolls.ts (the latest action round's dice, from the steps),
│   │                           # record.ts (a game for the stats database: log, tags, summary),
│   │                           # sha256.ts (SHA-256: crypto.subtle, else the page's own),
│   │                           # saved_game.ts (the game kept in the browser, for a reload),
│   │                           # seats.ts (the rule bits a side plays: live and played back),
│   │                           # resume.ts (a reload's playback: models' bits, person rules)
│   ├── result_dialog.ts        # Game over: the result, how it was played, submit to the stats database
│   ├── build_info.ts           # the commit the page was built from, the stats endpoint
│   ├── analysis/               # model.ts (ONNX sources + onnxruntime-web), hf_catalog.ts (the
│   │                           # Hugging Face repo's catalogue, default model and default search, no
│   │                           # onnxruntime), rollout_spec.ts (the search= grammar, no engine),
│   │                           # onnx_meta.ts,
│   │                           # model_cache.ts (downloaded models kept in the browser),
│   │                           # readout.ts (policy + critic for the position on screen),
│   │                           # rollout.ts / rollout_runner.ts / rollout_worker.ts (the rollout root
│   │                           # in a worker with its own engine and model; bindings/rollout_batch.hpp)
│   ├── metadata.ts             # rules/map.json and rules/cards.json, bundled
│   ├── map_view.ts             # SVG Deluxe Map renderer (84 countries, lines, influence markers, region
│   │                           # scoring badges, hover card, pan/pinch/zoom, region jump)
│   ├── region_summary.ts       # A region's scoring summary, the two sides side by side
│   ├── roll_tray.ts            # The map's roll tray: dice faces, modifiers, totals and outcomes
│   ├── cards_view.ts           # Hand tabs + Card Explorer (left column), Active Continuous Effects panel (EFFECT_INFO_MAP)
│   ├── tracks_view.ts          # Turn, Action Round, DEFCON, Mil Ops, Space Race, and Victory Points tracks
│   ├── action_hud.ts           # Decision HUD (branch choices worded by game/branches.ts) and dice selector
│   ├── replay_controls.ts      # Replay timeline scrubber, playback engine, and server replay picker
│   ├── trace_view.ts           # Replay trace: value ribbon, log chips, readout panel, probability badges;
│   │                           # the critic display (which reading is calibrated) shared with analysis_view
│   ├── analysis_view.ts        # Live model analysis panel: model picker, critic readings, top choices, badges
│   ├── debug_panel.ts          # State inspector and engine override tools
│   ├── style.css               # Theme tokens, dark mode palette, animations, layout styles
│   ├── leaderboard_page.ts     # The leaderboard: views (main / + lineages / all) filter one fit,
│   │                           # head-to-head on click, links to reports, weights and the workbench
│   │                           # (a player's own report; a search never shows its network's greedy one);
│   │                           # opens on the newest epoch with games played (?epoch= names another);
│   │                           # play links open each player's search; tags HF DEFAULT on the player
│   │                           # that is the repo's default model and search, read live from
│   │                           # models.json (hf_catalog.ts) after render; tags SITE: <LEVEL> on the
│   │                           # players twilightstruggle.app offers as its AI's levels (SITE: <LEVEL>
│   │                           # (HIDDEN), dashed, on the levels it keeps only for games begun at them;
│   │                           # owner, 2026-11-17), and adds the site's description to their card,
│   │                           # read the same way from
│   │                           # site_models.json (none if it cannot be read); with an estimate in its data
│   │                           # (tools/playdek_estimate.py, via TS_PLAYDEK_ESTIMATE) the page opens on
│   │                           # the players on Playdek's scale, in that scale's order (?scale=anchor for
│   │                           # the anchored Elo), with every player shown (?view=main|lineage for
│   │                           # fewer; owner, 2026-11-17); a select picks the weight of the games
│   │                           # between models, in games against people (by_prior_games, ?prior=)
│   ├── types.ts                # TypeScript interface mirrors of engine GameState and MicroAction
│   └── i18n/                   # the page's languages (i18next): index.ts, enums.ts (engine names), locales/<lang>/<namespace>.json
├── public/engine/              # ts_engine.mjs + .wasm, not committed (tools/scripts/build_web.sh)
├── public/leaderboard.json     # fitted from leaderboard/ by build_web.sh (tools/leaderboard.py fit), not committed
└── dist/                       # Production bundle, not committed (local server, or GitHub Pages)
```

---

## 2. Mandatory Documentation Maintenance Rule for Agents

> [!IMPORTANT]
> **Keep Frontend Documentation Synchronized**:
> When adding new UI components, modifying SVG styling, expanding effect catalogs, adding branch mappings, or altering API metadata consumption, you **MUST** update this file and root [`AGENTS.md`](../../AGENTS.md).

---

## 3. Key Frontend Features & Capabilities

1. **Interactive SVG Deluxe Map (`map_view.ts`)**:
   - Each country is a 38x22 box: a band in its region's colour (`REGION_STYLE`; Southeast Asia
     from `subregions`) with the name and the stability (purple for a battleground), over two
     **influence markers as on the physical board**: US left, USSR right; a number in the side's
     colour on white, *flipped* (white on the side's colour, `rect.inf-box` stroked white) when
     that influence controls the country; an empty space is a faint dashed outline with no
     number (`influenceMarker`). Long names are shortened (`SHORT_NAMES`) or squeezed.
   - **Control is the card's fill**: blue for a US-controlled country, red for a USSR one, the
     controller's influence box outlined in white (`data-control` on the node). Not the border
     alone, because a legal target's border is replaced by the pulsing highlight.
   - **Hovering a country** dims the rest of the map, lights its neighbours and the lines to them,
     and opens a card (`showCountryTooltip`): region, subregions, stability, influence, what each
     side needs (`controlLine`: control with +n at n Ops; against the other side's control, break
     with +b at 2b Ops, then control with +c at 2b+(c-b)), the coup target (2x stability), the
     last turn's change and the neighbours. Influence that changed since the last render flashes
     once (`.inf-changed`; not on the first render, nor when more than 12 countries changed -- a
     new position, not a move).
   - **The page restates no rule.** Which countries can be targeted -- couped, realigned, placed
     in -- is the engine's legal mask (`legal_actions.valid_ids`), lit on the map and listed in the
     HUD while a `POINT_NODE` decision is open; there is no "DEFCON closes this region" hint (the
     `coupBlockedAt` hint and the badges' `NO COUPS` chip are gone: they restated the DEFCON rule
     and were wrong under Tear Down This Wall's free coups and the US/Japan Pact and NATO).
   - Highlights valid country targets with dynamic glowing borders when a `POINT_NODE` decision is active.
   - Each region's **scoring badge** (104x34 map units, in the region's accent colour, placed
     clear of every country box and of the turn-effects strip) gives the net VP the scoring card
     would award now, each side's standing (Pres / Dom / Ctrl and its VP; Southeast Asia has VP
     only) and a **scoring-card row** (`scoringCardWhereabouts`, from
     `state.card_locations`): `LIVE` while the card is in the draw deck or a hand (or headlined,
     or peeked), `OUT` once discarded or removed, `NOT YET` for a Mid War card before Mid War.
     Every number is the engine's: `main.ts` attaches `state.region_scores`
     (`WasmEngine.regionScores`, the wasm `ts_region_scores_json`: `Scoring::evaluate_region` and
     `score_southeast_asia` on the state shown -- live, a replay snapshot or a player's view) and
     `calculateRegionalScoring` only adds names, colours and positions; no badges until the engine
     has loaded. (The TypeScript scoring it replaced had drifted: under Shuttle Diplomacy it took
     only the battleground off the USSR, not its country nor, in Asia, Japan's adjacency.)
     Hovering a badge shows, and clicking or tapping it opens in the modal, the region's
     **scoring summary** (`region_summary.ts`, after the Playdek app's scoring screen): the US on
     the left, the USSR on the right, rows for standing, battlegrounds, other countries, countries
     next to the enemy superpower and the total (the counts the scoring counted), who controls
     what, the country a scoring leaves out (Shuttle Diplomacy), the card's terms (its
     `rules/cards.json` text) and where the card is.
   - A model's probability for a country (`trace_view.ts` `svgBadge`) is a small badge right of
     the rightmost influence marker, so it never covers a number; its font is sized to fit (not
     `textLength`, which leaves the measured box at the natural width). The HTML badge's CSS
     stays scoped to `span.trace-choice-badge`, or it reaches the SVG text.
   - **The roll tray** (`#map-rolls`, `roll_tray.ts`) shows the latest action round's dice at the
     top right of the map -- coup, realignment, Space Race, war, Olympics, Summit, trap escape --
     as die faces in the roller's colour with modifier, total, target and outcome, and the
     country a coup, realignment or war rolled in carries the die above its box (`.rolled`,
     `data-roll`; a Space Race roll's `country_id` is its box, not a country). The engine clears
     `die_roll` at every step, so the rolls come from the steps (`game/rolls.ts`, attached by
     `renderState` as `recent_rolls`, in replays too): a live step carries every die its click
     rolled (`ReplayStep.rolls`, from `clickRolls` -- one click can roll twice, and the cleanup
     after a turn's last action round clears the roll from the state it ends on), a replay file's
     step only its snapshot's roll. They show during the half action round they were made in and
     the next (the reply; the next turn's headline follows the last action round), after that
     they are the log's. The Olympic Games record holds the sponsor's die and its +2 apart
     (`roll1` = die, `mod1` = 2), like every other roll; until 2026-10-19 `roll1` was die + 2.
   - **This turn's effects** (`#map-turn-effects`, `CardsView.renderTurnEffects`) run across the
     top of the map: every flag whose `EFFECT_INFO_MAP` duration is `TURN`, the card's text on
     hover. Permanent and conditional effects, and the Space Race attempt flags, stay in the
     right rail's effects panel.
   - Pan and zoom through Pointer Events, one path for mouse and touch: drag to pan, two fingers
     to pinch (`zoomAt` keeps the point between them fixed), the wheel zooms at the cursor. A
     press that moves more than `DRAG_SLOP` (6px) is a pan and the click after it is swallowed in
     the capture phase, so a pan never chooses a country. `#map-region-jump` (Eu/As/SE/ME/Af/CA/SA,
     as the Playdek app's side buttons) frames a region (`zoomToRegion`); the reset button shows
     the whole map.
   - **Touch has no hover.** A tap on a country that is not a target shows its card (on a phone
     a bottom sheet) and lights its neighbours; a tap on open map puts it away; a target is still
     chosen by the tap. On touch, mouseenter/mouseleave are ignored (`lastPointer`): Chromium's
     compatibility mouse events after a tap fire a mouseleave elsewhere and would close the card.
2. **Layout: cards on the left, the board, the HUD rail on the right (`index.html`, `style.css`)**:
   - The top of the page is three blocks: the disclaimer; the technical bar (engine badge, play
     mode with New Game, the **model · mode label** (`#btn-model-choose`: the model's name and
     *Rollout root* / *Policy*, `renderModelModeLabels`) and Show analysis, then the developer's
     tools: Cancel Action, Debug Tools, Replay Mode, Leaderboard); and the game bar (the tracks and
     whose decision it is). A fresh open (a link naming no position, replay or view) and every New
     Game first ask for the play mode (`#mode-dialog`, `main.ts askMode`).
   - **The model & search section** (`#model-mode-section`): where the model comes from (the
     source, run / snapshot, Hugging Face repo or file -- `analysis_view.ts` binds them by id) and
     how it plays (`#mode-opponent`: rollout root or policy). It is one copy in the DOM, moved
     (`moveModelSection`) into whichever dialog shows it: the label opens it in
     `#model-mode-dialog` (`openModelMode`; a modal, closed by its button, the backdrop or Escape),
     and the play-mode question holds it folded in `#mode-model-details`, under a one-line summary
     of what it says, folded again on every opening. A model picked in either loads at once; how
     the search radios apply depends on the dialog (*How the model plays a side* below).
   - `.main-content` is a three-column grid: `#cards-sidebar` (the hands panel -- USSR / US /
     Piles / All tabs, the switch unchanged) the full height of the board on the left, the map in
     the middle, and the right rail with the Decision HUD, model analysis / replay readout and
     active effects. Below 1280px the side columns narrow; below 960px it becomes one scrolling
     column: map, HUD rail, cards.
   - **Phones (720px and narrower)**: the whole page scrolls, nothing is wider than the screen.
     The bars wrap, the map is `clamp(380px, 65vw + 150px, 72svh)` tall with the zoom buttons in
     a row at its top left and the region buttons along its bottom, the action log and replay bar
     stack below, and the modal fills the width. `(pointer: coarse)` enlarges the buttons on any
     touch screen.
   - The *All* tab lists each card's name and where it is -- no era/side line and no hover
     description (the hand tabs keep their tooltip); a click opens the card's text.
   - The *Piles* tab lists the Discard Pile and Removed from Game in the tab itself
     (`renderPile`): each card as the hand tabs draw it (`cardItem`: era bar, Ops in the side's
     colour, number and name, the text on hover), packed -- no gap between the cards
     (`.card-list-packed`) -- by side (USSR, US, Neutral, as the tabs run), then highest Ops first
     (`sortPile`). The tab scrolls as a whole, not each pile. A pile's cards carry no
     `data-card-id`, so the model's probabilities are painted on the hands only. It replaced the
     Discard / Removed buttons, whose modal had a column a side.
3. **Active Continuous Effects Panel (`cards_view.ts`)**:
   - `EFFECT_INFO_MAP` describes every persistent continuous-effect and state bit (e.g. *Containment*, *Brezhnev Doctrine*, *Red Scare/Purge*, *Quagmire*, *Bear Trap*, *Flower Power*, *Willy Brandt*, *NORAD*, *NATO*, Space Race bonuses) with side tags (`US`, `USSR`, `Both`, `Neutral`), duration badges (`Turn Only`, `Permanent`, `Conditional`, `Space Perk`), and rule summaries. Add an entry here whenever the engine gains an effect bit, and its name and summary to `locales/en/effects.json` (`effects:<FLAG>.name`, `.description`, `.short` for the map's strip where it differs).
4. **Descriptive Branch Choice HUD (`action_hud.ts`)**:
   - `game/branches.ts` says what each branch of an event's CHOOSE_BRANCH means -- the engine asks
     for one in six events: Warsaw Pact Formed, Olympic Games, Wargames, Chernobyl (a region),
     Summit and How I Learned to Stop Worrying (the DEFCON level to set, marked unchanged / improve /
     degrade against the current one; Summit offers the current level and one either side). The
     HUD's buttons, the action log ("US designates Africa (Chernobyl)", "USSR sets DEFCON to 4
     (improve) (Summit)") and the analysis panel's choice names (`game/names.ts`) all read it, so
     no option shows as a bare number. Its title, description and verb are Messages (`branches`
     namespace), rendered where they are shown. It replaced `CARD_BRANCHES`, whose Summit entries described
     the pre-P17 +1/-1 branches and whose other entries were for cards that ask no branch.
   - An event's card choice (`SELECT_CARD` with a `resolving_card`) lists every offered card as a
     button in the HUD -- name, ops, side and where it is -- because those cards are mostly in no
     hand tab: Our Man in Tehran's five drawn cards (`PEEKED_TEMP`, "Drawn"), Star Wars' and SALT
     Negotiations' discard pile. The pass button appears whenever the mask offers card 0, labelled
     for what it means there (Done / Take no card / No card can be chosen).
   - Grain Sales to Soviets resolves the card it drew on a play-mode node (`resolving_card` 67,
     the drawn card in `pending_op_card`): the HUD names both, offers the play modes, and adds
     *Return … to the USSR* -- the engine's CONFIRM_DONE there (primary 255, flag 128; signalled by
     `allow_early_stop`, outside `valid_ids`), which hands the card back for Grain Sales' 2 Ops.
     Without it the page could only play the drawn card. Ops not yet granted read "the card's Ops",
     not "0 Ops".
   - A target decision whose eligible targets have run out offers only CONFIRM_DONE in the
     engine's flat mask, and the display's per-decision mask has no slot for it: with
     `allow_early_stop` off (a mandatory removal) the panel was empty and the game stuck -- Muslim
     Revolution with US Influence in one of its eight countries. The session sets
     `legal_actions.can_confirm_done` from the flat mask, and the panel then offers "✓ Done — no
     eligible target left" (`tests/web/test_e2e_muslim_revolution.py`).
   - `tests/web/test_e2e_card_choices.py` plays all of these from the US hand.
5. **Deluxe Space Race Track & Modal Inspector (`tracks_view.ts`)**:
   - Renders the 9-step ladder (0..8) in the top status bar with US and USSR marker tokens and turn attempt counters (`Attempts: used/max`).
     Each side's pill says what its next attempt needs (`.pill-next`, "next 2 Ops · 1–3", the
     Playdek app's *NEXT PROJECT*). `spaceRaceBoxes()` takes each box's Ops, roll and VP from the
     engine (`WasmEngine.layout.space_boxes`, `SpaceRace::get_box_info`); only the boxes' names and
     privileges are the page's words (Man in Space is box 3, Man in Earth Orbit box 4). Who holds a
     privilege -- the widget's attempts, the modal, the effects panel, a player's view of the headline
     (`game/view.ts`) -- is the engine's table (`layout.space_perks`, `SpaceRace::has_*` at every pair of
     track positions, read through `holdsSpacePerk`), not a copy of the rule.
   - Clicking the widget opens the full modal: all 9 boxes, required Ops, success rolls, 1st/2nd VP awards, and special ongoing privileges.
6. **Interactive Action Stream & Replay Timeline (`replay_controls.ts`, `main.ts`)**:
   - Timeline scrubber with play/pause, step forward/backward, and server replay loading.
   - Playback belongs to replay mode: `setReplayMode(false)` -- the one way out of it (the live toggle, a
     player's view, New Game) -- stops it, a tick that finds the controls no longer `watching` stops itself,
     and loading another replay stops the one playing. A tick left running used to put the page back into
     replay mode and the developer's view, showing a player the model's hand.
   - The bottom Action Stream lists recorded game events with active-step highlighting (`.active-replay-step`) and click-to-scrub navigation.
7. **The game runs in the page (`engine/`, `game/`, `main.ts`)**:
   - `engine/wasm_engine.ts` loads the WebAssembly build of `engine/` + `bindings/`
     (`bindings/wasm/ts_engine_wasm.cpp`, built into `public/engine/` by
     `tools/scripts/build_web.sh`). Display state, saves, rules and observations are the same C++
     as the Python stack; `tests/web/test_wasm_engine.py` holds the two builds to bit-identical
     games. **After any engine change, rebuild the page** -- it runs its own copy of the engine.
     The header badge shows the page engine's fingerprint and turns **ENGINE STALE** when the
     local server's sources have moved on (`/api/local/info`).
   - `game/session.ts` is the game: apply a click (a MicroAction; `secondary_id` carries the HUD's
     manual die) or a model's flat action, resolve dice, undo (raw GameState snapshots; the log and
     the replay are restored with it), debug overrides (undoable), load a shared position, export
     the game as a `.tslog.json` (*Export Replay*). A composed E4.1 action is applied as its two E4
     steps. `game/describe.ts` writes the action log -- a line-for-line port of the old Python
     session, pinned by a golden (`tests/web/test_describe_golden.py`, on each line's English).
   - **A log line is a Message, not text** (`game/log.ts` `LogLine`: a message id in the `log`
     namespace with its parameters, and the mark it is indented under -- `•` a change, `🎲` a die,
     `★` the headline reveal, `✂` a random discard, `⇄` Missile Envy's exchange, `▸` a decision
     within a play). Cards, countries and sides are arguments by id (`{card, name}`, `{country,
     name}`, `{side}`), numbers are numbers, and the session's own lines (game start, end of turn,
     game over, undo, debug overrides, a loaded position) are Messages too. Nothing reads a line's
     words: grouping, redaction and the page's styling read its id and parameters, and it is
     rendered only where it is shown (`lineHtml`, `messageHtml`), in the language of that moment,
     so a switch redraws the log. Its English (`lineEnglish`) is the old text byte for byte, and
     what is kept as English data is rendered with it: a replay step's `description`, the stats
     record's debug event texts. `window.__wb.englishLog()` (and `shownEnglishLog()`, the view's)
     gives the log's items in English, which the E2E tests read.
   - A click is described from the engine's settled state (`WasmEngine.settledDisplay`: after its
     action or last die roll), from cause to effect: the action (`describeAction`), a dice line for
     every roll it made (`clickRolls`, in order), what each Event did to VP and DEFCON, then the
     board's changes (`describeDeltas`, which also logs the Space Race track). When the click's Events moved VP or DEFCON in ways its before/after cannot show -- two
     headlines whose VP cancel, or more than one Event -- each gets a line of its own
     (`describeEventTracks`, from `clickEventTracks`; `ReplayStep.event_tracks` keeps them, and the
     replay log shows them too); a lone Event that is the whole change adds nothing. The Event that
     wins by Europe Control, which the engine's record books as 100 VP (E9) while the track moves to
     20, is said as that win ("Europe Scoring (#2): US controls Europe and wins").
     `tests/web/test_event_tracks.py` pins it on Nuclear Test Ban against Pershing II and on a
     headlined Europe Scoring.
     When the click carried into the turn's end -- an action round that ends the turn stops on the
     turn's cleanup, resolved in the same click -- the turn's end (final VP, the military-ops reset,
     DEFCON, the next deal) is its own `TURN_END` entry, "End of turn N". Read from the end state,
     the turn's last realignment or coup used to lose its dice and wear the turn's end as its own.
   - **The log is shown one entry per play, not per click** (`game/log_view.ts`). The session's
     log stays per click -- undo, the game's record, the golden and the E2E tests read it -- and
     each click's entry carries what it is (`ActionLogItem.kind`, from `clickInfo`: setup, a
     headline commit, a card played, its mode, a point, any other decision) with the play's
     heading. `groupLog` groups clicks into plays -- a card played in an action round, the
     headline, one side's setup, every line the session writes itself (turn end, undo, debug) --
     and tells each once (merging on the lines' ids and parameters: Influence summed by country id
     and side, a card's move by its `from` and `to`): the heading with its mode ("USSR plays
     Fidel (#8) — Ops: Influence", "Ops: Coup, then the US Event" for an opponent's card), the
     decisions within it (`▸`), dice
     and Events in order, the board's changes merged Event by Event and told where each Event's
     clicks end (a headline's Red Scare before the other headline's De-Stalinization, labelled
     "▸ De-Stalinization (#33) — USSR"), and where the cards went at the end, with card moves in words
     ("removed from the game", "now known to the USSR"), a deal as "US draws 7 cards: ..." and a
     reshuffle on one line. It runs on the log **after** `redactLogs`, so grouping only merges and
     rewords lines the view may read. A replay is grouped the same way (`replayItems` builds the
     items from its steps' snapshots, rolls and event records; a step is shown by its choice's name,
     `actionLabel`, when it carries its flat action -- the words of a Python replay's description --
     by its action's own line when it carries only the click and the position before it -- a replay
     the page exported -- and by the file's description as it is otherwise). `tests/web/test_log_view.py`
     holds the merged changes to the board's own over two turns and the USSR view to the redaction.
     A line that can be matched to one step shows its number (`LogEntry.steps`, the session's step
     index, which an exported replay keeps): a click's own lines, its dice and Events, and a merged
     change that one click made; a change merged over several clicks, and an Event's label, show
     none. An entry's heading shows the step that started it; in a replay a numbered line opens
     that step.
   - **A card named in the log shows its text on hover** (`game/log.ts` `lineHtml`): every card
     argument of a line's message is rendered as `span.log-card[data-card-id]` around its name in
     the current language, and one delegated listener on `#action-log-stream` opens the hand tabs'
     tooltip (`CardsView.showCardTooltip`: Ops, side, era, text). Every other argument is escaped
     (a replay's description is anyone's text), and the lines are the redacted log, so nothing
     hidden is named. The tooltip opens above the pointer where it would run off the bottom.
     `tests/web/test_log_html.py` holds it to a two-turn game's log, in English and the pseudo-language.
   - A card chosen while an event resolves (`resolving_card`) is said as what happened to it
     (`eventCardChoice`): discarded or removed, and from where ("USSR discards X from the US hand
     (Aldrich Ames Remix)"), taken back (SALT), played from the discard pile (Star Wars), played
     with UN Intervention, given away (Missile Envy) -- never as a play, nor, in the headline, as a
     headline commit with a "Headlines Simultaneously Revealed" pair, which is how the Python
     original logged them (the golden leaves those action lines out of its comparison). Five Year
     Plan's and Terrorism's random discards make no choice; each discarded card gets its own line
     ("✂ USSR discards Decolonization (#30) at random (Five Year Plan)"; for Five Year Plan, "— a US
     event, so its event fires" when it is one). Missile Envy's exchange is said in full (`⇄`
     lines): the card taken from whose hand and whether it resolves as its event or for its Ops,
     and that Missile Envy goes to the giver for its next round -- read from the engine marking
     Missile Envy the giver's forced card, not from a card reaching a hand, which a deal also does.
   - `refresh()` in `main.ts` is the one place a change of position lands: render, then (async,
     versioned so a stale result is dropped) the link token, the model's readout, and auto-play.
8. **Live model analysis (`analysis/`, `analysis_view.ts`)**:
   - Models are ONNX exports of checkpoints (`tools/export_onnx.py`) run by onnxruntime-web,
     single-threaded (GitHub Pages cannot send the cross-origin-isolation headers threads need),
     from three sources: **local** checkpoints (`/api/local/models`; the server exports on first
     use), a **Hugging Face** model repo (`owner/repo`, listed from the public tree API), or a
     dropped **file**. The file carries its description in ONNX metadata (`analysis/onnx_meta.ts`):
     a model whose observation width differs from the one the engine writes for the model's own
     `ts.obs_features` (`WasmEngine.obsSizeFor`), or that reads a feature bit this engine does not
     know, is refused; one exported next to another engine build is flagged. `ts.side_split` (`nets` / `heads`)
     marks a per-side network (`ModelMeta.sideSplit`, A39 / A40): each row reaches its own side's copy by its
     I_AM_US, so the rollout root's playouts are each side's own network and its leaves the mover's own critic;
     `leaf=decider`, which would read the opponent's critic, is refused for it (`rollout.ts`, as Python's
     `check_leaf_side`).
   - **Every forward is built in the model's own view**: its action view (`ts.merged_influence`,
     `ts.macro_influence`; the engine's masks are 304 wide, a base export's 220 logits see the base slots and are
     padded by `Model.run`, a macro export reads all 304, and a macro move is applied as the one-point placements it
     expands into, `WasmEngine.macroPoints`)
     and its observation features (`Model.obsFeatures` -> `engine.observation(player, features)`,
     the same `extract_observation_features` Python calls). `HEADLINE_REVEAL`, E8's default, has no
     width, so a base-layout observation handed to such a model would run and misread Space Race
     box 4's headline; `tests/web/test_wasm_engine.py` holds each feature set's view to Python's.
   - **...and its rules**: each side plays the rule bits (`engine/AGENTS.md` §19) of whoever plays
     it -- `TSApp.seatSides()`, on every refresh and when the model or the auto-play side changes: the
     auto-play side its model's `obsFeatures`, a person's side every game rule bit
     (`WasmEngine.currentRules`, the engine's `PERSON_RULES`: not P43's canonical orders, which
     orders a model's setup clicks, `engine/AGENTS.md` §21). So nothing a person is offered or suggested, readout and search
     included, is an Event that cannot fire, while an older model on the auto-play side keeps the
     rule it was trained with. `WasmEngine.mask(merged)` reads the seats and changes nothing. The rule
     is `game/seats.ts` `sideRules`, shared with a reload's playback (below).
   - **The repo's catalogue (`hfCatalog`, `analysis/hf_catalog.ts`, re-exported by `model.ts`) is one
     request**: `models.json`
     at the repo root, written by `tools/publish_hf.py` on every publish (each `.onnx` with its
     commit date, sha256 and size, and the default model). A repo without one is listed by
     `listHfModels`: the tree *without* `expand` (1,000 entries a page, against 50 with it), then
     `paths-info` for the `.onnx` dates, and `default.json` for the default.
   - **The default model.** A link with no `model` loads the model `DEFAULT_HF_REPO`
     (`mihaild/deepstruggle@main`) names (`models.json`'s `default`, set by
     `tools/publish_hf.py default`; `default.json` in a repo without a manifest), or its newest
     `.onnx` when it names none. A default the repo does not hold is an error, not a fallback. The
     default is dropped if the user picks a model while it is listing. Turning analysis off
     writes `model=off`, so that link does not load the default.
   - **The repo mirrors `data/checkpoints/`** (`tools/publish_hf.py`): a run directory is
     published whole (an `.onnx` beside its final snapshot, final SWA and leaderboard
     networks, and beside every soup), so the picker groups files by directory
     (`groupHfModels`, one `<optgroup>` per run, groups ordered by their newest file).
     The E2E browsers launch with `HF_BLOCKED` (huggingface.co does not resolve); tests that need
     the repo serve it with `page.route`.
   - **Downloaded models are kept** (`analysis/model_cache.ts`), in the Cache API (`ts-models-v1`,
     the 8 newest), keyed by the file's LFS sha256, not its URL: `main` is mutable, so each load
     asks `paths-info` for the hash (one small request) and downloads only on a miss. Bytes are
     hashed before they are kept, so a file replaced mid-load is never stored under the old hash.
     The cache only saves a download, so when it is unavailable (an insecure origin, `paths-info`
     failing, quota) the model is downloaded as before. Local checkpoints are not cached in the
     page: the server already keeps their exports. The panel marks a cached load, and **Clear
     cache** empties it.
   - `analysis/readout.ts` is the port of the old server readout: one batched forward (the
     decider's observation with its real mask, and both sides' observations for the critic),
     softmax over the legal actions at temperature 1, the argmax as the favourite.
     `tests/web/test_e2e_workbench.py` checks it against `read_policy` / `read_critic` in Python.
   - **Which critic reading is believed.** The value head is trained only on the observation of
     the side to move, so of the two readings (`v_win_us` from the US observation, `v_win_ussr`
     from the USSR one) only the decider's is calibrated; the other is untrained extrapolation
     and can be far off. `trace_view.ts` `valueSidesHtml` shows, for each side, just its own
     P(victory) = (1 + v_win)/2 and expected final VP margin (`v_vp` × `VP_LIMIT` = 20), with the
     decider's card lit and the other dimmed -- no labels, bar or raw table. Live,
     the decider is `analysis.decision_player` (the readout is on the position itself); in a
     replay it is `replayDecider()`: the critic is read *after* the step's action, so the decider
     is the **next** step's `player` (the last step falls back to its snapshot's decision
     context). A terminal position has no decider -- its snapshot's stale decision context is
     ignored -- so both readings are dimmed and the result is shown below them. The replay's
     value ribbon and the log rows' `ΔP` chip plot the calibrated reading as P(US wins); the
     untrained one is only the ribbon's faint dashed line. `tests/web/test_value_readings.py`
     pins the rules on the TypeScript itself; the E2E tests check them on screen.
   - Every legal action's probability is painted on the card, HUD button or country that sends
     it, matched by the MicroAction each choice carries. For an E4.1 (merged-influence) model the
     composed placements go on the countries and the influence button carries their sum. The
     favourite is marked ★ (the replay's played move stays ◀).
   - *★ Play favourite* / key `F` / clicking a row in the panel plays a flat action in the model's
     own action view. **Auto-play** (none / USSR / US, `auto=` in the URL): whenever the chosen
     side is to move, `maybeAutoPlay()` plays the model's favourite after `AUTO_PLAY_DELAY_MS`,
     with the engine's own die, and drops the move if the position changed meanwhile. With
     auto-play on, *Cancel* keeps undoing until the decision is the other side's again.
     `ActionHud.onRerender` re-applies badges after the HUD redraws itself (the die selector).
   - **Search.** The section's search radios (`#mode-opponent`) choose the policy's argmax (`search=policy`) or the **rollout root**
     (`search=rollout:k:worlds:horizon:rule:stop:leaf[:keyed|keyed2|keyedsym|keyedev][:aligned][:box4][:beliefN][:race<n>]`, always written with every field --
     `analysis/rollout_spec.ts`, the grammar without the engine, which the leaderboard page reads too). Its spec is the
     default search -- the Hugging Face repo's `models.json` `default_search` (`tools/publish_hf.py default --player`),
     read once with the default model (`defaultHfCatalog`), else the built-in `DEFAULT_ROLLOUT`, the corrected root with
     each chance event keyed by itself `4:32:4:z2:earlier:own:keyedev:aligned:box4` (since 2026-12-16; `:keyed` before) -- or one from the URL, or what the **search settings** (`#search-settings`,
     one field per spec field, a change the setting at once, Default back to the default search) say. A bare
     `search=rollout` from an older link is `DEFAULT_ROLLOUT`; a spelled-out spec turns on only the switches it names.
     The leaderboard's `play` links name each player's search (`player_spec.workbench_search`). The engine's own batch
     (`bindings/rollout_batch.hpp`, the same C++ as Python's searcher) driven by
     `analysis/rollout.ts` in a worker (`rollout_runner.ts`, inline where there are no workers).
     The spec takes the leaderboard's other modes too: `:keyed` (chance=keyed,
     `bindings/keyed_chance.hpp`), `:keyed2` (chance=keyed2, the packing that keeps the turn when the
     USSR is phasing; the default stays `:keyed` until keyed2 is measured; it implies keyed, so the
     settings' one Chance selector picks shared, keyed, keyed2, keyedsym or keyedev and `:keyed:keyed2` parses as
     `:keyed2`, `tests/web/test_rollout_spec.py`), `:keyedsym` (chance=keyedsym, keyed's USSR packing on
     both sides, the sides keyed apart; the wasm reset's keyed=3; it implies keyed too, and a spec naming
     both `:keyed2` and `:keyedsym` does not parse), `:keyedev` (chance=keyedev, the default: each chance event keyed by
     itself, the same fields for both sides; the wasm reset's keyed=4; exclusive with keyed2 and keyedsym) and `:belief[N]` (belief=N, 2,048 hands by default: the worlds dealt
     from the policy-likelihood belief over the opponent's hand, `bindings/belief.hpp`, the same C++
     as Python's) and `:race<n>` (race=n: every candidate on the first n worlds, the rest only for the
     network's move and the challengers not trailing it, `RolloutBatch::race`; with a belief, the
     hands for all the worlds are dealt in one draw, as Python's; the settings' Race worlds field, 0 = off,
     `test_the_search_settings_keep_a_raced_search`). For the belief the session records every move (`GameSession.moves`, undone with
     undo) and `rollout_runner.ts` brings the searching engine's tracker up to them before each
     search -- new moves only, or reset and replayed after an undo, a loaded position or a new worker
     (the evidence about the opponent's style then restarts). The page builds each hypothesis row in
     full in WebAssembly and runs it through onnxruntime in chunks of 256: slow at 2,048 hands, but
     the leaderboard's player (`tests/web/test_wasm_engine.py` holds the tracker equal to Python's).
     The tracker draws only hands consistent with every recorded move (audit S-1, `bindings/AGENTS.md`), so
     each log-probability `weighBelief` hands back is finite (a non-finite one is refused as a bug, never
     clamped). The page records every move, so its tracker assumes nothing about which decisions were asked
     beyond the engine's hand-gated questions (`auto_advanced` off). Where no consistent hand is found the
     search still plays on the uniform prior: `rollout.ts` `console.warn`s the engine's diagnostic
     (`ts_belief_exhausted`), puts it in `SearchResult.belief_warning`, and the analysis panel shows a line
     under the search's summary (`analysis:search.beliefFallback`, the diagnostic on hover).
     The root's candidates come from the moves legal under both the position's own seats and the
     model's rule bits, which the batch seats on both sides of every root (`rollout.ts` seats its
     restored copy: audit S-9.1, 2026-11-22 -- a candidate legal only under the position's seats, a
     person's or an older save's, was refused by the batch).
     The panel shows each candidate's mean value and paired lead and marks the pick; the favourite
     and auto-play take the pick and wait for it. A model in the merged (E4.1) or macro (P42) view is
     refused for search.
   - **The rule** of a spec is held to the engine's own parser (`rollout::parse_rule`, which
     `ts_rollout_decide` runs on it): `argmax`, or `z` / `kl` and a number above 0 as C's strtod reads all of
     the rest (`ruleAccepted`), so `z.5` and `kl1e2` are rules and `z0` is not. `rollout_spec.ts` runs without
     the engine (the leaderboard page reads specs), so it cannot call it; `tests/web/test_rollout_spec.py`
     feeds one table of rules to both and holds them equal.
   - **A learned-order model is refused at load** (`Model.fromBytes`, obs_features `CANONICAL_LEARNED`, P43
     V3, with the reason): its runs need the network's priority at each run's start, which a reload's playback
     and the rollout root cannot give, so it would stall at its first placement. `tools/export_onnx.py` refuses
     to export one.
   - **A replaced model is released** (`Model.release`, from `TSApp.replaceModel`: another pick, a failed
     load, analysis off, a load superseded by a newer pick): its onnxruntime session's WebAssembly memory is
     freed once no forward is using it, and a run on it afterwards is refused, as a superseded readout is.
   - **The address bar is the share link.** `syncUrl()` writes `pos` (the engine's save JSON,
     zlib, base64url -- `game/position.ts`, interchangeable with Python's zlib), `model`
     (`local:` / `hf:` source, or `off`; a dropped file has no address), `auto` and `view`, with
     `history.replaceState`, never `pushState`, so moves do not pile up in Back. A reload of the
     same link keeps the game's history; *New Game* starts afresh in the page (in the same view).
   - A generic `.hidden { display: none }` rule backs every mode-specific panel.
   - The header wraps rather than overflows: below ~1750px the tracks take a second row, so
     *New Game*, *Debug Tools*, *Replay Mode* and the view select stay on screen.
9. **Player views (`game/view.ts`, the header's view select, `view=us|ussr` in the URL)**:
   - *Developer view* shows everything. *Play as US / USSR* is for playing one side against the
     model without seeing the other side's private information. `main.ts` keeps the engine's full
     state in `state` and draws **every** panel from `shown = redactState(state, view)`; a panel
     must never read `state` directly, or it leaks.
   - What the other side hides: its cards whose location is `HAND_<opp>_UNKNOWN` (its `_KNOWN`
     cards stay named, as in the rules), the draw deck's contents, a card it peeks at
     (`PEEKED_TEMP` while it decides), and its headline until both are revealed (unless your Man
     in Space perk makes it reveal first). The hidden hand cards and the deck become one
     `UNSEEN` pile -- the *All* list says "Deck or <opp> hand", the deck count adds the hand --
     while the hand tab keeps its size as face-down cards (`hidden_cards`; hand sizes are public).
   - `redactLogs` drops the log's card-move lines (`log:change.cardMoved`, read by their `from`
     and `to`) *into* `HAND_<opp>_UNKNOWN` (the other side's deal, a card it draws) and its
     `PEEKED_TEMP` moves, and replaces its face-down headline
     commit with a line that does not name the card. A card *leaving* that hand -- played,
     discarded, removed, taken by an event -- is public and stays in the log. (A headline card
     stays in the hand until both are committed, `state_machine.cpp`, so its move is a reveal.)
   - **The other side's latest turn is marked on the map** (`game/last_turn.ts`, attached by
     `renderState` as `last_turn`): a dashed cyan ring on each country whose influence it changed
     or that it targeted (a failed coup changes nothing but matters), the signed change under each
     influence box, and a summary line at the bottom of the map (`#map-last-turn`). A turn is the
     latest run of `session.steps` sharing turn, phase, action round and owner -- the phasing
     player, so the other side's own event decisions inside it count; at setup, the side placing.
     Choosing a headline card is not a turn; a headline event is its owner's (the engine makes
     the resolving event's owner the phasing player). The developer's view marks nothing.
   - While the other side decides, the state carries `view_hidden_decision` and no legal actions:
     the HUD says who is to move, auto-play is locked to the other side, and `sendAction` /
     `sendFlatAction` refuse clicks for it (only auto-play moves for it).
   - **Show analysis** (`#analysis-visible-toggle` in the technical bar, `setReadoutShown`;
     `AnalysisPanel.readoutShown`): shows or hides the model's readout -- the critic's win
     chances, the policy, the search -- its probability badges on the board, and *★ Play
     favourite* / `F`. A change of view sets it to that view's default, on for Developer and off
     for a player (they would be hints), and the toggle overrides it until the view changes
     again. Whatever it says, a player's view never shows the readout of the other side's
     decisions (`AnalysisPanel.hiddenSide`: its policy would read the hidden hand off the
     probabilities). With the readout off, the panel says when the model is choosing, whether its
     search is running, and -- since auto-play then falls back to the policy -- that it failed.
     The model still reads every position: auto-play plays its favourite for its side.
   - **What is searched.** With the rollout root on, a decision is searched only when auto-play
     plays it or the readout shows it (`searchWanted`). A change of view, auto side, Show analysis
     or search setting never re-reads the position: `ensureSearch` searches the readout on screen
     if it now needs a search and has none, keeping one already made or running.
     `RolloutRunner` runs one search at a time, the worker one message at a time (they share one
     engine and one rollout batch), and a request still waiting when a newer one arrives is
     superseded without running.
     Inline fallback owns a separate, lazily loaded engine too, so user moves, undo and New Game
     during inference cannot be overwritten by a snapshot restore. Each worker loads one model
     per lifetime: replacement terminates it, rejects initialization and active requests, and
     invalidates queued searches. Late messages from an obsolete worker are ignored; worker
     errors also settle initialization so the search queue can continue. Invalid imported save
     context depths are refused before the live position changes.
   - **How the model plays a side.** The search radios (`#mode-opponent`, in the model & search
     section): the rollout root, the strongest player, or the policy, set through `setSearch`.
     The rollout option describes the spec it would keep (the one in force, else the measured
     one). In `#model-mode-dialog` a change is the setting at once. In the play-mode question
     (`#mode-dialog`, `askMode`) it waits for the choice of mode: a fresh open offers the rollout
     root unless the link named `search=`; New Game offers the setting in force. *Play as US /
     USSR* sets it, without a search of its own (the deal or the view reads the position once);
     *Developer* leaves it alone unless it was changed in the question (`searchChoiceTouched`),
     and cancelling sets nothing. Once either dialog closes the radios say the setting in force
     again. While either is open the page's keyboard shortcuts are off, so its Escape does not
     also take back a move.
   - Debug Tools and Replay Mode are developer-only; loading or dropping a replay switches to the
     developer view. Limitation: the `pos=` link token is the full save, so a player view hides
     the other side from the page, not from someone who decodes the link.
10. **Bundled metadata (`metadata.ts`)**:
   - `rules/map.json` and `rules/cards.json` are imported at build time, so the page needs no
     server to draw the board. The flat action layout comes from the engine
     (`WasmEngine.layout`), never from a hand-kept copy.
11. **Games against people: the record and the stats database (`game/record.ts`,
    `result_dialog.ts`, `game/saved_game.ts`, `web/stats_worker/`)**:
   - **The record.** `GameSession` tags every step (`tags`, aligned with `steps` and cut back with
     them on undo): who made it (`human` click, `suggested` -- the model's move played from the
     readout, F or a panel row -- or `auto`-play), whether the model's readout was on screen for
     the mover (`showsReadoutFor`), the mover, the forced die and whether the step rolled, and an
     index into `settings` -- the view, auto side, model (its file's sha256: `game/sha256.ts`, the page's
     own SHA-256 where there is no crypto.subtle, plain http on a LAN address -- never "", which would
     seat that side with a person's rules on a reload) and search in force,
     noted by `TSApp.noteSettings()` just before each move. Settings travel per step, not as a
     timeline, because undo would make a timeline name the wrong setting for steps played again.
     `events` keeps take-backs, debug overrides, a loaded position and reloads. Nothing is
     refused for being recorded; the reader filters. A debug override changes the position
     outside the rules, so its event carries the exact change (`override`, `record.ts`
     `DebugOverride`; `undone` once taken back): a reload (`replayRecord`) applies it again before
     the step it preceded, and a game with any is never `clean`. `tools/lib/game_stats.py verify`
     re-drives the steps only, so such a game reads as a mismatch there until it applies them too.
   - **The log** (`encodeLog`): seed, then 7 bytes a step (MicroAction, forced die, tags), zlib +
     base64url -- about 2 KB a game where the replay is megabytes. `tools/lib/game_stats.py`
     decodes the same bytes, re-drives the game in the Python engine (`init_game` + `drain_chance`
     with each step's forced die), each side seated per step as `seatSides` seated it (the step's
     `setting` names the auto side and model), and checks `final_hash`, the sha256 of the save JSON
     at the end -- on a game from another engine only winner, margin, end turn and the ending's name,
     since the save JSON's format changes across builds.
     `summarize()` (clean = one model and search on one side, the human the other in a player
     view, no moves for the model, no hints, no forced dice, no debug, not from a loaded position;
     take-backs counted, not disqualifying) has a Python twin that must agree --
     `tests/web/test_game_stats.py` holds the two to it.
   - **Game over** opens `#result-dialog` once per ending (`offerResult`, from `refresh`), and the
     *Result* button again: the result, the summary's notes in words, and the offer to add the
     game with a Playdek login and rating (remembered in localStorage). The submission
     (`buildSubmission`, record.ts `Submission`) goes to `${TS_STATS_ENDPOINT}/games` -- the
     Cloudflare Worker in `web/stats_worker/`, keeping it in D1. A build without the endpoint
     offers *Download record* only. While the dialog is open the keyboard shortcuts are off.
   - **Reloads keep the game.** After every move the record is stored in localStorage
     (`saved_game.ts`). On boot, a `pos=` link whose position the stored game plays to is that
     game, played back from its seed (`replayRecord`) -- id, history and undo intact -- rather
     than a new game from a loaded position, which could not be re-driven from the seed. A new game
     clears the seats, so `replayRecord` seats each step as it was played (`seatAsRecorded`: the
     step's setting, its model's `obs_features` as the record's `ModelInfo` holds them, the person
     rules) -- played back unseated, a step can be refused or land elsewhere. A record stored before
     `ModelInfo` held `obs_features` (2026-11-23) still resumes (`game/resume.ts`): each model's bits
     come from the file the record names -- the loaded model if its sha256 matches, else fetched from
     its source (`modelFileFeatures`) and required to hash to it -- and, as the record does not say which
     deploy it was played on, the person rules the site has had are tried newest first until one lands
     on the link's position. A model that cannot be had is refused with a visible message
     (`app:resume.modelUnavailable`), and the link opens as a position.
   - **The forced die is for one roll.** The HUD's die selector goes back to Auto once a move of
     yours has rolled with it (`afterOwnMove`): one click on a face no longer forces every roll
     after it. Auto-play always rolls.
   - **The build.** `vite.config.ts` writes the commit (`git rev-parse HEAD`) and whether tracked
     files differed from it (`dirty`) into `build_info.ts`, so a submitted game names what to
     rebuild it at; the engine fingerprint comes from the engine itself.

---

### Languages (`src/i18n/`, i18next)

The page and the leaderboard support English and Simplified Chinese (`zh-CN`), and every message
they show goes through the catalog. Chinese card names retain the contributor's reviewed glossary;
its translations live in `locales/zh-CN/`, with only the `_other` plural form. The language is `?lang=` when a
link names one, else the one chosen last in this browser (`localStorage` `ts.language`), else
English; choosing one in the header's select (hidden while there is one to choose) does not put it
in the address. `?lang=en-XA` is the pseudo-language: English with every message marked `⟦…⟧`,
never offered in the select, so a test (and a person) sees at once which text was never
translated. `initLanguage()` runs before either page draws, and a switch redraws in place (no
reload, no new game, the game and its undo untouched).

The header's track groups wrap as whole groups when their translated labels need more room,
rather than compressing Chinese labels into one character per line.
`test_e2e_i18n.py` exercises Chinese as well as the pseudo-language; `test_log_html.py`
checks translated card references and nested play-mode messages while saved data stays English.

* **English is the catalog, by readable ids.** Every message is an id in
  `src/i18n/locales/en/<namespace>.json` (`hud.json`: `{"pass": "Pass"}`), called as
  `t("hud:pass")`; another language is the same ids in `locales/<lang>/`, loaded with a dynamic
  `import()` only when chosen, and English stands in for any id it lacks. The English catalog types
  `t` (`src/i18n/i18next.d.ts`): an id it lacks does not compile.
* **One namespace per area** (`common`, `page` for index.html's markup, `app`, `hud`, `cards`,
  `tracks`, `map`, `rolls`, `region`, `analysis`, `trace`, `replay`, `debug`, `result`,
  `leaderboard`, `game`), and one per word table: `branches` (`game/branches.ts`), `effects` (by
  flag), `enums`, `endings`, `actions` (the model's choice names) and `log` (the action log's
  lines, `game/log.ts`). `common` holds what several areas say (the sides, the disclaimer, a
  turn's label "T3 AR4"). A new namespace goes in every language's `index.ts`.
* **Parameters are named** (`{{card}}`), plurals are the language's own forms (`worlds_one` /
  `worlds_other`, chosen by `count` through `Intl.PluralRules`; a language with one form has only
  `_other`), and a message is a whole sentence: never glue fragments in code, so a translator can
  reorder it.
* **`t` does not escape** (`escapeValue: false`): a message goes into `innerHTML` exactly as the
  template it replaced did, so escape a parameter with `escapeHtml` where that template did, and a
  catalog may hold markup (`<code>`, `<b>`, a link with `{{href}}`).
* **No `t()` at module level**: a constant built at import time stays English. Build text in the
  function that renders it.
* **Static markup** names its message: `data-i18n="page:newGame"` for the text and
  `data-i18n-title` / `-placeholder` / `-aria-label` for those attributes, the English left in the
  markup as it reads (`tests/web/test_i18n.py` holds the two equal). Wrap the text beside an `input`
  in a `<span>` to key it. An element whose text the code sets carries no `data-i18n`.
* **Names by id**: `cardName(id, english)`, `cardDescription`, `countryName`, `regionName`,
  `sideName("US")` -- a language's `game` namespace (by id), the engine's or the rules' English
  otherwise. `CARDS_METADATA`, the engine's names, enum values, saved games, replays, position
  links and the stats record stay English: only what is shown is translated, at the point it is
  shown.
* **Words decided before they are shown are Messages** (`message(key, params)`, `render(m, how)`):
  a branch's meaning, a choice's name (`actionLabel`; `actionName` stays the English port of
  Python's, kept as data), a roll's or a turn's label (`rollWhen`, `turnLabel`; the English stays
  in `when` / `label` beside them), and every line of the action log (`game/log.ts`). English kept
  as data -- a replay's descriptions, the stats record's texts, the model's choice names -- is
  rendered with `renderEnglish`, never with `render`.
* **Engine names** shown to a person go through `src/i18n/enums.ts`: `enumLabel(kind, NAME)` for a
  phase, decision type, play mode or Op mode (`enums:<kind>.<NAME>`, whose English is the name as
  the page showed it), a region by its English name (`regionName`; `enumLabel("region", NAME)`
  title-cases the engine's name into it), and `endingLabel(result.reason)` for why a game ended.
  `enumArg` / `endingArg` give the same as a Message parameter. An unknown name shows as before.
  An effect is named by `effectText(flag)` (`cards_view.ts`).
* **Redraw on a switch**: a component whose text is drawn once subscribes with
  `onLanguageChange(() => this.render())`; the static markup is redone first (`applyStatic`).
* **Errors**: the engine's and the network's error text is diagnostic and stays English; the
  sentence around it is translated (`t("leaderboard:loadFailed", { error })`).
* **Still English in every language**: a replay file's trace (its choice names are the file's),
  and a replay step's description where the step carries no action the page can name (it is shown
  as the file has it, `log:verbatim`). A log line is never text to be translated after it is built:
  it is a Message from the start (`game/log.ts`).
* **Translations come from translators**, not from code changes: a contributor adds or edits
  `locales/<lang>/*.json` only. A new language is a folder, an `index.ts`, an entry in `LANGUAGES`
  and `LOADERS` (`src/i18n/index.ts`), and its plural forms in `tests/web/test_i18n.py`.

## 4. Development & Build Commands

```bash
tools/scripts/build_web.sh      # from the repo root: the WebAssembly engine, then npm run build
npm install                     # install dependencies
npm run dev                     # Vite dev server, proxying /api to the local server on port 8000
npm run build                   # production bundle into dist/ (needs public/engine/ built first)
```

---

## 5. Verification & Regression Testing

`public/engine/` and `dist/` are not committed, so build them before running the web suite
(`tools/scripts/build_web.sh`). Invoke pytest as a module, never via `.venv/bin/pytest`: that
console script carries an absolute shebang and breaks if the venv is moved. The browser tests need
a Playwright Chromium (`.venv/bin/python -m playwright install chromium`).

```bash
tools/scripts/build_web.sh
PYTHONPATH=.:build/release .venv/bin/python -m pytest -q tests/web
```

| test | holds |
|:---|:---|
| `test_wasm_engine.py` | the WebAssembly engine is the native one: 200 whole games, and display JSON / save JSON / observations / masks at every step of games driven by clicks |
| `test_e2e_action_log.py` | in Chromium: the turn's last realignment keeps its dice and the turn's end is its own entry; a click that rolls twice (a realignment with the opponent's war card) logs both dice; the card Aldrich Ames has the US discard in the headline is a discard, not a headline; Five Year Plan's and Terrorism's random discards are their own lines, with whether Five Year Plan's event fires; Missile Envy's exchange says the card taken and how it resolves; Chernobyl's options are region names in the HUD and the log |
| `test_describe_golden.py` | the TypeScript action log, rendered in English, writes what the Python session wrote (1,529 steps); after an engine change refuses a recorded action, re-record with `fixtures/make_describe_golden.py` |
| `test_e2e_board_display.py` | in Chromium: this turn's effects on top of the map (not permanent ones, not Space Race attempts), control as the country's fill (a highlighted target included), an empty influence space blank with the US marker left and the controlling one flipped, the hover card's control arithmetic and neighbour highlight, and the roll tray and the rolled country's die (no roll from an earlier turn; a Space Race roll marks no country), a redraw putting a tapped country's card away, a drag whose release was outside the window ending, the space perks named as their boxes |
| `test_e2e_mobile.py` | in Chromium at 390px with touch: one column with the map first and nothing wider than the screen, the region buttons clear of the zoom buttons and framing their region, a tap showing a non-target country's card and a tap on open map closing it, a badge opening the region's scoring summary with the right rows, and the space pills' next Ops and roll |
| `test_position_tokens.py` | a `pos=` token means the same position to the page and to Python's zlib |
| `test_local_server.py` | the local server lists and exports checkpoints, serves replays, and nothing outside its trees |
| `test_e2e_workbench.py` | in Chromium: a game played by the page, the model readout against Python's `read_policy`/`read_critic`, the live critic lighting the side to move, country probabilities clear of the influence, the cards column left of the map (and stacked when narrow), the Piles tab packed by side then Ops, a log card's tooltip on hover, auto-play + undo, links, a dropped `.onnx`, debug overrides, replay export, and the page on a static server with no API (GitHub Pages) |
| `test_e2e_player_view.py` | in Chromium, a player's view: the other hand and the deck are one unseen pile on every tab, the other side's deal and face-down headline are not logged (the cards leaving its hand are), its latest turn's countries are marked on the map, its decision is hidden and clicks for it refused, *New Game* and the view select fit a 1366px screen; the play-mode question holds the model & search section folded and sets the search for a side (rollout root by default) and leaves it alone for Developer unless changed there, the model · mode dialog sets it at once and its Escape takes back no move, describes the spec it would keep, and its Escape takes back no move; Show analysis follows the view and the toggle; with a model, the player's own decisions show no readout, no badges and no favourite and are not searched until Show analysis is on, a change of view keeps the search already made, the question starts one search at a time (the runner supersedes a waiting request), a failed search is reported in a player's view, and a change of view drops a move armed for the old auto side |
| `test_e2e_replay_trace.py`, `test_e2e_space_race.py` | replay trace views (the readout lights the next step's player); the header tracks and the Space Race widget |
| `test_log_html.py` | `game/log.ts` `lineHtml` under node: on a two-turn game's grouped log, every card argument is a `span.log-card` under its name, in order, a deal's cards too, a number that is no card is not, and the line is otherwise its English; in the pseudo-language every heading and line is marked as translated and its cards are still spans |
| `test_recent_rolls.py` | `game/rolls.ts`, `roll_tray.ts` and the log's dice lines (`game/describe.ts`) under node: the turn's last coup shown in the next headline and gone a half round later, every die of one click, a replay file's snapshot roll, the Olympic sponsor's die without its +2 (tray and log) |
| `test_value_readings.py` | `trace_view.ts` under node: the decider of each replay position, the calibrated P(US wins), VP ×20, the terminal case, the `ΔP` chip |
| `test_web_workbench.py` | the bundled rules metadata, the page's DOM, replay snapshots |
| `test_game_stats.py` | `game/record.ts` and the stats Worker under node: two games played in the page's `GameSession` (a clean one, one with every mark), each side seated as `seatSides` seats it, re-drive in the Python engine to the submitted final position, the page's summary is Python's, the log is under 7 bytes a step, a stored record plays back as a reload does -- each step seated as played, also for a game that unseated would land elsewhere -- and the Worker keeps a game once, refuses another origin, a game without a login and the fourth an hour, and stores nothing without its `IP_SALT` (500); a reload's person rules are `game_stats.py`'s `PERSON_RULES_HISTORY` |
| `test_sha256.py` | `game/sha256.ts` under node: FIPS 180-4's vectors, hashlib on lengths around every block boundary, with and without crypto.subtle |
| `test_rollout_spec.py` | `analysis/rollout_spec.ts`: one spelling per search, and the rules it takes are the engine's (`ts.rollout_parse_rule`) on a table of edge cases |
| `test_i18n.py` | the language catalogs: every translation is of an English id with its parameters and the language's own plural forms, card/country/region names keyed by the rules' ids, every `data-i18n*` key in the two pages English and the markup reading as it |
| `test_effects_panel.py` | the "in effect" panel covers every effect flag the display state exports (`bindings/state_json.cpp`), each in `EFFECT_INFO_MAP` with its words in `effects.json`; the flags that are no effect (how a game ended, Space Race attempts) are listed |
| `test_e2e_game_stats.py` | in Chromium: a finished game opens the result dialog once with its notes (download only without an endpoint), Escape closes it without a take-back, the Result button reopens it; a forced die goes back to Auto once it has rolled; a reload plays the stored game back (same id, steps and undo) |

The TypeScript under test in node (`tests/web/js/*.ts`) is bundled with the esbuild that ships
with Vite (`tests/web/js_runner.py`).
