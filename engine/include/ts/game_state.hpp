#pragma once
#include <cstdint>
#include <array>
#include <string_view>
#include <type_traits>
#include <utility>
#include "types.hpp"
#include "constants.hpp"
#include "invariant_failed.hpp"

namespace ts {

enum class RollType : uint8_t {
    NONE = 0,
    COUP = 1,
    REALIGNMENT = 2,
    SPACE_RACE = 3,
    WAR_EVENT = 4,
    OLYMPIC_GAMES = 5,
    SUMMIT = 6,
    TRAP_ESCAPE = 7,
    // Not a die at all: the turn's cleanup, parked on the chance-node machinery so it becomes a
    // step of its own rather than happening inside the action round that ended the turn. Two
    // reasons. The score the log narrates for a turn's last action round is the score *before*
    // cleanup pays the Military Operations deficit, and with cleanup folded into the same step
    // there was no moment at which the engine held that number, so the comparison had to be
    // skipped -- one entry in eight going unchecked. And a game decided during an action round
    // must not have cleanup applied to it afterwards: awarding the deficit at 20 VP moved the
    // score back off 20 and un-won a won game.
    TURN_CLEANUP = 8
};

// Structured record of a die roll event occurring within a step (16 bytes)
struct alignas(2) DieRollRecord {
    RollType type = RollType::NONE;
    Player roller = Player::NONE;
    uint8_t card_id = 0;
    uint8_t country_id = 255;  // 255 if not country-targeted
    uint8_t roll1 = 0;         // Primary / Active / US / Sponsor roll (1..6)
    int8_t mod1 = 0;           // Primary modifier (Ops / adjacency / dom)
    uint8_t roll2 = 0;         // Opponent / USSR roll (1..6, 0 if none)
    int8_t mod2 = 0;           // Opponent modifier
    bool success = false;
    int8_t net_delta = 0;      // Influence removed or VP awarded
    uint8_t padding[6] = {0};
};
static_assert(sizeof(DieRollRecord) == 16, "DieRollRecord must be exactly 16 bytes");
static_assert(std::is_trivially_copyable_v<DieRollRecord>, "DieRollRecord must be trivially copyable");

// What one Event did to VP and DEFCON within a step (4 bytes). A step can resolve several
// Events -- the second headline commit resolves both headlines, Missile Envy fires the card it
// takes -- and a log comparing the state before and after the step sees only their sum: at
// turn 8's headline of the workbench game nuclear_test_ban, Nuclear Test Ban's +1 VP for the
// US and Pershing II's +1 VP for the USSR netted to nothing, and neither was logged.
struct EventTrackRecord {
    uint8_t card_id = 0;       // the resolving card
    int8_t  vp_delta = 0;      // positive toward the US, as victory_points
    int8_t  defcon_delta = 0;
    uint8_t padding = 0;
};
static_assert(sizeof(EventTrackRecord) == 4, "EventTrackRecord must be exactly 4 bytes");

// P65 (owner, 2026-12-14, "Level 1"): one entry of the turn record -- one public engine micro-action of the current
// turn, as the engine applied it, with the raw local facts at the time. 9 bytes, alignment 1 (owner: 9 bytes, the
// freed 192 kept as headroom). Byte 0, `head`: bits 0-2 the decision type (DecisionType 1..7), bits 3-4 who acted
// (0 nobody, 1 US, 2 USSR), bits 5-7 the MicroAction's flags in place (0x20 REGION, 0x40 DEFCON_VALUE, 0x80
// CONFIRM_DONE). Bytes 1-8, a little-endian 64-bit field (ts/turn_record.hpp packs and unpacks it):
//   bits  0-7   primary_id: a card, a country, a branch, a play mode -- on a die (ROLL_DIE) the acting side's die
//   bits  8-10  secondary_id: on a die the opponent's (Summit: the USSR's); 0 on every other decision, and stored
//               capped at 7 (the engine reads it only on a die, 0..6)
//   bits 11-17  the card being resolved: the frame's resolving_card, else its pending_op_card (0 none)
//   bits 18-45  both sides' influence in the entry's country just before and just after the step, US before, USSR
//               before, US after, USSR after, 7 bits each, capped at 127 (INFLUENCE_CAP in turn_record.hpp; a test and
//               ts_fuzz fail if any influence reaches it, so the cap is never met silently); 0 with no country
//   bits 46-52  the country (0..83; 127 none)
//   bits 53-55  DEFCON after the step (1..5)
//   bits 56-61  VP after the step, signed (-20..20, the engine's clamp)
//   bits 62-63  unused
struct TurnRecordEntry {
    uint8_t bytes[9];
};
static_assert(sizeof(TurnRecordEntry) == 9, "TurnRecordEntry must be exactly 9 bytes");
static_assert(alignof(TurnRecordEntry) == 1, "TurnRecordEntry must pack without padding");

// P65: the current turn's public micro-actions, in order (ts/turn_record.hpp writes it, StateMachine::step being
// the one writer; start_turn clears it). It replaces the action-history ring and the turn aggregates, which no
// code read. On overflow the turn stops being recorded and `overflow` says so until the next turn's start.
struct TurnRecord {
    static constexpr uint8_t CAPACITY = 192;
    std::array<TurnRecordEntry, CAPACITY> entries;
    uint8_t count;
    uint8_t overflow;   // 1: the turn held more than CAPACITY entries; those after the last are not recorded
};
static_assert(sizeof(TurnRecord) == 192 * 9 + 2, "TurnRecord packs its entries without padding");

// Influence state per country node (84 countries)
struct alignas(2) CountryState {
    uint8_t us_influence;
    uint8_t ussr_influence;

    inline uint8_t get_influence(Player p) const noexcept {
        if (p == Player::US) return us_influence;
        if (p == Player::USSR) return ussr_influence;
        return 0;
    }

    inline void add_influence(Player p, uint8_t amt) noexcept {
        if (p == Player::US) {
            uint32_t sum = static_cast<uint32_t>(us_influence) + amt;
            us_influence = static_cast<uint8_t>(sum > 255 ? 255 : sum);
        } else if (p == Player::USSR) {
            uint32_t sum = static_cast<uint32_t>(ussr_influence) + amt;
            ussr_influence = static_cast<uint8_t>(sum > 255 ? 255 : sum);
        }
    }

    inline void remove_influence(Player p, uint8_t amt) noexcept {
        if (p == Player::US) {
            us_influence = (amt >= us_influence) ? 0 : static_cast<uint8_t>(us_influence - amt);
        } else if (p == Player::USSR) {
            ussr_influence = (amt >= ussr_influence) ? 0 : static_cast<uint8_t>(ussr_influence - amt);
        }
    }
};

// P59 (owner, 2026-11-29): how a card play used its card, for the LAST_PLAY observation block. An opponent's card
// played for its Ops counts as its Ops, either order; PENDING_OPS is an opponent's card played event first whose Ops
// mode is not chosen yet (internal: it never reaches a record, which reads it as EVENT if the Ops never came).
enum class PlayUse : uint8_t {
    NONE        = 0,   // a trap's discard, or a play still open
    EVENT       = 1,   // the card's Event only (a headline, a scoring card, an own or neutral card as its Event)
    INFLUENCE   = 2,
    COUP        = 3,
    REALIGN     = 4,
    SPACE       = 5,
    PENDING_OPS = 6,
};

// One side's last completed card play (P59): what it did to the board, country by country, and the card. A card play
// is one side's action round from its card choice to the round's end -- every Event inside it and every answer the
// other side was asked for included -- or its own headline. Written when the play completes (StateMachine's
// last-play hooks); the open play's start board is GameState::open_play. Public information only. Read by no rule:
// only the LAST_PLAY observation block and the display read it, so games are unchanged.
struct LastPlayRecord {
    std::array<int16_t, 84> own_delta;     // the player's own influence change in each country, signed
    std::array<int16_t, 84> other_delta;   // the other side's influence change in each country, signed
    uint8_t card;                          // 1..110; 0 before the side's first play
    PlayUse use;
    uint8_t turn;                          // the turn the play was made in
    uint8_t reserved;
};

// The card play in progress (P59): its owner (NONE: none open), its card and use so far, and the board at its card
// choice, from which the record's changes are taken when it completes.
struct OpenPlay {
    std::array<CountryState, 84> start;
    Player  owner;
    uint8_t card;
    PlayUse use;
    uint8_t turn;
    // The second headline, committed with the first: its play is recorded even when an Event cancels its card
    // (Defectors clears headline_second_card).
    uint8_t next_headline_card;
    Player  next_headline_owner;
};

// Single Frame of the Decision State Machine
struct alignas(64) DecisionContext {
    Player       decision_player;       // Player making current micro-decision
    DecisionType decision_type;         // Active primitive decision type
    OpMode       op_mode;               // Active OpMode (INFLUENCE=0, COUP=1, REALIGN=2)
    uint8_t      pending_op_card;       // Card ID pending Op resolution
    uint8_t      pending_ops_value;     // Effective Ops available for pending Op mode
    uint8_t      remaining_steps;       // Ops points or node selections remaining in sequence (0..7)
    uint8_t      max_per_country;       // Maximum influence placements/removals allowed per country
    uint8_t      allow_early_stop;      // 1 if CONFIRM_DONE (0x80) is legal, 0 otherwise
    uint8_t      resolving_card;        // Card ID currently executing (1..110)
    uint8_t      timing_branch;         // 0 = OPS_FIRST, 1 = EVENT_FIRST, 255 = NONE

    // Transient tracking across sub-actions (cleared when resolving_card finishes)
    std::array<uint64_t, 2> start_influence_nodes; // Bitmask of countries with friendly influence at start of Op
    std::array<uint64_t, 2> visited_nodes;         // 128-bit bitmask of nodes already modified
    // Placements or removals per country during this event, two bits each: 84 countries in
    // 24 bytes rather than 84. Behind accessors so the packing is not visible to callers.
    //
    // Two bits is exactly the range. No card allows more than two per country -- every
    // max_per_country in the engine is 0, 1 or 2 -- and every handler that bumps a count now
    // enforces its own limit, either `node_count(cid) < 2` or `!is_visited(cid)`, which caps at
    // one. Socialist Governments was the single exception and is fixed alongside this; it left
    // the cap to the mask, so a caller stepping past the mask could take all three of its
    // Influence out of one country.
    //
    // Three is therefore unreachable and saturating there is a backstop, not a design margin.
    // Each field sits at an even bit offset, so none straddles a word.
    std::array<uint64_t, 3> node_count_bits;
    uint8_t                 suppress_op_card_event; // 1 = do not fire pending_op_card's event
    uint8_t                 event_granted_ops;      // 1 = Ops came from an event, not a card play

    // The chance node about to resolve, named rather than packed into temp_cards.
    //
    // Forced dice deliberately do NOT live here. A forced roll is a test and replayer
    // affordance, not game state, and the ROLL_DIE action already carries two: `primary_id` is
    // the acting player's die and `secondary_id` the opponent's. Storing them per-side here and
    // reading them per-actor at the chance node is what made a USSR realignment read its two
    // dice swapped; with nothing stored there is nothing to swap.
    RollType pending_roll;    // NONE when no chance node is staged
    uint8_t  roll_target;     // country id; a card id for SPACE_RACE and TRAP_ESCAPE
    Player   roll_actor;      // who rolls; NONE means the phasing player

    // Which stage a multi-stage event is in: CHE's second coup, De-Stalinization's placement
    // phase. Both used to fake this -- CHE by storing `country + 1` in a card slot,
    // De-Stalinization by reading `max_per_country == 0` -- for want of a field to put it in.
    uint8_t  event_stage;

    // The Ops budget before any conditional region bonus (China Card in Asia, Vietnam Revolts in
    // Southeast Asia): what the budget falls back to when a placement or roll leaves the region.
    // Set by whoever grants the Ops, because only the grant knows it -- the card in
    // pending_op_card does not: Olympic Games grants 4 on a 2 Ops card. 0 in a frame that
    // predates it, and then the ladder falls back to the card.
    uint8_t  ops_plain;

    // P43 (ts/canonical.hpp): 1 + the rank, in the placing seat's order, of the last country placed in
    // this run (0: none), the run it belongs to (canonical::run_tag) and the points it left. Written only
    // while the placing seat plays a canonical bit, so all three stay 0 in every game without one.
    uint8_t  canon_floor;
    uint8_t  canon_left;
    uint16_t canon_tag;

    static constexpr uint8_t NODE_COUNT_MAX = 3;   // two bits; no card allows more than 2

    inline uint8_t node_count(uint8_t node) const noexcept {
        if (node >= 84) return 0;
        const size_t bit = static_cast<size_t>(node) * 2;
        return static_cast<uint8_t>((node_count_bits[bit >> 6] >> (bit & 63)) & 0x3ULL);
    }

    inline void set_node_count(uint8_t node, uint8_t value) noexcept {
        if (node >= 84) return;
        const size_t bit = static_cast<size_t>(node) * 2;
        const size_t word = bit >> 6;
        const size_t off = bit & 63;
        node_count_bits[word] &= ~(0x3ULL << off);
        node_count_bits[word] |= (static_cast<uint64_t>(value & 0x3) << off);
    }

    inline void bump_node_count(uint8_t node) noexcept {
        const uint8_t now = node_count(node);
        if (now < NODE_COUNT_MAX) set_node_count(node, static_cast<uint8_t>(now + 1));
    }

    inline void clear_node_counts() noexcept { node_count_bits = {}; }

    // An influence placement spending a card's Ops: the frame begin_op_mode opens. Every Ops
    // entry opens it with pending_op_card set and resolving_card cleared, while an event's own
    // placement keeps its card in resolving_card, so the two never share this test.
    //
    // Its points must all be spent. CONFIRM_DONE is offered only when the board has no legal
    // target left -- one point against enemy-controlled countries only, or the China Card's
    // Asian point with nothing reachable in Asia -- and that is a legitimate end, not a defect.
    inline bool is_ops_influence_play() const noexcept {
        return decision_type == DecisionType::POINT_NODE && op_mode == OpMode::INFLUENCE &&
               pending_op_card != 0 && resolving_card == 0;
    }

    inline void set_start_influence(uint8_t node) noexcept {
        if (node < 64) start_influence_nodes[0] |= (1ULL << node);
        else if (node < 84) start_influence_nodes[1] |= (1ULL << (node - 64));
    }

    inline void clear_start_influence(uint8_t node) noexcept {
        if (node < 64) start_influence_nodes[0] &= ~(1ULL << node);
        else if (node < 84) start_influence_nodes[1] &= ~(1ULL << (node - 64));
    }

    inline bool has_start_influence(uint8_t node) const noexcept {
        if (node < 64) return (start_influence_nodes[0] & (1ULL << node)) != 0;
        if (node < 84) return (start_influence_nodes[1] & (1ULL << (node - 64))) != 0;
        return false;
    }

    // Whose influence the snapshot holds, in two of the bits above country 83 (nodes 126 and 127).
    // A snapshot without either bit -- one restored from a save made before the bits existed --
    // still gates adjacency, but not the target country (Operations::can_place_influence).
    //
    // PENDING (node 125) marks a snapshot taken before an event-first Event whose Ops have not
    // begun: it answers its owner's question, but gates the other side's only once the Ops begin,
    // which is when a snapshot has always started gating it.
    static constexpr uint64_t START_INFLUENCE_PENDING    = 1ULL << 61;
    static constexpr uint64_t START_INFLUENCE_OWNER_US   = 1ULL << 62;
    static constexpr uint64_t START_INFLUENCE_OWNER_USSR = 1ULL << 63;

    inline bool has_start_influence_snapshot() const noexcept {
        return start_influence_nodes[0] != 0 || start_influence_nodes[1] != 0;
    }

    inline bool start_influence_pending() const noexcept {
        return (start_influence_nodes[1] & START_INFLUENCE_PENDING) != 0;
    }

    inline void set_start_influence_owner(Player p) noexcept {
        start_influence_nodes[1] |= (p == Player::US) ? START_INFLUENCE_OWNER_US : START_INFLUENCE_OWNER_USSR;
    }

    inline bool start_influence_owned_by(Player p) const noexcept {
        if (p == Player::NONE) return false;
        return (start_influence_nodes[1] &
                ((p == Player::US) ? START_INFLUENCE_OWNER_US : START_INFLUENCE_OWNER_USSR)) != 0;
    }

    inline void mark_visited(uint8_t node) noexcept {
        if (node < 64) {
            visited_nodes[0] |= (1ULL << node);
        } else if (node < 84) {
            visited_nodes[1] |= (1ULL << (node - 64));
        }
    }

    inline bool is_visited(uint8_t node) const noexcept {
        if (node < 64) {
            return (visited_nodes[0] & (1ULL << node)) != 0;
        } else if (node < 84) {
            return (visited_nodes[1] & (1ULL << (node - 64))) != 0;
        }
        return false;
    }
};

// =============================================================================
// Complete Unified Game State
// =============================================================================
struct alignas(64) GameState {
    // -------------------------------------------------------------------------
    // 1. Global Tracks
    // -------------------------------------------------------------------------
    int8_t  victory_points;            // Range: [-20, +20] (+20 = US win, -20 = USSR win)
    uint8_t defcon;                    // Range: [1, 5]
    uint8_t us_mil_ops;                // Range: [0, 5]
    uint8_t ussr_mil_ops;              // Range: [0, 5]
    uint8_t us_space_track;            // Range: [0, 8]
    uint8_t ussr_space_track;          // Range: [0, 8]
    uint8_t turn;                      // Range: [1, 10]
    uint8_t action_round;              // Rounds played: [1, 8] (8 with North Sea Oil or a Space Station).
                                       // Cleanup reads one past the last: 9 after a US eighth round.

    // -------------------------------------------------------------------------
    // 2. Phasing, Priority & Forced Plays
    // -------------------------------------------------------------------------
    Player  phasing_player;            // Active player executing the action round
    uint8_t headline_us_card;          // Stored US headline card ID (1..110, 0 if NONE)
    uint8_t headline_ussr_card;        // Stored USSR headline card ID (1..110, 0 if NONE)
    uint8_t headline_first_card;       // Card ID resolving 1st in headline (1..110, 0 if NONE)
    uint8_t headline_second_card;      // Card ID resolving 2nd in headline (1..110, 0 if NONE)
    uint8_t headline_stage;            // 0 = choosing, 1 = resolving 1st, 2 = resolving 2nd, 3 = done
    Player  headline_first_owner;      // Player who selected 1st headline card
    Player  headline_second_owner;     // Player who selected 2nd headline card
    Phase   current_phase;             // Active game phase
    Player  forced_card_player;        // Player forced to play specific card (Missile Envy)
    uint8_t forced_card_id;            // Card ID forced on next AR (49 for Missile Envy, 0 if NONE)
    uint8_t defcon_dropped_to_2; // 1 if DEFCON has reached 2 since the phase began (NORAD).
                                 // Cleared when an action round ends and when the headline
                                 // does, so a headline's drop cannot claim a later round.
    DieRollRecord last_roll;           // Structured record of die roll event occurring in current step
    uint8_t last_die_roll;             // Backwards-compat: result of most recent die roll (1..6, 0 if none)
    uint8_t last_opp_die_roll;         // Backwards-compat: opponent die roll

    // Every Event of the current step that moved VP or DEFCON, in the order each finished, its
    // own change only: an Event that set off another (Missile Envy, Five Year Plan) is recorded
    // net of the one it set off, which has its own record. Reset with last_roll at each step.
    static constexpr uint8_t EVENT_TRACKS_MAX = 6;   // as deep as ctx_stack nests Events
    std::array<EventTrackRecord, EVENT_TRACKS_MAX> last_event_tracks;
    uint8_t last_event_track_count;

    // Forced deal: the cards the NEXT deal gives each player, supplied by a replay source.
    //
    // A die roll already has an override -- a ROLL_DIE action carries the value -- but a deal
    // does not, and a deal is not a decision, so there is no action to hang one on. Without this
    // a replay cannot be made self-contained: re-driving a recorded game on an engine whose
    // shuffle or draw order has changed diverges at the first deal, silently, producing a
    // different game rather than an error (BUGS.md TODO).
    //
    // PER PLAYER, not one queue in deal order, and that is the point: what is recorded is WHICH
    // CARDS each side received, so a replay survives a change to the deal algorithm itself and
    // not merely to the shuffle. A single queue consumed in the engine's own order would
    // misassign every card the day that order changed, and would do it silently.
    //
    // Inert when empty, which is every normal game. A named card that is not in the draw deck
    // when the deal reaches it is a contradiction between the recording and the engine, and is
    // reported rather than skipped -- see StateMachine::deal_cards_to_hands.
    static constexpr uint8_t FORCED_DEAL_MAX = 9;   // a deal tops a hand up to at most 9
    uint8_t forced_deal_us[FORCED_DEAL_MAX];
    uint8_t forced_deal_ussr[FORCED_DEAL_MAX];
    uint8_t forced_deal_us_count;
    uint8_t forced_deal_ussr_count;
    uint8_t forced_deal_us_pos;
    uint8_t forced_deal_ussr_pos;

    // -------------------------------------------------------------------------
    // 3. China Card Status
    // -------------------------------------------------------------------------
    Player  china_card_holder;         // US or USSR
    uint8_t china_card_playable;       // 1 if face up / playable, 0 if face down

    // -------------------------------------------------------------------------
    // 4. The rule bits each seat plays (obs_features::RULES), by seat_index()
    // -------------------------------------------------------------------------
    // A clear bit is the rule from before it; zero (a bare state) is feature set 0's rules.
    uint32_t seat_rules[2] = {0u, 0u};

    // P43 V3 (obs_features::CANONICAL_LEARNED): the pending run's order, each country's rank in the deciding
    // network's priority (0 = highest), and the run it belongs to (canonical::run_tag; 0 = none). Given by the
    // harness at the run's first decision and cleared when the run ends; zero in every game without the bit.
    uint8_t  canon_prio[84] = {};
    uint16_t canon_prio_tag = 0;

    // -------------------------------------------------------------------------
    // 5. Persistent Board Flags & Parametric Effects (64-bit bitfield)
    // -------------------------------------------------------------------------
    uint64_t persistent_effects;

    // -------------------------------------------------------------------------
    // 6. Card Registry Locations (Index 0 unused, 1..110)
    // -------------------------------------------------------------------------
    std::array<CardLocation, 111> card_locations;

    // -------------------------------------------------------------------------
    // 7. Board Graph Nodes (84 Countries)
    // -------------------------------------------------------------------------
    std::array<CountryState, 84> countries;

    // -------------------------------------------------------------------------
    // 8. Re-entrant Decision State Machine Stack (depth: the ctx_stack array below)
    // -------------------------------------------------------------------------
    // Events nest: Missile Envy takes a card whose Event fires, that Event is Five Year Plan
    // and makes its opponent discard a card whose Event fires in turn, and so on. Three frames
    // was not enough for chains the game can actually produce -- Missile Envy into Five Year
    // Plan into Grain Sales into Star Wars is already four -- and going past the end did
    // nothing at all, silently, so the fourth link ran inside the third link's frame.
    //
    // Packing node_counts took the frame from 192 bytes to 128, so six frames cost 768 against
    // the old three's 576 -- 192 bytes for twice the depth, in a GameState with 2.5 KB spare.
    std::array<DecisionContext, 6> ctx_stack;
    uint8_t                       ctx_stack_depth; // 0 = base context, 1..5 = nested

    inline DecisionContext& ctx() noexcept {
        return ctx_stack[ctx_stack_depth];
    }
    inline const DecisionContext& ctx() const noexcept {
        return ctx_stack[ctx_stack_depth];
    }
    // A card being played for its Ops on any open frame (the top frame's resolving card is checked by
    // each caller). Such a card stays in its owner's hand until the play finishes, and an event
    // scanning that hand must not find it: a top-frame-only test let Grain Sales fired by Five Year
    // Plan draw Five Year Plan itself (audit E-6, 2026-11-22). A lower frame's RESOLVING card is not
    // one: an Event can hand its own card over (Missile Envy into the opponent's hand), where the next
    // Event may legitimately find it -- Five Year Plan discards it at turn 4's headline of game 206.
    inline bool card_in_play(uint8_t card) const noexcept {
        for (uint8_t d = 0; d <= ctx_stack_depth && d < ctx_stack.size(); ++d) {
            if (ctx_stack[d].pending_op_card == card) return true;
        }
        return false;
    }
    // Nor is a card its own Event handed to the opponent. A card played as its Event keeps the
    // pending_op_card its selection set (the observation's op-mode slot reads it), which is harmless
    // while the card stays where the play put it -- but Missile Envy goes into the opponent's hand, and
    // left marked it stayed invisible there for the rest of the play: Grain Sales could not draw it,
    // Terrorism or Five Year Plan discard it, Blockade or Latin American Debt Crisis offer it (at turn 9
    // AR6 of ts-replayer game 161 Five Year Plan discarded South America Scoring where the log has
    // Missile Envy), and a headline Grain Sales that drew it discarded it at the headline's end (fix
    // verification V-1 / V-2, 2026-11-22). Called where the card changes hands.
    inline void release_handed_over_card(uint8_t card) noexcept {
        for (uint8_t d = 0; d <= ctx_stack_depth && d < ctx_stack.size(); ++d) {
            if (ctx_stack[d].pending_op_card == card) ctx_stack[d].pending_op_card = 0;
        }
    }
    // Returns false when the stack is full, which the caller must not ignore: running the next
    // event in the current frame is how the old silent version corrupted it.
    [[nodiscard]] inline bool push_context() noexcept {
        if (ctx_stack_depth + 1 >= ctx_stack.size()) return false;
        ctx_stack_depth++;
        ctx_stack[ctx_stack_depth] = DecisionContext{};
        return true;
    }
    inline void pop_context() noexcept {
        // Popping an empty stack is a bug in whichever handler did it, never a no-op to
        // continue from.
        if (ctx_stack_depth == 0) invariant_failed("pop_context on an empty decision stack", 0);
        ctx_stack_depth--;
    }

    // -------------------------------------------------------------------------
    // 9. The turn record (P65): the current turn's public micro-actions, in order. No rule reads it.
    // -------------------------------------------------------------------------
    TurnRecord turn_record;

    // P59: each side's last completed card play, by seat_index(), and the play in progress. Read only by the
    // LAST_PLAY observation block and the display; no rule reads either, so a game is the same with or without them.
    std::array<LastPlayRecord, 2> last_play;
    OpenPlay                      open_play;

    // -------------------------------------------------------------------------
    // 10. Deterministic PRNG State (SplitMix64)
    // -------------------------------------------------------------------------
    uint64_t rng_state;

    // Fast helper methods
    inline bool has_flag(uint64_t flag) const noexcept {
        return (persistent_effects & flag) != 0;
    }
    inline void set_flag(uint64_t flag) noexcept {
        persistent_effects |= flag;
    }
    inline void clear_flag(uint64_t flag) noexcept {
        persistent_effects &= ~flag;
    }

    // Space race attempts state tracking (stored in persistent_effects bits 43..46)
    inline uint8_t get_space_turns_used(Player p) const noexcept {
        if (p == Player::US) {
            if (has_flag(effect_bits::SPACE_US_ATTEMPT_2)) return 2;
            if (has_flag(effect_bits::SPACE_US_ATTEMPT_1)) return 1;
            return 0;
        } else if (p == Player::USSR) {
            if (has_flag(effect_bits::SPACE_USSR_ATTEMPT_2)) return 2;
            if (has_flag(effect_bits::SPACE_USSR_ATTEMPT_1)) return 1;
            return 0;
        }
        return 0;
    }

    inline void record_space_attempt(Player p) noexcept {
        if (p == Player::US) {
            if (!has_flag(effect_bits::SPACE_US_ATTEMPT_1)) {
                set_flag(effect_bits::SPACE_US_ATTEMPT_1);
            } else {
                set_flag(effect_bits::SPACE_US_ATTEMPT_2);
            }
        } else if (p == Player::USSR) {
            if (!has_flag(effect_bits::SPACE_USSR_ATTEMPT_1)) {
                set_flag(effect_bits::SPACE_USSR_ATTEMPT_1);
            } else {
                set_flag(effect_bits::SPACE_USSR_ATTEMPT_2);
            }
        }
    }

    inline void set_space_turns_used(Player p, uint8_t count) noexcept {
        if (p == Player::US) {
            clear_flag(effect_bits::SPACE_US_ATTEMPT_1 | effect_bits::SPACE_US_ATTEMPT_2);
            if (count >= 1) set_flag(effect_bits::SPACE_US_ATTEMPT_1);
            if (count >= 2) set_flag(effect_bits::SPACE_US_ATTEMPT_2);
        } else if (p == Player::USSR) {
            clear_flag(effect_bits::SPACE_USSR_ATTEMPT_1 | effect_bits::SPACE_USSR_ATTEMPT_2);
            if (count >= 1) set_flag(effect_bits::SPACE_USSR_ATTEMPT_1);
            if (count >= 2) set_flag(effect_bits::SPACE_USSR_ATTEMPT_2);
        }
    }
};

static_assert(std::is_trivially_copyable_v<GameState>, "GameState must be trivially copyable");
static_assert(sizeof(GameState) <= 4096, "GameState exceeds 4 KB L1/L2 footprint limit");

// Neural Network / RL Observation Buffer -- layout v2.3, 3824 floats, and the only layout.
//
// legacy (4293) and v2.1 (3891) are gone. Both existed only as the base of a chain this buffer
// was built on top of, and a `layout` parameter that could name them is what let four separate
// probes hand a v2.x network legacy floats and read a number back rather than an exception.
// With one layout there is no parameter to get wrong.
struct alignas(64) ObservationBufferV23 {
    // 26, not 28: can_my_realign and can_opp_realign are dropped. can_realign is exactly
    // can_coup_or_realign, and can_coup is that plus "The Reformer blocks USSR coups in Europe",
    // so the two pairs are identical outside that one late-war card -- 168 floats for a case that
    // effectively does not arise. can_my_coup / can_opp_coup carry the whole signal.
    float board_features[84 * 26];
    float card_features[110 * 14];   // v2.1's 13, plus "which card this decision is about"
    float global_features[100];      // v2.1's 72 written ones, plus the 28-float context
    // No turn_aggregates and no active_player. Twenty of those 32 floats had no writer anywhere
    // in the engine, and ColdWarNetV2 never sliced any of them -- its forward pass stops at the
    // global block -- so the 12 that were written never reached a network either. Which side is
    // to move is already in global_features[61] (I_AM_US) and in every perspective-relative
    // feature around it.
};

// Card status slots. Slots 0..7 say where the card is, from the observer's point of view;
// the property block starts at PROPERTY_BASE.
namespace card_slots {
    constexpr size_t DECK_OR_HIDDEN       = 0; // draw deck, or an opponent card I have not seen
    constexpr size_t MY_HAND              = 1;
    constexpr size_t KNOWN_OPPONENT_HAND  = 2;
    constexpr size_t DISCARD              = 3;
    constexpr size_t REMOVED              = 4;
    constexpr size_t ONGOING              = 5;
    constexpr size_t PEEKED               = 6;
    constexpr size_t NOT_IN_GAME          = 7;
    // v2.2 and later. Graded rather than a flag, so one slot answers three questions about the
    // chain a decision sits in: 1.0 is the card this decision is about, 0.6 a card suspended
    // below it while that one resolves, and 0.3 the card committed to resolve next -- the
    // unrevealed second headline, which the model could previously see the *owner* of but not
    // the card. Magnitudes rather than extra blocks: another 110-wide slot would be empty
    // almost always, and this one already exists.
    constexpr size_t ACTIVE_CARD          = 13;
    constexpr float  ACTIVE_NOW           = 1.0f;
    constexpr float  ACTIVE_SUSPENDED     = 0.6f;
    constexpr float  ACTIVE_NEXT          = 0.3f;
    constexpr size_t V23_FEATURES         = 14;
    constexpr size_t PROPERTY_BASE        = 8;
}

// The number of floats a consumer reads, which is NOT sizeof(buffer)/sizeof(float): both
// buffers are alignas(64) and so are padded past their last member. Everything that copies an
// observation out copies exactly this many floats and must never use sizeof for it.
constexpr size_t OBS_SIZE_V23 = 84 * 26 + 110 * card_slots::V23_FEATURES + 100;
constexpr size_t V23_BOARD_FEATURES = 26;

// Where the decision context sits inside v2.2's global block. Named because an off-by-one here is
// invisible: every one of these is a legitimate 0.0 most of the time.
// Engine feature flags. A run records which of these it trained under, and anything missing from
// a record is false -- so an old checkpoint keeps the behaviour it learned without anyone having
// to remember what that was. Width is not a version number: two layouts of the same width can
// differ in content, and that difference is invisible to every check we have.
namespace obs_flags {
    constexpr uint32_t NONE          = 0u;
    //: Retired, and kept only so the bit is not reused with a different meaning while
    //: checkpoints recording it by name still exist. It made a card being decided about visible
    //: to the decider, which Grain Sales needed because it showed a card without moving it. The
    //: card now goes to PEEKED_TEMP and reaches the observation through the ordinary location
    //: chain, so there is nothing left for the flag to do.
    constexpr uint32_t STAGED_CARDS  = 1u << 0;
}

// Optional observation features (the "view spec", owner 2026-10-01). The v2.3 layout above is the
// base and is always emitted unchanged; each feature set here appends a fixed-width block after
// it, in bit order. A model is trained with one feature set, its run records it, and every caller
// names the set it wants -- there is no default, because a defaulted layout argument was once the
// mechanism behind five separate misreads (a wrong vector returns a number, not an error). Because
// the blocks are appended, the base prefix of any feature set is bit-identical to the base layout,
// and a model of one feature set can never be handed another's floats without a width mismatch
// unless two sets have equal width -- so models record their set by name, not just by width.
// Bit 0 is obs_flags::STAGED_CARDS, retired, and is never reused.
namespace obs_features {
    constexpr uint32_t NONE        = 0u;
    // The Ops at play: at SELECT_PLAY_MODE the Ops the decider will be granted for the card
    // (Operations::grant_ops_for_card, every modifier applied), / 5, else 0; then the per-card Ops
    // modifier now in force for me and for the opponent (Containment / Brezhnev +1, Red Scare /
    // Purge -1, summed). The base layout shows the raw effect bits but never the Ops a card is
    // worth at the moment its use is chosen.
    constexpr uint32_t OPS_BUDGET  = 1u << 1;
    // Space Race box 4 made visible, at no width (owner, 2026-10-20): while the side holding Man in
    // Space alone chooses its headline, the opponent's -- chosen first and revealed to it
    // (SpaceRace::revealed_headline) -- shows in that card's row as a known opposing card committed to
    // resolve (KNOWN_OPPONENT_HAND, ACTIVE_NEXT), as the second headline shows while the first
    // resolves. The base layout leaves it hidden in the opponent's hand. It changes base slots, so
    // only a model trained with the bit reads them so; the base layout of every other model is
    // unchanged.
    constexpr uint32_t HEADLINE_REVEAL = 1u << 2;
    // A rule bit (no width, owner 2026-11-06): an opponent's card offers its Event only where it can
    // fire (ENG-9). Clear, the pre-ENG-9 rule, where an unmet prerequisite fizzled into Ops.
    constexpr uint32_t OPP_EVENT_GATED = 1u << 3;
    // Rule bits of no width (owner 2026-11-07, P43): each placement run -- the setup's, an Ops
    // influence play, the verified event runs (ts/canonical.hpp) -- is placed in non-decreasing rank
    // of the seat's order, most important first or last, so every board has one action sequence.
    // They order a model's clicks, never the boards a run can reach. At most one of the two.
    constexpr uint32_t CANONICAL_FIRST = 1u << 4;
    constexpr uint32_t CANONICAL_LAST  = 1u << 5;
    // P43 V3 (owner, 2026-11-07): the run's order is the deciding network's own priority -- its logits
    // over countries at the run's first decision, highest first -- given by the harness
    // (GameState::canon_prio, canonical::set_run_priority) and fixed for the run.
    constexpr uint32_t CANONICAL_LEARNED = 1u << 6;
    constexpr uint32_t CANONICAL = CANONICAL_FIRST | CANONICAL_LAST | CANONICAL_LEARNED;
    // No width (owner, 2026-11-07, with P43): during the perspective's own influence placement or removal
    // decision -- the setup, an Ops influence play, an event's placement or removal run -- the board's
    // "I can place here" slot (19) shows exactly the countries its legal mask allows (a canonical run's
    // floor, cost and budget applied) instead of bare eligibility. Without it a network under a canonical
    // order cannot see which countries its run has left behind. It edits a base slot, so only a model
    // trained with the bit reads it so.
    constexpr uint32_t PLACEMENT_LEGAL = 1u << 7;
    // No width (owner, 2026-11-08): slot 19 keeps its meaning (access), and during the perspective's own placement
    // decision in a canonical run the countries its order blocks now read 0.5 instead of 1 (0 no access, 1 access,
    // 0.5 access but blocked by the order). PLACEMENT_LEGAL's mask-in-the-slot changed the slot at 71% of placement
    // decisions and made V1 worse; this changes it only where the order blocks.
    constexpr uint32_t PLACEMENT_ORDER = 1u << 8;
    // A rule bit (no width, owner 2026-11-11): a seat's own or neutral card offers its Event only where
    // it would do something (CardHandlers::event_has_effect), and the Events that are nothing but an
    // unmet "If ..." -- One Small Step not behind in space, Wargames off DEFCON 2, with Our Man in
    // Tehran and Kitchen Debates -- count as not occurring, so a starred one played that way (a
    // headline) is discarded, not removed. Clear, they are offered and removed as before.
    constexpr uint32_t OWN_EVENT_GATED = 1u << 9;
    // Retired (owner 2026-12-14, "Delete shortcuts"), and kept only so the bit is never reused with another
    // meaning: from 2026-11-11 a rule bit a person played, under which Blockade and Latin American Debt
    // Crisis asked the US even with no card of 3+ Ops and Missile Envy asked its giver even with one
    // candidate. Every seat is now asked so (engine/AGENTS.md section 22). Still accepted by
    // seat_obs_features, as a no-op outside RULES, so a record of a build that seated it replays; read by nothing.
    constexpr uint32_t ALWAYS_ASK_DISCARD = 1u << 10;
    // No width (owner, 2026-11-26): board slots 24 and 25 -- the influence each side lacks to control the
    // country, / 5 -- are written without their cap of 2.0 (10 points), so "overcontrolled by a lot" keeps
    // growing with the margin instead of freezing at 10. Under the cap the margin stopped moving the slot
    // while the raw influence slot (0, / 10) kept rising, and every network's placement probability climbed
    // back to ~1 at 40-80 influence (runaway stacking). Still >= 0, as before; clear, bit-identical to the
    // capped base. It edits base slots, so only a model trained (or branched) with the bit reads them so.
    constexpr uint32_t UNCAPPED_DEFICIT = 1u << 11;
    // No width (owner, 2026-11-26): three decision-context slots say what the state says. TIMING_OPS_FIRST (global 87)
    // reads 1 only while Ops are being spent ops-first on an opponent's card whose Event is still owed (the engine's
    // own test, fire_owed_event); the base reads the field's default 0 as "ops first" on every fresh frame -- every
    // card selection and play-mode choice. OP_MODE (80-82) is the one-hot of the op mode only once it is chosen, in a
    // frame spending a card's or an event's Ops; the base shows INFLUENCE before any choice, at SELECT_PLAY_MODE and
    // SELECT_OP_MODE, and in an Event's own placements. ALLOW_EARLY_STOP (86) is whether CONFIRM_DONE is offered
    // (the flat mask); the base keeps a compatibility 1 in every influence Ops play.
    constexpr uint32_t HONEST_CONTEXT = 1u << 12;
    // No width (owner, 2026-11-26): the persistent-effect bits (globals 12-56) in the observer's frame. Each pair of
    // mirrored side-specific effects (RELATIVE_EFFECT_PAIRS: the US's bit, the USSR's) reads mine in the US's slot and
    // the opponent's in the USSR's, so a USSR observer's pair is swapped; and the two space-attempt slots (bits 43/44,
    // the US's attempts in the base, which a USSR observer sees and the USSR's own 45/46 never) are the observer's own
    // first and second attempt this turn. A US observer's view is unchanged.
    constexpr uint32_t RELATIVE_EFFECTS = 1u << 13;
    // A block of 176 floats (owner, 2026-11-29, P59): the opponent's last completed card play (GameState::last_play,
    // a record of the opponent's seat), from the perspective D with opponent O. 84: the change of O's Influence in each
    // country during that play, / 4, signed, uncapped; 84: the change of D's Influence during it, the same way; 5: how
    // the card was used, one-hot (Event only, Ops for Influence, coup, realignment, Space Race; an opponent's card played
    // for Ops counts as its Ops); the card's printed Ops / 4; whose Event it carries, from D's side (+1 mine, -1 the
    // opponent's, 0 neutral); 1 if the play was made this turn, else 0. All zero before O's first play. A play still
    // in progress is not shown: the record holds the one before until it completes.
    constexpr uint32_t LAST_PLAY = 1u << 14;
    constexpr size_t LAST_PLAY_WIDTH = 176;
    constexpr size_t LAST_PLAY_OPP_DELTA = 0;     // 84
    constexpr size_t LAST_PLAY_MY_DELTA = 84;     // 84
    constexpr size_t LAST_PLAY_USE = 168;         // 5: EVENT, INFLUENCE, COUP, REALIGN, SPACE (PlayUse 1..5)
    constexpr size_t LAST_PLAY_OPS = 173;
    constexpr size_t LAST_PLAY_WHOSE_EVENT = 174;
    constexpr size_t LAST_PLAY_THIS_TURN = 175;
    constexpr float LAST_PLAY_DELTA_SCALE = 4.0f;
    constexpr float LAST_PLAY_OPS_SCALE = 4.0f;
    // No width (owner, 2026-11-30, P60 form A): the KNOWN_OPPONENT_HAND card slot (2) reads "a hand card whose holder
    // is public" on both sides, so a side is shown which of its own cards the opponent knows. Set, slot 2 is also
    // written on the perspective's own cards whose holder is public: a hand card at HAND_<me>_KNOWN, the China card
    // when it holds it, its headline once both are revealed (HEADLINE_COMMITTED), and its headline chosen and revealed
    // to an opponent holding Man in Earth Orbit (SpaceRace::revealed_headline). Such a row carries MY_HAND and
    // KNOWN_OPPONENT_HAND together; mine and hidden stays MY_HAND alone, the opponent's and known slot 2 alone. Written
    // after the base's headline override, so a known card committed face down keeps its mark. Clear, the base bit for
    // bit. It edits base slots, so only a model trained with the bit reads them so.
    constexpr uint32_t OWN_KNOWN = 1u << 15;
    // No width (owner, 2026-12-09): board slot 7 ("a coup here loses the game") is 1 exactly where a coup the
    // perspective may make would end the game in its loss, as the coup plays it (Operations::coup_loses_game): under
    // a Cuban Missile Crisis it cannot pay off, every such coup; otherwise one that lowers DEFCON at DEFCON <= 2
    // (Operations::coup_lowers_defcon: a battleground, unless Nuclear Subs spares a US coup). The coups it may make
    // are, at its own choice of a coup target, the targets that choice offers (ActionMask::coup_choice_targets: an
    // Event's coup -- Che, Ortega -- or a region-locked free coup offers fewer than can_coup), and at any other
    // decision can_coup. Clear, the slot every network before 2026-12-07 was trained on: 1 for every battleground the
    // perspective can coup at DEFCON <= 2, Nuclear Subs, the crisis and the decision's targets ignored (commit a3ca5c9
    // changed the base in place for Nuclear Subs; the owner moved the correction into this bit). It edits a base
    // slot, so only a model trained (or branched) with the bit reads it so.
    constexpr uint32_t COUP_LOSS_SLOT = 1u << 16;
    constexpr size_t BOARD_COUP_LOSES = 7;
    // A block (owner, 2026-12-14, P65 "Level 1"; its layout is a proposal for the owner): the turn record
    // (GameState::turn_record) from the perspective D, one row of TURN_RECORD_FIELDS floats per entry, 192 rows,
    // then 2 floats. Per entry: present (1); who (+1 D, -1 the opponent, 0 nobody: a die or an Event's random draw);
    // the decision type, primary, secondary, flags and card as their raw integers (the identities an encoder embeds,
    // not scaled); the country (raw 0..83, -1 none); D's influence there before, the opponent's before, D's after,
    // the opponent's after (each / 10, as the base's raw influence slot); DEFCON after / 5; VP after from D's side
    // / 20. Rows past the count are 0. The 2 floats: the count / 192 and the overflow flag. Clear, nothing is
    // appended: a seat without the bit reads exactly the floats it read before.
    constexpr uint32_t TURN_RECORD = 1u << 17;
    constexpr size_t TURN_RECORD_ROWS = 192;
    constexpr size_t TURN_RECORD_FIELDS = 14;
    constexpr size_t TURN_RECORD_WIDTH = TURN_RECORD_ROWS * TURN_RECORD_FIELDS + 2;
    constexpr float TURN_RECORD_INFLUENCE_SCALE = 10.0f;
    // No width, an OFF switch (owner, 2026-12-15: "we should actually do fix regardless, as current model essentially
    // cheats"): HONEST_CONTEXT's global 86 (ctx_slots::ALLOW_EARLY_STOP, the flat mask's CONFIRM_DONE) is the
    // decider's alone. In every view other than the decider's (ctx().decision_player) the engine writes 0 there, since
    // whether the mover may stop or pass can turn on its hidden hand (an action-round pass legal only with no playable
    // card, UN Intervention's card choice). The decider's own view is unchanged, and so is every view of a node nobody
    // decides (0 there) and every view without HONEST_CONTEXT (the base's slot is the frame's own flag, public and the
    // same in both views). Set, the slot is the decider's value in every view, as every engine before 2026-12-15 wrote
    // it ("the old leaky view"): kept only to reproduce that view for comparisons and old records; no run names it by
    // default.
    constexpr uint32_t LEAKY_STOP = 1u << 18;
    constexpr std::array<std::pair<uint8_t, uint8_t>, 5> RELATIVE_EFFECT_PAIRS{{
        {6, 18},    // CONTAINMENT_ACTIVE / BREZHNEV_DOCTRINE_ACTIVE: +1 Ops this turn
        {7, 8},     // PURGE_US_ACTIVE / PURGE_USSR_ACTIVE (Red Scare/Purge): -1 Ops this turn
        {11, 12},   // CMC_ACTIVE_US / CMC_ACTIVE_USSR: Cuban Missile Crisis played by
        {14, 15},   // QUAGMIRE_ACTIVE / BEAR_TRAP_ACTIVE: trapped
        {22, 23},   // DEATH_SQUADS_US / DEATH_SQUADS_USSR: +1 own, -1 opponent's CA/SA coups
    }};
    constexpr uint8_t RELATIVE_ATTEMPT_1 = 43;   // the effect bits whose slots read the observer's own attempts
    constexpr uint8_t RELATIVE_ATTEMPT_2 = 44;
    constexpr size_t GLOBAL_EFFECT_BITS = 12;    // globals[12 + bit] for bits 0..44
    constexpr size_t BOARD_MY_DEFICIT = 24;
    constexpr size_t BOARD_OPP_DEFICIT = 25;
    constexpr float BOARD_DEFICIT_CAP = 2.0f;
    constexpr float BOARD_BLOCKED_BY_ORDER = 0.5f;
    constexpr size_t BOARD_MY_PLACEABLE = 19;
    // The bits that change the rules a seat plays (GameState::seat_rules), not its observation.
    constexpr uint32_t RULES       = OPP_EVENT_GATED | CANONICAL | OWN_EVENT_GATED;
    // The rule bits a person plays (the page's current rules): game rules, not a model's action order.
    constexpr uint32_t PERSON_RULES = OPP_EVENT_GATED | OWN_EVENT_GATED;
    constexpr uint32_t ALL         = OPS_BUDGET | HEADLINE_REVEAL | OPP_EVENT_GATED | CANONICAL | PLACEMENT_LEGAL |
                                     PLACEMENT_ORDER | OWN_EVENT_GATED | ALWAYS_ASK_DISCARD | UNCAPPED_DEFICIT |
                                     HONEST_CONTEXT | RELATIVE_EFFECTS | LAST_PLAY | OWN_KNOWN | COUP_LOSS_SLOT |
                                     TURN_RECORD | LEAKY_STOP;

    constexpr size_t OPS_BUDGET_WIDTH = 3;

    constexpr size_t extra_width(uint32_t features) noexcept {
        return ((features & OPS_BUDGET) ? OPS_BUDGET_WIDTH : 0) + ((features & LAST_PLAY) ? LAST_PLAY_WIDTH : 0) +
               ((features & TURN_RECORD) ? TURN_RECORD_WIDTH : 0);
    }
}

constexpr size_t seat_index(Player p) noexcept { return p == Player::USSR ? 1 : 0; }

// Seat a model of feature set `features` at `p`: it plays the rule bits the set names.
inline void seat_obs_features(GameState& state, Player p, uint32_t features) noexcept {
    state.seat_rules[seat_index(p)] = obs_features::RULES & features;
}

// Both seats: a search's tree, whose network models both sides.
inline void seat_both(GameState& state, uint32_t features) noexcept {
    seat_obs_features(state, Player::US, features);
    seat_obs_features(state, Player::USSR, features);
}

inline bool seat_plays_rule(const GameState& state, Player p, uint32_t rule) noexcept {
    return (state.seat_rules[seat_index(p)] & rule) != 0;
}

// A rule that guards what one side may learn of the other's hand is the game's once either seat plays it.
inline bool either_seat_plays_rule(const GameState& state, uint32_t rule) noexcept {
    return ((state.seat_rules[0] | state.seat_rules[1]) & rule) != 0;
}

namespace ctx_slots {
    // 72, not 76: legacy reserved 76 globals and only ever wrote 0..71, so v2.2 reclaims
    // the four it left blank rather than carrying them forward as padding.
    constexpr size_t BASE                 = 72;
    // 8 one-hot: NONE..ROLL_DIE, indexed by the DecisionType value itself. Two of the eight are
    // permanently zero and stay reserved rather than being reclaimed:
    //
    //   [0] NONE                 -- never a decision a player is asked for
    //   [3] CHOOSE_TIMING_BRANCH -- the node P17 retired; on an opponent card EVENT is now the
    //                               event-first branch and any OPS_* the ops-first one
    //
    // Measured over 68,699 positions of random play, both never leave 0 while the other six all
    // vary. Reclaiming them would save two floats in 3,824 -- inputs that are constant, so a
    // network already ignores them -- at the price of replacing `DECISION_TYPE + dt` with a remap
    // table. That indirection is precisely the shape of mistake P17 was cleaning up: a layout
    // mapping that can be wrong without failing. The slot count is not the cost here; the
    // mapping being trivially checkable is the value.
    //
    // Pinned by tests/engine_logic/test_observation_dead_slots.py, so a change that makes either
    // fire is caught rather than quietly filling a slot documented as empty.
    constexpr size_t DECISION_TYPE        = BASE +  0;
    constexpr size_t OP_MODE              = BASE +  8; // 3 one-hot: INFLUENCE, COUP, REALIGN
    constexpr size_t REMAINING_STEPS      = BASE + 11;
    constexpr size_t PENDING_OPS_VALUE    = BASE + 12;
    constexpr size_t MAX_PER_COUNTRY      = BASE + 13;
    constexpr size_t ALLOW_EARLY_STOP     = BASE + 14;
    constexpr size_t TIMING_OPS_FIRST     = BASE + 15;
    constexpr size_t TIMING_EVENT_FIRST   = BASE + 16;
    constexpr size_t EVENT_GRANTED_OPS    = BASE + 17;
    constexpr size_t SUPPRESS_OP_EVENT    = BASE + 18;
    // v2.2's TEMP_CARD_COUNT was here. It counted an array of staged card ids that no longer
    // exists -- every event that kept one now derives the same set from where the cards are --
    // so the slot is gone rather than left writing zero, and everything after it shifts down.
    // Headline: which stage, and whose card resolves when. Space box 4 makes the order a
    // mechanic, and none of headline_stage / headline_first_owner was read before.
    constexpr size_t HEADLINE_STAGE       = BASE + 19;
    constexpr size_t HEADLINE_FIRST_MINE  = BASE + 20;
    constexpr size_t HEADLINE_SECOND_MINE = BASE + 21;
    // Chernobyl's forbidden region as a one-hot, all zero when it is not in play. The three raw
    // bits at 40..42 encode the same index in binary and stay in the effect dump; this is the
    // form the network can separate.
    constexpr size_t CHERNOBYL_REGION     = BASE + 22; // 6 wide
    constexpr size_t COUNT                = 28;
}
// Add or remove a feature without meaning to and the width changes silently, every checkpoint
// misreads its input, and the build stays green. These two are what stops that.
static_assert(OBS_SIZE_V23 == 3824,
              "v2.3 is a checkpoint contract: 84*26 board + 110*14 card + 100 global");
static_assert(sizeof(ObservationBufferV23) >= OBS_SIZE_V23 * sizeof(float),
              "the buffer must hold every float a reader will copy out of it");

// Missile Envy moves itself into the opponent's hand, who must play it on their next
// action round. The generic post-play cleanup would discard it straight back out of that
// hand, stranding forced_card_id on a card nobody holds -- and the action mask, which only
// forces a card that is actually in hand, then drops the forced play without a trace.
// The card is handed over even when the opponent held nothing eligible to give (owner, 2026-12-02).
// Any hand, the player's own included: while the giver's choice of a tied card is pending the
// card is still in the player's hand, and the choice moves it. Out of every hand it discards
// normally.
inline bool keeps_own_card_location(const GameState& state, uint8_t card) noexcept {
    if (card != card_ids::MISSILE_ENVY) return false;
    return is_in_any_hand(state.card_locations[card]);
}

// Everything `p` is holding becomes public to the opponent.
//
// Only the cards held *now*. Knowledge does not attach to the player, it attaches to the cards:
// what the opponent has seen, they have seen, and anything drawn afterwards is hidden again --
// which falls out of this touching locations rather than setting a flag. Cards leaving the hand
// clear themselves, since the new location overwrites the old one.
inline void reveal_hand(GameState& state, Player p) noexcept {
    if (p == Player::NONE) return;
    for (uint8_t i = 1; i <= 110; ++i) {
        if (in_hand_of(state.card_locations[i], p)) {
            state.card_locations[i] = revealed(state.card_locations[i]);
        }
    }
}

// Where a card `p` draws from the deck lands. Hidden, except while Aldrich Ames Remix is in force
// for the US: "The US reveals their hand of cards, face-up, for the remainder of the turn" -- a
// standing reveal, not a one-off, so a card the US draws that turn (Ask Not's replacements) enters
// face up. ALDRICH_AMES_ACTIVE is in TURN_CLEANUP_MASK and cleared in finish_end_turn before
// start_turn deals, so the next turn's deal is hidden again. Every draw goes through here, so the
// rule has one home.
inline CardLocation drawn_hand_location(const GameState& state, Player p) noexcept {
    return hand_of(p, p == Player::US && state.has_flag(effect_bits::ALDRICH_AMES_ACTIVE));
}

// Both hands become public. Used where the deduction is symmetric -- see the draw deck running
// out in StateMachine::deal_cards_to_hands.
inline void reveal_both_hands(GameState& state) noexcept {
    reveal_hand(state, Player::US);
    reveal_hand(state, Player::USSR);
}

// Cuban Missile Crisis can be paid off at any time. Modelled as the head of the payer's own
// action round, and as part of a coup they make -- the two moments a player is doing something
// anyway -- rather than as a standing option on every decision in the game.
// Whether a Cuban Missile Crisis is in force against p: the opponent played it, so p's coups must pay it off.
inline bool cuban_missile_crisis_against(const GameState& state, Player p) noexcept {
    if (p == Player::US) return state.has_flag(effect_bits::CMC_ACTIVE_USSR);
    if (p == Player::USSR) return state.has_flag(effect_bits::CMC_ACTIVE_US);
    return false;
}

inline bool can_pay_off_cuban_missile_crisis(const GameState& state, Player p) noexcept {
    if (!cuban_missile_crisis_against(state, p)) return false;
    if (p == Player::US) {
        return state.countries[countries::WEST_GERMANY].us_influence >= 2 ||
               state.countries[countries::TURKEY].us_influence >= 2;
    }
    return state.countries[countries::CUBA].ussr_influence >= 2;
}

} // namespace ts
