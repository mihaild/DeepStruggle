#include "rollout_batch.hpp"

#ifndef __EMSCRIPTEN__
#include "gomp_parallel.hpp"   // the native build's loops share torch's OpenMP pool; the browser's are serial
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

#include "keyed_chance.hpp"
#include "ts/action_mask.hpp"
#include "ts/engine.hpp"
#include "ts/observation.hpp"
#include "ts/prng.hpp"
#include "ts/space_race.hpp"

namespace ts::rollout {

namespace {

constexpr size_t A = FLAT_ACTION_SPACE_SIZE;
// The z rule's fewest valued worlds behind a switch away from candidate 0 (audit S-6).
constexpr size_t kMinZWorlds = 4;

// Resolve the die rolls a position is sitting on, nothing else (bindings.settle's CHANCE depth). Under keyed
// chance the stream is keyed before each roll, as the playout's own advance keys it (audit S-7, 2026-11-22: the
// probe used to roll the decision step's keyed stream on, so it could see another die than the playout would).
void drain_chance(GameState& s, bool keyed = false, uint64_t world_key = 0,
                  keyed::Mode mode = keyed::Mode::kKeyed) noexcept {
    while (!Engine::is_terminal(s) && s.ctx().decision_player == Player::NONE &&
           s.ctx().decision_type == DecisionType::ROLL_DIE) {
        if (keyed && mode == keyed::Mode::kEvent) {
            if (!keyed::ev::step(s, world_key, [](GameState& x) noexcept {
                    return Engine::step(x, MicroAction{DecisionType::ROLL_DIE, 0, 0, 0}); }, UINT32_MAX)) return;
            continue;
        }
        if (keyed) keyed::key(s, world_key, mode);
        if (!Engine::step(s, MicroAction{DecisionType::ROLL_DIE, 0, 0, 0})) return;
    }
}

// Does `a` end the game against `who` on the spot? (ai/eval/paired_playouts.loses_now)
bool loses_now(const GameState& s, uint16_t a, Player who, bool keyed = false, uint64_t world_key = 0,
               keyed::Mode mode = keyed::Mode::kKeyed) noexcept {
    GameState probe = s;
    // keyedev keys the step by what it does, so the probe takes it as the playout will (the situation modes'
    // caller has keyed `s` already).
    const bool stepped = keyed && mode == keyed::Mode::kEvent ? keyed::step_flat(probe, world_key, mode, a)
                                                              : Engine::step_flat(probe, a);
    if (!stepped) return false;
    drain_chance(probe, keyed, world_key, mode);
    if (!Engine::is_terminal(probe)) return false;
    const float u = Engine::get_terminal_utility(probe);
    return who == Player::US ? (u < 0.0f) : (u > 0.0f);
}

// Where a move can lose the game at once. Audit S-7 (2026-11-22): a coup also loses at any DEFCON when the Cuban
// Missile Crisis stands against its side, and Che's and Ortega's coups are made at the event's own target choice,
// where op_mode is not COUP -- both used to pass unguarded.
bool guarded_decision(const GameState& s) noexcept {
    const Player who = acting_player(s);
    const bool cmc = (who == Player::USSR && s.has_flag(effect_bits::CMC_ACTIVE_US)) ||
                     (who == Player::US && s.has_flag(effect_bits::CMC_ACTIVE_USSR));
    if (s.defcon > 2 && !cmc) return false;
    const auto& ctx = s.ctx();
    if (ctx.resolving_card == card_ids::CHE || ctx.resolving_card == card_ids::ORTEGA_ELECTED_IN_NICARAGUA) return true;
    switch (ctx.decision_type) {
        case DecisionType::SELECT_PLAY_MODE:
        case DecisionType::CHOOSE_BRANCH:
            return true;
        case DecisionType::POINT_NODE:
            return ctx.op_mode == OpMode::COUP;
        default:
            return false;
    }
}

float mover_value(const GameState& s, Player mover) noexcept {
    const float u = Engine::get_terminal_utility(s);
    return mover == Player::US ? u : -u;
}

void record_key(Row& r) noexcept {
    r.turn = r.state.turn;
    r.action_round = r.state.action_round;
    r.phasing = r.state.phasing_player;
    r.phase = r.state.current_phase;
}

// `one_headline` (Config::aligned): the headline is one boundary however it resolves. Its events set
// the phasing side to their owners, so a headline whose event stops for a choice changes the phasing
// side at a decision and one that resolves at once does not -- 1 to 3 boundaries, by the cards headlined:
// at a headline choice the candidate itself decided how far its playout read (2026-10-19).
bool key_changed(const Row& r, bool one_headline) noexcept {
    const bool headline = one_headline && r.phase == Phase::HEADLINE && r.state.current_phase == Phase::HEADLINE;
    return r.turn != r.state.turn || r.action_round != r.state.action_round ||
           (!headline && r.phasing != r.state.phasing_player) || r.phase != r.state.current_phase;
}

}  // namespace

Player acting_player(const GameState& s) noexcept {
    const Player d = s.ctx().decision_player;
    return d != Player::NONE ? d : s.phasing_player;
}

namespace {
// What `me` cannot know of a world it deals: a forced next deal (a replay's, or keyed chance's deck
// order -- keyed_chance.hpp) names cards by where they were, and once the unseen cards are redealt
// those names need not be in the deck, so the world deals at random instead; and an opposing headline
// chosen but not revealed is forgotten, so the world asks it again from the hand it dealt.
void forget_unseen(GameState& s, Player me, bool keep_revealed) noexcept {
    s.forced_deal_us_count = s.forced_deal_ussr_count = 0;
    s.forced_deal_us_pos = s.forced_deal_ussr_pos = 0;
    if (keep_revealed && revealed_headline(s, me)) return;
    if (s.current_phase == Phase::HEADLINE && s.headline_stage == 0) {
        if (me == Player::USSR && s.headline_us_card) s.headline_us_card = 0;
        else if (me == Player::US && s.headline_ussr_card) s.headline_ussr_card = 0;
    }
}
}  // namespace

uint8_t revealed_headline(const GameState& s, Player me) noexcept { return SpaceRace::revealed_headline(s, me); }

void place_hand(GameState& s, Player me, const uint8_t* held) noexcept {
    const CardLocation opp_unknown =
        me == Player::US ? CardLocation::HAND_USSR_UNKNOWN : CardLocation::HAND_US_UNKNOWN;
    for (uint8_t cid = 1; cid <= 110; ++cid) {
        const CardLocation l = s.card_locations[cid];
        if (l == opp_unknown || l == CardLocation::DRAW_DECK)
            s.card_locations[cid] = held[cid - 1] ? opp_unknown : CardLocation::DRAW_DECK;
    }
}

void determinize(GameState& s, Player me, uint64_t& rng, bool keep_hand, bool keep_revealed) noexcept {
    forget_unseen(s, me, keep_revealed);
    const uint8_t revealed = keep_revealed ? revealed_headline(s, me) : 0;   // stays in the hand
    const CardLocation opp_unknown =
        me == Player::US ? CardLocation::HAND_USSR_UNKNOWN : CardLocation::HAND_US_UNKNOWN;
    uint8_t pool[110];
    size_t n = 0, n_hand = 0;
    for (uint8_t cid = 1; cid <= 110 && !keep_hand; ++cid) {
        if (s.card_locations[cid] == opp_unknown && cid != revealed) { pool[n++] = cid; ++n_hand; }
    }
    for (uint8_t cid = 1; cid <= 110; ++cid) {
        if (s.card_locations[cid] == CardLocation::DRAW_DECK) pool[n++] = cid;
    }
    if (n == 0) return;
    for (size_t i = n - 1; i > 0; --i) {                       // Fisher-Yates
        const uint32_t j = Prng::random_index(rng, static_cast<uint32_t>(i + 1));
        std::swap(pool[i], pool[j]);
    }
    for (size_t i = 0; i < n; ++i) {
        s.card_locations[pool[i]] = i < n_hand ? opp_unknown : CardLocation::DRAW_DECK;
    }
}

// Rows are independent (each its own GameState), so the per-row work in this file runs across the OpenMP
// team with gomp_parallel_for -- the pool the batch runner shares with torch (gomp_parallel.hpp). The
// rows to visit are listed serially first, so every output slot and every result is the same at any
// thread count; small batches stay serial, where the team's start-up would cost more than it saves.
namespace {
constexpr int64_t kParallelRows = 32;

template <class F>
void for_rows(int64_t n, F body) {
#ifndef __EMSCRIPTEN__
    if (n >= kParallelRows) {
        gomp_parallel_for(n, std::move(body));
        return;
    }
#endif
    for (int64_t j = 0; j < n; ++j) body(j);
}
}  // namespace

RolloutBatch::RolloutBatch(const Config& cfg, uint64_t seed) noexcept
    : cfg_(cfg), rng_(seed),
      obs_width_(OBS_SIZE_V23 + obs_features::extra_width(cfg.features)) {}

size_t RolloutBatch::live() const noexcept {
    size_t n = 0;
    for (const Row& r : rows_) n += r.done ? 0 : 1;
    return n;
}

size_t RolloutBatch::refused() const noexcept {
    size_t n = 0;
    for (const Row& r : rows_) n += r.refused ? 1 : 0;
    return n;
}

bool RolloutBatch::at_stop(const Row& r) const noexcept {
    const bool boundaries = r.crossed >= cfg_.horizon;
    const bool turn_over = r.state.turn != r.start_turn;
    bool stop = boundaries;
    switch (cfg_.stop) {
        case Stop::kTurnEnd: stop = turn_over; break;
        case Stop::kLater: stop = boundaries && turn_over; break;
        case Stop::kEarlier: stop = boundaries || turn_over; break;
        case Stop::kPredeal: stop = r.parked; break;
        case Stop::kEarlierPredeal: stop = boundaries || r.parked; break;
        case Stop::kBoundaries: break;
    }
    // kOwn: past the stop, only a position the root mover decides is a leaf -- except the park, which
    // is nobody's decision and is read from the mover's side.
    if (stop && cfg_.leaf == Leaf::kOwn && !r.parked) stop = acting_player(r.state) == movers_[r.position];
    return stop;
}

void RolloutBatch::advance(Row& r) const noexcept {
    if (cfg_.stop != Stop::kPredeal && cfg_.stop != Stop::kEarlierPredeal) {
        if (cfg_.keyed) keyed::advance(r.state, r.world_key, keyed::mode_of(cfg_.keyed2, cfg_.keyedsym, cfg_.keyedev));
        else Engine::auto_advance_step(r.state);
        return;
    }
    // One chance node at a time, so the park is seen before it drains; it stops where the full drain
    // would otherwise.
    for (size_t k = 0; k < 256; ++k) {
        if (at_turn_cleanup(r.state) && !park_or_end(r)) return;
        if (cfg_.keyed) {
            if (keyed::step_auto(r.state, r.world_key, keyed::mode_of(cfg_.keyed2, cfg_.keyedsym, cfg_.keyedev)) == 0) return;
        } else if (Engine::auto_advance_step(r.state, 1) == 0) {
            return;
        }
    }
}

bool RolloutBatch::park_or_end(Row& r) const noexcept {
    // Turn 10's park is followed by final scoring, with no deal: play on to the end (audit S-8, 2026-11-22).
    if (r.state.turn >= 10) return true;
    // Elsewhere the turn end's first checks -- the military-ops penalty, the held scoring card -- are
    // deterministic: a copy runs them, and where they end the game the row takes that exact result rather
    // than the critic's reading of the park. A copy that goes on (to Eagle/Bear Has Landed's discard, which
    // can still drop a held scoring card, or to the deal) is thrown away and the row parks.
    GameState probe = r.state;
    if (Engine::step(probe, MicroAction{DecisionType::ROLL_DIE, 0, 0, 0}) && Engine::is_terminal(probe)) {
        r.state = probe;
        return false;
    }
    r.parked = true;
    return false;
}

void RolloutBatch::settle_and_mark(Row& r) noexcept {
    advance(r);
    const Player mover = movers_[r.position];
    if (Engine::is_terminal(r.state)) {
        r.done = r.terminal = true;
        r.value = mover_value(r.state, mover);
        return;
    }
    if (key_changed(r, cfg_.aligned)) {
        ++r.crossed;
        record_key(r);
    }
    if (at_stop(r)) r.done = true;
}

size_t RolloutBatch::add(const GameState& given, const uint16_t* candidates, size_t k, size_t worlds,
                         const uint8_t* hands) {
    error_ = "";
    // The network plays both sides of every playout, so both seats play its rule bits.
    GameState base = given;
    seat_both(base, cfg_.features);
    uint8_t base_mask[A];
    ActionMask::generate_flat_mask_212(base, base_mask);
    for (size_t c = 0; c < k; ++c) {
        if (candidates[c] >= A || !base_mask[candidates[c]]) {
            error_ = "a candidate is not legal at the position";
            return 0;
        }
    }
    const uint32_t position = static_cast<uint32_t>(movers_.size());
    movers_.push_back(acting_player(base));
    worlds_used_.push_back(0);
    bases_.push_back(base);
    cands_.emplace_back(candidates, candidates + k);
    in_race_.emplace_back(k, uint8_t{1});
    raced_.push_back(0);
    position_rows_.emplace_back();
    return add_worlds(position, worlds, hands);
}

size_t RolloutBatch::add_worlds(uint32_t position, size_t worlds, const uint8_t* hands) {
    const GameState base = bases_[position];
    const std::vector<uint16_t> candidates = cands_[position];
    const std::vector<uint8_t> in = in_race_[position];
    const size_t k = candidates.size();
    const Player mover = movers_[position];
    const uint32_t first_row = static_cast<uint32_t>(rows_.size());
    // The worlds, drawn in order from the batch's stream (serial: every draw advances it), each world's legal moves,
    // the rows of the worlds every candidate is legal in, and last the candidates' own moves across the team: the
    // rows are independent, so the result is the one-at-a-time loop's. Each row's own stream (no shared dice) is
    // drawn right after its world's, as that loop drew it, so the worlds are then checked in the same serial pass;
    // otherwise all are drawn first and checked across the team.
    const bool row_streams = !cfg_.shared_dice && !cfg_.keyed;
    std::vector<GameState> drawn(worlds, base);
    std::vector<uint8_t> kept(worlds, 0);
    auto check = [&](size_t w) {
        uint8_t wm[A];
        ActionMask::generate_flat_mask_212(drawn[w], wm);
        bool all_legal = true;
        for (size_t c = 0; c < k; ++c) all_legal = all_legal && (!in[c] || wm[candidates[c]]);
        kept[w] = all_legal ? 1 : 0;
    };
    auto make_rows = [&](size_t w) {
        const GameState& world = drawn[w];
        const uint16_t world_index = static_cast<uint16_t>(worlds_used_[position]++);
        for (size_t c = 0; c < k; ++c) {
            if (!in[c]) continue;
            Row r{};
            r.state = world;
            if (row_streams) r.state.rng_state = Prng::next_u64(rng_);
            r.position = position;
            r.world = world_index;
            r.candidate = static_cast<uint16_t>(c);
            r.start_turn = base.turn;
            r.value = std::numeric_limits<float>::quiet_NaN();
            r.world_key = world.rng_state;
            rows_.push_back(r);
        }
    };
    for (size_t w = 0; w < worlds; ++w) {
        GameState& world = drawn[w];
        if (Engine::is_terminal(world)) {
        } else if (hands != nullptr) {
            forget_unseen(world, mover, cfg_.box4);
            place_hand(world, mover, hands + w * 110);
        } else {
            determinize(world, mover, rng_, cfg_.oracle, cfg_.box4);
        }
        if (!row_streams) world.rng_state = Prng::next_u64(rng_);
        if (row_streams) {
            check(w);
            if (kept[w]) make_rows(w);
        }
    }
    if (!row_streams) {
        for_rows(static_cast<int64_t>(worlds), [&](int64_t w) { check(static_cast<size_t>(w)); });
        for (size_t w = 0; w < worlds; ++w) {
            if (kept[w]) make_rows(w);
        }
    }
    const size_t added = rows_.size() - first_row;
    for_rows(static_cast<int64_t>(added), [&](int64_t i) {
        Row& r = rows_[first_row + static_cast<size_t>(i)];
        const uint16_t move = candidates[r.candidate];
        const bool ok = cfg_.keyed ? keyed::step_flat(r.state, r.world_key,
                                                      keyed::mode_of(cfg_.keyed2, cfg_.keyedsym, cfg_.keyedev), move)
                                   : Engine::step_flat(r.state, move);
        if (!ok) {
            r.refused = r.done = true;
            return;
        }
        // The move's own settling is not a boundary: a candidate that ends the action
        // round settles into the next one, and the horizon counts from there.
        advance(r);
        if (Engine::is_terminal(r.state)) {
            r.done = r.terminal = true;
            r.value = mover_value(r.state, mover);
            return;
        }
        record_key(r);
        // Aligned: every candidate counts its horizon from the end of the mover's own
        // action round. A move that ends the round inside its own settling has left it
        // already (that boundary was never counted); a move that leaves choices inside
        // the round -- Ops points, an event's choices, the opponent placing its event's
        // influence -- leaves it later in the playout, and that boundary is not counted
        // either. Counting it reads those candidates an action round earlier than the
        // others of the same decision, a different point of the turn: on the owner's
        // replay the root played the USSR's Decolonization for its event over space at
        // +0.10, which read at one point for every candidate trails space by 0.12
        // (2026-10-19). Horizon 0 keeps reading the position the move leads to. The
        // headline is one round whoever is phasing in it (key_changed).
        const bool still_in_round = cfg_.aligned && cfg_.horizon > 0 && r.turn == base.turn &&
                                    r.action_round == base.action_round &&
                                    (r.phasing == base.phasing_player || r.phase == Phase::HEADLINE) &&
                                    r.phase == base.current_phase;
        r.crossed = still_in_round ? -1 : 0;
        // A move that ends the turn has already reached the next one: under kTurnEnd
        // and kEarlier its row is a leaf at once.
        r.done = at_stop(r);
    });
    if (added) position_rows_[position].emplace_back(first_row, static_cast<uint32_t>(rows_.size()));
    return added;
}

namespace {
// One decision's values, candidate x world, NaN where a row has no value.
std::vector<float> value_table(const RolloutBatch& batch, size_t position, size_t k, size_t worlds) {
    std::vector<float> table(k * worlds, std::numeric_limits<float>::quiet_NaN());
    if (position >= batch.positions()) return table;
    for (const auto& [begin, end] : batch.position_rows(position)) {   // the decision's own rows only
        for (size_t r = begin; r < end; ++r) {
            const Row& row = batch.row(r);
            if (row.position != position || row.candidate >= k || row.world >= worlds) continue;
            if (row.terminal || row.leaf_valued) table[row.candidate * worlds + row.world] = row.value;
        }
    }
    return table;
}

// Candidate c's mean value over worlds `ok` of `table`, and its paired lead over candidate 0 with
// the lead's standard error (0 with fewer than two worlds).
void paired_lead(const std::vector<float>& table, size_t worlds, size_t c, const std::vector<size_t>& ok,
                 float& q, float& lead, float& lead_se) {
    double sum = 0.0;
    for (size_t w : ok) sum += table[c * worlds + w];
    q = static_cast<float>(sum / static_cast<double>(ok.size()));
    double dsum = 0.0;
    for (size_t w : ok) dsum += table[c * worlds + w] - table[w];
    const double mean = dsum / static_cast<double>(ok.size());
    double var = 0.0;
    for (size_t w : ok) {
        const double x = (table[c * worlds + w] - table[w]) - mean;
        var += x * x;
    }
    lead = static_cast<float>(mean);
    lead_se = ok.size() > 1
        ? static_cast<float>(std::sqrt(var / static_cast<double>(ok.size() - 1) / static_cast<double>(ok.size())))
        : 0.0f;
}

// The worlds in which every candidate `in` marks has a value.
std::vector<size_t> valued_worlds(const std::vector<float>& table, size_t worlds, const std::vector<uint8_t>& in) {
    std::vector<size_t> ok;
    for (size_t w = 0; w < worlds; ++w) {
        bool all = true;
        for (size_t c = 0; c < in.size(); ++c) all = all && (!in[c] || !std::isnan(table[c * worlds + w]));
        if (all) ok.push_back(w);
    }
    return ok;
}
}  // namespace

size_t RolloutBatch::race(size_t position, size_t worlds, const uint8_t* hands) {
    error_ = "";
    if (position >= positions()) { error_ = "no such position in the rollout batch"; return 0; }
    if (raced_[position]) { error_ = "the position was raced already"; return 0; }
    for (const auto& [begin, end] : position_rows_[position]) {
        for (size_t i = begin; i < end; ++i) {
            const Row& r = rows_[i];
            if (r.position == position && !(r.terminal || r.leaf_valued || r.refused)) {
                error_ = "race a position once its rows are valued";
                return 0;
            }
        }
    }
    raced_[position] = 1;
    const size_t k = cands_[position].size();
    const size_t used = worlds_used_[position];
    const std::vector<float> table = value_table(*this, position, k, used);
    const std::vector<size_t> ok = valued_worlds(table, used, in_race_[position]);
    size_t left = 0;
    for (size_t c = 1; c < k; ++c) {
        float q, lead, se;
        if (!ok.empty()) {
            paired_lead(table, used, c, ok, q, lead, se);
            if (lead < 0.0f) in_race_[position][c] = 0;
        }
        left += in_race_[position][c];
    }
    if (left == 0) return 0;
    return add_worlds(static_cast<uint32_t>(position), worlds, hands);
}


void hypothesis_rows(const GameState& s, Player me, const uint8_t* held, size_t n, uint32_t features,
                     float* obs, uint8_t* masks) {
    const size_t width = OBS_SIZE_V23 + obs_features::extra_width(features);
    const Player opp = me == Player::US ? Player::USSR : Player::US;
    for_rows(static_cast<int64_t>(n), [&](int64_t j) {
        GameState w = s;
        place_hand(w, me, held + j * 110);
        extract_observation_features(w, opp, features, obs + j * width);
        ActionMask::generate_flat_mask_212(w, masks + j * A);
    });
}

void hypothesis_masks(const GameState& s, Player me, const uint8_t* held, size_t n, uint8_t* masks) {
    for_rows(static_cast<int64_t>(n), [&](int64_t j) {
        GameState w = s;
        place_hand(w, me, held + j * 110);
        ActionMask::generate_flat_mask_212(w, masks + j * A);
    });
}

size_t RolloutBatch::fill_live(float* obs, uint8_t* masks) {
    std::vector<uint32_t> unused;
    const int64_t n = static_cast<int64_t>(list_live_by_side(0, unused));
    for_rows(n, [&](int64_t j) {
        const Row& r = rows_[live_order_[j]];
        extract_observation_features(r.state, acting_player(r.state), cfg_.features, obs + j * obs_width_);
        ActionMask::generate_flat_mask_212(r.state, live_mask(static_cast<size_t>(j)));
        std::memcpy(masks + j * A, live_mask(static_cast<size_t>(j)), A);
        keep_live_mask(static_cast<size_t>(j));
    });
    return static_cast<size_t>(n);
}

namespace {
// Each run of `chunk` entries of `order` with the rows `is_us` marks first, then the others, each part in order;
// each run's US count into `us_rows`. chunk 0 leaves the order as it is.
template <class IsUs>
void partition_by_side(std::vector<uint32_t>& order, size_t chunk, std::vector<uint32_t>& us_rows, IsUs is_us) {
    us_rows.clear();
    if (chunk == 0) return;
    std::vector<uint32_t> others;
    for (size_t lo = 0; lo < order.size(); lo += chunk) {
        const size_t hi = std::min(order.size(), lo + chunk);
        others.clear();
        size_t us = lo;
        for (size_t j = lo; j < hi; ++j) {
            const uint32_t r = order[j];
            if (is_us(r)) order[us++] = r;
            else others.push_back(r);
        }
        std::copy(others.begin(), others.end(), order.begin() + static_cast<std::ptrdiff_t>(us));
        us_rows.push_back(static_cast<uint32_t>(us - lo));
    }
}
}  // namespace

size_t RolloutBatch::list_live_by_side(size_t chunk, std::vector<uint32_t>& us_rows) {
    live_order_.clear();
    for (uint32_t i = 0; i < rows_.size(); ++i) {
        if (!rows_[i].done) live_order_.push_back(i);
    }
    partition_by_side(live_order_, chunk, us_rows,
                      [&](uint32_t r) { return acting_player(rows_[r].state) == Player::US; });
    live_masks_.resize(live_order_.size() * A);
    live_mask_kept_.assign(live_order_.size(), 0);
    return live_order_.size();
}

size_t RolloutBatch::list_leaves_by_side(size_t chunk, std::vector<uint32_t>& us_rows) {
    leaf_order_.clear();
    for (uint32_t i = 0; i < rows_.size(); ++i) {
        const Row& r = rows_[i];
        if (r.done && !r.terminal && !r.refused && !r.leaf_valued) leaf_order_.push_back(i);
    }
    partition_by_side(leaf_order_, chunk, us_rows, [&](uint32_t r) { return leaf_side(rows_[r]) == Player::US; });
    return leaf_order_.size();
}

uint16_t RolloutBatch::guarded_choice(const GameState& s, const float* logits, const uint8_t* mask,
                                      uint16_t argmax, uint64_t world_key) const noexcept {
    if (!cfg_.guard || !guarded_decision(s)) return argmax;
    const Player who = acting_player(s);
    // The top four legal moves by logit, best first.
    uint16_t top[4];
    size_t n = 0;
    for (size_t pass = 0; pass < 4; ++pass) {
        int best = -1;
        for (size_t a = 0; a < A; ++a) {
            if (!mask[a]) continue;
            bool taken = false;
            for (size_t t = 0; t < n; ++t) taken = taken || top[t] == a;
            if (taken) continue;
            if (best < 0 || logits[a] > logits[best]) best = static_cast<int>(a);
        }
        if (best < 0) break;
        top[n++] = static_cast<uint16_t>(best);
    }
    for (size_t t = 0; t < n; ++t) {
        if (!loses_now(s, top[t], who, cfg_.keyed, world_key, keyed::mode_of(cfg_.keyed2, cfg_.keyedsym, cfg_.keyedev))) return top[t];
    }
    return argmax;
}

void RolloutBatch::step(const float* logits) {
    step_range(logits, 0, live_order_.size());
    finish_step();
}

void RolloutBatch::fill_listed(float* obs, uint8_t* masks, size_t lo, size_t hi) {
    hi = std::min(hi, live_order_.size());
    if (lo >= hi) return;
    for_rows(static_cast<int64_t>(hi - lo), [&](int64_t i) {
        const size_t j = lo + static_cast<size_t>(i);
        const Row& r = rows_[live_order_[j]];
        extract_observation_features(r.state, acting_player(r.state), cfg_.features, obs + i * obs_width_);
        ActionMask::generate_flat_mask_212(r.state, live_mask(j));
        std::memcpy(masks + i * A, live_mask(j), A);
        keep_live_mask(j);
    });
}

void RolloutBatch::finish_step() noexcept {
    live_order_.clear();
    live_mask_kept_.clear();
}

void RolloutBatch::step_range(const float* logits, size_t lo, size_t hi) {
    hi = std::min(hi, live_order_.size());
    if (lo >= hi) return;
    for_rows(static_cast<int64_t>(hi - lo), [&](int64_t i) {
        const size_t j = lo + static_cast<size_t>(i);
        Row& r = rows_[live_order_[j]];
        if (r.done) return;
        uint8_t own[A];
        const float* lg = logits + i * A;
        const uint8_t* mask = own;
        if (live_mask_kept_[j]) mask = live_mask(j);   // the fill's: the same state's mask
        else ActionMask::generate_flat_mask_212(r.state, own);
        int best = -1;
        for (size_t a = 0; a < A; ++a) {
            if (mask[a] && (best < 0 || lg[a] > lg[best])) best = static_cast<int>(a);
        }
        if (best < 0) { r.refused = r.done = true; return; }
        const keyed::Mode mode = keyed::mode_of(cfg_.keyed2, cfg_.keyedsym, cfg_.keyedev);
        // the guard's probes see the same draws (keyedev's probes key their own steps as the playout does)
        if (cfg_.keyed && mode != keyed::Mode::kEvent) keyed::key(r.state, r.world_key, mode);
        const uint16_t a = guarded_choice(r.state, lg, mask, static_cast<uint16_t>(best), r.world_key);
        const bool ok = cfg_.keyed && mode == keyed::Mode::kEvent ? keyed::step_flat(r.state, r.world_key, mode, a)
                                                                  : Engine::step_flat(r.state, a);
        if (!ok) { r.refused = r.done = true; return; }
        settle_and_mark(r);
    });
}

size_t RolloutBatch::fill_leaves(float* obs, uint8_t* masks) {
    leaf_order_.clear();
    for (uint32_t i = 0; i < rows_.size(); ++i) {
        const Row& r = rows_[i];
        if (r.done && !r.terminal && !r.refused && !r.leaf_valued) leaf_order_.push_back(i);
    }
    const int64_t n = static_cast<int64_t>(leaf_order_.size());
    for_rows(n, [&](int64_t j) {
        const Row& r = rows_[leaf_order_[j]];
        const Player side = leaf_side(r);
        extract_observation_features(r.state, side, cfg_.features, obs + j * obs_width_);
        ActionMask::generate_flat_mask_212(r.state, masks + j * A);
    });
    return static_cast<size_t>(n);
}

void RolloutBatch::set_leaf_values(const float* values) {
    for (size_t j = 0; j < leaf_order_.size(); ++j) {
        Row& r = rows_[leaf_order_[j]];
        // A kDecider leaf was read from its decider's side: the opponent's value is negated into the
        // root mover's frame, which every row's value is in.
        const bool flip = cfg_.leaf == Leaf::kDecider && !r.parked && acting_player(r.state) != movers_[r.position];
        r.value = flip ? -values[j] : values[j];
        r.leaf_valued = true;
    }
    leaf_order_.clear();
}

void RolloutBatch::leaf_stop_counts(uint64_t out[3]) const noexcept {
    std::atomic<uint64_t> leaves{0}, other{0}, parts{0};
    const bool honest = (cfg_.features & obs_features::HONEST_CONTEXT) != 0;
    for_rows(static_cast<int64_t>(rows_.size()), [&](int64_t i) {
        const Row& r = rows_[static_cast<size_t>(i)];
        if (!r.leaf_valued || r.terminal) return;
        leaves.fetch_add(1, std::memory_order_relaxed);
        if (reads_stop_slot(r.state, leaf_side(r))) return;
        other.fetch_add(1, std::memory_order_relaxed);
        if (honest && allow_early_stop_slot(r.state, true) != 0.0f) parts.fetch_add(1, std::memory_order_relaxed);
    });
    out[0] = leaves.load();
    out[1] = other.load();
    out[2] = parts.load();
}

void RolloutBatch::values(float* out) const noexcept {
    for (size_t i = 0; i < rows_.size(); ++i) {
        const Row& r = rows_[i];
        out[i] = (r.terminal || r.leaf_valued) ? r.value : std::numeric_limits<float>::quiet_NaN();
    }
}

// ---- the root's choice ---------------------------------------------------------------------------

bool parse_rule(const char* text, Rule& out) noexcept {
    if (text == nullptr) return false;
    const std::string s(text);
    auto number = [](const std::string& t, float fallback, float& v) {
        if (t.empty()) { v = fallback; return true; }
        char* end = nullptr;
        const double d = std::strtod(t.c_str(), &end);
        if (end == t.c_str() || *end != '\0' || !(d > 0.0)) return false;
        v = static_cast<float>(d);
        return true;
    };
    if (s == "argmax") { out = Rule{Rule::ARGMAX, 0.0f}; return true; }
    if (s.rfind("kl", 0) == 0) {
        float v; if (!number(s.substr(2), 0.05f, v)) return false;
        out = Rule{Rule::KL, v}; return true;
    }
    if (s.rfind("z", 0) == 0) {
        float v; if (!number(s.substr(1), 2.0f, v)) return false;
        out = Rule{Rule::Z, v}; return true;
    }
    return false;
}

size_t top_candidates(const float* logits, const uint8_t* mask, size_t k, uint16_t* out) noexcept {
    size_t n = 0;
    for (size_t pass = 0; pass < k; ++pass) {
        int best = -1;
        for (size_t a = 0; a < A; ++a) {
            if (!mask[a]) continue;
            bool taken = false;
            for (size_t t = 0; t < n; ++t) taken = taken || out[t] == a;
            if (taken) continue;
            if (best < 0 || logits[a] > logits[best]) best = static_cast<int>(a);
        }
        if (best < 0) break;
        out[n++] = static_cast<uint16_t>(best);
    }
    return n;
}

Decision decide(const RolloutBatch& batch, size_t position, const uint16_t* candidates, size_t k,
                const float* logits, const uint8_t* mask, const Rule& rule) {
    Decision d;
    d.q.assign(k, 0.0f);
    d.lead.assign(k, 0.0f);
    d.lead_se.assign(k, 0.0f);
    d.pick = k ? candidates[0] : 0;
    if (k == 0) return d;
    const size_t worlds = position < batch.positions() ? batch.worlds_used(position) : 0;
    const std::vector<float> table = value_table(batch, position, k, worlds);
    std::vector<uint8_t> in(k);
    const bool raced = batch.raced(position);
    for (size_t c = 0; c < k; ++c) in[c] = c == 0 || !raced || batch.in_race(position, c);
    // Worlds every candidate still in the race was valued in.
    const std::vector<size_t> ok = valued_worlds(table, worlds, in);
    d.worlds = ok.size();
    if (ok.empty()) return d;
    for (size_t c = 0; c < k; ++c) {
        if (in[c]) {
            paired_lead(table, worlds, c, ok, d.q[c], d.lead[c], d.lead_se[c]);
            continue;
        }
        // Out of the race: over those of the worlds it was valued in too.
        std::vector<size_t> own;
        for (size_t w : ok) if (!std::isnan(table[c * worlds + w])) own.push_back(w);
        if (!own.empty()) paired_lead(table, worlds, c, own, d.q[c], d.lead[c], d.lead_se[c]);
    }
    size_t best = 0;
    for (size_t c = 1; c < k; ++c) if (in[c] && d.q[c] > d.q[best]) best = c;
    switch (rule.kind) {
        case Rule::ARGMAX:
            d.pick = candidates[best];
            break;
        case Rule::Z: {
            // Audit S-6 (2026-11-22): a lead measured in fewer than kMinZWorlds worlds never switches -- with one
            // world the standard error is 0 and any lead passed. A zero error from several agreeing worlds still does.
            const float m = d.lead[best], se = d.lead_se[best];
            const bool clear = best != 0 && m > 0.0f && ok.size() >= kMinZWorlds && (se == 0.0f || m / se >= rule.param);
            d.pick = clear ? candidates[best] : candidates[0];
            break;
        }
        case Rule::KL: {
            // log pi over the legal moves, from the root's logits.
            float mx = -std::numeric_limits<float>::infinity();
            for (size_t a = 0; a < A; ++a) if (mask[a]) mx = std::max(mx, logits[a]);
            double z = 0.0;
            for (size_t a = 0; a < A; ++a) if (mask[a]) z += std::exp(static_cast<double>(logits[a] - mx));
            const double lz = std::log(z);
            size_t arg = 0;
            double score = -std::numeric_limits<double>::infinity();
            for (size_t c = 0; c < k; ++c) {
                if (!in[c]) continue;
                const double logp = static_cast<double>(logits[candidates[c]] - mx) - lz;
                const double s = logp + static_cast<double>(d.q[c]) / rule.param;
                if (s > score) { score = s; arg = c; }
            }
            d.pick = candidates[arg];
            break;
        }
    }
    return d;
}

}  // namespace ts::rollout
