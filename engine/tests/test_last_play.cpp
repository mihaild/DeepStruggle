// P59 (owner, 2026-11-29): each side's last completed card play (GameState::last_play) and the LAST_PLAY observation
// block that shows the decider its opponent's. A card play is one side's action round from its card choice to the
// round's end -- its Events and the other side's answers included -- or its own headline; the record is the board's
// change across it. No rule reads the record, so a game is the same with or without it (the behaviour digest pins
// that); these tests pin what the record holds and what the block shows.
#include "test_framework.hpp"
#include "ts/action_mask.hpp"
#include "ts/card_data.hpp"
#include "ts/engine.hpp"
#include "ts/map_data.hpp"
#include "ts/observation.hpp"

#include <array>
#include <functional>
#include <map>
#include <vector>

namespace {

namespace of = ts::obs_features;
using ts::Player;

using Board = std::array<ts::CountryState, 84>;

struct Lcg {
    uint64_t x;
    uint32_t next(uint32_t n) {
        x = x * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<uint32_t>((x >> 33) % n);
    }
};

std::vector<uint16_t> legal_actions(const ts::GameState& s) {
    uint8_t mask[ts::FLAT_ACTION_SPACE_SIZE];
    ts::Engine::get_flat_action_mask(s, mask, ts::ActionView::E4);
    std::vector<uint16_t> out;
    for (uint16_t i = 0; i < ts::flat_slots::BASE_SIZE; ++i)
        if (mask[i]) out.push_back(i);
    return out;
}

bool random_step(ts::GameState& s, Lcg& rng) {
    const auto legal = legal_actions(s);
    if (legal.empty()) return false;
    return ts::Engine::step_flat(s, legal[rng.next(static_cast<uint32_t>(legal.size()))], false);
}

void step_flat(ts::GameState& s, uint16_t a) {
    const auto legal = legal_actions(s);
    bool offered = false;
    for (uint16_t l : legal) offered |= (l == a);
    ASSERT_TRUE(offered);
    ASSERT_TRUE(ts::Engine::step_flat(s, a, false));
}

// The record's two halves as the board's change between `before` and `after`, in `owner`'s frame.
void expect_record(const ts::GameState& s, Player owner, const Board& before, const Board& after) {
    const ts::LastPlayRecord& r = s.last_play[ts::seat_index(owner)];
    const Player other = ts::get_opponent(owner);
    for (size_t c = 0; c < 84; ++c) {
        ASSERT_EQ(static_cast<int>(r.own_delta[c]),
                  static_cast<int>(after[c].get_influence(owner)) - static_cast<int>(before[c].get_influence(owner)));
        ASSERT_EQ(static_cast<int>(r.other_delta[c]),
                  static_cast<int>(after[c].get_influence(other)) - static_cast<int>(before[c].get_influence(other)));
    }
}

bool zero_record(const ts::LastPlayRecord& r) {
    for (size_t c = 0; c < 84; ++c)
        if (r.own_delta[c] != 0 || r.other_delta[c] != 0) return false;
    return true;
}

std::vector<float> block(const ts::GameState& s, Player p, uint32_t features = of::LAST_PLAY) {
    std::vector<float> v(ts::OBS_SIZE_V23 + of::extra_width(features));
    ts::extract_observation_features(s, p, features, v.data());
    return std::vector<float>(v.end() - of::LAST_PLAY_WIDTH, v.end());
}

// The block, written from the record by hand: the opponent's record, seen from `d`.
void expect_block(const ts::GameState& s, Player d) {
    const auto b = block(s, d);
    const Player o = ts::get_opponent(d);
    const ts::LastPlayRecord& r = s.last_play[ts::seat_index(o)];
    if (r.card == 0) {
        for (float x : b) ASSERT_EQ(x, 0.0f);
        return;
    }
    for (size_t c = 0; c < 84; ++c) {
        ASSERT_EQ(b[of::LAST_PLAY_OPP_DELTA + c], static_cast<float>(r.own_delta[c]) / 4.0f);
        ASSERT_EQ(b[of::LAST_PLAY_MY_DELTA + c], static_cast<float>(r.other_delta[c]) / 4.0f);
    }
    for (size_t k = 0; k < 5; ++k)
        ASSERT_EQ(b[of::LAST_PLAY_USE + k], static_cast<uint8_t>(r.use) == k + 1 ? 1.0f : 0.0f);
    const ts::CardInfo& c = ts::CardData::get_card(r.card);
    ASSERT_EQ(b[of::LAST_PLAY_OPS], static_cast<float>(c.ops) / 4.0f);
    ASSERT_EQ(b[of::LAST_PLAY_WHOSE_EVENT], c.side == d ? 1.0f : (c.side == o ? -1.0f : 0.0f));
    ASSERT_EQ(b[of::LAST_PLAY_THIS_TURN], r.turn == s.turn ? 1.0f : 0.0f);
}

// Drive a game with random legal actions until `stop` holds before a step.
void drive_until(ts::GameState& s, Lcg& rng, const std::function<bool(const ts::GameState&)>& stop) {
    for (int i = 0; i < 20000 && !ts::Engine::is_terminal(s); ++i) {
        if (stop(s)) return;
        ASSERT_TRUE(random_step(s, rng));
    }
    ASSERT_TRUE(stop(s));
}

// `p` holds exactly `cards`: the rest of its hand goes to the discard pile.
void give(ts::GameState& s, Player p, std::initializer_list<uint8_t> cards) {
    for (uint8_t c = 1; c <= 110; ++c)
        if (ts::in_hand_of(s.card_locations[c], p)) s.card_locations[c] = ts::CardLocation::DISCARD_PILE;
    for (uint8_t c : cards) s.card_locations[c] = ts::hand_of(p);
}

bool round_card_choice(const ts::GameState& s, Player p) {
    const auto& c = s.ctx();
    return s.current_phase == ts::Phase::ACTION_ROUND && s.phasing_player == p && c.decision_player == p &&
           c.decision_type == ts::DecisionType::SELECT_CARD && c.resolving_card == 0 && s.ctx_stack_depth == 0;
}

bool headline_choice(const ts::GameState& s) {
    return s.current_phase == ts::Phase::HEADLINE && s.headline_stage == 0 &&
           s.ctx().decision_type == ts::DecisionType::SELECT_CARD && s.ctx().resolving_card == 0;
}

uint16_t card_action(uint8_t card) { return static_cast<uint16_t>(ts::flat_slots::CARD + card - 1); }
uint16_t resolution_action(ts::Resolution r) { return static_cast<uint16_t>(ts::flat_slots::RESOLUTION + static_cast<uint16_t>(r)); }

}  // namespace

TEST(LastPlay, EveryActionRoundRecordIsTheBoardChangeAcrossIt) {
    // Random games. An action round's play is recognised from outside the hooks -- the phasing side's card choice on
    // the round's own frame opens it, a change of turn, round or phasing side closes it -- and its owner's record must
    // then be the board's change across it. Headlines: both often resolve in one step, so their two records together
    // must be the change across the headline. Every block the decider sees is its opponent's record.
    std::map<int, int> uses;
    int rounds = 0, headlines = 0, unchanged = 0;
    for (uint64_t seed = 1; seed <= 60; ++seed) {
        ts::GameState s{};
        ts::Engine::init_game(s, seed);
        Lcg rng{seed * 2654435761ULL};
        for (const auto& r : s.last_play) ASSERT_EQ(static_cast<int>(r.card), 0);
        bool round_open = false, headline_open = false;
        Player round_owner = Player::NONE;
        uint8_t round_turn = 0, round_ar = 0;
        Board round_start{}, headline_start{};
        for (int step = 0; step < 6000 && !ts::Engine::is_terminal(s); ++step) {
            if (step % 7 == 0) {
                expect_block(s, Player::US);
                expect_block(s, Player::USSR);
            }
            const auto legal = legal_actions(s);
            ASSERT_TRUE(!legal.empty());
            const uint16_t a = legal[rng.next(static_cast<uint32_t>(legal.size()))];
            const Board before = s.countries;
            if (!round_open && round_card_choice(s, s.phasing_player) && a < ts::flat_slots::CARD + 110) {
                round_open = true;
                round_owner = s.phasing_player;
                round_turn = s.turn;
                round_ar = s.action_round;
                round_start = before;
            }
            if (headline_choice(s) && (s.headline_us_card != 0 || s.headline_ussr_card != 0)) {
                headline_open = true;                  // the second choice commits both and starts resolving
                headline_start = before;
            }
            ASSERT_TRUE(ts::Engine::step_flat(s, a, false));
            if (round_open && (s.turn != round_turn || s.action_round != round_ar || s.phasing_player != round_owner ||
                               s.current_phase != ts::Phase::ACTION_ROUND)) {
                if (s.current_phase != ts::Phase::GAME_OVER) {
                    const ts::LastPlayRecord& r = s.last_play[ts::seat_index(round_owner)];
                    ASSERT_EQ(static_cast<int>(r.turn), static_cast<int>(round_turn));
                    expect_record(s, round_owner, round_start, s.countries);
                    uses[static_cast<int>(r.use)]++;
                    unchanged += zero_record(r);
                    ++rounds;
                }
                round_open = false;
            }
            if (headline_open && s.current_phase == ts::Phase::ACTION_ROUND) {
                // Both headlines are played: their records, in the board's frame, add up to the change.
                for (size_t c = 0; c < 84; ++c) {
                    const auto& us = s.last_play[ts::seat_index(Player::US)];
                    const auto& ussr = s.last_play[ts::seat_index(Player::USSR)];
                    ASSERT_EQ(static_cast<int>(us.turn), static_cast<int>(s.turn));
                    ASSERT_EQ(static_cast<int>(ussr.turn), static_cast<int>(s.turn));
                    ASSERT_EQ(us.own_delta[c] + ussr.other_delta[c],
                              static_cast<int>(s.countries[c].us_influence) - headline_start[c].us_influence);
                    ASSERT_EQ(us.other_delta[c] + ussr.own_delta[c],
                              static_cast<int>(s.countries[c].ussr_influence) - headline_start[c].ussr_influence);
                }
                ++headlines;
                headline_open = false;
            }
            if (s.current_phase == ts::Phase::GAME_OVER) headline_open = false;
        }
    }
    ASSERT_GT(rounds, 1000);
    ASSERT_GT(headlines, 100);
    for (int u = 1; u <= 5; ++u) ASSERT_GT(uses[u], 0);          // every use of a card was seen
    ASSERT_EQ(uses[static_cast<int>(ts::PlayUse::PENDING_OPS)], 0);
    ASSERT_GT(unchanged, 0);                                      // and plays that changed nothing
}

TEST(LastPlay, HeadlinesRecordEachSideItsOwnPlay) {
    // Comecon (USSR, 3 Ops) resolves before Truman Doctrine (US, 1 Op); both ask for targets, so each headline's
    // board can be read alone: the USSR's record is Comecon's four points, the US's Truman Doctrine's removal.
    ts::GameState s{};
    ts::Engine::init_game(s, 5);
    Lcg rng{77};
    drive_until(s, rng, [](const ts::GameState& g) { return headline_choice(g); });
    give(s, Player::US, {ts::card_ids::TRUMAN_DOCTRINE, ts::card_ids::DUCK_AND_COVER});
    give(s, Player::USSR, {ts::card_ids::COMECON, ts::card_ids::FIVE_YEAR_PLAN});
    const uint8_t austria = ts::MapData::get_country_by_name("Austria");
    s.countries[austria].ussr_influence = 2;                     // something for Truman Doctrine to take
    s.countries[austria].us_influence = 0;
    const Board b0 = s.countries;
    for (int k = 0; k < 2; ++k) {
        step_flat(s, card_action(s.ctx().decision_player == Player::US ? ts::card_ids::TRUMAN_DOCTRINE
                                                                       : ts::card_ids::COMECON));
    }
    ASSERT_EQ(static_cast<int>(s.open_play.owner), static_cast<int>(Player::USSR));   // Comecon is being played
    for (const auto& r : s.last_play) ASSERT_EQ(static_cast<int>(r.card), 0);          // nothing completed yet
    const uint8_t tag = s.turn;
    while (s.last_play[ts::seat_index(Player::USSR)].card == 0) ASSERT_TRUE(random_step(s, rng));
    const Board b1 = s.countries;
    const ts::LastPlayRecord& ussr = s.last_play[ts::seat_index(Player::USSR)];
    ASSERT_EQ(static_cast<int>(ussr.card), static_cast<int>(ts::card_ids::COMECON));
    ASSERT_EQ(static_cast<int>(ussr.use), static_cast<int>(ts::PlayUse::EVENT));
    ASSERT_EQ(static_cast<int>(ussr.turn), static_cast<int>(tag));
    expect_record(s, Player::USSR, b0, b1);
    int placed = 0;
    for (size_t c = 0; c < 84; ++c) placed += ussr.own_delta[c];
    ASSERT_EQ(placed, 4);
    ASSERT_EQ(static_cast<int>(s.open_play.owner), static_cast<int>(Player::US));      // Truman Doctrine's turn
    expect_block(s, Player::US);                                  // the US, deciding, sees Comecon
    while (s.current_phase == ts::Phase::HEADLINE) ASSERT_TRUE(random_step(s, rng));
    const ts::LastPlayRecord& us = s.last_play[ts::seat_index(Player::US)];
    ASSERT_EQ(static_cast<int>(us.card), static_cast<int>(ts::card_ids::TRUMAN_DOCTRINE));
    expect_record(s, Player::US, b1, s.countries);
    int removed = 0;
    for (size_t c = 0; c < 84; ++c) {
        ASSERT_EQ(static_cast<int>(us.own_delta[c]), 0);
        removed += us.other_delta[c];
    }
    ASSERT_LT(removed, 0);                                       // the USSR's Influence in one country, all of it
    expect_block(s, Player::USSR);
    const auto b = block(s, Player::USSR);
    ASSERT_EQ(b[of::LAST_PLAY_USE + 0], 1.0f);                    // Event
    ASSERT_EQ(b[of::LAST_PLAY_WHOSE_EVENT], -1.0f);               // the US's card, seen by the USSR
    ASSERT_EQ(b[of::LAST_PLAY_THIS_TURN], 1.0f);
    ASSERT_EQ(b[of::LAST_PLAY_OPS], 0.25f);
}

TEST(LastPlay, AnEventInsideAnEventIsPartOfThePlay) {
    // The US plays Five Year Plan for its Event; the USSR's one card, Truman Doctrine, is discarded at random and its US
    // Event fires inside, the US removing the USSR's Influence from Austria. The US's play is Five Year Plan, an Event,
    // and its record holds the USSR's loss the Event inside it caused.
    ts::GameState s{};
    ts::Engine::init_game(s, 9);
    Lcg rng{91};
    drive_until(s, rng, [](const ts::GameState& g) { return round_card_choice(g, Player::US); });
    give(s, Player::US, {ts::card_ids::FIVE_YEAR_PLAN, ts::card_ids::DUCK_AND_COVER});
    give(s, Player::USSR, {ts::card_ids::TRUMAN_DOCTRINE});
    const uint8_t austria = ts::MapData::get_country_by_name("Austria");
    for (uint8_t c = 0; c < 84; ++c) {
        // Austria the one uncontrolled European country holding USSR Influence
        const auto& info = ts::MapData::get_country(c);
        if ((info.in_western_europe || info.in_eastern_europe) && c != austria &&
            s.countries[c].ussr_influence < info.stability + s.countries[c].us_influence)
            s.countries[c].ussr_influence = 0;
    }
    s.countries[austria].ussr_influence = 3;
    s.countries[austria].us_influence = 0;
    const uint8_t turn = s.turn;
    const ts::LastPlayRecord before = s.last_play[ts::seat_index(Player::US)];
    const Board b0 = s.countries;
    step_flat(s, card_action(ts::card_ids::FIVE_YEAR_PLAN));
    step_flat(s, resolution_action(ts::Resolution::EVENT));
    ASSERT_EQ(static_cast<int>(s.open_play.use), static_cast<int>(ts::PlayUse::EVENT));
    while (s.phasing_player == Player::US && s.current_phase == ts::Phase::ACTION_ROUND) {
        // still the US's round: Truman Doctrine asks it where
        ASSERT_EQ(static_cast<int>(s.last_play[ts::seat_index(Player::US)].card), static_cast<int>(before.card));
        ASSERT_TRUE(random_step(s, rng));
    }
    const ts::LastPlayRecord& r = s.last_play[ts::seat_index(Player::US)];
    ASSERT_EQ(static_cast<int>(r.card), static_cast<int>(ts::card_ids::FIVE_YEAR_PLAN));
    ASSERT_EQ(static_cast<int>(r.use), static_cast<int>(ts::PlayUse::EVENT));
    ASSERT_EQ(static_cast<int>(r.turn), static_cast<int>(turn));
    expect_record(s, Player::US, b0, s.countries);
    ASSERT_EQ(static_cast<int>(r.other_delta[austria]), -3);
    ASSERT_TRUE(s.card_locations[ts::card_ids::TRUMAN_DOCTRINE] != ts::hand_of(Player::USSR));
    expect_block(s, Player::USSR);
    const auto b = block(s, Player::USSR);
    ASSERT_EQ(b[of::LAST_PLAY_MY_DELTA + austria], -0.75f);       // the USSR's own loss, in its block
    ASSERT_EQ(b[of::LAST_PLAY_WHOSE_EVENT], -1.0f);               // Five Year Plan is the US's
    ASSERT_EQ(b[of::LAST_PLAY_USE + 0], 1.0f);
}

TEST(LastPlay, AnOpponentsCardPlayedEventFirstIsItsOpsMode) {
    // The USSR plays the US's Marshall Plan event first, then spends its Ops on Influence or realignments: the play's
    // use is that Ops mode, and the record holds the US's placements (the other side, during the USSR's play).
    for (uint8_t want : {static_cast<uint8_t>(ts::OpMode::INFLUENCE), static_cast<uint8_t>(ts::OpMode::REALIGN)}) {
        ts::GameState s{};
        ts::Engine::init_game(s, 21);
        Lcg rng{5u + want};
        drive_until(s, rng, [](const ts::GameState& g) { return round_card_choice(g, Player::USSR); });
        give(s, Player::USSR, {ts::card_ids::MARSHALL_PLAN, ts::card_ids::FIVE_YEAR_PLAN});
        const Board b0 = s.countries;
        step_flat(s, card_action(ts::card_ids::MARSHALL_PLAN));
        step_flat(s, resolution_action(ts::Resolution::EVENT));
        ASSERT_EQ(static_cast<int>(s.open_play.use), static_cast<int>(ts::PlayUse::PENDING_OPS));
        while (!(s.ctx().decision_type == ts::DecisionType::SELECT_OP_MODE && s.ctx_stack_depth == 0)) {
            ASSERT_TRUE(random_step(s, rng));                     // the US's Marshall Plan placements
        }
        step_flat(s, static_cast<uint16_t>(ts::flat_slots::OP_MODE + want));
        ASSERT_EQ(static_cast<int>(s.open_play.use),
                  static_cast<int>(want == 0 ? ts::PlayUse::INFLUENCE : ts::PlayUse::REALIGN));
        while (s.phasing_player == Player::USSR && s.current_phase == ts::Phase::ACTION_ROUND)
            ASSERT_TRUE(random_step(s, rng));
        const ts::LastPlayRecord& r = s.last_play[ts::seat_index(Player::USSR)];
        ASSERT_EQ(static_cast<int>(r.card), static_cast<int>(ts::card_ids::MARSHALL_PLAN));
        ASSERT_EQ(static_cast<int>(r.use), static_cast<int>(want == 0 ? ts::PlayUse::INFLUENCE : ts::PlayUse::REALIGN));
        expect_record(s, Player::USSR, b0, s.countries);
        int us_added = 0;
        for (size_t c = 0; c < 84; ++c) us_added += r.other_delta[c] > 0 ? r.other_delta[c] : 0;
        ASSERT_GT(us_added, 0);                                   // the US's Event inside the USSR's play
        expect_block(s, Player::US);
        ASSERT_EQ(block(s, Player::US)[of::LAST_PLAY_WHOSE_EVENT], 1.0f);   // the US's own card, seen by the US
    }
}

TEST(LastPlay, APlayThatChangesNothingIsRecorded) {
    // A Space Race attempt moves no Influence: its record is the card, SPACE and no change -- and it replaces the play
    // before, whatever that changed.
    ts::GameState s{};
    ts::Engine::init_game(s, 33);
    Lcg rng{3};
    drive_until(s, rng, [](const ts::GameState& g) { return round_card_choice(g, Player::US) && g.turn >= 2; });
    give(s, Player::US, {ts::card_ids::DUCK_AND_COVER, ts::card_ids::TRUMAN_DOCTRINE});
    ASSERT_TRUE(s.last_play[ts::seat_index(Player::US)].card != 0);
    step_flat(s, card_action(ts::card_ids::DUCK_AND_COVER));
    step_flat(s, resolution_action(ts::Resolution::SPACE));
    while (s.phasing_player == Player::US && s.current_phase == ts::Phase::ACTION_ROUND) ASSERT_TRUE(random_step(s, rng));
    const ts::LastPlayRecord& r = s.last_play[ts::seat_index(Player::US)];
    ASSERT_EQ(static_cast<int>(r.card), static_cast<int>(ts::card_ids::DUCK_AND_COVER));
    ASSERT_EQ(static_cast<int>(r.use), static_cast<int>(ts::PlayUse::SPACE));
    ASSERT_TRUE(zero_record(r));
    expect_block(s, Player::USSR);
    const auto b = block(s, Player::USSR);
    ASSERT_EQ(b[of::LAST_PLAY_USE + 4], 1.0f);
    ASSERT_EQ(b[of::LAST_PLAY_OPS], 0.75f);
}

TEST(LastPlay, WithoutTheBitTheObservationIsUnchanged) {
    // The block is appended: every feature set's floats are the same with LAST_PLAY added, followed by the 176. Before
    // either side's first play (the setup, turn 1's headline choices) the block is all zero.
    for (uint64_t seed = 1; seed <= 10; ++seed) {
        ts::GameState s{};
        ts::Engine::init_game(s, seed);
        Lcg rng{seed};
        for (int step = 0; step < 1500 && !ts::Engine::is_terminal(s); ++step) {
            for (uint32_t f : {0u, of::OPS_BUDGET, of::HEADLINE_REVEAL | of::UNCAPPED_DEFICIT | of::HONEST_CONTEXT |
                                                       of::RELATIVE_EFFECTS | of::OPP_EVENT_GATED}) {
                for (Player p : {Player::US, Player::USSR}) {
                    std::vector<float> plain(ts::OBS_SIZE_V23 + of::extra_width(f));
                    std::vector<float> with(ts::OBS_SIZE_V23 + of::extra_width(f | of::LAST_PLAY));
                    ASSERT_EQ(with.size(), plain.size() + of::LAST_PLAY_WIDTH);
                    ASSERT_EQ(ts::extract_observation_features(s, p, f, plain.data()), plain.size());
                    ASSERT_EQ(ts::extract_observation_features(s, p, f | of::LAST_PLAY, with.data()), with.size());
                    for (size_t k = 0; k < plain.size(); ++k) ASSERT_EQ(with[k], plain[k]);
                    if (s.last_play[ts::seat_index(ts::get_opponent(p))].card == 0) {
                        for (size_t k = plain.size(); k < with.size(); ++k) ASSERT_EQ(with[k], 0.0f);
                    }
                }
            }
            if (step % 50 == 0) {
                // A copy is the state: the record and the play in progress travel with it.
                const ts::GameState copy = s;
                for (Player p : {Player::US, Player::USSR}) ASSERT_TRUE(block(copy, p) == block(s, p));
            }
            ASSERT_TRUE(random_step(s, rng));
        }
    }
    static_assert(sizeof(ts::GameState) <= 4096);
    std::printf("    GameState: %zu bytes, %zu under the 4 KB limit (last_play %zu, open_play %zu)\n",
                sizeof(ts::GameState), 4096 - sizeof(ts::GameState), sizeof(ts::GameState::last_play),
                sizeof(ts::GameState::open_play));
}
