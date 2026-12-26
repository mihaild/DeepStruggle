#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <atomic>
#include <cstring>
#include <stdexcept>
#include <tuple>
#include <string>
#include <nanobind/ndarray.h>
#include "ts/turn_record.hpp"
#include "ts/observation.hpp"
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/array.h>

#include "ts/types.hpp"
#include "ts/constants.hpp"
#include "ts/micro_action.hpp"
#include "ts/game_state.hpp"
#include "ts/cached_state.hpp"
#include "ts/map_data.hpp"
#include "ts/card_data.hpp"
#include "ts/card_handlers.hpp"
#include "ts/scoring.hpp"
#include "ts/space_race.hpp"
#include "ts/ops.hpp"
#include "ts/action_mask.hpp"
#include "ts/canonical.hpp"
#include "ts/state_machine.hpp"
#include "ts/last_play.hpp"
#include "ts/serialization.hpp"
#include "ts/engine.hpp"
#include "ts/invariant.hpp"
#include "state_json.hpp"
#include "selftest.hpp"
#include "batched_search.hpp"
#include "belief.hpp"
#include "rollout_batch.hpp"
#include "playout_labels.hpp"
#include "keyed_chance.hpp"
#include "ts/chance.hpp"
#include "chance_outcomes.hpp"
#include <nanobind/stl/pair.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>

#include "gomp_parallel.hpp"  // gomp_parallel_for: the one OpenMP pool, shared with torch

namespace nb = nanobind;

// Helper: Convert enum types to human-readable string names
static const char* decision_type_to_str(ts::DecisionType dt) {
    switch (dt) {
        case ts::DecisionType::NONE: return "NONE";
        case ts::DecisionType::SELECT_CARD: return "SELECT_CARD";
        case ts::DecisionType::SELECT_PLAY_MODE: return "SELECT_PLAY_MODE";
        case ts::DecisionType::CHOOSE_TIMING_BRANCH: return "CHOOSE_TIMING_BRANCH";
        case ts::DecisionType::SELECT_OP_MODE: return "SELECT_OP_MODE";
        case ts::DecisionType::POINT_NODE: return "POINT_NODE";
        case ts::DecisionType::CHOOSE_BRANCH: return "CHOOSE_BRANCH";
        case ts::DecisionType::ROLL_DIE: return "ROLL_DIE";
        default: return "UNKNOWN";
    }
}

// A refused action is a caller bug, never a game event: post-P14 `step` validates against the same
// mask the caller is expected to sample from, so a refusal can only mean the action was chosen
// against a different state. Raising is therefore the right default, and `try_step*` is kept for
// the callers that genuinely probe (the fuzzers, and the mask-vs-step differential sweeps).
[[noreturn]] static void throw_illegal_action(const ts::GameState& state, const std::string& what) {
    const auto& ctx = state.ctx();
    const char* who = (ctx.decision_player == ts::Player::US) ? "US"
                    : (ctx.decision_player == ts::Player::USSR) ? "USSR" : "NONE";
    throw std::runtime_error(
        "engine refused " + what + "; it is asking for " +
        std::string(decision_type_to_str(ctx.decision_type)) + " from " + who +
        ". Use try_step/try_step_flat if you meant to probe legality.");
}

// ---- the state as Python objects ------------------------------------------------------------
//
// The display state and the save are written once, as JSON trees, in state_json.cpp -- shared
// with the WebAssembly build the browser workbench runs, so the two cannot drift. Here the tree
// is only converted to and from Python objects.
namespace {

namespace sj = ts::state_json;

nb::object to_py(const sj::Value& v) {
    switch (v.kind()) {
        case sj::Value::Kind::Null: return nb::none();
        case sj::Value::Kind::Bool: return nb::bool_(v.as_bool());
        case sj::Value::Kind::Int: return nb::cast(v.as_int());
        case sj::Value::Kind::UInt: return nb::cast(v.as_uint());
        case sj::Value::Kind::Double: return nb::float_(v.as_double());
        case sj::Value::Kind::String: return nb::str(v.as_string().c_str(), v.as_string().size());
        case sj::Value::Kind::Array: {
            nb::list out;
            for (const auto& item : v.items()) out.append(to_py(item));
            return out;
        }
        case sj::Value::Kind::Object: {
            nb::dict out;
            for (const auto& [key, item] : v.members()) out[nb::str(key.c_str(), key.size())] = to_py(item);
            return out;
        }
    }
    return nb::none();
}

// Python -> tree. A value the tree has no kind for, or an int past 64 bits, becomes null, which
// the loader treats as a wrong-type scalar: its default, as the old nb::cast try/catch did.
sj::Value from_py(nb::handle h) {
    PyObject* o = h.ptr();
    if (o == Py_None) return sj::Value();
    if (PyBool_Check(o)) return sj::Value(o == Py_True);
    if (PyLong_Check(o)) {
        int overflow = 0;
        const long long s = PyLong_AsLongLongAndOverflow(o, &overflow);
        if (overflow == 0 && !(s == -1 && PyErr_Occurred())) return sj::Value(static_cast<int64_t>(s));
        PyErr_Clear();
        if (overflow > 0) {
            const unsigned long long u = PyLong_AsUnsignedLongLong(o);
            if (!(u == static_cast<unsigned long long>(-1) && PyErr_Occurred())) return sj::Value(static_cast<uint64_t>(u));
            PyErr_Clear();
        }
        return sj::Value();
    }
    if (PyFloat_Check(o)) return sj::Value(PyFloat_AsDouble(o));
    if (PyUnicode_Check(o)) return sj::Value(std::string(nb::cast<std::string_view>(h)));
    if (PyDict_Check(o)) {
        sj::Value out = sj::Value::object();
        for (auto [k, v] : nb::borrow<nb::dict>(h)) {
            if (!PyUnicode_Check(k.ptr())) continue;
            out.set(std::string(nb::cast<std::string_view>(k)), from_py(v));
        }
        return out;
    }
    if (PyList_Check(o) || PyTuple_Check(o)) {
        sj::Value out = sj::Value::array();
        for (nb::handle item : nb::borrow<nb::sequence>(h)) out.push(from_py(item));
        return out;
    }
    return sj::Value();
}

// Named-field save format of a position. See state_json.hpp for the scope.
nb::dict game_state_to_save_dict(const ts::GameState& state) {
    return nb::borrow<nb::dict>(to_py(sj::save(state)));
}

ts::GameState game_state_from_save_dict(const nb::dict& d) {
    ts::GameState s{};
    std::string error;
    if (!sj::load_save(from_py(d), s, &error)) throw std::invalid_argument("bad save: " + error);
    return s;
}

std::string game_state_to_save_json(const ts::GameState& state) { return sj::save(state).dump(); }

ts::GameState game_state_from_save_json(const std::string& text) {
    sj::Value v;
    std::string error;
    if (!sj::Value::parse(text, v, &error)) throw std::invalid_argument("save is not JSON: " + error);
    ts::GameState s{};
    if (!sj::load_save(v, s, &error)) throw std::invalid_argument("bad save: " + error);
    return s;
}

// The flat legal mask as an owned numpy array. One implementation behind the three spellings
// Python has for it (ts.get_flat_action_mask, Engine.get_flat_action_mask,
// ActionMask.generate_flat_mask).
// The action view a Python call names: merged_influence is P23's E4.1, macro_influence P42's; at most one.
ts::ActionView view_of(bool merged_influence, bool macro_influence) {
    if (merged_influence && macro_influence) {
        throw std::invalid_argument("merged_influence and macro_influence are separate views; pass at most one");
    }
    return merged_influence ? ts::ActionView::MERGED : macro_influence ? ts::ActionView::MACRO : ts::ActionView::E4;
}

nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>> flat_mask_array(const ts::GameState& state,
                                                             bool merged_influence, bool macro_influence) {
    size_t shape[1] = { ts::FLAT_ACTION_SPACE_SIZE };
    const ts::ActionView view = view_of(merged_influence, macro_influence);
    uint8_t* data = new uint8_t[ts::FLAT_ACTION_SPACE_SIZE];
    ts::Engine::get_flat_action_mask(state, data, view);
    nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<uint8_t*>(p); });
    return nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>>(data, 1, shape, owner);
}

// Python's decode/encode, refusing what the engine cannot represent instead of handing back a
// NONE action or a -1 that a numpy index would read as the last slot.
ts::MicroAction checked_decode(const ts::GameState& state, int64_t action_idx) {
    if (action_idx < 0 || action_idx >= static_cast<int64_t>(ts::FLAT_ACTION_SPACE_SIZE)) {
        throw nb::value_error(("flat action index out of range: " + std::to_string(action_idx)).c_str());
    }
    return ts::ActionMask::decode_flat_action_212(state, static_cast<uint16_t>(action_idx));
}

int checked_encode(const ts::GameState& state, const ts::MicroAction& action) {
    const int16_t flat = ts::ActionMask::encode_micro_action_212(state, action);
    if (flat < 0) {
        throw nb::value_error(("no flat action encodes this MicroAction (decision type " +
                               std::to_string(static_cast<int>(action.decision_type)) + ", primary " +
                               std::to_string(static_cast<int>(action.primary_id)) + ")").c_str());
    }
    return flat;
}

// A runner buffer that numpy views share (audit S-10): a view owns a reference to the storage it was
// made of, so a buffer the runner reallocates -- set_obs_features widening the rows, set_capture_* --
// leaves an older view reading its old storage (stale, no longer written) instead of freed memory.
// Writes in place go to the current storage, which every view made since sees.
template <class T>
class SharedBuffer {
public:
    void assign(size_t n, T x) { v_ = std::make_shared<std::vector<T>>(n, x); }
    void resize(size_t n) {
        auto next = std::make_shared<std::vector<T>>(*v_);
        next->resize(n);
        v_ = std::move(next);
    }
    T* data() noexcept { return v_->data(); }
    T& operator[](size_t i) noexcept { return (*v_)[i]; }
    // The owner a numpy view of data() holds.
    nb::capsule owner() const {
        auto* keep = new std::shared_ptr<std::vector<T>>(v_);
        return nb::capsule(keep, [](void* p) noexcept { delete static_cast<std::shared_ptr<std::vector<T>>*>(p); });
    }

private:
    std::shared_ptr<std::vector<T>> v_ = std::make_shared<std::vector<T>>();
};

// A NaN from the network has no order: the masked argmax would quietly take the lowest legal
// index and the playouts would run on garbage. Refused where the floats come in. -inf is allowed
// (a masked logit).
void require_no_nan(const float* data, size_t n, const char* what) {
    // Scanned in blocks with no early exit, which vectorizes (the rollout root checks ~600k logits a ply); the
    // first NaN's index is looked for only once a block holds one.
    constexpr size_t kBlock = 4096;
    for (size_t lo = 0; lo < n; lo += kBlock) {
        const size_t hi = std::min(n, lo + kBlock);
        bool nan = false;
        for (size_t i = lo; i < hi; ++i) nan |= data[i] != data[i];
        if (!nan) continue;
        for (size_t i = lo; i < hi; ++i) {
            if (std::isnan(data[i])) {
                throw nb::value_error((std::string(what) + ": NaN at index " + std::to_string(i)).c_str());
            }
        }
    }
}

}  // namespace

nb::dict game_state_to_dict(const ts::GameState& state) {
    return nb::borrow<nb::dict>(to_py(sj::display_state(state)));
}

std::string game_state_to_display_json(const ts::GameState& state) {
    return sj::display_state(state).dump();
}

// Columns of VectorizedBatchRunner's per-step Event VP record: card ids 0..110.
constexpr size_t kTrackCards = 111;
// The afterstate capture's longest walk (VectorizedBatchRunner::walk_afterstates; afterstate_critic.MAX_WALK).
constexpr size_t kMaxAfterstateWalk = 64;

// P56: every outcome of the die roll pending in `g` (a chance node that rolls a die), each with its probability, from
// ts::chance::compound_outcomes (chance_outcomes.hpp; `compound`: an outcome that waits on another die -- directly or,
// `forced`, through single-choice steps -- is that die's outcomes, recursively, probabilities multiplied). Outcomes the
// critic cannot tell apart are merged: identical observations from `side`, or the same result where the game ends.
// `obs` holds one row of `width` per outcome (zeros for a finished game). Returns NONE where nothing can be enumerated,
// OK, or the error the caller must raise (CHAIN_TOO_LONG, TOO_MANY_OUTCOMES, NO_OUTCOME, FORCED_TOO_LONG); `dice`
// receives the chain's length.
ts::chance::Status roll_outcomes(const ts::GameState& g, ts::Player side, uint32_t features, size_t width, bool forced,
                                 bool compound, std::vector<float>& obs, std::vector<float>& prob,
                                 std::vector<uint8_t>& terminal, std::vector<float>& result, int* dice = nullptr) {
    obs.clear(); prob.clear(); terminal.clear(); result.clear();
    if (dice) *dice = 0;
    if (g.ctx().decision_player != ts::Player::NONE || g.ctx().decision_type != ts::DecisionType::ROLL_DIE)
        return ts::chance::Status::NONE;
    thread_local std::vector<ts::chance::Outcome> outs;
    const ts::chance::Status s = ts::chance::compound_outcomes(g, forced, compound, outs, dice,
                                                               (features & ts::obs_features::TURN_RECORD) != 0);
    if (s != ts::chance::Status::OK) return s;
    thread_local std::vector<float> row;
    row.resize(width);
    for (const ts::chance::Outcome& o : outs) {
        const ts::GameState& c = o.state;
        if (ts::Engine::is_terminal(c)) {
            const float u = ts::Engine::get_terminal_utility(c) * (side == ts::Player::US ? 1.0f : -1.0f);
            bool merged = false;
            for (size_t k = 0; k < prob.size(); ++k) {
                if (terminal[k] && result[k] == u) { prob[k] += o.prob; merged = true; break; }
            }
            if (!merged) { obs.insert(obs.end(), width, 0.0f); prob.push_back(o.prob); terminal.push_back(1); result.push_back(u); }
            continue;
        }
        std::fill(row.begin(), row.end(), 0.0f);
        ts::extract_observation_features(c, side, features, row.data());
        bool merged = false;
        for (size_t k = 0; k < prob.size(); ++k) {
            if (!terminal[k] && std::memcmp(obs.data() + k * width, row.data(), width * sizeof(float)) == 0) {
                prob[k] += o.prob; merged = true; break;
            }
        }
        if (!merged) { obs.insert(obs.end(), row.begin(), row.end()); prob.push_back(o.prob); terminal.push_back(0); result.push_back(0.0f); }
    }
    return ts::chance::Status::OK;
}

NB_MODULE(ts_engine, m) {
    m.doc() = "Twilight Struggle C++ Simulation Engine Python Bindings (nanobind)";

    // Enums (with nb::is_arithmetic to support direct integer casting/comparison)
    nb::enum_<ts::RollType>(m, "RollType", nb::is_arithmetic())
        .value("NONE", ts::RollType::NONE)
        .value("COUP", ts::RollType::COUP)
        .value("REALIGNMENT", ts::RollType::REALIGNMENT)
        .value("SPACE_RACE", ts::RollType::SPACE_RACE)
        .value("WAR_EVENT", ts::RollType::WAR_EVENT)
        .value("OLYMPIC_GAMES", ts::RollType::OLYMPIC_GAMES)
        .value("SUMMIT", ts::RollType::SUMMIT)
        .value("TRAP_ESCAPE", ts::RollType::TRAP_ESCAPE)
        .value("TURN_CLEANUP", ts::RollType::TURN_CLEANUP)
        .export_values();

    nb::enum_<ts::Player>(m, "Player", nb::is_arithmetic())
        .value("NONE", ts::Player::NONE)
        .value("US", ts::Player::US)
        .value("USSR", ts::Player::USSR)
        .export_values();

    nb::enum_<ts::Phase>(m, "Phase", nb::is_arithmetic())
        .value("SETUP", ts::Phase::SETUP)
        .value("HEADLINE", ts::Phase::HEADLINE)
        .value("ACTION_ROUND", ts::Phase::ACTION_ROUND)
        .value("INTERRUPT", ts::Phase::INTERRUPT)
        .value("DISCARD", ts::Phase::DISCARD)
        .value("END_TURN", ts::Phase::END_TURN)
        .value("GAME_OVER", ts::Phase::GAME_OVER)
        .export_values();

    nb::enum_<ts::DecisionType>(m, "DecisionType", nb::is_arithmetic())
        .value("NONE", ts::DecisionType::NONE)
        .value("SELECT_CARD", ts::DecisionType::SELECT_CARD)
        .value("SELECT_PLAY_MODE", ts::DecisionType::SELECT_PLAY_MODE)
        .value("CHOOSE_TIMING_BRANCH", ts::DecisionType::CHOOSE_TIMING_BRANCH)
        .value("SELECT_OP_MODE", ts::DecisionType::SELECT_OP_MODE)
        .value("POINT_NODE", ts::DecisionType::POINT_NODE)
        .value("CHOOSE_BRANCH", ts::DecisionType::CHOOSE_BRANCH)
        .value("ROLL_DIE", ts::DecisionType::ROLL_DIE)
        .export_values();

    // P17: `Resolution` is what a SELECT_PLAY_MODE node carries. The old `PlayMode` enum was
    // removed 2026-09-21 rather than left exported: its values had silently changed meaning --
    // `PlayMode.OPS == 1` is `Resolution::SPACE` -- and it produced three separate mislabelling
    // bugs while it sat here unused.
    nb::enum_<ts::Resolution>(m, "Resolution", nb::is_arithmetic())
        .value("EVENT", ts::Resolution::EVENT)
        .value("SPACE", ts::Resolution::SPACE)
        .value("OPS_INFLUENCE", ts::Resolution::OPS_INFLUENCE)
        .value("OPS_COUP", ts::Resolution::OPS_COUP)
        .value("OPS_REALIGN", ts::Resolution::OPS_REALIGN)
        .value("COUNT", ts::Resolution::COUNT)
        .export_values();

    nb::enum_<ts::TimingBranch>(m, "TimingBranch", nb::is_arithmetic())
        .value("OPS_FIRST", ts::TimingBranch::OPS_FIRST)
        .value("EVENT_FIRST", ts::TimingBranch::EVENT_FIRST)
        .export_values();

    nb::enum_<ts::OpMode>(m, "OpMode", nb::is_arithmetic())
        .value("INFLUENCE", ts::OpMode::INFLUENCE)
        .value("COUP", ts::OpMode::COUP)
        .value("REALIGN", ts::OpMode::REALIGN)
        .export_values();

    // The legal-mask cache of the search tree and the batch runner (ts::CachedState): with checks
    // on, every read of a cached mask regenerates it and aborts the process if the two differ.
    // tests/conftest.py turns them on for the whole suite.
    m.def("anomalies_reported", &ts::anomalies_reported,
          "How many anomalies (ts::report_anomaly: a state that should not arise, logged to "
          "stderr) this thread has reported. A caller that must not continue past one reads it "
          "before and after a step.");
    m.def("set_mask_cache_checks", &ts::set_mask_cache_checks, nb::arg("on"),
          "Check every cached legal mask against a fresh one (aborting on a difference).");
    m.def("mask_cache_checks", &ts::mask_cache_checks);

    // A hand is four locations now, so "is this card in X's hand" is a question rather than an
    // equality. Exposed so Python asks it the same way the engine does -- there is no compiler
    // here to catch a comparison that silently misses the other variant.
    m.def("reveal_hand", &ts::reveal_hand, nb::arg("state"), nb::arg("player"),
          "Mark every card that player is holding right now as public to the opponent. Cards "
          "drawn afterwards are hidden again -- knowledge attaches to cards, not to players.");
    m.def("reveal_both_hands", &ts::reveal_both_hands, nb::arg("state"),
          "Mark both hands public, as when the draw deck runs out and each side can name the "
          "other's hand as the complement of what it can see.");
    m.def("in_hand_of", &ts::in_hand_of, nb::arg("location"), nb::arg("player"),
          "True when the card is in that player's hand, known to the opponent or not.");
    m.def("known_to_opponent", &ts::known_to_opponent, nb::arg("location"),
          "True when the player who is not holding the card knows it is in that hand.");
    m.def("hand_of", &ts::hand_of, nb::arg("player"), nb::arg("known") = false,
          "The hand location for a player; hidden from the opponent unless known=True.");
    m.def("hand_holder", &ts::hand_holder, nb::arg("location"),
          "Whose hand it is, or Player.NONE when the card is not in one.");
    m.def("revealed", &ts::revealed, nb::arg("location"),
          "The same hand, marked public. Identity for anything not in a hand.");

    nb::enum_<ts::CardLocation>(m, "CardLocation", nb::is_arithmetic())
        .value("UNAVAILABLE", ts::CardLocation::UNAVAILABLE)
        .value("DRAW_DECK", ts::CardLocation::DRAW_DECK)
        .value("HAND_US_UNKNOWN", ts::CardLocation::HAND_US_UNKNOWN)
        .value("HAND_US_KNOWN", ts::CardLocation::HAND_US_KNOWN)
        .value("HAND_USSR_UNKNOWN", ts::CardLocation::HAND_USSR_UNKNOWN)
        .value("HAND_USSR_KNOWN", ts::CardLocation::HAND_USSR_KNOWN)
        .value("DISCARD_PILE", ts::CardLocation::DISCARD_PILE)
        .value("REMOVED_FROM_GAME", ts::CardLocation::REMOVED_FROM_GAME)
        .value("ONGOING_EVENT", ts::CardLocation::ONGOING_EVENT)
        .value("PEEKED_TEMP", ts::CardLocation::PEEKED_TEMP)
        // Not "HEADLINE": export_values() puts every name at module scope, where it would
        // shadow Phase.HEADLINE.
        .value("HEADLINE_COMMITTED", ts::CardLocation::HEADLINE_COMMITTED)
        .export_values();

    nb::enum_<ts::WarEra>(m, "WarEra", nb::is_arithmetic())
        .value("EARLY", ts::WarEra::EARLY)
        .value("MID", ts::WarEra::MID)
        .value("LATE", ts::WarEra::LATE)
        .export_values();

    nb::enum_<ts::Region>(m, "Region", nb::is_arithmetic())
        .value("EUROPE", ts::Region::EUROPE)
        .value("ASIA", ts::Region::ASIA)
        .value("MIDDLE_EAST", ts::Region::MIDDLE_EAST)
        .value("AFRICA", ts::Region::AFRICA)
        .value("CENTRAL_AMERICA", ts::Region::CENTRAL_AMERICA)
        .value("SOUTH_AMERICA", ts::Region::SOUTH_AMERICA)
        .value("NONE_REGION", ts::Region::NONE_REGION)
        .export_values();

    // Structs
    nb::class_<ts::MicroAction>(m, "MicroAction")
        .def(nb::init<>())
        .def(nb::init<ts::DecisionType, uint8_t, uint8_t, uint8_t>(),
             nb::arg("decision_type"), nb::arg("primary_id") = 0, nb::arg("secondary_id") = 0, nb::arg("flags") = 0)
        .def_rw("decision_type", &ts::MicroAction::decision_type)
        .def_rw("primary_id", &ts::MicroAction::primary_id)
        .def_rw("secondary_id", &ts::MicroAction::secondary_id)
        .def_rw("flags", &ts::MicroAction::flags)
        .def("is_confirm_done", &ts::MicroAction::is_confirm_done)
        .def("__repr__", [](const ts::MicroAction& a) {
            return "<MicroAction type=" + std::to_string(static_cast<int>(a.decision_type)) +
                   " primary=" + std::to_string(static_cast<int>(a.primary_id)) +
                   " secondary=" + std::to_string(static_cast<int>(a.secondary_id)) +
                   " flags=" + std::to_string(static_cast<int>(a.flags)) + ">";
        });

    // Read-only on purpose. `GameState::get_country` returns a *copy*, so a writable field
    // here made `state.get_country(cid).us_influence = 9` a silent no-op: it mutated a
    // temporary that was discarded on the next line. That is how a test came to set up a
    // US-controlled Iran that was never actually set up. With def_ro the same line raises
    // AttributeError, and `GameState::set_country(cid, us, ussr)` is the one way to change
    // the board -- which is also the only place the engine's own invariants can be enforced.
    nb::class_<ts::CountryState>(m, "CountryState")
        .def_ro("us_influence", &ts::CountryState::us_influence)
        .def_ro("ussr_influence", &ts::CountryState::ussr_influence);

    nb::class_<ts::DecisionContext>(m, "DecisionContext")
        .def_rw("decision_player", &ts::DecisionContext::decision_player)
        .def_rw("decision_type", &ts::DecisionContext::decision_type)
        .def_rw("pending_op_card", &ts::DecisionContext::pending_op_card)
        .def_rw("pending_ops_value", &ts::DecisionContext::pending_ops_value)
        .def_rw("remaining_steps", &ts::DecisionContext::remaining_steps)
        .def_rw("max_per_country", &ts::DecisionContext::max_per_country)
        .def_rw("allow_early_stop", &ts::DecisionContext::allow_early_stop)
        .def_rw("resolving_card", &ts::DecisionContext::resolving_card)
        // Which kind of Operation the pending point decisions belong to. Needed to tell
        // apart a run of point decisions whose order carries no meaning (spreading
        // Influence) from one where it does: a coup or a realignment changes the board
        // between points, so the sequence is itself the decision.
        .def_rw("op_mode", &ts::DecisionContext::op_mode)
        // Which kind of chance node is pending, read straight off the field that holds it.
        //
        // This used to reinterpret a card slot, which was only ever a roll type when a roll was
        // what happened to be staged there. In any frame holding staged cards the same byte is a
        // *card id*, and ids 1..8 alias exactly onto COUP..TURN_CLEANUP -- so the property
        // silently answered "Asia Scoring is a coup". Where the id was above 8 it raised
        // ValueError instead, which is how it was noticed.
        //
        // A caller needs this to tell a die roll from the turn's cleanup
        // (RollType::TURN_CLEANUP), a chance node that rolls nothing and is the last moment the
        // pre-cleanup score is readable.
        // Writable for tests that stage a roll (tests/bindings/test_keyedev.py), as the other fields are.
        .def_prop_rw(
            "pending_roll_type",
            [](const ts::DecisionContext& c) { return c.pending_roll; },
            [](ts::DecisionContext& c, ts::RollType r) { c.pending_roll = r; })
        .def_prop_rw("roll_target", [](const ts::DecisionContext& c) { return c.roll_target; },
                     [](ts::DecisionContext& c, uint8_t t) { c.roll_target = t; })
        .def_prop_rw("roll_actor", [](const ts::DecisionContext& c) { return c.roll_actor; },
                     [](ts::DecisionContext& c, ts::Player p) { c.roll_actor = p; })
        // Which half of a two-part event is being answered -- Che's second coup,
        // De-Stalinization's placement phase.
        .def_rw("event_stage", &ts::DecisionContext::event_stage)
        // temp_cards is gone. It was exposed so a replay could steer a peeked set, which is now
        // done by setting card locations: a peeked card sits at PEEKED_TEMP, which is both what
        // the mask reads and what the observation shows.
        .def("is_visited", &ts::DecisionContext::is_visited)
        // How much this event has already moved in one country. Packed two bits per country
        // behind these, so callers see a count and not the packing.
        .def("node_count", &ts::DecisionContext::node_count)
        .def_ro_static("NODE_COUNT_MAX", &ts::DecisionContext::NODE_COUNT_MAX);

    nb::class_<ts::GameState>(m, "GameState")
        .def("clone", [](const ts::GameState& s) -> ts::GameState { return s; })
        .def(nb::init<>())
        .def_rw("victory_points", &ts::GameState::victory_points)
        .def_rw("defcon", &ts::GameState::defcon)
        .def_rw("us_mil_ops", &ts::GameState::us_mil_ops)
        .def_rw("ussr_mil_ops", &ts::GameState::ussr_mil_ops)
        .def_rw("us_space_track", &ts::GameState::us_space_track)
        .def_rw("ussr_space_track", &ts::GameState::ussr_space_track)
        .def_rw("turn", &ts::GameState::turn)
        .def_rw("action_round", &ts::GameState::action_round)
        .def_rw("defcon_dropped_to_2", &ts::GameState::defcon_dropped_to_2)
        .def_rw("phasing_player", &ts::GameState::phasing_player)
        .def_rw("headline_us_card", &ts::GameState::headline_us_card)
        .def_rw("headline_ussr_card", &ts::GameState::headline_ussr_card)
        .def_rw("headline_first_card", &ts::GameState::headline_first_card)
        .def_rw("headline_second_card", &ts::GameState::headline_second_card)
        .def_ro("headline_first_owner", &ts::GameState::headline_first_owner)
        .def_ro("headline_second_owner", &ts::GameState::headline_second_owner)
        .def_rw("headline_stage", &ts::GameState::headline_stage)
        .def_rw("current_phase", &ts::GameState::current_phase)
        .def_rw("forced_card_player", &ts::GameState::forced_card_player)
        .def_rw("forced_card_id", &ts::GameState::forced_card_id)
        .def_rw("china_card_holder", &ts::GameState::china_card_holder)
        .def_rw("china_card_playable", &ts::GameState::china_card_playable)
        .def_rw("persistent_effects", &ts::GameState::persistent_effects)
        // Read-only (audit S-12): ctx() indexes the 6-frame stack with it, so a write outside 0..5 was an
        // out-of-bounds access, and no caller writes it. A save restores the stack whole, checked.
        .def_ro("ctx_stack_depth", &ts::GameState::ctx_stack_depth)
        .def_rw("rng_state", &ts::GameState::rng_state)
        // The rule bits each seat plays (obs_features::RULES; GameState::seat_rules). A harness
        // seats the model it lets decide at `player`; a seat no one seated plays feature set 0's.
        .def("seat_obs_features", [](ts::GameState& s, ts::Player player, uint32_t features) {
            if (player != ts::Player::US && player != ts::Player::USSR)
                throw std::invalid_argument("seat_obs_features: a seat is US or USSR");
            if (features & ~ts::obs_features::ALL)
                throw std::invalid_argument("seat_obs_features: unknown observation feature bits");
            ts::seat_obs_features(s, player, features);
        }, nb::arg("player"), nb::arg("features"),
           "Seat a model of feature set `features` at `player`: that seat plays the rule bits the set "
           "names and the pre-fix rule of each it lacks. Observation bits are ignored.")
        // P43 V3 (CANONICAL_LEARNED): the run-priority handshake. A harness that lets a V3 network decide asks
        // at every decision and, where the run wants its order, gives the network's own priority (its logits over
        // the 84 countries, ranked highest first) before stepping.
        .def("run_priority_wanted", [](const ts::GameState& s) { return ts::canonical::priority_wanted(s); },
             "P43 V3: whether the pending decision opens a CANONICAL_LEARNED run whose order has not been given.")
        .def("set_run_priority", [](ts::GameState& s, const std::vector<int>& ranks) {
            if (ranks.size() != 84) throw std::invalid_argument("set_run_priority: 84 ranks, one per country");
            uint8_t r[84];
            for (int c = 0; c < 84; ++c) {
                if (ranks[c] < 0 || ranks[c] > 83) throw std::invalid_argument("set_run_priority: ranks are 0..83");
                r[c] = static_cast<uint8_t>(ranks[c]);
            }
            if (!ts::canonical::set_run_priority(s, r))
                throw std::invalid_argument("set_run_priority: no CANONICAL_LEARNED run pending, or not a permutation");
        }, nb::arg("ranks"),
           "P43 V3: give the pending run its order -- ranks[c] is country c's rank (0 = highest priority).")
        .def("seat_plays_rule", [](const ts::GameState& s, ts::Player player, uint32_t rule) {
            return ts::seat_plays_rule(s, player, rule);
        }, nb::arg("player"), nb::arg("rule"),
           "Whether the seat `player` plays rule bit `rule` (the fix) rather than the rule before it.")
        // P59: each side's last completed card play (GameState::last_play) and the play in progress.
        .def("last_play_record", [](const ts::GameState& s, ts::Player player) {
            if (player != ts::Player::US && player != ts::Player::USSR)
                throw std::invalid_argument("last_play_record: a side is US or USSR");
            const ts::LastPlayRecord& r = s.last_play[ts::seat_index(player)];
            nb::dict d;
            d["card"] = static_cast<int>(r.card);
            d["use"] = static_cast<int>(r.use);
            d["turn"] = static_cast<int>(r.turn);
            nb::list own, other;
            for (int c = 0; c < 84; ++c) {
                own.append(static_cast<int>(r.own_delta[c]));
                other.append(static_cast<int>(r.other_delta[c]));
            }
            d["own_delta"] = own;
            d["other_delta"] = other;
            return d;
        }, nb::arg("player"),
           "P59: `player`'s last completed card play: card (0 before its first), use (ts.PLAY_USE_*), turn, and the "
           "change of its own (own_delta) and the other side's (other_delta) Influence in each of the 84 countries.")
        .def("set_last_play_record", [](ts::GameState& s, ts::Player player, int card, int use, int turn,
                                        const std::vector<int>& own_delta, const std::vector<int>& other_delta) {
            if (player != ts::Player::US && player != ts::Player::USSR)
                throw std::invalid_argument("set_last_play_record: a side is US or USSR");
            if (card < 0 || card > 110) throw std::invalid_argument("set_last_play_record: card outside 0..110");
            if (use < 0 || use > static_cast<int>(ts::PlayUse::SPACE))
                throw std::invalid_argument("set_last_play_record: use outside 0..5");
            if (turn < 0 || turn > 11) throw std::invalid_argument("set_last_play_record: turn outside 0..11");
            if (own_delta.size() != 84 || other_delta.size() != 84)
                throw std::invalid_argument("set_last_play_record: 84 changes per side");
            ts::LastPlayRecord& r = s.last_play[ts::seat_index(player)];
            for (int c = 0; c < 84; ++c) {
                if (std::abs(own_delta[c]) > 255 || std::abs(other_delta[c]) > 255)
                    throw std::invalid_argument("set_last_play_record: a change outside -255..255");
                r.own_delta[c] = static_cast<int16_t>(own_delta[c]);
                r.other_delta[c] = static_cast<int16_t>(other_delta[c]);
            }
            r.card = static_cast<uint8_t>(card);
            r.use = static_cast<ts::PlayUse>(use);
            r.turn = static_cast<uint8_t>(turn);
            r.reserved = 0;
        }, nb::arg("player"), nb::arg("card"), nb::arg("use"), nb::arg("turn"), nb::arg("own_delta"),
           nb::arg("other_delta"),
           "P59: write `player`'s last completed card play, for a position rebuilt from a record that is not driven "
           "through the plays (the human-log converter). A driven game writes it itself.")
        // P65: the turn record (GameState::turn_record), decoded: one tuple per entry, in order.
        .def("turn_record", [](const ts::GameState& s) {
            nb::list out;
            for (uint8_t i = 0; i < s.turn_record.count && i < ts::TurnRecord::CAPACITY; ++i) {
                const ts::turn_record::Fields e = ts::turn_record::decode(s.turn_record.entries[i]);
                out.append(nb::make_tuple(
                    static_cast<int>(e.decision_type), static_cast<int>(e.primary), static_cast<int>(e.secondary),
                    static_cast<int>(e.flags), static_cast<int>(e.who), static_cast<int>(e.card),
                    e.country < 84 ? static_cast<int>(e.country) : -1, static_cast<int>(e.us_before),
                    static_cast<int>(e.ussr_before), static_cast<int>(e.us_after), static_cast<int>(e.ussr_after),
                    static_cast<int>(e.defcon), static_cast<int>(e.vp)));
            }
            return out;
        }, "P65: the turn's public micro-actions, in order: (decision_type, primary, secondary, flags, who (Player as "
           "int: 1 US, -1 USSR, 0 nobody), card being resolved, country (-1 none), us_before, ussr_before, us_after, "
           "ussr_after, DEFCON after, VP after).")
        .def_prop_ro("turn_record_overflow", [](const ts::GameState& s) { return s.turn_record.overflow != 0; },
                     "P65: the turn held more than TURN_RECORD_CAPACITY entries; later ones are not recorded.")
        .def_prop_ro("open_play_owner", [](const ts::GameState& s) { return s.open_play.owner; },
                     "P59: the side whose card play is in progress (NONE between plays).")
        .def("set_flag", &ts::GameState::set_flag)
        .def("clear_flag", &ts::GameState::clear_flag)
        // reference_internal: the context lives inside the state, so the state must outlive it.
        // With plain `reference`, `state.clone().ctx().decision_type` read freed memory -- the
        // temporary state was gone before the field was read (found by ASan once
        // VectorizedBatchRunner.get_state started returning a copy).
        .def("ctx", [](ts::GameState& s) -> ts::DecisionContext& { return s.ctx(); }, nb::rv_policy::reference_internal)
        .def("has_flag", &ts::GameState::has_flag)
        .def("get_country", [](const ts::GameState& s, uint8_t idx) -> ts::CountryState {
            if (idx >= 84) throw std::out_of_range("Country ID must be 0..83");
            return s.countries[idx];
        })
        .def("set_country", [](ts::GameState& s, uint8_t idx, uint8_t us, uint8_t ussr) {
            if (idx >= 84) throw std::out_of_range("Country ID must be 0..83");
            s.countries[idx].us_influence = us;
            s.countries[idx].ussr_influence = ussr;
        })
        .def("get_space_turns_used", &ts::GameState::get_space_turns_used)
        .def("set_space_turns_used", &ts::GameState::set_space_turns_used)
        .def("set_forced_deal",
             [](ts::GameState& s, ts::Player p, const std::vector<uint8_t>& cards) {
                 const bool us = (p == ts::Player::US);
                 uint8_t* q = us ? s.forced_deal_us : s.forced_deal_ussr;
                 uint8_t& n = us ? s.forced_deal_us_count : s.forced_deal_ussr_count;
                 uint8_t& pos = us ? s.forced_deal_us_pos : s.forced_deal_ussr_pos;
                 if (cards.size() > ts::GameState::FORCED_DEAL_MAX) {
                     throw std::invalid_argument(
                         "a deal gives at most " +
                         std::to_string(ts::GameState::FORCED_DEAL_MAX) +
                         " cards to a player; got " + std::to_string(cards.size()));
                 }
                 for (size_t i = 0; i < cards.size(); ++i) {
                     if (cards[i] < 1 || cards[i] > 110) {
                         throw std::invalid_argument(
                             "forced deal card ids are 1..110; got " +
                             std::to_string(cards[i]));
                     }
                     q[i] = cards[i];
                 }
                 n = static_cast<uint8_t>(cards.size());
                 pos = 0;
             },
             nb::arg("player"), nb::arg("cards"),
             "Name the cards the NEXT deal gives this player, for re-driving a recording.\n\n"
             "A die roll can already be forced through its own action; a deal cannot, because a\n"
             "deal is not a decision. Without this a replay is not self-contained: re-driving it\n"
             "on an engine whose shuffle or draw order changed diverges at the first deal,\n"
             "silently, producing a different game rather than an error.\n\n"
             "Per player on purpose -- what is recorded is WHICH CARDS each side received, so a\n"
             "recording survives a change to the deal algorithm and not merely to the shuffle.\n"
             "Consumed by one deal and then cleared; a source driving several refills before\n"
             "each. Empty in normal play, which costs one comparison per draw. A named card that\n"
             "is not in the draw deck when the deal reaches it is reported as an anomaly and that\n"
             "draw falls back to the RNG, rather than being silently mis-dealt.")
        .def("get_forced_deal_remaining",
             [](const ts::GameState& s, ts::Player p) {
                 const bool us = (p == ts::Player::US);
                 const uint8_t n = us ? s.forced_deal_us_count : s.forced_deal_ussr_count;
                 const uint8_t pos = us ? s.forced_deal_us_pos : s.forced_deal_ussr_pos;
                 return static_cast<int>(n) - static_cast<int>(pos);
             },
             nb::arg("player"),
             "How many named cards this player's queue still holds. 0 in normal play.")
        .def("record_space_attempt", &ts::GameState::record_space_attempt)
        .def("get_card_location", [](const ts::GameState& s, uint8_t card_id) -> ts::CardLocation {
            if (card_id < 1 || card_id > 110) throw std::out_of_range("Card ID must be 1..110");
            return s.card_locations[card_id];
        })
        .def("set_card_location", [](ts::GameState& s, uint8_t card_id, ts::CardLocation loc) {
            if (card_id < 1 || card_id > 110) throw std::out_of_range("Card ID must be 1..110");
            s.card_locations[card_id] = loc;
        })
        .def("to_dict", &game_state_to_dict)
        .def("to_save_dict", &game_state_to_save_dict,
             "Named-field save of a position, mid-game included: scalars, RNG, card locations, board "
             "influence, the headline owners, the die-roll record AND the decision-context stack "
             "(ctx_stack + depth). Round-trips with state_from_save_dict -- verified over every "
             "position of whole games, comparing the pending decision, the legal mask and the "
             "observation -- and the turn record (P65), when it holds anything.")
        .def("to_save_json", &game_state_to_save_json,
             "The save as canonical JSON text: keys sorted, compact -- the same bytes as "
             "json.dumps(self.to_save_dict(), sort_keys=True, separators=(',', ':')). Written in "
             "C++ and shared with the WebAssembly engine, so a position saved by either opens in "
             "the other.")
        .def("to_display_json", &game_state_to_display_json,
             "to_dict() as JSON text, as the browser workbench's engine produces it.")
        .def("to_json", [](const ts::GameState& s) { return ts::Serializer::to_json(s); })
        .def("raw_bytes", [](const ts::GameState& s) {
            return nb::bytes(reinterpret_cast<const char*>(&s), sizeof(ts::GameState));
        }, "The GameState's memory, for exact equality tests. It is trivially copyable, so two "
           "states reached from copies of one origin by the same steps compare equal byte for byte "
           "(padding included) -- which is how P23 checks a composed step against the two E4 steps.");

    // Engine class

    nb::class_<ts::StateMachine>(m, "StateMachine")
        .def_static("advance_headline_step", &ts::StateMachine::advance_headline_step)
        .def_static("advance_after_action_round", &ts::StateMachine::advance_after_action_round)
        // Exposed so the deck-exhaustion reveal can be tested where it happens: the deduction
        // belongs to dealing, not to the shuffle, and the two are only separable from here.
        .def_static("deal_cards_to_hands", &ts::StateMachine::deal_cards_to_hands)
        .def_static("reshuffle_discard_into_draw", &ts::StateMachine::reshuffle_discard_into_draw);

    nb::class_<ts::Engine>(m, "Engine")
        .def_static("init_game", &ts::Engine::init_game)
        .def_static("try_step", &ts::Engine::step, nb::arg("state"), nb::arg("action"), nb::arg("auto_advance") = false,
                    "Advance one action, returning False if the engine refuses it. For probing only.")
        .def_static("step", [](ts::GameState& state, const ts::MicroAction& action, bool auto_advance) {
            if (!ts::Engine::step(state, action, auto_advance)) {
                throw_illegal_action(state, "MicroAction(decision_type=" +
                    std::string(decision_type_to_str(action.decision_type)) +
                    ", primary_id=" + std::to_string(static_cast<int>(action.primary_id)) + ")");
            }
        }, nb::arg("state"), nb::arg("action"), nb::arg("auto_advance") = false,
           "Advance one action, raising RuntimeError if the engine refuses it.")
        .def_static("is_terminal", &ts::Engine::is_terminal)
        .def_static("get_terminal_utility", &ts::Engine::get_terminal_utility)
        .def_static("has_held_scoring_card", &ts::Engine::has_held_scoring_card)
        .def_static("is_held_scoring_game_over", &ts::Engine::is_held_scoring_game_over)
        .def_static("is_held_scoring_loss", &ts::Engine::is_held_scoring_loss)
        .def_static("get_legal_action_mask", [](const ts::GameState& state) {
            uint8_t mask[128];
            size_t out_size = 0;
            ts::Engine::get_legal_action_mask(state, mask, &out_size);
            nb::list res;
            for (size_t i = 0; i < out_size; ++i) {
                res.append(static_cast<int>(mask[i]));
            }
            return res;
        })
        .def_static("get_legal_action_indices", [](const ts::GameState& state) {
            uint8_t mask[128];
            size_t out_size = 0;
            ts::Engine::get_legal_action_mask(state, mask, &out_size);
            nb::list res;
            for (size_t i = 0; i < out_size; ++i) {
                if (mask[i]) res.append(static_cast<int>(i));
            }
            return res;
        })
        .def_static("get_flat_action_mask", &flat_mask_array,
           nb::arg("state"), nb::arg("merged_influence") = false, nb::arg("macro_influence") = false,
           "The flat legal mask. merged_influence=True is the E4.1 view (P23): at an op-choice "
           "node, NODE slot X means 'influence, first point in X'. macro_influence=True is P42's: at a "
           "POINT_NODE, MACRO_NODE + c means 'place in c until control', offered where it differs from one point.")
        .def_static("try_step_flat", [](ts::GameState& state, uint16_t action_idx, bool auto_advance,
                                        bool merged_influence, bool macro_influence) {
            return ts::Engine::step_flat(state, action_idx, auto_advance, view_of(merged_influence, macro_influence));
        }, nb::arg("state"), nb::arg("action_idx"), nb::arg("auto_advance") = false,
           nb::arg("merged_influence") = false, nb::arg("macro_influence") = false,
           "Advance one flat action, returning False if the engine refuses it. For probing only.")
        .def_static("step_flat", [](ts::GameState& state, uint16_t action_idx, bool auto_advance,
                                    bool merged_influence, bool macro_influence) {
            if (!ts::Engine::step_flat(state, action_idx, auto_advance, view_of(merged_influence, macro_influence))) {
                throw_illegal_action(state, "flat action " + std::to_string(static_cast<int>(action_idx)));
            }
        }, nb::arg("state"), nb::arg("action_idx"), nb::arg("auto_advance") = false,
           nb::arg("merged_influence") = false, nb::arg("macro_influence") = false,
           "Advance one flat action, raising RuntimeError if the engine refuses it. "
           "merged_influence=True applies a composed E4.1 action as the two E4 steps it names; "
           "macro_influence=True applies an until-control slot as the one-point steps that define it.")
        .def_static("auto_advance_step",
                    nb::overload_cast<ts::GameState&, size_t>(&ts::Engine::auto_advance_step),
                    nb::arg("state"), nb::arg("max_steps") = 128);

    // Map Metadata helpers
    nb::class_<ts::MapData>(m, "MapData")
        .def_static("get_country_name", [](uint8_t id) { return std::string(ts::MapData::get_country_name(id)); })
        .def_static("get_country_by_name", [](const std::string& name) { return ts::MapData::get_country_by_name(name); })
        .def_static("placement_rank", [](uint8_t id) {
            if (id >= 84) throw std::out_of_range("Country ID must be 0..83");
            return ts::MapData::placement_rank(id);
        }, "P43: the important-last rank a canonical placement run follows (CANONICAL_LAST; CANONICAL_FIRST "
           "is 83 minus it), a permutation of 0..83.")
        .def_static("get_country_info", [](uint8_t id) {
            if (id >= 84) throw std::out_of_range("Country ID must be 0..83");
            const auto& c = ts::MapData::get_country(id);
            nb::dict d;
            d["id"] = c.id;
            d["name"] = std::string(c.name);
            d["stability"] = c.stability;
            d["battleground"] = c.battleground;
            // The enum, not static_cast<int>. `Region` is bound with nb::is_arithmetic(), so
            // int(), `== 0`, numpy conversion and sorting all still work -- but
            // `info["region"] == ts.Region.EUROPE` now works too, where against a bare int it
            // was silently always False.
            d["region"] = c.region;
            d["in_western_europe"] = c.in_western_europe;
            d["in_eastern_europe"] = c.in_eastern_europe;
            d["in_southeast_asia"] = c.in_southeast_asia;
            d["superpower_adjacent"] = (c.superpower_adjacent == ts::Player::US ? "US" : (c.superpower_adjacent == ts::Player::USSR ? "USSR" : "NONE"));
            nb::list neighbors;
            for (uint8_t i = 0; i < c.num_neighbors; ++i) {
                neighbors.append(c.neighbors[i]);
            }
            d["neighbors"] = neighbors;
            return d;
        });

    // Card Handlers & Event execution helpers
    nb::class_<ts::CardHandlers>(m, "CardHandlers")
        .def_static("trigger_event", &ts::CardHandlers::trigger_event,
                    nb::arg("state"), nb::arg("card_id"), nb::arg("player"))
        .def_static("can_trigger_event", &ts::CardHandlers::can_trigger_event,
                    nb::arg("state"), nb::arg("card_id"), nb::arg("player"))
        .def_static("handle_event_step", &ts::CardHandlers::handle_event_step);

    // Regional Status Enum & Score Summary
    nb::enum_<ts::RegionalStatus>(m, "RegionalStatus", nb::is_arithmetic())
        .value("NONE", ts::RegionalStatus::NONE)
        .value("PRESENCE", ts::RegionalStatus::PRESENCE)
        .value("DOMINATION", ts::RegionalStatus::DOMINATION)
        .value("CONTROL", ts::RegionalStatus::CONTROL);

    nb::class_<ts::RegionScoreSummary>(m, "RegionScoreSummary")
        .def_ro("us_status", &ts::RegionScoreSummary::us_status)
        .def_ro("ussr_status", &ts::RegionScoreSummary::ussr_status)
        .def_ro("us_countries", &ts::RegionScoreSummary::us_countries)
        .def_ro("ussr_countries", &ts::RegionScoreSummary::ussr_countries)
        .def_ro("us_battlegrounds", &ts::RegionScoreSummary::us_battlegrounds)
        .def_ro("ussr_battlegrounds", &ts::RegionScoreSummary::ussr_battlegrounds)
        .def_ro("us_superpower_adjacent", &ts::RegionScoreSummary::us_superpower_adjacent)
        .def_ro("ussr_superpower_adjacent", &ts::RegionScoreSummary::ussr_superpower_adjacent)
        .def_ro("us_score", &ts::RegionScoreSummary::us_score)
        .def_ro("ussr_score", &ts::RegionScoreSummary::ussr_score)
        .def_ro("net_delta", &ts::RegionScoreSummary::net_delta)
        .def_ro("ussr_countries_scored", &ts::RegionScoreSummary::ussr_countries_scored)
        .def_ro("ussr_battlegrounds_scored", &ts::RegionScoreSummary::ussr_battlegrounds_scored)
        .def_ro("ussr_superpower_adjacent_scored", &ts::RegionScoreSummary::ussr_superpower_adjacent_scored)
        .def_ro("shuttle_diplomacy_applied", &ts::RegionScoreSummary::shuttle_diplomacy_applied);

    // Operations helpers
    nb::class_<ts::Operations>(m, "Operations")
        .def_static("can_place_influence", &ts::Operations::can_place_influence)
        .def_static("get_effective_ops", &ts::Operations::get_effective_ops,
                    nb::arg("state"), nb::arg("card_id"), nb::arg("player"),
                    nb::arg("target_region") = ts::Region::NONE_REGION,
                    "A card's Ops as `player` would play it: Containment / Brezhnev Doctrine (+1, at most 4) "
                    "and Red Scare/Purge (-1, at least 1); `target_region` ASIA adds the China Card's and "
                    "Vietnam Revolts' bonuses, NONE_REGION (the default) neither -- the card's own value, "
                    "which is what Missile Envy compares in its giver's hand.");

    // Scoring helpers
    nb::class_<ts::Scoring>(m, "Scoring")
        .def_static("score_region", &ts::Scoring::score_region)
        .def_static("score_southeast_asia", &ts::Scoring::score_southeast_asia)
        .def_static("execute_final_scoring", &ts::Scoring::execute_final_scoring)
        .def_static("evaluate_military_ops", &ts::Scoring::evaluate_military_ops)
        .def_static("evaluate_region", &ts::Scoring::evaluate_region, nb::arg("state"), nb::arg("region"), nb::arg("is_final_scoring") = false)
        .def_static("get_country_control", &ts::Scoring::get_country_control)
        .def_static("is_controlled_by", &ts::Scoring::is_controlled_by)
        .def_static("compute_useful_actions_potential", &ts::Scoring::compute_useful_actions_potential);

    // Card Metadata helpers
    nb::class_<ts::CardData>(m, "CardData")
        .def_static("get_card_name", [](uint8_t id) { return std::string(ts::CardData::get_card_name(id)); })
        .def_static("get_card_by_name", [](const std::string& name) { return ts::CardData::get_card_by_name(name); })
        .def_static("get_card_info", [](uint8_t id) {
            if (id < 1 || id > 110) throw std::out_of_range("Card ID must be 1..110");
            const auto& c = ts::CardData::get_card(id);
            nb::dict d;
            d["id"] = c.id;
            d["name"] = std::string(c.name);
            d["ops"] = c.ops;
            d["side"] = (c.side == ts::Player::US ? "US" : (c.side == ts::Player::USSR ? "USSR" : "NONE"));
            d["era"] = static_cast<int>(c.era);
            d["one_time"] = c.one_time;
            d["is_scoring"] = c.is_scoring;
            d["is_war_card"] = c.is_war_card;
            return d;
        });

    // The Space Race track as the engine plays it, so rules/rules.json's copy (which the page and the docs read) is
    // tested against it (tests/bindings/test_rules_spec_matches_engine.py).
    m.def("space_box_info", [](uint8_t box) {
              if (box > 8) throw std::out_of_range("Space Race box must be 0..8");
              const auto& b = ts::SpaceRace::get_box_info(box);
              nb::dict d;
              d["min_ops"] = b.min_ops;
              d["max_roll"] = b.max_roll;
              d["vp_first"] = b.vp_first;
              d["vp_second"] = b.vp_second;
              return d;
          }, nb::arg("box"),
          "The Space Race box `box` (0 = start, 1..8): the Ops an attempt needs, the highest successful roll, "
          "and the VP for reaching it first and second.");

    m.def("state_to_dict", &game_state_to_dict, "Convert GameState to Python dictionary");
    m.def("state_from_save_dict", &game_state_from_save_dict,
          "Rebuild a position from to_save_dict output, mid-game included. Missing keys take their "
          "default, so a save written before a field existed still loads, and an unknown key is "
          "ignored, so a save from a newer build opens minus what it cannot use. Restores the "
          "decision-context stack and the turn record (P65; empty when the save has none).");
    m.def("selftest_digest", [](int games) {
              uint32_t steps = 0;
              const uint32_t d = ts::selftest::digest(games, &steps);
              return std::make_pair(d, steps);
          }, nb::arg("games"),
          "(digest, steps) over `games` whole games (bindings/selftest.hpp). The WebAssembly "
          "build exports the same function, so equal numbers mean the two engines play the same "
          "games, position, observation and legal mask alike.");

    // ---- P34's playout labeller (bindings/playout_labels.hpp; native only) ----
    m.def("keyed_key", [](const ts::GameState& s, uint64_t world_key, bool keyed2, bool keyedsym) {
              if (keyed2 && keyedsym) throw std::invalid_argument("keyed2 and keyedsym are exclusive packings");
              ts::GameState out = s;
              ts::keyed::key(out, world_key, ts::keyed::mode_of(keyed2, keyedsym));
              return out;
          }, nb::arg("state"), nb::arg("world_key"), nb::arg("keyed2") = false, nb::arg("keyedsym") = false,
          "A copy of `state` keyed for its next engine step (bindings/keyed_chance.hpp): rng_state "
          "set to hash(world_key, situation) and, at the turn's end, the next deal forced from the "
          "world's deck order. What the batches' keyed=True does before every step (keyed2=True: "
          "keyed2's packing; keyedsym=True: keyedsym's, not with keyed2); a reference playout calls it "
          "the same way.");
    m.def("match_world_key", [](uint64_t pair_seed) { return ts::keyed::match_key(pair_seed); },
          nb::arg("pair_seed"),
          "A match deal's world key under keyed chance (tools/tournament.py --chance): the pair seed in its own "
          "hash domain, shared by the deal's two seatings.");
    m.def("keyed_step", [](ts::GameState& s, uint64_t world_key, int action, bool keyed2, bool keyedsym, bool keyedev) {
              if (static_cast<int>(keyed2) + static_cast<int>(keyedsym) + static_cast<int>(keyedev) > 1)
                  throw std::invalid_argument("keyed2, keyedsym and keyedev are exclusive");
              if (action >= static_cast<int>(ts::FLAT_ACTION_SPACE_SIZE))
                  throw std::invalid_argument("action outside the flat action space");
              const ts::keyed::Mode mode = ts::keyed::mode_of(keyed2, keyedsym, keyedev);
              if (action < 0) return ts::keyed::step_auto(s, world_key, mode) != 0;
              return ts::keyed::step_flat(s, world_key, mode, static_cast<uint16_t>(action));
          }, nb::arg("state"), nb::arg("world_key"), nb::arg("action") = -1, nb::arg("keyed2") = false,
          nb::arg("keyedsym") = false, nb::arg("keyedev") = false,
          "One engine step of `state`, in place, under keyed chance (bindings/keyed_chance.hpp): flat "
          "`action`, or (-1) one micro-step of Engine.auto_advance_step. Returns whether a step was taken. "
          "The situation packings are keyed_key + the step; keyedev=True keys the step by its chance "
          "events (a die by its event and occurrence, a random pick by card priority, a deal by card "
          "priority per epoch) -- what the batches' keyedev=True does at every step.");
    m.def("keyedev_dice_event", [](const ts::GameState& s)
              -> std::optional<std::tuple<int, int, int, int, int, uint32_t, bool>> {
              if (!ts::keyed::ev::dice_step(s)) return std::nullopt;
              const ts::keyed::ev::DiceEvent e = ts::keyed::ev::dice_event(s);
              return std::make_tuple(static_cast<int>(e.kind), static_cast<int>(e.roller), static_cast<int>(e.target),
                                     static_cast<int>(e.card), static_cast<int>(e.turn), e.occurrence, e.overflow);
          }, nb::arg("state"),
          "The die `state` is about to roll, as keyedev keys it: (roll kind, roller, target country or "
          "255, war card or 0, turn, occurrence this turn, record overflowed); None when the next step "
          "rolls no die.");
    m.def("keyedev_dice_key", [](const ts::GameState& s, uint64_t world_key) {
              return ts::keyed::ev::dice_key(s, world_key);
          }, nb::arg("state"), nb::arg("world_key"), "keyedev's stream for the die `state` is about to roll.");
    m.def("keyedev_pick_occurrence", [](const ts::GameState& s, int event) {
              return ts::keyed::ev::pick_occurrence(s, static_cast<uint8_t>(event));
          }, nb::arg("state"), nb::arg("event"),
          "This turn's earlier draws of picking event `event` (Five Year Plan, Terrorism, Grain Sales) in "
          "`state`'s turn record: keyedev's occurrence of the next one.");
    m.def("keyedev_pick_priority", [](uint64_t world_key, int event, int turn, uint32_t occurrence, int card) {
              return ts::keyed::ev::pick_priority(world_key, static_cast<uint8_t>(event), static_cast<uint8_t>(turn),
                                                  occurrence, static_cast<uint8_t>(card), 0);
          }, nb::arg("world_key"), nb::arg("event"), nb::arg("turn"), nb::arg("occurrence"), nb::arg("card"),
          "keyedev's priority of `card` at a pick (lowest taken).");
    m.def("keyedev_stats", []() {
              auto& st = ts::keyed::ev::stats();
              nb::dict d;
              d["dice"] = st.dice.load();
              d["picks"] = st.picks.load();
              d["deals"] = st.deals.load();
              d["stream_draws"] = st.stream_draws.load();
              d["deal_misses"] = st.deal_misses.load();
              d["overflow_keys"] = st.overflow_keys.load();
              return d;
          }, "keyedev's process-wide counters (bindings/keyed_chance.hpp ev::Stats): dice, picks and deals "
             "keyed; stream_draws (draws no pick or plan named: expected 0), deal_misses, "
             "overflow_keys.");
    m.def("keyedev_reset_stats", []() {
              auto& st = ts::keyed::ev::stats();
              st.dice = 0; st.picks = 0; st.deals = 0; st.stream_draws = 0; st.deal_misses = 0;
              st.overflow_keys = 0;
          }, "Zero keyedev_stats().");
    // ---- the pick hook's guards (engine/include/ts/chance.hpp), for tests ----
    m.def("chance_hook_set", []() { return ts::chance::hook_set(); },
          "Whether a pick hook (ts/chance.hpp) is set on the calling thread: never, outside a keyed step.");
    m.def("chance_guard_throw_selftest", []() {
              // A step that throws: the engine's steps are noexcept, so the throw is made inside the guarded scope
              // itself -- the guard's destructor is what clears the hook on every exit, a throw included.
              static const auto never = [](const void*, const ts::GameState&, ts::chance::PickSite, const uint8_t*,
                                           uint32_t) noexcept -> uint32_t { return 0; };
              const ts::chance::PickHook h{+never, nullptr};
              bool inside = false;
              try {
                  const ts::chance::ScopedPickHook guard(&h);
                  inside = ts::chance::hook_set();
                  throw std::runtime_error("a step that throws");
              } catch (const std::runtime_error&) {
              }
              return std::make_pair(inside, ts::chance::hook_set());
          }, "(hook set inside the guard, hook set after a throw out of it): (True, False).");
    m.def("chance_step_with_index", [](const ts::GameState& s, int action, uint32_t index) {
              // A copy of `s` stepped (flat `action`, or one auto micro-step for -1) with a hook that takes candidate
              // min(index, cnt - 1) at every pick: for tests of what a hook can and cannot change.
              static const auto fixed = [](const void* ctx, const ts::GameState&, ts::chance::PickSite, const uint8_t*,
                                           uint32_t cnt) noexcept -> uint32_t {
                  return std::min(*static_cast<const uint32_t*>(ctx), cnt - 1);
              };
              ts::GameState out = s;
              const ts::chance::PickHook h{+fixed, &index};
              bool ok;
              {
                  const ts::chance::ScopedPickHook guard(&h);
                  ok = action < 0 ? ts::Engine::auto_advance_step(out, 1) != 0
                                  : ts::Engine::step_flat(out, static_cast<uint16_t>(action));
              }
              if (!ok) throw std::invalid_argument("the step was refused");
              return out;
          }, nb::arg("state"), nb::arg("action"), nb::arg("index"),
          "A copy of `state` stepped with a pick hook taking candidate `index` (clamped) at every pick.");
    m.def("chance_parallel_selftest", [](int games, uint64_t seed) {
              // Half the envs keyed (keyedev: the hook set around each of their steps), half plain, stepped together
              // in the pool's parallel loop; every plain step checks that no hook is set on its thread, and each plain
              // game must equal the same game played alone, serially, with no keyed env anywhere.
              const size_t n = static_cast<size_t>(std::max(1, games)) * 2;
              std::vector<ts::GameState> st(n);
              std::vector<uint64_t> act_rng(n);
              for (size_t i = 0; i < n; ++i) {
                  ts::Engine::init_game(st[i], seed + i / 2);
                  act_rng[i] = seed * 7919 + i / 2;
              }
              std::vector<ts::GameState> alone(st);
              std::vector<uint64_t> alone_rng(act_rng);
              std::atomic<uint64_t> seen{0};
              const auto play = [](ts::GameState& s, uint64_t& rng, bool keyed, uint64_t key,
                                   std::atomic<uint64_t>* violations) noexcept {
                  for (int ply = 0; ply < 20000 && !ts::Engine::is_terminal(s); ++ply) {
                      if (violations && ts::chance::hook_set()) violations->fetch_add(1);
                      if (keyed ? ts::keyed::step_auto(s, key, ts::keyed::Mode::kEvent) != 0
                                : ts::Engine::auto_advance_step(s, 1) != 0) continue;
                      uint8_t m[ts::FLAT_ACTION_SPACE_SIZE];
                      ts::ActionMask::generate_flat_mask_212(s, m);
                      uint16_t legal[ts::FLAT_ACTION_SPACE_SIZE];
                      uint32_t c = 0;
                      for (uint16_t a = 0; a < ts::FLAT_ACTION_SPACE_SIZE; ++a) if (m[a]) legal[c++] = a;
                      if (c == 0) break;
                      const uint16_t a = legal[ts::Prng::random_index(rng, c)];
                      if (violations && ts::chance::hook_set()) violations->fetch_add(1);
                      if (!(keyed ? ts::keyed::step_flat(s, key, ts::keyed::Mode::kEvent, a) : ts::Engine::step_flat(s, a)))
                          break;
                  }
              };
              const uint64_t picks0 = ts::keyed::ev::stats().picks.load();
              {
                  nb::gil_scoped_release release;
                  gomp_parallel_for(static_cast<int64_t>(n), [&](int64_t i) {
                      const bool keyed = (i % 2) == 0;
                      play(st[static_cast<size_t>(i)], act_rng[static_cast<size_t>(i)], keyed, seed ^ static_cast<uint64_t>(i),
                           keyed ? nullptr : &seen);
                  });
                  for (size_t i = 1; i < n; i += 2) play(alone[i], alone_rng[i], false, 0, nullptr);
              }
              uint64_t mismatches = 0;
              for (size_t i = 1; i < n; i += 2)
                  mismatches += std::memcmp(&st[i], &alone[i], sizeof(ts::GameState)) != 0 ? 1 : 0;
              return std::make_tuple(seen.load(), mismatches, ts::keyed::ev::stats().picks.load() - picks0,
                                     ts::chance::hook_set());
          }, nb::arg("games"), nb::arg("seed"),
          "(plain steps that saw a hook, plain games unlike the same game played alone, picks the keyed envs' hook "
          "named, hook set on the caller after): (0, 0, > 0, False) -- `games` keyed and `games` plain random games "
          "in one parallel loop.");
    m.def("state_size", []() { return sizeof(ts::GameState); },
          "Bytes of one GameState: the row width of raw_bytes() arrays.");
    m.def("state_from_raw_bytes", [](nb::bytes b) {
              if (b.size() != sizeof(ts::GameState))
                  throw std::invalid_argument("raw state: expected " + std::to_string(sizeof(ts::GameState)) + " bytes");
              ts::GameState s;
              std::memcpy(&s, b.c_str(), sizeof(ts::GameState));
              return s;
          }, nb::arg("data"),
          "The inverse of GameState.raw_bytes(), for the SAME engine build only: the bytes are the "
          "struct's memory, so a dataset of them records the engine fingerprint it was written by.");
    nb::class_<ts::labels::ObsCodebook>(m, "ObsCodebook",
        "Observation floats as exact one-byte codes (bindings/playout_labels.hpp): encode_raw() "
        "writes stored states' observations, each from its acting side, as codes; values()[codes] "
        "decodes them. One codebook per dataset: codes only mean something with their own table.")
        .def(nb::init<>())
        .def("encode_raw", [](ts::labels::ObsCodebook& self,
                              nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> states,
                              uint32_t features) {
                 if (states.shape(1) != sizeof(ts::GameState))
                     throw std::invalid_argument("encode_raw: rows of state_size() bytes");
                 if (features & ~ts::obs_features::ALL) throw std::invalid_argument("unknown obs_features bit");
                 const size_t n = states.shape(0);
                 const size_t width = ts::OBS_SIZE_V23 + ts::obs_features::extra_width(features);
                 std::vector<ts::GameState> st(n);
                 if (n) std::memcpy(static_cast<void*>(st.data()), states.data(), n * sizeof(ts::GameState));
                 uint8_t* codes = new uint8_t[std::max<size_t>(1, n * width)];
                 nb::capsule own(codes, [](void* p) noexcept { delete[] static_cast<uint8_t*>(p); });
                 bool ok;
                 {
                     nb::gil_scoped_release release;
                     ok = ts::labels::encode_observations(st.data(), n, features, self, codes);
                 }
                 if (!ok) throw std::runtime_error("encode_raw: more than 256 distinct observation values");
                 size_t sh[2] = { n, width };
                 return nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>>(codes, 2, sh, own);
             }, nb::arg("states"), nb::arg("features") = 0u,
             "(n, obs width) uint8 codes of raw states' observations, each from its acting side.")
        .def("values", [](const ts::labels::ObsCodebook& self) {
                 float* d = new float[256];
                 const size_t n = self.values(d);
                 nb::capsule own(d, [](void* p) noexcept { delete[] static_cast<float*>(p); });
                 size_t sh[1] = { n };
                 return nb::ndarray<nb::numpy, float, nb::ndim<1>>(d, 1, sh, own);
             }, "code -> value (code 0 = 0.0); it only grows.")
        .def("size", &ts::labels::ObsCodebook::size);
    {
        using PL = ts::labels::PlayoutLabels;
        using RawStates = nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
        using Ids = nb::ndarray<const int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
        using Cands = nb::ndarray<const int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
        auto f32 = [](size_t n, size_t w, const std::vector<float>& v) {
            float* d = new float[std::max<size_t>(1, n * w)];
            std::copy(v.begin(), v.end(), d);
            nb::capsule own(d, [](void* p) noexcept { delete[] static_cast<float*>(p); });
            size_t sh[2] = { n, w };
            return nb::ndarray<nb::numpy, float, nb::ndim<2>>(d, 2, sh, own);
        };
        auto i64 = [](const std::vector<int64_t>& v) {
            int64_t* d = new int64_t[std::max<size_t>(1, v.size())];
            std::copy(v.begin(), v.end(), d);
            nb::capsule own(d, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
            size_t sh[1] = { v.size() };
            return nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(d, 1, sh, own);
        };
        auto i32 = [](size_t n, size_t w, const std::vector<int32_t>& v) {
            int32_t* d = new int32_t[std::max<size_t>(1, n * w)];
            std::copy(v.begin(), v.end(), d);
            nb::capsule own(d, [](void* p) noexcept { delete[] static_cast<int32_t*>(p); });
            size_t sh[2] = { n, w };
            return nb::ndarray<nb::numpy, int32_t, nb::ndim<2>>(d, 2, sh, own);
        };
        nb::class_<PL>(m, "PlayoutLabels",
            "P34's playout labeller: queued positions dealt into `worlds` worlds from the mover's "
            "view, fresh dice each, played greedily to the game's end by the caller's network under "
            "the safe-playout rule, with outcome capture (bindings/playout_labels.hpp). Batching is "
            "continuous: fill_live(obs) -> logits -> step(logits) until idle(), collecting "
            "take_positions() / take_siblings() as they finish.")
            .def("__init__", [](PL* self, uint32_t features, int worlds, size_t capacity, uint64_t seed,
                                bool safe, int leaf_horizon, uint32_t max_plies, bool keyed, bool keyed2,
                                bool keyedsym) {
                     if (keyed2 && keyedsym) throw std::invalid_argument("keyed2 and keyedsym are exclusive packings");
                     if (features & ~ts::obs_features::ALL) throw std::invalid_argument("unknown obs_features bit");
                     if (worlds <= 0 || worlds > 65535) throw std::invalid_argument("worlds must be in 1..65535");
                     if (capacity == 0) throw std::invalid_argument("capacity must be positive");
                     if (leaf_horizon < 0 || leaf_horizon > 255) throw std::invalid_argument("leaf_horizon must be in 0..255");
                     ts::labels::Config cfg;
                     cfg.features = features;
                     cfg.worlds = static_cast<uint16_t>(worlds);
                     cfg.safe = safe;
                     cfg.leaf_horizon = leaf_horizon;
                     cfg.max_plies = max_plies;
                     cfg.keyed = keyed || keyed2 || keyedsym;
                     cfg.keyed2 = keyed2;
                     cfg.keyedsym = keyedsym;
                     new (self) PL(cfg, capacity, seed);
                 }, nb::arg("features") = 0u, nb::arg("worlds") = 32, nb::arg("capacity") = 16384,
                 nb::arg("seed") = 0ull, nb::arg("safe") = true, nb::arg("leaf_horizon") = 0,
                 nb::arg("max_plies") = 8000u, nb::arg("keyed") = false, nb::arg("keyed2") = false,
                 nb::arg("keyedsym") = false,
                 "keyed=True ties every draw to the situation it is made in (bindings/keyed_chance.hpp): "
                 "a world's candidates draw the same dice and cards wherever they reach the same situation. "
                 "keyed2=True is keyed chance with the player fields packed so a USSR side cannot hide the "
                 "turn; keyedsym=True packs both sides as keyed packs the USSR, so neither side's draws see "
                 "the turn or action round (exclusive with keyed2); keyed alone keeps the original packing.")
            .def("enqueue_raw", [](PL& self, RawStates states, Ids ids, std::optional<Cands> candidates) {
                     const size_t n = states.shape(0);
                     if (states.shape(1) != sizeof(ts::GameState))
                         throw std::invalid_argument("enqueue_raw: rows of state_size() bytes");
                     if (ids.shape(0) != n) throw std::invalid_argument("enqueue_raw: one id per state");
                     std::vector<ts::GameState> st(n);
                     if (n) std::memcpy(static_cast<void*>(st.data()), states.data(), n * sizeof(ts::GameState));
                     std::vector<uint16_t> c;
                     size_t k = 0;
                     if (candidates) {
                         if (candidates->shape(0) != n) throw std::invalid_argument("enqueue_raw: one candidate row per state");
                         k = candidates->shape(1);
                         c.resize(n * k);
                         for (size_t i = 0; i < n * k; ++i) {
                             const int32_t a = candidates->data()[i];
                             if (a < 0 || a >= static_cast<int32_t>(ts::FLAT_ACTION_SPACE_SIZE))
                                 throw std::invalid_argument("a candidate is outside the flat action space");
                             c[i] = static_cast<uint16_t>(a);
                         }
                     }
                     const std::string err = self.enqueue(st.data(), ids.data(), n, k ? c.data() : nullptr, k);
                     if (!err.empty()) throw std::invalid_argument(err);
                 }, nb::arg("states"), nb::arg("ids"), nb::arg("candidates") = nb::none(),
                 "Queue positions: `states` is (n, state_size()) uint8 of GameState.raw_bytes() from "
                 "this engine build, `ids` (n,) int64, and `candidates`, if given, (n, k) int32 flat "
                 "actions legal at each position -- the sibling slice. Nothing is queued on an error.")
            .def("enqueue", [](PL& self, const std::vector<ts::GameState>& states, const std::vector<int64_t>& ids,
                               const std::vector<std::vector<int>>& candidates) {
                     if (ids.size() != states.size()) throw std::invalid_argument("enqueue: one id per state");
                     const size_t k = candidates.empty() ? 0 : candidates[0].size();
                     if (!candidates.empty() && candidates.size() != states.size())
                         throw std::invalid_argument("enqueue: one candidate list per state, or none");
                     std::vector<uint16_t> c;
                     for (const auto& row : candidates) {
                         if (row.size() != k) throw std::invalid_argument("enqueue: every position needs the same number of candidates");
                         for (int a : row) {
                             if (a < 0 || a >= static_cast<int>(ts::FLAT_ACTION_SPACE_SIZE))
                                 throw std::invalid_argument("a candidate is outside the flat action space");
                             c.push_back(static_cast<uint16_t>(a));
                         }
                     }
                     const std::string err = self.enqueue(states.data(), ids.data(), states.size(), k ? c.data() : nullptr, k);
                     if (!err.empty()) throw std::invalid_argument(err);
                 }, nb::arg("states"), nb::arg("ids"), nb::arg("candidates") = std::vector<std::vector<int>>{},
                 "enqueue_raw for GameState objects.")
            .def("world", [](const PL& self, const ts::GameState& base, int64_t id, int w) {
                     if (w < 0 || w > 65535) throw std::invalid_argument("world index");
                     return self.world(base, id, static_cast<uint16_t>(w));
                 }, nb::arg("base"), nb::arg("id"), nb::arg("w"),
                 "World `w` of position `id` exactly as the labeller deals it: the mover's unseen "
                 "cards redealt and the world's dice, from the (seed, id) stream.")
            .def("forced", &PL::forced, "Decisions of finished rows with one legal option, played without the network.")
            .def("chosen", &PL::chosen, "Decisions of finished rows the network chose.")
            .def("queued", &PL::queued)
            .def("occupied", &PL::occupied)
            .def("capacity", &PL::capacity)
            .def("obs_width", &PL::obs_width)
            .def("idle", &PL::idle)
            .def("fill_live", [](PL& self, nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu> obs) {
                     if (obs.shape(0) < self.capacity() || obs.shape(1) != self.obs_width())
                         throw std::invalid_argument("fill_live: obs must be (capacity, obs_width) float32");
                     float* out = obs.data();
                     nb::gil_scoped_release release;
                     return self.fill_live(out);
                 }, nb::arg("obs"),
                 "Refill free rows from the queue and write the live rows' observations, each from "
                 "its acting side, into the first n rows of `obs`. Returns n, step()'s row count.")
            .def("fill_live_codes", [](PL& self, nb::ndarray<uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> codes) {
                     if (codes.shape(0) < self.capacity() || codes.shape(1) != self.obs_width())
                         throw std::invalid_argument("fill_live_codes: codes must be (capacity, obs_width) uint8");
                     uint8_t* out = codes.data();
                     size_t n;
                     {
                         nb::gil_scoped_release release;
                         n = self.fill_live_codes(out);
                     }
                     if (n == SIZE_MAX) throw std::runtime_error("fill_live_codes: more than 256 distinct observation values");
                     return n;
                 }, nb::arg("codes"),
                 "fill_live with each observation float written as its uint8 code in codebook(): "
                 "decode as codebook()[codes]. Exact.")
            .def("codebook", [](const PL& self) {
                     float* d = new float[256];
                     const size_t n = self.codebook(d);
                     nb::capsule own(d, [](void* p) noexcept { delete[] static_cast<float*>(p); });
                     size_t sh[1] = { n };
                     return nb::ndarray<nb::numpy, float, nb::ndim<1>>(d, 1, sh, own);
                 }, "The values the codes of fill_live_codes stand for (code 0 = 0.0); it only grows.")
            .def("step", [](PL& self, nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> logits,
                            std::optional<nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>> forced) {
                     if (logits.shape(0) < self.listed() || logits.shape(1) != ts::FLAT_ACTION_SPACE_SIZE)
                         throw std::invalid_argument("step: logits must cover the rows of the last fill_live");
                     if (forced && forced->shape(0) < self.listed())
                         throw std::invalid_argument("step: one forced action (or -1) per listed row");
                     const float* lg = logits.data();
                     require_no_nan(lg, self.listed() * ts::FLAT_ACTION_SPACE_SIZE, "step: logits");
                     const int32_t* fa = forced ? forced->data() : nullptr;
                     nb::gil_scoped_release release;
                     self.step(lg, fa);
                 }, nb::arg("logits"), nb::arg("forced") = nb::none(),
                 "Advance the listed rows by the masked argmax of their logits rows (the first n), "
                 "under the safe rule, and harvest the worlds that ended. `forced` (int32, -1 = the "
                 "argmax) gives a row another player's action, taken unless the safe rule refuses it.")
            .def("listed_info", [](const PL& self) {
                     const size_t n = self.listed();
                     int32_t* d = new int32_t[std::max<size_t>(1, n * 4)];
                     self.listed_info(d);
                     nb::capsule own(d, [](void* p) noexcept { delete[] static_cast<int32_t*>(p); });
                     size_t sh[2] = { n, 4 };
                     return nb::ndarray<nb::numpy, int32_t, nb::ndim<2>>(d, 2, sh, own);
                 }, "Per listed row: decision type, 1 if a headline card choice, its turn, its position's turn.")
            .def("listed_state", [](const PL& self, size_t j) -> ts::GameState {
                     if (j >= self.listed()) throw std::out_of_range("listed row");
                     return self.listed_state(j);
                 }, nb::arg("j"), "A copy of listed row j's position (rows in fill_live's order).")
            .def("take_positions", [f32, i64, i32](PL& self) {
                     const auto got = self.take_positions();
                     const size_t n = got.size(), R = ts::labels::kRegions;
                     std::vector<int64_t> id(n);
                     std::vector<int32_t> cnt(n * 2), swn(n * R);
                     std::vector<float> sums(n * 5), sw(n * R);
                     for (size_t i = 0; i < n; ++i) {
                         const auto& p = got[i];
                         id[i] = p.id;
                         cnt[i * 2] = static_cast<int32_t>(p.n);
                         cnt[i * 2 + 1] = static_cast<int32_t>(p.failed);
                         const float s[5] = { p.score, p.score_sq, p.final_vp, p.turn_vp, p.turn_defcon };
                         std::copy(s, s + 5, sums.begin() + static_cast<std::ptrdiff_t>(i * 5));
                         for (size_t g = 0; g < R; ++g) {
                             sw[i * R + g] = p.swing[g];
                             swn[i * R + g] = static_cast<int32_t>(p.swing_n[g]);
                         }
                     }
                     nb::dict d;
                     d["id"] = i64(id);
                     d["count"] = i32(n, 2, cnt);
                     d["sums"] = f32(n, 5, sums);
                     d["swing_sum"] = f32(n, R, sw);
                     d["swing_n"] = i32(n, R, swn);
                     return d;
                 }, "The main-label positions finished since the last call: id (n,); count (n, 2) = "
                    "worlds finished, worlds failed; sums (n, 5) over the finished worlds of score, "
                    "score^2, final VP, turn-end VP, turn-end DEFCON (mover's side); swing_sum / swing_n "
                    "(n, 7) per region (Europe, Asia, Middle East, Africa, Central America, South "
                    "America, Southeast Asia): summed swing at the next scoring and worlds that scored it.")
            .def("take_siblings", [f32, i64, i32](PL& self) {
                     std::vector<ts::GameState> leaves;
                     const auto got = self.take_siblings(leaves);
                     const size_t n = got.size(), R = ts::labels::kRegions;
                     std::vector<int64_t> id(n);
                     std::vector<int32_t> meta(n * 5), swing(n * R);
                     std::vector<float> cols(n * 4);
                     for (size_t i = 0; i < n; ++i) {
                         const auto& s = got[i];
                         id[i] = s.id;
                         const int32_t m5[5] = { s.candidate, s.world, s.failed ? 1 : 0, s.has_leaf ? 1 : 0, s.out.scored };
                         std::copy(m5, m5 + 5, meta.begin() + static_cast<std::ptrdiff_t>(i * 5));
                         const float c4[4] = { s.out.score, static_cast<float>(s.out.final_vp),
                                               static_cast<float>(s.out.turn_vp), static_cast<float>(s.out.turn_defcon) };
                         std::copy(c4, c4 + 4, cols.begin() + static_cast<std::ptrdiff_t>(i * 4));
                         for (size_t g = 0; g < R; ++g) swing[i * R + g] = s.out.swing[g];
                     }
                     uint8_t* raw = new uint8_t[std::max<size_t>(1, n * sizeof(ts::GameState))];
                     if (n) std::memcpy(raw, static_cast<const void*>(leaves.data()), n * sizeof(ts::GameState));
                     nb::capsule own(raw, [](void* p) noexcept { delete[] static_cast<uint8_t*>(p); });
                     size_t sh[2] = { n, sizeof(ts::GameState) };
                     nb::dict d;
                     d["id"] = i64(id);
                     d["meta"] = i32(n, 5, meta);
                     d["cols"] = f32(n, 4, cols);
                     d["swing"] = i32(n, R, swing);
                     d["leaf"] = nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>>(raw, 2, sh, own);
                     return d;
                 }, "The sibling rows finished since the last call: id (n,); meta (n, 5) = candidate "
                    "index, world, failed, has_leaf, scored-region bits; cols (n, 4) = score, final VP, "
                    "turn-end VP, turn-end DEFCON; swing (n, 7); leaf (n, state_size()) raw states, "
                    "zeros where has_leaf is 0.");
    }

    // ---- the rollout root's playouts (bindings/rollout_batch.hpp, shared with the browser) ----
    m.def("determinize", [](const ts::GameState& s, ts::Player me, uint64_t seed, bool keep_hand, bool keep_revealed) {
              ts::GameState out = s;
              uint64_t rng = seed;
              ts::rollout::determinize(out, me, rng, keep_hand, keep_revealed);
              return out;
          }, nb::arg("state"), nb::arg("me"), nb::arg("seed"), nb::arg("keep_hand") = false,
          nb::arg("keep_revealed") = false,
          "A clone with the cards `me` cannot see -- the opponent's unknown hand and the draw deck "
          "-- reshuffled between those two places from SplitMix64 state `seed`, every count kept, "
          "every seen card left; an unrevealed opposing headline is forgotten. The C++ port of "
          "ai.search.dmcts.determinize that the rollout root uses in both builds. keep_hand=True keeps the "
          "opponent's true hand and reshuffles only the draw deck (the oracle's world). keep_revealed=True keeps "
          "an opposing headline `me` has seen under Space Race box 4 (revealed_headline), chosen and in the hand.");
    m.def("revealed_headline", [](const ts::GameState& s, ts::Player me) { return ts::SpaceRace::revealed_headline(s, me); },
          nb::arg("state"), nb::arg("me"),
          "The opposing headline `me` has seen, else 0: with Man in Earth Orbit (Space Race box 4) held by `me` alone "
          "the opponent chooses first and reveals it.");
    using Hands = nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
    m.def("place_hand", [](const ts::GameState& s, ts::Player me, nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> held) {
              if (held.shape(0) != 110) throw std::invalid_argument("held must have 110 entries");
              ts::GameState out = s;
              ts::rollout::place_hand(out, me, held.data());
              return out;
          }, nb::arg("state"), nb::arg("me"), nb::arg("held"),
          "A clone with `me`'s hidden pool (the opponent's unknown hand and the deck) split by `held` "
          "(110 bytes, card c at c - 1): set -> the opponent's unknown hand, else the deck.");
    m.def("hypothesis_rows", [](const ts::GameState& s, ts::Player me, Hands held, uint32_t features) {
              if (held.shape(1) != 110) throw std::invalid_argument("held must be n x 110");
              if (features & ~ts::obs_features::ALL) throw std::invalid_argument("unknown obs_features bit");
              const size_t n = held.shape(0);
              const size_t width = ts::OBS_SIZE_V23 + ts::obs_features::extra_width(features);
              size_t so[2] = { n, width }, sm[2] = { n, ts::FLAT_ACTION_SPACE_SIZE };
              float* obs = new float[std::max<size_t>(1, n * width)];
              uint8_t* masks = new uint8_t[std::max<size_t>(1, n * ts::FLAT_ACTION_SPACE_SIZE)];
              nb::capsule own_o(obs, [](void* p) noexcept { delete[] static_cast<float*>(p); });
              nb::capsule own_m(masks, [](void* p) noexcept { delete[] static_cast<uint8_t*>(p); });
              {
                  nb::gil_scoped_release release;
                  ts::rollout::hypothesis_rows(s, me, held.data(), n, features, obs, masks);
              }
              return nb::make_tuple(nb::ndarray<nb::numpy, float, nb::ndim<2>>(obs, 2, so, own_o),
                                    nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>>(masks, 2, sm, own_m));
          }, nb::arg("state"), nb::arg("me"), nb::arg("held"), nb::arg("features") = 0u,
          "A past decision of `me`'s opponent at `state` under n hypothesised hands: for each row of `held` "
          "(n x 110) the position with `me`'s hidden pool split by it (place_hand), its observation from the "
          "opponent's side and its legal mask -> (obs n x width, masks n x 220). The policy-likelihood "
          "belief's inner loop (ai/search/belief.py).");
    m.def("hypothesis_masks", [](const ts::GameState& s, ts::Player me, Hands held) {
              if (held.shape(1) != 110) throw std::invalid_argument("held must be n x 110");
              const size_t n = held.shape(0);
              size_t sm[2] = { n, ts::FLAT_ACTION_SPACE_SIZE };
              uint8_t* masks = new uint8_t[std::max<size_t>(1, n * ts::FLAT_ACTION_SPACE_SIZE)];
              nb::capsule own_m(masks, [](void* p) noexcept { delete[] static_cast<uint8_t*>(p); });
              {
                  nb::gil_scoped_release release;
                  ts::rollout::hypothesis_masks(s, me, held.data(), n, masks);
              }
              return nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>>(masks, 2, sm, own_m);
          }, nb::arg("state"), nb::arg("me"), nb::arg("held"),
          "hypothesis_rows' legal masks alone (n x 220): the observations differ only in each hidden "
          "card's own-hand / deck slot, which the belief sets on the device (ai/search/belief.py).");
    {
        using BT = ts::belief::Tracker;
        nb::class_<BT>(m, "BeliefTracker",
            "The policy-likelihood belief over the opponent's unseen hand (bindings/belief.hpp, shared with "
            "the browser): observe() every decision of the games; at root decisions prepare(), evaluate the "
            "rows it lists (rows_patch or rows_full) at every temperature, set_log_likelihoods(), worlds().")
            .def("__init__", [](BT* self, uint32_t particles, bool all_decisions, uint64_t seed, bool reveal,
                                bool auto_advanced, bool strict) {
                     if (particles == 0) throw std::invalid_argument("a belief needs at least one particle");
                     new (self) BT(particles, all_decisions, seed, reveal);
                     self->set_auto_advanced(auto_advanced);
                     self->set_strict(strict);
                 }, nb::arg("particles") = 2048, nb::arg("all_decisions") = true,
                 nb::arg("seed") = 0ull, nb::arg("reveal") = false, nb::arg("auto_advanced") = false,
                 nb::arg("strict") = false,
                 "`auto_advanced`: the decisions observed come from an auto-advanced stream (no single-choice "
                 "decision is ever asked), so every recorded one had a choice -- stronger, and sound only for such a "
                 "stream. `strict`: prepare() raises where no hand consistent with the record is found, instead of "
                 "falling back to the uniform prior with a diagnostic (exhausted()).")
            .def_prop_rw("auto_advanced", &BT::auto_advanced, &BT::set_auto_advanced)
            .def_prop_ro("strict", &BT::strict)
            .def_static("temperatures", []() {
                std::vector<float> t(ts::belief::kTemperatures, ts::belief::kTemperatures + ts::belief::kTemps);
                return t;
            })
            .def_prop_ro("particles", &BT::particles)
            .def("reseed", &BT::reseed, nb::arg("seed"))
            .def("new_games", &BT::new_games)
            .def("observe", [](BT& self, size_t game, const ts::GameState& s, ts::Player decider, int action) {
                     if (action < 0 || action >= static_cast<int>(ts::FLAT_ACTION_SPACE_SIZE))
                         throw std::invalid_argument("action outside the flat action space");
                     self.observe(game, s, decider, static_cast<uint16_t>(action));
                 }, nb::arg("game"), nb::arg("state"), nb::arg("decider"), nb::arg("action"))
            .def("prepare", [](BT& self, const std::vector<size_t>& games, const std::vector<const ts::GameState*>& states) {
                     if (games.size() != states.size()) throw std::invalid_argument("games and states differ in length");
                     for (const ts::GameState* st : states)
                         if (st == nullptr) throw std::invalid_argument("prepare: a state is None");
                     std::vector<bool> has;
                     {
                         nb::gil_scoped_release release;
                         has = self.prepare(games, states);
                     }
                     if (self.strict() && !self.exhausted().empty()) {
                         std::string msg;
                         for (const auto& [p, why] : self.exhausted())
                             msg += (msg.empty() ? "" : "\n") + ("position " + std::to_string(p) + ": " + why);
                         throw std::runtime_error(msg);
                     }
                     return has;
                 }, nb::arg("games"), nb::arg("states"),
                 "Per position, whether it has a belief. A position where no hand consistent with the record is "
                 "found falls back to the uniform prior and is listed by exhausted() (raises when strict).")
            .def("exhausted", [](const BT& self) {
                     nb::list out;
                     for (const auto& [p, why] : self.exhausted()) out.append(nb::make_tuple(p, why));
                     return out;
                 }, "The last prepare()'s fallbacks: (position, what could not be satisfied).")
            .def("stats", [](const BT& self) {
                     const auto& st = self.stats();
                     nb::dict d;
                     d["positions"] = st.positions;
                     d["sampled"] = st.sampled;
                     d["draws"] = st.draws;
                     d["prior_short"] = st.prior_short;
                     d["first_round_empty"] = st.first_round_empty;
                     d["guided"] = st.guided;
                     d["exhausted"] = st.exhausted;
                     return d;
                 }, "Counters over the tracker's life (bindings/belief.hpp Stats).")
            .def("job_log_weights", [](const BT& self, size_t j) {
                     if (j >= self.jobs().size()) throw std::out_of_range("job");
                     return self.jobs()[j].log_weight;
                 }, nb::arg("job"), "Job j's per-particle log importance weights (logsumexp 0).")
            .def("job_log_mass", [](const BT& self, size_t j) {
                     if (j >= self.jobs().size()) throw std::out_of_range("job");
                     return self.jobs()[j].log_mass;
                 }, nb::arg("job"), "Job j's log of the estimated prior probability that a hand is consistent.")
            .def("hands", [](const BT& self, size_t p) -> nb::object {
                     const auto& h = self.hands(p);
                     if (h.empty()) return nb::none();
                     size_t sh[2] = { h.size() / 110, 110 };
                     uint8_t* buf = new uint8_t[h.size()];
                     std::copy(h.begin(), h.end(), buf);
                     nb::capsule own(buf, [](void* q) noexcept { delete[] static_cast<uint8_t*>(q); });
                     return nb::cast(nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>>(buf, 2, sh, own));
                 }, nb::arg("position"), "Position p's particles (particles x 110), or None where it has no belief.")
            .def("mixture", [](const BT& self, size_t p) { return self.mixture(p); }, nb::arg("position"),
                 "Position p's particle weights (empty where it has none).")
            .def("consistent", [](const BT& self, size_t p, nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> hand) {
                     if (hand.shape(0) != 110) throw std::invalid_argument("hand must have 110 entries");
                     return self.consistent(p, hand.data());
                 }, nb::arg("position"), nb::arg("hand"),
                 "Whether `hand` (110 bytes, the opponent's unseen hand now) is consistent with every opposing "
                 "decision position p's belief conditions on (bindings/belief.hpp).")
            .def("job_count", [](const BT& self) { return self.jobs().size(); })
            .def("job_decisions", [](const BT& self, size_t j) {
                     if (j >= self.jobs().size()) throw std::out_of_range("job");
                     return self.jobs()[j].decisions.size();
                 }, nb::arg("job"))
            .def("job_position", [](const BT& self, size_t j) {
                     if (j >= self.jobs().size()) throw std::out_of_range("job");
                     return self.jobs()[j].position;
                 }, nb::arg("job"), "The index, among the last prepare() call's positions, of job j.")
            .def("job_hands", [](const BT& self, size_t j) {
                     if (j >= self.jobs().size()) throw std::out_of_range("job");
                     const auto& h = self.jobs()[j].hands;
                     size_t sh[2] = { h.size() / 110, 110 };
                     uint8_t* buf = new uint8_t[std::max<size_t>(1, h.size())];
                     std::copy(h.begin(), h.end(), buf);
                     nb::capsule own(buf, [](void* p) noexcept { delete[] static_cast<uint8_t*>(p); });
                     return nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>>(buf, 2, sh, own);
                 }, nb::arg("job"))
            .def("rows_patch", [](const BT& self, uint32_t features) {
                     if (features & ~ts::obs_features::ALL) throw std::invalid_argument("unknown obs_features bit");
                     // Every job's recorded decisions as one block each: the decision's own observation from
                     // the opponent's side, its hidden pool then, the cards departed since, its job, the move,
                     // and each hand's legal mask bit-packed (np.packbits order) -- the device builds the rows.
                     const auto& jobs = self.jobs();
                     const size_t N = self.particles();
                     const size_t W = ts::OBS_SIZE_V23 + ts::obs_features::extra_width(features);
                     size_t R = 0;
                     for (const auto& j : jobs) R += j.decisions.size();
                     const size_t PB = (ts::FLAT_ACTION_SPACE_SIZE + 7) / 8;
                     // Owned until the capsules take them at the end, so a throw on the way frees them.
                     auto bases_p = std::make_unique<float[]>(std::max<size_t>(1, R * W));
                     auto pools_p = std::make_unique<uint8_t[]>(std::max<size_t>(1, R * 110));
                     auto lefts_p = std::make_unique<uint8_t[]>(std::max<size_t>(1, R * 110));
                     auto job_of_p = std::make_unique<int64_t[]>(std::max<size_t>(1, R));
                     auto acts_p = std::make_unique<int64_t[]>(std::max<size_t>(1, R));
                     auto hands_p = std::make_unique<uint8_t[]>(std::max<size_t>(1, jobs.size() * N * 110));
                     auto packed_p = std::make_unique<uint8_t[]>(std::max<size_t>(1, R * N * PB));
                     float* bases = bases_p.get();
                     uint8_t* pools = pools_p.get();
                     uint8_t* lefts = lefts_p.get();
                     int64_t* job_of = job_of_p.get();
                     int64_t* acts = acts_p.get();
                     uint8_t* hands = hands_p.get();
                     uint8_t* packed = packed_p.get();
                     {
                         nb::gil_scoped_release release;
                         size_t r = 0;
                         std::vector<uint8_t> held(N * 110), masks(N * ts::FLAT_ACTION_SPACE_SIZE);
                         for (size_t ji = 0; ji < jobs.size(); ++ji) {
                             const auto& j = jobs[ji];
                             std::copy(j.hands.begin(), j.hands.end(), hands + ji * N * 110);
                             const ts::Player opp = j.me == ts::Player::US ? ts::Player::USSR : ts::Player::US;
                             const uint8_t ou = static_cast<uint8_t>(opp == ts::Player::US ? ts::CardLocation::HAND_US_UNKNOWN
                                                                                            : ts::CardLocation::HAND_USSR_UNKNOWN);
                             for (size_t d = 0; d < j.decisions.size(); ++d, ++r) {
                                 const auto& dec = self.decision(ji, d);
                                 ts::extract_observation_features(dec.state, opp, features, bases + r * W);
                                 for (size_t c = 0; c < 110; ++c) {
                                     const uint8_t l = dec.locs[c + 1];
                                     pools[r * 110 + c] = (l == static_cast<uint8_t>(ts::CardLocation::DRAW_DECK) || l == ou) ? 1 : 0;
                                     lefts[r * 110 + c] = j.lefts[d][c];
                                 }
                                 job_of[r] = static_cast<int64_t>(ji);
                                 acts[r] = dec.action;
                                 for (size_t k = 0; k < N; ++k)
                                     for (size_t c = 0; c < 110; ++c)
                                         held[k * 110 + c] = static_cast<uint8_t>(j.hands[k * 110 + c] | j.lefts[d][c]);
                                 ts::rollout::hypothesis_masks(dec.state, j.me, held.data(), N, masks.data());
                                 uint8_t* out = packed + r * N * PB;
                                 std::fill(out, out + N * PB, 0);
                                 for (size_t k = 0; k < N; ++k)
                                     for (size_t a = 0; a < ts::FLAT_ACTION_SPACE_SIZE; ++a)
                                         if (masks[k * ts::FLAT_ACTION_SPACE_SIZE + a])
                                             out[k * PB + a / 8] |= static_cast<uint8_t>(0x80u >> (a % 8));
                             }
                         }
                     }
                     auto own_f = [](std::unique_ptr<float[]>& p) { return nb::capsule(p.release(), [](void* q) noexcept { delete[] static_cast<float*>(q); }); };
                     auto own_u = [](std::unique_ptr<uint8_t[]>& p) { return nb::capsule(p.release(), [](void* q) noexcept { delete[] static_cast<uint8_t*>(q); }); };
                     auto own_i = [](std::unique_ptr<int64_t[]>& p) { return nb::capsule(p.release(), [](void* q) noexcept { delete[] static_cast<int64_t*>(q); }); };
                     size_t s_b[2] = { R, W }, s_p[2] = { R, 110 }, s_r[1] = { R }, s_h[3] = { jobs.size(), N, 110 },
                            s_m[3] = { R, N, PB };
                     return nb::make_tuple(
                         nb::ndarray<nb::numpy, float, nb::ndim<2>>(bases, 2, s_b, own_f(bases_p)),
                         nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>>(pools, 2, s_p, own_u(pools_p)),
                         nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>>(lefts, 2, s_p, own_u(lefts_p)),
                         nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(job_of, 1, s_r, own_i(job_of_p)),
                         nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(acts, 1, s_r, own_i(acts_p)),
                         nb::ndarray<nb::numpy, uint8_t, nb::ndim<3>>(hands, 3, s_h, own_u(hands_p)),
                         nb::ndarray<nb::numpy, uint8_t, nb::ndim<3>>(packed, 3, s_m, own_u(packed_p)));
                 }, nb::arg("features") = 0u,
                 "(bases R x W, pools R x 110, lefts R x 110, job_of R, actions R, hands J x N x 110, packed masks "
                 "R x N x 28): every job's recorded decisions, for the caller to build the rows on its device.")
            .def("set_log_likelihoods", [](BT& self, nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu> lp) {
                     if (lp.shape(0) != ts::belief::kTemps || lp.shape(2) != self.particles())
                         throw std::invalid_argument("log-likelihoods must be temperatures x blocks x particles");
                     size_t R = 0;
                     for (const auto& j : self.jobs()) R += j.decisions.size();
                     if (lp.shape(1) != R) throw std::invalid_argument("one block per recorded decision of every job");
                     if (const char* err = self.set_log_likelihoods(lp.data(), R)) throw nb::value_error(err);
                 }, nb::arg("log_likelihoods"))
            .def("worlds", [](const BT& self, size_t p, size_t n) -> nb::object {
                     uint8_t* buf = new uint8_t[std::max<size_t>(1, n * 110)];
                     if (!self.worlds(p, n, buf)) { delete[] buf; return nb::none(); }
                     size_t sh[2] = { n, 110 };
                     nb::capsule own(buf, [](void* q) noexcept { delete[] static_cast<uint8_t*>(q); });
                     return nb::cast(nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>>(buf, 2, sh, own));
                 }, nb::arg("position"), nb::arg("n"),
                 "n hands (n x 110 uint8) resampled from the prepared position's belief, or None where it has none.")
            .def("temperature_weights", [](const BT& self, size_t p) {
                     const auto w = self.temperature_weights(p);
                     return std::vector<float>(w.begin(), w.end());
                 }, nb::arg("position"));
    }
    {
        using RB = ts::rollout::RolloutBatch;
        auto arrays = [](size_t n, size_t width) {
            size_t so[2] = { n, width }, sm[2] = { n, ts::FLAT_ACTION_SPACE_SIZE };
            float* obs = new float[std::max<size_t>(1, n * width)];
            uint8_t* masks = new uint8_t[std::max<size_t>(1, n * ts::FLAT_ACTION_SPACE_SIZE)];
            nb::capsule own_o(obs, [](void* p) noexcept { delete[] static_cast<float*>(p); });
            nb::capsule own_m(masks, [](void* p) noexcept { delete[] static_cast<uint8_t*>(p); });
            return std::make_tuple(obs, masks,
                                   nb::ndarray<nb::numpy, float, nb::ndim<2>>(obs, 2, so, own_o),
                                   nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>>(masks, 2, sm, own_m));
        };
        using U8Rows = nb::ndarray<uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
        auto codes_fill = [](RB& self, ts::labels::ObsCodebook& book, U8Rows codes, U8Rows masks, size_t chunk,
                             int64_t side_slot, bool leaves) {
            const size_t rows = leaves ? self.leaves_pending() : self.live();
            if (codes.shape(0) < rows || codes.shape(1) != self.obs_width())
                throw std::invalid_argument("fill_*_codes: codes must be (at least the rows listed, obs_width) uint8");
            if (masks.shape(0) < rows || masks.shape(1) != ts::FLAT_ACTION_SPACE_SIZE)
                throw std::invalid_argument("fill_*_codes: masks must be (at least the rows listed, action space) uint8");
            if (side_slot >= static_cast<int64_t>(self.obs_width()))
                throw std::invalid_argument("fill_*_codes: side_slot is outside the observation");
            std::vector<uint32_t> us_rows;
            size_t n;
            {
                nb::gil_scoped_release release;
                n = leaves ? ts::labels::rollout_fill_leaves_codes(self, book, chunk, side_slot, codes.data(),
                                                                   masks.data(), us_rows)
                           : ts::labels::rollout_fill_live_codes(self, book, chunk, side_slot, codes.data(),
                                                                 masks.data(), us_rows);
            }
            if (n == SIZE_MAX)
                throw std::runtime_error("fill_*_codes: more than 256 distinct observation values in the codebook");
            if (n == SIZE_MAX - 1)
                throw std::runtime_error("fill_*_codes: a row's observation at side_slot disagrees with the side it "
                                         "was listed under");
            return std::make_pair(n, us_rows);
        };
        nb::class_<RB>(m, "RolloutBatch",
            "The rollout root's playouts for one or more decisions: the sampled worlds of each "
            "candidate move, their greedy playouts to a horizon of action-round boundaries (stop="
            "'boundaries', the default), to the end of the decision's turn ('turn'), or to the later of "
            "the two ('later'), and the "
            "leaves the critic reads. The network is the caller's: fill_live() -> logits -> step(), "
            "until all_done(); fill_leaves() -> critic -> set_leaf_values(); then values(). "
            "Written once for the Python searcher and the browser (bindings/rollout_batch.hpp).")
            .def("__init__", [](RB* self, int horizon, bool shared_dice, bool guard, uint32_t features,
                                uint64_t seed, const std::string& stop, const std::string& leaf, bool keyed, bool oracle,
                                bool aligned, bool box4, bool keyed2, bool keyedsym, bool keyedev) {
                     if (keyed2 && keyedsym) throw std::invalid_argument("keyed2 and keyedsym are exclusive packings");
                     if (keyedev && (keyed2 || keyedsym))
                         throw std::invalid_argument("keyedev is exclusive with keyed2 and keyedsym");
                     if (horizon < 0) throw std::invalid_argument("horizon must be >= 0");
                     if (features & ~ts::obs_features::ALL) throw std::invalid_argument("unknown obs_features bit");
                     ts::rollout::Stop s;
                     if (stop == "boundaries") s = ts::rollout::Stop::kBoundaries;
                     else if (stop == "turn") s = ts::rollout::Stop::kTurnEnd;
                     else if (stop == "later") s = ts::rollout::Stop::kLater;
                     else if (stop == "earlier") s = ts::rollout::Stop::kEarlier;
                     else if (stop == "predeal") s = ts::rollout::Stop::kPredeal;
                     else if (stop == "earlier_predeal") s = ts::rollout::Stop::kEarlierPredeal;
                     else throw std::invalid_argument("stop must be 'boundaries', 'turn', 'later', 'earlier', "
                                                      "'predeal' or 'earlier_predeal'");
                     ts::rollout::Leaf l;
                     if (leaf == "mover") l = ts::rollout::Leaf::kMover;
                     else if (leaf == "decider") l = ts::rollout::Leaf::kDecider;
                     else if (leaf == "own") l = ts::rollout::Leaf::kOwn;
                     else throw std::invalid_argument("leaf must be 'mover', 'decider' or 'own'");
                     new (self) RB(ts::rollout::Config{horizon, shared_dice, guard, features, s, l,
                                                       keyed || keyed2 || keyedsym || keyedev, oracle, aligned, box4,
                                                       keyed2, keyedsym, keyedev}, seed);
                 }, nb::arg("horizon") = 4, nb::arg("shared_dice") = true, nb::arg("guard") = true,
                 nb::arg("features") = 0u, nb::arg("seed") = 0ull, nb::arg("stop") = "boundaries",
                 nb::arg("leaf") = "mover", nb::arg("keyed") = false, nb::arg("oracle") = false,
                 nb::arg("aligned") = false, nb::arg("box4") = false, nb::arg("keyed2") = false,
                 nb::arg("keyedsym") = false, nb::arg("keyedev") = false)
            .def("add", [](RB& self, const ts::GameState& base, const std::vector<int>& candidates, size_t worlds,
                           std::optional<Hands> hands) {
                     std::vector<uint16_t> c;
                     for (int a : candidates) {
                         if (a < 0 || a >= static_cast<int>(ts::FLAT_ACTION_SPACE_SIZE))
                             throw std::invalid_argument("a candidate is outside the flat action space");
                         c.push_back(static_cast<uint16_t>(a));
                     }
                     if (hands && (hands->shape(0) != worlds || hands->shape(1) != 110))
                         throw std::invalid_argument("hands must be worlds x 110");
                     const uint8_t* h = hands ? hands->data() : nullptr;
                     size_t n;
                     {
                         nb::gil_scoped_release release;   // one searcher's engine work beside another's network
                         n = self.add(base, c.data(), c.size(), worlds, h);
                     }
                     if (n == 0 && self.last_error()[0]) throw std::invalid_argument(self.last_error());
                     return n;
                 }, nb::arg("base"), nb::arg("candidates"), nb::arg("worlds"), nb::arg("hands") = nb::none(),
                 "One decision: `base` with the mover's flat `candidates` (all legal there), in "
                 "`worlds` worlds. Returns the rows added -- len(candidates) times the worlds kept. "
                 "`hands` (uint8, worlds x 110), when given, is each world's opposing unknown hand "
                 "(a belief's worlds, ai/search/belief.py) instead of a random redeal.")
            .def("race", [](RB& self, size_t position, size_t worlds, std::optional<Hands> hands) {
                     if (hands && (hands->shape(0) != worlds || hands->shape(1) != 110))
                         throw std::invalid_argument("hands must be worlds x 110");
                     const uint8_t* h = hands ? hands->data() : nullptr;
                     size_t n;
                     {
                         nb::gil_scoped_release release;
                         n = self.race(position, worlds, h);
                     }
                     if (n == 0 && self.last_error()[0]) throw std::invalid_argument(self.last_error());
                     return n;
                 }, nb::arg("position"), nb::arg("worlds"), nb::arg("hands") = nb::none(),
                 "The second stage of a raced decision, once its rows are valued: every challenger "
                 "whose paired lead over candidate 0 is below 0 leaves the race, and `worlds` fresh "
                 "worlds are added for candidate 0 and the challengers left (none when none is). "
                 "Returns the rows added; `hands` as add's.")
            .def("in_race", [](const RB& self, size_t p, size_t c) {
                     if (p >= self.positions()) throw std::out_of_range("position");
                     return self.in_race(p, c);
                 }, nb::arg("position"), nb::arg("candidate"),
                 "Whether candidate `candidate` (an index into the position's list) is still in the race.")
            .def("positions", &RB::positions)
            .def("mover", [](const RB& self, size_t p) {
                     if (p >= self.positions()) throw std::out_of_range("position");
                     return self.mover(p);
                 }, nb::arg("position"))
            .def("worlds_used", [](const RB& self, size_t p) {
                     if (p >= self.positions()) throw std::out_of_range("position");
                     return self.worlds_used(p);
                 }, nb::arg("position"))
            .def("rows", &RB::rows)
            .def("live", &RB::live)
            .def("leaves_pending", &RB::leaves_pending, "Rows at their stop still waiting for a leaf value: what the "
                 "next fill_leaves lists.")
            .def("all_done", &RB::all_done)
            .def("obs_width", &RB::obs_width)
            .def("refused", &RB::refused)
            .def("fill_live", [arrays](RB& self) {
                     auto [obs, masks, o, mk] = arrays(self.live(), self.obs_width());
                     {
                         nb::gil_scoped_release release;
                         self.fill_live(obs, masks);
                     }
                     return nb::make_tuple(o, mk);
                 }, "(observations, masks) of the live rows, each row from its acting side, in the "
                    "order step() expects.")
            .def("fill_live_codes", [codes_fill](RB& self, ts::labels::ObsCodebook& book, U8Rows codes, U8Rows masks,
                                                 size_t chunk, int64_t side_slot) {
                     return codes_fill(self, book, codes, masks, chunk, side_slot, false);
                 }, nb::arg("book"), nb::arg("codes"), nb::arg("masks"), nb::arg("chunk") = 0,
                 nb::arg("side_slot") = -1,
                 "fill_live with each observation float written as its one-byte code in `book` (exact: "
                 "book.values()[codes] is fill_live's observation), into the caller's buffers (rows >= live()). "
                 "With `chunk` > 0 each run of `chunk` listed rows has its US rows first, then the USSR rows, each "
                 "part in fill_live's order -- a side-split network's split -- and step() reads the logits in this "
                 "order. Returns (rows, each chunk's US rows). `side_slot` >= 0 checks each row's observation there "
                 "(I_AM_US) against its listing.")
            .def("list_live", [](RB& self, size_t chunk) {
                     std::vector<uint32_t> us_rows;
                     const size_t n = ts::labels::rollout_list_live(self, chunk, us_rows);
                     return std::make_pair(n, us_rows);
                 }, nb::arg("chunk") = 0,
                 "fill_live_codes' listing alone: (rows, each chunk's US rows). Fill it with fill_listed_codes, a "
                 "range at a time, step it with step_range, and end it with finish_step.")
            .def("fill_listed_codes", [](RB& self, ts::labels::ObsCodebook& book, U8Rows codes, U8Rows masks,
                                         size_t lo, size_t hi, size_t chunk, const std::vector<uint32_t>& us_rows,
                                         int64_t side_slot) {
                     if (lo > hi || hi > self.listed())
                         throw std::invalid_argument("fill_listed_codes: rows [lo, hi) must be in the listing");
                     if (codes.shape(0) < hi || codes.shape(1) != self.obs_width())
                         throw std::invalid_argument("fill_listed_codes: codes must be (at least hi, obs_width) uint8");
                     if (masks.shape(0) < hi || masks.shape(1) != ts::FLAT_ACTION_SPACE_SIZE)
                         throw std::invalid_argument("fill_listed_codes: masks must be (at least hi, action space) uint8");
                     if (side_slot >= static_cast<int64_t>(self.obs_width()))
                         throw std::invalid_argument("fill_listed_codes: side_slot is outside the observation");
                     if (side_slot >= 0 && chunk && us_rows.size() != (self.listed() + chunk - 1) / chunk)
                         throw std::invalid_argument("fill_listed_codes: us_rows must be list_live's");
                     size_t n;
                     {
                         nb::gil_scoped_release release;
                         n = ts::labels::rollout_fill_listed_codes(self, book, chunk, side_slot, us_rows, lo, hi,
                                                                   codes.data(), masks.data());
                     }
                     if (n == SIZE_MAX)
                         throw std::runtime_error("fill_listed_codes: more than 256 distinct observation values in the codebook");
                     if (n == SIZE_MAX - 1)
                         throw std::runtime_error("fill_listed_codes: a row's observation at side_slot disagrees with "
                                                  "the side it was listed under");
                 }, nb::arg("book"), nb::arg("codes"), nb::arg("masks"), nb::arg("lo"), nb::arg("hi"),
                 nb::arg("chunk") = 0, nb::arg("us_rows") = std::vector<uint32_t>{}, nb::arg("side_slot") = -1,
                 "Rows [lo, hi) of list_live's listing as fill_live_codes writes them, into the buffers' rows "
                 "[lo, hi); `chunk` and `us_rows` are the listing's (for the side check).")
            .def("step_range", [](RB& self, nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> logits,
                                  size_t lo) {
                     const size_t hi = lo + logits.shape(0);
                     if (hi > self.listed() || logits.shape(1) != ts::FLAT_ACTION_SPACE_SIZE)
                         throw std::invalid_argument("step_range: logits must be (rows from lo in the listing, action space)");
                     require_no_nan(logits.data(), logits.size(), "step_range: logits");
                     const float* lg = logits.data();
                     nb::gil_scoped_release release;
                     self.step_range(lg, lo, hi);
                 }, nb::arg("logits"), nb::arg("lo"),
                 "step() for listed rows [lo, lo + len(logits)) alone; the listing stays until finish_step().")
            .def("fill_listed", [](RB& self, nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu> obs,
                                   U8Rows masks, size_t lo, size_t hi) {
                     if (lo > hi || hi > self.listed())
                         throw std::invalid_argument("fill_listed: rows [lo, hi) must be in the listing");
                     if (obs.shape(0) < hi - lo || obs.shape(1) != self.obs_width())
                         throw std::invalid_argument("fill_listed: obs must be (at least hi - lo, obs_width) float32");
                     if (masks.shape(0) < hi - lo || masks.shape(1) != ts::FLAT_ACTION_SPACE_SIZE)
                         throw std::invalid_argument("fill_listed: masks must be (at least hi - lo, action space) uint8");
                     nb::gil_scoped_release release;
                     self.fill_listed(obs.data(), masks.data(), lo, hi);
                 }, nb::arg("obs"), nb::arg("masks"), nb::arg("lo"), nb::arg("hi"),
                 "fill_live's observations and masks of list_live's rows [lo, hi), into the buffers' rows [0, hi - lo) "
                 "(the rollout root's plies, when a chunk's values overflow a codebook).")
            .def("finish_step", &RB::finish_step, "End the listing step_range stepped (step() does it itself).")
            .def("fill_leaves_codes", [codes_fill](RB& self, ts::labels::ObsCodebook& book, U8Rows codes,
                                                   U8Rows masks, size_t chunk, int64_t side_slot) {
                     return codes_fill(self, book, codes, masks, chunk, side_slot, true);
                 }, nb::arg("book"), nb::arg("codes"), nb::arg("masks"), nb::arg("chunk") = 0,
                 nb::arg("side_slot") = -1,
                 "fill_leaves as fill_live_codes is fill_live: the leaves' observations (each from its leaf side) as "
                 "codes, listed by side per chunk; set_leaf_values() reads the values in this order.")
            .def("step", [](RB& self, nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> logits) {
                     if (logits.shape(0) != self.listed() || logits.shape(1) != ts::FLAT_ACTION_SPACE_SIZE)
                         throw std::invalid_argument("step: logits must be (rows of the last fill_live, action space)");
                     require_no_nan(logits.data(), logits.size(), "step: logits");
                     const float* lg = logits.data();
                     nb::gil_scoped_release release;
                     self.step(lg);
                 }, nb::arg("logits"),
                 "Advance the rows the last fill_live listed by the masked argmax of each logits row.")
            .def("fill_leaves", [arrays](RB& self) {
                     auto [obs, masks, o, mk] = arrays(self.leaves_pending(), self.obs_width());
                     {
                         nb::gil_scoped_release release;
                         self.fill_leaves(obs, masks);
                     }
                     return nb::make_tuple(o, mk);
                 }, "(observations, masks) of the rows at their horizon and not yet valued, each from "
                    "the MOVER's side, in the order set_leaf_values() expects.")
            .def("set_leaf_values", [](RB& self, nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu> v) {
                     if (v.shape(0) != self.leaves_listed())
                         throw std::invalid_argument("set_leaf_values: one value per row of the last fill_leaves");
                     require_no_nan(v.data(), v.size(), "set_leaf_values");
                     self.set_leaf_values(v.data());
                 }, nb::arg("values"))
            .def("values", [](const RB& self) {
                     size_t shape[1] = { self.rows() };
                     float* data = new float[std::max<size_t>(1, self.rows())];
                     self.values(data);
                     nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<float*>(p); });
                     return nb::ndarray<nb::numpy, float, nb::ndim<1>>(data, 1, shape, owner);
                 }, "Every row's value from its mover's side; NaN while live or unvalued.")
            .def("leaf_stop_counts", [](const RB& self) {
                     uint64_t c[3];
                     self.leaf_stop_counts(c);
                     return nb::make_tuple(c[0], c[1], c[2]);
                 }, "(leaves, non_decider, parts) over the rows valued as leaves so far: the leaves, those read from "
                    "a side that is not the leaf's decider, and those of them whose global 86 (ALLOW_EARLY_STOP) the "
                    "decider reads as 1 -- the leaves whose observation OBS_FEATURE_LEAKY_STOP changes (owner, "
                    "2026-12-15). A diagnostic.")
            .def("row_position", [](const RB& self) { std::vector<int> v; for (size_t r = 0; r < self.rows(); ++r) v.push_back(static_cast<int>(self.row(r).position)); return v; })
            .def("row_world", [](const RB& self) { std::vector<int> v; for (size_t r = 0; r < self.rows(); ++r) v.push_back(self.row(r).world); return v; })
            .def("row_candidate", [](const RB& self) { std::vector<int> v; for (size_t r = 0; r < self.rows(); ++r) v.push_back(self.row(r).candidate); return v; })
            .def("row_done", [](const RB& self) { std::vector<bool> v; for (size_t r = 0; r < self.rows(); ++r) v.push_back(self.row(r).done); return v; })
            .def("row_terminal", [](const RB& self) { std::vector<bool> v; for (size_t r = 0; r < self.rows(); ++r) v.push_back(self.row(r).terminal); return v; })
            .def("row_crossed", [](const RB& self) { std::vector<int> v; for (size_t r = 0; r < self.rows(); ++r) v.push_back(self.row(r).crossed); return v; })
            .def("row_state", [](const RB& self, size_t r) -> ts::GameState {
                     if (r >= self.rows()) throw std::out_of_range("row");
                     return self.row(r).state;
                 }, nb::arg("row"), "A copy of the row's position, for tests.");

        // The root's choice (bindings/rollout_batch.hpp), the same code the page runs.
        auto rule_of = [](const std::string& text) {
            ts::rollout::Rule rule;
            if (!ts::rollout::parse_rule(text.c_str(), rule))
                throw std::invalid_argument("unknown rule '" + text + "': argmax, z<x> or kl<t>");
            return rule;
        };
        m.def("rollout_parse_rule", [rule_of](const std::string& text) {
                  const ts::rollout::Rule r = rule_of(text);
                  const char* kind = r.kind == ts::rollout::Rule::ARGMAX ? "argmax" : r.kind == ts::rollout::Rule::Z ? "z" : "kl";
                  return std::make_pair(std::string(kind), r.param);
              }, nb::arg("rule"), "(kind, parameter) of a rollout rule -- argmax, z<x> or kl<t>; ValueError otherwise.");
        m.def("rollout_candidates",
              [](nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu> logits,
                 nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> mask, size_t k) {
                  if (logits.shape(0) != ts::FLAT_ACTION_SPACE_SIZE || mask.shape(0) != ts::FLAT_ACTION_SPACE_SIZE)
                      throw std::invalid_argument("rollout_candidates: logits and mask are over the flat action space");
                  require_no_nan(logits.data(), logits.size(), "rollout_candidates: logits");
                  std::vector<uint16_t> out(k);
                  const size_t n = ts::rollout::top_candidates(logits.data(), mask.data(), k, out.data());
                  return std::vector<int>(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(n));
              }, nb::arg("logits"), nb::arg("mask"), nb::arg("k"),
              "The k most probable legal moves, best first (fewer where fewer are legal).");
        m.def("rollout_decide",
              [rule_of](const RB& batch, size_t position, const std::vector<int>& candidates,
                        nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu> logits,
                        nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> mask,
                        const std::string& rule) {
                  if (logits.shape(0) != ts::FLAT_ACTION_SPACE_SIZE || mask.shape(0) != ts::FLAT_ACTION_SPACE_SIZE)
                      throw std::invalid_argument("rollout_decide: logits and mask are over the flat action space");
                  require_no_nan(logits.data(), logits.size(), "rollout_decide: logits");
                  if (position >= batch.positions()) throw std::out_of_range("position");
                  std::vector<uint16_t> c;
                  for (int a : candidates) {
                      if (a < 0 || a >= static_cast<int>(ts::FLAT_ACTION_SPACE_SIZE))
                          throw std::invalid_argument("a candidate is outside the flat action space");
                      c.push_back(static_cast<uint16_t>(a));
                  }
                  const ts::rollout::Decision d = ts::rollout::decide(batch, position, c.data(), c.size(),
                                                                      logits.data(), mask.data(), rule_of(rule));
                  nb::dict out;
                  out["pick"] = static_cast<int>(d.pick);
                  out["worlds"] = static_cast<int>(d.worlds);
                  out["q"] = d.q;
                  out["lead"] = d.lead;
                  out["lead_se"] = d.lead_se;
                  return out;
              }, nb::arg("batch"), nb::arg("position"), nb::arg("candidates"), nb::arg("logits"), nb::arg("mask"),
              nb::arg("rule"),
              "One position's decision from a valued batch: {pick, worlds, q, lead, lead_se} -- each "
              "candidate's mean value from the mover's side, its paired lead over the network's own move "
              "(candidate 0) with the standard error, and the pick under `rule`.");
    }
    m.def("game_ending_reason", [](const ts::GameState& s) { return std::string(ts::state_json::ending_reason(s)); },
          nb::arg("state"),
          "Why a finished game ended: '20 VP', 'Europe Control', 'DEFCON 1 (own decision)', "
          "'DEFCON 1 (opponent decision)', 'DEFCON 1 (headline)' (a headlined Missile Envy's player lost "
          "while it resolved), 'held scoring card', 'final scoring' or 'wargames'. Shared with the browser "
          "workbench's engine; tools/lib/tournament_evaluator delegates to it.");
    m.def("state_from_save_json", &game_state_from_save_json, nb::arg("text"),
          "state_from_save_dict for the JSON text to_save_json writes (or any JSON of that "
          "shape). Raises ValueError for text that is not JSON or not a save.");


    // Flat Action Mask & Codec exports
    m.def("get_flat_action_mask", &flat_mask_array,
          nb::arg("state"), nb::arg("merged_influence") = false, nb::arg("macro_influence") = false);

    m.def("decode_flat_action", &checked_decode,
          "The MicroAction a flat index stands for here. Raises ValueError outside the space.");
    m.def("encode_micro_action", &checked_encode,
          "The flat index of a MicroAction. Raises ValueError for one no slot encodes.");

    // One layout, v2.3, 3824 floats -- so there is no `layout` argument to default wrongly.
    //
    // There used to be three, selected by name, defaulting to "legacy". A model reads fixed
    // slices at fixed offsets, so handing a v2.x network the 4293-float legacy vector did not
    // raise: it returned a number computed from the wrong floats. That happened four separate
    // times, once costing a published diagnostic. The argument is gone rather than re-defaulted.
    m.def("extract_observation", [](const ts::GameState& state, ts::Player perspective) {
        constexpr size_t n = ts::OBS_SIZE_V23;
        float* data = new float[n];
        ts::ObservationBufferV23 buf;
        ts::Observation::extract(state, perspective, &buf);
        std::memcpy(data, reinterpret_cast<const float*>(&buf), n * sizeof(float));
        size_t shape[1] = { n };
        nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<float*>(p); });
        return nb::ndarray<nb::numpy, float, nb::ndim<1>>(data, 1, shape, owner);
    }, nb::arg("state"), nb::arg("perspective"));

    // The view spec's observation half (owner, 2026-10-01): optional feature blocks appended to
    // the base layout. `features` has no default anywhere -- a caller names the set its model was
    // trained with (0 for the base) -- for the reason the old `layout` argument was removed.
    auto check_features = [](uint32_t features) {
        if (features & ~ts::obs_features::ALL)
            throw std::invalid_argument("unknown observation feature bits: " + std::to_string(features));
    };
    m.def("obs_size_for", [check_features](uint32_t features) {
        check_features(features);
        return static_cast<int>(ts::OBS_SIZE_V23 + ts::obs_features::extra_width(features));
    }, nb::arg("features"),
       "Observation width for a feature set: the base 3,824 plus each appended block.");
    m.def("extract_observation_features",
          [check_features](const ts::GameState& state, ts::Player perspective, uint32_t features) {
        check_features(features);
        const size_t n = ts::OBS_SIZE_V23 + ts::obs_features::extra_width(features);
        float* data = new float[n];
        ts::extract_observation_features(state, perspective, features, data);
        size_t shape[1] = { n };
        nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<float*>(p); });
        return nb::ndarray<nb::numpy, float, nb::ndim<1>>(data, 1, shape, owner);
    }, nb::arg("state"), nb::arg("perspective"), nb::arg("features"),
       "The base observation followed by the blocks `features` appends. features=0 is exactly "
       "extract_observation(state, perspective).");
    m.attr("OBS_FEATURE_OPS_BUDGET") = static_cast<uint32_t>(ts::obs_features::OPS_BUDGET);
    m.attr("OBS_FEATURE_HEADLINE_REVEAL") = static_cast<uint32_t>(ts::obs_features::HEADLINE_REVEAL);
    m.attr("OBS_FEATURE_OPP_EVENT_GATED") = static_cast<uint32_t>(ts::obs_features::OPP_EVENT_GATED);
    m.attr("OBS_FEATURE_CANONICAL_FIRST") = static_cast<uint32_t>(ts::obs_features::CANONICAL_FIRST);
    m.attr("OBS_FEATURE_CANONICAL_LAST") = static_cast<uint32_t>(ts::obs_features::CANONICAL_LAST);
    m.attr("OBS_FEATURE_CANONICAL_LEARNED") = static_cast<uint32_t>(ts::obs_features::CANONICAL_LEARNED);
    m.attr("OBS_FEATURE_PLACEMENT_LEGAL") = static_cast<uint32_t>(ts::obs_features::PLACEMENT_LEGAL);
    m.attr("OBS_FEATURE_PLACEMENT_ORDER") = static_cast<uint32_t>(ts::obs_features::PLACEMENT_ORDER);
    m.attr("OBS_FEATURE_OWN_EVENT_GATED") = static_cast<uint32_t>(ts::obs_features::OWN_EVENT_GATED);
    m.attr("OBS_FEATURE_ALWAYS_ASK_DISCARD") = static_cast<uint32_t>(ts::obs_features::ALWAYS_ASK_DISCARD);
    m.attr("OBS_FEATURE_UNCAPPED_DEFICIT") = static_cast<uint32_t>(ts::obs_features::UNCAPPED_DEFICIT);
    m.attr("OBS_FEATURE_HONEST_CONTEXT") = static_cast<uint32_t>(ts::obs_features::HONEST_CONTEXT);
    m.attr("OBS_FEATURE_RELATIVE_EFFECTS") = static_cast<uint32_t>(ts::obs_features::RELATIVE_EFFECTS);
    m.attr("OBS_FEATURE_LAST_PLAY") = static_cast<uint32_t>(ts::obs_features::LAST_PLAY);
    m.attr("OBS_FEATURE_OWN_KNOWN") = static_cast<uint32_t>(ts::obs_features::OWN_KNOWN);
    m.attr("OBS_FEATURE_COUP_LOSS_SLOT") = static_cast<uint32_t>(ts::obs_features::COUP_LOSS_SLOT);
    m.attr("OBS_FEATURE_TURN_RECORD") = static_cast<uint32_t>(ts::obs_features::TURN_RECORD);
    m.attr("OBS_FEATURE_LEAKY_STOP") = static_cast<uint32_t>(ts::obs_features::LEAKY_STOP);
    m.attr("OBS_TURN_RECORD_WIDTH") = static_cast<int>(ts::obs_features::TURN_RECORD_WIDTH);
    m.attr("OBS_TURN_RECORD_FIELDS") = static_cast<int>(ts::obs_features::TURN_RECORD_FIELDS);
    m.attr("TURN_RECORD_CAPACITY") = static_cast<int>(ts::TurnRecord::CAPACITY);
    m.attr("TURN_RECORD_INFLUENCE_CAP") = static_cast<int>(ts::turn_record::INFLUENCE_CAP);
    m.def("turn_record_overflow_drops", []() { return static_cast<uint64_t>(ts::turn_record::overflow_drops.load()); },
          "P65: entries dropped by a full turn record, process-wide (a diagnostic).");
    //: P59: the LAST_PLAY block's width and layout (ts::obs_features::LAST_PLAY_*), offsets inside the block.
    m.attr("OBS_LAST_PLAY_WIDTH") = static_cast<int>(ts::obs_features::LAST_PLAY_WIDTH);
    m.attr("OBS_LAST_PLAY_OPP_DELTA") = static_cast<int>(ts::obs_features::LAST_PLAY_OPP_DELTA);
    m.attr("OBS_LAST_PLAY_MY_DELTA") = static_cast<int>(ts::obs_features::LAST_PLAY_MY_DELTA);
    m.attr("OBS_LAST_PLAY_USE") = static_cast<int>(ts::obs_features::LAST_PLAY_USE);
    m.attr("OBS_LAST_PLAY_OPS") = static_cast<int>(ts::obs_features::LAST_PLAY_OPS);
    m.attr("OBS_LAST_PLAY_WHOSE_EVENT") = static_cast<int>(ts::obs_features::LAST_PLAY_WHOSE_EVENT);
    m.attr("OBS_LAST_PLAY_THIS_TURN") = static_cast<int>(ts::obs_features::LAST_PLAY_THIS_TURN);
    {
        // RELATIVE_EFFECTS' mirrored effect bits, (the US's, the USSR's): global slot 12 + bit. A branch into the bit
        // swaps the USSR network's input columns of each pair (ai.training.generic_trainer).
        nb::list pairs;
        for (const auto& [a, b] : ts::obs_features::RELATIVE_EFFECT_PAIRS) pairs.append(nb::make_tuple(int(a), int(b)));
        m.attr("OBS_RELATIVE_EFFECT_PAIRS") = pairs;
        m.attr("OBS_RELATIVE_ATTEMPT_BITS") = nb::make_tuple(int(ts::obs_features::RELATIVE_ATTEMPT_1),
                                                             int(ts::obs_features::RELATIVE_ATTEMPT_2));
        m.attr("OBS_GLOBAL_EFFECT_BITS") = static_cast<int>(ts::obs_features::GLOBAL_EFFECT_BITS);
    }
    m.attr("OBS_FEATURES_RULES") = static_cast<uint32_t>(ts::obs_features::RULES);
    m.attr("PLAY_USE_NONE") = static_cast<int>(ts::PlayUse::NONE);
    m.attr("PLAY_USE_EVENT") = static_cast<int>(ts::PlayUse::EVENT);
    m.attr("PLAY_USE_INFLUENCE") = static_cast<int>(ts::PlayUse::INFLUENCE);
    m.attr("PLAY_USE_COUP") = static_cast<int>(ts::PlayUse::COUP);
    m.attr("PLAY_USE_REALIGN") = static_cast<int>(ts::PlayUse::REALIGN);
    m.attr("PLAY_USE_SPACE") = static_cast<int>(ts::PlayUse::SPACE);
    m.attr("OBS_FEATURES_PERSON_RULES") = static_cast<uint32_t>(ts::obs_features::PERSON_RULES);
    m.attr("OBS_FEATURES_ALL") = static_cast<uint32_t>(ts::obs_features::ALL);

    m.attr("OBS_FLAG_STAGED_CARDS") = static_cast<uint32_t>(ts::obs_flags::STAGED_CARDS);

    m.attr("OBS_SIZE_V23") = static_cast<int>(ts::OBS_SIZE_V23);
    //: The width under a name that carries no version. There is one layout, and code saying
    //: OBS_SIZE cannot be misread as choosing between several.
    m.attr("OBS_SIZE") = static_cast<int>(ts::OBS_SIZE_V23);
    //: The base layout's blocks and the named slots Python reads, so no module re-derives them: 84 board rows of
    //: OBS_BOARD_FEATURES, 110 card rows of OBS_CARD_FEATURES, then the global block at OBS_GLOBAL_OFFSET (its
    //: decision context from OBS_GLOBAL_CONTEXT). Literal global slots the engine does not name are pinned against
    //: observations by tests/bindings/test_obs_slot_constants.py.
    m.attr("OBS_BOARD_FEATURES") = static_cast<int>(ts::V23_BOARD_FEATURES);
    m.attr("OBS_CARD_FEATURES") = static_cast<int>(ts::card_slots::V23_FEATURES);
    m.attr("OBS_GLOBAL_OFFSET") = static_cast<int>(84 * ts::V23_BOARD_FEATURES + 110 * ts::card_slots::V23_FEATURES);
    m.attr("OBS_GLOBAL_CONTEXT") = static_cast<int>(ts::ctx_slots::BASE);
    m.attr("OBS_CARD_MY_HAND") = static_cast<int>(ts::card_slots::MY_HAND);
    m.attr("OBS_CARD_ACTIVE") = static_cast<int>(ts::card_slots::ACTIVE_CARD);

    //: The flat action space's slots (ts::flat_slots), so Python reads them instead of keeping
    //: a copy (bindings/action_encoder.py).
    m.attr("FLAT_ACTION_SPACE_SIZE") = static_cast<int>(ts::flat_slots::SIZE);
    m.attr("FLAT_CARD") = static_cast<int>(ts::flat_slots::CARD);
    m.attr("FLAT_RESOLUTION") = static_cast<int>(ts::flat_slots::RESOLUTION);
    m.attr("FLAT_OP_MODE") = static_cast<int>(ts::flat_slots::OP_MODE);
    m.attr("FLAT_ROLL_DIE") = static_cast<int>(ts::flat_slots::ROLL_DIE);
    m.attr("FLAT_NODE") = static_cast<int>(ts::flat_slots::NODE);
    m.attr("FLAT_BRANCH") = static_cast<int>(ts::flat_slots::BRANCH);
    m.attr("FLAT_CONFIRM_DONE") = static_cast<int>(ts::flat_slots::CONFIRM_DONE);
    //: The MicroAction flag that closes a node (action_flags::CONFIRM_DONE), for callers that build a MicroAction.
    m.attr("ACTION_FLAG_CONFIRM_DONE") = static_cast<int>(ts::action_flags::CONFIRM_DONE);
    m.attr("FLAT_DEFCON_VALUE") = static_cast<int>(ts::flat_slots::DEFCON_VALUE);
    m.attr("FLAT_REGION") = static_cast<int>(ts::flat_slots::REGION);
    m.attr("FLAT_BASE_SIZE") = static_cast<int>(ts::flat_slots::BASE_SIZE);
    m.attr("FLAT_MACRO_NODE") = static_cast<int>(ts::flat_slots::MACRO_NODE);

    //: Which compiler built this extension, e.g. "clang 21.1.8". The engine is built with clang
    //: (root CMakeLists.txt); tests/bindings/test_build_toolchain.py checks the module actually
    //: imported, which is the one a stale build directory can quietly get wrong.
#if defined(__clang__)
    m.attr("BUILD_COMPILER") = std::string("clang ") + __clang_version__;
#elif defined(__GNUC__)
    m.attr("BUILD_COMPILER") = std::string("gcc ") + __VERSION__;
#else
    m.attr("BUILD_COMPILER") = std::string("unknown");
#endif

    m.def("gae_per_player", [](nb::ndarray<const int8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> players,
                               nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> dones,
                               nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> rewards,
                               nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> values,
                               nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu> last_v_us,
                               nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu> last_v_ussr,
                               float gamma, float lam,
                               nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> u,
                               nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> post,
                               nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu> lam_opp,
                               nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> extra,
                               nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> ntgt,
                               nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu> side_rewards,
                               nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> moment_boot,
                               nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu> adv,
                               nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu> ret,
                               nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu> nadv,
                               std::optional<nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu>> cut_boot) {
              const int64_t T = static_cast<int64_t>(players.shape(0)), N = static_cast<int64_t>(players.shape(1));
              const bool node = u.shape(0) == static_cast<size_t>(T);
              const int8_t* P = players.data(); const uint8_t* D = dones.data(); const float* Rw = rewards.data();
              const float* V = values.data(); const float* LVU = last_v_us.data(); const float* LVR = last_v_ussr.data();
              const float* U = node ? u.data() : nullptr;
              const float* PO = node ? post.data() : nullptr; const float* LO = node ? lam_opp.data() : nullptr;
              const float* EX = node ? extra.data() : nullptr; const float* NT = node ? ntgt.data() : nullptr;
              float* A = adv.data(); float* RT = ret.data(); float* NA = nadv.data();
              // P57 (owner, 2026-11-27): per-side rewards (2, T, N), each side's own reward in its own frame, in place of
              // the zero-sum mover-frame `rewards`; (0, 0, 0) for none. moment_boot (2, N): the side's bootstrap past the
              // buffer is the value of a captured moment of its own last decision, which already holds that decision's
              // step reward and every later one -- they are not added again; (0, 0) for none.
              const bool per_side = side_rewards.shape(0) == 2;
              if (per_side && (side_rewards.shape(1) != static_cast<size_t>(T) || side_rewards.shape(2) != static_cast<size_t>(N)))
                  throw std::invalid_argument("gae_per_player: side_rewards must be (2, T, N) or (0, 0, 0)");
              const bool boot = moment_boot.shape(0) == 2;
              if (boot && moment_boot.shape(1) != static_cast<size_t>(N))
                  throw std::invalid_argument("gae_per_player: moment_boot must be (2, N) or (0, 0)");
              const float* SR = per_side ? side_rewards.data() : nullptr;
              const uint8_t* MB = boot ? moment_boot.data() : nullptr;
              // P64 3c (--explore-cut, owner 2026-12-08): cut_boot (2, T, N), each side's bootstrap in its own frame at a
              // cut row -- the step whose move ends a turn -- and NaN elsewhere. At a cut row, as at
              // a done, both sides' carried state is dropped before the row (its own reward kept), but each side's chain
              // then continues from its cut_boot value instead of from nothing. None (the default): no cut.
              if (cut_boot && (cut_boot->shape(0) != 2 || cut_boot->shape(1) != static_cast<size_t>(T)
                               || cut_boot->shape(2) != static_cast<size_t>(N)))
                  throw std::invalid_argument("gae_per_player: cut_boot must be (2, T, N) or None");
              const float* CB = cut_boot ? cut_boot->data() : nullptr;
              nb::gil_scoped_release release;
              gomp_parallel_for(N, [&](int64_t e) {
                  // Each env's own backward pass; per player q (0: US +1, 1: USSR -1) the advantage (plain and node
                  // chains), value and rewards at q's next own decision, and the gap -- RolloutBuffer._gae_per_player_both.
                  float cA[2] = {0, 0}, cAn[2] = {0, 0}, cV[2], cR[2] = {0, 0}, gap[2] = {0, 0};
                  bool has[2] = {true, true};
                  // q's rewards are inside its bootstrap until its own last decision (inclusive) or a cut.
                  bool skip[2] = {MB != nullptr && MB[e] != 0, MB != nullptr && MB[N + e] != 0};
                  cV[0] = LVU[e]; cV[1] = LVR[e];
                  for (int64_t t = T - 1; t >= 0; --t) {
                      const int64_t i = t * N + e;
                      if (D[i]) { for (int q = 0; q < 2; ++q) { cA[q] = cAn[q] = cV[q] = cR[q] = gap[q] = 0.0f; has[q] = false; skip[q] = false; } }
                      else if (CB != nullptr && std::isfinite(CB[i])) {
                          for (int q = 0; q < 2; ++q) {
                              cA[q] = cAn[q] = cR[q] = gap[q] = 0.0f;
                              cV[q] = CB[static_cast<int64_t>(q) * T * N + i]; has[q] = true; skip[q] = false;
                          }
                      }
                      const float r_t = Rw[i] * static_cast<float>(P[i]);
                      const float v_t = V[i];
                      for (int q = 0; q < 2; ++q) {
                          const float sq = q == 0 ? 1.0f : -1.0f;
                          // A reward paid to q at any step (its own, the opponent's, the end) joins q's open transition.
                          const float r_q = SR != nullptr ? SR[static_cast<int64_t>(q) * T * N + i] : r_t * sq;
                          if (!skip[q]) cR[q] = cR[q] + r_q;
                          gap[q] = gap[q] + 1.0f;
                          if (static_cast<float>(P[i]) != sq) continue;
                          const float disc = std::pow(gamma, gap[q]);
                          const float carry = has[q] ? 1.0f : 0.0f;
                          const float target = cR[q] + disc * cV[q] * carry;
                          const float a = target - v_t + disc * lam * cA[q] * carry;
                          A[i] = a; RT[i] = a + v_t; cA[q] = a;
                          if (node) {
                              float an = target - v_t + disc * lam * cAn[q] * carry;
                              const float ut = U[i], pt = PO[i];
                              if (std::isfinite(ut)) {
                                  // Each roll's own luck left out: the first roll's after-value (or the next node's
                                  // target), plus the later rolls' (after - average), a later roll with no after-row
                                  // counting the target (node_tensors).
                                  const float po = (std::isfinite(pt) ? pt : target) + EX[i] + NT[i] * target;
                                  an = (ut - v_t) + LO[e] * ((target - po) + disc * lam * cAn[q] * carry);
                              }
                              NA[i] = an; cAn[q] = an;
                          }
                          cV[q] = v_t; cR[q] = 0.0f; gap[q] = 0.0f; has[q] = true; skip[q] = false;
                      }
                  }
              });
          }, nb::arg("players"), nb::arg("dones"), nb::arg("rewards"), nb::arg("values"), nb::arg("last_v_us"),
          nb::arg("last_v_ussr"), nb::arg("gamma"), nb::arg("lam"), nb::arg("u"), nb::arg("post"), nb::arg("lam_opp"),
          nb::arg("extra"), nb::arg("ntgt"), nb::arg("side_rewards"), nb::arg("moment_boot"), nb::arg("adv"),
          nb::arg("ret"), nb::arg("nadv"), nb::arg("cut_boot") = nb::none(),
          "Per-player GAE (RolloutBuffer._gae_per_player_both), each env's backward pass in parallel. players int8 "
          "(T, N), dones uint8, rewards / values float32, last_v_us / last_v_ussr (N,): each side's bootstrap past the "
          "buffer in its own frame; u / post / extra / ntgt (T, N) or (0, 0) for no node, lam_opp (N,). side_rewards "
          "(2, T, N) float32: each side's own reward per step (US then USSR, each in its own frame), joined to that "
          "side's open transition, in place of the zero-sum rewards x mover; (0, 0, 0) for none. moment_boot (2, N) "
          "uint8: 1 where the side's bootstrap is a captured moment of its own last decision, whose value holds that "
          "decision's step reward and every later one (not added again, until the side's own last decision or a cut); "
          "(0, 0) for none. cut_boot (2, T, N) float32 (P64 3c): at a row where it is finite, both sides' chains are cut "
          "as at a done (the row's own reward kept) and each continues from its own cut_boot value (US then USSR, each "
          "in its own frame) instead of from nothing; NaN elsewhere; None (default) for no cut. Writes adv, ret "
          "(plain chain) and nadv (node chain) for every mover row; other rows are left as given.");

    m.def("vp_returns_per_player", [](nb::ndarray<const int8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> players,
                                      nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> cuts,
                                      nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> dones,
                                      nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> vps,
                                      nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu> last_vp_us,
                                      nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu> last_vp_ussr,
                                      nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu> ret,
                                      std::optional<nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu>> cut_boot) {
              const int64_t T = static_cast<int64_t>(players.shape(0)), N = static_cast<int64_t>(players.shape(1));
              const int8_t* P = players.data(); const uint8_t* C = cuts.data(); const uint8_t* D = dones.data();
              const float* VP = vps.data(); const float* LU = last_vp_us.data(); const float* LR = last_vp_ussr.data();
              float* RT = ret.data();
              // P64 3c (--explore-cut): cut_boot (2, T, N), each side's own VP estimate at a cut row, NaN elsewhere;
              // None (default) for none. Past a cut row every side's chain continues from it.
              if (cut_boot && (cut_boot->shape(0) != 2 || cut_boot->shape(1) != static_cast<size_t>(T)
                               || cut_boot->shape(2) != static_cast<size_t>(N)))
                  throw std::invalid_argument("vp_returns_per_player: cut_boot must be (2, T, N) or None");
              const float* CB = cut_boot ? cut_boot->data() : nullptr;
              nb::gil_scoped_release release;
              gomp_parallel_for(N, [&](int64_t e) {
                  // Per side q (0: US +1, 1: USSR -1) the VP return at q's next own decision, in q's frame. Past the
                  // buffer: each side's own VP estimate. At a cut every side's chain stops: a done hands both sides
                  // the game's final VP (vps is the VP after the step), a turn cut (--slice-turn-boundaries) nothing.
                  float nxt[2] = {LU[e], LR[e]};
                  for (int64_t t = T - 1; t >= 0; --t) {
                      const int64_t i = t * N + e;
                      if (C[i]) {
                          if (D[i]) { nxt[0] = VP[i] * 1.0f / 20.0f; nxt[1] = VP[i] * -1.0f / 20.0f; }
                          else { nxt[0] = nxt[1] = 0.0f; }
                      } else if (CB != nullptr && std::isfinite(CB[i])) {
                          nxt[0] = CB[i]; nxt[1] = CB[T * N + i];
                      }
                      const int8_t p = P[i];
                      if (p != 1 && p != -1) continue;
                      const int q = p == 1 ? 0 : 1;
                      // The interleaved trace's step (RolloutBuffer._gae_backward), along q's own chain.
                      const float vpn = VP[i] * static_cast<float>(p) / 20.0f;
                      const float r = D[i] ? vpn : vpn * 0.1f + 0.9f * nxt[q];
                      RT[i] = r; nxt[q] = r;
                  }
              });
          }, nb::arg("players"), nb::arg("cuts"), nb::arg("dones"), nb::arg("vps"), nb::arg("last_vp_us"),
          nb::arg("last_vp_ussr"), nb::arg("ret"), nb::arg("cut_boot") = nb::none(),
          "The auxiliary VP head's return per player under --per-player-gae (RolloutBuffer._vp_returns_per_player), "
          "each env's backward pass in parallel: returns_vp[t] = vps[t] p / 20 at a done, else 0.1 vps[t] p / 20 + "
          "0.9 x the return at the mover's next OWN decision (the game's final VP at a done after it, 0 past a turn "
          "cut, the side's own VP estimate past the buffer). players int8 (T, N), cuts / dones uint8, vps float32 "
          "(US frame, after the step), last_vp_us / last_vp_ussr (N,) each in its own frame. cut_boot (2, T, N) float32 "
          "(P64 3c): at a row (not in cuts) where it is finite, each side's next return is its own cut_boot value (US "
          "then USSR, each in its own frame); NaN elsewhere; None (default) for no cut. Writes ret for every "
          "mover row; other rows are left as given.");

    m.def("roll_outcomes", [](const ts::GameState& g, ts::Player side, uint32_t features, bool compound, bool forced) {
              const size_t w = ts::OBS_SIZE_V23 + ts::obs_features::extra_width(features);
              std::vector<float> obs, prob, res;
              std::vector<uint8_t> term;
              const ts::chance::Status st = roll_outcomes(g, side, features, w, forced, compound, obs, prob, term, res);
              if (st != ts::chance::Status::OK && st != ts::chance::Status::NONE)
                  throw std::runtime_error(std::string("roll_outcomes: ") + ts::chance::status_message(st));
              const size_t n = prob.size();
              float* o = new float[std::max<size_t>(1, n * w)];
              if (n) std::memcpy(o, obs.data(), n * w * sizeof(float));
              size_t s2[2] = { n, w };
              nb::capsule own(o, [](void* q) noexcept { delete[] static_cast<float*>(q); });
              return nb::make_tuple(nb::ndarray<nb::numpy, float, nb::ndim<2>>(o, 2, s2, own), prob,
                                    std::vector<int>(term.begin(), term.end()), res);
          }, nb::arg("state"), nb::arg("side"), nb::arg("features") = 0u, nb::arg("compound") = false,
          nb::arg("forced") = true,
          "P56: the distinct outcomes of the die roll pending in `state` (empty if none): (observations from `side`, "
          "probabilities, finished-game flags, results from `side`) -- the runner's roll faces, standalone. "
          "`compound` (the runner's afterstate capture with roll faces): an outcome that waits on another die -- at "
          "once or, `forced`, through single-choice steps -- is that die's outcomes, recursively, probabilities "
          "multiplied (chance_outcomes.hpp); a chain or outcome count past its bound raises.");
    m.def("roll_chain", [](const ts::GameState& g, bool forced) {
              std::vector<ts::chance::Outcome> outs;
              int dice = 0;
              const ts::chance::Status st = ts::chance::compound_outcomes(g, forced, true, outs, &dice);
              if (st != ts::chance::Status::OK && st != ts::chance::Status::NONE)
                  throw std::runtime_error(std::string("roll_chain: ") + ts::chance::status_message(st));
              return nb::make_tuple(dice, outs.size());
          }, nb::arg("state"), nb::arg("forced") = true,
          "The compound chance node pending in `state`: (dice chained -- 0 if none is pending, 1 for a plain roll --, "
          "distinct outcome states before merging by observation).");
    m.def("die_ahead", [](const ts::GameState& g, bool forced) -> std::optional<ts::GameState> {
              ts::GameState at;
              ts::chance::Status err = ts::chance::Status::OK;
              const bool w = ts::chance::waits_on_die(g, forced, at, err);
              if (err != ts::chance::Status::OK) throw std::runtime_error(std::string("die_ahead: ") + ts::chance::status_message(err));
              if (!w) return std::nullopt;
              return at;
          }, nb::arg("state"), nb::arg("forced") = true,
          "If `state` waits on a die -- it is at one or, `forced`, reaches one through single-choice steps alone "
          "(chance_outcomes.hpp) -- the state at that die (roll_outcomes enumerates it); otherwise None. A state "
          "for which this is not None is never read by the critic directly where the exact chance average is on.");
    m.attr("MAX_ROLL_CHAIN") = ts::chance::kMaxRollChain;
    m.attr("MAX_COMPOUND_OUTCOMES") = ts::chance::kMaxCompoundOutcomes;

    nb::class_<ts::ActionMask>(m, "ActionMask")
        .def_static("generate_flat_mask", &flat_mask_array,
                    nb::arg("state"), nb::arg("merged_influence") = false, nb::arg("macro_influence") = false)
        .def_static("is_merged_influence_action", &ts::ActionMask::is_merged_influence_action)
        .def_static("is_macro_action", &ts::ActionMask::is_macro_action)
        .def_static("decode_flat_action", &checked_decode)
        .def_static("encode_micro_action", &checked_encode);

    // Vectorized Batch Runner for fast parallel self-play rollouts
    struct VectorizedBatchRunner {
        // Each env's position with its own legal mask (ts::CachedState): the agent's action is
        // validated against it, and the mask auto-advance generated where it stopped is the one
        // handed out -- one generation per decision where there were three. Read through st(i);
        // written only through the slot's own calls, each of which invalidates the mask.
        std::vector<ts::CachedState> slots;
        const ts::GameState& st(size_t i) const { return slots[i].state(); }
        // Keyed chance for a match (tools/tournament.py --chance): 0 plain (every step the engine's own stream, as
        // before), else the keyed_chance.hpp mode + 1. Each env's world key lives here, never in its GameState; after
        // a keyed step the state's rng_state is set from `visible_rng` -- the deal's own plain stream, which the
        // players would see under plain seeding -- so nothing a player receives is derived from the world key.
        uint8_t chance_mode = 0;
        std::vector<uint64_t> world_key;
        std::vector<uint64_t> visible_rng;
        bool keyed() const noexcept { return chance_mode != 0; }
        ts::keyed::Mode kmode() const noexcept { return static_cast<ts::keyed::Mode>(chance_mode - 1); }
        // A keyed step of env i (flat `action`, or one auto micro-step for -1); then the visible stream's next value.
        bool keyed_step(size_t i, int action) {
            bool ok = false;
            slots[i].modify([&](ts::GameState& g) {
                ok = action < 0 ? ts::keyed::step_auto(g, world_key[i], kmode()) != 0
                                : ts::keyed::step_flat(g, world_key[i], kmode(), static_cast<uint16_t>(action));
                g.rng_state = ts::Prng::next_u64(visible_rng[i]);
            });
            return ok;
        }
        // One micro-step of auto-advance (0 when there is none), keyed or plain.
        size_t advance_one(size_t i) {
            if (!keyed()) return slots[i].auto_advance(1);
            return keyed_step(i, -1) ? 1 : 0;
        }
        // The full auto-advance (Engine::auto_advance_step's drain), keyed or plain; the steps it applied.
        size_t advance_all(size_t i) {
            if (!keyed()) return slots[i].auto_advance();
            size_t n = 0;
            for (size_t k = 0; k < 4096; ++k) {
                if (ts::Engine::is_terminal(st(i)) || advance_one(i) == 0) break;
                ++n;
            }
            return n;
        }
        SharedBuffer<float> obs_buffer;
        SharedBuffer<uint8_t> mask_buffer;
        // P23 / E4.1: which action view each side of each env decides in. Per side, not per env,
        // because a tournament puts an E4 agent and an E4.1 agent in the same game. The cached mask
        // is built for whoever decides next, and a step is applied in the view of whoever made it.
        // All zero is exactly E4.
        // The action view each side decides in, per env (ts::ActionView as a byte: E4, MERGED, MACRO).
        std::vector<uint8_t> view_us;
        std::vector<uint8_t> view_ussr;
        /// P67: per env, every step step_flat_all has applied since the runner was made -- each accepted action, then
        /// each auto-advanced forced step and die -- whatever the chance mode. Monotonic (a game reset keeps it);
        /// a caller reads differences (get_applied_steps).
        std::vector<uint64_t> applied_steps;
        size_t num_envs;
        //: The widest observation any env's decider is configured for: the base layout plus the
        //: blocks of the largest feature set in use. Every row is written in its own decider's
        //: feature set and zero-padded to this, so a model reads the first obs_size_for(its set)
        //: floats of the rows where it decides.
        size_t obs_width = ts::OBS_SIZE_V23;
        std::vector<uint32_t> feat_us;
        std::vector<uint32_t> feat_ussr;
        uint32_t features_for(size_t idx, ts::Player p) const {
            if (p == ts::Player::US) return feat_us[idx];
            if (p == ts::Player::USSR) return feat_ussr[idx];
            return 0u;
        }
        // Each side plays the rule bits of the feature set it is observed in; reapplied wherever a
        // slot's state is replaced (init_new_game leaves none, set_state the saver's).
        void seat(size_t idx) {
            slots[idx].modify([&](ts::GameState& g) {
                ts::seat_obs_features(g, ts::Player::US, feat_us[idx]);
                ts::seat_obs_features(g, ts::Player::USSR, feat_ussr[idx]);
            });
        }
        void resize_obs() {
            size_t w = ts::OBS_SIZE_V23;
            for (size_t i = 0; i < num_envs; ++i) {
                w = std::max(w, ts::OBS_SIZE_V23 + ts::obs_features::extra_width(feat_us[i]));
                w = std::max(w, ts::OBS_SIZE_V23 + ts::obs_features::extra_width(feat_ussr[i]));
            }
            obs_width = w;
            obs_buffer.assign(num_envs * obs_width, 0.0f);
            alloc_predeal();
        }
        // P33, the pre-deal critic: with capture on, an env that passes the turn-end park during a
        // step's auto-advance (ts::rollout::at_turn_cleanup) has that position's observation recorded
        // from both sides, each in its side's feature set, zero-padded to obs_width. The decision stream
        // is unchanged: the drain runs one chance node at a time and stops where it always stopped.
        bool capture_predeal = false;
        SharedBuffer<uint8_t> predeal_flag;
        /// P67: each env's applied-step count at its park (get_predeal_applied; read where the flag is set).
        std::vector<uint64_t> predeal_applied;
        SharedBuffer<float> predeal_us, predeal_ussr;
        void alloc_predeal() {
            predeal_flag.assign(num_envs, 0);
            predeal_applied.assign(num_envs, 0);
            predeal_us.assign(capture_predeal ? num_envs * obs_width : 0, 0.0f);
            predeal_ussr.assign(capture_predeal ? num_envs * obs_width : 0, 0.0f);
        }
        void set_capture_predeal(bool on) { capture_predeal = on; alloc_predeal(); }
        // Per-region exploiters (owner, 2026-11-19): with capture on, each env's VP change from every Event
        // that resolved during the last step_flat_all, by card (GameState::last_event_tracks, which the
        // engine resets at each micro-step, summed over all of that step's micro-steps: the action, the
        // forced moves and chance nodes after it). Row i, column c: the VP (+ US) card c's Event moved
        // in env i. The decision stream is unchanged: auto-advance runs one micro-step at a time, as
        // the predeal capture does, and stops where it always stopped. Not seen: the inside of one
        // composed MACRO / merged-influence action (two engine steps in one call).
        bool capture_tracks = false;
        SharedBuffer<int16_t> track_vp;
        void set_capture_tracks(bool on) {
            capture_tracks = on;
            track_vp.assign(on ? num_envs * kTrackCards : 0, 0);
        }
        void add_tracks(size_t idx) {
            if (!capture_tracks) return;
            const ts::GameState& g = st(idx);
            int16_t* row = &track_vp[idx * kTrackCards];
            for (uint8_t k = 0; k < g.last_event_track_count; ++k) {
                const auto& e = g.last_event_tracks[k];
                if (e.card_id < kTrackCards) row[e.card_id] = static_cast<int16_t>(row[e.card_id] + e.vp_delta);
            }
        }
        // The afterstate critic (ai/training/afterstate_critic.py; owner, 2026-11-18; in the runner 2026-11-20):
        // for the envs set_afterstate_envs picks, the moments of the decider's turn after its action this step --
        // right after it, before each die roll and after it -- each observed from the decider's side in its
        // feature set, zero-padded to obs_width. The runner walks its own game one node at a time (the same
        // Engine::auto_advance_step its bulk advance repeats), so the decision stream is unchanged and no copy
        // is replayed. Skipped: finished games and the decider's own next real decision (the ordinary value
        // rows). A walk longer than kMaxAfterstateWalk nodes is dropped and counted. The rows are the Python
        // reference walk's (walk_afterstates), which tests/training/test_afterstate_critic.py holds them to.
        enum : uint8_t { kAfterDecision = 0, kBeforeRoll = 1, kAfterRoll = 2 };
        bool capture_afterstates = false;
        std::vector<uint8_t> as_pick;
        std::vector<std::vector<float>> as_obs;
        std::vector<std::vector<uint8_t>> as_kind;
        /// P67: each kept row's env's applied-step count at that moment (get_afterstate_applied), beside as_kind.
        std::vector<std::vector<uint64_t>> as_applied;
        std::vector<int8_t> as_side;
        std::vector<uint8_t> as_cut;
        // P56: with roll faces on, each before-roll row of a walk also gets the distinct outcomes of its die
        // (roll_outcomes): their observations, probabilities, finished-game results, and the row they belong to
        // (its index among the env's rows of this step).
        bool capture_roll_faces = false;
        std::vector<std::vector<float>> as_fobs, as_fprob, as_fres;
        std::vector<std::vector<uint8_t>> as_fterm;
        std::vector<std::vector<int32_t>> as_fown;
        // The exact walk's errors, one ts::chance::Status per env (0: none), raised by step_flat_all after its loop.
        std::vector<uint8_t> as_err;
        void set_capture_afterstates(bool on, bool roll_faces = false) {
            capture_afterstates = on;
            capture_roll_faces = on && roll_faces;
            as_pick.assign(num_envs, 0);
            as_obs.assign(on ? num_envs : 0, {});
            as_kind.assign(on ? num_envs : 0, {});
            as_applied.assign(on ? num_envs : 0, {});
            as_side.assign(num_envs, 0);
            as_cut.assign(num_envs, 0);
            as_err.assign(num_envs, 0);
            const size_t nf = capture_roll_faces ? num_envs : 0;
            as_fobs.assign(nf, {}); as_fprob.assign(nf, {}); as_fres.assign(nf, {}); as_fterm.assign(nf, {}); as_fown.assign(nf, {});
        }
        void add_roll_faces(size_t idx, ts::Player side, int32_t owner, bool compound = false, bool forced = true) {
            thread_local std::vector<float> o, pr, res;
            thread_local std::vector<uint8_t> term;
            const ts::chance::Status s = roll_outcomes(st(idx), side, features_for(idx, side), obs_width, forced, compound,
                                                       o, pr, term, res);
            if (s != ts::chance::Status::OK) {
                // The exact walk raises (step_flat_all, after its loop); the first walk keeps a row without outcomes.
                if (compound) as_err[idx] = static_cast<uint8_t>(s == ts::chance::Status::NONE ? ts::chance::Status::NO_OUTCOME : s);
                return;
            }
            as_fobs[idx].insert(as_fobs[idx].end(), o.begin(), o.end());
            as_fprob[idx].insert(as_fprob[idx].end(), pr.begin(), pr.end());
            as_fres[idx].insert(as_fres[idx].end(), res.begin(), res.end());
            as_fterm[idx].insert(as_fterm[idx].end(), term.begin(), term.end());
            as_fown[idx].insert(as_fown[idx].end(), pr.size(), owner);
        }
        static bool at_chance(const ts::GameState& g) {
            return g.ctx().decision_player == ts::Player::NONE && g.ctx().decision_type == ts::DecisionType::ROLL_DIE;
        }
        // A chance node that rolls a die, the ones roll_outcomes enumerates (turn cleanup draws, it rolls nothing).
        static bool rolls_a_die(const ts::GameState& g) {
            return at_chance(g) && g.ctx().pending_roll != ts::RollType::NONE && g.ctx().pending_roll != ts::RollType::TURN_CLEANUP;
        }
        void keep_afterstate(size_t idx, ts::Player side, uint8_t kind, bool forced) {
            const ts::GameState& g = st(idx);
            if (ts::Engine::is_terminal(g)) return;
            if (g.ctx().decision_player == side && !at_chance(g)) {
                if (!forced) return;
                ts::GameState probe = g;                  // a real decision: the runner would stop here
                if (ts::Engine::auto_advance_step(probe, 1) == 0) return;
            }
            std::vector<float>& rows = as_obs[idx];
            const size_t off = rows.size();
            rows.resize(off + obs_width, 0.0f);
            ts::extract_observation_features(g, side, features_for(idx, side), rows.data() + off);
            as_kind[idx].push_back(kind);
            as_applied[idx].push_back(applied_steps[idx]);
        }
        // One step of a walk (a forced step or a chance node), counted into applied_steps like every other.
        int walk_one(size_t idx) {
            const int n = static_cast<int>(slots[idx].auto_advance(1));
            applied_steps[idx] += static_cast<uint64_t>(n);
            return n;
        }
        // Walks env idx from right after its decider's action to where the runner stops (forced: the next decision
        // with a choice; otherwise through chance nodes only), keeping the moments; the caller's own advance then
        // finds nothing left to do (or finishes a walk cut at kMaxAfterstateWalk).
        void walk_afterstates(size_t idx, ts::Player side, bool forced) {
            as_side[idx] = static_cast<int8_t>(side == ts::Player::US ? 1 : -1);
            std::vector<uint8_t>& kinds = as_kind[idx];
            keep_afterstate(idx, side, kAfterDecision, forced);
            bool fresh = true;                            // nothing has happened since the last state kept
            bool ended = false;
            for (size_t k = 0; k < kMaxAfterstateWalk; ++k) {
                if (ts::Engine::is_terminal(st(idx))) { ended = true; break; }
                if (at_chance(st(idx))) {
                    bool before_row = false;
                    if (!fresh) { const size_t n0 = kinds.size(); keep_afterstate(idx, side, kBeforeRoll, forced); before_row = kinds.size() > n0; }
                    else if (!kinds.empty() && kinds.back() == kAfterDecision) { kinds.back() = kBeforeRoll; before_row = true; }
                    // A die rolled right after another (an Ops-first coup on Korean War then the war's own roll,
                    // two immediate-roll headlines, a coup then the Summit): the previous roll's after-state is
                    // this one's before-state too, kept again as a before-roll row so its luck is paired and
                    // dropped like any later roll's (fix verification V-4, 2026-11-22). The previous roll's row
                    // stays its after-roll (node_tensors reads it as that roll's result). A chance node that
                    // rolls nothing (turn cleanup) is not one.
                    else if (!kinds.empty() && kinds.back() == kAfterRoll && rolls_a_die(st(idx))) {
                        const size_t n0 = kinds.size(); keep_afterstate(idx, side, kBeforeRoll, forced); before_row = kinds.size() > n0;
                    }
                    if (before_row && capture_roll_faces) add_roll_faces(idx, side, static_cast<int32_t>(kinds.size() - 1));
                    if (forced) {
                        if (capture_predeal && ts::rollout::at_turn_cleanup(st(idx))) record_predeal(idx);
                        if (walk_one(idx) == 0) { ended = true; break; }
                    } else {
                        const ts::MicroAction chance_ma{ts::DecisionType::ROLL_DIE, 0, 0, 0};
                        if (!slots[idx].step(chance_ma)) { ended = true; break; }
                        ++applied_steps[idx];
                    }
                    add_tracks(idx);
                    keep_afterstate(idx, side, kAfterRoll, forced);
                    fresh = true;
                    continue;
                }
                if (!forced || walk_one(idx) == 0) { ended = true; break; }
                add_tracks(idx);
                fresh = false;
            }
            if (!ended) {
                as_cut[idx] = 1; as_obs[idx].clear(); kinds.clear(); as_applied[idx].clear();
                if (capture_roll_faces) { as_fobs[idx].clear(); as_fprob[idx].clear(); as_fres[idx].clear(); as_fterm[idx].clear(); as_fown[idx].clear(); }
            }
        }
        // P56 with roll faces (--afterstate-advantage; owner, 2026-11-22): the walk that never keeps a row the critic
        // would read blind. A state that waits on a die (chance_outcomes.hpp: at one, or forced, through single-choice
        // steps) is kept only at the die itself, as a before-roll row whose outcomes are the exact compound ones -- an
        // outcome that waits on another die is that die's outcomes, recursively -- and the dice that compound node
        // covers get no row of their own: the states between them are neither kept nor read, and the row after the
        // node's last roll is its after-roll. So the before-roll rows are exactly the die-waiting ones (the trainer
        // neither trains on them nor reads them; their value is the outcomes' average), and no other row waits on a
        // die. A decision's own state that waits on a die through single-choice steps is not kept (the die's row
        // stands for it); one at a die is that die's before-roll row; one at the turn-end park stays its after-
        // decision row. afterstate_critic.walk_afterstates(exact=True) is the reference.
        void walk_afterstates_exact(size_t idx, ts::Player side, bool forced) {
            as_side[idx] = static_cast<int8_t>(side == ts::Player::US ? 1 : -1);
            std::vector<uint8_t>& kinds = as_kind[idx];
            ts::GameState at_die;
            ts::chance::Status err = ts::chance::Status::OK;
            auto before_roll = [&]() {
                keep_afterstate(idx, side, kBeforeRoll, forced);
                add_roll_faces(idx, side, static_cast<int32_t>(kinds.size() - 1), true, forced);
            };
            bool chained = false;                         // the die ahead belongs to a compound node already kept
            if (ts::chance::rolls_a_die(st(idx))) before_roll();
            else if (!ts::chance::waits_on_die(st(idx), forced, at_die, err)) keep_afterstate(idx, side, kAfterDecision, forced);
            bool ended = false;
            for (size_t k = 0; k < kMaxAfterstateWalk && err == ts::chance::Status::OK; ++k) {
                if (ts::Engine::is_terminal(st(idx))) { ended = true; break; }
                if (at_chance(st(idx))) {
                    const bool die = ts::chance::rolls_a_die(st(idx));
                    if (die && !chained && k > 0) before_roll();
                    if (forced) {
                        if (capture_predeal && ts::rollout::at_turn_cleanup(st(idx))) record_predeal(idx);
                        if (walk_one(idx) == 0) { ended = true; break; }
                    } else {
                        const ts::MicroAction chance_ma{ts::DecisionType::ROLL_DIE, 0, 0, 0};
                        if (!slots[idx].step(chance_ma)) { ended = true; break; }
                        ++applied_steps[idx];
                    }
                    add_tracks(idx);
                    // After the roll: a state that waits on another die is no row -- the next die is this node's when
                    // a die was rolled (compound), or gets its own before-roll row after the turn-end park.
                    const bool waits = ts::chance::waits_on_die(st(idx), forced, at_die, err);
                    chained = waits && die;
                    if (!waits) keep_afterstate(idx, side, kAfterRoll, forced);
                    continue;
                }
                if (!forced || walk_one(idx) == 0) { ended = true; break; }
                add_tracks(idx);
            }
            if (err != ts::chance::Status::OK && as_err[idx] == 0) as_err[idx] = static_cast<uint8_t>(err);
            if (!ended && as_err[idx] == 0) {
                as_cut[idx] = 1; as_obs[idx].clear(); kinds.clear(); as_applied[idx].clear();
                as_fobs[idx].clear(); as_fprob[idx].clear(); as_fres[idx].clear(); as_fterm[idx].clear(); as_fown[idx].clear();
            }
        }
        void record_predeal(size_t idx) {
            for (int side = 0; side < 2; ++side) {
                const ts::Player p = side == 0 ? ts::Player::US : ts::Player::USSR;
                float* row = (side == 0 ? predeal_us.data() : predeal_ussr.data()) + idx * obs_width;
                const size_t w = ts::extract_observation_features(st(idx), p, features_for(idx, p), row);
                if (w < obs_width) std::memset(row + w, 0, (obs_width - w) * sizeof(float));
            }
            predeal_flag[idx] = 1;
            predeal_applied[idx] = applied_steps[idx];
        }
        void set_obs_features(const std::vector<uint32_t>& us, const std::vector<uint32_t>& ussr) {
            if (us.size() != num_envs || ussr.size() != num_envs)
                throw std::invalid_argument("set_obs_features: one feature set per env for each side");
            for (size_t i = 0; i < num_envs; ++i) {
                if ((us[i] | ussr[i]) & ~ts::obs_features::ALL)
                    throw std::invalid_argument("set_obs_features: unknown observation feature bits");
                feat_us[i] = us[i];
                feat_ussr[i] = ussr[i];
                seat(i);
            }
            resize_obs();
            refresh_all();
        }
        void set_obs_features_env(size_t idx, uint32_t us, uint32_t ussr) {
            if (idx >= num_envs) throw std::out_of_range("set_obs_features_env: env index");
            if ((us | ussr) & ~ts::obs_features::ALL)
                throw std::invalid_argument("set_obs_features_env: unknown observation feature bits");
            const size_t before = obs_width;
            feat_us[idx] = us;
            feat_ussr[idx] = ussr;
            seat(idx);
            size_t w = ts::OBS_SIZE_V23;
            for (size_t i = 0; i < num_envs; ++i) {
                w = std::max(w, ts::OBS_SIZE_V23 + ts::obs_features::extra_width(feat_us[i]));
                w = std::max(w, ts::OBS_SIZE_V23 + ts::obs_features::extra_width(feat_ussr[i]));
            }
            if (w != before) { obs_width = w; obs_buffer.assign(num_envs * obs_width, 0.0f); alloc_predeal(); refresh_all(); }
            else refresh_single(idx);
        }

        ts::ActionView view_for(size_t idx, ts::Player p) const {
            if (p == ts::Player::US) return static_cast<ts::ActionView>(view_us[idx]);
            if (p == ts::Player::USSR) return static_cast<ts::ActionView>(view_ussr[idx]);
            return ts::ActionView::E4;
        }

        ts::Player decider(size_t idx) const {
            return (st(idx).ctx().decision_player != ts::Player::NONE)
                ? st(idx).ctx().decision_player : st(idx).phasing_player;
        }

        void set_merged_influence(const std::vector<bool>& us, const std::vector<bool>& ussr) {
            if (us.size() != num_envs || ussr.size() != num_envs) {
                throw std::invalid_argument("set_merged_influence: one flag per env for each side");
            }
            for (size_t i = 0; i < num_envs; ++i) {
                view_us[i] = static_cast<uint8_t>(us[i] ? ts::ActionView::MERGED : ts::ActionView::E4);
                view_ussr[i] = static_cast<uint8_t>(ussr[i] ? ts::ActionView::MERGED : ts::ActionView::E4);
            }
            refresh_all();  // cached masks were built in the previous view
        }

        void set_merged_influence_env(size_t idx, bool us, bool ussr) {
            if (idx >= num_envs) throw std::out_of_range("set_merged_influence_env: env index");
            view_us[idx] = static_cast<uint8_t>(us ? ts::ActionView::MERGED : ts::ActionView::E4);
            view_ussr[idx] = static_cast<uint8_t>(ussr ? ts::ActionView::MERGED : ts::ActionView::E4);
            refresh_single(idx);
        }

        static uint8_t checked_view(int v) {
            if (v < 0 || v > static_cast<int>(ts::ActionView::MACRO)) {
                throw std::invalid_argument("action view must be 0 (E4), 1 (merged, E4.1) or 2 (macro, P42)");
            }
            return static_cast<uint8_t>(v);
        }

        void set_action_views(const std::vector<int>& us, const std::vector<int>& ussr) {
            if (us.size() != num_envs || ussr.size() != num_envs) {
                throw std::invalid_argument("set_action_views: one view per env for each side");
            }
            for (size_t i = 0; i < num_envs; ++i) {
                view_us[i] = checked_view(us[i]);
                view_ussr[i] = checked_view(ussr[i]);
            }
            refresh_all();
        }

        void set_action_views_env(size_t idx, int us, int ussr) {
            if (idx >= num_envs) throw std::out_of_range("set_action_views_env: env index");
            view_us[idx] = checked_view(us);
            view_ussr[idx] = checked_view(ussr);
            refresh_single(idx);
        }

        VectorizedBatchRunner(size_t n, uint64_t base_seed)
            : num_envs(n) {
            slots.resize(n);
            obs_buffer.resize(n * obs_width);
            mask_buffer.resize(n * ts::FLAT_ACTION_SPACE_SIZE);
            view_us.assign(n, static_cast<uint8_t>(ts::ActionView::E4));
            view_ussr.assign(n, static_cast<uint8_t>(ts::ActionView::E4));
            feat_us.assign(n, 0u);
            feat_ussr.assign(n, 0u);
            world_key.assign(n, 0);
            visible_rng.assign(n, 0);
            applied_steps.assign(n, 0);
            for (size_t i = 0; i < n; ++i) {
                const uint64_t seed = base_seed + i * 10007 + 1;
                slots[i].modify([&](ts::GameState& g) { ts::StateMachine::init_new_game(g, seed); });
                seat(i);
            }
            refresh_all();
        }

        void set_chance(const std::string& mode) {
            if (mode == "plain") chance_mode = 0;
            else if (mode == "keyedev") chance_mode = static_cast<uint8_t>(ts::keyed::Mode::kEvent) + 1;
            else if (mode == "keyedsym") chance_mode = static_cast<uint8_t>(ts::keyed::Mode::kKeyedSym) + 1;
            else throw std::invalid_argument("chance must be 'plain', 'keyedev' or 'keyedsym'");
        }

        // Env `idx`'s world key, and its visible stream started from the state's own rng_state (call it after the
        // game is dealt or placed).
        void set_world_key(size_t idx, uint64_t key) {
            if (idx >= num_envs) throw std::out_of_range("set_world_key: env index out of range");
            world_key[idx] = key;
            visible_rng[idx] = st(idx).rng_state;
        }

        void reset_game(size_t idx, uint64_t seed) {
            if (idx >= num_envs) throw std::out_of_range("reset_game: env index out of range");
            slots[idx].modify([&](ts::GameState& g) { ts::StateMachine::init_new_game(g, seed); });
            seat(idx);
            refresh_single(idx);
        }

        // Rolls every unattended die in front of env `idx`. Without the check a refused ROLL_DIE
        // leaves the loop condition unchanged and this spins forever; breaking leaves the chance
        // node in place, where the empty mask reports it loudly.
        size_t drain_chance(size_t idx) {
            size_t n = 0;
            while (!ts::Engine::is_terminal(st(idx)) &&
                   st(idx).ctx().decision_player == ts::Player::NONE &&
                   st(idx).ctx().decision_type == ts::DecisionType::ROLL_DIE) {
                if (keyed()) {
                    if (advance_one(idx) == 0) break;
                    add_tracks(idx);
                    ++n;
                    continue;
                }
                const ts::MicroAction chance_ma{ts::DecisionType::ROLL_DIE, 0, 0, 0};
                if (!slots[idx].step(chance_ma)) break;
                add_tracks(idx);
                ++n;
            }
            return n;
        }

        /// The chance steps it drained (P67's applied-step counter counts them).
        size_t refresh_single(size_t idx) {
            const size_t drained = drain_chance(idx);
            ts::Player p = (st(idx).ctx().decision_player != ts::Player::NONE)
                ? st(idx).ctx().decision_player : st(idx).phasing_player;
            float* row = &obs_buffer[idx * obs_width];
            const size_t w = ts::extract_observation_features(st(idx), p, features_for(idx, p), row);
            if (w < obs_width) std::memset(row + w, 0, (obs_width - w) * sizeof(float));
            uint8_t* mask_row = &mask_buffer[idx * ts::FLAT_ACTION_SPACE_SIZE];
            const ts::ActionView view = view_for(idx, p);
            if (view != ts::ActionView::E4) {
                ts::Engine::get_flat_action_mask(st(idx), mask_row, view);   // another view: not cached
            } else {
                std::memcpy(mask_row, slots[idx].legal_mask(), ts::FLAT_ACTION_SPACE_SIZE);
            }
            return drained;
        }

        void refresh_all() {
            gomp_parallel_for(static_cast<int64_t>(num_envs), [&](int64_t i) {
                refresh_single(static_cast<size_t>(i));
            });
        }

        std::vector<int> step_flat_all(const std::vector<uint16_t>& actions, bool auto_advance = false) {
            std::vector<int> results(num_envs, 0);
            const size_t act_count = actions.size();
            // The runner plays the plain engine: keyed chance's pick hook (ts/chance.hpp) is set only around one
            // keyed step, on that step's thread, so no thread of this loop may see one.
            ts::chance::require_no_hook("VectorizedBatchRunner::step_flat_all: a chance hook is set");
            if (keyed()) {
                if (capture_afterstates) throw std::runtime_error("keyed chance does not take the afterstate capture");
                for (size_t i = 0; i < num_envs; ++i)
                    if (view_us[i] != 0 || view_ussr[i] != 0)
                        throw std::runtime_error("keyed chance plays the E4 action view only");
            }
            gomp_parallel_for(static_cast<int64_t>(num_envs), [&](int64_t i) {
                ts::chance::require_no_hook("VectorizedBatchRunner::step_flat_all (worker): a chance hook is set");
                if (capture_predeal) predeal_flag[i] = 0;
                if (capture_tracks) std::fill_n(&track_vp[static_cast<size_t>(i) * kTrackCards], kTrackCards, int16_t{0});
                const bool walk = capture_afterstates && as_pick[i];
                if (capture_afterstates) {
                    as_obs[i].clear(); as_kind[i].clear(); as_applied[i].clear(); as_cut[i] = 0; as_side[i] = 0; as_pick[i] = 0; as_err[i] = 0;
                    if (capture_roll_faces) { as_fobs[i].clear(); as_fprob[i].clear(); as_fres[i].clear(); as_fterm[i].clear(); as_fown[i].clear(); }
                }
                if (static_cast<size_t>(i) >= act_count) return;
                if (ts::Engine::is_terminal(st(i))) {
                    results[i] = 2; // Terminal
                    return;
                }
                // A composed E4.1 action (the decider in the merged view) is both E4 steps,
                // atomically; anything else is the E4 step, validated against the cached mask.
                // Chance nodes are drained below exactly as for any other action.
                const ts::Player who = decider(static_cast<size_t>(i));
                const bool ok = keyed()
                    ? keyed_step(static_cast<size_t>(i), static_cast<int>(actions[i]))
                    : slots[i].step_flat(actions[i], view_for(static_cast<size_t>(i), who));
                // P67: every step applied to the env this call -- the action, then each auto-advanced forced step and
                // die, the walk's included (and the chance refresh_single drains) -- is counted into applied_steps as
                // it is applied, so a moment captured on the way reads its own count.
                uint64_t& applied = applied_steps[static_cast<size_t>(i)];
                if (ok) ++applied;
                if (ok) {
                    add_tracks(static_cast<size_t>(i));
                    if (walk) {
                        if (capture_roll_faces) walk_afterstates_exact(static_cast<size_t>(i), who, auto_advance);
                        else walk_afterstates(static_cast<size_t>(i), who, auto_advance);
                    }
                    if (auto_advance) {
                        if (capture_predeal) {
                            for (size_t k = 0; k < 256; ++k) {
                                if (ts::rollout::at_turn_cleanup(st(i))) record_predeal(static_cast<size_t>(i));
                                if (advance_one(static_cast<size_t>(i)) == 0) break;
                                ++applied;
                                add_tracks(static_cast<size_t>(i));
                            }
                        }
                        if (capture_tracks) {
                            // auto_advance()'s 128 micro-steps, one at a time, to read each one's record.
                            for (size_t k = 0; k < 128; ++k) {
                                if (advance_one(static_cast<size_t>(i)) == 0) break;
                                ++applied;
                                add_tracks(static_cast<size_t>(i));
                            }
                        } else {
                            applied += advance_all(static_cast<size_t>(i));
                        }
                    } else {
                        applied += drain_chance(static_cast<size_t>(i));
                    }
                }
                results[i] = ok ? 1 : 0;
                applied += refresh_single(static_cast<size_t>(i));
            });
            if (capture_roll_faces) {
                // Raised here, not in the parallel loop: an exact walk that met a chain or outcome count past its bound.
                for (size_t i = 0; i < num_envs; ++i) {
                    if (as_err[i]) throw std::runtime_error("afterstate capture (env " + std::to_string(i) + "): " +
                                                            ts::chance::status_message(static_cast<ts::chance::Status>(as_err[i])));
                }
            }
            return results;
        }

        nb::ndarray<nb::numpy, float, nb::ndim<2>> get_observations() {
            size_t shape[2] = { num_envs, obs_width };
            return nb::ndarray<nb::numpy, float, nb::ndim<2>>(obs_buffer.data(), 2, shape, obs_buffer.owner());
        }

        nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>> get_action_masks() {
            size_t shape[2] = { num_envs, ts::FLAT_ACTION_SPACE_SIZE };
            return nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>>(mask_buffer.data(), 2, shape, mask_buffer.owner());
        }

        // P43 V3: which envs' pending decisions open a CANONICAL_LEARNED run whose order has not been given.
        std::vector<bool> priority_wanted() const {
            std::vector<bool> res(num_envs);
            for (size_t i = 0; i < num_envs; ++i) res[i] = ts::canonical::priority_wanted(st(i));
            return res;
        }

        // P43 V3: give env `idx`'s pending run its order (ranks[c]: country c's rank, 0 = highest priority).
        void set_run_priority(size_t idx, const std::vector<int>& ranks) {
            if (idx >= num_envs) throw std::out_of_range("set_run_priority: env index");
            if (ranks.size() != 84) throw std::invalid_argument("set_run_priority: 84 ranks, one per country");
            uint8_t r[84];
            for (int c = 0; c < 84; ++c) {
                if (ranks[c] < 0 || ranks[c] > 83) throw std::invalid_argument("set_run_priority: ranks are 0..83");
                r[c] = static_cast<uint8_t>(ranks[c]);
            }
            bool ok = false;
            slots[idx].modify([&](ts::GameState& g) { ok = ts::canonical::set_run_priority(g, r); });
            if (!ok) throw std::invalid_argument("set_run_priority: no CANONICAL_LEARNED run pending, or not a permutation");
        }

        std::vector<uint64_t> get_applied_steps() const { return applied_steps; }

        std::vector<int8_t> get_decision_players() const {
            std::vector<int8_t> res(num_envs);
            for (size_t i = 0; i < num_envs; ++i) {
                ts::Player p = (st(i).ctx().decision_player != ts::Player::NONE)
                    ? st(i).ctx().decision_player : st(i).phasing_player;
                res[i] = static_cast<int8_t>(p);
            }
            return res;
        }

        std::vector<bool> get_terminals() const {
            std::vector<bool> res(num_envs);
            for (size_t i = 0; i < num_envs; ++i) {
                res[i] = ts::Engine::is_terminal(st(i));
            }
            return res;
        }

        std::vector<float> get_terminal_utilities() const {
            std::vector<float> res(num_envs, 0.0f);
            for (size_t i = 0; i < num_envs; ++i) {
                res[i] = ts::Engine::get_terminal_utility(st(i));
            }
            return res;
        }

        std::vector<int8_t> get_victory_points() const {
            std::vector<int8_t> res(num_envs);
            for (size_t i = 0; i < num_envs; ++i) {
                res[i] = st(i).victory_points;
            }
            return res;
        }

        // The opponent's hand as a 110-wide indicator, per env. Nothing in the tree calls this:
        // its consumer was the privileged oracle critic, which was removed with ColdWarNetV4.
        // Kept deliberately -- it is read-only, costs nothing unless called, and is the one part
        // of that feature that never needs migrating when the observation changes, and a future
        // privileged critic will want it back.
        std::vector<float> get_opponent_hands(const std::vector<int8_t>& acting_players) const {
            std::vector<float> res(num_envs * 110, 0.0f);
            for (size_t i = 0; i < num_envs; ++i) {
                ts::Player active_p = (i < acting_players.size()) ? static_cast<ts::Player>(acting_players[i]) : ts::Player::US;
                const ts::Player opp_p = (active_p == ts::Player::US) ? ts::Player::USSR : ts::Player::US;
                for (size_t c = 1; c <= 110; ++c) {
                    if (ts::in_hand_of(st(i).card_locations[c], opp_p)) {
                        res[i * 110 + (c - 1)] = 1.0f;
                    }
                }
            }
            return res;
        }

        std::vector<int8_t> get_turns() const {
            std::vector<int8_t> res(num_envs);
            for (size_t i = 0; i < num_envs; ++i) {
                res[i] = static_cast<int8_t>(st(i).turn);
            }
            return res;
        }
    };

    // The tree half of ai/search/batched_mcts.py (bindings/batched_search.hpp). Python runs the
    // network on each round's leaves; everything between two forward passes happens here.
    using ts_search::BatchedSearch;
    nb::class_<BatchedSearch>(m, "BatchedSearch")
        .def(nb::init<size_t, double, bool, uint32_t, bool, double>(), nb::arg("capacity"),
             nb::arg("c_puct") = 1.5, nb::arg("auto_advance") = true, nb::arg("obs_features") = 0u,
             nb::arg("merged_influence") = false, nb::arg("fpu_reduction") = 0.0,
             "Up to `capacity` independent searches, stepped together. obs_features and "
             "merged_influence are the evaluating model's view; fpu_reduction values an unvisited "
             "move at its node's value less this much, from the mover's side (0: the node's value).")
        .def_prop_ro("capacity", &BatchedSearch::capacity)
        .def_prop_ro("obs_width", &BatchedSearch::obs_width)
        .def_prop_ro("num_trees", &BatchedSearch::num_trees)
        .def_prop_ro("num_groups", &BatchedSearch::num_groups)
        .def_prop_ro("roots_phase", &BatchedSearch::roots_phase)
        .def("reset",
             nb::overload_cast<const std::vector<ts::GameState>&, int64_t,
                               const std::vector<uint64_t>&, size_t>(&BatchedSearch::reset),
             nb::arg("roots"), nb::arg("simulations"), nb::arg("rng_state"),
             nb::arg("num_groups") = 1,
             "Start one search per root, each with its own budget of `simulations`, the trees split "
             "into `num_groups` contiguous groups evaluated separately. `rng_state` is "
             "random.Random.getstate()[1]: the children's chance seeds are drawn from it exactly "
             "as the Python tree draws them.")
        .def("reset",
             nb::overload_cast<const std::vector<ts::GameState>&, const std::vector<int64_t>&,
                               const std::vector<uint64_t>&, size_t>(&BatchedSearch::reset),
             nb::arg("roots"), nb::arg("simulations"), nb::arg("rng_state"),
             nb::arg("num_groups") = 1,
             "As above with one budget per root, so searches of different sizes share their "
             "rounds.")
        .def("set_buffers",
             [](BatchedSearch& self,
                nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu> obs,
                nb::ndarray<uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> masks) {
                 if (obs.shape(0) != self.capacity() || obs.shape(1) != self.obs_width())
                     throw std::invalid_argument("set_buffers: obs must be (capacity, obs_width)");
                 if (masks.shape(0) != self.capacity() || masks.shape(1) != ts::FLAT_ACTION_SPACE_SIZE)
                     throw std::invalid_argument("set_buffers: masks must be (capacity, action space)");
                 self.set_buffers(obs.data(), masks.data());
             }, nb::arg("obs"), nb::arg("masks"), nb::keep_alive<1, 2>(), nb::keep_alive<1, 3>(),
             "Write leaves into these caller-owned arrays (e.g. page-locked) instead of this "
             "object's own. This object keeps them alive (audit S-10: it used to hold bare pointers).")
        .def("group_offset", &BatchedSearch::group_offset, nb::arg("group"))
        .def("group_has_budget", &BatchedSearch::group_has_budget, nb::arg("group"))
        .def("mt_state", &BatchedSearch::mt_state,
             "The random.Random state after this search's draws, for setstate().")
        .def("select_leaves", &BatchedSearch::select_leaves, nb::arg("group"),
             "Write group `group`'s leaves awaiting evaluation into rows [group_offset, +k) of "
             "observations() and masks() and return k: its roots on the first call, then one "
             "simulation round per call. Take the groups' rounds in turn, 0, 1, ...")
        .def("expand_and_backup",
             [](BatchedSearch& self, size_t group,
                nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> probs,
                nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu> values) {
                 if (probs.shape(1) != ts::FLAT_ACTION_SPACE_SIZE)
                     throw std::invalid_argument("expand_and_backup: probs must be (k, action space)");
                 if (values.shape(0) != probs.shape(0))
                     throw std::invalid_argument("expand_and_backup: one value per row of probs");
                 self.expand_and_backup(group, probs.data(), values.data(), probs.shape(0));
             },
             nb::arg("group"), nb::arg("probs"), nb::arg("values"),
             "The network's answer for rows [0, k): softmax over masked logits, and v_win from each "
             "leaf mover's side. Fills the leaves in and backs their values up.")
        .def("set_searchers", &BatchedSearch::set_searchers, nb::arg("sides"),
             "Per tree, the side (US 1 / USSR -1) every leaf is valued from, after reset and before the "
             "first select_leaves (per-side critics, owner 2026-11-26): leaves another side moves at are "
             "listed by searcher_rows, and their values handed to expand_and_backup must be the searcher's "
             "network's, read from the searcher's side. Not called: each leaf from its own mover's side.")
        .def("searcher_rows",
             [](const BatchedSearch& self, size_t group,
                nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu> obs,
                nb::ndarray<uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> masks,
                nb::ndarray<int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> rows) {
                 if (obs.shape(1) != self.obs_width() || masks.shape(1) != ts::FLAT_ACTION_SPACE_SIZE)
                     throw std::invalid_argument("searcher_rows: obs must be (n, obs_width), masks (n, action space)");
                 if (obs.shape(0) < self.capacity() || masks.shape(0) < self.capacity() || rows.shape(0) < self.capacity())
                     throw std::invalid_argument("searcher_rows: the buffers must hold capacity rows");
                 return self.searcher_rows(group, obs.data(), masks.data(), rows.data());
             },
             nb::arg("group"), nb::arg("obs"), nb::arg("masks"), nb::arg("rows"),
             "Group `group`'s pending leaves whose searcher (set_searchers) is not their mover: each one "
             "observed from the searcher's side, with its mask, into rows [0, m) of obs / masks, rows[j] "
             "its row in the group. Returns m.")
        .def("observations",
             [](BatchedSearch& self) {
                 self.note_view();
                 size_t shape[2] = { self.capacity(), self.obs_width() };
                 return nb::ndarray<nb::numpy, float, nb::ndim<2>>(self.obs_data(), 2, shape);
             }, nb::rv_policy::reference_internal)
        .def("masks",
             [](BatchedSearch& self) {
                 self.note_view();
                 size_t shape[2] = { self.capacity(), ts::FLAT_ACTION_SPACE_SIZE };
                 return nb::ndarray<nb::numpy, uint8_t, nb::ndim<2>>(self.mask_data(), 2, shape);
             }, nb::rv_policy::reference_internal)
        .def("set_root_priors", &BatchedSearch::set_root_priors, nb::arg("index"), nb::arg("priors"))
        .def("root",
             [](BatchedSearch& self, size_t i) {
                 const ts_search::Node& r = self.root(i);
                 std::vector<int> actions;
                 std::vector<double> priors, n, w;
                 for (size_t e = 0; e < r.edge_count; ++e) {
                     const ts_search::Edge& ed = self.root_edge(i, e);
                     actions.push_back(static_cast<int>(ed.action));
                     priors.push_back(ed.prior);
                     n.push_back(ed.n);
                     w.push_back(ed.w);
                 }
                 return nb::make_tuple(r.terminal, static_cast<int>(r.mover), r.value_us,
                                       actions, priors, n, w);
             }, nb::arg("index"),
             "(terminal, mover, value_us, actions, priors, visits, value sums) of a root.")
        .def("tree_size", &BatchedSearch::tree_size, nb::arg("index"));

    nb::class_<VectorizedBatchRunner>(m, "VectorizedBatchRunner")
        .def(nb::init<size_t, uint64_t>(), nb::arg("num_envs"), nb::arg("base_seed") = 12345)
        .def_prop_ro("obs_width", [](const VectorizedBatchRunner& self) { return self.obs_width; })
        .def("set_obs_features", &VectorizedBatchRunner::set_obs_features, nb::arg("us"), nb::arg("ussr"),
             "Per env and side, the observation feature set (obs_features bits) that side's model "
             "reads. Rows are written in the decider's set and zero-padded to obs_width.")
        .def("set_obs_features_env", &VectorizedBatchRunner::set_obs_features_env,
             nb::arg("env_index"), nb::arg("us"), nb::arg("ussr"))
        .def("reset_game", &VectorizedBatchRunner::reset_game)
        .def("set_chance", &VectorizedBatchRunner::set_chance, nb::arg("mode"),
             "'plain' (the default: every step the engine's own stream), 'keyedev' or 'keyedsym' "
             "(bindings/keyed_chance.hpp): every real step keyed by its env's world key (set_world_key), "
             "the E4 view only. The key lives in the runner; after a keyed step the state's rng_state "
             "is the deal's own plain stream, so no player receives anything derived from the key.")
        .def("set_world_key", &VectorizedBatchRunner::set_world_key, nb::arg("idx"), nb::arg("key"),
             "Env `idx`'s world key under keyed chance (a match: ts.match_world_key(pair seed), one per "
             "deal, both seatings alike). Call after reset_game / set_state.")
        .def_prop_ro("chance", [](const VectorizedBatchRunner& self) {
             return std::string(self.chance_mode == 0 ? "plain"
                                : self.kmode() == ts::keyed::Mode::kEvent ? "keyedev" : "keyedsym"); })
        .def("refresh_all", &VectorizedBatchRunner::refresh_all)
        .def("set_merged_influence", &VectorizedBatchRunner::set_merged_influence, nb::arg("us"), nb::arg("ussr"),
             "P23 / E4.1: per env and side, whether that side decides in the merged-influence view. "
             "Rebuilds the cached masks.")
        .def("set_action_views", &VectorizedBatchRunner::set_action_views, nb::arg("us"), nb::arg("ussr"),
             "Per env and side, the action view that side decides in: 0 E4, 1 merged (E4.1, P23), "
             "2 macro (P42: the until-control slots). Masks are rebuilt; steps apply each view's composed actions.")
        .def("set_action_views_env", &VectorizedBatchRunner::set_action_views_env, nb::arg("idx"), nb::arg("us"),
             nb::arg("ussr"))
        .def("set_merged_influence_env", &VectorizedBatchRunner::set_merged_influence_env,
             nb::arg("env_index"), nb::arg("us"), nb::arg("ussr"),
             "P23 / E4.1: the same for one env; rebuilds only that env's cached mask.")
        // The GIL is released while the envs step (pure C++: the arguments are converted before, the result after), so
        // a Python thread beside the rollout -- the trainer's --overlap-rollout update -- keeps running meanwhile.
        .def("step_flat_all", &VectorizedBatchRunner::step_flat_all, nb::arg("actions"), nb::arg("auto_advance") = false,
             nb::call_guard<nb::gil_scoped_release>())
        .def("get_afterstate_faces", [](VectorizedBatchRunner& self) {
                 if (!self.capture_roll_faces) throw std::runtime_error("get_afterstate_faces: roll faces are off (set_capture_afterstates(on, roll_faces=True))");
                 const size_t w = self.obs_width;
                 size_t rows_before = 0, n = 0;
                 for (size_t i = 0; i < self.num_envs; ++i) n += self.as_fprob[i].size();
                 int64_t* own = new int64_t[std::max<size_t>(1, n)];
                 float* pr = new float[std::max<size_t>(1, n)];
                 uint8_t* term = new uint8_t[std::max<size_t>(1, n)];
                 float* res = new float[std::max<size_t>(1, n)];
                 float* obs = new float[std::max<size_t>(1, n * w)];
                 size_t r = 0;
                 for (size_t i = 0; i < self.num_envs; ++i) {
                     const size_t k = self.as_fprob[i].size();
                     for (size_t j = 0; j < k; ++j) {
                         own[r + j] = static_cast<int64_t>(rows_before + static_cast<size_t>(self.as_fown[i][j]));
                         pr[r + j] = self.as_fprob[i][j];
                         term[r + j] = self.as_fterm[i][j];
                         res[r + j] = self.as_fres[i][j];
                     }
                     if (k) std::memcpy(obs + r * w, self.as_fobs[i].data(), k * w * sizeof(float));
                     r += k;
                     rows_before += self.as_kind[i].size();
                 }
                 size_t s1[1] = { n }, s2[2] = { n, w };
                 nb::capsule o1(own, [](void* q) noexcept { delete[] static_cast<int64_t*>(q); });
                 nb::capsule o2(pr, [](void* q) noexcept { delete[] static_cast<float*>(q); });
                 nb::capsule o3(term, [](void* q) noexcept { delete[] static_cast<uint8_t*>(q); });
                 nb::capsule o4(res, [](void* q) noexcept { delete[] static_cast<float*>(q); });
                 nb::capsule o5(obs, [](void* q) noexcept { delete[] static_cast<float*>(q); });
                 return nb::make_tuple(nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(own, 1, s1, o1),
                                       nb::ndarray<nb::numpy, float, nb::ndim<1>>(pr, 1, s1, o2),
                                       nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>>(term, 1, s1, o3),
                                       nb::ndarray<nb::numpy, float, nb::ndim<1>>(res, 1, s1, o4),
                                       nb::ndarray<nb::numpy, float, nb::ndim<2>>(obs, 2, s2, o5));
             },
             "P56: the distinct outcomes of each before-roll row's die from the last step_flat_all, as (row -- the "
             "before-roll row's index in get_afterstates' order --, probability, finished game, its result from the "
             "decider's side, observation from the decider's side; zeros for a finished game).")
        .def("get_afterstates_with_faces_into", [](VectorizedBatchRunner& self, nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu> out) {
                 if (!self.capture_roll_faces) throw std::runtime_error("get_afterstates_with_faces_into: roll faces are off");
                 const size_t w = self.obs_width;
                 if (out.shape(1) != w) throw std::invalid_argument("get_afterstates_with_faces_into: out must be (rows, obs_width)");
                 const size_t E = self.num_envs;
                 std::vector<size_t> off(E + 1, 0), foff(E + 1, 0);
                 size_t cut = 0;
                 for (size_t i = 0; i < E; ++i) {
                     off[i + 1] = off[i] + self.as_kind[i].size();
                     foff[i + 1] = foff[i] + self.as_fprob[i].size();
                     cut += self.as_cut[i];
                 }
                 const size_t n = off[E], nf = foff[E];
                 int64_t* envs = new int64_t[std::max<size_t>(1, n)];
                 int8_t* sides = new int8_t[std::max<size_t>(1, n)];
                 int8_t* kinds = new int8_t[std::max<size_t>(1, n)];
                 int64_t* own = new int64_t[std::max<size_t>(1, nf)];
                 float* pr = new float[std::max<size_t>(1, nf)];
                 uint8_t* term = new uint8_t[std::max<size_t>(1, nf)];
                 float* res = new float[std::max<size_t>(1, nf)];
                 const bool fits = n + nf <= out.shape(0);
                 float* dst = out.data();
                 {
                     nb::gil_scoped_release release;
                     gomp_parallel_for(static_cast<int64_t>(E), [&](int64_t ii) {
                         const size_t i = static_cast<size_t>(ii);
                         const size_t k = self.as_kind[i].size(), kf = self.as_fprob[i].size();
                         for (size_t j = 0; j < k; ++j) {
                             envs[off[i] + j] = static_cast<int64_t>(i);
                             sides[off[i] + j] = self.as_side[i];
                             kinds[off[i] + j] = static_cast<int8_t>(self.as_kind[i][j]);
                         }
                         for (size_t j = 0; j < kf; ++j) {
                             own[foff[i] + j] = static_cast<int64_t>(off[i] + static_cast<size_t>(self.as_fown[i][j]));
                             pr[foff[i] + j] = self.as_fprob[i][j];
                             term[foff[i] + j] = self.as_fterm[i][j];
                             res[foff[i] + j] = self.as_fres[i][j];
                         }
                         if (fits) {
                             if (k) std::memcpy(dst + off[i] * w, self.as_obs[i].data(), k * w * sizeof(float));
                             if (kf) std::memcpy(dst + (n + foff[i]) * w, self.as_fobs[i].data(), kf * w * sizeof(float));
                         }
                     });
                 }
                 size_t s1[1] = { n }, s2[1] = { nf };
                 nb::capsule c1(envs, [](void* q) noexcept { delete[] static_cast<int64_t*>(q); });
                 nb::capsule c2(sides, [](void* q) noexcept { delete[] static_cast<int8_t*>(q); });
                 nb::capsule c3(kinds, [](void* q) noexcept { delete[] static_cast<int8_t*>(q); });
                 nb::capsule c4(own, [](void* q) noexcept { delete[] static_cast<int64_t*>(q); });
                 nb::capsule c5(pr, [](void* q) noexcept { delete[] static_cast<float*>(q); });
                 nb::capsule c6(term, [](void* q) noexcept { delete[] static_cast<uint8_t*>(q); });
                 nb::capsule c7(res, [](void* q) noexcept { delete[] static_cast<float*>(q); });
                 return nb::make_tuple(nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(envs, 1, s1, c1),
                                       nb::ndarray<nb::numpy, int8_t, nb::ndim<1>>(sides, 1, s1, c2),
                                       nb::ndarray<nb::numpy, int8_t, nb::ndim<1>>(kinds, 1, s1, c3),
                                       n, cut,
                                       nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(own, 1, s2, c4),
                                       nb::ndarray<nb::numpy, float, nb::ndim<1>>(pr, 1, s2, c5),
                                       nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>>(term, 1, s2, c6),
                                       nb::ndarray<nb::numpy, float, nb::ndim<1>>(res, 1, s2, c7), nf);
             }, nb::arg("out"),
             "P56: get_afterstates_into and get_afterstate_faces_into in one call and one buffer: the rows' observations "
             "in out[:rows], then the outcomes' in out[rows:rows + outcomes], gathered in parallel: (envs, sides, kinds, "
             "rows, walks cut, outcome row, probability, finished game, result, outcomes). Nothing is written when `out` "
             "has fewer than rows + outcomes rows.")
        .def("get_afterstate_faces_into", [](VectorizedBatchRunner& self, nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu> out) {
                 if (!self.capture_roll_faces) throw std::runtime_error("get_afterstate_faces_into: roll faces are off");
                 const size_t w = self.obs_width;
                 if (out.shape(1) != w) throw std::invalid_argument("get_afterstate_faces_into: out must be (rows, obs_width)");
                 std::vector<size_t> off(self.num_envs + 1, 0);
                 size_t rows_before = 0;
                 for (size_t i = 0; i < self.num_envs; ++i) off[i + 1] = off[i] + self.as_fprob[i].size();
                 const size_t n = off[self.num_envs];
                 int64_t* own = new int64_t[std::max<size_t>(1, n)];
                 float* pr = new float[std::max<size_t>(1, n)];
                 uint8_t* term = new uint8_t[std::max<size_t>(1, n)];
                 float* res = new float[std::max<size_t>(1, n)];
                 for (size_t i = 0; i < self.num_envs; ++i) {
                     for (size_t j = 0; j < self.as_fprob[i].size(); ++j) {
                         own[off[i] + j] = static_cast<int64_t>(rows_before + static_cast<size_t>(self.as_fown[i][j]));
                         pr[off[i] + j] = self.as_fprob[i][j];
                         term[off[i] + j] = self.as_fterm[i][j];
                         res[off[i] + j] = self.as_fres[i][j];
                     }
                     rows_before += self.as_kind[i].size();
                 }
                 if (n <= out.shape(0)) {
                     float* dst = out.data();
                     nb::gil_scoped_release release;
                     gomp_parallel_for(static_cast<int64_t>(self.num_envs), [&](int64_t i) {
                         const size_t k = self.as_fprob[i].size();
                         if (k) std::memcpy(dst + off[i] * w, self.as_fobs[i].data(), k * w * sizeof(float));
                     });
                 }
                 size_t s1[1] = { n };
                 nb::capsule o1(own, [](void* q) noexcept { delete[] static_cast<int64_t*>(q); });
                 nb::capsule o2(pr, [](void* q) noexcept { delete[] static_cast<float*>(q); });
                 nb::capsule o3(term, [](void* q) noexcept { delete[] static_cast<uint8_t*>(q); });
                 nb::capsule o4(res, [](void* q) noexcept { delete[] static_cast<float*>(q); });
                 return nb::make_tuple(nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(own, 1, s1, o1),
                                       nb::ndarray<nb::numpy, float, nb::ndim<1>>(pr, 1, s1, o2),
                                       nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>>(term, 1, s1, o3),
                                       nb::ndarray<nb::numpy, float, nb::ndim<1>>(res, 1, s1, o4), n);
             }, nb::arg("out"),
             "get_afterstate_faces with the observations written into `out` (float32, rows x obs_width; e.g. pinned) in "
             "parallel: (row, probability, finished game, result, outcomes). Nothing is written when `out` is too small.")
        .def("set_capture_afterstates", &VectorizedBatchRunner::set_capture_afterstates, nb::arg("on"),
             nb::arg("roll_faces") = false,
             "The afterstate critic's moments, captured by the runner as it steps (set_afterstate_envs picks the "
             "envs before each step_flat_all, get_afterstates() reads them after it).")
        .def("set_afterstate_envs", [](VectorizedBatchRunner& self, nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> pick) {
                 if (!self.capture_afterstates) throw std::runtime_error("set_afterstate_envs: capture is off (set_capture_afterstates)");
                 if (pick.shape(0) != self.num_envs) throw std::invalid_argument("set_afterstate_envs: one flag per env");
                 std::memcpy(self.as_pick.data(), pick.data(), self.num_envs);
             }, nb::arg("pick"),
             "Which envs' decisions the next step_flat_all walks (uint8 per env); cleared by that step.")
        .def("get_afterstates", [](VectorizedBatchRunner& self) {
                 if (!self.capture_afterstates) throw std::runtime_error("get_afterstates: capture is off (set_capture_afterstates)");
                 size_t n = 0, cut = 0;
                 for (size_t i = 0; i < self.num_envs; ++i) { n += self.as_kind[i].size(); cut += self.as_cut[i]; }
                 const size_t w = self.obs_width;
                 int64_t* envs = new int64_t[std::max<size_t>(1, n)];
                 int8_t* sides = new int8_t[std::max<size_t>(1, n)];
                 int8_t* kinds = new int8_t[std::max<size_t>(1, n)];
                 float* obs = new float[std::max<size_t>(1, n * w)];
                 size_t r = 0;
                 for (size_t i = 0; i < self.num_envs; ++i) {
                     const size_t k = self.as_kind[i].size();
                     if (k == 0) continue;
                     std::memcpy(obs + r * w, self.as_obs[i].data(), k * w * sizeof(float));
                     for (size_t j = 0; j < k; ++j) {
                         envs[r + j] = static_cast<int64_t>(i);
                         sides[r + j] = self.as_side[i];
                         kinds[r + j] = static_cast<int8_t>(self.as_kind[i][j]);
                     }
                     r += k;
                 }
                 size_t s1[1] = { n }, s2[2] = { n, w };
                 nb::capsule oe(envs, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
                 nb::capsule os(sides, [](void* p) noexcept { delete[] static_cast<int8_t*>(p); });
                 nb::capsule ok(kinds, [](void* p) noexcept { delete[] static_cast<int8_t*>(p); });
                 nb::capsule oo(obs, [](void* p) noexcept { delete[] static_cast<float*>(p); });
                 return nb::make_tuple(nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(envs, 1, s1, oe),
                                       nb::ndarray<nb::numpy, int8_t, nb::ndim<1>>(sides, 1, s1, os),
                                       nb::ndarray<nb::numpy, int8_t, nb::ndim<1>>(kinds, 1, s1, ok),
                                       nb::ndarray<nb::numpy, float, nb::ndim<2>>(obs, 2, s2, oo),
                                       cut);
             },
             "(envs, sides +1 US / -1 USSR, kinds 0 after the decision / 1 before a roll / 2 after it, observations "
             "rows x obs_width, walks dropped for length) of the last step_flat_all's picked envs, env by env, each "
             "walk in order.")
        .def("get_afterstates_into", [](VectorizedBatchRunner& self, nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu> out) {
                 if (!self.capture_afterstates) throw std::runtime_error("get_afterstates_into: capture is off (set_capture_afterstates)");
                 const size_t w = self.obs_width;
                 if (out.shape(1) != w) throw std::invalid_argument("get_afterstates_into: out must be (rows, obs_width)");
                 std::vector<size_t> off(self.num_envs + 1, 0);
                 size_t cut = 0;
                 for (size_t i = 0; i < self.num_envs; ++i) { off[i + 1] = off[i] + self.as_kind[i].size(); cut += self.as_cut[i]; }
                 const size_t n = off[self.num_envs];
                 int64_t* envs = new int64_t[std::max<size_t>(1, n)];
                 int8_t* sides = new int8_t[std::max<size_t>(1, n)];
                 int8_t* kinds = new int8_t[std::max<size_t>(1, n)];
                 for (size_t i = 0; i < self.num_envs; ++i) {
                     for (size_t j = 0; j < self.as_kind[i].size(); ++j) {
                         envs[off[i] + j] = static_cast<int64_t>(i);
                         sides[off[i] + j] = self.as_side[i];
                         kinds[off[i] + j] = static_cast<int8_t>(self.as_kind[i][j]);
                     }
                 }
                 if (n <= out.shape(0)) {
                     float* dst = out.data();
                     nb::gil_scoped_release release;
                     gomp_parallel_for(static_cast<int64_t>(self.num_envs), [&](int64_t i) {
                         const size_t k = self.as_kind[i].size();
                         if (k) std::memcpy(dst + off[i] * w, self.as_obs[i].data(), k * w * sizeof(float));
                     });
                 }
                 size_t s1[1] = { n };
                 nb::capsule oe(envs, [](void* p) noexcept { delete[] static_cast<int64_t*>(p); });
                 nb::capsule os(sides, [](void* p) noexcept { delete[] static_cast<int8_t*>(p); });
                 nb::capsule ok(kinds, [](void* p) noexcept { delete[] static_cast<int8_t*>(p); });
                 return nb::make_tuple(nb::ndarray<nb::numpy, int64_t, nb::ndim<1>>(envs, 1, s1, oe),
                                       nb::ndarray<nb::numpy, int8_t, nb::ndim<1>>(sides, 1, s1, os),
                                       nb::ndarray<nb::numpy, int8_t, nb::ndim<1>>(kinds, 1, s1, ok),
                                       n, cut);
             }, nb::arg("out"),
             "get_afterstates with the observations written into `out` (float32, rows x obs_width; the caller's, "
             "e.g. pinned host memory) in parallel instead of a new array: (envs, sides, kinds, rows, walks cut). "
             "When `out` has fewer than `rows` rows nothing is written; call again with a larger one (the rows stay "
             "until the next step_flat_all).")
        .def("set_capture_predeal", &VectorizedBatchRunner::set_capture_predeal, nb::arg("on"),
             "P33: record each env's turn-end park (after a turn's last action, before the deal) from both "
             "sides during step_flat_all's auto-advance; read it with get_predeal after the step.")
        .def("set_capture_tracks", &VectorizedBatchRunner::set_capture_tracks, nb::arg("on"),
             "Per-region exploiters: record, per env and card, the VP each Event moved during step_flat_all "
             "(every micro-step of it); read it with get_step_track_vp after the step.")
        .def("get_step_track_vp", [](VectorizedBatchRunner& self) {
                 if (!self.capture_tracks) throw std::runtime_error("get_step_track_vp: capture is off (set_capture_tracks)");
                 size_t shape[2] = { self.num_envs, kTrackCards };
                 return nb::ndarray<nb::numpy, int16_t, nb::ndim<2>>(self.track_vp.data(), 2, shape, self.track_vp.owner());
             },
             "(num_envs, 111) int16 view: row i, column c is the VP (+ US) card c's Event moved in env i during "
             "the last step_flat_all; overwritten by the next one, so copy it to keep it.")
        .def("get_predeal", [](VectorizedBatchRunner& self) {
                 if (!self.capture_predeal) throw std::runtime_error("get_predeal: capture is off (set_capture_predeal)");
                 size_t shape[2] = { self.num_envs, self.obs_width };
                 size_t fshape[1] = { self.num_envs };
                 // Each view holds its storage (SharedBuffer), so neither dropping the runner nor
                 // reallocating the buffers leaves it reading freed memory.
                 return nb::make_tuple(
                     nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>>(self.predeal_flag.data(), 1, fshape, self.predeal_flag.owner()).cast(),
                     nb::ndarray<nb::numpy, float, nb::ndim<2>>(self.predeal_us.data(), 2, shape, self.predeal_us.owner()).cast(),
                     nb::ndarray<nb::numpy, float, nb::ndim<2>>(self.predeal_ussr.data(), 2, shape, self.predeal_ussr.owner()).cast());
             },
             "(flags, obs_us, obs_ussr) of the last step: per env, whether it passed its turn-end park, and "
             "that position's observation from each side. Views into the runner: copy before the next step.")
        .def("get_observations", &VectorizedBatchRunner::get_observations)
        .def("get_action_masks", &VectorizedBatchRunner::get_action_masks)
        .def("get_decision_players", &VectorizedBatchRunner::get_decision_players)
        .def("get_applied_steps", [](const VectorizedBatchRunner& self) {
                 const size_t n = self.num_envs;
                 uint64_t* out = new uint64_t[std::max<size_t>(1, n)];
                 const std::vector<uint64_t> v = self.get_applied_steps();
                 std::copy(v.begin(), v.end(), out);
                 size_t shape[1] = { n };
                 nb::capsule own(out, [](void* q) noexcept { delete[] static_cast<uint64_t*>(q); });
                 return nb::ndarray<nb::numpy, uint64_t, nb::ndim<1>>(out, 1, shape, own);
             },
             "P67: per env, the steps step_flat_all has applied since the runner was made -- each accepted action, "
             "then each auto-advanced forced step and die (Engine::auto_advance_step's count), plain or keyed chance -- "
             "as a numpy uint64 array. Monotonic; read differences.")
        .def("get_afterstate_applied", [](const VectorizedBatchRunner& self) {
                 if (!self.capture_afterstates) throw std::runtime_error("get_afterstate_applied: capture is off (set_capture_afterstates)");
                 size_t n = 0;
                 for (const auto& v : self.as_applied) n += v.size();
                 uint64_t* out = new uint64_t[std::max<size_t>(1, n)];
                 uint64_t* at = out;
                 for (const auto& v : self.as_applied) at = std::copy(v.begin(), v.end(), at);
                 size_t shape[1] = { n };
                 nb::capsule own(out, [](void* q) noexcept { delete[] static_cast<uint64_t*>(q); });
                 return nb::ndarray<nb::numpy, uint64_t, nb::ndim<1>>(out, 1, shape, own);
             },
             "P67: each row's env's applied-step count (get_applied_steps' scale) at the moment the row was kept, in "
             "get_afterstates' order; a roll outcome of a before-roll row is at least one step later.")
        .def("get_predeal_applied", [](const VectorizedBatchRunner& self) {
                 if (!self.capture_predeal) throw std::runtime_error("get_predeal_applied: capture is off (set_capture_predeal)");
                 const size_t n = self.num_envs;
                 uint64_t* out = new uint64_t[std::max<size_t>(1, n)];
                 std::copy(self.predeal_applied.begin(), self.predeal_applied.end(), out);
                 size_t shape[1] = { n };
                 nb::capsule own(out, [](void* q) noexcept { delete[] static_cast<uint64_t*>(q); });
                 return nb::ndarray<nb::numpy, uint64_t, nb::ndim<1>>(out, 1, shape, own);
             },
             "P67: per env, its applied-step count (get_applied_steps' scale) at the turn-end park get_predeal "
             "holds; meaningful where get_predeal's flag is set.")
        .def("get_env_scalars", [](const VectorizedBatchRunner& self) {
                 const size_t n = self.num_envs;
                 int8_t* players = new int8_t[std::max<size_t>(1, n)];
                 int8_t* turns = new int8_t[std::max<size_t>(1, n)];
                 int8_t* vp = new int8_t[std::max<size_t>(1, n)];
                 bool* terminal = new bool[std::max<size_t>(1, n)];
                 float* utility = new float[std::max<size_t>(1, n)];
                 for (size_t i = 0; i < n; ++i) {
                     const ts::GameState& g = self.st(i);
                     const ts::Player p = g.ctx().decision_player != ts::Player::NONE ? g.ctx().decision_player : g.phasing_player;
                     players[i] = static_cast<int8_t>(p);
                     turns[i] = static_cast<int8_t>(g.turn);
                     vp[i] = g.victory_points;
                     terminal[i] = ts::Engine::is_terminal(g);
                     utility[i] = ts::Engine::get_terminal_utility(g);
                 }
                 size_t shape[1] = { n };
                 nb::capsule o1(players, [](void* q) noexcept { delete[] static_cast<int8_t*>(q); });
                 nb::capsule o2(turns, [](void* q) noexcept { delete[] static_cast<int8_t*>(q); });
                 nb::capsule o3(vp, [](void* q) noexcept { delete[] static_cast<int8_t*>(q); });
                 nb::capsule o4(terminal, [](void* q) noexcept { delete[] static_cast<bool*>(q); });
                 nb::capsule o5(utility, [](void* q) noexcept { delete[] static_cast<float*>(q); });
                 return nb::make_tuple(nb::ndarray<nb::numpy, int8_t, nb::ndim<1>>(players, 1, shape, o1),
                                       nb::ndarray<nb::numpy, int8_t, nb::ndim<1>>(turns, 1, shape, o2),
                                       nb::ndarray<nb::numpy, int8_t, nb::ndim<1>>(vp, 1, shape, o3),
                                       nb::ndarray<nb::numpy, bool, nb::ndim<1>>(terminal, 1, shape, o4),
                                       nb::ndarray<nb::numpy, float, nb::ndim<1>>(utility, 1, shape, o5));
             },
             "(decision players, turns, victory points, terminals, terminal utilities) per env as numpy arrays in "
             "one call: get_decision_players / get_turns / get_victory_points / get_terminals / "
             "get_terminal_utilities without five Python lists.")
        .def("get_opponent_targets_into", [](const VectorizedBatchRunner& self,
                                             nb::ndarray<uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> choices,
                                             nb::ndarray<uint8_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> hands) {
                 // P59's opponent heads (--aux-opp-card / --aux-opp-hand): per env, whether its decision opens a card
                 // play (last_play::opens_card_play), and the cards the decider's opponent holds -- the true hand, a
                 // training target only.
                 const size_t n = self.num_envs;
                 if (choices.shape(0) != n || hands.shape(0) != n || hands.shape(1) != 110)
                     throw std::invalid_argument("get_opponent_targets_into: choices (num_envs,), hands (num_envs, 110)");
                 uint8_t* ch = choices.data();
                 uint8_t* hd = hands.data();
                 nb::gil_scoped_release release;
                 for (size_t i = 0; i < n; ++i) {
                     const ts::GameState& g = self.st(i);
                     const ts::Player p = g.ctx().decision_player != ts::Player::NONE ? g.ctx().decision_player
                                                                                       : g.phasing_player;
                     const ts::Player opp = ts::get_opponent(p);
                     ch[i] = (!ts::Engine::is_terminal(g) && ts::last_play::opens_card_play(g)) ? 1 : 0;
                     for (size_t c = 1; c <= 110; ++c)
                         hd[i * 110 + (c - 1)] = (opp != ts::Player::NONE && ts::in_hand_of(g.card_locations[c], opp)) ? 1 : 0;
                 }
             }, nb::arg("choices"), nb::arg("hands"),
             "P59: per env, write into `choices` (uint8, num_envs) whether the decision opens a card play (a headline "
             "choice, or the phasing side's card choice on the round's own frame), and into `hands` (uint8, num_envs x "
             "110) the cards the decider's opponent holds -- the true hand, a training target only.")
        .def("priority_wanted", &VectorizedBatchRunner::priority_wanted,
             "P43 V3: per env, whether its decision opens a CANONICAL_LEARNED run whose order has not been given.")
        .def("set_run_priority", &VectorizedBatchRunner::set_run_priority, nb::arg("env_index"), nb::arg("ranks"),
             "P43 V3: give env `env_index`'s pending run its order (ranks[c]: country c's rank, 0 = highest).")
        .def("get_terminals", &VectorizedBatchRunner::get_terminals)
        .def("get_terminal_utilities", &VectorizedBatchRunner::get_terminal_utilities)
        .def("get_victory_points", &VectorizedBatchRunner::get_victory_points)
        .def("get_opponent_hands", &VectorizedBatchRunner::get_opponent_hands)
        .def("get_turns", &VectorizedBatchRunner::get_turns)
        // A copy of one env's position. It used to be a reference into the runner, through which
        // Python could change an env's state behind the runner's back (and saw it change when the
        // runner stepped); the slot's legal mask is only trustworthy if every write goes through
        // the slot. Write a position back with set_state.
        .def("get_state", [](const VectorizedBatchRunner& self, size_t idx) -> ts::GameState {
            if (idx >= self.num_envs) throw nb::index_error("env index out of range");
            return self.st(idx);
        }, nb::arg("idx"))
        // Write a whole GameState into one slot, so an environment can be started from a
        // saved mid-game position instead of a fresh deal. GameState is trivially
        // copyable, so this is a plain struct assignment. get_state hands back a mutable
        // reference, but only the top DecisionContext is exposed -- not the ctx_stack --
        // so copying field by field from Python cannot restore a position captured during
        // nested card resolution, and would corrupt it silently.
        .def("set_state", [](VectorizedBatchRunner& self, size_t idx, const ts::GameState& s) {
            if (idx >= self.num_envs) throw nb::index_error("env index out of range");
            self.slots[idx] = ts::CachedState(s);
            self.seat(idx);   // the position's seats are this env's models, whoever saved it
        }, nb::arg("idx"), nb::arg("state"))
        .def("compute_useful_actions_potentials", [](VectorizedBatchRunner& self, const std::vector<int8_t>& acting_players) {
            size_t n = self.num_envs;
            std::vector<float> potentials(n);
            gomp_parallel_for(static_cast<int64_t>(n), [&](int64_t i) {
                // Strategic potential Phi(s) strictly defined from US perspective
                potentials[i] = ts::Scoring::compute_useful_actions_potential(self.st(static_cast<size_t>(i)), ts::Player::US);
            });
            return potentials;
        });

    // Effect Bits module constants
    auto eb = m.def_submodule("EffectBits");
    eb.attr("NATO_ACTIVE") = ts::effect_bits::NATO_ACTIVE;
    eb.attr("NATO_CANCELED_FRANCE") = ts::effect_bits::NATO_CANCELED_FRANCE;
    eb.attr("NATO_CANCELED_WEST_GERMANY") = ts::effect_bits::NATO_CANCELED_WEST_GERMANY;
    eb.attr("MARSHALL_PLAN_PLAYED") = ts::effect_bits::MARSHALL_PLAN_PLAYED;
    eb.attr("WARSAW_PACT_PLAYED") = ts::effect_bits::WARSAW_PACT_PLAYED;
    eb.attr("US_JAPAN_PACT_ACTIVE") = ts::effect_bits::US_JAPAN_PACT_ACTIVE;
    eb.attr("CONTAINMENT_ACTIVE") = ts::effect_bits::CONTAINMENT_ACTIVE;
    eb.attr("PURGE_US_ACTIVE") = ts::effect_bits::PURGE_US_ACTIVE;
    eb.attr("PURGE_USSR_ACTIVE") = ts::effect_bits::PURGE_USSR_ACTIVE;
    eb.attr("VIETNAM_REVOLTS_ACTIVE") = ts::effect_bits::VIETNAM_REVOLTS_ACTIVE;
    eb.attr("FORMOSAN_RESOLUTION_ACTIVE") = ts::effect_bits::FORMOSAN_RESOLUTION_ACTIVE;
    eb.attr("CMC_ACTIVE_US") = ts::effect_bits::CMC_ACTIVE_US;
    eb.attr("CMC_ACTIVE_USSR") = ts::effect_bits::CMC_ACTIVE_USSR;
    eb.attr("NUCLEAR_SUBS_ACTIVE") = ts::effect_bits::NUCLEAR_SUBS_ACTIVE;
    eb.attr("QUAGMIRE_ACTIVE") = ts::effect_bits::QUAGMIRE_ACTIVE;
    eb.attr("BEAR_TRAP_ACTIVE") = ts::effect_bits::BEAR_TRAP_ACTIVE;
    eb.attr("SALT_ACTIVE") = ts::effect_bits::SALT_ACTIVE;
    eb.attr("WE_WILL_BURY_YOU_PENDING") = ts::effect_bits::WE_WILL_BURY_YOU_PENDING;
    eb.attr("BREZHNEV_DOCTRINE_ACTIVE") = ts::effect_bits::BREZHNEV_DOCTRINE_ACTIVE;
    eb.attr("FLOWER_POWER_ACTIVE") = ts::effect_bits::FLOWER_POWER_ACTIVE;
    eb.attr("U2_INCIDENT_ACTIVE") = ts::effect_bits::U2_INCIDENT_ACTIVE;
    eb.attr("SHUTTLE_DIPLOMACY_ACTIVE") = ts::effect_bits::SHUTTLE_DIPLOMACY_ACTIVE;
    eb.attr("DEATH_SQUADS_US") = ts::effect_bits::DEATH_SQUADS_US;
    eb.attr("DEATH_SQUADS_USSR") = ts::effect_bits::DEATH_SQUADS_USSR;
    eb.attr("CAMP_DAVID_PLAYED") = ts::effect_bits::CAMP_DAVID_PLAYED;
    eb.attr("IRON_LADY_PLAYED") = ts::effect_bits::IRON_LADY_PLAYED;
    eb.attr("NORTH_SEA_OIL_PLAYED") = ts::effect_bits::NORTH_SEA_OIL_PLAYED;
    eb.attr("NORTH_SEA_OIL_ACTIVE") = ts::effect_bits::NORTH_SEA_OIL_ACTIVE;
    eb.attr("THE_REFORMER_PLAYED") = ts::effect_bits::THE_REFORMER_PLAYED;
    eb.attr("IRAN_CONTRA_ACTIVE") = ts::effect_bits::IRAN_CONTRA_ACTIVE;
    eb.attr("EVIL_EMPIRE_PLAYED") = ts::effect_bits::EVIL_EMPIRE_PLAYED;
    eb.attr("ALDRICH_AMES_ACTIVE") = ts::effect_bits::ALDRICH_AMES_ACTIVE;
    eb.attr("JOHN_PAUL_II_PLAYED") = ts::effect_bits::JOHN_PAUL_II_PLAYED;
    eb.attr("NORAD_ACTIVE") = ts::effect_bits::NORAD_ACTIVE;
    eb.attr("YURI_AND_SAMANTHA_ACTIVE") = ts::effect_bits::YURI_AND_SAMANTHA_ACTIVE;
    eb.attr("AWACS_PLAYED") = ts::effect_bits::AWACS_PLAYED;
    eb.attr("IRANIAN_HOSTAGE_CRISIS_PLAY") = ts::effect_bits::IRANIAN_HOSTAGE_CRISIS_PLAY;
    eb.attr("WILLY_BRANDT_PLAYED") = ts::effect_bits::WILLY_BRANDT_PLAYED;
    eb.attr("TEAR_DOWN_THIS_WALL_PLAYED") = ts::effect_bits::TEAR_DOWN_THIS_WALL_PLAYED;
    eb.attr("CHERNOBYL_ACTIVE") = ts::effect_bits::CHERNOBYL_ACTIVE;
    eb.attr("CHERNOBYL_REGION_SHIFT") = ts::effect_bits::CHERNOBYL_REGION_SHIFT;
    eb.attr("CHERNOBYL_REGION_MASK") = ts::effect_bits::CHERNOBYL_REGION_MASK;
    eb.attr("SPACE_US_ATTEMPT_1") = ts::effect_bits::SPACE_US_ATTEMPT_1;
    eb.attr("SPACE_US_ATTEMPT_2") = ts::effect_bits::SPACE_US_ATTEMPT_2;
    eb.attr("SPACE_USSR_ATTEMPT_1") = ts::effect_bits::SPACE_USSR_ATTEMPT_1;
    eb.attr("SPACE_USSR_ATTEMPT_2") = ts::effect_bits::SPACE_USSR_ATTEMPT_2;
    eb.attr("DEFCON_SUICIDE_PROVOKED") = ts::effect_bits::DEFCON_SUICIDE_PROVOKED;
    eb.attr("CMC_SUICIDE_LOSS") = ts::effect_bits::CMC_SUICIDE_LOSS;
    eb.attr("EUROPE_CONTROL_WIN") = ts::effect_bits::EUROPE_CONTROL_WIN;
    eb.attr("HELD_SCORING_LOSS") = ts::effect_bits::HELD_SCORING_LOSS;
    eb.attr("WARGAMES_END") = ts::effect_bits::WARGAMES_END;
}
