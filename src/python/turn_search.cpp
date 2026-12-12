#include "bindings.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

#include "cppanatron/codec.hpp"
#include "cppanatron/tracker.hpp"
#include "cppanatron/turn_search.hpp"

namespace cppanatron::python {
namespace {

template <typename T>
using OutputMatrix = nb::ndarray<T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
template <typename T>
using InputMatrix = nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

}  // namespace

void bind_turn_search(nb::module_& module) {
    nb::class_<TurnSearchConfig>(
        module, "TurnSearchConfig",
        "Settings of the whole-turn search (``TurnSearchPool``): Clairo's method, a\n"
        "setting named as there where it means the same and at its default there.\n"
        "The plan of the searching seat's own turn (``depth``, ``beam``, ``topk``,\n"
        "``pmin``, ``chance_plan``), sure wins (``win_*``), the opponent's reply\n"
        "(``reply_*``; ``reply_plans = 0``: none), the second turn (``ply2_*``;\n"
        "``ply2_plans = 0``: none), the play-outs (``finalists``, ``samples``,\n"
        "``rounds``, ``turns``, ``end_reach``, ``end_turns``, ``blend``, ``gap``,\n"
        "``stop_z``, ``greedy``, ``streams``, ``control``, ``end_own``, ``anchor_se``;\n"
        "``rounds = 0``: none) and the deals of the hidden cards (``worlds``). Set the\n"
        "fields after construction.")
        .def(nb::init<>())
        .def_rw("depth", &TurnSearchConfig::depth)
        .def_rw("beam", &TurnSearchConfig::beam)
        .def_rw("topk", &TurnSearchConfig::topk)
        .def_rw("pmin", &TurnSearchConfig::pmin)
        .def_rw("chance_plan", &TurnSearchConfig::chance_plan)
        .def_rw("win_reach", &TurnSearchConfig::win_reach)
        .def_rw("win_depth", &TurnSearchConfig::win_depth)
        .def_rw("win_nodes", &TurnSearchConfig::win_nodes)
        .def_rw("reply_plans", &TurnSearchConfig::reply_plans)
        .def_rw("reply_depth", &TurnSearchConfig::reply_depth)
        .def_rw("reply_beam", &TurnSearchConfig::reply_beam)
        .def_rw("reply_topk", &TurnSearchConfig::reply_topk)
        .def_rw("reply_pmin", &TurnSearchConfig::reply_pmin)
        .def_rw("reply_leaf_k", &TurnSearchConfig::reply_leaf_k)
        .def_rw("reply_leaf_gap", &TurnSearchConfig::reply_leaf_gap)
        .def_rw("ply2_plans", &TurnSearchConfig::ply2_plans)
        .def_rw("ply2_keep_all", &TurnSearchConfig::ply2_keep_all)
        .def_rw("ply2_depth", &TurnSearchConfig::ply2_depth)
        .def_rw("ply2_beam", &TurnSearchConfig::ply2_beam)
        .def_rw("ply2_topk", &TurnSearchConfig::ply2_topk)
        .def_rw("ply2_pmin", &TurnSearchConfig::ply2_pmin)
        .def_rw("ply2_gap", &TurnSearchConfig::ply2_gap)
        .def_rw("ply2_min_w", &TurnSearchConfig::ply2_min_w)
        .def_rw("ply2_opp_k", &TurnSearchConfig::ply2_opp_k)
        .def_rw("ply2_opp_gap", &TurnSearchConfig::ply2_opp_gap)
        .def_rw("ply2_opp_min_w", &TurnSearchConfig::ply2_opp_min_w)
        .def_rw("finalists", &TurnSearchConfig::finalists)
        .def_rw("samples", &TurnSearchConfig::samples)
        .def_rw("rounds", &TurnSearchConfig::rounds)
        .def_rw("turns", &TurnSearchConfig::turns)
        .def_rw("end_reach", &TurnSearchConfig::end_reach)
        .def_rw("end_turns", &TurnSearchConfig::end_turns)
        .def_rw("blend", &TurnSearchConfig::blend)
        .def_rw("gap", &TurnSearchConfig::gap)
        .def_rw("stop_z", &TurnSearchConfig::stop_z)
        .def_rw("greedy", &TurnSearchConfig::greedy)
        .def_rw("streams", &TurnSearchConfig::streams)
        .def_rw("control", &TurnSearchConfig::control)
        .def_rw("end_own", &TurnSearchConfig::end_own)
        .def_rw("anchor_se", &TurnSearchConfig::anchor_se)
        .def_rw("worlds", &TurnSearchConfig::worlds)
        .def_rw("max_players", &TurnSearchConfig::max_players)
        .def_rw("threads", &TurnSearchConfig::threads);

    nb::enum_<TurnStage>(module, "TurnStage", "What a network row of a turn search was asked for.")
        .value("PLAN", TurnStage::plan)
        .value("PLAN_VALUE", TurnStage::plan_value)
        .value("REPLY", TurnStage::reply)
        .value("REPLY_VALUE", TurnStage::reply_value)
        .value("PLY2", TurnStage::ply2)
        .value("PLY2_VALUE", TurnStage::ply2_value)
        .value("PLAYOUT", TurnStage::playout)
        .value("PLAYOUT_VALUE", TurnStage::playout_value)
        .value("CONTROL", TurnStage::control);

    nb::class_<TurnSearchStats>(module, "TurnSearchStats", "Counters of one turn search.")
        .def_ro("requested", &TurnSearchStats::requested, "Rows asked of the network, by ``TurnStage``.")
        .def_ro("sent", &TurnSearchStats::sent,
                "Of them, rows written to a batch (not answered by the cache or another row), by ``TurnStage``.")
        .def_prop_ro("policy_rows", &TurnSearchStats::policy_rows)
        .def_prop_ro("value_rows", &TurnSearchStats::value_rows)
        .def_prop_ro("policy_sent", &TurnSearchStats::policy_sent)
        .def_prop_ro("value_sent", &TurnSearchStats::value_sent)
        .def_ro("positions", &TurnSearchStats::positions, "Game copies stepped.")
        .def_ro("reply_trees", &TurnSearchStats::reply_trees)
        .def_ro("ply2_trees", &TurnSearchStats::ply2_trees)
        .def_ro("playouts", &TurnSearchStats::playouts)
        .def_ro("wins_found", &TurnSearchStats::wins_found)
        .def_ro("forced_chance_values", &TurnSearchStats::forced_chance_values,
                "Value rows asked of a position whose one legal action is a chance action.")
        .def_ro("rounds", &TurnSearchStats::rounds)
        .def_ro("lane", &TurnSearchStats::lane);

    nb::class_<TurnMove>(module, "TurnMove", "A first action a finished turn search compared.")
        .def_ro("action", &TurnMove::action)
        .def_ro("value", &TurnMove::value)
        .def_ro("playouts", &TurnMove::playouts)
        .def_ro("playout_mean", &TurnMove::playout_mean)
        .def_ro("gain", &TurnMove::gain)
        .def_ro("gain_se", &TurnMove::gain_se);

    module.def(
        "sure_win",
        [](const Game& game, int max_depth, int max_nodes) { return sure_win(game, max_depth, max_nodes); },
        nb::arg("game"), nb::arg("max_depth") = 10, nb::arg("max_nodes") = 20000,
        "The first action (an index into ``game.playable_actions``) of a line of this\n"
        "turn that wins for the player to move with no chance action on it, or None.");

    nb::class_<TurnSearchPool>(
        module, "TurnSearchPool",
        "Many whole-turn searches advanced together with pull-based inference, driven\n"
        "like ``SearchPool``: ``collect`` writes the rows the searches need next,\n"
        "``apply`` takes the network's outputs for them, and ``collect`` returns 0 once\n"
        "every search has its choice (``select``). A search given a tracker plays in\n"
        "worlds dealt from it and never reads the game's hidden cards. Two-player\n"
        "games only.")
        .def(
            "__init__",
            [](TurnSearchPool* self, std::shared_ptr<ActionCodec> codec,
               std::shared_ptr<ObservationEncoder> encoder, const TurnSearchConfig& config) {
                new (self) TurnSearchPool(std::move(codec), std::move(encoder), config);
            },
            nb::arg("codec"), nb::arg("encoder"), nb::arg("config") = TurnSearchConfig{})
        .def_prop_ro("config", &TurnSearchPool::config, nb::rv_policy::copy)
        .def_prop_ro("observation_size", &TurnSearchPool::observation_size)
        .def_prop_ro("action_size", &TurnSearchPool::action_size)
        .def_prop_ro("max_players", &TurnSearchPool::max_players)
        .def("__len__", &TurnSearchPool::size)
        .def("__contains__", &TurnSearchPool::contains, nb::arg("id"))
        .def_prop_ro("ids", &TurnSearchPool::ids)
        .def_prop_ro("pending", &TurnSearchPool::pending, "Rows of the last collect awaiting apply.")
        .def_prop_rw(
            "cache", &TurnSearchPool::cache, &TurnSearchPool::set_cache, nb::arg("cache").none(),
            "An EvalCache shared with the other pools of the same network (None: none).")
        .def(
            "add",
            [](TurnSearchPool& pool, const Game& game, std::uint64_t seed, const HandTracker* tracker,
               std::optional<TrackerMode> deal) { return pool.add(game, seed, tracker, deal); },
            nb::arg("game"), nb::arg("seed") = 0, nb::arg("tracker") = nb::none(), nb::kw_only(),
            nb::arg("deal") = nb::none(),
            "Start a search for ``game``'s player to move; returns its id. With a\n"
            "``tracker`` (which must follow that player) the search plays in worlds\n"
            "dealt from it (``deal``: ``sample_world``'s); without one it reads ``game``\n"
            "as given, hidden cards included.")
        .def(
            "collect",
            [](TurnSearchPool& pool, OutputMatrix<float> observations, OutputVector<std::int64_t> ids) {
                if (observations.shape(1) != pool.observation_size()) {
                    throw std::invalid_argument("observation rows must be observation_size wide");
                }
                if (ids.shape(0) > observations.shape(0)) {
                    throw std::invalid_argument("ids has more rows than observations");
                }
                nb::gil_scoped_release release;
                return pool.collect(
                    std::span<float>(observations.data(), observations.shape(0) * observations.shape(1)),
                    std::span<std::int64_t>(ids.data(), ids.shape(0)));
            },
            nb::arg("observations").noconvert(), nb::arg("ids").noconvert(),
            "Write up to ``len(ids)`` rows the searches need (float32\n"
            "[B, observation_size]) and the search each was first asked by; returns\n"
            "the number of rows, 0 once every search is done.")
        .def(
            "apply",
            [](TurnSearchPool& pool, InputMatrix<float> logits, InputMatrix<float> values) {
                if (logits.shape(0) != pool.pending() || logits.shape(1) != pool.action_size()) {
                    throw std::invalid_argument("logits must be [n, action_size] for the n collected rows");
                }
                if (values.shape(0) != pool.pending() ||
                    values.shape(1) != static_cast<std::size_t>(pool.max_players())) {
                    throw std::invalid_argument("values must be [n, max_players] for the n collected rows");
                }
                nb::gil_scoped_release release;
                pool.apply(
                    std::span<const float>(logits.data(), logits.shape(0) * logits.shape(1)),
                    std::span<const float>(values.data(), values.shape(0) * values.shape(1)));
            },
            nb::arg("logits"), nb::arg("values"),
            "The outputs of the last collect's rows: ``logits`` float32 [n, action_size],\n"
            "``values`` float32 [n, max_players] (seat-relative win probabilities).")
        .def("cancel", &TurnSearchPool::cancel, "Withdraw the last collect's rows: the next collect asks them again.")
        .def(
            "pending_game", &TurnSearchPool::pending_game, nb::arg("row"), nb::rv_policy::copy,
            "A copy of the position of a pending row.")
        .def("done", &TurnSearchPool::done, nb::arg("id"))
        .def("select", &TurnSearchPool::select, nb::arg("id"), "The action index to play.")
        .def("value", &TurnSearchPool::value, nb::arg("id"), "The chosen action's value for the searching seat.")
        .def("moves", &TurnSearchPool::moves, nb::arg("id"),
             "The first actions compared at the end (``TurnMove``), best first.")
        .def(
            "playout_results",
            [](const TurnSearchPool& pool, std::int64_t id) {
                std::vector<double> results;
                std::vector<double> raw;
                pool.playout_results(id, results, raw);
                return nb::make_tuple(to_numpy(std::move(results)), to_numpy(std::move(raw)));
            },
            nb::arg("id"),
            "``(results, raw)``: every candidate's play-out results in the order of\n"
            "``moves`` (less the luck correction) and the same before the correction.")
        .def("playout_dice", &TurnSearchPool::playout_dice, nb::arg("id"), nb::arg("move"), nb::arg("sample"),
             "The dice totals a first-round play-out of a candidate rolled, in order.")
        .def("stats", &TurnSearchPool::stats, nb::arg("id"))
        .def("remove", &TurnSearchPool::remove, nb::arg("id"));
}

}  // namespace cppanatron::python
