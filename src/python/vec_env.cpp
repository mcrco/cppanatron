#include "bindings.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "cppanatron/tracker.hpp"
#include "cppanatron/value_player.hpp"
#include "cppanatron/vec_env.hpp"

namespace cppanatron::python {
namespace {

using SeatSpec = std::variant<SeatKind, std::string>;

SeatKind seat_kind(const SeatSpec& spec) {
    if (const auto* kind = std::get_if<SeatKind>(&spec)) {
        return *kind;
    }
    const std::string& name = std::get<std::string>(spec);
    if (name == "learner") {
        return SeatKind::learner;
    }
    if (name == "value" || name == "F") {
        return SeatKind::value;
    }
    if (name == "random" || name == "R") {
        return SeatKind::random;
    }
    throw std::invalid_argument("seat kinds are learner, value (F) or random (R), not " + name);
}

template <typename T, int Dims>
using Buffer = nb::ndarray<T, nb::ndim<Dims>, nb::c_contig, nb::device::cpu>;

/** A shared map from a CatanMap, a MapSpec or its dict. */
std::shared_ptr<const CatanMap> map_from_python(nb::handle value) {
    if (nb::isinstance<CatanMap>(value)) {
        return nb::cast<std::shared_ptr<const CatanMap>>(value);
    }
    nb::object module = nb::module_::import_("cppanatron._core");
    return nb::cast<std::shared_ptr<const CatanMap>>(module.attr("CatanMap").attr("from_spec")(value));
}

GameStart game_start(const nb::dict& game) {
    for (auto [key, value] : game) {
        (void)value;
        const std::string name = nb::cast<std::string>(key);
        if (name != "env" && name != "map" && name != "game_seed" && name != "seats" &&
            name != "bot_seed" && name != "scenario" && name != "lineup_slots") {
            throw std::invalid_argument("unknown scheduled game field " + name);
        }
    }
    for (const char* required : {"env", "map", "game_seed", "seats"}) {
        if (!game.contains(required)) {
            throw std::invalid_argument(std::string("a scheduled game needs ") + required);
        }
    }
    GameStart start;
    start.env = nb::cast<int>(game["env"]);
    start.map = map_from_python(game["map"]);
    start.game_seed = nb::cast<std::uint64_t>(game["game_seed"]);
    for (const SeatSpec& seat : nb::cast<std::vector<SeatSpec>>(game["seats"])) {
        start.seats.push_back(seat_kind(seat));
    }
    if (game.contains("bot_seed")) {
        start.bot_seed = nb::cast<std::uint64_t>(game["bot_seed"]);
    }
    if (game.contains("scenario")) {
        start.scenario = nb::cast<int>(game["scenario"]);
    }
    if (game.contains("lineup_slots") && !game["lineup_slots"].is_none()) {
        start.lineup_slots = nb::cast<std::vector<int>>(game["lineup_slots"]);
    }
    return start;
}

/** A VecEnv and the NumPy buffers it writes, which it keeps alive. */
struct PyVecEnv {
    explicit PyVecEnv(VecEnvConfig config) : env(std::move(config)) {}

    VecEnv env;
    nb::dict buffers;
};

template <typename T, int Dims>
T* checked(nb::handle array, const char* name, std::size_t rows, std::size_t columns = 0) {
    Buffer<T, Dims> buffer;
    try {
        buffer = nb::cast<Buffer<T, Dims>>(array, false);
    } catch (const nb::cast_error&) {
        throw std::invalid_argument(
            std::string(name) + " must be a C-contiguous " + std::to_string(Dims) +
            "-d NumPy array of the documented dtype");
    }
    if (buffer.shape(0) != rows || (Dims == 2 && buffer.shape(Dims - 1) != columns)) {
        throw std::invalid_argument(std::string(name) + " has the wrong shape");
    }
    return buffer.data();
}

/**
 * A flag buffer: uint8, or NumPy bool (one byte holding 0 or 1, as PufferLib
 * allocates terminals and truncations), which the engine writes as uint8.
 */
std::uint8_t* checked_flags(nb::handle array, const char* name, std::size_t rows) {
    if (nb::isinstance<Buffer<bool, 1>>(array)) {
        return reinterpret_cast<std::uint8_t*>(checked<bool, 1>(array, name, rows));
    }
    return checked<std::uint8_t, 1>(array, name, rows);
}

nb::dict bucket_to_python(const EpisodeStats::Bucket& bucket, std::size_t seats) {
    nb::dict result;
    const auto episodes = static_cast<double>(bucket.episodes);
    const auto mean = [&](std::uint64_t value) -> nb::object {
        return bucket.episodes == 0 ? nb::cast(0.0)
                                    : nb::cast(static_cast<double>(value) / episodes);
    };
    result["episodes"] = bucket.episodes;
    result["truncated"] = mean(bucket.truncated);
    result["length"] = mean(bucket.turns);
    result["decisions"] = mean(bucket.decisions);
    result["learner_win"] = mean(bucket.learner_wins);
    result["learner_seats"] = mean(bucket.learner_seats);
    result["stuck"] = mean(bucket.stuck);
    // Final victory points are means over the episodes with a winner.
    const auto won = static_cast<double>(bucket.episodes - bucket.truncated);
    const auto won_mean = [&](double value) -> nb::object {
        return bucket.episodes == bucket.truncated ? nb::cast(0.0) : nb::cast(value / won);
    };
    result["winner_vp"] = won_mean(static_cast<double>(bucket.winner_points));
    result["loser_vp"] = won_mean(bucket.loser_points);
    result["total_vp"] = won_mean(static_cast<double>(bucket.total_points));
    result["dev_bought"] = mean(bucket.development_cards_bought);
    result["dev_deck_empty"] = mean(bucket.development_deck_empty);
    result["army_changes"] = mean(bucket.army_changes);
    result["road_changes"] = mean(bucket.road_changes);
    result["army_awarded"] = mean(bucket.army_awarded);
    result["road_awarded"] = mean(bucket.road_awarded);
    nb::list seat_wins;
    for (std::size_t seat = 0; seat < seats; ++seat) {
        seat_wins.append(mean(bucket.seat_wins[seat]));
    }
    result["seat_win"] = seat_wins;
    return result;
}

}  // namespace

void bind_vec_env(nb::module_& module) {
    nb::enum_<SeatKind>(
        module, "SeatKind",
        "Who plays a seat: the LEARNER, the VALUE expert (Catanatron's F) or\n"
        "RANDOM. Strings 'learner', 'value'/'F', 'random'/'R' work too.")
        .value("LEARNER", SeatKind::learner)
        .value("VALUE", SeatKind::value)
        .value("RANDOM", SeatKind::random);

    const Scenario defaults;
    nb::class_<Scenario>(
        module, "Scenario",
        "One kind of game a VecEnv plays: seats, rules, maps, opponents, turn limit\n"
        "and sampling weight.")
        .def(
            "__init__",
            [](Scenario* self, int num_players, std::optional<GameRules> rules,
               std::vector<std::shared_ptr<const CatanMap>> maps, MapType map_type,
               NumberPlacement number_placement, std::optional<std::vector<SeatSpec>> seats,
               bool shuffle_seats, int turn_limit, double weight, ValueEnemies value_enemies) {
                Scenario scenario;
                scenario.num_players = num_players;
                scenario.rules = rules.value_or(GameRules{});
                scenario.maps = std::move(maps);
                scenario.map_type = map_type;
                scenario.number_placement = number_placement;
                if (seats.has_value()) {
                    for (const SeatSpec& seat : *seats) {
                        scenario.seats.push_back(seat_kind(seat));
                    }
                }
                scenario.shuffle_seats = shuffle_seats;
                scenario.turn_limit = turn_limit;
                scenario.weight = weight;
                scenario.value_enemies = value_enemies;
                new (self) Scenario(std::move(scenario));
            },
            nb::kw_only(), nb::arg("num_players") = defaults.num_players,
            nb::arg("rules") = nb::none(),
            nb::arg("maps") = std::vector<std::shared_ptr<const CatanMap>>{},
            nb::arg("map_type") = defaults.map_type,
            nb::arg("number_placement") = defaults.number_placement,
            nb::arg("seats") = nb::none(), nb::arg("shuffle_seats") = defaults.shuffle_seats,
            nb::arg("turn_limit") = defaults.turn_limit, nb::arg("weight") = defaults.weight,
            nb::arg("value_enemies") = defaults.value_enemies,
            "``maps`` is a pool of shared CatanMaps drawn uniformly at each reset;\n"
            "without it every reset draws a fresh ``map_type`` board. ``seats`` lists\n"
            "a SeatKind per seat (default: all learners), shuffled per reset with\n"
            "``shuffle_seats``. Games are truncated at ``turn_limit`` turns.")
        .def_ro("num_players", &Scenario::num_players)
        .def_ro("rules", &Scenario::rules)
        .def_ro("maps", &Scenario::maps)
        .def_ro("map_type", &Scenario::map_type)
        .def_ro("number_placement", &Scenario::number_placement)
        .def_ro("seats", &Scenario::seats)
        .def_ro("shuffle_seats", &Scenario::shuffle_seats)
        .def_ro("turn_limit", &Scenario::turn_limit)
        .def_ro("weight", &Scenario::weight)
        .def_ro("value_enemies", &Scenario::value_enemies);

    nb::class_<PyVecEnv>(
        module, "VecEnv",
        "Many games stepped together for PufferLib-style training (DESIGN 1.4).\n\n"
        "Each env has ``max_players`` rows (row = env * max_players + seat). After\n"
        "``bind`` (or ``allocate``) and ``reset``, every ``step`` reads the actions\n"
        "of acting rows, plays forced moves and bot seats until a learner must\n"
        "decide, and writes every row. A finished game sets rewards (1 to the\n"
        "winner) and terminal flags on all of the env's rows; a game cut off at\n"
        "the turn limit pays nothing and sets both terminal and truncation flags\n"
        "(PufferLib's GAE reads terminals only). Either way the same step's\n"
        "observations are already the next game's.")
        .def(
            "__init__",
            [](PyVecEnv* self, std::vector<Scenario> scenarios, int num_envs,
               std::optional<EncoderDims> dims, InfoLevel level, std::uint64_t seed,
               int num_threads, float vp_reward, bool encode_waiting, bool auto_reset,
               std::optional<InfoLevel> critic_level, bool trackers, TrackerMode tracker_mode,
               bool dice_state, bool chance_outcomes, double chance_fraction,
               bool move_outcomes) {
                VecEnvConfig config;
                if (!dims.has_value()) {
                    std::vector<std::shared_ptr<const CatanMap>> maps;
                    int players = 2;
                    for (const Scenario& scenario : scenarios) {
                        players = std::max(players, scenario.num_players);
                        maps.insert(maps.end(), scenario.maps.begin(), scenario.maps.end());
                        if (scenario.maps.empty()) {
                            maps.push_back(std::make_shared<const CatanMap>(CatanMap::build(
                                scenario.map_type, 0, scenario.number_placement)));
                        }
                    }
                    dims = EncoderDims::covering(maps, players);
                }
                config.scenarios = std::move(scenarios);
                config.num_envs = num_envs;
                config.dims = *dims;
                config.level = level;
                config.seed = seed;
                config.num_threads = num_threads;
                config.vp_reward = vp_reward;
                config.encode_waiting = encode_waiting;
                config.auto_reset = auto_reset;
                config.critic_level = critic_level;
                config.dice_state = dice_state;
                config.chance_outcomes = chance_outcomes;
                config.chance_fraction = chance_fraction;
                config.move_outcomes = move_outcomes;
                config.trackers = trackers;
                config.tracker_mode = tracker_mode;
                new (self) PyVecEnv(std::move(config));
            },
            nb::arg("scenarios"), nb::kw_only(), nb::arg("num_envs") = 1,
            nb::arg("dims") = nb::none(), nb::arg("level") = InfoLevel::private_,
            nb::arg("seed") = 0, nb::arg("num_threads") = 1, nb::arg("vp_reward") = 0.0F,
            nb::arg("encode_waiting") = false, nb::arg("auto_reset") = true,
            nb::arg("critic_level") = nb::none(), nb::arg("trackers") = false,
            nb::arg("tracker_mode") = TrackerMode::pool, nb::arg("dice_state") = false,
            nb::arg("chance_outcomes") = false, nb::arg("chance_fraction") = 1.0,
            nb::arg("move_outcomes") = false,
            "``dims`` defaults to the smallest covering every scenario's maps and\n"
            "players. ``vp_reward`` > 0 adds that much per victory point to win\n"
            "gained as shaping. ``encode_waiting`` also encodes learner rows that\n"
            "wait (otherwise zeros with the no-op mask).\n\n"
            "``auto_reset=False`` is schedule mode, for evaluation: ``reset`` leaves\n"
            "every env idle, ``start_games`` puts exact games (map, seeds, seats) into\n"
            "idle envs, a finished env stays idle, and ``pop_finished`` reports how\n"
            "each game ended. Pass ``dims`` covering the maps you will schedule.\n\n"
            "``critic_level`` (an InfoLevel) appends a critic block to every encoded\n"
            "row: the players block at that level, the only block that differs\n"
            "between levels (see ``layout()``).\n\n"
            "``trackers=True`` keeps a HandTracker per learner seat, fed every\n"
            "transition in the env (learner, forced and bot moves) and the seat's own\n"
            "options, for determinized search and belief agents (``tracker(e, seat)``);\n"
            "``tracker_mode`` is theirs (``TrackerMode.EXACT`` keeps the posterior\n"
            "over hidden steals; an exact tracker can still deal the pool).\n\n"
            "``dice_state=True`` adds the dice state to every row's global block and\n"
            "tiles (GraphEncoder's ``dice_state``).\n\n"
            "``chance_outcomes=True`` records every chance event a step plays with all\n"
            "of its outcomes encoded, for a luck baseline (``chance_rows()``);\n"
            "``chance_fraction`` in (0, 1] records that share of the events, chosen by\n"
            "a hash of the game's seed and the event's number (not of its outcome).\n\n"
            "``move_outcomes=True`` records where every legal action of each learner\n"
            "decision a step applies would lead (``move_rows()``), in games with\n"
            "another learner seat.")
        .def_prop_ro("num_envs", [](const PyVecEnv& self) { return self.env.num_envs(); })
        .def_prop_ro("max_players", [](const PyVecEnv& self) { return self.env.max_players(); })
        .def_prop_ro("num_rows", [](const PyVecEnv& self) { return self.env.num_rows(); })
        .def_prop_ro(
            "observation_size", [](const PyVecEnv& self) { return self.env.observation_size(); })
        .def_prop_ro(
            "action_size",
            [](const PyVecEnv& self) { return self.env.encoder().action_space().size(); })
        .def_prop_ro("dims", [](const PyVecEnv& self) { return self.env.config().dims; })
        .def_prop_ro("level", [](const PyVecEnv& self) { return self.env.config().level; })
        .def_prop_ro(
            "critic_level", [](const PyVecEnv& self) { return self.env.config().critic_level; })
        .def_prop_ro(
            "dice_state", [](const PyVecEnv& self) { return self.env.config().dice_state; })
        .def(
            "layout",
            [](const PyVecEnv& self) {
                if (const ActorCriticEncoder* rows = self.env.critic_encoder()) {
                    return nb::cast<nb::dict>(nb::cast(*rows).attr("layout")());
                }
                return nb::cast<nb::dict>(nb::cast(self.env.encoder()).attr("layout")());
            },
            "``{block: (offset, shape)}`` of a row: the encoder's blocks, then\n"
            "``critic_players`` (max_players x player features at critic_level) when\n"
            "a critic level is set. Its feature names are the players block's.")
        .def_prop_ro(
            "encoder", [](const PyVecEnv& self) { return self.env.encoder(); },
            "A copy of the env's GraphEncoder (layout, feature names, action space).")
        .def_prop_ro(
            "row_encoder",
            [](const PyVecEnv& self) -> nb::object {
                if (const ActorCriticEncoder* rows = self.env.critic_encoder()) {
                    return nb::cast(*rows);
                }
                return nb::cast(self.env.encoder());
            },
            "A copy of the encoder that writes whole rows: an ActorCriticEncoder with\n"
            "a critic_level, else the GraphEncoder. Give it to SearchPool so leaves\n"
            "match training rows.")
        .def_prop_ro(
            "buffers", [](const PyVecEnv& self) { return self.buffers; },
            "The bound arrays by name.")
        .def(
            "bind",
            [](PyVecEnv& self, nb::handle observations, nb::handle actions, nb::handle rewards,
               nb::handle terminals, nb::handle truncations, nb::handle acting,
               nb::handle learner, nb::handle seat, nb::handle env_index,
               nb::handle num_players, nb::handle lineup_slot) {
                const std::size_t rows = self.env.num_rows();
                VecEnvBuffers buffers;
                buffers.observations = checked<float, 2>(
                    observations, "observations (float32)", rows, self.env.observation_size());
                buffers.actions = checked<std::int32_t, 1>(actions, "actions (int32)", rows);
                buffers.rewards = checked<float, 1>(rewards, "rewards (float32)", rows);
                buffers.terminals = checked_flags(terminals, "terminals (uint8 or bool)", rows);
                buffers.truncations =
                    checked_flags(truncations, "truncations (uint8 or bool)", rows);
                buffers.acting = checked_flags(acting, "acting (uint8 or bool)", rows);
                buffers.learner = checked_flags(learner, "learner (uint8 or bool)", rows);
                buffers.seat = checked<std::int32_t, 1>(seat, "seat (int32)", rows);
                buffers.env_index =
                    checked<std::int32_t, 1>(env_index, "env_index (int32)", rows);
                buffers.num_players = checked<std::int32_t, 1>(
                    num_players, "num_players (int32)",
                    static_cast<std::size_t>(self.env.num_envs()));
                if (!lineup_slot.is_none()) {
                    buffers.lineup_slot =
                        checked<std::int32_t, 1>(lineup_slot, "lineup_slot (int32)", rows);
                }
                self.env.bind(buffers);
                nb::dict bound;
                bound["observations"] = observations;
                bound["actions"] = actions;
                bound["rewards"] = rewards;
                bound["terminals"] = terminals;
                bound["truncations"] = truncations;
                bound["acting"] = acting;
                bound["learner"] = learner;
                bound["seat"] = seat;
                bound["env_index"] = env_index;
                bound["num_players"] = num_players;
                if (!lineup_slot.is_none()) {
                    bound["lineup_slot"] = lineup_slot;
                }
                self.buffers = bound;
            },
            nb::kw_only(), nb::arg("observations"), nb::arg("actions"), nb::arg("rewards"),
            nb::arg("terminals"), nb::arg("truncations"), nb::arg("acting"),
            nb::arg("learner"), nb::arg("seat"), nb::arg("env_index"),
            nb::arg("num_players"), nb::arg("lineup_slot") = nb::none(),
            "Bind caller-owned arrays (no conversion; wrong dtypes raise):\n"
            "observations float32 [rows, observation_size], actions int32 [rows],\n"
            "rewards float32 [rows], terminals/truncations/acting/learner uint8 or\n"
            "bool [rows], seat/env_index int32 [rows], num_players int32 [num_envs];\n"
            "optionally lineup_slot int32 [rows] (who plays each row's seat, -1 for\n"
            "padding).")
        .def(
            "allocate",
            [](nb::handle self) {
                const PyVecEnv& env = nb::cast<const PyVecEnv&>(self);
                nb::object numpy = nb::module_::import_("numpy");
                const auto zeros = [&](nb::object shape, const char* dtype) {
                    return numpy.attr("zeros")(shape, nb::arg("dtype") = dtype);
                };
                const std::size_t rows = env.env.num_rows();
                nb::dict arrays;
                arrays["observations"] =
                    zeros(nb::make_tuple(rows, env.env.observation_size()), "float32");
                arrays["actions"] = zeros(nb::make_tuple(rows), "int32");
                arrays["rewards"] = zeros(nb::make_tuple(rows), "float32");
                for (const char* name : {"terminals", "truncations", "acting", "learner"}) {
                    arrays[name] = zeros(nb::make_tuple(rows), "uint8");
                }
                arrays["seat"] = zeros(nb::make_tuple(rows), "int32");
                arrays["env_index"] = zeros(nb::make_tuple(rows), "int32");
                arrays["num_players"] = zeros(nb::make_tuple(env.env.num_envs()), "int32");
                arrays["lineup_slot"] = zeros(nb::make_tuple(rows), "int32");
                self.attr("bind")(**arrays);
                return arrays;
            },
            "Allocate and bind fresh arrays; returns them by name.")
        .def(
            "reset",
            [](PyVecEnv& self, std::optional<std::uint64_t> seed) {
                nb::gil_scoped_release release;
                self.env.reset(seed);
            },
            nb::arg("seed") = nb::none(),
            "Start a fresh game in every env and write every row. A ``seed`` (or the\n"
            "constructor's, on the first reset) reseeds every env, so equal seeds\n"
            "replay equal runs; ``seed=None`` later continues the streams and starts\n"
            "new games (Gymnasium semantics).")
        .def_prop_ro(
            "chance_outcomes",
            [](const PyVecEnv& self) { return self.env.config().chance_outcomes; })
        .def_prop_ro(
            "chance_fraction",
            [](const PyVecEnv& self) { return self.env.config().chance_fraction; })
        .def(
            "chance_rows",
            [](nb::handle self) {
                const PyVecEnv& env = nb::cast<const PyVecEnv&>(self);
                const ChanceRows& rows = env.env.chance_rows();
                const std::size_t stride = env.env.observation_size();
                nb::dict result;
                // Views into the VecEnv's own storage, kept alive by it.
                result["observations"] = nb::ndarray<nb::numpy, const float, nb::ndim<2>>(
                    rows.observations, {rows.rows, stride}, self);
                result["probability"] = nb::ndarray<nb::numpy, const double, nb::ndim<1>>(
                    rows.probability, {rows.rows}, self);
                result["event"] = nb::ndarray<nb::numpy, const std::int32_t, nb::ndim<1>>(
                    rows.event, {rows.rows}, self);
                result["actual"] = nb::ndarray<nb::numpy, const std::uint8_t, nb::ndim<1>>(
                    rows.actual, {rows.rows}, self);
                result["observer"] = nb::ndarray<nb::numpy, const std::int32_t, nb::ndim<1>>(
                    rows.observer, {rows.rows}, self);
                result["winner"] = nb::ndarray<nb::numpy, const std::int32_t, nb::ndim<1>>(
                    rows.winner, {rows.rows}, self);
                result["event_env"] = nb::ndarray<nb::numpy, const std::int32_t, nb::ndim<1>>(
                    rows.event_env, {rows.events}, self);
                result["event_kind"] = nb::ndarray<nb::numpy, const std::uint8_t, nb::ndim<1>>(
                    rows.event_kind, {rows.events}, self);
                result["event_seat"] = nb::ndarray<nb::numpy, const std::int32_t, nb::ndim<1>>(
                    rows.event_seat, {rows.events}, self);
                return result;
            },
            "The chance events of the last ``step()`` (``chance_outcomes=True``; else\n"
            "``RuntimeError``), as read-only views that the next ``step``, ``reset`` or\n"
            "``start_games`` overwrites (copy what must outlive it).\n\n"
            "An event is a dice roll (kind 0), a development card bought (1) or a\n"
            "robber steal (2) played between the learner decision the step applied and\n"
            "the next one, by any seat, the learner's own action included. Events of a\n"
            "game the step finished are kept up to its end; those of the game that\n"
            "starts in the same step are not. Per event: ``event_env`` (ascending),\n"
            "``event_kind``, ``event_seat`` (who played it).\n\n"
            "Every event has one row per distinct outcome: ``event`` (its index),\n"
            "``probability`` (the engine's exact odds, float64, summing to 1 over the\n"
            "event; outcomes that leave the same position are one row with their odds\n"
            "added, and an event with a single distinct outcome is left out),\n"
            "``actual`` (1 for the outcome that happened), ``observations`` (float32\n"
            "[rows, observation_size]: the position right after the outcome encoded\n"
            "like a training row for the seat to move there, ``observer``), and\n"
            "``winner`` (the winning seat when the outcome ends the game, else -1; such\n"
            "a row has observer -1 and a zero observation).")
        .def_prop_ro(
            "chance_seconds", [](const PyVecEnv& self) { return self.env.chance_seconds(); },
            "Thread-seconds spent recording and gathering chance events so far.")
        .def_prop_ro(
            "move_outcomes", [](const PyVecEnv& self) { return self.env.config().move_outcomes; })
        .def(
            "move_rows",
            [](nb::handle self) {
                const PyVecEnv& env = nb::cast<const PyVecEnv&>(self);
                const MoveRows& rows = env.env.move_rows();
                const std::size_t stride = env.env.observation_size();
                const auto ints = [&](const std::int32_t* data, std::size_t size) {
                    return nb::ndarray<nb::numpy, const std::int32_t, nb::ndim<1>>(data, {size}, self);
                };
                nb::dict result;
                result["observations"] = nb::ndarray<nb::numpy, const float, nb::ndim<2>>(
                    rows.observations, {rows.rows, stride}, self);
                result["probability"] = nb::ndarray<nb::numpy, const double, nb::ndim<1>>(
                    rows.probability, {rows.rows}, self);
                result["alternative"] = ints(rows.alternative, rows.rows);
                result["observer"] = ints(rows.observer, rows.rows);
                result["winner"] = ints(rows.winner, rows.rows);
                result["alt_move"] = ints(rows.alt_move, rows.alternatives);
                result["alt_action"] = ints(rows.alt_action, rows.alternatives);
                result["alt_actual"] = nb::ndarray<nb::numpy, const std::uint8_t, nb::ndim<1>>(
                    rows.alt_actual, {rows.alternatives}, self);
                result["alt_source"] = ints(rows.alt_source, rows.alternatives);
                result["move_env"] = ints(rows.move_env, rows.moves);
                result["move_seat"] = ints(rows.move_seat, rows.moves);
                return result;
            },
            "The learner decisions the last ``step()`` applied and where each of their\n"
            "legal actions leads (``move_outcomes=True``; else ``RuntimeError``), as\n"
            "read-only views that the next ``step``, ``reset`` or ``start_games``\n"
            "overwrites.\n\n"
            "A move (``move_env`` ascending, ``move_seat``) is recorded when the game\n"
            "has another learner seat and the action came through the action space.\n"
            "Every legal action index is an alternative: ``alt_move`` (its move),\n"
            "``alt_action`` (the index), ``alt_actual`` (1 for the one played, the\n"
            "move's last) and ``alt_source``. An alternative's value is the\n"
            "``probability``-weighted mean over its rows (``alternative``: its index;\n"
            "``observations``, ``observer``, ``winner`` as in ``chance_rows()``; a row\n"
            "with ``observer`` and ``winner`` both -1 is a game ended without a winner,\n"
            "worth 0 to every seat). The rows are the alternative's afterstate: the\n"
            "outcomes of a chance action; else the position after it and every forced\n"
            "move that follows, up to a seat with a choice (one row), the game's end\n"
            "(one row) or a forced chance action (its outcomes). The alternative\n"
            "played has no rows when the step met its afterstate: ``alt_source`` is the\n"
            "index of the step's event in ``chance_rows()`` whose odds-weighted mean is\n"
            "its value, or -2 for the env's next learner decision in the same game (the\n"
            "env's new observation rows); -1 means its own rows.")
        .def_prop_ro(
            "move_seconds", [](const PyVecEnv& self) { return self.env.move_seconds(); },
            "Thread-seconds spent recording and gathering moves so far.")
        .def(
            "step",
            [](PyVecEnv& self) {
                nb::gil_scoped_release release;
                self.env.step();
            },
            "Apply the acting rows' actions and advance to the next learner decisions.")
        .def(
            "set_action",
            [](PyVecEnv& self, int env_index, const Action& action) {
                // A Python-built CONFIRM names no offering seat: match the listed one.
                const Action resolved = self.env.active(env_index)
                                            ? resolve_playable(self.env.game(env_index), action)
                                            : action;
                nb::gil_scoped_release release;
                self.env.set_action(env_index, resolved);
            },
            nb::arg("env_index"), nb::arg("action"),
            "Play ``action`` (a cpp.Action the action space does not index: an\n"
            "offer, accept, reject, confirm or cancel of a domestic trade) for env\n"
            "``env_index``'s acting learner row on the next ``step()`` in place of\n"
            "its ``actions`` entry, which is then not read. The step refuses it\n"
            "before any env moves (``ValueError``): an idle env, a colour that is\n"
            "not the seat to move, an offer the seat cannot pay or the game refuses,\n"
            "or an action that is not playable now. It counts as the seat's decision\n"
            "and the trackers observe it; the step consumes it, ``reset`` and\n"
            "``start_games`` drop it.")
        .def(
            "clear_action",
            [](PyVecEnv& self, int env_index) {
                nb::gil_scoped_release release;
                self.env.clear_action(env_index);
            },
            nb::arg("env_index"),
            "Drop a pending ``set_action``: the row's ``actions`` entry plays.")
        .def(
            "pop_stats",
            [](PyVecEnv& self) {
                const EpisodeStats stats = self.env.pop_stats();
                const auto seats = static_cast<std::size_t>(self.env.max_players());
                nb::dict result = bucket_to_python(stats.total, seats);
                nb::list scenarios;
                for (const auto& bucket : stats.scenarios) {
                    scenarios.append(bucket_to_python(bucket, seats));
                }
                result["scenarios"] = scenarios;
                return result;
            },
            "Episodes finished since the last call: count, and means of truncated,\n"
            "stuck (truncated with no playable action), length (turns), learner\n"
            "decisions, learner_win (won by a learner seat), learner_seats and\n"
            "seat_win per seat; the same per scenario.\n\n"
            "How they were played, for logging. Over the episodes with a winner (0.0\n"
            "when every one was truncated): winner_vp, loser_vp (the mean over the\n"
            "seats that lost) and total_vp (every seat's together), final victory\n"
            "points with hidden cards counted. Over all episodes: dev_bought\n"
            "(development cards bought per episode), dev_deck_empty (the share that\n"
            "ended with the deck empty), army_changes and road_changes (times Largest\n"
            "Army and Longest Road passed from one seat to another; the first award\n"
            "of each is not one) and army_awarded and road_awarded (the share that\n"
            "ended with a seat holding each).")
        .def(
            "game", [](const PyVecEnv& self, int env_index) { return Game(self.env.game(env_index)); },
            nb::arg("env_index"), "A copy of an env's current game.")
        .def(
            "num_turns",
            [](const PyVecEnv& self, int env_index) { return self.env.game(env_index).num_turns(); },
            nb::arg("env_index"), "The turn count of an env's current game.")
        .def(
            "last_outcome",
            [](const PyVecEnv& self, int env_index) {
                const GameOutcome& outcome = self.env.last_outcome(env_index);
                nb::dict result;
                result["games"] = outcome.games;
                result["turns"] = outcome.turns;
                result["truncated"] = outcome.truncated;
                result["vps_to_win"] = outcome.victory_points_to_win;
                result["victory_points"] = nb::cast(outcome.victory_points);
                return result;
            },
            nb::arg("env_index"),
            "How an env's last finished game ended: ``games`` (the games the env has\n"
            "finished since the VecEnv was built; 0 and nothing else to read before any),\n"
            "``turns``, ``truncated``, ``vps_to_win`` and ``victory_points`` (each\n"
            "seat's at the end, hidden cards counted). Auto-reset starts the next game\n"
            "in the step that ends one, so ``game`` no longer shows the finished one.")
        .def(
            "scenario_index",
            [](const PyVecEnv& self, int env_index) { return self.env.scenario_index(env_index); },
            nb::arg("env_index"))
        .def(
            "seat_kinds",
            [](const PyVecEnv& self, int env_index) { return self.env.seat_kinds(env_index); },
            nb::arg("env_index"))
        .def(
            "start_games",
            [](PyVecEnv& self, const std::vector<nb::dict>& games) {
                std::vector<GameStart> starts;
                for (const nb::dict& game : games) {
                    starts.push_back(game_start(game));
                }
                nb::gil_scoped_release release;
                self.env.start_games(starts);
            },
            nb::arg("games"),
            "Schedule mode: start exact games in idle envs, in parallel. Each game is a\n"
            "dict: ``env``, ``map`` (CatanMap, MapSpec or its dict), ``game_seed``,\n"
            "``seats`` (SeatKind or 'learner'/'value'/'F'/'random'/'R' per seat),\n"
            "and optionally ``bot_seed`` (0), ``scenario`` (0: players, rules, turn\n"
            "limit) and ``lineup_slots`` (who plays each seat; default 0..n-1). Each\n"
            "plays until a learner must decide (bots-only games play to the end).")
        .def(
            "start_game",
            [](PyVecEnv& self, int env_index, nb::handle map, std::uint64_t game_seed,
               std::vector<SeatSpec> seats, std::uint64_t bot_seed, int scenario,
               std::optional<std::vector<int>> lineup_slots) {
                GameStart start;
                start.env = env_index;
                start.scenario = scenario;
                start.map = map_from_python(map);
                start.game_seed = game_seed;
                start.bot_seed = bot_seed;
                for (const SeatSpec& seat : seats) {
                    start.seats.push_back(seat_kind(seat));
                }
                start.lineup_slots = lineup_slots.value_or(std::vector<int>{});
                nb::gil_scoped_release release;
                self.env.start_games({start});
            },
            nb::arg("env_index"), nb::kw_only(), nb::arg("map"), nb::arg("game_seed"),
            nb::arg("seats"), nb::arg("bot_seed") = 0, nb::arg("scenario") = 0,
            nb::arg("lineup_slots") = nb::none(),
            "Schedule mode: start one exact game (see start_games).")
        .def(
            "expert_actions",
            [](const PyVecEnv& self, nb::handle out, ValueEnemies enemies) -> nb::object {
                nb::object result = nb::borrow(out);
                if (out.is_none()) {
                    result = nb::module_::import_("numpy").attr("empty")(
                        self.env.num_rows(), nb::arg("dtype") = "int32");
                }
                std::int32_t* data = checked<std::int32_t, 1>(
                    result, "out (int32)", self.env.num_rows());
                {
                    nb::gil_scoped_release release;
                    self.env.expert_actions(std::span<std::int32_t>(data, self.env.num_rows()),
                                            enemies);
                }
                return result;
            },
            nb::arg("out") = nb::none(), nb::kw_only(), nb::arg("enemies") = ValueEnemies::next,
            "Imitation labels: the action index Catanatron's value function player\n"
            "(F, value_action) chooses for every acting row, -1 elsewhere, computed\n"
            "on the env threads into ``out`` (int32 [rows], allocated if None).")
        .def(
            "pop_finished",
            [](PyVecEnv& self) {
                nb::list result;
                for (const FinishedGame& game : self.env.pop_finished()) {
                    nb::dict row;
                    row["env"] = game.env;
                    row["scenario"] = game.scenario;
                    row["game_seed"] = game.game_seed;
                    row["bot_seed"] = game.bot_seed;
                    row["seats"] = nb::cast(game.seats);
                    row["lineup_slots"] = nb::cast(game.lineup_slots);
                    row["winner"] = game.winner;
                    row["winner_slot"] =
                        game.winner < 0
                            ? -1
                            : game.lineup_slots[static_cast<std::size_t>(game.winner)];
                    row["turns"] = game.turns;
                    row["truncated"] = game.truncated;
                    row["stuck"] = game.stuck;
                    row["decisions"] = nb::cast(game.decisions);
                    result.append(row);
                }
                return result;
            },
            "Schedule mode: games finished since the last call, by env: ``env``,\n"
            "``scenario``, ``game_seed``, ``bot_seed``, ``seats``, ``lineup_slots``,\n"
            "``winner`` (seat, -1 if truncated) and ``winner_slot``, ``turns``,\n"
            "``truncated``, ``stuck`` and learner ``decisions`` per seat.")
        .def(
            "active", [](const PyVecEnv& self, int env_index) { return self.env.active(env_index); },
            nb::arg("env_index"), "Whether the env holds a game (always, outside schedule mode).")
        .def(
            "idle_envs",
            [](const PyVecEnv& self) {
                std::vector<int> idle;
                for (int env = 0; env < self.env.num_envs(); ++env) {
                    if (!self.env.active(env)) {
                        idle.push_back(env);
                    }
                }
                return idle;
            },
            "Schedule mode: envs without a game, ready for start_games.")
        .def(
            "lineup_slots",
            [](const PyVecEnv& self, int env_index) { return self.env.lineup_slots(env_index); },
            nb::arg("env_index"),
            "Who plays each seat of the env's game: the scheduled lineup slots, or\n"
            "positions in the scenario's seat list for auto-reset games.")
        .def(
            "tracker",
            [](const PyVecEnv& self, int env_index, int seat) {
                return HandTracker(self.env.tracker(env_index, seat));
            },
            nb::arg("env_index"), nb::arg("seat"),
            "With ``trackers=True``: a copy of a learner seat's HandTracker of the\n"
            "env's game, for SearchPool.add and sample_world.")
        .def(
            "game_seed",
            [](const PyVecEnv& self, int env_index) { return self.env.game_seed(env_index); },
            nb::arg("env_index"), "Seed of the env's current game (dice, cards, steals).")
        .def(
            "bot_seed",
            [](const PyVecEnv& self, int env_index) { return self.env.bot_seed(env_index); },
            nb::arg("env_index"), "Seed of the current game's bot stream (random bots).");
}

}  // namespace cppanatron::python
