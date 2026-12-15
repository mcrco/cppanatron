#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <vector>

#include "cppanatron/game.hpp"
#include "cppanatron/graph_encoder.hpp"
#include "cppanatron/mcts.hpp"
#include "cppanatron/tracker.hpp"
#include "cppanatron/value_player.hpp"

namespace cppanatron {

/** Who plays a seat: the learner (rows the caller acts for) or a built-in bot. */
enum class SeatKind : std::uint8_t {
    learner,
    /** Catanatron's ValueFunctionPlayer ("F"), see value_action. */
    value,
    /** Uniformly random among the playable actions. */
    random,
};

/** One kind of game a VecEnv plays; each reset draws a scenario by weight. */
struct Scenario {
    int num_players{2};
    GameRules rules{};
    /** Shared maps drawn uniformly per reset; when empty, a fresh map_type board. */
    std::vector<std::shared_ptr<const CatanMap>> maps;
    MapType map_type{MapType::base};
    NumberPlacement number_placement{NumberPlacement::official_spiral};
    /** One kind per seat in seating order; empty means every seat learns. */
    std::vector<SeatKind> seats;
    /** Shuffle which seat gets which kind at every reset. */
    bool shuffle_seats{false};
    /**
     * A game is truncated once num_turns reaches this. It must exceed the
     * 2 (num_players - 1) turns of the initial placement.
     */
    int turn_limit{500};
    double weight{1.0};
    ValueEnemies value_enemies{ValueEnemies::next};
};

struct VecEnvConfig {
    std::vector<Scenario> scenarios;
    int num_envs{1};
    EncoderDims dims{};
    InfoLevel level{InfoLevel::private_};
    /**
     * Asymmetric actor/critic: when set, every encoded row is followed by a
     * critic block, the players block encoded at this level (the information
     * levels differ in that block alone), e.g. a full-information critic for
     * a private actor. Unset: rows are the actor's encoding only.
     */
    std::optional<InfoLevel> critic_level;
    /** Rows carry the dice state (GraphEncoder's dice_state); off by default. */
    bool dice_state{false};
    std::uint64_t seed{0};
    int num_threads{1};
    /**
     * Optional shaping: each learner row also gets vp_reward times its change
     * in actual victory points / victory points to win. 0 is win/loss only.
     * The winner's reward on its winning step is capped at 1 (PufferLib
     * clamps rewards to [-1, 1]).
     */
    float vp_reward{0.0F};
    /**
     * Encode the observations of learner seats that wait. Off by default:
     * waiting rows then hold zeros and the no-op mask, since networks only
     * act (and estimate every seat's value) from the acting row.
     */
    bool encode_waiting{false};
    /**
     * Keep a HandTracker for every learner seat, fed every transition in the
     * env (the learners' actions, forced moves, bot moves) and the seat's own
     * options when it is to move (an inert hook: the engine's legal actions
     * reveal no hidden cards; see HandTracker::option_events). For
     * determinized search and belief agents; costs a game copy per transition.
     */
    bool trackers{false};
    /** The trackers' mode (HandTracker); exact keeps the posterior over hidden steals. */
    TrackerMode tracker_mode{TrackerMode::pool};
    /**
     * Start the next game as soon as one ends (training). When false
     * (schedule mode, for evaluation) a finished env stays idle until the
     * caller puts an exact game into it with start_games, so the games
     * played do not depend on num_envs, threads or finishing order.
     */
    bool auto_reset{true};
    /**
     * Record every chance event a step plays, with all of its outcomes
     * encoded (ChanceRows), for a luck baseline: the caller values every
     * outcome and subtracts (the value of the outcome that happened) minus
     * (the odds-weighted mean over all outcomes) from its returns. Off by
     * default: nothing is recorded and a step costs what it did.
     */
    bool chance_outcomes{false};
    /**
     * The share of chance events recorded, in (0, 1]; below 1 each event is
     * kept or left out by a hash of its game's seed and its number among the
     * game's chance actions, which does not depend on its outcome, so the
     * luck of the recorded events alone is still a mean-zero correction (it
     * removes that share of the chance noise at that share of the cost).
     */
    double chance_fraction{1.0};
    /**
     * Record, for every learner decision a step applies in a game with another
     * learner seat, the position each of the seat's legal actions leads to
     * (MoveRows), for a baseline over the mover's own sampling: the other
     * seats' returns lose (the value after the action played) minus (the
     * policy-weighted mean over all legal actions). Off by default: nothing is
     * recorded and a step costs what it did. Independent of chance_outcomes,
     * but with it an action played that leads to a recorded chance event
     * refers to that event in place of rows of its own.
     */
    bool move_outcomes{false};
};

/** The kind of a recorded chance event (ChanceRows::event_kind). */
enum class ChanceKind : std::uint8_t {
    /** A dice roll: one outcome per total the dice can give. */
    roll,
    /** A development card bought: one outcome per kind of card left in the deck. */
    development_card,
    /** A robber move with a victim: one outcome per resource the victim holds. */
    steal,
};

/**
 * The chance events of the last step() (with VecEnvConfig::chance_outcomes),
 * as views that stay valid until the next step, reset or start_games.
 *
 * An event is a chance action (ChanceKind) played between the learner
 * decision the step applied and the next one: the learner's own action when
 * it is one (a card bought, a steal) and every forced or bot move after it,
 * whoever plays it. Events of a game the step finished are kept up to its
 * end; events of the game an auto-reset then starts (before its first
 * learner decision) are not, since no return of the finished game or value
 * of the new game's start spans them. reset and start_games record none.
 *
 * Every event has one row per distinct outcome, with the engine's exact odds
 * (action_outcomes: the balanced dice's own, the deck's cards, the victim's
 * hand). Outcomes that leave the same position (every seat's state, the
 * prompt and the seat to move: e.g. two totals that pay nobody) are one row
 * with their odds added, unless rows carry the dice state, which tells them
 * apart. An event whose outcomes are all one position is not recorded (its
 * luck is zero).
 *
 * A row's observation is the position right after its outcome, encoded as a
 * training row (the VecEnv's row encoder) for the seat to move there
 * (`observer`), with that seat's legal actions in the mask, whatever kind of
 * seat it is and even when it has a single legal action. A row whose outcome
 * ends the game has `winner` >= 0, `observer` -1 and a zero observation: its
 * value is the result.
 */
struct ChanceRows {
    std::size_t rows{};
    std::size_t events{};
    const float* observations{};      // [rows, observation_size()]
    const double* probability{};      // [rows] sums to 1 over an event's rows
    const std::int32_t* event{};      // [rows] index into the event arrays, ascending
    const std::uint8_t* actual{};     // [rows] 1 for the outcome that happened (one per event)
    const std::int32_t* observer{};   // [rows] the seat the row is encoded for, -1 if the game ended
    const std::int32_t* winner{};     // [rows] the winning seat if the outcome ends the game, else -1
    const std::int32_t* event_env{};  // [events] ascending; an env's events in the order played
    const std::uint8_t* event_kind{}; // [events] ChanceKind
    const std::int32_t* event_seat{}; // [events] the seat that played the chance action
};

/**
 * The learner decisions of the last step() and where each of their legal
 * actions leads (with VecEnvConfig::move_outcomes), as views that stay valid
 * until the next step, reset or start_games.
 *
 * A move is the decision a step applied in an env: recorded when the seat had
 * more than one legal action (always, for a decision the VecEnv waited on),
 * the action came through the action space (not set_action) and another seat
 * of the game is a learner. Each legal action-space index of the position is
 * one alternative (`alt_action`; `alt_actual` marks the one played). An
 * alternative's value for a seat is the odds-weighted mean of its rows'
 * values, where its rows describe its **afterstate**, found without playing
 * anything random:
 *
 *  - the action is a chance action (ChanceKind): one row per distinct outcome
 *    with the engine's exact odds, the position right after the outcome, as
 *    ChanceRows has them;
 *  - else the action is played and then every forced move (a seat with one
 *    legal action, whatever its kind) until: the game ends (a row with
 *    `winner`, or with winner and observer -1 when it ends without a winner:
 *    the turn limit, a stuck game; every seat's value is then 0); a seat has
 *    more than one legal action (one row: that position, encoded for that
 *    seat); or the forced move is a chance action (one row per distinct
 *    outcome of it, as above).
 *
 * The alternative that was played spends no rows when the step itself met
 * its afterstate: `alt_source` is the index of the step's chance event (in
 * ChanceRows) that is its chance node, whose odds-weighted mean is then its
 * value, or -2 when it is the position of the env's next learner decision in
 * the same game (the env's new observation rows). -1: the alternative's own
 * rows.
 */
struct MoveRows {
    std::size_t rows{};
    std::size_t alternatives{};
    std::size_t moves{};
    const float* observations{};       // [rows, observation_size()]
    const double* probability{};       // [rows] sums to 1 over an alternative's rows
    const std::int32_t* alternative{}; // [rows] index into the alt arrays, ascending
    const std::int32_t* observer{};    // [rows] the seat the row is encoded for, -1 if the game ended
    const std::int32_t* winner{};      // [rows] the winning seat if the game ended with one, else -1
    const std::int32_t* alt_move{};    // [alternatives] index into the move arrays, ascending
    const std::int32_t* alt_action{};  // [alternatives] the action-space index
    const std::uint8_t* alt_actual{};  // [alternatives] 1 for the action played (one per move)
    const std::int32_t* alt_source{};  // [alternatives] -1 own rows, -2 the next decision, else a chance event
    const std::int32_t* move_env{};    // [moves] ascending
    const std::int32_t* move_seat{};   // [moves] the seat that decided
};

/** An exact game for VecEnv::start_games (schedule mode). */
struct GameStart {
    int env{};
    /** The scenario whose player count, rules, turn limit and F settings apply. */
    int scenario{};
    std::shared_ptr<const CatanMap> map;
    /** Dice, development cards and steals. */
    std::uint64_t game_seed{};
    /** This game's random bots. */
    std::uint64_t bot_seed{};
    /** Who plays each seat, in seating order; every seat may be a bot. */
    std::vector<SeatKind> seats;
    /** The caller's label for each seat (its lineup slot); default 0..n-1. */
    std::vector<int> lineup_slots;
};

/** How a game ended, as schedule mode reports it. */
struct FinishedGame {
    int env{};
    int scenario{};
    std::uint64_t game_seed{};
    std::uint64_t bot_seed{};
    std::vector<SeatKind> seats;
    std::vector<int> lineup_slots;
    /** The winning seat, or -1 for a truncated game. */
    int winner{-1};
    int turns{};
    bool truncated{};
    /** Truncated because no action was playable (crowded maps). */
    bool stuck{};
    /** Learner decisions per seat (forced moves are not decisions). */
    std::vector<std::uint64_t> decisions;
};

/**
 * How an env's last finished game ended. Auto-reset starts the next game in
 * the step that ends one, so the finished game itself is gone by the time the
 * caller sees its terminal rows; this is what remains of it.
 */
struct GameOutcome {
    /** Games the env has finished since the VecEnv was built; 0: none yet. */
    std::uint64_t games{};
    int turns{};
    bool truncated{};
    int victory_points_to_win{};
    /** Each seat's victory points at the end, hidden cards counted. */
    std::vector<int> victory_points;
};

/**
 * Caller-owned buffers, rows = num_envs x max_players, row = env x
 * max_players + seat (absolute seat index; seats past the game's player
 * count are padding). Callers read but do not write the observations: the
 * VecEnv only rewrites a waiting row's zeros and no-op when it changes.
 */
struct VecEnvBuffers {
    float* observations{};        // [rows, observation_size()]
    std::int32_t* actions{};      // [rows], read for acting rows only
    float* rewards{};             // [rows]
    std::uint8_t* terminals{};    // [rows]
    std::uint8_t* truncations{};  // [rows]
    std::uint8_t* acting{};       // [rows] 1 if the row must act now
    std::uint8_t* learner{};      // [rows] 1 if a learner plays the row's seat
    std::int32_t* seat{};         // [rows] absolute seat, -1 for padding
    std::int32_t* env_index{};    // [rows]
    std::int32_t* num_players{};  // [num_envs], 0 for an idle env
    /** Optional: [rows] the lineup slot of the row's seat, -1 for padding. */
    std::int32_t* lineup_slot{};
};

/** Episode aggregates since the last pop. */
struct EpisodeStats {
    struct Bucket {
        std::uint64_t episodes{};
        std::uint64_t truncated{};
        std::uint64_t turns{};
        std::uint64_t decisions{};
        /** Episodes won by a learner seat. */
        std::uint64_t learner_wins{};
        /** Learner seats summed over episodes (for each seat's expected share). */
        std::uint64_t learner_seats{};
        /** Truncated episodes that ended with no playable action (crowded maps). */
        std::uint64_t stuck{};
        std::array<std::uint64_t, 6> seat_wins{};
        /**
         * How the games were played, for logging (the style, not the strength).
         * Over the episodes with a winner (a truncated game has none): the
         * winner's final victory points, every seat's together, and the mean
         * over the seats that lost; hidden cards counted.
         */
        std::uint64_t winner_points{};
        std::uint64_t total_points{};
        double loser_points{};
        /** Development cards bought, and episodes that ended with the deck empty. */
        std::uint64_t development_cards_bought{};
        std::uint64_t development_deck_empty{};
        /**
         * Times Largest Army and Longest Road passed from one seat to another
         * (the first award of each is not one), and episodes that ended with
         * a seat holding each.
         */
        std::uint64_t army_changes{};
        std::uint64_t road_changes{};
        std::uint64_t army_awarded{};
        std::uint64_t road_awarded{};

        void add(const Bucket& other);
    };

    Bucket total;
    std::vector<Bucket> scenarios;
};

/**
 * Many games stepped together for reinforcement learning (DESIGN 1.4).
 *
 * Every env has one row per seat slot up to the dims' max_players. Only the
 * row of the learner seat to move acts; step() applies its action, then plays
 * forced moves (a single legal action) and bot seats until a learner seat
 * must decide or the game ends, and writes every row. A finished game writes
 * its rewards (1 to the winner's row, 0 to the others) and sets terminal
 * flags on all of the env's rows. A game cut off at the turn limit pays 0
 * and sets both the terminal and the truncation flags: PufferLib 3 learns
 * from terminals only (its GAE ignores truncations, and its own C envs report
 * timeouts as terminals), so a truncation must also end the trajectory
 * there; the truncation flag tells the two apart for logging. Either way the
 * game is replaced at once, so the same step's observations are the next
 * game's, as in PufferLib's C environments (e.g. breakout). A game left with
 * no playable action (initial placements can crowd a small map) ends the
 * same way as a truncation.
 *
 * In schedule mode (auto_reset false) envs instead wait idle (no rows act)
 * until start_games gives them an exact game, and finished games are
 * reported by pop_finished.
 *
 * Each env draws scenarios, maps, seats, game seeds and bot seeds from its
 * own random stream seeded from the config seed, so results do not depend on
 * threading. Random bots play from a stream seeded per game by its bot seed,
 * so a game's play depends on its seeds alone.
 */
class VecEnv {
public:
    explicit VecEnv(VecEnvConfig config);
    ~VecEnv();

    VecEnv(const VecEnv&) = delete;
    VecEnv& operator=(const VecEnv&) = delete;

    [[nodiscard]] const VecEnvConfig& config() const noexcept { return config_; }
    [[nodiscard]] const GraphEncoder& encoder() const noexcept { return encoder_; }
    [[nodiscard]] int num_envs() const noexcept { return config_.num_envs; }
    [[nodiscard]] int max_players() const noexcept { return config_.dims.max_players; }
    [[nodiscard]] std::size_t num_rows() const noexcept {
        return static_cast<std::size_t>(num_envs()) * static_cast<std::size_t>(max_players());
    }
    /** Row size: the encoder's, plus the critic block when critic_level is set. */
    [[nodiscard]] std::size_t observation_size() const noexcept {
        return critic_encoder_.has_value() ? critic_encoder_->size() : encoder_.size();
    }
    /** The encoder of whole rows when critic_level is set (actor row + critic block). */
    [[nodiscard]] const ActorCriticEncoder* critic_encoder() const noexcept {
        return critic_encoder_.has_value() ? &*critic_encoder_ : nullptr;
    }

    void bind(const VecEnvBuffers& buffers);
    /**
     * Start a fresh game in every env. A `seed` (or, on the first reset, the
     * config seed) reseeds every env's random stream, so equal seeds replay
     * equal runs; without one the streams continue and the games are new,
     * as in Gymnasium.
     */
    void reset(std::optional<std::uint64_t> seed = std::nullopt);
    /**
     * Throws std::invalid_argument, before changing any env, if an acting
     * row's action is not playable. If the engine fails later in the step,
     * some envs may have advanced: the VecEnv then refuses to step until the
     * next reset().
     */
    void step();
    /**
     * Side channel for actions the action space does not index (domestic
     * trades): on the next step() env_index's acting learner row plays
     * `action` in place of its buffers.actions entry, which is then not
     * read. That step refuses it before any env moves, like a bad index: on
     * an idle env, for a colour that is not the seat to move, for an offer
     * the seat cannot pay or the game refuses (before the roll, a malformed
     * bundle), and for any other action that is not playable now. The action
     * counts as the seat's decision and every tracker observes it. The step
     * consumes it; reset() and start_games drop it.
     */
    void set_action(int env_index, const Action& action);
    /** Drop a pending set_action: the row's buffers.actions entry plays. */
    void clear_action(int env_index);
    /** Aggregates of the episodes finished since the last call. */
    [[nodiscard]] EpisodeStats pop_stats();

    /**
     * Schedule mode: put exact games into idle envs and play each until a
     * learner must decide (or, with bots only, to the end), in parallel, then
     * write those envs' rows. Throws std::invalid_argument, before starting
     * any, for a busy or repeated env, a bad scenario, a map that does not
     * fit, or seats that do not match the scenario's player count.
     */
    void start_games(const std::vector<GameStart>& games);
    /**
     * The expert's labels for imitation: for every acting row, the action
     * index Catanatron's value function player (value_action) would choose
     * in that game; -1 for every other row. Computed on the env threads.
     */
    void expert_actions(
        std::span<std::int32_t> out, ValueEnemies enemies = ValueEnemies::next,
        const ValueWeights& weights = {}) const;
    /** Schedule mode: the games finished since the last call, by env. */
    [[nodiscard]] std::vector<FinishedGame> pop_finished();
    /** Whether an env holds a game (always, unless in schedule mode). */
    [[nodiscard]] bool active(int env_index) const;
    [[nodiscard]] const std::vector<int>& lineup_slots(int env_index) const;
    /** With config.trackers: a learner seat's tracker of the env's game. */
    [[nodiscard]] const HandTracker& tracker(int env_index, int seat) const;

    [[nodiscard]] const Game& game(int env_index) const;
    /** How the env's last finished game ended (games 0 before any). */
    [[nodiscard]] const GameOutcome& last_outcome(int env_index) const;
    [[nodiscard]] int scenario_index(int env_index) const;
    [[nodiscard]] const std::vector<SeatKind>& seat_kinds(int env_index) const;
    /**
     * The last step's chance events (VecEnvConfig::chance_outcomes); throws
     * std::logic_error when the VecEnv records none.
     */
    [[nodiscard]] const ChanceRows& chance_rows() const;
    /**
     * Thread-seconds spent recording chance events since the VecEnv was built
     * (enumerating, matching and encoding outcomes, summed over the env
     * threads) and gathering them (the calling thread's wall time).
     */
    [[nodiscard]] double chance_seconds() const noexcept;
    /**
     * The last step's learner decisions and their alternatives
     * (VecEnvConfig::move_outcomes); throws std::logic_error when the VecEnv
     * records none.
     */
    [[nodiscard]] const MoveRows& move_rows() const;
    /** Thread-seconds spent recording and gathering move alternatives so far. */
    [[nodiscard]] double move_seconds() const noexcept;
    /** Seeds of an env's current (or last) game: dice, cards and steals, and bots. */
    [[nodiscard]] std::uint64_t game_seed(int env_index) const;
    [[nodiscard]] std::uint64_t bot_seed(int env_index) const;

private:
    struct Env;
    class ThreadPool;

    void for_each_env(void (VecEnv::*method)(int));
    void start_env(int env_index);
    void check_action(int env_index);
    void check_override(int env_index);
    void step_env(int env_index);
    void start_game(Env& env);
    void play(Env& env, Action action);
    void count_awards(Env& env);
    std::int32_t record_chance(
        Env& env, const Action& action, std::vector<ChanceOutcome>& outcomes,
        const std::vector<std::size_t>& representative);
    void record_move(int env_index);
    void move_position(Env& env, const Game& game, double probability, bool truncated);
    void move_outcomes(
        Env& env, const std::vector<ChanceOutcome>& outcomes,
        const std::vector<std::size_t>& representative);
    void settle_move(Env& env, bool truncated);
    void gather_moves();
    void clear_chance(Env& env, bool open);
    void gather_chance();
    void observe_options(Env& env);
    void begin_game(
        Env& env, int scenario, std::shared_ptr<const CatanMap> map, std::uint64_t game_seed,
        std::vector<SeatKind> seats, std::vector<int> lineup_slots, std::uint64_t bot_seed);
    void clear_transition(int env_index);
    void play_until_learner(int env_index);
    void next_game(int env_index);
    void finish_game(int env_index, bool truncated, bool stuck = false);
    void shape_rewards(int env_index, bool pay);
    void write_rows(int env_index);
    [[nodiscard]] std::size_t row(int env_index, int seat) const noexcept;

    VecEnvConfig config_;
    GraphEncoder encoder_;
    std::optional<ActorCriticEncoder> critic_encoder_;
    std::vector<Env> envs_;
    std::unique_ptr<ThreadPool> pool_;
    VecEnvBuffers buffers_{};
    bool seeded_{false};
    /** Every env holds a game waiting for a learner: set by reset, cleared by failures. */
    bool ready_{false};
    /** chance_outcomes: the last step's events gathered from the envs, and their views. */
    struct ChanceStore {
        std::vector<float> observations;
        std::vector<double> probability;
        std::vector<std::int32_t> event;
        std::vector<std::uint8_t> actual;
        std::vector<std::int32_t> observer;
        std::vector<std::int32_t> winner;
        std::vector<std::int32_t> event_env;
        std::vector<std::uint8_t> event_kind;
        std::vector<std::int32_t> event_seat;
    };
    ChanceStore chance_;
    ChanceRows chance_rows_{};
    double chance_gather_seconds_{};
    /** move_outcomes: the last step's moves gathered from the envs, and their views. */
    struct MoveStore {
        std::vector<float> observations;
        std::vector<double> probability;
        std::vector<std::int32_t> alternative;
        std::vector<std::int32_t> observer;
        std::vector<std::int32_t> winner;
        std::vector<std::int32_t> alt_move;
        std::vector<std::int32_t> alt_action;
        std::vector<std::uint8_t> alt_actual;
        std::vector<std::int32_t> alt_source;
        std::vector<std::int32_t> move_env;
        std::vector<std::int32_t> move_seat;
    };
    MoveStore moves_;
    MoveRows move_rows_{};
    double move_gather_seconds_{};
};

}  // namespace cppanatron
