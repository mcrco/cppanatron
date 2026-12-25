#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "cppanatron/codec.hpp"
#include "cppanatron/eval_cache.hpp"
#include "cppanatron/game.hpp"
#include "cppanatron/tracker.hpp"

namespace cppanatron {

/**
 * Settings of the whole-turn search (TurnSearchPool). The method is Clairo's
 * (github.com/jho925/clairo, its FastDeepSearch), written afresh on Game; a
 * setting has Clairo's name where it means the same, and its default there.
 *
 * In order of use:
 *
 * 1. The plan. A beam search over the searching seat's own action sequences
 *    this turn: a position keeps its `topk` most likely actions whose
 *    probability is at least `pmin` of the best one's, `beam` positions go on
 *    per step (by the product of the probabilities that led there), up to
 *    `depth` actions. A line stops when the turn passes, the game ends, the
 *    seat has one legal action, or at a dice roll; a card draw or a theft
 *    with at most `chance_plan` outcomes is expanded and planned through.
 *    Where a line stops, forced actions are played, the next forced chance
 *    action (normally the opponent's roll) is expanded over every outcome
 *    with its exact odds, and the network values each outcome at its next
 *    real decision.
 * 2. Sure wins. Within `win_reach` points of winning, every line of the
 *    turn that uses no chance action is tried first (no network), up to
 *    `win_depth` actions and `win_nodes` positions.
 * 3. The reply (`reply_plans` > 0). For the best `reply_plans` first
 *    actions, the positions their best line ends in are valued again: the
 *    opponent's roll is expanded exactly and for each total the opponent
 *    plans its own turn with the `reply_*` beam and takes its best line.
 *    `reply_leaf_k` > 1 also sends up to that many minus one other
 *    continuations of a first action (within `reply_leaf_gap` of its best)
 *    through the reply.
 * 4. The second turn (`ply2_plans` > 0). For the best `ply2_plans` first
 *    actions within `ply2_gap` of the best, the searching seat's following
 *    turn is planned with the `ply2_*` beam after the opponent's best reply
 *    (and, on a roll of weight at least `ply2_opp_min_w`, after up to
 *    `ply2_opp_k` replies within `ply2_opp_gap` of it, the opponent then
 *    taking the one that is worst for the searching seat). A branch of
 *    weight below `ply2_min_w` keeps its reply value.
 * 5. Play-outs (`rounds` > 0 and `samples` > 0). The best `finalists` first
 *    actions within `gap` of the best get `samples` play-outs each (twice as
 *    many in each later round, for the better half): from the end of the
 *    action's best line both seats play the policy's top action (`greedy`;
 *    else a sample of it) for `turns` turns (to at most `end_turns` once a
 *    seat is within `end_reach` points of winning), and the network values
 *    the position reached. `streams`: play-out number n of every candidate
 *    draws its dice, its cards and its thefts from three random streams of
 *    its own, so candidates see the same luck. `worlds`: play-out n is
 *    played in deal number n modulo `worlds` of the hidden cards. `control`:
 *    the luck correction: at every chance action with several outcomes the
 *    network values each outcome, and the value of the outcome drawn less
 *    the probability-weighted mean of them all is added up along the
 *    play-out and taken off its result. `end_own`: the searching seat's own
 *    turn ends where its plan ended. A candidate's score is `blend` of its
 *    mean result and the rest of its value before the play-outs.
 *    `anchor_se` > 0: the action chosen before the play-outs stands unless
 *    a rival's mean paired gain over it, less `anchor_se` standard errors of
 *    that gain, is above zero (the largest such wins). Without it the best
 *    score wins, and between rounds a candidate more than `stop_z` standard
 *    errors behind the leader on the same futures is dropped.
 *
 * Hidden cards. A search given a HandTracker never reads the hidden cards of
 * the game it is given: the plan runs in one world dealt from the tracker
 * (sample_world), the reply in up to eight deals of the position it starts
 * from, and the play-outs in `worlds` of them. Deal n of a position comes
 * from the tracker as it stands after the plan's own actions and from seed n
 * of the search, so candidates whose lines leave the same unseen cards play
 * in the same deals. Without a tracker the game is searched as given.
 *
 * Two-player games only.
 */
struct TurnSearchConfig {
    int depth{8};
    int beam{32};
    int topk{8};
    double pmin{0.02};
    int chance_plan{5};
    int win_reach{3};
    int win_depth{10};
    int win_nodes{20000};
    int reply_plans{8};
    int reply_depth{4};
    int reply_beam{8};
    int reply_topk{4};
    double reply_pmin{0.002};
    int reply_leaf_k{1};
    double reply_leaf_gap{0.05};
    int ply2_plans{0};
    bool ply2_keep_all{false};
    int ply2_depth{4};
    int ply2_beam{6};
    int ply2_topk{4};
    double ply2_pmin{0.03};
    double ply2_gap{0.08};
    double ply2_min_w{0.004};
    int ply2_opp_k{1};
    double ply2_opp_gap{0.05};
    double ply2_opp_min_w{0.08};
    int finalists{8};
    int samples{8};
    int rounds{3};
    int turns{4};
    int end_reach{3};
    int end_turns{40};
    double blend{0.5};
    double gap{0.15};
    double stop_z{2.0};
    bool greedy{false};
    bool streams{false};
    bool control{false};
    bool end_own{false};
    double anchor_se{0.0};
    int worlds{4};
    /** Width P of the value rows: the most seats the network predicts. */
    int max_players{6};
    /** Threads for collect/apply across searches and for encoding rows; 0 = hardware concurrency. */
    int threads{1};
};

/** What a network row of a turn search was asked for. */
enum class TurnStage : std::uint8_t {
    /** The plan's positions (policy). */
    plan,
    /** Where the plan's lines stop (value). */
    plan_value,
    /** The opponent's reply plans (policy). */
    reply,
    /** Where the reply's lines stop, and replies that are the searching seat's own decision (value). */
    reply_value,
    /** The second-turn plans (policy). */
    ply2,
    /** Where the second-turn lines stop (value). */
    ply2_value,
    /** The play-outs' decisions (policy). */
    playout,
    /** The play-outs' final positions (value). */
    playout_value,
    /** The luck correction's outcomes (value). */
    control,
};
inline constexpr std::size_t kTurnStages = 9;

struct TurnSearchStats {
    /** Rows the search asked the network for, by stage. */
    std::array<std::uint64_t, kTurnStages> requested{};
    /** Of them, rows written to a batch: not answered by the cache or by another row of the batch. */
    std::array<std::uint64_t, kTurnStages> sent{};
    /** Game copies stepped. */
    std::uint64_t positions{};
    std::uint64_t reply_trees{};
    std::uint64_t ply2_trees{};
    std::uint64_t playouts{};
    /** 1 when the sure-win check chose the action. */
    std::uint64_t wins_found{};
    /** Value rows asked of a position whose one legal action is a chance action. */
    std::uint64_t forced_chance_values{};
    /** Rounds of requests the search went through. */
    std::uint64_t rounds{};
    /** The worker thread this search runs on. */
    std::uint32_t lane{};

    [[nodiscard]] std::uint64_t policy_rows() const noexcept;
    [[nodiscard]] std::uint64_t value_rows() const noexcept;
    [[nodiscard]] std::uint64_t policy_sent() const noexcept;
    [[nodiscard]] std::uint64_t value_sent() const noexcept;
};

/** One first action a finished turn search compared, with its value for the searching seat. */
struct TurnMove {
    std::size_t action{};
    double value{};
    /** Play-outs it got, their mean result and (against the action chosen before them) the mean gain and its standard error. */
    int playouts{};
    double playout_mean{};
    double gain{};
    double gain_se{};
};

/**
 * Many whole-turn searches advanced together with pull-based inference, as
 * SearchPool runs tree searches: collect() writes the positions the searches
 * need next into one batch, the caller evaluates it with its network and
 * hands the outputs to apply(); when collect() returns 0 every search has its
 * choice.
 *
 * A search asks for rows in rounds (a step of a plan, the values of its
 * lines' ends, one step of every play-out); rounds of different searches
 * mix freely in a batch. Each row is its position from its player to move.
 * The network returns per row action_size() logits and max_players() win
 * probabilities in seat-relative order (slot 0 = the player to move), as
 * for SearchPool. Rows are answered in the order the search asked for them,
 * whatever the batch size and whatever the cache holds, so with outputs that
 * are a function of the row alone a search's choice depends on nothing but
 * its position, tracker, seed and settings.
 */
class TurnSearchPool {
public:
    TurnSearchPool(
        std::shared_ptr<const ActionCodec> codec,
        std::shared_ptr<const ObservationEncoder> encoder,
        TurnSearchConfig config = {});
    ~TurnSearchPool();
    TurnSearchPool(const TurnSearchPool&) = delete;
    TurnSearchPool& operator=(const TurnSearchPool&) = delete;
    TurnSearchPool(TurnSearchPool&&) noexcept;
    TurnSearchPool& operator=(TurnSearchPool&&) noexcept;

    [[nodiscard]] const TurnSearchConfig& config() const noexcept;
    [[nodiscard]] std::size_t observation_size() const noexcept;
    [[nodiscard]] std::size_t action_size() const noexcept;
    [[nodiscard]] int max_players() const noexcept;

    /**
     * Start a search of `game` for its player to move. With a `tracker`
     * (which must follow that player) the search plays in worlds dealt from
     * it and never reads `game`'s hidden cards; `deal` picks how resource
     * hands are drawn (sample_world's `deal`). Without one it searches
     * `game` as given, hidden cards included (an oracle unless `game` is
     * itself a sample). The choice is always one of `game`'s legal actions.
     * A finished game gives a search that is done at once, with no choice.
     * Throws std::invalid_argument for a game of more than two players.
     */
    std::int64_t add(
        const Game& game, std::uint64_t seed, const HandTracker* tracker = nullptr,
        std::optional<TrackerMode> deal = std::nullopt);

    /**
     * Share network outputs with the other pools of the same network
     * (EvalCache; nullptr: none, the default): a row the cache holds, or
     * that an earlier row of the batch has, is not written again.
     */
    void set_cache(std::shared_ptr<EvalCache> cache);
    [[nodiscard]] std::shared_ptr<EvalCache> cache() const noexcept;

    /**
     * Write up to `ids.size()` rows the searches need into `observations`
     * (row-major, observation_size() floats per row) and the search each row
     * was first asked by into `ids`. Returns the number of rows; 0 means
     * every search is done. Each collect must be followed by apply (or
     * cancel) before the next.
     */
    std::size_t collect(std::span<float> observations, std::span<std::int64_t> ids);
    /**
     * The outputs of the last collect's rows: action_size() logits and
     * max_players() values per row. Wrong sizes or non-finite values throw
     * std::invalid_argument before anything changes.
     */
    void apply(std::span<const float> logits, std::span<const float> values);
    /** Withdraw the rows of the last collect: they are asked again by the next. */
    void cancel();
    /** Rows of the last collect awaiting apply. */
    [[nodiscard]] std::size_t pending() const noexcept;
    /** The position of a pending row (for evaluators that read games). */
    [[nodiscard]] const Game& pending_game(std::size_t row) const;

    [[nodiscard]] bool contains(std::int64_t id) const;
    [[nodiscard]] std::vector<std::int64_t> ids() const;
    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] bool done(std::int64_t id) const;
    /** The action to play, as a codec index. std::logic_error before the search is done, or for a finished game. */
    [[nodiscard]] std::size_t select(std::int64_t id) const;
    /** The chosen action's value for the searching seat (0.5 before the search is done). */
    [[nodiscard]] double value(std::int64_t id) const;
    /** The first actions compared on equal terms at the end, best first; empty when the choice needed no comparison. */
    [[nodiscard]] std::vector<TurnMove> moves(std::int64_t id) const;
    /**
     * Each candidate's play-out results in the order played (candidate after
     * candidate as in moves(), `playouts` each; a result is already less its
     * luck correction) and, in `raw`, the same results before the correction.
     */
    void playout_results(std::int64_t id, std::vector<double>& results, std::vector<double>& raw) const;
    /**
     * The dice totals play-out `sample` of candidate `move` (an index into
     * moves()) rolled, in order. Recorded for the first round's play-outs.
     */
    [[nodiscard]] std::vector<int> playout_dice(std::int64_t id, std::size_t move, std::size_t sample) const;
    [[nodiscard]] TurnSearchStats stats(std::int64_t id) const;
    /** Forget a search (std::out_of_range for an unknown id, std::logic_error while rows await apply). */
    void remove(std::int64_t id);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/**
 * The first action of a line of this turn that wins `game` for its player to
 * move whatever the hidden cards and the dice (no chance action on the
 * line), as a legal action's index in playable_actions(), or nullopt. At
 * most `max_depth` actions deep and `max_nodes` positions.
 */
[[nodiscard]] std::optional<std::size_t> sure_win(const Game& game, int max_depth = 10, int max_nodes = 20000);

}  // namespace cppanatron
