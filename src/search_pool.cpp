#include "cppanatron/search_pool.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>

#include "cppanatron/random.hpp"

namespace cppanatron {
namespace {

constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();
constexpr std::size_t kMaxSeats = kColors.size();
constexpr double kTiny = 1e-12;
/** Samples tried per determinized root world before settling for a partial one. */
constexpr int kWorldAttempts = 64;
/** Log-priors of masked-out or underflowed actions, for Gumbel scores. */
constexpr double kMinLogPrior = -69.0;

using Values = std::array<double, kMaxSeats>;

/**
 * A fixed set of threads running index-parallel loops; the caller joins in.
 *
 * Tasks may be pinned to lanes: lane k always runs on the same thread, so a
 * search's games are allocated and freed by one thread (glibc's per-thread
 * arenas otherwise turn every cross-thread free into lock contention).
 */
class WorkerPool {
public:
    explicit WorkerPool(int threads) {
        for (int i = 1; i < threads; ++i) {
            workers_.emplace_back([this, i] { loop(static_cast<std::size_t>(i)); });
        }
    }

    ~WorkerPool() {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        for (auto& worker : workers_) {
            worker.join();
        }
    }

    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;

    [[nodiscard]] std::size_t threads() const noexcept { return workers_.size() + 1; }

    /** Run task(i) for i < count; with `lanes`, task i runs on thread lanes[i] % threads(). */
    void run(
        std::size_t count, const std::function<void(std::size_t)>& task,
        const std::vector<std::size_t>* lanes = nullptr) {
        if (workers_.empty() || count <= 1) {
            for (std::size_t i = 0; i < count; ++i) {
                task(i);
            }
            return;
        }
        {
            std::lock_guard lock(mutex_);
            task_ = &task;
            count_ = count;
            lanes_ = lanes;
            next_.store(0);
            error_ = nullptr;
            busy_ = workers_.size();
            ++generation_;
        }
        wake_.notify_all();
        work(0);
        std::unique_lock lock(mutex_);
        finished_.wait(lock, [this] { return busy_ == 0; });
        task_ = nullptr;
        if (error_) {
            std::rethrow_exception(error_);
        }
    }

private:
    void work(std::size_t thread) {
        const auto attempt = [this](std::size_t index) {
            try {
                (*task_)(index);
            } catch (...) {
                std::lock_guard lock(mutex_);
                if (!error_) {
                    error_ = std::current_exception();
                }
            }
        };
        if (lanes_ != nullptr) {
            for (std::size_t index = 0; index < count_; ++index) {
                if ((*lanes_)[index] % threads() == thread) {
                    attempt(index);
                }
            }
            return;
        }
        while (true) {
            const std::size_t index = next_.fetch_add(1);
            if (index >= count_) {
                return;
            }
            attempt(index);
        }
    }

    void loop(std::size_t thread) {
        std::size_t seen = 0;
        while (true) {
            {
                std::unique_lock lock(mutex_);
                wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
                if (stop_) {
                    return;
                }
                seen = generation_;
            }
            work(thread);
            std::lock_guard lock(mutex_);
            if (--busy_ == 0) {
                finished_.notify_one();
            }
        }
    }

    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable finished_;
    const std::function<void(std::size_t)>* task_{};
    const std::vector<std::size_t>* lanes_{};
    std::size_t count_{};
    std::atomic<std::size_t> next_{};
    std::size_t busy_{};
    std::size_t generation_{};
    bool stop_{};
    std::exception_ptr error_;
};

struct Outcome {
    std::uint32_t code{};
    double probability{};
};

/**
 * The random outcomes of an action, coalesced to what changes the game: dice
 * totals, drawn card kinds, stolen resource kinds. Empty for deterministic
 * actions.
 */
std::vector<Outcome> chance_outcomes(const Game& game, const Action& action) {
    std::vector<Outcome> outcomes;
    if (action.type == ActionType::roll && game.dice_mode() == DiceMode::balanced) {
        // The deck's own odds for this roller; totals it cannot roll get no outcome.
        const auto& colors = game.colors();
        const auto roller = static_cast<int>(
            std::find(colors.begin(), colors.end(), action.color) - colors.begin());
        const std::array<double, 11> probabilities = game.roll_probabilities(roller);
        for (std::uint32_t total = 2; total <= 12; ++total) {
            if (probabilities[total - 2] > 0.0) {
                outcomes.push_back({total, probabilities[total - 2]});
            }
        }
    } else if (action.type == ActionType::roll) {
        constexpr std::array<int, 11> ways{1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1};
        for (std::uint32_t total = 2; total <= 12; ++total) {
            outcomes.push_back({total, ways[total - 2] / 36.0});
        }
    } else if (action.type == ActionType::buy_development_card) {
        std::array<int, 5> counts{};
        for (DevelopmentCard card : game.development_deck()) {
            ++counts[static_cast<std::size_t>(card)];
        }
        const double size = static_cast<double>(game.development_cards_remaining());
        for (std::uint32_t card = 0; card < counts.size(); ++card) {
            if (counts[card] > 0) {
                outcomes.push_back({card, counts[card] / size});
            }
        }
    } else if (action.type == ActionType::move_robber) {
        const auto& move = std::get<RobberMove>(action.value);
        if (move.victim.has_value()) {
            const auto& hand = game.player(*move.victim).resources;
            const double size = std::accumulate(hand.begin(), hand.end(), 0);
            for (std::uint32_t resource = 0; resource < hand.size(); ++resource) {
                if (hand[resource] > 0) {
                    outcomes.push_back({resource, hand[resource] / size});
                }
            }
        }
    }
    return outcomes;
}

/** Apply an action with an explicit outcome, so the game's RNG is never used. */
void execute_outcome(Game& game, const Action& action, std::optional<std::uint32_t> code) {
    if (!code.has_value()) {
        game.execute(action);
        return;
    }
    switch (action.type) {
        case ActionType::roll: {
            // Balanced dice: a card of that total the deck still holds (which
            // one does not matter, only totals do).
            const int total = static_cast<int>(*code);
            game.execute(
                action, game.dice_mode() == DiceMode::balanced
                            ? game.balanced_dice().card_for_total(total)
                            : (total <= 7 ? Dice{1, total - 1} : Dice{6, total - 6}));
            return;
        }
        case ActionType::buy_development_card:
            game.execute(action, std::nullopt, static_cast<DevelopmentCard>(*code));
            return;
        case ActionType::move_robber:
            game.execute(action, std::nullopt, std::nullopt, static_cast<Resource>(*code));
            return;
        default:
            throw std::logic_error("outcome given for a deterministic action");
    }
}

enum class NodeKind : std::uint8_t { decision, chance, terminal };

/**
 * A decision edge (action = codec index, prior) or a chance outcome
 * (action = outcome code, prior = probability). Several outcomes of one
 * chance node may share a child when they lead to the same position.
 */
struct TreeEdge {
    std::uint32_t action{};
    float prior{};
    std::uint32_t child{kNone};
    /**
     * A decision edge whose action has exactly one random outcome (a steal
     * from a one-kind hand, a purchase from a one-kind deck): its code, else
     * kNone. The child's position follows it, so when advance re-parents
     * the child to this edge the outcome travels with it: a determinized
     * search must still refuse to advance along it (the world's hidden
     * cards drew it, not the real game's).
     */
    std::uint32_t outcome{kNone};
};

struct Node {
    /**
     * The position, for decision and terminal nodes (chance nodes use their
     * parent's). With SearchConfig::release_games it is dropped once the
     * node is expanded and rebuilt from the parent when a child needs it.
     */
    std::unique_ptr<Game> game;
    Values value_sum{};
    /**
     * Outcome children: identifies the position among its siblings. With
     * SearchConfig::transpositions, the whole position's hash: the tree
     * table's key.
     */
    std::uint64_t fingerprint{};
    std::uint32_t visits{};
    std::uint32_t parent{kNone};
    std::uint32_t first_edge{};
    std::uint32_t num_edges{};
    /** Codec index of the action that led here (the drawn action for chance nodes). */
    std::uint32_t action{};
    /** The chance outcome that led here, or kNone. */
    std::uint32_t outcome{kNone};
    std::uint16_t depth{};
    NodeKind kind{NodeKind::decision};
    std::uint8_t to_play{};
    std::uint8_t winner{};
    bool expanded{};
    bool pending{};
    /** A chance node of a dice roll (SearchStats::roll_depth counts them). */
    bool roll{};
    /**
     * Its visits count simulations that its parent's visits do not: another
     * edge led here as well (a transposition), or its parent's statistics
     * were restarted by advance (SearchPool::Impl::extract) after it was
     * visited. Set only with transpositions.
     */
    bool foreign{};
};

struct Tree {
    std::vector<Node> nodes;
    std::vector<TreeEdge> edges;
    /**
     * Per node, how many of its visits are still in flight: of leaves
     * awaiting evaluation and of descents that ran into one
     * (SearchConfig::exclude_inflight; empty when the option is off, and
     * shorter than `nodes` where no node beyond has had any). All zero
     * whenever the search has nothing pending.
     */
    std::vector<std::uint32_t> inflight;
    /**
     * Decision and terminal nodes at depth two or more by fingerprint, so a
     * position another order of actions reaches again is searched once
     * (SearchConfig::transpositions). Empty when the option is off.
     */
    std::unordered_multimap<std::uint64_t, std::uint32_t> table;
    std::uint64_t coalesced{};
    std::uint64_t rebuilt{};
    std::uint64_t transpositions{};
    int players{};
};

/**
 * What can differ between the outcomes of one chance action from one
 * position: hands, scores, the bank, the deck and whose prompt it is, and
 * with balanced dice their state (two totals that pay the same leave
 * different decks). Random dice leave the hash as it always was.
 */
std::uint64_t outcome_fingerprint(const Game& game) {
    std::uint64_t hash = 1469598103934665603ULL;
    const auto mix = [&hash](std::uint64_t value) {
        hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
    };
    for (std::size_t seat = 0; seat < game.players().size(); ++seat) {
        const PlayerState& player = game.players()[seat];
        for (std::size_t i = 0; i < 5; ++i) {
            mix(static_cast<std::uint64_t>(player.resources[i]));
            mix(static_cast<std::uint64_t>(player.development_cards[i]));
        }
        mix(static_cast<std::uint64_t>(player.actual_victory_points));
        mix(static_cast<std::uint64_t>(game.remaining_discards(game.colors()[seat])));
    }
    for (int count : game.resource_bank()) {
        mix(static_cast<std::uint64_t>(count));
    }
    mix(game.development_cards_remaining());
    mix(static_cast<std::uint64_t>(game.current_player_index()));
    mix(static_cast<std::uint64_t>(game.current_prompt()));
    mix(static_cast<std::uint64_t>(game.is_road_building()));
    if (game.dice_mode() == DiceMode::balanced) {
        const BalancedDice& dice = game.balanced_dice();
        mix(dice.deck);
        for (int i = 0; i < dice.recent_count; ++i) {
            mix(static_cast<std::uint64_t>(dice.recent[static_cast<std::size_t>(i)]));
        }
        mix(static_cast<std::uint64_t>(dice.recent_count));
        for (int seat = 0; seat < dice.seats; ++seat) {
            mix(static_cast<std::uint64_t>(dice.sevens[static_cast<std::size_t>(seat)]));
        }
        mix(static_cast<std::uint64_t>(dice.streak_player + 1));
        mix(static_cast<std::uint64_t>(dice.streak_count));
        mix(static_cast<std::uint64_t>(dice.left));
    }
    return hash;
}

/**
 * The outcome fingerprint plus what a reordering of one turn's actions can
 * change: the board, the turn and what each seat has played and rolled. A
 * hash only (the RNG is left out, and hashes collide): the transposition
 * table verifies a match with Game::search_equivalent.
 */
std::uint64_t transposition_key(const Game& game) {
    std::uint64_t hash = outcome_fingerprint(game);
    const auto mix = [&hash](std::uint64_t value) {
        hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
    };
    const auto signed_mix = [&mix](int value) {
        mix(static_cast<std::uint64_t>(static_cast<std::int64_t>(value)));
    };
    mix(static_cast<std::uint64_t>(game.num_turns()));
    mix(static_cast<std::uint64_t>(game.current_turn_index()));
    mix(static_cast<std::uint64_t>(game.completed_turns()));
    mix(static_cast<std::uint64_t>(game.is_initial_build_phase()));
    mix(static_cast<std::uint64_t>(game.free_roads_available()));
    const auto taken = game.largest_army_taken_from();
    mix(taken.has_value() ? static_cast<std::uint64_t>(*taken) + 1 : 0);
    const Board& board = game.board();
    for (const auto& [node, building] : board.buildings()) {
        mix(static_cast<std::uint64_t>(node) * 16 + static_cast<std::uint64_t>(building.color) * 2 +
            static_cast<std::uint64_t>(building.building));
    }
    for (const auto& [edge, color] : board.roads()) {
        signed_mix(edge.a);
        signed_mix(edge.b);
        mix(static_cast<std::uint64_t>(color));
    }
    const Coordinate robber = board.robber_coordinate();
    signed_mix(robber.x);
    signed_mix(robber.y);
    signed_mix(robber.z);
    const auto longest = board.longest_road_color();
    mix(longest.has_value() ? static_cast<std::uint64_t>(*longest) + 1 : 0);
    for (const PlayerState& player : game.players()) {
        for (int count : player.played_development_cards) {
            mix(static_cast<std::uint64_t>(count));
        }
        mix(static_cast<std::uint64_t>(player.has_rolled));
    }
    return hash;
}

struct Leaf {
    std::uint32_t world{};
    std::uint32_t node{};
    /** A root awaiting its first evaluation (no virtual visits, no simulation). */
    bool root{};
    /** The Gumbel root edge this simulation was sent down, or kNone. */
    std::uint32_t root_edge{kNone};
    /**
     * The nodes this simulation went through, root first. Values back up
     * along it rather than along parents: with transpositions a node can
     * have several.
     */
    std::vector<std::uint32_t> path;
};

struct GumbelRoot {
    std::vector<double> logits;
    std::vector<double> noise;
    std::vector<std::uint32_t> own_visits;
    /**
     * Likely worlds: the simulations each root edge has started in each
     * world (edge after edge), by which the edge's next world is chosen.
     */
    std::vector<std::uint32_t> dealt;
    double root_value{};
    std::vector<std::pair<int, int>> phases;
    int phase{-1};
    std::vector<std::size_t> survivors;
    std::vector<std::size_t> queue;
};

struct Search {
    std::int64_t id{};
    /** The worker thread that always runs this search (allocator affinity). */
    std::size_t lane{};
    std::mt19937_64 rng;
    int players{};
    int root_player{};
    bool determinized{};
    /**
     * Determinized roots: the real game's legal actions (the root player
     * knows its own options), to which every world's root is restricted.
     */
    std::vector<std::uint8_t> root_mask;
    std::vector<Tree> worlds;
    /** World of each simulation, cyclically; merged samples appear repeatedly. */
    std::vector<std::uint32_t> schedule;
    /**
     * Likely worlds (WorldChoice::likely): each world's probability among
     * the worlds, which is its share of the simulations in place of the
     * schedule. Empty otherwise.
     */
    std::vector<double> weights;
    /** Likely worlds at a PUCT root: the simulations started in each world. */
    std::vector<std::uint32_t> dealt;
    int budget{};
    /** The search's own settings (SearchOptions over the pool's config). */
    int cap{};
    int max_pending{};
    double dirichlet_alpha{};
    double root_policy_temperature{};
    double forced_playouts{};
    RootSelection root{RootSelection::puct};
    /**
     * Each world's root priors as they were before the root temperature and
     * the Dirichlet noise changed the edges; empty while the edges are as
     * the network gave them.
     */
    std::vector<std::vector<float>> clean_priors;
    int started{};
    int completed{};
    int pending{};
    bool roots_ready{};
    bool done{};
    int roots_evaluated{};
    double root_net_value{};
    std::optional<GumbelRoot> gumbel;
    std::vector<Leaf> issued;
    std::uint64_t simulations{};
    std::uint64_t evaluations{};
    std::uint64_t depth_sum{};
    std::uint32_t max_depth{};
    std::array<std::uint64_t, kRollDepthBuckets> roll_depth{};
    std::array<std::uint64_t, kPlyDepthBuckets> ply_depth{};
    std::array<std::uint64_t, kPlyDepthBuckets> choice_depth{};
    std::uint64_t roll_depth_sum{};
    std::uint64_t ply_depth_sum{};
    std::uint64_t choice_depth_sum{};
    /** Descents that reached a leaf awaiting its evaluation. */
    std::uint64_t collisions{};
};

/**
 * The world of the next simulation when worlds take simulations in
 * proportion to `weights` and have had `dealt` of them so far. Earliest
 * deadline first over the worlds whose next simulation is due: with weight p
 * a world's k-th simulation belongs in slots floor((k - 1) / p) to
 * ceil(k / p) - 1, and taking the due one that ends soonest keeps every
 * world, after any number of simulations t, within one of p * t (the weights
 * sum to 1, so one simulation per slot is always enough). Ties go to the
 * first, most likely, world. Counts that left the pattern (visits carried by
 * a reroot, withdrawn leaves) are pulled back to it: when no world is due,
 * the one furthest behind its share goes.
 */
std::uint32_t next_world(std::span<const double> weights, std::span<const std::uint32_t> dealt) {
    // Slack for the rounding of a quotient that is a whole number.
    constexpr double kSlack = 1e-9;
    const double slot = static_cast<double>(std::accumulate(dealt.begin(), dealt.end(), std::uint64_t{0}));
    std::uint32_t best = kNone;
    double best_deadline = std::numeric_limits<double>::infinity();
    for (std::uint32_t w = 0; w < weights.size(); ++w) {
        if (std::floor(dealt[w] / weights[w] + kSlack) > slot) {
            continue;
        }
        const double deadline = std::ceil((dealt[w] + 1.0) / weights[w] - kSlack);
        if (deadline < best_deadline) {
            best_deadline = deadline;
            best = w;
        }
    }
    if (best != kNone) {
        return best;
    }
    best = 0;
    double most_behind = -std::numeric_limits<double>::infinity();
    for (std::uint32_t w = 0; w < weights.size(); ++w) {
        const double behind = weights[w] * (slot + 1.0) - dealt[w];
        if (behind > most_behind) {
            most_behind = behind;
            best = w;
        }
    }
    return best;
}

/** ``(actions kept, simulations)`` per Sequential Halving phase, as mctx. */
std::vector<std::pair<int, int>> halving_phases(int considered, int simulations) {
    std::vector<std::pair<int, int>> phases;
    if (simulations < 1) {
        return phases;
    }
    if (considered <= 1) {
        phases.emplace_back(1, simulations);
        return phases;
    }
    const int log2max = static_cast<int>(std::ceil(std::log2(considered)));
    int used = 0;
    int kept = considered;
    while (used < simulations) {
        const int extra = std::max(1, simulations / (log2max * kept));
        const int phase = std::min(extra * kept, simulations - used);
        phases.emplace_back(kept, phase);
        used += phase;
        kept = std::max(2, kept / 2);
    }
    return phases;
}

std::vector<double> softmax(const std::vector<double>& logits) {
    std::vector<double> result(logits.size());
    if (logits.empty()) {
        return result;
    }
    const double top = *std::max_element(logits.begin(), logits.end());
    double total = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        result[i] = std::exp(logits[i] - top);
        total += result[i];
    }
    for (double& value : result) {
        value /= total;
    }
    return result;
}

/** What every seat sees of two positions of one game, plus `observer`'s own cards. */
bool same_public_state(const Game& lhs, const Game& rhs, int observer) {
    const auto total = [](const std::array<int, 5>& counts) {
        return std::accumulate(counts.begin(), counts.end(), 0);
    };
    if (lhs.resource_bank() != rhs.resource_bank() ||
        lhs.development_cards_remaining() != rhs.development_cards_remaining() ||
        lhs.current_player_index() != rhs.current_player_index() ||
        lhs.current_prompt() != rhs.current_prompt() || lhs.num_turns() != rhs.num_turns() ||
        lhs.balanced_dice() != rhs.balanced_dice() ||
        lhs.largest_army_taken_from() != rhs.largest_army_taken_from()) {
        return false;
    }
    for (std::size_t seat = 0; seat < lhs.players().size(); ++seat) {
        const PlayerState& a = lhs.players()[seat];
        const PlayerState& b = rhs.players()[seat];
        if (total(a.resources) != total(b.resources) ||
            total(a.development_cards) != total(b.development_cards) ||
            a.played_development_cards != b.played_development_cards ||
            a.victory_points != b.victory_points || a.has_rolled != b.has_rolled ||
            lhs.remaining_discards(lhs.colors()[seat]) != rhs.remaining_discards(rhs.colors()[seat])) {
            return false;
        }
        if (static_cast<int>(seat) == observer &&
            (a.resources != b.resources || a.development_cards != b.development_cards)) {
            return false;
        }
    }
    return true;
}

bool same_hidden_state(const Game& lhs, const Game& rhs) {
    for (std::size_t seat = 0; seat < lhs.players().size(); ++seat) {
        const PlayerState& a = lhs.players()[seat];
        const PlayerState& b = rhs.players()[seat];
        if (a.resources != b.resources || a.development_cards != b.development_cards ||
            a.development_card_owned_at_start != b.development_card_owned_at_start) {
            return false;
        }
    }
    return true;
}

}  // namespace

struct SearchPool::Impl {
    Impl(std::shared_ptr<const ActionCodec> action_codec,
         std::shared_ptr<const ObservationEncoder> observation_encoder,
         SearchConfig search_config)
        : codec(std::move(action_codec)),
          encoder(std::move(observation_encoder)),
          config(search_config) {
        if (!codec || !encoder) {
            throw std::invalid_argument("search needs an action codec and an observation encoder");
        }
        if (!std::isfinite(config.c_puct) || config.c_puct < 0.0) {
            throw std::invalid_argument("c_puct must be finite and non-negative");
        }
        if (config.simulations < 1 || config.max_pending < 1) {
            throw std::invalid_argument("simulations and max_pending must be positive");
        }
        if (config.max_players < 2 || config.max_players > static_cast<int>(kMaxSeats)) {
            throw std::invalid_argument("max_players must be between two and six");
        }
        if (config.determinizations < 0 || config.threads < 0) {
            throw std::invalid_argument("determinizations and threads must be non-negative");
        }
        if (config.free_backlog < 0) {
            throw std::invalid_argument("free_backlog must be non-negative");
        }
        if (config.world_choice == WorldChoice::likely && config.determinizations < 1) {
            throw std::invalid_argument(
                "likely worlds need determinizations: how many of the most likely worlds to search");
        }
        if (config.gumbel_considered < 1 || !(config.gumbel_scale >= 0.0) ||
            !(config.gumbel_c_visit >= 0.0) || !(config.gumbel_c_scale >= 0.0)) {
            throw std::invalid_argument("invalid Gumbel settings");
        }
        if (!(config.dirichlet_fraction >= 0.0 && config.dirichlet_fraction <= 1.0)) {
            throw std::invalid_argument("Dirichlet fraction must be in [0, 1]");
        }
        if (!std::isfinite(config.fpu_value) || !std::isfinite(config.fpu_reduction)) {
            throw std::invalid_argument("first-play urgency settings must be finite");
        }
        check_root(config.root_policy_temperature, config.forced_playouts, config.root);
        if (config.collision_retries < 0) {
            throw std::invalid_argument("collision_retries must be non-negative");
        }
        if (codec->size() >= kNone) {
            throw std::invalid_argument("action space is too large");
        }
        const int threads = config.threads == 0
            ? static_cast<int>(std::max(1U, std::thread::hardware_concurrency()))
            : config.threads;
        workers = std::make_unique<WorkerPool>(threads);
    }

    /** Refuse a root temperature or forced playouts no root can run with, and either at a Gumbel root. */
    void check_root(double temperature, double forced, RootSelection root) const {
        if (!std::isfinite(temperature) || temperature <= 0.0) {
            throw std::invalid_argument("root policy temperature must be finite and positive");
        }
        if (!std::isfinite(forced) || forced < 0.0) {
            throw std::invalid_argument("forced playouts must be finite and non-negative");
        }
        if (root != RootSelection::puct && (temperature != 1.0 || forced != 0.0)) {
            throw std::invalid_argument(
                "root policy temperature and forced playouts shape a PUCT root's selection; "
                "Sequential Halving plans a Gumbel root's visits itself");
        }
    }

    /** Refuse settings a search cannot run with (as the constructor does). */
    void check(const SearchOptions& options) const {
        if ((options.simulations.has_value() && *options.simulations < 1) ||
            (options.max_pending.has_value() && *options.max_pending < 1)) {
            throw std::invalid_argument("simulations and max_pending must be positive");
        }
        if (options.dirichlet_alpha.has_value() && !std::isfinite(*options.dirichlet_alpha)) {
            throw std::invalid_argument("Dirichlet alpha must be finite");
        }
        check_root(
            options.root_policy_temperature.value_or(config.root_policy_temperature),
            options.forced_playouts.value_or(config.forced_playouts), options.root.value_or(config.root));
    }

    /** Give a search its settings: the options, else the pool's. */
    void configure(Search& search, const SearchOptions& options) const {
        search.cap = options.simulations.value_or(config.simulations);
        search.max_pending = options.max_pending.value_or(config.max_pending);
        search.dirichlet_alpha = options.dirichlet_alpha.value_or(config.dirichlet_alpha);
        search.root_policy_temperature =
            options.root_policy_temperature.value_or(config.root_policy_temperature);
        search.forced_playouts = options.forced_playouts.value_or(config.forced_playouts);
        search.root = options.root.value_or(config.root);
    }

    std::shared_ptr<const ActionCodec> codec;
    std::shared_ptr<const ObservationEncoder> encoder;
    SearchConfig config;
    std::map<std::int64_t, std::unique_ptr<Search>> searches;
    std::int64_t next_id{};
    std::size_t rotation{};
    struct Row {
        Search* search{};
        Leaf leaf;
    };
    std::vector<Row> batch;
    std::shared_ptr<EvalCache> cache;
    /**
     * With a cache, where each leaf of `batch` gets its outputs from: the
     * rows written for the network are fewer than the leaves.
     */
    struct Round {
        /** The cache's generation when the round was collected. */
        std::uint32_t generation{};
        /** The first of the round's use stamps for the cache's entries, one per leaf. */
        std::uint64_t stamp{};
        /** Per leaf: its row's key. */
        std::vector<EvalCache::Key> keys;
        /** Per leaf: the written row with its outputs, or kNone: `outputs` has them, from the cache. */
        std::vector<std::uint32_t> source;
        /** Per written row: the leaf it was encoded for. */
        std::vector<std::uint32_t> rows;
        /** Leaves answered from the cache, and by an earlier leaf's row. */
        std::size_t held{};
        std::size_t repeats{};
        /** Per leaf: its encoded row, and its outputs (logits, then values) if the cache had them. */
        std::vector<float> encoded;
        std::vector<float> outputs;
        /** Open addressing over the round's keys: the first leaf with each. */
        std::vector<std::uint32_t> index;
    };
    Round round;
    std::unique_ptr<WorkerPool> workers;
    /** A discarded tree (see discard), waiting for the thread that ran its search to free it. */
    struct Removed {
        Tree tree;
        std::size_t lane{};
        /** Its games' map, held here so that no worker thread drops a map's last reference. */
        std::shared_ptr<const CatanMap> map;
    };
    std::vector<Removed> removed;
    /** Tree nodes in `removed`: never above config.free_backlog. */
    std::size_t removed_nodes{};

    // ---------------------------------------------------------------- lookup

    Search& find(std::int64_t id) const {
        const auto it = searches.find(id);
        if (it == searches.end()) {
            throw std::out_of_range("no search with this id");
        }
        return *it->second;
    }

    // --------------------------------------------------------------- removal

    /**
     * Leave trees the pool will not read again to free_removed: those of a
     * search being removed, or what advance cut away (`nodes`: the tree
     * nodes they still own, on `lane`). A tree owns its nodes and games
     * outright and a game shares nothing but its immutable map, `map`. With
     * more nodes than config.free_backlog, or in a pool of one thread, the
     * trees stay where they are, for the caller to free.
     */
    void discard(
        std::vector<Tree>& trees, std::size_t nodes, std::size_t lane, const std::shared_ptr<const CatanMap>& map) {
        const auto limit = static_cast<std::size_t>(config.free_backlog);
        if (nodes == 0 || nodes > limit || workers->threads() == 1) {
            return;
        }
        if (nodes > limit - removed_nodes) {
            free_removed();
        }
        // Room first: if it cannot be had, no tree has moved.
        removed.reserve(removed.size() + trees.size());
        for (Tree& tree : trees) {
            removed.push_back({std::move(tree), lane, map});
        }
        removed_nodes += nodes;
    }

    /** The trees of a search about to be removed. */
    void discard(Search& search) {
        std::size_t nodes = 0;
        for (const Tree& tree : search.worlds) {
            nodes += tree.nodes.size();
        }
        if (nodes > 0) {
            // A root keeps its game (release_games spares it).
            const std::unique_ptr<Game>& root = search.worlds.front().nodes.front().game;
            discard(search.worlds, nodes, search.lane, root ? root->board().shared_map() : nullptr);
        }
    }

    /**
     * Free the discarded trees, each on the thread that ran its search and so
     * allocated its games: the threads free side by side, every allocator
     * arena used by its own thread. Only between loops: a thread of its own
     * freeing them in the background, beside the searching, more than
     * doubled the time the searching took (every free contends for the arena
     * its search's thread is allocating from), far more than remove saved.
     */
    void free_removed() {
        if (removed.empty()) {
            return;
        }
        std::vector<std::size_t> lanes(removed.size());
        for (std::size_t i = 0; i < removed.size(); ++i) {
            lanes[i] = removed[i].lane;
        }
        workers->run(removed.size(), [&](std::size_t i) { removed[i].tree = Tree{}; }, &lanes);
        removed.clear();
        removed_nodes = 0;
    }

    // ------------------------------------------------------------ tree nodes

    /** A node's fingerprint: what tells chance outcomes apart, or with transpositions the table's key. */
    std::uint64_t fingerprint_of(const Game& game) const {
        return config.transpositions ? transposition_key(game) : outcome_fingerprint(game);
    }

    std::uint32_t add_node(
        Tree& tree, std::unique_ptr<Game> game, std::uint64_t fingerprint, std::uint32_t parent,
        std::uint32_t action, std::uint32_t outcome) const {
        Node node;
        node.parent = parent;
        node.action = action;
        node.outcome = outcome;
        node.depth = parent == kNone ? 0 : static_cast<std::uint16_t>(tree.nodes[parent].depth + 1);
        node.to_play = static_cast<std::uint8_t>(game->current_player_index());
        if (const auto winner = game->winning_color(); winner.has_value()) {
            const auto& colors = game->colors();
            node.kind = NodeKind::terminal;
            node.winner = static_cast<std::uint8_t>(
                std::find(colors.begin(), colors.end(), *winner) - colors.begin());
        }
        node.fingerprint = fingerprint;
        // A finished game is never expanded; its value is its winner.
        if (!(config.release_games && node.kind == NodeKind::terminal)) {
            node.game = std::move(game);
        }
        if (tree.nodes.size() >= kNone) {
            throw std::length_error("search tree is too large");
        }
        tree.nodes.push_back(std::move(node));
        const auto index = static_cast<std::uint32_t>(tree.nodes.size() - 1);
        if (config.transpositions && tree.nodes[index].depth >= 2) {
            tree.table.emplace(fingerprint, index);
        }
        return index;
    }

    /**
     * The node of a new position below `parent`: with transpositions the
     * one another path already created, if any, else a new node. Links are
     * made only at depth two or more and only between nodes of equal depth:
     * a reordering of actions keeps the length, so nothing is lost; no cycle
     * can form; and the root's children stay distinct, as visits and
     * policy_target count each root edge's child. A match is verified
     * exactly, since the key leaves out the RNG and hashes collide.
     */
    std::uint32_t place(
        Tree& tree, std::unique_ptr<Game> game, std::uint64_t fingerprint, std::uint32_t parent,
        std::uint32_t action, std::uint32_t outcome) const {
        const auto depth = static_cast<std::uint16_t>(tree.nodes[parent].depth + 1);
        if (config.transpositions && depth >= 2) {
            const auto [begin, end] = tree.table.equal_range(fingerprint);
            for (auto it = begin; it != end; ++it) {
                const std::uint32_t found = it->second;
                if (tree.nodes[found].depth != depth) {
                    continue;
                }
                // Verifying a released game rebuilds it; drop it again so lookups do not grow the tree.
                const bool held = tree.nodes[found].game != nullptr;
                const bool same = game_of(tree, found).search_equivalent(*game);
                if (!held) {
                    tree.nodes[found].game.reset();
                }
                if (same) {
                    ++tree.transpositions;
                    tree.nodes[found].foreign = true;
                    return found;
                }
            }
        }
        return add_node(tree, std::move(game), fingerprint, parent, action, outcome);
    }

    /** A node's position, rebuilt from its parent's (recursively) if it was released. */
    const Game& game_of(Tree& tree, std::uint32_t node) const {
        if (tree.nodes[node].game) {
            return *tree.nodes[node].game;
        }
        const Node& target = tree.nodes[node];
        const Node& parent = tree.nodes[target.parent];
        const std::uint32_t source = parent.kind == NodeKind::chance ? parent.parent : target.parent;
        const std::uint32_t action = target.action;
        const std::uint32_t outcome = target.outcome;
        const Game& base = game_of(tree, source);
        auto game = std::make_unique<Game>(base);
        execute_outcome(
            *game, codec->decode(base, action),
            outcome == kNone ? std::nullopt : std::optional<std::uint32_t>(outcome));
        ++tree.rebuilt;
        tree.nodes[node].game = std::move(game);
        return *tree.nodes[node].game;
    }

    /** Create the child behind a decision edge: a chance node or a new position. */
    std::uint32_t create_child(Tree& tree, std::uint32_t node, std::uint32_t edge) const {
        const Game& game = game_of(tree, node);
        const std::uint32_t index = tree.edges[edge].action;
        const Action action = codec->decode(game, index);
        const auto outcomes = chance_outcomes(game, action);
        std::uint32_t child = 0;
        if (outcomes.size() > 1) {
            Node chance;
            chance.kind = NodeKind::chance;
            chance.parent = node;
            chance.depth = static_cast<std::uint16_t>(tree.nodes[node].depth + 1);
            chance.to_play = tree.nodes[node].to_play;
            chance.action = index;
            chance.roll = action.type == ActionType::roll;
            chance.first_edge = static_cast<std::uint32_t>(tree.edges.size());
            chance.num_edges = static_cast<std::uint32_t>(outcomes.size());
            chance.expanded = true;
            for (const Outcome& outcome : outcomes) {
                tree.edges.push_back({outcome.code, static_cast<float>(outcome.probability), kNone});
            }
            tree.nodes.push_back(std::move(chance));
            child = static_cast<std::uint32_t>(tree.nodes.size() - 1);
        } else {
            const std::uint32_t outcome = outcomes.empty() ? kNone : outcomes[0].code;
            auto next = std::make_unique<Game>(game);
            execute_outcome(
                *next, action, outcome == kNone ? std::nullopt : std::optional<std::uint32_t>(outcome));
            const std::uint64_t fingerprint = fingerprint_of(*next);
            child = place(tree, std::move(next), fingerprint, node, index, outcome);
            tree.edges[edge].outcome = outcome;
            // A forced position's only child is built; nothing needs it again.
            if (config.release_games && node != 0 && tree.nodes[node].num_edges == 1) {
                tree.nodes[node].game.reset();
            }
        }
        tree.edges[edge].child = child;
        return child;
    }

    /**
     * Build the position of one chance outcome. Outcomes reaching the same
     * position (equal fingerprints, and equal games when both are at hand)
     * share one child.
     */
    std::uint32_t create_outcome(Tree& tree, std::uint32_t chance, std::uint32_t edge) const {
        const std::uint32_t parent = tree.nodes[chance].parent;
        const std::uint32_t index = tree.nodes[chance].action;
        const Game& game = game_of(tree, parent);
        auto next = std::make_unique<Game>(game);
        execute_outcome(*next, codec->decode(game, index), tree.edges[edge].action);
        const std::uint64_t fingerprint = fingerprint_of(*next);
        const Node& node = tree.nodes[chance];
        for (std::uint32_t e = node.first_edge; e < node.first_edge + node.num_edges; ++e) {
            const std::uint32_t sibling = tree.edges[e].child;
            if (sibling != kNone && tree.nodes[sibling].fingerprint == fingerprint &&
                (!tree.nodes[sibling].game || tree.nodes[sibling].game->search_equivalent(*next))) {
                tree.edges[edge].child = sibling;
                ++tree.coalesced;
                return sibling;
            }
        }
        const std::uint32_t child =
            place(tree, std::move(next), fingerprint, chance, index, tree.edges[edge].action);
        tree.edges[edge].child = child;
        return child;
    }

    /** Expand a single-action position without asking the network. */
    void expand_forced(Tree& tree, std::uint32_t node) const {
        Node& target = tree.nodes[node];
        const Game& game = *target.game;
        target.first_edge = static_cast<std::uint32_t>(tree.edges.size());
        target.num_edges = 1;
        target.expanded = true;
        tree.edges.push_back(
            {static_cast<std::uint32_t>(codec->index(game, game.playable_actions().front())), 1.0F,
             kNone});
    }

    void expand(
        Tree& tree, std::uint32_t node, std::span<const float> logits,
        const std::vector<std::uint8_t>* restrict_to = nullptr) const {
        thread_local std::vector<std::uint8_t> mask;
        mask.assign(codec->size(), 0);
        Node& target = tree.nodes[node];
        codec->mask(*target.game, mask);
        if (restrict_to != nullptr && !restrict_to->empty()) {
            for (std::size_t i = 0; i < mask.size(); ++i) {
                mask[i] &= (*restrict_to)[i];
            }
        }
        std::vector<std::uint32_t> legal;
        double top = -std::numeric_limits<double>::infinity();
        for (std::uint32_t i = 0; i < mask.size(); ++i) {
            if (mask[i] != 0) {
                legal.push_back(i);
                if (std::isfinite(logits[i])) {
                    top = std::max(top, static_cast<double>(logits[i]));
                }
            }
        }
        std::vector<double> weights(legal.size());
        double total = 0.0;
        for (std::size_t i = 0; i < legal.size(); ++i) {
            const float logit = logits[legal[i]];
            weights[i] = std::isfinite(logit) ? std::exp(static_cast<double>(logit) - top) : 0.0;
            total += weights[i];
        }
        if (!std::isfinite(total) || total <= kTiny) {
            std::fill(weights.begin(), weights.end(), 1.0);
            total = static_cast<double>(weights.size());
        }
        target.first_edge = static_cast<std::uint32_t>(tree.edges.size());
        target.num_edges = static_cast<std::uint32_t>(legal.size());
        target.expanded = true;
        target.pending = false;
        for (std::size_t i = 0; i < legal.size(); ++i) {
            tree.edges.push_back({legal[i], static_cast<float>(weights[i] / total), kNone});
        }
    }

    // ------------------------------------------------------------ statistics

    static double mean(const Node& node, int seat) {
        return node.value_sum[static_cast<std::size_t>(seat)] / node.visits;
    }

    /**
     * The visits of a node that have a value behind them: all of them, or
     * with SearchConfig::exclude_inflight all but those in flight.
     */
    static std::uint32_t valued(const Tree& tree, std::uint32_t node) {
        const std::uint32_t visits = tree.nodes[node].visits;
        return node < tree.inflight.size() ? visits - tree.inflight[node] : visits;
    }

    /** A node's mean value for `seat` over its valued visits, of which it has some. */
    static double mean(const Tree& tree, std::uint32_t node, int seat) {
        return tree.nodes[node].value_sum[static_cast<std::size_t>(seat)] / valued(tree, node);
    }

    /** Count (or take back) one in-flight visit of every node of `path`. */
    void fly(Tree& tree, std::span<const std::uint32_t> path, bool add) const {
        if (!config.exclude_inflight) {
            return;
        }
        for (const std::uint32_t n : path) {
            if (n >= tree.inflight.size()) {
                tree.inflight.resize(tree.nodes.size(), 0);
            }
            tree.inflight[n] += add ? 1U : ~0U;
        }
    }

    /**
     * A child's value for `seat`; chance children average their visited
     * outcomes, renormalized over the visited probability. nullopt if unvisited.
     */
    static std::optional<double> child_value(const Tree& tree, std::uint32_t child, int seat) {
        if (child == kNone || valued(tree, child) == 0) {
            return std::nullopt;
        }
        const Node& node = tree.nodes[child];
        if (node.kind != NodeKind::chance) {
            return mean(tree, child, seat);
        }
        double weight = 0.0;
        double value = 0.0;
        for (std::uint32_t e = node.first_edge; e < node.first_edge + node.num_edges; ++e) {
            const std::uint32_t outcome = tree.edges[e].child;
            if (outcome != kNone && valued(tree, outcome) > 0) {
                weight += tree.edges[e].prior;
                value += tree.edges[e].prior * mean(tree, outcome, seat);
            }
        }
        if (weight <= kTiny) {
            return mean(tree, child, seat);
        }
        return value / weight;
    }

    static std::uint32_t edge_visits(const Tree& tree, const TreeEdge& edge) {
        return edge.child == kNone ? 0 : tree.nodes[edge.child].visits;
    }

    /**
     * The edge PUCT descends, after the forced playouts at a root: with
     * `forced` > 0 (SearchConfig::forced_playouts, passed for the root only)
     * the visited edge furthest below sqrt(forced * prior * total) visits,
     * when one is below (KataGo: an edge without a visit is PUCT's to open).
     * Visits include the leaves awaiting evaluation.
     */
    std::uint32_t select_edge(const Tree& tree, std::uint32_t node_index, double forced = 0.0) const {
        const Node& node = tree.nodes[node_index];
        const int seat = node.to_play;
        std::uint64_t total = 0;
        for (std::uint32_t e = node.first_edge; e < node.first_edge + node.num_edges; ++e) {
            total += edge_visits(tree, tree.edges[e]);
        }
        if (forced > 0.0) {
            std::uint32_t short_edge = kNone;
            double shortfall = 0.0;
            for (std::uint32_t e = node.first_edge; e < node.first_edge + node.num_edges; ++e) {
                const TreeEdge& edge = tree.edges[e];
                const std::uint32_t visits = edge_visits(tree, edge);
                // With collision retries, not one whose own evaluation is awaited either:
                // a descent to it would only collide.
                if (visits == 0 || (config.collision_retries > 0 && tree.nodes[edge.child].pending)) {
                    continue;
                }
                const double missing =
                    std::sqrt(forced * edge.prior * static_cast<double>(total)) - static_cast<double>(visits);
                if (missing > shortfall) {
                    shortfall = missing;
                    short_edge = e;
                }
            }
            if (short_edge != kNone) {
                return short_edge;
            }
        }
        double fpu = config.fpu_value;
        if (fpu < 0.0 || fpu > 1.0) {
            fpu = (valued(tree, node_index) > 0 ? mean(tree, node_index, seat) : 1.0 / tree.players) -
                  config.fpu_reduction;
        }
        const double exploration = config.c_puct * std::sqrt(static_cast<double>(total) + 1.0);
        std::uint32_t best = node.first_edge;
        double best_score = -std::numeric_limits<double>::infinity();
        for (std::uint32_t e = node.first_edge; e < node.first_edge + node.num_edges; ++e) {
            const TreeEdge& edge = tree.edges[e];
            const double q = child_value(tree, edge.child, seat).value_or(fpu);
            const double score =
                q + exploration * edge.prior / (1.0 + static_cast<double>(edge_visits(tree, edge)));
            if (score > best_score) {
                best_score = score;
                best = e;
            }
        }
        return best;
    }

    static std::uint32_t sample_outcome(const Tree& tree, const Node& chance, std::mt19937_64& rng) {
        double total = 0.0;
        for (std::uint32_t e = chance.first_edge; e < chance.first_edge + chance.num_edges; ++e) {
            total += tree.edges[e].prior;
        }
        double draw = random::uniform(rng) * total;
        for (std::uint32_t e = chance.first_edge; e < chance.first_edge + chance.num_edges; ++e) {
            draw -= tree.edges[e].prior;
            if (draw < 0.0) {
                return e;
            }
        }
        return chance.first_edge + chance.num_edges - 1;
    }

    /** Add `values` to every node of `path`, the nodes one simulation went through. */
    static void backup(
        Tree& tree, std::span<const std::uint32_t> path, const Values& values, bool count_visit) {
        for (const std::uint32_t n : path) {
            Node& target = tree.nodes[n];
            if (count_visit) {
                ++target.visits;
            }
            for (std::size_t seat = 0; seat < kMaxSeats; ++seat) {
                target.value_sum[seat] += values[seat];
            }
        }
    }

    static Values terminal_values(const Node& node) {
        Values values{};
        values[node.winner] = 1.0;
        return values;
    }

    // -------------------------------------------------------------- selection

    enum class Stop : std::uint8_t { leaf, terminal, collision, dead_end };

    struct Descent {
        Stop stop{};
        std::uint32_t node{};
    };

    /** Walk from the root to the next leaf, recording the nodes passed in `path`. */
    Descent descend(
        Search& search, Tree& tree, std::optional<std::size_t> root_edge,
        std::vector<std::uint32_t>& path) const {
        path.clear();
        std::uint32_t node = 0;
        while (true) {
            path.push_back(node);
            Node& current = tree.nodes[node];
            if (current.kind == NodeKind::terminal) {
                return {Stop::terminal, node};
            }
            std::uint32_t edge = 0;
            if (current.kind == NodeKind::chance) {
                edge = sample_outcome(tree, current, search.rng);
                const std::uint32_t child = tree.edges[edge].child;
                node = child != kNone ? child : create_outcome(tree, node, edge);
                continue;
            }
            if (current.pending) {
                return {Stop::collision, node};
            }
            if (!current.expanded) {
                if (!(config.skip_forced && node != 0 && current.game->playable_actions().size() == 1)) {
                    return {Stop::leaf, node};
                }
                expand_forced(tree, node);
            }
            if (current.num_edges == 0) {
                return {Stop::dead_end, node};
            }
            edge = node == 0 && root_edge.has_value()
                ? current.first_edge + static_cast<std::uint32_t>(*root_edge)
                : select_edge(tree, node, node == 0 ? search.forced_playouts : 0.0);
            const std::uint32_t child = tree.edges[edge].child;
            node = child != kNone ? child : create_child(tree, node, edge);
        }
    }

    /** Count one simulation that went through `path` (root first, its leaf last). */
    static void record_depth(Search& search, const Tree& tree, std::span<const std::uint32_t> path) {
        const Node& node = tree.nodes[path.back()];
        ++search.simulations;
        search.depth_sum += node.depth;
        search.max_depth = std::max<std::uint32_t>(search.max_depth, node.depth);
        std::uint32_t rolls = 0;
        std::uint32_t plies = 0;
        std::uint32_t choices = 0;
        for (std::size_t i = 0; i + 1 < path.size(); ++i) {
            const Node& passed = tree.nodes[path[i]];
            if (passed.kind == NodeKind::chance) {
                rolls += passed.roll;
            } else {
                ++plies;
                choices += passed.num_edges > 1;
            }
        }
        ++search.roll_depth[std::min<std::size_t>(rolls, kRollDepthBuckets - 1)];
        ++search.ply_depth[depth_bucket(plies)];
        ++search.choice_depth[depth_bucket(choices)];
        search.roll_depth_sum += rolls;
        search.ply_depth_sum += plies;
        search.choice_depth_sum += choices;
    }

    // ----------------------------------------------------------------- Gumbel

    /** Root visits and values for the root player, per root edge, over all worlds. */
    void root_statistics(
        const Search& search, std::vector<double>& visits, std::vector<double>& values) const {
        const std::size_t count = search.worlds.front().nodes.front().num_edges;
        visits.assign(count, 0.0);
        values.assign(count, 0.0);
        for (const Tree& tree : search.worlds) {
            const Node& root = tree.nodes.front();
            for (std::size_t i = 0; i < count; ++i) {
                const TreeEdge& edge = tree.edges[root.first_edge + i];
                const double n = edge_visits(tree, edge);
                if (n > 0) {
                    visits[i] += n;
                    values[i] += n * child_value(tree, edge.child, search.root_player).value_or(0.0);
                }
            }
        }
        for (std::size_t i = 0; i < count; ++i) {
            if (visits[i] > 0) {
                values[i] /= visits[i];
            }
        }
    }

    /** sigma(completed Q) per root edge, as v1's GumbelRoot (mctx defaults). */
    std::vector<double> gumbel_sigma(const Search& search) const {
        const GumbelRoot& gumbel = *search.gumbel;
        std::vector<double> visits;
        std::vector<double> values;
        root_statistics(search, visits, values);
        const std::vector<double> prior = softmax(gumbel.logits);
        double total = 0.0;
        double weight = 0.0;
        double weighted = 0.0;
        double most = 0.0;
        for (std::size_t i = 0; i < visits.size(); ++i) {
            total += visits[i];
            most = std::max(most, visits[i]);
            if (visits[i] > 0) {
                const double p = std::max(prior[i], std::numeric_limits<double>::min());
                weight += p;
                weighted += p * values[i];
            }
        }
        const double mixed = weight > 0.0
            ? (gumbel.root_value + total * weighted / weight) / (total + 1.0)
            : gumbel.root_value;
        std::vector<double> completed(visits.size());
        for (std::size_t i = 0; i < visits.size(); ++i) {
            completed[i] = visits[i] > 0 ? values[i] : mixed;
        }
        if (config.gumbel_rescale_values && !completed.empty()) {
            const auto [low, high] = std::minmax_element(completed.begin(), completed.end());
            const double lowest = *low;
            const double range = std::max(*high - lowest, 1e-8);
            for (double& value : completed) {
                value = (value - lowest) / range;
            }
        } else {
            for (double& value : completed) {
                value = std::clamp(value, 0.0, 1.0);
            }
        }
        const double scale = (config.gumbel_c_visit + most) * config.gumbel_c_scale;
        for (double& value : completed) {
            value *= scale;
        }
        return completed;
    }

    std::optional<std::size_t> next_root_edge(Search& search) const {
        GumbelRoot& gumbel = *search.gumbel;
        if (gumbel.queue.empty()) {
            // Halving ranks finished phases only, so wait for pending leaves.
            if (search.pending > 0 ||
                gumbel.phase + 1 >= static_cast<int>(gumbel.phases.size())) {
                return std::nullopt;
            }
            ++gumbel.phase;
            const auto [kept, simulations] = gumbel.phases[static_cast<std::size_t>(gumbel.phase)];
            // Re-rank after every phase, as mctx does before each simulation:
            // the leader gets a partial phase's extra visit, and the order is
            // never left over from an earlier shrink.
            if (gumbel.phase > 0) {
                const auto sigma = gumbel_sigma(search);
                std::stable_sort(
                    gumbel.survivors.begin(), gumbel.survivors.end(),
                    [&](std::size_t a, std::size_t b) {
                        return gumbel.noise[a] + gumbel.logits[a] + sigma[a] >
                               gumbel.noise[b] + gumbel.logits[b] + sigma[b];
                    });
                if (static_cast<std::size_t>(kept) < gumbel.survivors.size()) {
                    gumbel.survivors.resize(static_cast<std::size_t>(kept));
                }
            }
            for (int i = 0; i < simulations; ++i) {
                gumbel.queue.push_back(gumbel.survivors[static_cast<std::size_t>(i) % gumbel.survivors.size()]);
            }
            std::reverse(gumbel.queue.begin(), gumbel.queue.end());
        }
        const std::size_t edge = gumbel.queue.back();
        gumbel.queue.pop_back();
        ++gumbel.own_visits[edge];
        return edge;
    }

    /** Set up the root once every world's root has its priors. */
    void prepare_root(Search& search, std::optional<double> root_value) const {
        const Tree& first = search.worlds.front();
        const Node& root = first.nodes.front();
        const std::size_t count = root.num_edges;
        for (const Tree& tree : search.worlds) {
            const Node& other = tree.nodes.front();
            bool same = other.num_edges == count;
            for (std::size_t i = 0; same && i < count; ++i) {
                same = tree.edges[other.first_edge + i].action == first.edges[root.first_edge + i].action;
            }
            if (!same) {
                throw std::logic_error("determinized root worlds disagree on the legal actions");
            }
        }
        if (count == 0) {
            search.done = true;
            return;
        }
        search.clean_priors.clear();
        // The priors a PUCT root selects by: the network's at the root
        // temperature, then the Dirichlet noise mixed in. The edges here are
        // the network's (a re-rooted root's too: the root before it had the
        // changed ones), so neither carries over from an earlier search.
        const bool noisy = search.root == RootSelection::puct && search.dirichlet_alpha > 0.0 &&
            config.dirichlet_fraction > 0.0;
        const bool tempered = search.root == RootSelection::puct && search.root_policy_temperature != 1.0;
        if (noisy || tempered) {
            std::vector<double> noise(noisy ? count : 0);
            for (double& value : noise) {
                value = random::gamma(search.rng, search.dirichlet_alpha);
            }
            double total = std::accumulate(noise.begin(), noise.end(), 0.0);
            if (noisy && total <= kTiny) {
                std::fill(noise.begin(), noise.end(), 1.0);
                total = static_cast<double>(count);
            }
            std::vector<double> priors(count);
            for (Tree& tree : search.worlds) {
                const Node& world_root = tree.nodes.front();
                std::vector<float>& clean = search.clean_priors.emplace_back(count);
                for (std::size_t i = 0; i < count; ++i) {
                    clean[i] = tree.edges[world_root.first_edge + i].prior;
                    priors[i] = clean[i];
                }
                // Powers of the priors relative to the largest: a low
                // temperature sharpens them without underflowing to nothing.
                const double top = *std::max_element(priors.begin(), priors.end());
                if (tempered && top > 0.0) {
                    double sum = 0.0;
                    for (double& prior : priors) {
                        prior = std::pow(prior / top, 1.0 / search.root_policy_temperature);
                        sum += prior;
                    }
                    for (double& prior : priors) {
                        prior /= sum;
                    }
                }
                for (std::size_t i = 0; i < count; ++i) {
                    tree.edges[world_root.first_edge + i].prior = static_cast<float>(
                        noisy
                            ? (1.0 - config.dirichlet_fraction) * priors[i] +
                                  config.dirichlet_fraction * noise[i] / total
                            : priors[i]);
                }
            }
        }
        if (search.root != RootSelection::gumbel) {
            search.gumbel.reset();
            return;
        }
        GumbelRoot gumbel;
        gumbel.logits.assign(count, 0.0);
        // The worlds' log-priors, averaged: evenly over sampled worlds, by
        // their probabilities over likely ones.
        for (std::size_t w = 0; w < search.worlds.size(); ++w) {
            const Tree& tree = search.worlds[w];
            const Node& world_root = tree.nodes.front();
            for (std::size_t i = 0; i < count; ++i) {
                const double prior = tree.edges[world_root.first_edge + i].prior;
                const double log_prior = std::max(prior > 0.0 ? std::log(prior) : kMinLogPrior, kMinLogPrior);
                gumbel.logits[i] += search.weights.empty()
                    ? log_prior / static_cast<double>(search.worlds.size())
                    : log_prior * search.weights[w];
            }
        }
        for (std::size_t i = 0; i < count; ++i) {
            gumbel.noise.push_back(config.gumbel_scale * random::gumbel(search.rng));
        }
        gumbel.own_visits.assign(count, 0);
        gumbel.dealt.assign(search.weights.empty() ? 0 : count * search.worlds.size(), 0);
        if (root_value.has_value()) {
            gumbel.root_value = *root_value;
        } else if (!search.weights.empty()) {
            // A re-rooted root: each likely world's own mean, by the weights.
            double weight = 0.0;
            double value = 0.0;
            for (std::size_t w = 0; w < search.worlds.size(); ++w) {
                const Node& world_root = search.worlds[w].nodes.front();
                if (world_root.visits > 0) {
                    weight += search.weights[w];
                    value += search.weights[w] * mean(world_root, search.root_player);
                }
            }
            gumbel.root_value = weight > 0 ? value / weight : 0.0;
        } else {
            double visits = 0.0;
            double value = 0.0;
            for (const Tree& tree : search.worlds) {
                visits += tree.nodes.front().visits;
                value += tree.nodes.front().value_sum[static_cast<std::size_t>(search.root_player)];
            }
            gumbel.root_value = visits > 0 ? value / visits : 0.0;
        }
        const int considered = std::min(config.gumbel_considered, static_cast<int>(count));
        gumbel.phases = halving_phases(considered, search.budget);
        std::vector<std::size_t> order(count);
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return gumbel.noise[a] + gumbel.logits[a] > gumbel.noise[b] + gumbel.logits[b];
        });
        order.resize(static_cast<std::size_t>(considered));
        gumbel.survivors = std::move(order);
        search.gumbel = std::move(gumbel);
    }

    // ---------------------------------------------------------- collect/apply

    int wanted(const Search& search) const {
        if (search.done) {
            return 0;
        }
        if (!search.roots_ready) {
            int roots = 0;
            for (const Tree& tree : search.worlds) {
                const Node& root = tree.nodes.front();
                roots += !root.expanded && !root.pending;
            }
            return roots;
        }
        return std::max(0, std::min(search.max_pending - search.pending, search.budget - search.started));
    }

    void finish_if_done(Search& search) const {
        if (search.roots_ready && search.pending == 0 && search.started >= search.budget) {
            search.done = true;
        }
    }

    /** Issue up to `quota` leaves of one search, backing up terminal ones. */
    void gather(Search& search, int quota) const {
        thread_local std::vector<std::uint32_t> path;
        int issued = 0;
        if (!search.roots_ready) {
            for (std::uint32_t w = 0; w < search.worlds.size() && issued < quota; ++w) {
                Node& root = search.worlds[w].nodes.front();
                if (!root.expanded && !root.pending) {
                    root.pending = true;
                    search.issued.push_back({w, 0, true, kNone, {0}});
                    ++search.pending;
                    ++issued;
                }
            }
            return;
        }
        const bool likely = !search.weights.empty();
        // Descents that ran into a leaf awaiting evaluation
        // (SearchConfig::collision_retries): each leaves a visit on every node
        // it passed, which turns the next descents elsewhere, until this
        // round's leaves are all issued. Then the visits are taken back,
        // whichever way the round ends: a collision is no simulation.
        thread_local std::vector<std::pair<std::uint32_t, std::uint32_t>> collided;
        collided.clear();
        struct TakeBack {
            const Impl& impl;
            Search& search;
            ~TakeBack() {
                for (const auto& [world, n] : collided) {
                    Tree& tree = search.worlds[world];
                    --tree.nodes[n].visits;
                    impl.fly(tree, std::span<const std::uint32_t>(&n, 1), false);
                }
                collided.clear();
            }
        } take_back{*this, search};
        int collisions = 0;
        while (issued < quota && search.started < search.budget) {
            std::optional<std::size_t> root_edge;
            if (search.gumbel.has_value()) {
                root_edge = next_root_edge(search);
                if (!root_edge.has_value()) {
                    break;
                }
            }
            // Sampled worlds take turns. Likely worlds take their share: of
            // all simulations, or at a Gumbel root of each root edge's own,
            // so every action is searched in the same worlds as the others.
            const std::span<std::uint32_t> dealt = !likely ? std::span<std::uint32_t>{}
                : root_edge.has_value()
                    ? std::span<std::uint32_t>(search.gumbel->dealt)
                          .subspan(*root_edge * search.worlds.size(), search.worlds.size())
                    : std::span<std::uint32_t>(search.dealt);
            const std::uint32_t world = likely
                ? next_world(search.weights, dealt)
                : search.schedule[static_cast<std::size_t>(search.started) % search.schedule.size()];
            Tree& tree = search.worlds[world];
            const auto unpop = [&] {
                if (root_edge.has_value()) {
                    search.gumbel->queue.push_back(*root_edge);
                    --search.gumbel->own_visits[*root_edge];
                }
            };
            Descent descent;
            try {
                descent = descend(search, tree, root_edge, path);
            } catch (...) {
                unpop();
                throw;
            }
            if (descent.stop == Stop::collision) {
                unpop();
                ++search.collisions;
                if (collisions++ >= config.collision_retries) {
                    break;
                }
                for (const std::uint32_t n : path) {
                    ++tree.nodes[n].visits;
                    collided.emplace_back(world, n);
                }
                fly(tree, path, true);
                continue;
            }
            collisions = 0;
            ++search.started;
            if (likely) {
                ++dealt[world];
            }
            Node& node = tree.nodes[descent.node];
            if (descent.stop == Stop::leaf) {
                node.pending = true;
                for (const std::uint32_t n : path) {
                    ++tree.nodes[n].visits;
                }
                fly(tree, path, true);
                search.issued.push_back(
                    {world, descent.node, false,
                     root_edge.has_value() ? static_cast<std::uint32_t>(*root_edge) : kNone, path});
                ++search.pending;
                ++issued;
                continue;
            }
            Values values{};
            if (descent.stop == Stop::terminal) {
                values = terminal_values(node);
            } else {
                for (int seat = 0; seat < search.players; ++seat) {
                    values[static_cast<std::size_t>(seat)] =
                        valued(tree, descent.node) > 0 ? mean(tree, descent.node, seat) : 1.0 / search.players;
                }
            }
            backup(tree, path, values, true);
            ++search.completed;
            record_depth(search, tree, path);
        }
        finish_if_done(search);
    }

    /** Undo the issue of a leaf that will not be evaluated. */
    void withdraw(Search& search, const Leaf& leaf) const {
        Tree& tree = search.worlds[leaf.world];
        tree.nodes[leaf.node].pending = false;
        --search.pending;
        if (leaf.root) {
            return;
        }
        for (const std::uint32_t n : leaf.path) {
            --tree.nodes[n].visits;
        }
        fly(tree, leaf.path, false);
        --search.started;
        if (leaf.root_edge != kNone && search.gumbel.has_value()) {
            search.gumbel->queue.push_back(leaf.root_edge);
            --search.gumbel->own_visits[leaf.root_edge];
            if (!search.weights.empty()) {
                --search.gumbel->dealt[leaf.root_edge * search.worlds.size() + leaf.world];
            }
        } else if (!search.weights.empty()) {
            --search.dealt[leaf.world];
        }
        search.done = false;
    }

    void evaluate(Search& search, const Leaf& leaf, std::span<const float> logits,
                  std::span<const float> values) const {
        Tree& tree = search.worlds[leaf.world];
        Node& node = tree.nodes[leaf.node];
        Values absolute{};
        for (int slot = 0; slot < search.players; ++slot) {
            const float value = values[static_cast<std::size_t>(slot)];
            if (!std::isfinite(value)) {
                throw std::invalid_argument("leaf values must be finite");
            }
            absolute[static_cast<std::size_t>((node.to_play + slot) % search.players)] =
                std::clamp(static_cast<double>(value), 0.0, 1.0);
        }
        expand(tree, leaf.node, logits, leaf.node == 0 ? &search.root_mask : nullptr);
        if (config.release_games && leaf.node != 0) {
            tree.nodes[leaf.node].game.reset();
        }
        ++search.evaluations;
        --search.pending;
        if (leaf.node == 0) {
            backup(tree, leaf.path, absolute, true);
            // The root's value is the worlds' mean: even over sampled
            // worlds, by their probabilities (which sum to 1) over likely ones.
            const bool likely = !search.weights.empty();
            search.root_net_value += absolute[static_cast<std::size_t>(search.root_player)] *
                                     (likely ? search.weights[leaf.world] : 1.0);
            if (++search.roots_evaluated == static_cast<int>(search.worlds.size())) {
                search.roots_ready = true;
                prepare_root(
                    search, likely ? search.root_net_value : search.root_net_value / search.roots_evaluated);
            }
        } else {
            backup(tree, leaf.path, absolute, false);
            fly(tree, leaf.path, false);
            ++search.completed;
            record_depth(search, tree, leaf.path);
        }
        finish_if_done(search);
    }

    /**
     * Issue the next round's leaves into `batch`, at most `capacity` of
     * them; false when every search is done (or there is no room).
     */
    bool issue(std::size_t capacity) {
        while (true) {
            std::vector<Search*> active;
            for (auto& [id, search] : searches) {
                if (!search->done) {
                    active.push_back(search.get());
                }
            }
            if (active.empty() || capacity == 0) {
                return false;
            }
            // Rotate who goes first so a small batch does not starve anyone.
            std::rotate(
                active.begin(),
                active.begin() + static_cast<std::ptrdiff_t>(rotation++ % active.size()),
                active.end());
            std::vector<int> quotas(active.size());
            std::size_t remaining = capacity;
            std::int64_t progress = 0;
            for (std::size_t i = 0; i < active.size(); ++i) {
                quotas[i] = std::min(wanted(*active[i]), static_cast<int>(remaining));
                remaining -= static_cast<std::size_t>(quotas[i]);
                progress -= active[i]->started;
            }
            std::vector<std::size_t> lanes(active.size());
            for (std::size_t i = 0; i < active.size(); ++i) {
                lanes[i] = active[i]->lane;
            }
            try {
                workers->run(
                    active.size(),
                    [&](std::size_t i) {
                        if (quotas[i] > 0) {
                            gather(*active[i], quotas[i]);
                        }
                    },
                    &lanes);
            } catch (...) {
                // Searches stay usable: issued leaves go back as if never chosen.
                for (Search* search : active) {
                    for (auto leaf = search->issued.rbegin(); leaf != search->issued.rend(); ++leaf) {
                        withdraw(*search, *leaf);
                    }
                    search->issued.clear();
                }
                throw;
            }
            for (Search* search : active) {
                for (Leaf& leaf : search->issued) {
                    batch.push_back({search, std::move(leaf)});
                }
                search->issued.clear();
            }
            if (!batch.empty()) {
                return true;
            }
            for (const Search* search : active) {
                progress += search->started;
            }
            if (progress == 0) {
                throw std::logic_error("no search can make progress");
            }
            // Every issued simulation ended in a terminal position: go again.
        }
    }

    /**
     * With a cache: encode the round's leaves, look their rows up, and write
     * the rows the network still has to evaluate (in the leaves' order) to
     * `observations` and their searches to `ids`. A leaf whose row the
     * cache holds keeps a copy of the outputs until apply, so the entry may
     * be replaced meanwhile; one whose row an earlier leaf of the round has
     * takes that row's. A root always gets a row of its own: callers read
     * the roots' outputs off the rows they collected.
     */
    void plan(std::span<float> observations, std::span<std::int64_t> ids) {
        const std::size_t leaves = batch.size();
        const std::size_t width = encoder->size();
        const std::size_t actions = codec->size();
        const std::size_t stride = actions + static_cast<std::size_t>(config.max_players);
        round.generation = cache->generation();
        round.stamp = cache->stamps(leaves);
        round.keys.resize(leaves);
        round.source.assign(leaves, 0);
        round.rows.clear();
        round.held = 0;
        round.repeats = 0;
        if (round.encoded.size() < leaves * width) {
            round.encoded.resize(leaves * width);
            round.outputs.resize(leaves * stride);
        }
        workers->run(leaves, [&](std::size_t leaf) {
            const Row& entry = batch[leaf];
            const Game& game = *entry.search->worlds[entry.leaf.world].nodes[entry.leaf.node].game;
            const std::span<float> row = std::span<float>(round.encoded).subspan(leaf * width, width);
            encoder->encode(game, game.current_player_index(), row);
            round.keys[leaf] = EvalCache::key(row);
            const std::span<float> outputs = std::span<float>(round.outputs).subspan(leaf * stride, stride);
            if (!entry.leaf.root &&
                cache->find(
                    round.keys[leaf], round.generation, outputs.first(actions), outputs.subspan(actions),
                    round.stamp + leaf)) {
                round.source[leaf] = kNone;
            }
        });
        round.index.assign(std::bit_ceil(2 * leaves), kNone);
        const std::size_t mask = round.index.size() - 1;
        for (std::uint32_t leaf = 0; leaf < leaves; ++leaf) {
            if (round.source[leaf] == kNone) {
                ++round.held;
                continue;
            }
            if (!batch[leaf].leaf.root) {
                std::size_t at = round.keys[leaf].lo & mask;
                while (round.index[at] != kNone && round.keys[round.index[at]] != round.keys[leaf]) {
                    at = (at + 1) & mask;
                }
                if (round.index[at] != kNone) {
                    round.source[leaf] = round.source[round.index[at]];
                    ++round.repeats;
                    continue;
                }
                round.index[at] = leaf;
            }
            round.source[leaf] = static_cast<std::uint32_t>(round.rows.size());
            round.rows.push_back(leaf);
        }
        workers->run(round.rows.size(), [&](std::size_t row) {
            const std::size_t leaf = round.rows[row];
            std::memcpy(
                observations.data() + row * width, round.encoded.data() + leaf * width, width * sizeof(float));
            ids[row] = batch[leaf].search->id;
        });
    }

    /** Rows of the last collect the caller owes outputs for. */
    std::size_t pending_rows() const noexcept {
        return batch.empty() || cache == nullptr ? batch.size() : round.rows.size();
    }

    std::size_t collect(std::span<float> observations, std::span<std::int64_t> ids) {
        if (!batch.empty()) {
            throw std::logic_error("apply (or cancel) the last collect before collecting again");
        }
        const std::size_t capacity = ids.size();
        const std::size_t width = encoder->size();
        if (observations.size() < capacity * width) {
            throw std::invalid_argument("observation buffer is smaller than ids.size() rows");
        }
        free_removed();
        while (issue(capacity)) {
            try {
                if (cache == nullptr) {
                    workers->run(batch.size(), [&](std::size_t row) {
                        const Row& entry = batch[row];
                        const Game& game = *entry.search->worlds[entry.leaf.world].nodes[entry.leaf.node].game;
                        encoder->encode(
                            game, game.current_player_index(), observations.subspan(row * width, width));
                        ids[row] = entry.search->id;
                    });
                    return batch.size();
                }
                plan(observations, ids);
                if (!round.rows.empty()) {
                    return round.rows.size();
                }
                // Every leaf of the round has its outputs already, so the
                // round is applied here, as the caller would with the
                // network's, and the next one issued: 0 rows still means done.
                apply({}, {});
            } catch (...) {
                cancel();
                throw;
            }
        }
        return 0;
    }

    /** Withdraw every pending row, latest first (restoring Gumbel's queue order). */
    void cancel() {
        for (auto row = batch.rbegin(); row != batch.rend(); ++row) {
            withdraw(*row->search, row->leaf);
        }
        batch.clear();
    }

    void apply(std::span<const float> logits, std::span<const float> values) {
        const std::size_t leaves = batch.size();
        const std::size_t width = codec->size();
        const auto players = static_cast<std::size_t>(config.max_players);
        const bool planned = cache != nullptr && !batch.empty();
        const std::size_t rows = planned ? round.rows.size() : leaves;
        if (logits.size() != rows * width || values.size() != rows * players) {
            throw std::invalid_argument(
                "apply needs action_size() logits and max_players() values per collected row");
        }
        if (planned && round.held > 0 && cache->generation() != round.generation) {
            throw std::logic_error(
                "the evaluation cache was cleared while a round held outputs from it: cancel the round");
        }
        // A leaf's outputs: its row's, the row's it repeats, or the cache's.
        struct Outputs {
            std::span<const float> logits;
            std::span<const float> values;
        };
        const auto outputs_of = [&](std::size_t leaf) -> Outputs {
            const std::size_t row = planned ? round.source[leaf] : leaf;
            if (row == kNone) {
                const std::span<const float> held =
                    std::span<const float>(round.outputs).subspan(leaf * (width + players), width + players);
                return {held.first(width), held.subspan(width)};
            }
            return {logits.subspan(row * width, width), values.subspan(row * players, players)};
        };
        // Reject bad rows before anything changes, so the caller can retry.
        for (std::size_t leaf = 0; leaf < leaves; ++leaf) {
            const auto seats = static_cast<std::size_t>(batch[leaf].search->players);
            const std::span<const float> own = outputs_of(leaf).values;
            for (std::size_t slot = 0; slot < seats; ++slot) {
                if (!std::isfinite(own[slot])) {
                    if (planned && round.source[leaf] == kNone) {
                        throw std::invalid_argument("leaf values must be finite (a row from the cache)");
                    }
                    const std::size_t row = planned ? round.source[leaf] : leaf;
                    throw std::invalid_argument("leaf values must be finite (row " + std::to_string(row) + ")");
                }
            }
        }
        // Leaves of one search are contiguous; each search is one task.
        std::vector<std::pair<std::size_t, std::size_t>> ranges;
        for (std::size_t leaf = 0; leaf < leaves; ++leaf) {
            if (leaf == 0 || batch[leaf].search != batch[leaf - 1].search) {
                ranges.emplace_back(leaf, leaf);
            }
            ranges.back().second = leaf + 1;
        }
        std::vector<Row> rows_in_flight;
        rows_in_flight.swap(batch);
        std::vector<std::size_t> lanes(ranges.size());
        for (std::size_t task = 0; task < ranges.size(); ++task) {
            lanes[task] = rows_in_flight[ranges[task].first].search->lane;
        }
        std::vector<std::uint8_t> applied(leaves, 0);
        const std::uint64_t stamp = planned ? cache->stamps(leaves) : 0;
        try {
            workers->run(
                ranges.size(),
                [&](std::size_t task) {
                    for (std::size_t leaf = ranges[task].first; leaf < ranges[task].second; ++leaf) {
                        const Row& entry = rows_in_flight[leaf];
                        const Outputs outputs = outputs_of(leaf);
                        evaluate(*entry.search, entry.leaf, outputs.logits, outputs.values);
                        applied[leaf] = 1;
                        // The network's outputs for a row go to the cache once, from the leaf it was written for.
                        if (planned && round.source[leaf] != kNone && round.rows[round.source[leaf]] == leaf) {
                            cache->store(
                                round.keys[leaf], round.generation, outputs.logits, outputs.values, stamp + leaf);
                        }
                    }
                },
                &lanes);
        } catch (...) {
            // Leaves that were not applied go back to their searches unevaluated.
            for (std::size_t leaf = leaves; leaf-- > 0;) {
                if (applied[leaf] == 0) {
                    withdraw(*rows_in_flight[leaf].search, rows_in_flight[leaf].leaf);
                }
            }
            throw;
        }
        if (planned) {
            cache->count(leaves, round.held, round.repeats);
        }
    }

    // ------------------------------------------------------------ re-rooting

    /**
     * The subtree under `root` as a tree of its own. A node several parents
     * share (transpositions) keeps the one the breadth-first walk found it
     * by, which survives, so game_of can rebuild along parents; every path
     * to a node has the same length, so its depth is the same whichever.
     * The action and outcome come from the discovering edge, a decision
     * edge's single drawn outcome included (TreeEdge::outcome).
     *
     * The new root's children come from the old graph's depth two, where
     * links are made, but a root counts each edge's child as that edge's
     * visits (visits, policy_target, select, root_statistics), so they are
     * made private, as at a fresh root, where place() never links: a root
     * edge onto a child an earlier root edge already has builds its own
     * when next selected, and a child with foreign visits (Node::foreign:
     * simulations through other parents, cut away now or by an earlier
     * advance) keeps its subtree but restarts its own visits and values,
     * and passes the mark on to its children, whose visits its own no
     * longer count. Each root child then counts only what passed the root.
     */
    Tree extract(Tree& tree, std::uint32_t root) const {
        struct Reached {
            std::uint32_t old;
            std::uint32_t parent;
            std::uint32_t action;
            std::uint32_t outcome;
        };
        std::vector<std::uint32_t> remap(tree.nodes.size(), kNone);
        std::vector<Reached> order{{root, kNone, tree.nodes[root].action, tree.nodes[root].outcome}};
        remap[root] = 0;
        for (std::size_t i = 0; i < order.size(); ++i) {
            const Node& node = tree.nodes[order[i].old];
            const bool chance = node.kind == NodeKind::chance;
            for (std::uint32_t e = node.first_edge; e < node.first_edge + node.num_edges; ++e) {
                const std::uint32_t child = tree.edges[e].child;
                if (child != kNone && remap[child] == kNone) {
                    remap[child] = static_cast<std::uint32_t>(order.size());
                    order.push_back(
                        {child, static_cast<std::uint32_t>(i), chance ? node.action : tree.edges[e].action,
                         chance ? tree.edges[e].action : tree.edges[e].outcome});
                }
            }
        }
        Tree result;
        result.coalesced = tree.coalesced;
        result.rebuilt = tree.rebuilt;
        result.transpositions = tree.transpositions;
        result.players = tree.players;
        result.nodes.reserve(order.size());
        const std::uint16_t base = tree.nodes[root].depth;
        for (const Reached& reached : order) {
            Node node = std::move(tree.nodes[reached.old]);
            const std::uint32_t first = node.first_edge;
            node.parent = reached.parent;
            node.action = reached.action;
            node.outcome = reached.outcome;
            node.depth = static_cast<std::uint16_t>(node.depth - base);
            node.first_edge = static_cast<std::uint32_t>(result.edges.size());
            for (std::uint32_t e = first; e < first + node.num_edges; ++e) {
                TreeEdge edge = tree.edges[e];
                edge.child = edge.child == kNone ? kNone : remap[edge.child];
                result.edges.push_back(edge);
            }
            if (config.transpositions && node.kind != NodeKind::chance && node.depth >= 2) {
                result.table.emplace(node.fingerprint, static_cast<std::uint32_t>(result.nodes.size()));
            }
            result.nodes.push_back(std::move(node));
        }
        std::vector<std::uint32_t> restarted;
        const Node& top = result.nodes.front();
        for (std::uint32_t e = top.first_edge; e < top.first_edge + top.num_edges; ++e) {
            TreeEdge& edge = result.edges[e];
            if (edge.child == kNone || !result.nodes[edge.child].foreign) {
                continue;
            }
            if (std::find(restarted.begin(), restarted.end(), edge.child) != restarted.end()) {
                edge.child = kNone;
                edge.outcome = kNone;
                continue;
            }
            restarted.push_back(edge.child);
        }
        for (const std::uint32_t index : restarted) {
            Node& child = result.nodes[index];
            child.visits = 0;
            child.value_sum = {};
            // Private from here on: place() never links at depth one.
            child.foreign = false;
            for (std::uint32_t e = child.first_edge; e < child.first_edge + child.num_edges; ++e) {
                if (result.edges[e].child != kNone) {
                    result.nodes[result.edges[e].child].foreign = true;
                }
            }
        }
        return result;
    }

    /**
     * Re-root at a root action's child. Without `options` the search starts
     * its full budget again (advance); with them they become its settings
     * and the new root's visits count towards the budget (reroot).
     */
    bool advance(Search& search, std::size_t action, const SearchOptions* options = nullptr) {
        if (options != nullptr) {
            // The root it re-roots to: the search before may have had either.
            if (options->root.value_or(config.root) != RootSelection::puct) {
                throw std::invalid_argument(
                    "reroot counts the root's visits towards a PUCT search's budget; Sequential "
                    "Halving plans its visits from an empty root (use advance)");
            }
            check(*options);
        }
        if (search.pending > 0) {
            throw std::logic_error("cannot advance a search with leaves awaiting apply");
        }
        if (search.worlds.empty() || !search.roots_ready) {
            return false;
        }
        if (search.determinized) {
            // A monopoly reveals how many cards each seat held: worlds dealt
            // without that knowledge contradict the real game.
            const Game& root = game_of(search.worlds.front(), 0);
            if (codec->decode(root, action).type == ActionType::play_monopoly) {
                return false;
            }
        }
        std::vector<std::uint32_t> children;
        for (const Tree& tree : search.worlds) {
            const Node& root = tree.nodes.front();
            std::uint32_t child = kNone;
            for (std::uint32_t e = root.first_edge; e < root.first_edge + root.num_edges; ++e) {
                if (tree.edges[e].action == action) {
                    child = tree.edges[e].child;
                }
            }
            if (child == kNone) {
                return false;
            }
            const Node& next = tree.nodes[child];
            if (next.kind != NodeKind::decision || !next.expanded || next.visits == 0) {
                return false;
            }
            // In a determinized world a drawn outcome (even the only possible
            // one, such as a steal from a one-card hand) follows the world's
            // hidden cards, not the real ones.
            if (search.determinized && (next.to_play != search.root_player || next.outcome != kNone)) {
                return false;
            }
            children.push_back(child);
        }
        if (search.determinized) {
            const Tree& first = search.worlds.front();
            const Game& reference = game_of(search.worlds.front(), children.front());
            // (Robber options read public points, also under the friendly
            // robber, so the worlds agree on them like on any option.)
            const Node& expected = first.nodes[children.front()];
            for (std::size_t w = 1; w < search.worlds.size(); ++w) {
                Tree& tree = search.worlds[w];
                if (!same_public_state(reference, game_of(tree, children[w]), search.root_player)) {
                    return false;
                }
                const Node& next = tree.nodes[children[w]];
                if (next.num_edges != expected.num_edges) {
                    return false;
                }
                for (std::uint32_t i = 0; i < next.num_edges; ++i) {
                    if (tree.edges[next.first_edge + i].action != first.edges[expected.first_edge + i].action) {
                        return false;
                    }
                }
            }
        }
        // What is cut away: the old trees, and in them every node extract leaves.
        std::vector<Tree> cut;
        cut.reserve(search.worlds.size());
        std::size_t cut_nodes = 0;
        for (std::size_t w = 0; w < search.worlds.size(); ++w) {
            (void)game_of(search.worlds[w], children[w]);
            Tree kept = extract(search.worlds[w], children[w]);
            cut_nodes += search.worlds[w].nodes.size() - kept.nodes.size();
            cut.push_back(std::exchange(search.worlds[w], std::move(kept)));
        }
        search.root_player = search.worlds.front().nodes.front().to_play;
        search.root_mask.clear();
        search.started = 0;
        search.completed = 0;
        search.done = false;
        search.budget = search.cap;
        // Likely worlds share a fresh budget from its first simulation on.
        std::fill(search.dealt.begin(), search.dealt.end(), 0U);
        if (options != nullptr) {
            configure(search, *options);
            std::uint64_t carried = 0;
            for (std::size_t w = 0; w < search.worlds.size(); ++w) {
                const Tree& tree = search.worlds[w];
                const Node& root = tree.nodes.front();
                std::uint64_t own = 0;
                for (std::uint32_t e = root.first_edge; e < root.first_edge + root.num_edges; ++e) {
                    own += edge_visits(tree, tree.edges[e]);
                }
                carried += own;
                if (!search.dealt.empty()) {
                    // Under a cap the carried visits count: the worlds
                    // behind their share are topped up first.
                    search.dealt[w] = static_cast<std::uint32_t>(own);
                }
            }
            search.budget = static_cast<int>(
                static_cast<std::uint64_t>(search.cap) - std::min<std::uint64_t>(carried, search.cap));
        }
        search.simulations = 0;
        search.evaluations = 0;
        search.depth_sum = 0;
        search.max_depth = 0;
        search.roll_depth = {};
        search.ply_depth = {};
        search.choice_depth = {};
        search.roll_depth_sum = 0;
        search.ply_depth_sum = 0;
        search.choice_depth_sum = 0;
        search.collisions = 0;
        prepare_root(search, std::nullopt);
        if (options != nullptr) {
            // A root that already has its visits runs no simulation.
            finish_if_done(search);
        }
        // Last, with the search whole: the pool's threads free what was cut
        // away (free_removed), or it dies here.
        discard(cut, cut_nodes, search.lane, search.worlds.front().nodes.front().game->board().shared_map());
        return true;
    }

    // ---------------------------------------------------------------- results

    std::vector<std::uint32_t> visits(const Search& search) const {
        std::vector<std::uint32_t> result(codec->size(), 0);
        for (const Tree& tree : search.worlds) {
            const Node& root = tree.nodes.front();
            for (std::uint32_t e = root.first_edge; e < root.first_edge + root.num_edges; ++e) {
                result[tree.edges[e].action] += edge_visits(tree, tree.edges[e]);
            }
        }
        return result;
    }

    std::vector<double> q(const Search& search) const {
        std::vector<double> result(codec->size(), std::numeric_limits<double>::quiet_NaN());
        if (search.worlds.empty() || !search.roots_ready) {
            return result;
        }
        std::vector<double> counts;
        std::vector<double> values;
        root_statistics(search, counts, values);
        const Tree& first = search.worlds.front();
        for (std::size_t i = 0; i < counts.size(); ++i) {
            if (counts[i] > 0) {
                result[first.edges[first.nodes.front().first_edge + i].action] = values[i];
            }
        }
        return result;
    }

    std::vector<float> policy_target(const Search& search) const {
        std::vector<float> result(codec->size(), 0.0F);
        if (search.worlds.empty() || !search.roots_ready) {
            return result;
        }
        const Tree& first = search.worlds.front();
        const Node& root = first.nodes.front();
        if (search.gumbel.has_value()) {
            const auto sigma = gumbel_sigma(search);
            std::vector<double> scores(sigma.size());
            for (std::size_t i = 0; i < scores.size(); ++i) {
                scores[i] = search.gumbel->logits[i] + sigma[i];
            }
            const auto policy = softmax(scores);
            for (std::size_t i = 0; i < policy.size(); ++i) {
                result[first.edges[root.first_edge + i].action] = static_cast<float>(policy[i]);
            }
            return result;
        }
        const auto counts = visits(search);
        const double total = std::accumulate(counts.begin(), counts.end(), 0.0);
        if (total > 0) {
            for (std::size_t i = 0; i < counts.size(); ++i) {
                result[i] = static_cast<float>(counts[i] / total);
            }
        }
        return result;
    }

    std::vector<float> value(const Search& search) const {
        std::vector<float> result(static_cast<std::size_t>(config.max_players), 0.0F);
        double visits = 0.0;
        Values sums{};
        for (const Tree& tree : search.worlds) {
            const Node& root = tree.nodes.front();
            visits += root.visits;
            for (std::size_t seat = 0; seat < kMaxSeats; ++seat) {
                sums[seat] += root.value_sum[seat];
            }
        }
        if (visits > 0) {
            for (int slot = 0; slot < search.players; ++slot) {
                result[static_cast<std::size_t>(slot)] = static_cast<float>(
                    sums[static_cast<std::size_t>((search.root_player + slot) % search.players)] / visits);
            }
        }
        return result;
    }

    /** Each world's root priors: the network's, or (`searched`) the ones the root selects by. */
    std::vector<float> root_priors(const Search& search, bool searched = false) const {
        const std::size_t actions = codec->size();
        std::vector<float> result(search.worlds.size() * actions, 0.0F);
        if (!search.roots_ready) {
            return result;
        }
        for (std::size_t w = 0; w < search.worlds.size(); ++w) {
            const Tree& tree = search.worlds[w];
            const Node& root = tree.nodes.front();
            for (std::uint32_t i = 0; i < root.num_edges; ++i) {
                const TreeEdge& edge = tree.edges[root.first_edge + i];
                result[w * actions + edge.action] =
                    searched || search.clean_priors.empty() ? edge.prior : search.clean_priors[w][i];
            }
        }
        return result;
    }

    std::size_t select(Search& search, double temperature) const {
        if (!(temperature >= 0.0) || !std::isfinite(temperature)) {
            throw std::invalid_argument("temperature must be finite and non-negative");
        }
        if (search.worlds.empty() || !search.roots_ready) {
            throw std::logic_error("the search has no root actions to select from");
        }
        const Tree& first = search.worlds.front();
        const Node& root = first.nodes.front();
        if (root.num_edges == 0) {
            throw std::logic_error("the search has no root actions to select from");
        }
        const auto action_of = [&](std::size_t i) {
            return static_cast<std::size_t>(first.edges[root.first_edge + i].action);
        };
        if (temperature == 0.0) {
            if (search.gumbel.has_value()) {
                // The Sequential Halving winner: the best score among the
                // final survivors (with an uneven last phase they need not
                // have equal visits, so visits do not decide).
                const GumbelRoot& gumbel = *search.gumbel;
                const auto sigma = gumbel_sigma(search);
                std::size_t best = gumbel.survivors.front();
                double best_score = -std::numeric_limits<double>::infinity();
                for (const std::size_t i : gumbel.survivors) {
                    const double score = gumbel.noise[i] + gumbel.logits[i] + sigma[i];
                    if (score > best_score) {
                        best_score = score;
                        best = i;
                    }
                }
                return action_of(best);
            }
            const auto counts = visits(search);
            std::size_t best = 0;
            double best_key = -1.0;
            for (std::size_t i = 0; i < root.num_edges; ++i) {
                // Most visits; the prior breaks ties (e.g. before any simulation).
                const double key = counts[action_of(i)] + first.edges[root.first_edge + i].prior * 1e-3;
                if (key > best_key) {
                    best_key = key;
                    best = i;
                }
            }
            return action_of(best);
        }
        const auto policy = policy_target(search);
        std::vector<double> weights(root.num_edges);
        double top = 0.0;
        for (std::size_t i = 0; i < weights.size(); ++i) {
            top = std::max(top, static_cast<double>(policy[action_of(i)]));
        }
        for (std::size_t i = 0; i < weights.size(); ++i) {
            const double p = policy[action_of(i)];
            weights[i] = top > 0.0 ? std::pow(p / top, 1.0 / temperature) : 1.0;
        }
        if (std::accumulate(weights.begin(), weights.end(), 0.0) <= 0.0) {
            std::fill(weights.begin(), weights.end(), 1.0);
        }
        return action_of(random::discrete(search.rng, weights));
    }

    SearchStats stats(const Search& search) const {
        SearchStats result;
        result.simulations = search.simulations;
        result.evaluations = search.evaluations;
        result.worlds = static_cast<std::uint32_t>(search.worlds.size());
        result.lane = static_cast<std::uint32_t>(search.lane);
        result.max_depth = search.max_depth;
        result.roll_depth = search.roll_depth;
        result.ply_depth = search.ply_depth;
        result.choice_depth = search.choice_depth;
        result.roll_depth_sum = search.roll_depth_sum;
        result.ply_depth_sum = search.ply_depth_sum;
        result.choice_depth_sum = search.choice_depth_sum;
        result.collisions = search.collisions;
        result.mean_depth = search.simulations == 0
            ? 0.0
            : static_cast<double>(search.depth_sum) / static_cast<double>(search.simulations);
        for (const Tree& tree : search.worlds) {
            result.nodes += tree.nodes.size();
            result.edges += tree.edges.size();
            result.coalesced_outcomes += tree.coalesced;
            result.rebuilt_games += tree.rebuilt;
            result.transpositions += tree.transpositions;
            for (const Node& node : tree.nodes) {
                result.chance_nodes += node.kind == NodeKind::chance;
                result.games += node.game != nullptr;
            }
            result.tree_bytes += tree.nodes.capacity() * sizeof(Node) + tree.edges.capacity() * sizeof(TreeEdge) +
                tree.inflight.capacity() * sizeof(std::uint32_t);
            result.in_flight += std::accumulate(tree.inflight.begin(), tree.inflight.end(), std::uint64_t{0});
            if (!tree.table.empty()) {
                // Hash nodes (key, index, chain link) and the bucket array.
                result.tree_bytes +=
                    tree.table.size() * (sizeof(std::pair<const std::uint64_t, std::uint32_t>) + sizeof(void*)) +
                    tree.table.bucket_count() * sizeof(void*);
            }
        }
        result.tree_bytes += result.games * sizeof(Game);
        return result;
    }
};

SearchPool::SearchPool(
    std::shared_ptr<const ActionCodec> codec,
    std::shared_ptr<const ObservationEncoder> encoder,
    SearchConfig config)
    : impl_(std::make_unique<Impl>(std::move(codec), std::move(encoder), config)) {}

SearchPool::~SearchPool() = default;
SearchPool::SearchPool(SearchPool&&) noexcept = default;
SearchPool& SearchPool::operator=(SearchPool&&) noexcept = default;

const SearchConfig& SearchPool::config() const noexcept { return impl_->config; }
std::size_t SearchPool::observation_size() const noexcept { return impl_->encoder->size(); }
std::size_t SearchPool::action_size() const noexcept { return impl_->codec->size(); }
int SearchPool::max_players() const noexcept { return impl_->config.max_players; }

std::int64_t SearchPool::add(
    const Game& game, std::uint64_t seed, const HandTracker* tracker, bool ignore_tracker,
    std::optional<TrackerMode> deal) {
    return add(game, seed, SearchOptions{}, tracker, ignore_tracker, deal);
}

std::int64_t SearchPool::add(
    const Game& game, std::uint64_t seed, const SearchOptions& options, const HandTracker* tracker,
    bool ignore_tracker, std::optional<TrackerMode> deal) {
    impl_->check(options);
    const int players = static_cast<int>(game.colors().size());
    if (players > impl_->config.max_players) {
        throw std::invalid_argument("the game has more seats than max_players");
    }
    if (impl_->config.determinizations == 0 && tracker != nullptr && !ignore_tracker) {
        throw std::invalid_argument(
            "determinizations=0 searches the game as given, hidden cards included, and "
            "ignores the tracker; set determinizations or pass ignore_tracker");
    }
    if (impl_->config.determinizations > 0 && tracker == nullptr) {
        throw std::invalid_argument("determinized search needs the root player's HandTracker");
    }
    auto search = std::make_unique<Search>();
    search->id = impl_->next_id;
    // The least loaded thread takes the new search (ids alone would leave
    // threads idle once some of their searches finish).
    std::vector<std::size_t> load(impl_->workers->threads());
    for (const auto& [id, other] : impl_->searches) {
        if (!other->done) {
            ++load[other->lane];
        }
    }
    search->lane = static_cast<std::size_t>(std::min_element(load.begin(), load.end()) - load.begin());
    search->rng.seed(seed);
    search->players = players;
    search->root_player = game.current_player_index();
    impl_->configure(*search, options);
    search->budget = search->cap;
    if (game.winning_color().has_value()) {
        search->done = true;
    } else {
        std::vector<Game> worlds;
        if (impl_->config.determinizations > 0) {
            if (tracker->observer() != search->root_player) {
                throw std::invalid_argument("the tracker must follow the player to move");
            }
            search->determinized = true;
            // The root player knows its own options. Under the engine's rules
            // they follow public state and its own cards (the friendly robber
            // reads public points), so every world offers them; should a rule
            // make them depend on hidden cards, prefer worlds that offer every
            // real option, and search only those.
            const auto mask_of = [&](const Game& world) {
                std::vector<std::uint8_t> mask(impl_->codec->size());
                impl_->codec->mask(world, mask);
                return mask;
            };
            search->root_mask = mask_of(game);
            const auto covers = [&](const std::vector<std::uint8_t>& mask) {
                for (std::size_t i = 0; i < mask.size(); ++i) {
                    if (search->root_mask[i] != 0 && mask[i] == 0) {
                        return false;
                    }
                }
                return true;
            };
            std::vector<std::uint8_t> common = search->root_mask;
            const bool likely = impl_->config.world_choice == WorldChoice::likely;
            if (likely) {
                // The most likely deals, each with its probability among
                // them; only the rest of a world (its deck's order, its
                // random stream) is drawn.
                std::vector<LikelyWorld> deals = likely_worlds(game, *tracker, deal);
                deals.resize(std::min(deals.size(), static_cast<std::size_t>(impl_->config.determinizations)));
                double kept = 0.0;
                for (const LikelyWorld& hidden : deals) {
                    kept += hidden.probability;
                }
                for (const LikelyWorld& hidden : deals) {
                    Game world = game;
                    world.redeal_hidden_cards(hidden.hands, search->rng());
                    const auto mask = mask_of(world);
                    for (std::size_t i = 0; i < common.size(); ++i) {
                        common[i] &= mask[i];
                    }
                    search->weights.push_back(hidden.probability / kept);
                    worlds.push_back(std::move(world));
                }
                search->dealt.assign(worlds.size(), 0);
            }
            for (int k = 0; !likely && k < impl_->config.determinizations; ++k) {
                Game world = sample_world(game, *tracker, search->rng, deal);
                auto mask = mask_of(world);
                for (int attempt = 1; attempt < kWorldAttempts && !covers(mask); ++attempt) {
                    world = sample_world(game, *tracker, search->rng, deal);
                    mask = mask_of(world);
                }
                for (std::size_t i = 0; i < common.size(); ++i) {
                    common[i] &= mask[i];
                }
                const auto same = std::find_if(worlds.begin(), worlds.end(), [&](const Game& other) {
                    return same_hidden_state(other, world);
                });
                if (same != worlds.end()) {
                    search->schedule.push_back(static_cast<std::uint32_t>(same - worlds.begin()));
                } else {
                    search->schedule.push_back(static_cast<std::uint32_t>(worlds.size()));
                    worlds.push_back(std::move(world));
                }
            }
            if (std::none_of(common.begin(), common.end(), [](std::uint8_t legal) { return legal != 0; })) {
                throw std::invalid_argument(
                    search->weights.empty() ? "no sampled world allows any of the real legal actions"
                                            : "no likely world allows any of the real legal actions");
            }
            search->root_mask = std::move(common);
        } else {
            worlds.push_back(game);
            search->schedule.push_back(0);
        }
        for (Game& world : worlds) {
            Tree tree;
            tree.players = players;
            const std::uint64_t fingerprint = impl_->fingerprint_of(world);
            impl_->add_node(tree, std::make_unique<Game>(std::move(world)), fingerprint, kNone, kNone, kNone);
            search->worlds.push_back(std::move(tree));
        }
    }
    impl_->searches.emplace(impl_->next_id, std::move(search));
    return impl_->next_id++;
}

std::size_t SearchPool::collect(std::span<float> observations, std::span<std::int64_t> ids) {
    return impl_->collect(observations, ids);
}

void SearchPool::apply(std::span<const float> logits, std::span<const float> values) {
    impl_->apply(logits, values);
}

void SearchPool::cancel() { impl_->cancel(); }

void SearchPool::set_cache(std::shared_ptr<EvalCache> cache) {
    if (!impl_->batch.empty()) {
        throw std::logic_error("apply (or cancel) the last collect before changing the cache");
    }
    if (cache != nullptr &&
        (cache->action_size() != action_size() || cache->max_players() != max_players())) {
        throw std::invalid_argument("the cache's outputs are not this pool's: action size or value width differs");
    }
    impl_->cache = std::move(cache);
}

std::shared_ptr<EvalCache> SearchPool::cache() const noexcept { return impl_->cache; }

std::size_t SearchPool::pending() const noexcept { return impl_->pending_rows(); }

const Game& SearchPool::pending_game(std::size_t row) const {
    const auto& entry = impl_->batch.at(impl_->cache == nullptr ? row : impl_->round.rows.at(row));
    return *entry.search->worlds[entry.leaf.world].nodes[entry.leaf.node].game;
}

bool SearchPool::contains(std::int64_t id) const { return impl_->searches.contains(id); }

std::vector<std::int64_t> SearchPool::ids() const {
    std::vector<std::int64_t> result;
    for (const auto& [id, search] : impl_->searches) {
        result.push_back(id);
    }
    return result;
}

std::size_t SearchPool::size() const noexcept { return impl_->searches.size(); }
bool SearchPool::done(std::int64_t id) const { return impl_->find(id).done; }

std::vector<std::uint32_t> SearchPool::visits(std::int64_t id) const {
    return impl_->visits(impl_->find(id));
}

std::vector<double> SearchPool::q(std::int64_t id) const { return impl_->q(impl_->find(id)); }

std::vector<float> SearchPool::policy_target(std::int64_t id) const {
    return impl_->policy_target(impl_->find(id));
}

std::vector<float> SearchPool::value(std::int64_t id) const {
    return impl_->value(impl_->find(id));
}

std::vector<float> SearchPool::root_priors(std::int64_t id) const {
    return impl_->root_priors(impl_->find(id));
}

std::vector<float> SearchPool::root_search_priors(std::int64_t id) const {
    return impl_->root_priors(impl_->find(id), true);
}

std::vector<double> SearchPool::world_weights(std::int64_t id) const {
    const Search& search = impl_->find(id);
    if (!search.weights.empty()) {
        return search.weights;
    }
    std::vector<double> weights(search.worlds.size(), 0.0);
    for (const std::uint32_t world : search.schedule) {
        weights[world] += 1.0 / static_cast<double>(search.schedule.size());
    }
    return weights;
}

std::vector<std::uint32_t> SearchPool::world_visits(std::int64_t id) const {
    const Search& search = impl_->find(id);
    const std::size_t actions = impl_->codec->size();
    std::vector<std::uint32_t> result(search.worlds.size() * actions, 0);
    for (std::size_t w = 0; w < search.worlds.size(); ++w) {
        const Tree& tree = search.worlds[w];
        const Node& root = tree.nodes.front();
        for (std::uint32_t e = root.first_edge; e < root.first_edge + root.num_edges; ++e) {
            result[w * actions + tree.edges[e].action] += Impl::edge_visits(tree, tree.edges[e]);
        }
    }
    return result;
}

std::size_t SearchPool::select(std::int64_t id, double temperature) {
    return impl_->select(impl_->find(id), temperature);
}

bool SearchPool::advance(std::int64_t id, std::size_t action_index) {
    return impl_->advance(impl_->find(id), action_index);
}

bool SearchPool::reroot(std::int64_t id, std::size_t action_index, const SearchOptions& options) {
    return impl_->advance(impl_->find(id), action_index, &options);
}

void SearchPool::remove(std::int64_t id) {
    Search& search = impl_->find(id);
    if (search.pending > 0) {
        throw std::logic_error("cannot remove a search with leaves awaiting apply (apply or cancel first)");
    }
    // The trees are what freeing a search costs: the pool's threads free
    // them later (free_removed) unless discard leaves them to die here.
    impl_->discard(search);
    impl_->searches.erase(id);
}

std::size_t SearchPool::unfreed_nodes() const noexcept { return impl_->removed_nodes; }

SearchStats SearchPool::stats(std::int64_t id) const { return impl_->stats(impl_->find(id)); }

}  // namespace cppanatron
