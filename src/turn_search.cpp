#include "cppanatron/turn_search.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "search_common.hpp"

namespace cppanatron {
namespace {

using detail::chance_outcomes;
using detail::execute_outcome;
using detail::Outcome;
using detail::transposition_key;
using detail::WorkerPool;

constexpr std::uint32_t kNone = std::numeric_limits<std::uint32_t>::max();
constexpr std::size_t kMaxSeats = kColors.size();
/** Samples tried for the plan's world before settling for one that lacks a real option. */
constexpr int kWorldAttempts = 64;
/** The most deals of the hidden cards a reply is planned in. */
constexpr int kReplyWorlds = 8;
/** Requests one collect may take for every row of its batch (the rest answered by the cache). */
constexpr std::size_t kChunkFactor = 8;
/** A value this close to 1 is a win in hand: nothing is compared further. */
constexpr double kWon = 0.999;

using Values = std::array<double, kMaxSeats>;

/** A small random stream (SplitMix64): a play-out holds several. */
struct Stream {
    std::uint64_t state{};

    std::uint64_t next() noexcept {
        std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform() noexcept { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
};

std::uint64_t mix(std::uint64_t a, std::uint64_t b) noexcept {
    Stream stream{a ^ (b * 0xd6e8feb86659fd93ULL + 0x2545f4914f6cdd1dULL)};
    return stream.next();
}

enum class ChanceKind : std::uint8_t { none, dice, card, theft };

ChanceKind chance_kind(const Action& action) noexcept {
    switch (action.type) {
        case ActionType::roll:
            return ChanceKind::dice;
        case ActionType::buy_development_card:
            return ChanceKind::card;
        case ActionType::move_robber:
            return ChanceKind::theft;
        default:
            return ChanceKind::none;
    }
}

int winner_seat(const Game& game) {
    const auto winner = game.winning_color();
    if (!winner.has_value()) {
        return -1;
    }
    const auto& colors = game.colors();
    return static_cast<int>(std::find(colors.begin(), colors.end(), *winner) - colors.begin());
}

Values win_values(int winner) noexcept {
    Values values{};
    values[static_cast<std::size_t>(winner)] = 1.0;
    return values;
}

void add_scaled(Values& into, const Values& values, double weight) noexcept {
    for (std::size_t seat = 0; seat < kMaxSeats; ++seat) {
        into[seat] += weight * values[seat];
    }
}

bool has_end_turn(const Game& game) {
    for (const Action& action : game.playable_actions()) {
        if (action.type == ActionType::end_turn) {
            return true;
        }
    }
    return false;
}

const Action& end_turn_action(const Game& game) {
    for (const Action& action : game.playable_actions()) {
        if (action.type == ActionType::end_turn) {
            return action;
        }
    }
    throw std::logic_error("no end of turn to play");
}

/** One outcome of a planned chance action. */
struct Drawn {
    double probability{};
    int node{-1};
    std::uint32_t code{kNone};
};

/** An action out of a plan's position. */
struct Kid {
    std::uint32_t action{};
    double logp{};
    /** 0: the game ends; 1: a position; 2: a chance action's outcomes. */
    std::uint8_t kind{1};
    ChanceKind chance{ChanceKind::none};
    Values terminal{};
    int node{-1};
    std::vector<Drawn> outcomes;
};

struct PlanNode {
    /** Dropped once nothing reads it again (a reply's and a second turn's positions). */
    std::unique_ptr<Game> game;
    /** The log-probability of the most likely line here. */
    double logp{};
    std::vector<Kid> kids;
    bool has_value{};
    Values value{};
    int parent{-1};
    std::uint32_t via_action{kNone};
    std::uint32_t via_outcome{kNone};
};

/** A beam search over one seat's own turn. */
struct Tree {
    int mover{};
    int depth{};
    int beam{};
    int topk{};
    double pmin{};
    /** A reply: the record it values; a second turn: the reply alternative. */
    int refine{-1};
    int alt{-1};
    double weight{};
    std::vector<int> frontier;
    std::vector<int> leaves;
    std::vector<int> fresh;
    std::vector<PlanNode> nodes;
    std::unordered_multimap<std::uint64_t, int> seen;
};

/** The end of a first action's line valued again through the opponent's reply. */
struct Refine {
    int leaf{};
    Values value{};
    /** The part that is no reply plan (finished games, the searching seat's own decisions). */
    Values base{};
};

/** One reply the opponent may take to a roll, valued through the searching seat's second turn. */
struct Alt {
    int group{};
    Values value{};
};

/** A reply plan's alternatives: the opponent takes the one worst for the searching seat. */
struct Group {
    int refine{};
    double weight{};
    std::vector<int> alts;
};

enum class Wait : std::uint8_t { none, move, value, control };

struct Rollout {
    int first{};
    int sample{};
    Game game;
    Stream dice, cards, theft, own, other;
    int own_turn{-1};
    int stop_turn{};
    bool done{};
    Wait wait{Wait::none};
    /** The result before the luck correction, and the correction. */
    double raw{};
    double correction{};
    /** A chance action whose outcomes the network is valuing. */
    std::optional<Action> pending;
    std::vector<Outcome> outcomes;
    std::size_t drawn{};
    double control_mean{};
    double control_drawn{};
    int control_waiting{};
    std::vector<std::uint8_t> rolled;

    Rollout(int first_, int sample_, const Game& game_) : first(first_), sample(sample_), game(game_) {}
};

enum class Want : std::uint8_t { expand, term, move, value, control };

/** Where a value adds: a reply alternative, a record, or a plan's position. */
struct Target {
    int tree{-1};
    int node{-1};
    int refine{-1};
    int alt{-1};
};

struct Request {
    const Game* game{};
    std::unique_ptr<Game> owned;
    Want want{};
    TurnStage stage{};
    int a{};
    int b{};
    Target target;
    double weight{};
};

enum class Phase : std::uint8_t { plan, leaves, reply_plan, reply_leaves, ply2_plan, ply2_leaves, rollouts, finished };

struct Search {
    std::int64_t id{};
    std::size_t lane{};
    int seat{};
    int players{};
    std::optional<HandTracker> tracker;
    std::optional<TrackerMode> deal;
    std::uint64_t world_seed{};
    Stream random;
    /** The real game's legal actions. */
    std::vector<std::uint8_t> root_mask;
    bool started_post_roll{};
    int own_turn{};

    Phase phase{Phase::finished};
    int depth{};
    /** The trees of the plan being made: [first, last). */
    int first{};
    int last{};
    /** Tree 0 is the searching seat's turn; then the replies, then the second turns. */
    std::vector<Tree> trees;
    int reply_end{1};
    std::vector<Refine> refines;
    std::unordered_map<int, int> refined;
    std::vector<Alt> alts;
    std::vector<Group> groups;

    std::vector<std::uint32_t> kid_actions;
    std::vector<double> q;
    std::vector<int> alive;
    std::vector<int> checked;
    std::vector<std::vector<double>> results;
    std::vector<std::vector<double>> raw;
    std::vector<std::vector<std::vector<std::uint8_t>>> dice;
    int round{};
    int incumbent{-1};
    int dealt{};
    std::vector<Rollout> rollouts;
    std::unordered_map<int, HandTracker> leaf_trackers;

    /** The round's work (a plan's positions, its lines' ends, the play-outs) and how far it is issued. */
    std::vector<std::pair<int, int>> work;
    std::size_t cursor{};
    std::deque<Request> queue;
    int in_flight{};

    bool done{};
    std::optional<std::uint32_t> choice;
    double root_value{0.5};
    TurnSearchStats stats;
};

std::uint64_t sum(const std::array<std::uint64_t, kTurnStages>& counts, bool policy) noexcept {
    std::uint64_t total = 0;
    for (std::size_t stage = 0; stage < kTurnStages; ++stage) {
        const bool is_policy = stage == static_cast<std::size_t>(TurnStage::plan) ||
                               stage == static_cast<std::size_t>(TurnStage::reply) ||
                               stage == static_cast<std::size_t>(TurnStage::ply2) ||
                               stage == static_cast<std::size_t>(TurnStage::playout);
        if (is_policy == policy) {
            total += counts[stage];
        }
    }
    return total;
}

}  // namespace

std::uint64_t TurnSearchStats::policy_rows() const noexcept { return sum(requested, true); }
std::uint64_t TurnSearchStats::value_rows() const noexcept { return sum(requested, false); }
std::uint64_t TurnSearchStats::policy_sent() const noexcept { return sum(sent, true); }
std::uint64_t TurnSearchStats::value_sent() const noexcept { return sum(sent, false); }

std::optional<std::size_t> sure_win(const Game& game, int max_depth, int max_nodes) {
    if (game.winning_color().has_value()) {
        return std::nullopt;
    }
    const int seat = game.current_player_index();
    struct Frame {
        Game game;
        std::size_t first;
        int depth;
    };
    constexpr std::size_t kUnset = std::numeric_limits<std::size_t>::max();
    std::vector<Frame> stack;
    std::unordered_set<std::uint64_t> seen;
    int budget = max_nodes;
    const auto push = [&](const Game& from, std::size_t first, int depth) -> std::optional<std::size_t> {
        const std::vector<Action>& actions = from.playable_actions();
        for (std::size_t i = 0; i < actions.size(); ++i) {
            const Action& action = actions[i];
            // Nothing drawn is relied on: no roll, no card bought, no theft.
            if (chance_kind(action) != ChanceKind::none && !chance_outcomes(from, action).empty()) {
                continue;
            }
            if (action.type == ActionType::offer_trade) {
                continue;
            }
            Game next = from;
            next.execute(action);
            --budget;
            const std::size_t line = first == kUnset ? i : first;
            const int winner = winner_seat(next);
            if (winner == seat) {
                return line;
            }
            if (winner >= 0 || next.current_player_index() != seat || depth + 1 >= max_depth) {
                continue;
            }
            if (!seen.insert(transposition_key(next)).second) {
                continue;
            }
            stack.push_back({std::move(next), line, depth + 1});
        }
        return std::nullopt;
    };
    std::optional<std::size_t> found = push(game, kUnset, 0);
    while (!found.has_value() && !stack.empty() && budget > 0) {
        Frame frame = std::move(stack.back());
        stack.pop_back();
        found = push(frame.game, frame.first, frame.depth);
    }
    return found;
}

struct TurnSearchPool::Impl {
    Impl(std::shared_ptr<const ActionCodec> action_codec, std::shared_ptr<const ObservationEncoder> observation_encoder,
         TurnSearchConfig search_config)
        : codec(std::move(action_codec)), encoder(std::move(observation_encoder)), config(search_config) {
        if (!codec || !encoder) {
            throw std::invalid_argument("search needs an action codec and an observation encoder");
        }
        if (config.max_players < 2 || config.max_players > static_cast<int>(kMaxSeats)) {
            throw std::invalid_argument("max_players must be between two and six");
        }
        if (config.depth < 1 || config.beam < 1 || config.topk < 1 || config.reply_depth < 1 ||
            config.reply_beam < 1 || config.reply_topk < 1 || config.ply2_depth < 1 || config.ply2_beam < 1 ||
            config.ply2_topk < 1) {
            throw std::invalid_argument("depth, beam and topk of every plan must be positive");
        }
        if (config.reply_plans < 0 || config.ply2_plans < 0 || config.finalists < 0 || config.samples < 0 ||
            config.rounds < 0 || config.turns < 0 || config.end_turns < 0 || config.worlds < 0 ||
            config.chance_plan < 0 || config.win_depth < 0 || config.win_nodes < 0 || config.reply_leaf_k < 0 ||
            config.ply2_opp_k < 0 || config.threads < 0) {
            throw std::invalid_argument("counts must be non-negative");
        }
        if (config.rounds > 16 || (config.rounds > 0 && config.samples > (1 << 20))) {
            throw std::invalid_argument("too many play-outs");
        }
        if (!(config.blend >= 0.0 && config.blend <= 1.0) || !std::isfinite(config.gap) ||
            !std::isfinite(config.stop_z) || !std::isfinite(config.anchor_se) || config.anchor_se < 0.0 ||
            !std::isfinite(config.pmin) || !std::isfinite(config.reply_pmin) || !std::isfinite(config.ply2_pmin)) {
            throw std::invalid_argument("blend must be in [0, 1], and the margins finite");
        }
        if (codec->size() >= kNone) {
            throw std::invalid_argument("action space is too large");
        }
        const int threads = config.threads == 0
            ? static_cast<int>(std::max(1U, std::thread::hardware_concurrency()))
            : config.threads;
        workers = std::make_unique<WorkerPool>(threads);
    }

    std::shared_ptr<const ActionCodec> codec;
    std::shared_ptr<const ObservationEncoder> encoder;
    TurnSearchConfig config;
    std::map<std::int64_t, std::unique_ptr<Search>> searches;
    std::int64_t next_id{};
    std::shared_ptr<EvalCache> cache;
    std::unique_ptr<WorkerPool> workers;

    /** A request taken into the batch being collected. */
    struct Slot {
        Search* search{};
        Request request;
        EvalCache::Key key{};
        /** The batch row with its outputs, or kNone: `held` has them, from the cache. */
        std::uint32_t source{};
    };
    std::vector<Slot> chunk;
    /** Per batch row: the slot it was written for. */
    std::vector<std::uint32_t> rows;
    /** Per slot: its outputs (logits, then values) if the cache had them. */
    std::vector<float> held;
    std::vector<float> scratch;
    /** Open addressing over the batch's keys: the first slot with each. */
    std::vector<std::uint32_t> index;
    std::uint32_t generation{};
    std::size_t hits{};
    std::size_t repeats{};
    bool collected{};

    Search& find(std::int64_t id) const {
        const auto it = searches.find(id);
        if (it == searches.end()) {
            throw std::out_of_range("no search with this id");
        }
        return *it->second;
    }

    // ------------------------------------------------------------- positions

    std::vector<std::uint32_t> legal_of(const Game& game) const {
        thread_local std::vector<std::uint8_t> mask;
        mask.assign(codec->size(), 0);
        codec->mask(game, mask);
        std::vector<std::uint32_t> legal;
        for (std::uint32_t i = 0; i < mask.size(); ++i) {
            if (mask[i] != 0) {
                legal.push_back(i);
            }
        }
        return legal;
    }

    /** Play `action` with the one outcome it has, if it draws one: never from the game's own stream. */
    static void play_single(Game& game, const Action& action, const std::vector<Outcome>& outcomes) {
        execute_outcome(game, action, outcomes.empty() ? std::nullopt : std::optional<std::uint32_t>(outcomes.front().code));
    }

    static void count(Search& search, TurnStage stage) { ++search.stats.requested[static_cast<std::size_t>(stage)]; }

    static Values& slot_of(Search& search, const Target& target) {
        if (target.alt >= 0) {
            return search.alts[static_cast<std::size_t>(target.alt)].value;
        }
        if (target.refine >= 0) {
            return search.refines[static_cast<std::size_t>(target.refine)].value;
        }
        return search.trees[static_cast<std::size_t>(target.tree)].nodes[static_cast<std::size_t>(target.node)].value;
    }

    /** Ask the network for `game`'s values, to add at `target` with `weight`. */
    void ask(Search& search, Game&& game, const Target& target, double weight, TurnStage stage) const {
        Request request;
        request.owned = std::make_unique<Game>(std::move(game));
        request.game = request.owned.get();
        request.want = Want::term;
        request.stage = stage;
        request.target = target;
        request.weight = weight;
        count(search, stage);
        search.queue.push_back(std::move(request));
    }

    enum class Walk : std::uint8_t { plain, reply, second };

    /**
     * Value `start` at `target` from where its line stopped: forced actions
     * are played, the first `chance_left` forced chance actions expanded
     * over every outcome, and the network asked at the next decision (or at
     * a forced chance action beyond those). `reply`: a decision of the
     * opponent starts its reply plan (of the searching seat while its own
     * turn runs on: the turn is passed first). `second`: a decision of the
     * searching seat starts its second-turn plan when the branch weighs
     * enough (of the opponent while its turn runs on: the turn is passed).
     */
    void walk(Search& search, Game start, double weight, int chance_left, const Target& target, TurnStage stage,
              Walk mode, int turn, double branch) const {
        struct Item {
            double weight;
            Game game;
            int chance_left;
        };
        std::vector<Item> stack;
        stack.push_back({weight, std::move(start), chance_left});
        const int seat = search.seat;
        const int opponent = 1 - seat;
        while (!stack.empty()) {
            Item item = std::move(stack.back());
            stack.pop_back();
            for (int guard = 0;; ++guard) {
                const int winner = winner_seat(item.game);
                if (winner >= 0) {
                    add_scaled(slot_of(search, target), win_values(winner), item.weight);
                    break;
                }
                const std::vector<std::uint32_t> legal = legal_of(item.game);
                if (legal.empty() || guard >= 256) {  // nothing to play: an even game
                    Values even{};
                    even.fill(0.5);
                    add_scaled(slot_of(search, target), even, item.weight);
                    break;
                }
                if (legal.size() == 1) {
                    const Action action = codec->decode(item.game, legal.front());
                    const std::vector<Outcome> outcomes = chance_outcomes(item.game, action);
                    if (outcomes.size() > 1) {
                        if (item.chance_left == 0) {
                            ++search.stats.forced_chance_values;
                            ask(search, std::move(item.game), target, item.weight, stage);
                            break;
                        }
                        for (const Outcome& outcome : outcomes) {
                            Game next = item.game;
                            execute_outcome(next, action, outcome.code);
                            ++search.stats.positions;
                            stack.push_back({item.weight * outcome.probability, std::move(next), item.chance_left - 1});
                        }
                        break;
                    }
                    play_single(item.game, action, outcomes);
                    ++search.stats.positions;
                    continue;
                }
                const int mover = item.game.current_player_index();
                const bool passes = item.game.num_turns() == turn &&
                                    item.game.current_prompt() == ActionPrompt::play_turn &&
                                    item.game.players()[static_cast<std::size_t>(mover)].has_rolled &&
                                    has_end_turn(item.game);
                if (mode == Walk::reply) {
                    if (search.started_post_roll && mover == seat && passes) {
                        item.game.execute(end_turn_action(item.game));  // the plan stopped mid-turn: it faces the reply
                        ++search.stats.positions;
                        continue;
                    }
                    if (mover != seat) {
                        start_tree(search, std::move(item.game), opponent, config.reply_depth, config.reply_beam,
                                   config.reply_topk, config.reply_pmin >= 0.0 ? config.reply_pmin : config.pmin,
                                   target.refine, -1, item.weight);
                        ++search.stats.reply_trees;
                        break;
                    }
                } else if (mode == Walk::second) {
                    if (mover == opponent && passes) {
                        item.game.execute(end_turn_action(item.game));  // the reply stopped mid-turn
                        ++search.stats.positions;
                        continue;
                    }
                    if (mover == seat && branch * item.weight >= config.ply2_min_w) {
                        start_tree(search, std::move(item.game), seat, config.ply2_depth, config.ply2_beam,
                                   config.ply2_topk, config.ply2_pmin >= 0.0 ? config.ply2_pmin : config.pmin,
                                   target.refine, target.alt, item.weight);
                        ++search.stats.ply2_trees;
                        break;
                    }
                }
                ask(search, std::move(item.game), target, item.weight, stage);
                break;
            }
        }
    }

    void start_tree(Search& search, Game&& game, int mover, int depth, int beam, int topk, double pmin, int refine,
                    int alt, double weight) const {
        Tree tree;
        tree.mover = mover;
        tree.depth = depth;
        tree.beam = beam;
        tree.topk = topk;
        tree.pmin = pmin;
        tree.refine = refine;
        tree.alt = alt;
        tree.weight = weight;
        PlanNode root;
        root.game = std::make_unique<Game>(std::move(game));
        tree.nodes.push_back(std::move(root));
        tree.frontier.push_back(0);
        search.trees.push_back(std::move(tree));
    }

    // ------------------------------------------------------------------ plans

    /** A position's legal actions by the network's log-probability, most likely first. */
    std::vector<std::pair<double, std::uint32_t>> ranked(
        const Game& game, std::span<const float> logits, const std::vector<std::uint8_t>* restrict_to) const {
        std::vector<std::uint32_t> legal = legal_of(game);
        if (restrict_to != nullptr) {
            std::erase_if(legal, [&](std::uint32_t i) { return (*restrict_to)[i] == 0; });
        }
        std::vector<std::pair<double, std::uint32_t>> scored;
        double top = -std::numeric_limits<double>::infinity();
        for (const std::uint32_t i : legal) {
            if (std::isfinite(logits[i])) {
                top = std::max(top, static_cast<double>(logits[i]));
            }
        }
        double total = 0.0;
        for (const std::uint32_t i : legal) {
            total += std::isfinite(logits[i]) ? std::exp(static_cast<double>(logits[i]) - top) : 0.0;
        }
        const bool flat = !std::isfinite(top) || !(total > 0.0);
        for (const std::uint32_t i : legal) {
            const double logp = flat ? -std::log(static_cast<double>(legal.size()))
                : std::isfinite(logits[i]) ? static_cast<double>(logits[i]) - top - std::log(total) : -1e9;
            scored.emplace_back(logp, i);
        }
        std::stable_sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        return scored;
    }

    void expand(Search& search, int tree_index, int node_index, std::span<const float> logits) const {
        Tree& tree = search.trees[static_cast<std::size_t>(tree_index)];
        const Game& parent = *tree.nodes[static_cast<std::size_t>(node_index)].game;  // behind a pointer: stays put
        const double parent_logp = tree.nodes[static_cast<std::size_t>(node_index)].logp;
        const bool root = tree_index == 0 && node_index == 0;
        const auto scored = ranked(parent, logits, root ? &search.root_mask : nullptr);
        const double floor = scored.empty() || tree.pmin <= 0.0
            ? -std::numeric_limits<double>::infinity()
            : scored.front().first + std::log(tree.pmin);
        const bool deeper = search.depth + 1 < tree.depth;
        std::vector<Kid> kids;
        for (std::size_t j = 0; j < scored.size() && static_cast<int>(j) < tree.topk; ++j) {
            if (j > 0 && scored[j].first < floor) {
                break;
            }
            Kid kid;
            kid.action = scored[j].second;
            kid.logp = scored[j].first;
            const Action action = codec->decode(parent, kid.action);
            const std::vector<Outcome> outcomes = chance_outcomes(parent, action);
            const double logp = parent_logp + kid.logp;
            if (outcomes.size() > 1) {
                kid.kind = 2;
                kid.chance = chance_kind(action);
                // A roll ends the plan; a draw or a theft of few outcomes is planned through.
                const bool plan_on = config.chance_plan > 0 && action.type != ActionType::roll &&
                                     static_cast<int>(outcomes.size()) <= config.chance_plan && deeper;
                for (const Outcome& outcome : outcomes) {
                    auto next = std::make_unique<Game>(parent);
                    execute_outcome(*next, action, outcome.code);
                    ++search.stats.positions;
                    const bool decision = plan_on && winner_seat(*next) < 0 &&
                                          next->current_player_index() == tree.mover && legal_of(*next).size() > 1;
                    PlanNode node;
                    node.game = std::move(next);
                    node.logp = logp;
                    node.parent = node_index;
                    node.via_action = kid.action;
                    node.via_outcome = outcome.code;
                    tree.nodes.push_back(std::move(node));
                    const int id = static_cast<int>(tree.nodes.size()) - 1;
                    (decision ? tree.fresh : tree.leaves).push_back(id);
                    kid.outcomes.push_back({outcome.probability, id, outcome.code});
                }
            } else {
                auto next = std::make_unique<Game>(parent);
                play_single(*next, action, outcomes);
                ++search.stats.positions;
                const int winner = winner_seat(*next);
                if (winner >= 0) {
                    kid.kind = 0;
                    kid.terminal = win_values(winner);
                } else {
                    const std::uint64_t key = transposition_key(*next);
                    int known = -1;
                    const auto [begin, end] = tree.seen.equal_range(key);
                    for (auto it = begin; it != end; ++it) {
                        const PlanNode& other = tree.nodes[static_cast<std::size_t>(it->second)];
                        if (other.game && other.game->search_equivalent(*next)) {
                            known = it->second;
                            break;
                        }
                    }
                    if (known >= 0) {  // another order of the same actions
                        kid.node = known;
                        PlanNode& other = tree.nodes[static_cast<std::size_t>(known)];
                        other.logp = std::max(other.logp, logp);
                    } else {
                        const bool decision = next->current_player_index() == tree.mover && legal_of(*next).size() > 1;
                        PlanNode node;
                        node.game = std::move(next);
                        node.logp = logp;
                        node.parent = node_index;
                        node.via_action = kid.action;
                        node.via_outcome = outcomes.empty() ? kNone : outcomes.front().code;
                        tree.nodes.push_back(std::move(node));
                        kid.node = static_cast<int>(tree.nodes.size()) - 1;
                        tree.seen.emplace(key, kid.node);
                        (decision && deeper ? tree.fresh : tree.leaves).push_back(kid.node);
                    }
                }
            }
            kids.push_back(std::move(kid));
        }
        tree.nodes[static_cast<std::size_t>(node_index)].kids = std::move(kids);
    }

    static Values kid_value(const Tree& tree, const Kid& kid) {
        if (kid.kind == 0) {
            return kid.terminal;
        }
        if (kid.kind == 2) {
            Values value{};
            for (const Drawn& drawn : kid.outcomes) {
                add_scaled(value, tree.nodes[static_cast<std::size_t>(drawn.node)].value, drawn.probability);
            }
            return value;
        }
        return tree.nodes[static_cast<std::size_t>(kid.node)].value;
    }

    /** The kid the tree's mover takes: the best for itself (the first of equals). */
    static const Kid* best_kid(const Tree& tree, const PlanNode& node) {
        const Kid* best = &node.kids.front();
        double value = kid_value(tree, *best)[static_cast<std::size_t>(tree.mover)];
        for (const Kid& kid : node.kids) {
            const double own = kid_value(tree, kid)[static_cast<std::size_t>(tree.mover)];
            if (own > value) {
                best = &kid;
                value = own;
            }
        }
        return best;
    }

    static const Values& node_value(Tree& tree, int id) {
        if (tree.nodes[static_cast<std::size_t>(id)].has_value) {
            return tree.nodes[static_cast<std::size_t>(id)].value;
        }
        for (std::size_t k = 0; k < tree.nodes[static_cast<std::size_t>(id)].kids.size(); ++k) {
            const Kid& kid = tree.nodes[static_cast<std::size_t>(id)].kids[k];
            if (kid.kind == 1) {
                node_value(tree, kid.node);
            }
            for (const Drawn& drawn : kid.outcomes) {
                node_value(tree, drawn.node);
            }
        }
        PlanNode& node = tree.nodes[static_cast<std::size_t>(id)];
        if (node.kids.empty()) {
            node.value.fill(0.5);
        } else {
            node.value = kid_value(tree, *best_kid(tree, node));
        }
        node.has_value = true;
        return node.value;
    }

    // The searching seat's own tree, with the ends of lines that were valued again.

    bool node_refined(const Search& search, int node, int guard = 16) const {
        if (guard <= 0) {
            return false;
        }
        const PlanNode& n = search.trees.front().nodes[static_cast<std::size_t>(node)];
        if (n.kids.empty()) {
            return search.refined.contains(node);
        }
        return std::any_of(n.kids.begin(), n.kids.end(), [&](const Kid& kid) { return kid_refined(search, kid, guard - 1); });
    }

    bool kid_refined(const Search& search, const Kid& kid, int guard = 16) const {
        if (guard <= 0) {
            return false;
        }
        if (kid.kind == 0) {
            return true;
        }
        if (kid.kind == 2) {
            return !kid.outcomes.empty() && std::all_of(kid.outcomes.begin(), kid.outcomes.end(), [&](const Drawn& d) {
                return node_refined(search, d.node, guard - 1);
            });
        }
        return node_refined(search, kid.node, guard - 1);
    }

    const Kid* best_refined_kid(const Search& search, const PlanNode& node) const {
        const Tree& tree = search.trees.front();
        if (config.reply_leaf_k <= 1 || search.refined.empty()) {
            return best_kid(tree, node);
        }
        const Kid* best = nullptr;
        double value = 0.0;
        for (const Kid& kid : node.kids) {
            if (!kid_refined(search, kid)) {
                continue;
            }
            const double own = line_value(search, kid)[static_cast<std::size_t>(search.seat)];
            if (best == nullptr || own > value) {
                best = &kid;
                value = own;
            }
        }
        return best != nullptr ? best : best_kid(tree, node);
    }

    Values line_value(const Search& search, const Kid& kid) const {
        if (kid.kind == 0) {
            return kid.terminal;
        }
        if (kid.kind == 2) {
            Values value{};
            for (const Drawn& drawn : kid.outcomes) {
                add_scaled(value, line_node(search, drawn.node), drawn.probability);
            }
            return value;
        }
        return line_node(search, kid.node);
    }

    Values line_node(const Search& search, int node) const {
        const PlanNode& n = search.trees.front().nodes[static_cast<std::size_t>(node)];
        if (n.kids.empty()) {
            const auto it = search.refined.find(node);
            return it == search.refined.end() ? n.value : search.refines[static_cast<std::size_t>(it->second)].value;
        }
        return line_value(search, *best_refined_kid(search, n));
    }

    /** The ends of a kid's best line in `tree`, with their weights (chance within the turn spreads it). */
    void ends_of(const Search& search, const Tree& tree, const Kid& kid, double weight, bool refined,
                 std::vector<std::pair<int, double>>& out, Values* terminal = nullptr) const {
        if (kid.kind == 0) {
            if (terminal != nullptr) {
                add_scaled(*terminal, kid.terminal, weight);
            }
            return;
        }
        if (kid.kind == 2) {
            for (const Drawn& drawn : kid.outcomes) {
                ends_of_node(search, tree, drawn.node, weight * drawn.probability, refined, out, terminal);
            }
            return;
        }
        ends_of_node(search, tree, kid.node, weight, refined, out, terminal);
    }

    void ends_of_node(const Search& search, const Tree& tree, int node, double weight, bool refined,
                      std::vector<std::pair<int, double>>& out, Values* terminal = nullptr) const {
        const PlanNode& n = tree.nodes[static_cast<std::size_t>(node)];
        if (n.kids.empty()) {
            out.emplace_back(node, weight);
            return;
        }
        ends_of(search, tree, *(refined ? best_refined_kid(search, n) : best_kid(tree, n)), weight, refined, out, terminal);
    }

    /** ends_of, plus up to `extra` other continuations along the best line within `gap` of it. */
    void ends_with_rivals(const Search& search, const Kid& kid, int extra, double gap,
                          std::vector<std::pair<int, double>>& out) const {
        const Tree& tree = search.trees.front();
        const auto seat = static_cast<std::size_t>(search.seat);
        ends_of(search, tree, kid, 1.0, false, out);
        if (extra <= 0 || kid.kind == 0) {
            return;
        }
        std::vector<int> starts;
        if (kid.kind == 1) {
            starts.push_back(kid.node);
        } else {
            for (const Drawn& drawn : kid.outcomes) {
                starts.push_back(drawn.node);
            }
        }
        int added = 0;
        for (std::size_t s = 0; s < starts.size() && added < extra; ++s) {
            int current = starts[s];
            for (int guard = 0; guard < 16 && added < extra; ++guard) {
                const PlanNode& node = tree.nodes[static_cast<std::size_t>(current)];
                if (node.kids.empty()) {
                    break;
                }
                const Kid* best = best_kid(tree, node);
                const double best_value = kid_value(tree, *best)[seat];
                std::vector<std::pair<double, const Kid*>> rivals;
                for (const Kid& other : node.kids) {
                    if (&other != best && kid_value(tree, other)[seat] >= best_value - gap) {
                        rivals.emplace_back(kid_value(tree, other)[seat], &other);
                    }
                }
                std::stable_sort(rivals.begin(), rivals.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                for (const auto& rival : rivals) {
                    if (added >= extra) {
                        break;
                    }
                    ends_of(search, tree, *rival.second, 1.0, false, out);
                    ++added;
                }
                if (best->kind != 1) {
                    break;
                }
                current = best->node;
            }
        }
    }

    // ------------------------------------------------------------ hidden cards

    /** The tracker as it stands at a position of the searching seat's own tree. */
    const HandTracker& tracker_at(Search& search, int leaf) const {
        const auto known = search.leaf_trackers.find(leaf);
        if (known != search.leaf_trackers.end()) {
            return known->second;
        }
        const Tree& tree = search.trees.front();
        std::vector<int> path;
        for (int node = leaf; node != 0; node = tree.nodes[static_cast<std::size_t>(node)].parent) {
            path.push_back(node);
        }
        Game game = *tree.nodes.front().game;
        HandTracker tracker = *search.tracker;
        for (auto step = path.rbegin(); step != path.rend(); ++step) {
            const PlanNode& node = tree.nodes[static_cast<std::size_t>(*step)];
            const Game before = game;
            const Action action = codec->decode(before, node.via_action);
            execute_outcome(game, action, node.via_outcome == kNone ? std::nullopt : std::optional<std::uint32_t>(node.via_outcome));
            tracker.observe(before, action, game);
        }
        return search.leaf_trackers.emplace(leaf, std::move(tracker)).first->second;
    }

    /** Deal number `which` of the hidden cards at a position of the searching seat's own tree. */
    Game deal_at(Search& search, int leaf, int which) const {
        const Game& game = *search.trees.front().nodes[static_cast<std::size_t>(leaf)].game;
        if (!search.tracker.has_value()) {
            return game;
        }
        std::mt19937_64 rng(mix(search.world_seed, static_cast<std::uint64_t>(which) + 1));
        return sample_world(game, tracker_at(search, leaf), rng, search.deal);
    }

    static bool same_hidden(const Game& lhs, const Game& rhs) {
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

    // ----------------------------------------------------------------- rounds

    void set_work_from_frontiers(Search& search) const {
        search.work.clear();
        search.cursor = 0;
        for (int t = search.first; t < search.last; ++t) {
            for (const int node : search.trees[static_cast<std::size_t>(t)].frontier) {
                search.work.emplace_back(t, node);
            }
        }
    }

    void begin_plan(Search& search, Phase phase, int first, int last) const {
        search.phase = phase;
        search.first = first;
        search.last = last;
        search.depth = 0;
        set_work_from_frontiers(search);
    }

    /** A step of the plans is answered: the most likely new positions go on, the rest end their lines. */
    void close_depth(Search& search) const {
        for (int t = search.first; t < search.last; ++t) {
            Tree& tree = search.trees[static_cast<std::size_t>(t)];
            tree.frontier.clear();
            std::stable_sort(tree.fresh.begin(), tree.fresh.end(), [&](int a, int b) {
                return tree.nodes[static_cast<std::size_t>(a)].logp > tree.nodes[static_cast<std::size_t>(b)].logp;
            });
            for (std::size_t k = 0; k < tree.fresh.size(); ++k) {
                (static_cast<int>(k) < tree.beam ? tree.frontier : tree.leaves).push_back(tree.fresh[k]);
            }
            tree.fresh.clear();
        }
        ++search.depth;
        set_work_from_frontiers(search);
        if (!search.work.empty()) {
            return;
        }
        search.phase = search.phase == Phase::plan ? Phase::leaves
            : search.phase == Phase::reply_plan ? Phase::reply_leaves : Phase::ply2_leaves;
        for (int t = search.first; t < search.last; ++t) {
            Tree& tree = search.trees[static_cast<std::size_t>(t)];
            std::sort(tree.leaves.begin(), tree.leaves.end());
            tree.leaves.erase(std::unique(tree.leaves.begin(), tree.leaves.end()), tree.leaves.end());
            for (const int leaf : tree.leaves) {
                PlanNode& node = tree.nodes[static_cast<std::size_t>(leaf)];
                node.has_value = true;
                node.value = {};
                search.work.emplace_back(t, leaf);
            }
        }
    }

    void decide(Search& search, int kid, double value) const {
        search.choice = search.kid_actions[static_cast<std::size_t>(kid)];
        search.root_value = value;
        finish(search);
    }

    /** The search has its choice: what only the search itself read is freed. */
    static void finish(Search& search) {
        search.phase = Phase::finished;
        search.done = true;
        search.trees.clear();
        search.rollouts.clear();
        search.leaf_trackers.clear();
        search.refines.clear();
        search.refined.clear();
        search.alts.clear();
        search.groups.clear();
        search.work.clear();
        search.cursor = 0;
        search.queue.clear();
    }

    void after_leaves(Search& search) const {
        Tree& tree = search.trees.front();
        const auto seat = static_cast<std::size_t>(search.seat);
        node_value(tree, 0);
        const PlanNode& root = tree.nodes.front();
        search.kid_actions.clear();
        for (const Kid& kid : root.kids) {
            search.kid_actions.push_back(kid.action);
        }
        search.q.assign(root.kids.size(), 0.0);
        search.results.assign(root.kids.size(), {});
        search.raw.assign(root.kids.size(), {});
        search.dice.assign(root.kids.size(), {});
        std::vector<int> order(root.kids.size());
        std::iota(order.begin(), order.end(), 0);
        for (std::size_t k = 0; k < root.kids.size(); ++k) {
            search.q[k] = kid_value(tree, root.kids[k])[seat];
        }
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return search.q[static_cast<std::size_t>(a)] > search.q[static_cast<std::size_t>(b)];
        });
        const double best = search.q[static_cast<std::size_t>(order.front())];
        if (order.size() == 1 || best >= kWon) {
            decide(search, order.front(), best);
            return;
        }
        const int keep = std::max(1, std::max(config.reply_plans, config.finalists));
        for (const int k : order) {
            if (static_cast<int>(search.alive.size()) >= keep || search.q[static_cast<std::size_t>(k)] < best - config.gap) {
                break;
            }
            search.alive.push_back(k);
        }
        search.checked = search.alive;
        start_replies(search);
    }

    void start_replies(Search& search) const {
        const std::size_t before = search.trees.size();
        if (config.reply_plans > 0) {
            const std::vector<int> plans = search.alive;
            for (std::size_t j = 0; j < plans.size() && static_cast<int>(j) < config.reply_plans; ++j) {
                std::vector<std::pair<int, double>> ends;
                ends_with_rivals(
                    search, search.trees.front().nodes.front().kids[static_cast<std::size_t>(plans[j])],
                    std::max(0, config.reply_leaf_k - 1), config.reply_leaf_gap, ends);
                for (const auto& end : ends) {
                    const int leaf = end.first;
                    if (search.refined.contains(leaf)) {
                        continue;
                    }
                    const int record = static_cast<int>(search.refines.size());
                    search.refines.push_back({leaf, {}, {}});
                    search.refined.emplace(leaf, record);
                    const Target target{0, leaf, record, -1};
                    // The reply is planned in several deals when the opponent holds something unseen.
                    std::vector<std::pair<Game, int>> deals;
                    int dealt = 1;
                    if (search.tracker.has_value() && config.worlds > 1) {
                        const Game& game = *search.trees.front().nodes[static_cast<std::size_t>(leaf)].game;
                        const HandTracker& tracker = tracker_at(search, leaf);
                        const int opponent = 1 - search.seat;
                        const auto& cards = game.players()[static_cast<std::size_t>(opponent)].development_cards;
                        if (std::accumulate(cards.begin(), cards.end(), 0) > 0 || tracker.unknown_count(opponent) > 0) {
                            dealt = std::min(config.worlds, kReplyWorlds);
                            for (int which = 0; which < dealt; ++which) {
                                Game world = deal_at(search, leaf, which);
                                const auto same = std::find_if(deals.begin(), deals.end(), [&](const auto& other) {
                                    return same_hidden(other.first, world);
                                });
                                if (same != deals.end()) {
                                    ++same->second;
                                } else {
                                    deals.emplace_back(std::move(world), 1);
                                }
                            }
                        }
                    }
                    if (deals.empty()) {
                        deals.emplace_back(*search.trees.front().nodes[static_cast<std::size_t>(leaf)].game, 1);
                    }
                    for (auto& [world, times] : deals) {
                        walk(search, std::move(world), static_cast<double>(times) / dealt, 1, target,
                             TurnStage::reply_value, Walk::reply, search.own_turn, 1.0);
                    }
                }
            }
        }
        if (search.trees.size() > before || !search.queue.empty()) {
            begin_plan(search, Phase::reply_plan, static_cast<int>(before), static_cast<int>(search.trees.size()));
        } else {
            open_playoff(search);
        }
    }

    void finish_replies(Search& search) const {
        const auto seat = static_cast<std::size_t>(search.seat);
        for (Refine& record : search.refines) {
            record.base = record.value;
        }
        search.reply_end = static_cast<int>(search.trees.size());
        for (int t = 1; t < search.reply_end; ++t) {
            Tree& reply = search.trees[static_cast<std::size_t>(t)];
            // The opponent takes the line best for itself; the record gets what that leaves each seat.
            const Values value = node_value(reply, 0);
            add_scaled(search.refines[static_cast<std::size_t>(reply.refine)].value, value, reply.weight);
        }
        if (!search.refined.empty()) {
            const PlanNode& root = search.trees.front().nodes.front();
            std::vector<int> plans;
            for (std::size_t j = 0; j < search.alive.size() && static_cast<int>(j) < config.reply_plans; ++j) {
                const int k = search.alive[j];
                search.q[static_cast<std::size_t>(k)] = line_value(search, root.kids[static_cast<std::size_t>(k)])[seat];
                plans.push_back(k);
            }
            // Only actions valued through the reply are compared from here on.
            std::stable_sort(plans.begin(), plans.end(), [&](int a, int b) {
                return search.q[static_cast<std::size_t>(a)] > search.q[static_cast<std::size_t>(b)];
            });
            search.alive = plans;
            search.checked = plans;
        }
        start_second(search);
    }

    /** Drop the positions of the trees after the searching seat's own: nothing reads them again. */
    static void drop_plans(Search& search) {
        search.trees.resize(1);
    }

    void start_second(Search& search) const {
        std::vector<int> chosen;
        if (config.ply2_plans >= 2 && search.reply_end > 1 && !search.refined.empty() && search.alive.size() >= 2) {
            const double best = search.q[static_cast<std::size_t>(search.alive.front())];
            const bool close = !(config.ply2_gap > 0.0) ||
                               search.q[static_cast<std::size_t>(search.alive[1])] >= best - config.ply2_gap;
            for (const int k : search.alive) {
                if (!close || static_cast<int>(chosen.size()) >= config.ply2_plans ||
                    (config.ply2_gap > 0.0 && search.q[static_cast<std::size_t>(k)] < best - config.ply2_gap)) {
                    break;
                }
                chosen.push_back(k);
            }
        }
        if (chosen.size() < 2) {
            drop_plans(search);
            open_playoff(search);
            return;
        }
        search.checked = chosen;  // read again by finish_second
        std::vector<char> active(search.refines.size(), 0);
        {
            const Tree& tree = search.trees.front();
            for (const int k : chosen) {
                std::vector<std::pair<int, double>> ends;
                ends_of(search, tree, tree.nodes.front().kids[static_cast<std::size_t>(k)], 1.0, true, ends);
                for (const auto& end : ends) {
                    const auto it = search.refined.find(end.first);
                    if (it != search.refined.end()) {
                        active[static_cast<std::size_t>(it->second)] = 1;
                    }
                }
            }
        }
        for (std::size_t record = 0; record < search.refines.size(); ++record) {
            if (active[record]) {
                search.refines[record].value = search.refines[record].base;
            }
        }
        const std::size_t before = search.trees.size();
        for (int t = 1; t < search.reply_end; ++t) {
            const int record = search.trees[static_cast<std::size_t>(t)].refine;
            if (record < 0 || !active[static_cast<std::size_t>(record)]) {
                continue;
            }
            const double reply_weight = search.trees[static_cast<std::size_t>(t)].weight;
            const int opponent = search.trees[static_cast<std::size_t>(t)].mover;
            const int opponent_turn = search.trees[static_cast<std::size_t>(t)].nodes.front().game->num_turns();
            const int group = static_cast<int>(search.groups.size());
            search.groups.push_back({record, reply_weight, {}});
            // The reply, or on a likely roll the few best: each as where its line ends, and what it ends in outright.
            struct Reply {
                std::vector<std::pair<Game, double>> ends;
                Values terminal{};
            };
            std::vector<Reply> replies;
            {
                const Tree& reply = search.trees[static_cast<std::size_t>(t)];
                const PlanNode& root = reply.nodes.front();
                const auto collect_from = [&](const Kid* kid) {
                    Reply entry;
                    std::vector<std::pair<int, double>> ends;
                    if (kid != nullptr) {
                        ends_of(search, reply, *kid, 1.0, false, ends, &entry.terminal);
                    } else {
                        ends_of_node(search, reply, 0, 1.0, false, ends, &entry.terminal);
                    }
                    for (const auto& end : ends) {
                        entry.ends.emplace_back(*reply.nodes[static_cast<std::size_t>(end.first)].game, end.second);
                    }
                    replies.push_back(std::move(entry));
                };
                if (config.ply2_opp_k > 1 && reply_weight >= config.ply2_opp_min_w && root.kids.size() >= 2) {
                    std::vector<std::pair<double, const Kid*>> order;
                    for (const Kid& kid : root.kids) {
                        order.emplace_back(kid_value(reply, kid)[static_cast<std::size_t>(opponent)], &kid);
                    }
                    std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                    for (std::size_t r = 0; r < order.size() && static_cast<int>(replies.size()) < config.ply2_opp_k; ++r) {
                        if (r > 0 && config.ply2_opp_gap > 0.0 && order[r].first < order.front().first - config.ply2_opp_gap) {
                            break;
                        }
                        collect_from(order[r].second);
                    }
                } else {
                    collect_from(nullptr);
                }
            }
            for (Reply& reply : replies) {
                const int alt = static_cast<int>(search.alts.size());
                search.alts.push_back({group, reply.terminal});
                search.groups[static_cast<std::size_t>(group)].alts.push_back(alt);
                const Target target{0, search.refines[static_cast<std::size_t>(record)].leaf, record, alt};
                for (auto& [game, weight] : reply.ends) {
                    walk(search, std::move(game), weight, 1, target, TurnStage::ply2_value, Walk::second, opponent_turn,
                         reply_weight);
                }
            }
        }
        // The replies' positions were read above: only the second turns' trees are kept beyond the own tree.
        for (int t = 1; t < search.reply_end; ++t) {
            Tree& reply = search.trees[static_cast<std::size_t>(t)];
            reply.nodes.clear();
            reply.seen.clear();
        }
        begin_plan(search, Phase::ply2_plan, static_cast<int>(before), static_cast<int>(search.trees.size()));
    }

    void finish_second(Search& search) const {
        const auto seat = static_cast<std::size_t>(search.seat);
        for (int t = search.reply_end; t < static_cast<int>(search.trees.size()); ++t) {
            Tree& second = search.trees[static_cast<std::size_t>(t)];
            const Values value = node_value(second, 0);
            add_scaled(search.alts[static_cast<std::size_t>(second.alt)].value, value, second.weight);
        }
        for (const Group& group : search.groups) {
            if (group.alts.empty()) {
                continue;
            }
            const Alt* worst = &search.alts[static_cast<std::size_t>(group.alts.front())];
            for (const int alt : group.alts) {
                const Alt& other = search.alts[static_cast<std::size_t>(alt)];
                if (other.value[seat] < worst->value[seat]) {
                    worst = &other;
                }
            }
            add_scaled(search.refines[static_cast<std::size_t>(group.refine)].value, worst->value, group.weight);
        }
        const PlanNode& root = search.trees.front().nodes.front();
        std::vector<int> chosen = search.checked;
        for (const int k : chosen) {
            search.q[static_cast<std::size_t>(k)] = line_value(search, root.kids[static_cast<std::size_t>(k)])[seat];
        }
        std::stable_sort(chosen.begin(), chosen.end(), [&](int a, int b) {
            return search.q[static_cast<std::size_t>(a)] > search.q[static_cast<std::size_t>(b)];
        });
        if (config.ply2_keep_all) {
            for (const int k : search.alive) {
                if (std::find(chosen.begin(), chosen.end(), k) == chosen.end()) {
                    chosen.push_back(k);
                }
            }
        }
        search.alive = chosen;
        search.checked = chosen;
        drop_plans(search);
        open_playoff(search);
    }

    // -------------------------------------------------------------- play-outs

    void open_playoff(Search& search) const {
        const double best = search.q[static_cast<std::size_t>(search.alive.front())];
        std::vector<int> in;
        for (const int k : search.alive) {
            if (static_cast<int>(in.size()) >= config.finalists || search.q[static_cast<std::size_t>(k)] < best - config.gap) {
                break;
            }
            in.push_back(k);
        }
        if (in.size() < 2 || config.rounds <= 0 || config.samples <= 0) {
            decide(search, search.alive.front(), best);
            return;
        }
        search.alive = in;
        search.round = 0;
        search.incumbent = in.front();
        start_round(search);
    }

    Stream& stream_of(Rollout& rollout, ChanceKind kind) const {
        if (!config.streams) {
            return rollout.own;
        }
        return kind == ChanceKind::dice ? rollout.dice : kind == ChanceKind::card ? rollout.cards : rollout.theft;
    }

    void start_round(Search& search) const {
        search.rollouts.clear();
        const Tree& tree = search.trees.front();
        const PlanNode& root = tree.nodes.front();
        const auto seat = static_cast<std::size_t>(search.seat);
        const int n = config.samples << search.round;
        std::vector<std::uint64_t> seeds(static_cast<std::size_t>(n));
        for (std::uint64_t& seed : seeds) {
            seed = search.random.next();
        }
        search.rollouts.reserve(search.alive.size() * static_cast<std::size_t>(n));
        for (const int k : search.alive) {
            for (int s = 0; s < n; ++s) {
                Rollout rollout(k, s, *root.game);
                const std::uint64_t seed = seeds[static_cast<std::size_t>(s)];
                rollout.dice.state = seed ^ 0x2dd79a409a716c17ULL;
                rollout.cards.state = seed ^ 0x1cb875d064a0ba11ULL;
                rollout.theft.state = seed ^ 0xe133ab27fc80150dULL;
                rollout.own.state = seed;
                rollout.other.state = seed ^ 0x7a2b5c8d1e3f4a9bULL;
                rollout.own_turn = search.started_post_roll ? search.own_turn : -1;
                // The action's best line to where it stops, chance within the turn drawn by this play-out.
                const Kid* kid = &root.kids[static_cast<std::size_t>(k)];
                int leaf = -1;
                while (true) {
                    if (kid->kind == 0) {
                        rollout.done = true;
                        rollout.raw = kid->terminal[seat];
                        break;
                    }
                    int id = kid->node;
                    if (kid->kind == 2) {
                        const double u = stream_of(rollout, kid->chance).uniform();
                        double reached = 0.0;
                        const Drawn* drawn = &kid->outcomes.back();
                        for (const Drawn& outcome : kid->outcomes) {
                            reached += outcome.probability;
                            if (u < reached) {
                                drawn = &outcome;
                                break;
                            }
                        }
                        id = drawn->node;
                        if (kid->chance == ChanceKind::dice) {
                            rollout.rolled.push_back(static_cast<std::uint8_t>(drawn->code));
                        }
                    }
                    const PlanNode& node = tree.nodes[static_cast<std::size_t>(id)];
                    if (node.kids.empty()) {
                        leaf = id;
                        break;
                    }
                    kid = best_refined_kid(search, node);
                }
                if (!rollout.done) {
                    rollout.game = search.tracker.has_value() && config.worlds > 1
                        ? deal_at(search, leaf, (search.dealt + s) % config.worlds)
                        : *tree.nodes[static_cast<std::size_t>(leaf)].game;
                    int lead = 0;
                    for (const PlayerState& player : rollout.game.players()) {
                        lead = std::max(lead, player.actual_victory_points);
                    }
                    const bool close = rollout.game.victory_points_to_win() - lead <= config.end_reach;
                    rollout.stop_turn = rollout.game.num_turns() + (close ? config.end_turns : config.turns);
                }
                search.rollouts.push_back(std::move(rollout));
                ++search.stats.playouts;
            }
        }
        search.dealt += n;
        search.phase = Phase::rollouts;
        next_wave(search);
    }

    /** The play-outs that still run step once more, or the round ends. */
    void next_wave(Search& search) const {
        search.work.clear();
        search.cursor = 0;
        for (std::size_t i = 0; i < search.rollouts.size(); ++i) {
            if (!search.rollouts[i].done) {
                search.work.emplace_back(static_cast<int>(i), 0);
            }
        }
        if (search.work.empty()) {
            end_round(search);
        }
    }

    void finish_rollout(Search& search, Rollout& rollout, double raw) const {
        (void)search;
        rollout.raw = raw;
        rollout.done = true;
        rollout.wait = Wait::none;
    }

    /** Play `action` in a play-out: a chance action draws from its stream, and with the luck correction waits for its outcomes' values. */
    void play(Search& search, Rollout& rollout, const Action& action) const {
        const std::vector<Outcome> outcomes = chance_outcomes(rollout.game, action);
        ++search.stats.positions;
        if (outcomes.empty()) {
            rollout.game.execute(action);
            return;
        }
        // One draw per chance action, whatever it can come to: the streams stay in step.
        const double u = stream_of(rollout, chance_kind(action)).uniform();
        std::size_t drawn = outcomes.size() - 1;
        double reached = 0.0;
        for (std::size_t j = 0; j < outcomes.size(); ++j) {
            reached += outcomes[j].probability;
            if (u < reached) {
                drawn = j;
                break;
            }
        }
        if (action.type == ActionType::roll) {
            rollout.rolled.push_back(static_cast<std::uint8_t>(outcomes[drawn].code));
        }
        if (config.control && outcomes.size() > 1) {
            rollout.pending = action;
            rollout.outcomes = outcomes;
            rollout.drawn = drawn;
            rollout.wait = Wait::control;
            return;
        }
        execute_outcome(rollout.game, action, outcomes[drawn].code);
    }

    /** Step a play-out to its next decision, its end, or a chance action awaiting its outcomes' values. */
    void advance_rollout(Search& search, Rollout& rollout) const {
        const int seat = search.seat;
        while (!rollout.done && rollout.wait == Wait::none) {
            const int winner = winner_seat(rollout.game);
            if (winner >= 0) {
                finish_rollout(search, rollout, winner == seat ? 1.0 : 0.0);
                return;
            }
            const std::vector<std::uint32_t> legal = legal_of(rollout.game);
            if (legal.empty()) {
                finish_rollout(search, rollout, 0.5);
                return;
            }
            if (legal.size() == 1) {
                play(search, rollout, codec->decode(rollout.game, legal.front()));
                continue;
            }
            const Game& game = rollout.game;
            if (config.end_own && rollout.own_turn >= 0 && game.num_turns() == rollout.own_turn &&
                game.current_player_index() == seat && game.current_prompt() == ActionPrompt::play_turn &&
                game.players()[static_cast<std::size_t>(seat)].has_rolled && has_end_turn(game)) {
                const Action pass = end_turn_action(game);  // the plan chose this turn: it ends here
                play(search, rollout, pass);
                continue;
            }
            rollout.wait = game.num_turns() >= rollout.stop_turn ? Wait::value : Wait::move;
        }
    }

    void close_control(Rollout& rollout) const {
        rollout.correction += rollout.control_drawn - rollout.control_mean;
        execute_outcome(rollout.game, *rollout.pending, rollout.outcomes[rollout.drawn].code);
        rollout.pending.reset();
        rollout.outcomes.clear();
        rollout.wait = Wait::none;
    }

    /** Issue what play-out `index` needs next. */
    void issue_rollout(Search& search, int index) const {
        Rollout& rollout = search.rollouts[static_cast<std::size_t>(index)];
        const int seat = search.seat;
        while (!rollout.done) {
            if (rollout.wait == Wait::none) {
                advance_rollout(search, rollout);
                if (rollout.done) {
                    return;
                }
            }
            if (rollout.wait != Wait::control) {
                Request request;
                request.game = &rollout.game;
                request.want = rollout.wait == Wait::move ? Want::move : Want::value;
                request.stage = rollout.wait == Wait::move ? TurnStage::playout : TurnStage::playout_value;
                request.a = index;
                count(search, request.stage);
                search.queue.push_back(std::move(request));
                return;
            }
            // The luck correction: every outcome where it next needs a decision.
            rollout.control_mean = 0.0;
            rollout.control_drawn = 0.0;
            rollout.control_waiting = 0;
            for (std::size_t j = 0; j < rollout.outcomes.size(); ++j) {
                auto next = std::make_unique<Game>(rollout.game);
                execute_outcome(*next, *rollout.pending, rollout.outcomes[j].code);
                ++search.stats.positions;
                int winner = winner_seat(*next);
                bool forced_chance = false;
                for (int guard = 0; winner < 0 && guard < 256; ++guard) {
                    const std::vector<std::uint32_t> legal = legal_of(*next);
                    if (legal.size() != 1) {
                        break;
                    }
                    const Action action = codec->decode(*next, legal.front());
                    if (!chance_outcomes(*next, action).empty()) {
                        forced_chance = true;
                        break;
                    }
                    next->execute(action);
                    winner = winner_seat(*next);
                }
                if (winner >= 0) {
                    const double value = winner == seat ? 1.0 : 0.0;
                    rollout.control_mean += rollout.outcomes[j].probability * value;
                    if (j == rollout.drawn) {
                        rollout.control_drawn = value;
                    }
                    continue;
                }
                search.stats.forced_chance_values += forced_chance;
                Request request;
                request.owned = std::move(next);
                request.game = request.owned.get();
                request.want = Want::control;
                request.stage = TurnStage::control;
                request.a = index;
                request.b = static_cast<int>(j);
                count(search, request.stage);
                search.queue.push_back(std::move(request));
                ++rollout.control_waiting;
            }
            if (rollout.control_waiting > 0) {
                return;
            }
            close_control(rollout);  // every outcome ends the game: no network needed
        }
    }

    void end_round(Search& search) const {
        for (const Rollout& rollout : search.rollouts) {
            search.results[static_cast<std::size_t>(rollout.first)].push_back(rollout.raw - rollout.correction);
            search.raw[static_cast<std::size_t>(rollout.first)].push_back(rollout.raw);
            if (search.round == 0) {
                search.dice[static_cast<std::size_t>(rollout.first)].push_back(rollout.rolled);
            }
        }
        search.rollouts.clear();
        const auto mean = [&](int k) {
            const auto& values = search.results[static_cast<std::size_t>(k)];
            return std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
        };
        const auto score = [&](int k) {
            return (1.0 - config.blend) * search.q[static_cast<std::size_t>(k)] + config.blend * mean(k);
        };
        std::stable_sort(search.alive.begin(), search.alive.end(), [&](int a, int b) { return score(a) > score(b); });
        const int leader = search.alive.front();
        const auto& lead = search.results[static_cast<std::size_t>(leader)];
        const bool defend = config.anchor_se > 0.0 && search.incumbent >= 0;
        std::vector<int> keep{leader};
        for (std::size_t j = 1; j < search.alive.size(); ++j) {
            const int k = search.alive[j];
            if (defend && k == search.incumbent) {
                keep.push_back(k);
                continue;
            }
            const auto& mine = search.results[static_cast<std::size_t>(k)];
            const std::size_t n = std::min(lead.size(), mine.size());
            double total = 0.0;
            double squares = 0.0;
            for (std::size_t s = 0; s < n; ++s) {
                const double d = lead[s] - mine[s];
                total += d;
                squares += d * d;
            }
            const double gap = total / static_cast<double>(n);
            const double variance = std::max(0.0, squares / static_cast<double>(n) - gap * gap);
            const double se = std::sqrt(variance / static_cast<double>(n)) + 1e-9;
            if (!(n >= 8 && gap > 0.0 && gap > config.stop_z * se)) {  // not clearly worse on the same luck
                keep.push_back(k);
            }
        }
        ++search.round;
        if (keep.size() < 2 || search.round >= config.rounds) {
            int pick = leader;
            if (defend) {
                // The earlier choice stands unless a rival's paired gain clears its own standard error.
                pick = search.incumbent;
                double best_gain = 0.0;
                for (const int k : search.alive) {
                    if (k == search.incumbent) {
                        continue;
                    }
                    const auto [gain, se, n] = paired(search, k);
                    if (n < 2) {
                        continue;
                    }
                    const double adjusted = gain - config.anchor_se * se;
                    if (adjusted > best_gain) {
                        best_gain = adjusted;
                        pick = k;
                    }
                }
                for (const int k : search.alive) {
                    search.q[static_cast<std::size_t>(k)] = std::clamp(mean(k), 0.000001, 0.999999);
                }
            } else {
                std::vector<double> scores;
                for (const int k : search.alive) {
                    scores.push_back(std::clamp(score(k), 0.0, 1.0));
                }
                for (std::size_t j = 0; j < search.alive.size(); ++j) {
                    search.q[static_cast<std::size_t>(search.alive[j])] = scores[j];
                }
            }
            search.checked = search.alive;
            decide(search, pick, search.q[static_cast<std::size_t>(pick)]);
            return;
        }
        const std::size_t next_keep = std::max<std::size_t>(2, (keep.size() + 1) / 2);
        if (keep.size() > next_keep) {
            const bool had = defend && std::find(keep.begin(), keep.end(), search.incumbent) != keep.end();
            keep.resize(next_keep);
            if (had && std::find(keep.begin(), keep.end(), search.incumbent) == keep.end()) {
                keep.back() = search.incumbent;
            }
        }
        search.alive = keep;
        start_round(search);
    }

    /** A candidate's mean gain over the action chosen before the play-outs on the futures they share, its standard error and their number. */
    static std::tuple<double, double, std::size_t> paired(const Search& search, int k) {
        if (search.incumbent < 0) {
            return {0.0, 0.0, 0};
        }
        const auto& kept = search.results[static_cast<std::size_t>(search.incumbent)];
        const auto& mine = search.results[static_cast<std::size_t>(k)];
        const std::size_t n = std::min(kept.size(), mine.size());
        if (n < 2) {
            return {0.0, 0.0, n};
        }
        double total = 0.0;
        double squares = 0.0;
        for (std::size_t s = 0; s < n; ++s) {
            const double d = mine[s] - kept[s];
            total += d;
            squares += d * d;
        }
        const double count = static_cast<double>(n);
        return {total / count, std::sqrt(std::max(0.0, squares - total * total / count) / (count * (count - 1.0))), n};
    }

    // ------------------------------------------------------------ the rounds' rows

    /** Issue up to `quota` requests of the round into the queue. */
    void produce(Search& search, std::size_t quota) const {
        while (search.queue.size() < quota && search.cursor < search.work.size()) {
            const auto [a, b] = search.work[search.cursor++];
            switch (search.phase) {
                case Phase::plan:
                case Phase::reply_plan:
                case Phase::ply2_plan: {
                    Request request;
                    request.game = search.trees[static_cast<std::size_t>(a)].nodes[static_cast<std::size_t>(b)].game.get();
                    request.want = Want::expand;
                    request.stage = search.phase == Phase::plan ? TurnStage::plan
                        : search.phase == Phase::reply_plan ? TurnStage::reply : TurnStage::ply2;
                    request.a = a;
                    request.b = b;
                    count(search, request.stage);
                    search.queue.push_back(std::move(request));
                    break;
                }
                case Phase::leaves:
                case Phase::reply_leaves:
                case Phase::ply2_leaves: {
                    Tree& tree = search.trees[static_cast<std::size_t>(a)];
                    const TurnStage stage = search.phase == Phase::leaves ? TurnStage::plan_value
                        : search.phase == Phase::reply_leaves ? TurnStage::reply_value : TurnStage::ply2_value;
                    PlanNode& node = tree.nodes[static_cast<std::size_t>(b)];
                    Game game = *node.game;
                    if (a != 0) {
                        // A reply's line end is read once more if a second turn follows it; a second turn's never.
                        const bool kept = search.phase == Phase::reply_leaves && config.ply2_plans >= 2;
                        if (!kept) {
                            node.game.reset();
                        }
                    }
                    walk(search, std::move(game), 1.0, 1, Target{a, b, -1, -1}, stage, Walk::plain, -1, 1.0);
                    break;
                }
                case Phase::rollouts:
                    issue_rollout(search, a);
                    break;
                case Phase::finished:
                    break;
            }
        }
    }

    /** The round is answered: the next one, or the choice. */
    void advance(Search& search) const {
        ++search.stats.rounds;
        switch (search.phase) {
            case Phase::plan:
            case Phase::reply_plan:
            case Phase::ply2_plan:
                close_depth(search);
                break;
            case Phase::leaves:
                after_leaves(search);
                break;
            case Phase::reply_leaves:
                finish_replies(search);
                break;
            case Phase::ply2_leaves:
                finish_second(search);
                break;
            case Phase::rollouts:
                next_wave(search);
                break;
            case Phase::finished:
                search.done = true;
                break;
        }
    }

    /** Bring a search to its next requests (or its choice). */
    void step(Search& search, std::size_t quota) const {
        while (!search.done) {
            produce(search, quota);
            if (!search.queue.empty() || search.in_flight > 0) {
                return;
            }
            advance(search);
        }
    }

    void resolve(Search& search, Request& request, std::span<const float> logits, std::span<const float> values) const {
        const Game& game = *request.game;
        const int to_play = game.current_player_index();
        Values absolute{};
        for (int slot = 0; slot < search.players; ++slot) {
            absolute[static_cast<std::size_t>((to_play + slot) % search.players)] =
                std::clamp(static_cast<double>(values[static_cast<std::size_t>(slot)]), 0.0, 1.0);
        }
        const auto seat = static_cast<std::size_t>(search.seat);
        switch (request.want) {
            case Want::expand:
                expand(search, request.a, request.b, logits);
                break;
            case Want::term:
                add_scaled(slot_of(search, request.target), absolute, request.weight);
                break;
            case Want::move: {
                Rollout& rollout = search.rollouts[static_cast<std::size_t>(request.a)];
                const auto scored = ranked(rollout.game, logits, nullptr);
                std::uint32_t pick = scored.front().second;
                if (!config.greedy) {
                    Stream& stream = to_play == search.seat ? rollout.own : rollout.other;
                    const double u = stream.uniform();
                    double reached = 0.0;
                    pick = scored.back().second;
                    for (const auto& [logp, action] : scored) {
                        reached += std::exp(logp);
                        if (u < reached) {
                            pick = action;
                            break;
                        }
                    }
                }
                rollout.wait = Wait::none;
                play(search, rollout, codec->decode(rollout.game, pick));
                break;
            }
            case Want::value: {
                Rollout& rollout = search.rollouts[static_cast<std::size_t>(request.a)];
                finish_rollout(search, rollout, absolute[seat]);
                break;
            }
            case Want::control: {
                Rollout& rollout = search.rollouts[static_cast<std::size_t>(request.a)];
                const auto j = static_cast<std::size_t>(request.b);
                rollout.control_mean += rollout.outcomes[j].probability * absolute[seat];
                if (j == rollout.drawn) {
                    rollout.control_drawn = absolute[seat];
                }
                if (--rollout.control_waiting == 0) {
                    close_control(rollout);
                }
                break;
            }
        }
    }

    // ---------------------------------------------------------- collect/apply

    std::size_t stride() const noexcept { return codec->size() + static_cast<std::size_t>(config.max_players); }

    /** Encode the slots from `begin` on, look their rows up and write the rows the network still has to evaluate. */
    void plan(std::size_t begin, std::span<float> observations, std::span<std::int64_t> ids) {
        const std::size_t width = encoder->size();
        const std::size_t actions = codec->size();
        const std::size_t count = chunk.size() - begin;
        if (scratch.size() < count * width) {
            scratch.resize(count * width);
        }
        if (cache != nullptr && held.size() < chunk.size() * stride()) {
            held.resize(chunk.size() * stride());
        }
        const std::uint64_t stamp = cache != nullptr ? cache->stamps(count) : 0;
        workers->run(count, [&](std::size_t i) {
            Slot& slot = chunk[begin + i];
            const Game& game = *slot.request.game;
            const std::span<float> row = std::span<float>(scratch).subspan(i * width, width);
            encoder->encode(game, game.current_player_index(), row);
            slot.source = 0;
            if (cache != nullptr) {
                slot.key = EvalCache::key(row);
                const std::span<float> outputs = std::span<float>(held).subspan((begin + i) * stride(), stride());
                if (cache->find(slot.key, generation, outputs.first(actions), outputs.subspan(actions), stamp + i)) {
                    slot.source = kNone;
                }
            }
        });
        const std::size_t mask = index.size() - 1;
        for (std::size_t i = 0; i < count; ++i) {
            Slot& slot = chunk[begin + i];
            if (slot.source == kNone) {
                ++hits;
                continue;
            }
            if (cache != nullptr) {
                std::size_t at = slot.key.lo & mask;
                while (index[at] != kNone && chunk[index[at]].key != slot.key) {
                    at = (at + 1) & mask;
                }
                if (index[at] != kNone) {
                    slot.source = chunk[index[at]].source;
                    ++repeats;
                    continue;
                }
                index[at] = static_cast<std::uint32_t>(begin + i);
            }
            const std::size_t row = rows.size();
            slot.source = static_cast<std::uint32_t>(row);
            rows.push_back(static_cast<std::uint32_t>(begin + i));
            std::memcpy(observations.data() + row * width, scratch.data() + i * width, width * sizeof(float));
            ids[row] = slot.search->id;
        }
    }

    std::size_t collect(std::span<float> observations, std::span<std::int64_t> ids) {
        if (collected) {
            throw std::logic_error("apply (or cancel) the last collect before collecting again");
        }
        const std::size_t capacity = ids.size();
        if (observations.size() < capacity * encoder->size()) {
            throw std::invalid_argument("observation buffer is smaller than ids.size() rows");
        }
        if (capacity == 0) {
            return 0;
        }
        while (true) {
            chunk.clear();
            rows.clear();
            hits = 0;
            repeats = 0;
            generation = cache != nullptr ? cache->generation() : 0;
            index.assign(std::bit_ceil(2 * kChunkFactor * capacity), kNone);
            try {
                while (rows.size() < capacity && chunk.size() < kChunkFactor * capacity) {
                    std::vector<Search*> active;
                    for (auto& [id, search] : searches) {
                        if (!search->done) {
                            active.push_back(search.get());
                        }
                    }
                    if (active.empty()) {
                        break;
                    }
                    std::vector<std::size_t> lanes(active.size());
                    for (std::size_t i = 0; i < active.size(); ++i) {
                        lanes[i] = active[i]->lane;
                    }
                    workers->run(active.size(), [&](std::size_t i) { step(*active[i], capacity); }, &lanes);
                    // Every search gets a share of the room, then the rest goes in order.
                    const std::size_t room = std::min(capacity - rows.size(), kChunkFactor * capacity - chunk.size());
                    const std::size_t begin = chunk.size();
                    std::size_t waiting = 0;
                    for (const Search* search : active) {
                        waiting += !search->queue.empty();
                    }
                    if (waiting == 0) {
                        break;  // every search is done, or waits for rows already in this batch
                    }
                    const std::size_t share = std::max<std::size_t>(1, room / waiting);
                    for (int pass = 0; pass < 2; ++pass) {
                        for (Search* search : active) {
                            std::size_t take = pass == 0 ? share : room;
                            while (take-- > 0 && chunk.size() - begin < room && !search->queue.empty()) {
                                chunk.push_back({search, std::move(search->queue.front()), {}, 0});
                                search->queue.pop_front();
                                ++search->in_flight;
                            }
                        }
                    }
                    plan(begin, observations, ids);
                }
            } catch (...) {
                cancel();
                throw;
            }
            if (chunk.empty()) {
                return 0;
            }
            if (!rows.empty()) {
                collected = true;
                return rows.size();
            }
            apply({}, {});  // every request had its outputs already: answered here, and on to the next
        }
    }

    void cancel() {
        for (auto slot = chunk.rbegin(); slot != chunk.rend(); ++slot) {
            slot->search->queue.push_front(std::move(slot->request));
            --slot->search->in_flight;
        }
        chunk.clear();
        rows.clear();
        collected = false;
    }

    void apply(std::span<const float> logits, std::span<const float> values) {
        const std::size_t actions = codec->size();
        const auto players = static_cast<std::size_t>(config.max_players);
        if (logits.size() != rows.size() * actions || values.size() != rows.size() * players) {
            throw std::invalid_argument("apply needs action_size() logits and max_players() values per collected row");
        }
        if (cache != nullptr && hits > 0 && cache->generation() != generation) {
            throw std::logic_error("the evaluation cache was cleared while a batch held outputs from it: cancel it");
        }
        for (std::size_t row = 0; row < rows.size(); ++row) {
            const auto seats = static_cast<std::size_t>(chunk[rows[row]].search->players);
            for (std::size_t slot = 0; slot < seats; ++slot) {
                if (!std::isfinite(values[row * players + slot])) {
                    throw std::invalid_argument("values must be finite (row " + std::to_string(row) + ")");
                }
            }
        }
        // A search's requests are answered in the order it made them, each search by one thread.
        std::vector<Search*> owners;
        std::vector<std::vector<std::uint32_t>> slots_of;
        std::unordered_map<Search*, std::size_t> owner_of;
        for (std::uint32_t i = 0; i < chunk.size(); ++i) {
            const auto [it, fresh] = owner_of.try_emplace(chunk[i].search, owners.size());
            if (fresh) {
                owners.push_back(chunk[i].search);
                slots_of.emplace_back();
            }
            slots_of[it->second].push_back(i);
        }
        std::vector<std::size_t> lanes(owners.size());
        for (std::size_t i = 0; i < owners.size(); ++i) {
            lanes[i] = owners[i]->lane;
        }
        const std::uint64_t stamp = cache != nullptr ? cache->stamps(rows.size()) : 0;
        workers->run(
            owners.size(),
            [&](std::size_t task) {
                Search& search = *owners[task];
                for (const std::uint32_t i : slots_of[task]) {
                    Slot& slot = chunk[i];
                    std::span<const float> own_logits;
                    std::span<const float> own_values;
                    if (slot.source == kNone) {
                        const std::span<const float> outputs = std::span<const float>(held).subspan(i * stride(), stride());
                        own_logits = outputs.first(actions);
                        own_values = outputs.subspan(actions);
                    } else {
                        own_logits = logits.subspan(slot.source * actions, actions);
                        own_values = values.subspan(slot.source * players, players);
                        if (rows[slot.source] == i) {
                            ++search.stats.sent[static_cast<std::size_t>(slot.request.stage)];
                        }
                    }
                    resolve(search, slot.request, own_logits, own_values);
                    --search.in_flight;
                }
            },
            &lanes);
        if (cache != nullptr) {
            workers->run(rows.size(), [&](std::size_t row) {
                cache->store(
                    chunk[rows[row]].key, generation, logits.subspan(row * actions, actions),
                    values.subspan(row * players, players), stamp + row);
            });
            cache->count(chunk.size(), hits, repeats);
        }
        chunk.clear();
        rows.clear();
        collected = false;
    }
};

TurnSearchPool::TurnSearchPool(
    std::shared_ptr<const ActionCodec> codec, std::shared_ptr<const ObservationEncoder> encoder, TurnSearchConfig config)
    : impl_(std::make_unique<Impl>(std::move(codec), std::move(encoder), config)) {}

TurnSearchPool::~TurnSearchPool() = default;
TurnSearchPool::TurnSearchPool(TurnSearchPool&&) noexcept = default;
TurnSearchPool& TurnSearchPool::operator=(TurnSearchPool&&) noexcept = default;

const TurnSearchConfig& TurnSearchPool::config() const noexcept { return impl_->config; }
std::size_t TurnSearchPool::observation_size() const noexcept { return impl_->encoder->size(); }
std::size_t TurnSearchPool::action_size() const noexcept { return impl_->codec->size(); }
int TurnSearchPool::max_players() const noexcept { return impl_->config.max_players; }

std::int64_t TurnSearchPool::add(
    const Game& game, std::uint64_t seed, const HandTracker* tracker, std::optional<TrackerMode> deal) {
    const TurnSearchConfig& config = impl_->config;
    const int players = static_cast<int>(game.colors().size());
    if (players != 2) {
        throw std::invalid_argument("the whole-turn search plays two-player games");
    }
    if (players > config.max_players) {
        throw std::invalid_argument("the game has more seats than max_players");
    }
    auto search = std::make_unique<Search>();
    search->id = impl_->next_id;
    std::vector<std::size_t> load(impl_->workers->threads());
    for (const auto& [id, other] : impl_->searches) {
        if (!other->done) {
            ++load[other->lane];
        }
    }
    search->lane = static_cast<std::size_t>(std::min_element(load.begin(), load.end()) - load.begin());
    search->stats.lane = static_cast<std::uint32_t>(search->lane);
    search->players = players;
    search->seat = game.current_player_index();
    search->random.state = seed;
    search->world_seed = search->random.next();
    search->deal = deal;
    if (game.winning_color().has_value()) {
        search->done = true;
        impl_->searches.emplace(impl_->next_id, std::move(search));
        return impl_->next_id++;
    }
    search->root_mask.assign(impl_->codec->size(), 0);
    impl_->codec->mask(game, search->root_mask);
    // The plan's world: the game as given, or a deal of what the seat has not seen.
    Game world = game;
    if (tracker != nullptr) {
        if (tracker->observer() != search->seat) {
            throw std::invalid_argument("the tracker must follow the player to move");
        }
        search->tracker = *tracker;
        const auto offers_all = [&](const Game& candidate) {
            std::vector<std::uint8_t> mask(impl_->codec->size());
            impl_->codec->mask(candidate, mask);
            for (std::size_t i = 0; i < mask.size(); ++i) {
                if (search->root_mask[i] != 0 && mask[i] == 0) {
                    return false;
                }
            }
            return true;
        };
        std::mt19937_64 rng(mix(search->world_seed, 1));
        world = sample_world(game, *tracker, rng, deal);
        for (int attempt = 1; attempt < kWorldAttempts && !offers_all(world); ++attempt) {
            world = sample_world(game, *tracker, rng, deal);
        }
    }
    std::vector<std::uint32_t> legal = impl_->legal_of(world);
    std::erase_if(legal, [&](std::uint32_t i) { return search->root_mask[i] == 0; });
    if (legal.empty()) {
        throw std::invalid_argument("the dealt world allows none of the real legal actions");
    }
    search->own_turn = world.num_turns();
    search->started_post_roll = !world.is_initial_build_phase() && world.current_turn_index() == search->seat &&
                                world.players()[static_cast<std::size_t>(search->seat)].has_rolled;
    const PlayerState& own = world.players()[static_cast<std::size_t>(search->seat)];
    if (legal.size() == 1) {
        search->choice = legal.front();
        search->done = true;
    } else if (config.win_reach > 0 && config.win_depth > 0 &&
               world.victory_points_to_win() - own.actual_victory_points <= config.win_reach) {
        if (const auto first = sure_win(world, config.win_depth, config.win_nodes); first.has_value()) {
            const std::size_t index = impl_->codec->index(world, world.playable_actions()[*first]);
            if (search->root_mask[index] != 0) {
                search->choice = static_cast<std::uint32_t>(index);
                search->root_value = 1.0;
                search->stats.wins_found = 1;
                search->done = true;
            }
        }
    }
    if (!search->done) {
        impl_->start_tree(*search, std::move(world), search->seat, config.depth, config.beam, config.topk, config.pmin, -1, -1, 1.0);
        impl_->begin_plan(*search, Phase::plan, 0, 1);
    }
    impl_->searches.emplace(impl_->next_id, std::move(search));
    return impl_->next_id++;
}

void TurnSearchPool::set_cache(std::shared_ptr<EvalCache> cache) {
    if (!impl_->chunk.empty()) {
        throw std::logic_error("apply (or cancel) the last collect before changing the cache");
    }
    if (cache != nullptr &&
        (cache->action_size() != impl_->codec->size() || cache->max_players() != impl_->config.max_players)) {
        throw std::invalid_argument("the cache's output sizes are not the pool's");
    }
    impl_->cache = std::move(cache);
}

std::shared_ptr<EvalCache> TurnSearchPool::cache() const noexcept { return impl_->cache; }

std::size_t TurnSearchPool::collect(std::span<float> observations, std::span<std::int64_t> ids) {
    return impl_->collect(observations, ids);
}

void TurnSearchPool::apply(std::span<const float> logits, std::span<const float> values) {
    impl_->apply(logits, values);
}

void TurnSearchPool::cancel() { impl_->cancel(); }

std::size_t TurnSearchPool::pending() const noexcept { return impl_->collected ? impl_->rows.size() : 0; }

const Game& TurnSearchPool::pending_game(std::size_t row) const {
    if (!impl_->collected || row >= impl_->rows.size()) {
        throw std::out_of_range("no pending row with this index");
    }
    return *impl_->chunk[impl_->rows[row]].request.game;
}

bool TurnSearchPool::contains(std::int64_t id) const { return impl_->searches.contains(id); }

std::vector<std::int64_t> TurnSearchPool::ids() const {
    std::vector<std::int64_t> result;
    for (const auto& [id, search] : impl_->searches) {
        result.push_back(id);
    }
    return result;
}

std::size_t TurnSearchPool::size() const noexcept { return impl_->searches.size(); }
bool TurnSearchPool::done(std::int64_t id) const { return impl_->find(id).done; }

std::size_t TurnSearchPool::select(std::int64_t id) const {
    const Search& search = impl_->find(id);
    if (!search.done || !search.choice.has_value()) {
        throw std::logic_error(search.done ? "a finished game has no action to play" : "the search is not done");
    }
    return *search.choice;
}

double TurnSearchPool::value(std::int64_t id) const { return impl_->find(id).root_value; }

std::vector<TurnMove> TurnSearchPool::moves(std::int64_t id) const {
    const Search& search = impl_->find(id);
    std::vector<TurnMove> result;
    if (!search.done) {
        return result;
    }
    for (const int k : search.checked) {
        const auto index = static_cast<std::size_t>(k);
        TurnMove move;
        move.action = search.kid_actions[index];
        move.value = search.q[index];
        const auto& values = search.results[index];
        move.playouts = static_cast<int>(values.size());
        if (!values.empty()) {
            move.playout_mean = std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(values.size());
            if (k != search.incumbent) {
                const auto [gain, se, n] = Impl::paired(search, k);
                move.gain = gain;
                move.gain_se = se;
            }
        }
        result.push_back(move);
    }
    return result;
}

void TurnSearchPool::playout_results(std::int64_t id, std::vector<double>& results, std::vector<double>& raw) const {
    const Search& search = impl_->find(id);
    results.clear();
    raw.clear();
    if (!search.done) {
        return;
    }
    for (const int k : search.checked) {
        const auto index = static_cast<std::size_t>(k);
        results.insert(results.end(), search.results[index].begin(), search.results[index].end());
        raw.insert(raw.end(), search.raw[index].begin(), search.raw[index].end());
    }
}

std::vector<int> TurnSearchPool::playout_dice(std::int64_t id, std::size_t move, std::size_t sample) const {
    const Search& search = impl_->find(id);
    if (!search.done || move >= search.checked.size()) {
        throw std::out_of_range("no such candidate");
    }
    const auto& logs = search.dice[static_cast<std::size_t>(search.checked[move])];
    if (sample >= logs.size()) {
        throw std::out_of_range("no such play-out");
    }
    return {logs[sample].begin(), logs[sample].end()};
}

TurnSearchStats TurnSearchPool::stats(std::int64_t id) const { return impl_->find(id).stats; }

void TurnSearchPool::remove(std::int64_t id) {
    const auto it = impl_->searches.find(id);
    if (it == impl_->searches.end()) {
        throw std::out_of_range("no search with this id");
    }
    if (it->second->in_flight > 0) {
        throw std::logic_error("apply (or cancel) the search's rows before removing it");
    }
    impl_->searches.erase(it);
}

}  // namespace cppanatron
