// TurnSearchPool: legal choices over many positions, exact chance expansion,
// shared luck in the play-outs, the luck correction, dealt worlds only, sure
// wins, and choices that depend on nothing but the position, tracker and seed.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "cppanatron/eval_cache.hpp"
#include "cppanatron/flat_codec.hpp"
#include "cppanatron/game.hpp"
#include "cppanatron/mcts.hpp"
#include "cppanatron/tracker.hpp"
#include "cppanatron/turn_search.hpp"

namespace {

using namespace cppanatron;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::uint64_t mix(std::uint64_t hash, std::uint64_t value) {
    hash ^= value + 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
    return hash;
}

/** A hash of everything in a position, hidden cards and dice included. */
std::uint64_t signature(const Game& game) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (const auto& [node, building] : game.board().buildings()) {
        hash = mix(hash, static_cast<std::uint64_t>(node) * 16 + static_cast<std::uint64_t>(building.color) * 2 +
                             static_cast<std::uint64_t>(building.building));
    }
    for (const auto& [edge, color] : game.board().roads()) {
        hash = mix(hash, static_cast<std::uint64_t>(edge.a) * 1000 + static_cast<std::uint64_t>(edge.b) * 8 +
                             static_cast<std::uint64_t>(color));
    }
    for (const PlayerState& player : game.players()) {
        for (std::size_t i = 0; i < 5; ++i) {
            hash = mix(hash, static_cast<std::uint64_t>(player.resources[i]) * 64 +
                                 static_cast<std::uint64_t>(player.development_cards[i]));
            hash = mix(hash, static_cast<std::uint64_t>(player.played_development_cards[i]));
        }
        hash = mix(hash, static_cast<std::uint64_t>(player.has_rolled));
    }
    const Coordinate robber = game.board().robber_coordinate();
    hash = mix(hash, static_cast<std::uint64_t>(robber.x * 49 + robber.y * 7 + robber.z + 1000));
    hash = mix(hash, static_cast<std::uint64_t>(game.current_player_index()));
    hash = mix(hash, static_cast<std::uint64_t>(game.current_prompt()));
    hash = mix(hash, static_cast<std::uint64_t>(game.num_turns()));
    hash = mix(hash, game.balanced_dice().deck);
    hash = mix(hash, game.development_cards_remaining());
    hash = mix(hash, game.playable_actions().size());
    return hash;
}

double unit(std::uint64_t hash) { return static_cast<double>(mix(hash, 12345) % 1000003) / 1000003.0; }

/** Rows that tell positions apart, so a cache keyed by them serves the right outputs. */
class SignatureEncoder final : public ObservationEncoder {
public:
    [[nodiscard]] std::size_t size() const noexcept override { return 5; }
    void encode(const Game& game, int observer, std::span<float> out) const override {
        const std::uint64_t hash = signature(game);
        for (std::size_t i = 0; i < 4; ++i) {
            out[i] = static_cast<float>((hash >> (16 * i)) & 0xffffU);
        }
        out[4] = static_cast<float>(observer);
    }
};

GameRules openhex_rules() {
    GameRules rules;
    rules.victory_points_to_win = 15;
    rules.discard_limit = 9;
    rules.friendly_robber = true;
    rules.dice_mode = DiceMode::balanced;
    return rules;
}

std::vector<Color> seats() { return {kColors.begin(), kColors.begin() + 2}; }

/** A game with a hand tracker per seat, as the eval harness keeps them. */
struct Table {
    Game game;
    std::vector<HandTracker> trackers;

    explicit Table(std::uint64_t seed, const GameRules& rules = openhex_rules())
        : game(seats(), MapType::base, seed, rules) {
        trackers.emplace_back(game, 0);
        trackers.emplace_back(game, 1);
    }

    /** By value: `action` may be one of the game's own, which executing replaces. */
    void play(Action action) {
        const Game before = game;
        game.execute(action);
        for (HandTracker& tracker : trackers) {
            tracker.observe(before, action, game);
        }
    }

    [[nodiscard]] bool decision() const {
        return !game.winning_color().has_value() && game.playable_actions().size() > 1;
    }
};

/** Random play for `steps` actions, then on to a decision; false if the game ended first. */
bool wander(Table& table, std::mt19937_64& rng, int steps) {
    for (int step = 0; step < steps || !table.decision(); ++step) {
        if (table.game.winning_color().has_value() || step > steps + 400) {
            return false;
        }
        const auto& actions = table.game.playable_actions();
        table.play(actions[rng() % actions.size()]);
    }
    return true;
}

using Evaluator = std::function<void(const Game&, std::span<float>, std::span<float>)>;

void hashed_logits(const Game& game, std::span<float> logits) {
    const std::uint64_t hash = signature(game);
    for (std::size_t i = 0; i < logits.size(); ++i) {
        logits[i] = static_cast<float>(4.0 * unit(mix(hash, i)) - 2.0);
    }
}

double strength(const Game& game, std::size_t seat) {
    const PlayerState& player = game.players()[seat];
    const int cards = std::accumulate(player.resources.begin(), player.resources.end(), 0);
    const int held = std::accumulate(player.development_cards.begin(), player.development_cards.end(), 0);
    // A card is worth 0.2 and a piece about the cards it cost, so building changes little and luck a lot.
    return 0.8 * player.victory_points + 0.2 * cards + 0.6 * held + 0.4 * static_cast<double>(player.roads.size());
}

/** A smooth win estimate from what the seats hold: the same function wherever it is asked. */
void material(const Game& game, std::span<float> logits, std::span<float> values) {
    hashed_logits(game, logits);
    const auto mover = static_cast<std::size_t>(game.current_player_index());
    const double lead = strength(game, mover) - strength(game, 1 - mover);
    const double win = 1.0 / (1.0 + std::exp(-0.7 * lead));
    values[0] = static_cast<float>(win);
    values[1] = static_cast<float>(1.0 - win);
}

void hashed(const Game& game, std::span<float> logits, std::span<float> values) {
    hashed_logits(game, logits);
    const double win = 0.1 + 0.8 * unit(mix(signature(game), 77));
    values[0] = static_cast<float>(win);
    values[1] = static_cast<float>(1.0 - win);
}

struct Counts {
    std::size_t rows{};
    std::size_t batches{};
};

Counts run(TurnSearchPool& pool, const Evaluator& evaluate, std::size_t batch = 64) {
    std::vector<float> observations(batch * pool.observation_size());
    std::vector<std::int64_t> ids(batch);
    const std::size_t width = pool.action_size();
    const auto players = static_cast<std::size_t>(pool.max_players());
    Counts counts;
    while (true) {
        const std::size_t rows = pool.collect(observations, ids);
        if (rows == 0) {
            return counts;
        }
        require(rows <= batch && pool.pending() == rows, "collect returned more rows than asked");
        std::vector<float> logits(rows * width);
        std::vector<float> values(rows * players, 0.0F);
        for (std::size_t row = 0; row < rows; ++row) {
            evaluate(
                pool.pending_game(row), std::span<float>(logits).subspan(row * width, width),
                std::span<float>(values).subspan(row * players, players));
        }
        pool.apply(logits, values);
        counts.rows += rows;
        ++counts.batches;
    }
}

std::shared_ptr<FlatActionCodec> codec() {
    static const auto shared = std::make_shared<FlatActionCodec>(2, MapType::base);
    return shared;
}

TurnSearchConfig light() {
    TurnSearchConfig config;
    config.max_players = 2;
    config.rounds = 0;
    return config;
}

/** Clairo's play-out method at a size a test can run. */
TurnSearchConfig small_playouts() {
    TurnSearchConfig config;
    config.max_players = 2;
    config.reply_plans = 3;
    config.finalists = 3;
    config.gap = 1.0;
    config.rounds = 1;
    config.samples = 6;
    config.turns = 3;
    config.end_reach = -1;
    config.blend = 1.0;
    config.greedy = true;
    config.worlds = 4;
    config.streams = true;
    config.control = true;
    config.end_own = true;
    config.anchor_se = 1.0;
    return config;
}

bool legal_index(const Game& game, std::size_t index) {
    std::vector<std::uint8_t> mask(codec()->size());
    codec()->mask(game, mask);
    return index < mask.size() && mask[index] != 0;
}

struct Outcome {
    std::size_t choice{};
    double value{};
    std::vector<TurnMove> moves;
    TurnSearchStats stats;
};

bool same(const Outcome& a, const Outcome& b) {
    if (a.choice != b.choice || a.value != b.value || a.moves.size() != b.moves.size() ||
        a.stats.requested != b.stats.requested) {
        return false;
    }
    for (std::size_t i = 0; i < a.moves.size(); ++i) {
        if (a.moves[i].action != b.moves[i].action || a.moves[i].value != b.moves[i].value ||
            a.moves[i].playout_mean != b.moves[i].playout_mean) {
            return false;
        }
    }
    return true;
}

Outcome outcome_of(const TurnSearchPool& pool, std::int64_t id) {
    return {pool.select(id), pool.value(id), pool.moves(id), pool.stats(id)};
}

Outcome search(const Game& game, const HandTracker* tracker, const TurnSearchConfig& config, std::uint64_t seed,
               const Evaluator& evaluate, std::size_t batch = 64) {
    TurnSearchPool pool(codec(), std::make_shared<SignatureEncoder>(), config);
    const std::int64_t id = pool.add(game, seed, tracker);
    run(pool, evaluate, batch);
    require(pool.done(id), "the search did not finish");
    return outcome_of(pool, id);
}

// ------------------------------------------------------------------ tests

/** Every stage on, over many random positions: the choice is one of the real game's legal actions. */
void test_choices_are_legal() {
    TurnSearchConfig full = small_playouts();
    full.reply_leaf_k = 2;
    full.ply2_plans = 2;
    full.ply2_opp_k = 2;
    full.ply2_min_w = 0.02;
    const std::array<TurnSearchConfig, 3> configs{light(), small_playouts(), full};
    int searched = 0;
    std::uint64_t second_turns = 0;
    std::uint64_t replies = 0;
    std::uint64_t playouts = 0;
    for (std::uint64_t seed = 1; seed <= 36; ++seed) {
        Table table(seed);
        std::mt19937_64 rng(seed * 7919);
        if (!wander(table, rng, static_cast<int>(seed * 11 % 260))) {
            continue;
        }
        const int seat = table.game.current_player_index();
        const TurnSearchConfig& config = configs[seed % configs.size()];
        const Outcome found = search(
            table.game, &table.trackers[static_cast<std::size_t>(seat)], config, seed, seed % 2 == 0 ? hashed : material);
        require(legal_index(table.game, found.choice), "the search chose an action the game does not offer");
        require(found.value >= 0.0 && found.value <= 1.0, "a value outside [0, 1]");
        for (const TurnMove& move : found.moves) {
            require(legal_index(table.game, move.action), "a compared action the game does not offer");
        }
        second_turns += found.stats.ply2_trees;
        replies += found.stats.reply_trees;
        playouts += found.stats.playouts;
        ++searched;
    }
    require(searched >= 25, "too few positions were searched");
    require(replies > 0 && playouts > 0 && second_turns > 0, "a stage never ran: replies, play-outs or second turns");
}

/** One position, searched alone, beside others, in batches of any size and on several threads: one outcome. */
void test_batches_and_threads_change_nothing() {
    std::vector<Table> tables;
    for (std::uint64_t seed = 101; tables.size() < 5; ++seed) {
        Table table(seed);
        std::mt19937_64 rng(seed);
        if (wander(table, rng, 60 + static_cast<int>(seed % 90))) {
            tables.push_back(std::move(table));
        }
    }
    TurnSearchConfig config = small_playouts();
    config.ply2_plans = 2;
    std::vector<Outcome> alone;
    for (std::size_t i = 0; i < tables.size(); ++i) {
        const auto seat = static_cast<std::size_t>(tables[i].game.current_player_index());
        alone.push_back(search(tables[i].game, &tables[i].trackers[seat], config, 500 + i, material));
        require(same(alone.back(), search(tables[i].game, &tables[i].trackers[seat], config, 500 + i, material, 1)),
                "a batch of one row changed a search");
    }
    for (const int threads : {1, 3}) {
        for (const std::size_t batch : {std::size_t{5}, std::size_t{256}}) {
            config.threads = threads;
            TurnSearchPool pool(codec(), std::make_shared<SignatureEncoder>(), config);
            std::vector<std::int64_t> ids;
            for (std::size_t i = 0; i < tables.size(); ++i) {
                const auto seat = static_cast<std::size_t>(tables[i].game.current_player_index());
                ids.push_back(pool.add(tables[i].game, 500 + i, &tables[i].trackers[seat]));
            }
            run(pool, material, batch);
            for (std::size_t i = 0; i < tables.size(); ++i) {
                require(same(alone[i], outcome_of(pool, ids[i])), "searching beside others changed a search");
                pool.remove(ids[i]);
            }
            require(pool.size() == 0, "removed searches are still in the pool");
        }
    }
    // Another seed is another search: the play-outs' futures come from it.
    bool differs = false;
    for (std::size_t i = 0; i < tables.size() && !differs; ++i) {
        const auto seat = static_cast<std::size_t>(tables[i].game.current_player_index());
        const Outcome other = search(tables[i].game, &tables[i].trackers[seat], config, 900 + i, material);
        differs = other.moves.size() != alone[i].moves.size() ||
                  (!other.moves.empty() && other.moves.front().playout_mean != alone[i].moves.front().playout_mean);
    }
    require(differs, "the seed changed no play-out");
}

/** The evaluation cache answers rows without changing a search, and saves rows. */
void test_cache_changes_nothing() {
    TurnSearchConfig config = small_playouts();
    config.samples = 16;
    std::uint64_t saved = 0;
    for (std::uint64_t seed = 201; seed <= 206; ++seed) {
        Table table(seed);
        std::mt19937_64 rng(seed);
        if (!wander(table, rng, 80)) {
            continue;
        }
        const auto seat = static_cast<std::size_t>(table.game.current_player_index());
        const Outcome plain = search(table.game, &table.trackers[seat], config, seed, material);
        TurnSearchPool pool(codec(), std::make_shared<SignatureEncoder>(), config);
        const auto cache = std::make_shared<EvalCache>(codec()->size(), 2, 1 << 16);
        pool.set_cache(cache);
        const std::int64_t id = pool.add(table.game, seed, &table.trackers[seat]);
        const Counts counts = run(pool, material, 32);
        const Outcome cached = outcome_of(pool, id);
        require(same(plain, cached), "the cache changed a search");
        const std::uint64_t requested = cached.stats.policy_rows() + cached.stats.value_rows();
        const std::uint64_t sent = cached.stats.policy_sent() + cached.stats.value_sent();
        require(sent == counts.rows, "rows sent and rows written differ");
        require(sent <= requested, "more rows sent than requested");
        const EvalCacheStats stats = cache->stats();
        require(stats.leaves == requested && stats.hits + stats.repeats == requested - sent,
                "the cache's counts do not add up to the search's");
        saved += requested - sent;
    }
    require(saved > 0, "the cache never saved a row");
}

/**
 * The value of ending the turn is the mean over the opponent's roll with the
 * balanced deck's own odds: with a win estimate that reads the total rolled
 * the search must return exactly that mean, and with a constant one the
 * constant (the odds sum to one).
 */
void test_roll_expansion_matches_the_deck() {
    TurnSearchConfig config = light();
    config.reply_plans = 0;
    config.finalists = 64;
    config.topk = 64;
    config.pmin = 0.0;
    config.gap = 1.0;
    config.depth = 1;
    int checked = 0;
    for (std::uint64_t seed = 301; seed <= 340 && checked < 6; ++seed) {
        Table table(seed);
        std::mt19937_64 rng(seed);
        if (!wander(table, rng, 70 + static_cast<int>(seed % 50))) {
            continue;
        }
        const Game& game = table.game;
        const auto seat = static_cast<std::size_t>(game.current_player_index());
        const PlayerState& other = game.players()[1 - seat];
        const bool passes = game.current_prompt() == ActionPrompt::play_turn && game.players()[seat].has_rolled &&
                            std::accumulate(other.development_cards.begin(), other.development_cards.end(), 0) == 0;
        if (!passes) {
            continue;
        }
        const auto pass = std::find_if(game.playable_actions().begin(), game.playable_actions().end(), [](const Action& a) {
            return a.type == ActionType::end_turn;
        });
        require(pass != game.playable_actions().end(), "no end of turn in the main phase");
        Game after = game;
        after.execute(*pass);
        const std::array<double, 11> odds = after.roll_probabilities(after.current_player_index());
        const double total = std::accumulate(odds.begin(), odds.end(), 0.0);
        require(std::abs(total - 1.0) < 1e-12, "the deck's odds do not sum to one");
        const auto& roll = after.playable_actions();
        require(roll.size() == 1 && roll.front().type == ActionType::roll, "the opponent's roll is not forced");
        const std::vector<ChanceOutcome> outcomes = action_outcomes(after, roll.front());
        double expected = 0.0;
        double listed = 0.0;
        for (const ChanceOutcome& outcome : outcomes) {
            const BalancedDice& dice = outcome.game.balanced_dice();
            const int rolled = dice.recent[static_cast<std::size_t>(dice.recent_count - 1)];
            require(std::abs(outcome.probability - odds[static_cast<std::size_t>(rolled - 2)]) < 1e-12,
                    "an outcome's probability is not the deck's");
            expected += outcome.probability * (rolled / 12.0);
            listed += outcome.probability;
        }
        require(std::abs(listed - 1.0) < 1e-12, "the outcomes' probabilities do not sum to one");
        const std::size_t pass_index = codec()->index(game, *pass);
        const auto value_of_pass = [&](const Evaluator& evaluate) {
            const Outcome found = search(game, nullptr, config, seed, evaluate);
            for (const TurnMove& move : found.moves) {
                if (move.action == pass_index) {
                    return move.value;
                }
            }
            throw std::runtime_error("ending the turn was not compared");
        };
        const int searcher = static_cast<int>(seat);
        // The searching seat's win estimate is the last total over 12, whoever is to move.
        const double by_total = value_of_pass([&](const Game& position, std::span<float> logits, std::span<float> values) {
            hashed_logits(position, logits);
            const BalancedDice& dice = position.balanced_dice();
            const double win = dice.recent[static_cast<std::size_t>(dice.recent_count - 1)] / 12.0;
            const bool own = position.current_player_index() == searcher;
            values[0] = static_cast<float>(own ? win : 1.0 - win);
            values[1] = static_cast<float>(own ? 1.0 - win : win);
        });
        require(std::abs(by_total - expected) < 1e-6, "ending the turn is not valued by the deck's odds: " +
                                                          std::to_string(by_total) + " vs " + std::to_string(expected));
        const double constant = value_of_pass([&](const Game& position, std::span<float> logits, std::span<float> values) {
            hashed_logits(position, logits);
            const bool own = position.current_player_index() == searcher;
            values[0] = own ? 0.3125F : 0.6875F;
            values[1] = own ? 0.6875F : 0.3125F;
        });
        require(std::abs(constant - 0.3125) < 1e-9, "the roll's outcomes do not weigh one in all");
        ++checked;
    }
    require(checked >= 3, "too few positions to check the roll's expansion");
}

/** With streams, play-out n of every candidate rolls the same dice. */
void test_streams_share_the_dice() {
    TurnSearchConfig config = small_playouts();
    config.samples = 12;
    config.finalists = 4;
    config.reply_plans = 4;
    config.turns = 5;
    int compared = 0;
    int unshared = 0;
    for (std::uint64_t seed = 401; seed <= 412; ++seed) {
        Table table(seed);
        std::mt19937_64 rng(seed);
        if (!wander(table, rng, 50 + static_cast<int>(seed % 100))) {
            continue;
        }
        const auto seat = static_cast<std::size_t>(table.game.current_player_index());
        for (const bool streams : {true, false}) {
            config.streams = streams;
            TurnSearchPool pool(codec(), std::make_shared<SignatureEncoder>(), config);
            const std::int64_t id = pool.add(table.game, seed, &table.trackers[seat]);
            run(pool, material);
            const std::vector<TurnMove> moves = pool.moves(id);
            if (moves.size() < 2 || moves.front().playouts == 0) {
                continue;
            }
            for (int sample = 0; sample < config.samples; ++sample) {
                const std::vector<int> first = pool.playout_dice(id, 0, static_cast<std::size_t>(sample));
                for (std::size_t move = 1; move < moves.size(); ++move) {
                    const std::vector<int> other = pool.playout_dice(id, move, static_cast<std::size_t>(sample));
                    const std::size_t shared = std::min(first.size(), other.size());
                    const bool equal = std::equal(first.begin(), first.begin() + static_cast<std::ptrdiff_t>(shared), other.begin());
                    if (streams) {
                        require(shared >= 2, "a play-out of several turns rolled fewer than two dice");
                        require(equal, "two candidates rolled different dice in the same future");
                        ++compared;
                    } else {
                        unshared += !equal;
                    }
                }
            }
            // Different futures roll different dice.
            if (streams) {
                bool varied = false;
                for (int sample = 1; sample < config.samples && !varied; ++sample) {
                    varied = pool.playout_dice(id, 0, static_cast<std::size_t>(sample)) != pool.playout_dice(id, 0, 0);
                }
                require(varied, "every future rolled the same dice");
            }
        }
    }
    require(compared >= 100, "too few play-outs compared");
    require(unshared > 0, "without streams the dice were still shared everywhere: the check shows nothing");
}

/**
 * The luck correction: its mean over many play-outs is near zero (each term
 * is an outcome's value less the mean over the outcomes), and what is left
 * of a result varies less than the result did.
 */
void test_luck_correction() {
    TurnSearchConfig config = small_playouts();
    config.samples = 96;
    config.finalists = 2;
    config.reply_plans = 2;
    config.turns = 4;
    config.worlds = 1;
    double sum = 0.0;
    double squares = 0.0;
    double raw_variance = 0.0;
    double corrected_variance = 0.0;
    std::size_t count = 0;
    int groups = 0;
    for (std::uint64_t seed = 501; seed <= 520; ++seed) {
        Table table(seed);
        std::mt19937_64 rng(seed);
        if (!wander(table, rng, 60 + static_cast<int>(seed % 80))) {
            continue;
        }
        const auto seat = static_cast<std::size_t>(table.game.current_player_index());
        TurnSearchPool pool(codec(), std::make_shared<SignatureEncoder>(), config);
        const std::int64_t id = pool.add(table.game, seed, &table.trackers[seat]);
        run(pool, material, 256);
        const std::vector<TurnMove> moves = pool.moves(id);
        std::vector<double> results;
        std::vector<double> raw;
        pool.playout_results(id, results, raw);
        if (results.empty()) {
            continue;
        }
        require(results.size() == raw.size() && results.size() == moves.size() * static_cast<std::size_t>(config.samples),
                "a candidate's play-outs are missing");
        require(pool.stats(id).requested[static_cast<std::size_t>(TurnStage::control)] > 0, "no outcome was valued");
        // Per candidate: play-outs from one position, so their spread is luck alone.
        for (std::size_t move = 0; move < moves.size(); ++move) {
            const auto n = static_cast<std::size_t>(config.samples);
            double raw_mean = 0.0;
            double corrected_mean = 0.0;
            for (std::size_t s = 0; s < n; ++s) {
                raw_mean += raw[move * n + s] / static_cast<double>(n);
                corrected_mean += results[move * n + s] / static_cast<double>(n);
            }
            for (std::size_t s = 0; s < n; ++s) {
                const double correction = raw[move * n + s] - results[move * n + s];
                sum += correction;
                squares += correction * correction;
                raw_variance += (raw[move * n + s] - raw_mean) * (raw[move * n + s] - raw_mean);
                corrected_variance += (results[move * n + s] - corrected_mean) * (results[move * n + s] - corrected_mean);
                ++count;
            }
            ++groups;
        }
    }
    require(count >= 1500, "too few play-outs to judge the luck correction");
    const double n = static_cast<double>(count);
    const double mean = sum / n;
    const double deviation = std::sqrt(std::max(0.0, squares / n - mean * mean));
    require(deviation > 0.01, "the luck correction is always nothing: the check shows nothing");
    require(std::abs(mean) < 4.0 * deviation / std::sqrt(n) + 1e-4,
            "the luck correction's mean is not near zero: " + std::to_string(mean) + " (sd " + std::to_string(deviation) + ")");
    std::cout << "  luck correction: mean " << mean << ", sd " << deviation << ", variance raw " << raw_variance / n
              << " corrected " << corrected_variance / n << " over " << count << " play-outs\n";
    require(corrected_variance < 0.8 * raw_variance,
            "the corrected results vary as much as the raw ones: " + std::to_string(corrected_variance / n) + " vs " +
                std::to_string(raw_variance / n));
    (void)groups;
}

/**
 * A search with a tracker reads no hidden card of the game it is given: the
 * same position with other hidden cards (any world the seat cannot tell from
 * it) gives the same search, row for row. Without a tracker it does read them.
 */
void test_hidden_cards_are_never_read() {
    TurnSearchConfig config = small_playouts();
    config.worlds = 6;
    config.ply2_plans = 2;
    int compared = 0;
    int oracle_differs = 0;
    for (std::uint64_t seed = 601; seed <= 700 && compared < 8; ++seed) {
        Table table(seed);
        std::mt19937_64 rng(seed);
        if (!wander(table, rng, 120 + static_cast<int>(seed % 140))) {
            continue;
        }
        const auto seat = static_cast<std::size_t>(table.game.current_player_index());
        const PlayerState& other = table.game.players()[1 - seat];
        if (std::accumulate(other.development_cards.begin(), other.development_cards.end(), 0) == 0) {
            continue;
        }
        const HandTracker& tracker = table.trackers[seat];
        // Another truth the seat cannot tell from this one.
        std::optional<Game> twin;
        std::mt19937_64 deal(seed + 5);
        for (int attempt = 0; attempt < 50 && !twin.has_value(); ++attempt) {
            Game world = sample_world(table.game, tracker, deal);
            if (world.players()[1 - seat].development_cards != other.development_cards) {
                twin = std::move(world);
            }
        }
        if (!twin.has_value()) {
            continue;
        }
        require(tracker.consistent_with(*twin), "the twin is not a world the seat could be in");
        const Outcome real = search(table.game, &tracker, config, seed, hashed);
        const Outcome other_truth = search(*twin, &tracker, config, seed, hashed);
        require(same(real, other_truth), "the search read the opponent's hidden cards");
        require(same(real, search(table.game, &tracker, config, seed, hashed)), "the same search twice gave two outcomes");
        const Outcome open = search(table.game, nullptr, config, seed, hashed);
        const Outcome open_twin = search(*twin, nullptr, config, seed, hashed);
        oracle_differs += !same(open, open_twin);
        ++compared;
    }
    require(compared >= 4, "too few positions with hidden cards");
    require(oracle_differs > 0, "without a tracker the hidden cards changed nothing either: the check shows nothing");
}

/** A win this turn that needs no luck is found without the network, at one action and at three. */
void test_sure_win() {
    GameRules rules;
    rules.victory_points_to_win = 3;
    int cities = 0;
    int settlements = 0;
    for (std::uint64_t seed = 701; seed <= 740 && (cities < 3 || settlements < 3); ++seed) {
        Table table(seed, rules);
        std::mt19937_64 rng(seed);
        while (table.game.is_initial_build_phase()) {
            const auto& actions = table.game.playable_actions();
            table.play(actions[rng() % actions.size()]);
        }
        const auto& first = table.game.playable_actions();
        require(first.size() == 1 && first.front().type == ActionType::roll, "the first turn does not start with a roll");
        table.game.execute(first.front(), Dice{1, 2});
        if (table.game.current_prompt() != ActionPrompt::play_turn) {
            continue;
        }
        const Color color = table.game.current_color();
        require(!sure_win(table.game, 10, 20000).has_value() || table.game.player(color).resources != std::array<int, 5>{},
                "a win without a card in hand");
        const auto type_of = [&](const Game& game, std::optional<std::size_t> index) {
            require(index.has_value(), "no sure win found");
            return game.playable_actions()[*index].type;
        };
        TurnSearchConfig config = small_playouts();
        const auto never = [](const Game&, std::span<float>, std::span<float>) {
            throw std::runtime_error("the network was asked although a win was in hand");
        };
        {
            // Two wheat and three ore: a city is the third point.
            Game game = table.game;
            game.set_resources(color, {0, 0, 0, 2, 3});
            require(type_of(game, sure_win(game)) == ActionType::build_city, "the city that wins was not found");
            const Outcome found = search(game, nullptr, config, seed, never);
            require(codec()->decode(game, found.choice).type == ActionType::build_city && found.value == 1.0 &&
                        found.stats.wins_found == 1,
                    "the search did not play the winning city");
            config.win_reach = 0;
            const Outcome unchecked = search(game, nullptr, config, seed, material);
            require(unchecked.stats.wins_found == 0 && unchecked.stats.policy_rows() > 0, "win_reach 0 still checked for wins");
            ++cities;
        }
        {
            // Roads and a settlement: the win is two or three actions deep, if a spot is in reach.
            Game game = table.game;
            game.set_resources(color, {3, 3, 1, 1, 0});
            const std::optional<std::size_t> line = sure_win(game);
            if (line.has_value()) {
                require(game.playable_actions()[*line].type == ActionType::build_road, "the winning line does not start with a road");
                require(!sure_win(game, 1, 20000).has_value(), "a win found beyond the depth allowed");
                // The line wins when played out: follow sure_win to the end.
                Game played = game;
                for (int step = 0; step < 4 && !played.winning_color().has_value(); ++step) {
                    const std::optional<std::size_t> next = sure_win(played);
                    require(next.has_value(), "the winning line was lost on the way");
                    played.execute(played.playable_actions()[*next]);
                }
                require(played.winning_color() == color, "the line found does not win");
                TurnSearchConfig checked = small_playouts();
                const Outcome found = search(game, nullptr, checked, seed, never);
                require(codec()->decode(game, found.choice).type == ActionType::build_road && found.stats.wins_found == 1,
                        "the search did not start the winning line");
                ++settlements;
            }
        }
        {
            Game game = table.game;
            game.set_resources(color, {0, 0, 0, 0, 0});
            require(!sure_win(game).has_value(), "a win without a card in hand");
        }
    }
    require(cities >= 3 && settlements >= 1, "too few constructed wins");
}

/** Wrong buffers are refused before anything changes, and a cancelled batch is asked again. */
void test_refusals_and_cancel() {
    Table table(801);
    std::mt19937_64 rng(801);
    require(wander(table, rng, 90), "no position");
    const auto seat = static_cast<std::size_t>(table.game.current_player_index());
    const TurnSearchConfig config = small_playouts();
    const Outcome plain = search(table.game, &table.trackers[seat], config, 3, material);
    TurnSearchPool pool(codec(), std::make_shared<SignatureEncoder>(), config);
    const std::int64_t id = pool.add(table.game, 3, &table.trackers[seat]);
    std::vector<float> observations(16 * pool.observation_size());
    std::vector<std::int64_t> ids(16);
    const std::size_t width = pool.action_size();
    int cancelled = 0;
    for (int round = 0;; ++round) {
        const std::size_t rows = pool.collect(observations, ids);
        if (rows == 0) {
            break;
        }
        std::vector<float> logits(rows * width);
        std::vector<float> values(rows * 2);
        for (std::size_t row = 0; row < rows; ++row) {
            material(pool.pending_game(row), std::span<float>(logits).subspan(row * width, width),
                     std::span<float>(values).subspan(row * 2, 2));
        }
        if (round % 5 == 2) {
            pool.cancel();
            require(pool.pending() == 0, "a cancelled batch is still pending");
            ++cancelled;
            continue;
        }
        if (round == 0) {
            bool refused = false;
            try {
                pool.apply(std::span<const float>(logits).first(logits.size() - 1), values);
            } catch (const std::invalid_argument&) {
                refused = true;
            }
            require(refused, "logits of the wrong size were taken");
            std::vector<float> broken = values;
            broken[0] = std::numeric_limits<float>::quiet_NaN();
            refused = false;
            try {
                pool.apply(logits, broken);
            } catch (const std::invalid_argument&) {
                refused = true;
            }
            require(refused, "a value that is not a number was taken");
            refused = false;
            try {
                pool.collect(observations, ids);
            } catch (const std::logic_error&) {
                refused = true;
            }
            require(refused, "a second collect before apply was allowed");
        }
        pool.apply(logits, values);
    }
    require(cancelled > 0, "nothing was cancelled");
    require(same(plain, outcome_of(pool, id)), "cancelled batches changed the search");
    bool refused = false;
    try {
        Game four({kColors.begin(), kColors.begin() + 4}, MapType::base, 1);
        TurnSearchConfig wide = config;
        wide.max_players = 4;
        TurnSearchPool other(std::make_shared<FlatActionCodec>(4, MapType::base), std::make_shared<SignatureEncoder>(), wide);
        other.add(four, 1);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "a four-player game was searched");
}

}  // namespace

#define RUN(test)                                \
    do {                                         \
        std::cout << #test << std::endl;         \
        test();                                  \
    } while (false)

int main() {
    try {
        RUN(test_choices_are_legal);
        RUN(test_batches_and_threads_change_nothing);
        RUN(test_cache_changes_nothing);
        RUN(test_roll_expansion_matches_the_deck);
        RUN(test_streams_share_the_dice);
        RUN(test_luck_correction);
        RUN(test_hidden_cards_are_never_read);
        RUN(test_sure_win);
        RUN(test_refusals_and_cancel);
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "turn search tests passed\n";
    return 0;
}
