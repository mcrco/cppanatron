#pragma once

// Helpers the searches share (SearchPool, TurnSearchPool): the worker threads,
// a chance action's outcomes and the position hashes. Internal to the library.

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

#include "cppanatron/game.hpp"

namespace cppanatron::detail {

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
inline std::vector<Outcome> chance_outcomes(const Game& game, const Action& action) {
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
inline void execute_outcome(Game& game, const Action& action, std::optional<std::uint32_t> code) {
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

/**
 * What can differ between the outcomes of one chance action from one
 * position: hands, scores, the bank, the deck and whose prompt it is, and
 * with balanced dice their state (two totals that pay the same leave
 * different decks). Random dice leave the hash as it always was.
 */
inline std::uint64_t outcome_fingerprint(const Game& game) {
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
inline std::uint64_t transposition_key(const Game& game) {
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

}  // namespace cppanatron::detail
