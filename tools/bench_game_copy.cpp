// What a search node's copy of the game costs: the time and the heap
// allocations of copying and destroying a mid-game position, of the parts a
// copy is made of, and of a child position (copy, play one action, destroy);
// then SearchPool's speed and allocations a simulation with a trivial
// evaluator (uniform logits, every value 0.5).
//
//   cppanatron_copy_bench [PLAYERS] [REPEATS] [SEARCHES] [SIMULATIONS] [THREADS]
//
// Every figure is the median of REPEATS timings, with the fastest and the
// slowest. One line of key=value pairs, for a script to pair two builds.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <new>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "cppanatron/flat_codec.hpp"
#include "cppanatron/search_pool.hpp"

namespace {

std::atomic<std::uint64_t> allocations{0};
std::atomic<std::uint64_t> allocated_bytes{0};

}  // namespace

// Count every allocation of the process (the pool's threads included).
void* operator new(std::size_t size) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    allocated_bytes.fetch_add(size, std::memory_order_relaxed);
    if (void* pointer = std::malloc(size == 0 ? 1 : size)) {
        return pointer;
    }
    throw std::bad_alloc();
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }

namespace {

using namespace cppanatron;

class NullEncoder final : public ObservationEncoder {
public:
    [[nodiscard]] std::size_t size() const noexcept override { return 1; }
    void encode(const Game& game, int observer, std::span<float> out) const override {
        out[0] = static_cast<float>(observer + game.num_turns());
    }
};

/** The search bench's position: a seeded random game, 60 actions or more in. */
Game position(int players) {
    Game game({kColors.begin(), kColors.begin() + players}, MapType::base, 2024);
    std::mt19937_64 rng(7);
    int steps = 0;
    while (game.is_initial_build_phase() || steps < 60 || game.playable_actions().size() < 3) {
        const auto& actions = game.playable_actions();
        game.execute(actions[rng() % actions.size()]);
        ++steps;
        if (game.winning_color().has_value()) {
            throw std::runtime_error("the random game ended");
        }
    }
    return game;
}

struct Counts {
    std::uint64_t allocations;
    std::uint64_t bytes;
};

Counts counts() {
    return {allocations.load(std::memory_order_relaxed), allocated_bytes.load(std::memory_order_relaxed)};
}

/** Keeps `value` alive past the optimizer (the copies are otherwise unused). */
template <typename T>
void keep(const T& value) {
    asm volatile("" : : "g"(&value) : "memory");
}

struct Timing {
    double median;
    double fastest;
    double slowest;
    double allocations;
    double bytes;
};

/** Nanoseconds and allocations a call of `body`, over `repeats` timings of `calls` calls. */
template <typename Body>
Timing measure(int repeats, int calls, Body body) {
    std::vector<double> nanoseconds;
    const Counts before = counts();
    for (int repeat = 0; repeat < repeats; ++repeat) {
        const auto start = std::chrono::steady_clock::now();
        for (int call = 0; call < calls; ++call) {
            body(call);
        }
        const std::chrono::duration<double, std::nano> elapsed = std::chrono::steady_clock::now() - start;
        nanoseconds.push_back(elapsed.count() / calls);
    }
    const Counts after = counts();
    std::sort(nanoseconds.begin(), nanoseconds.end());
    const double total = static_cast<double>(repeats) * calls;
    return {
        nanoseconds[nanoseconds.size() / 2], nanoseconds.front(), nanoseconds.back(),
        static_cast<double>(after.allocations - before.allocations) / total,
        static_cast<double>(after.bytes - before.bytes) / total};
}

void report(const std::string& name, const Timing& timing) {
    std::cout << ' ' << name << "_ns=" << timing.median << ' ' << name << "_ns_min=" << timing.fastest << ' '
              << name << "_ns_max=" << timing.slowest << ' ' << name << "_allocs=" << timing.allocations << ' '
              << name << "_bytes=" << timing.bytes;
}

}  // namespace

int main(int argc, char** argv) {
    const int players = argc > 1 ? std::atoi(argv[1]) : 2;
    const int repeats = argc > 2 ? std::atoi(argv[2]) : 21;
    const int searches = argc > 3 ? std::atoi(argv[3]) : 32;
    const int simulations = argc > 4 ? std::atoi(argv[4]) : 256;
    const int threads = argc > 5 ? std::atoi(argv[5]) : 1;
    const Game game = position(players);
    const auto& actions = game.playable_actions();
    std::cout << "players=" << players << " sizeof_game=" << sizeof(Game) << " actions=" << actions.size();

    const int calls = 20000;
    // A search node's copy lives on the heap (std::make_unique<Game>).
    report("copy", measure(repeats, calls, [&](int) { keep(*std::make_unique<Game>(game)); }));
    report("board", measure(repeats, calls, [&](int) { keep(Board(game.board())); }));
    report("players", measure(repeats, calls, [&](int) {
        const auto players_copy = game.players();
        keep(players_copy);
    }));
    report("actions", measure(repeats, calls, [&](int) { keep(std::vector<Action>(game.playable_actions())); }));
    report("child", measure(repeats, calls, [&](int call) {
        Game next = game;
        next.execute(actions[static_cast<std::size_t>(call) % actions.size()]);
        keep(next);
    }));

    // The search bench's pool round, twice: the second on a warm allocator.
    const auto codec = std::make_shared<FlatActionCodec>(players, MapType::base);
    SearchConfig config;
    config.simulations = simulations;
    config.max_players = players;
    config.threads = threads;
    SearchPool pool(codec, std::make_shared<NullEncoder>(), config);
    const std::size_t batch = static_cast<std::size_t>(searches);
    std::vector<float> observations(batch * pool.observation_size());
    std::vector<std::int64_t> rows(batch);
    const std::vector<float> logits(batch * codec->size(), 0.0F);
    const std::vector<float> values(batch * static_cast<std::size_t>(players), 0.5F);
    std::vector<double> speeds;
    double allocations_a_simulation = 0.0;
    std::uint64_t visits_hash = 1469598103934665603ULL;
    for (int round = 0; round <= repeats; ++round) {
        const Counts before = counts();
        const auto start = std::chrono::steady_clock::now();
        std::vector<std::int64_t> ids;
        for (int i = 0; i < searches; ++i) {
            ids.push_back(pool.add(game, static_cast<std::uint64_t>(i)));
        }
        while (const std::size_t n = pool.collect(observations, rows)) {
            pool.apply(
                std::span<const float>(logits).first(n * codec->size()),
                std::span<const float>(values).first(n * static_cast<std::size_t>(players)));
        }
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        std::uint64_t done = 0;
        for (const auto id : ids) {
            done += pool.stats(id).simulations;
            if (round == 0) {
                // The same number from two builds: they searched the same trees.
                for (const auto count : pool.visits(id)) {
                    visits_hash = (visits_hash ^ static_cast<std::uint64_t>(count)) * 1099511628211ULL;
                }
            }
            pool.remove(id);
        }
        if (round > 0) {  // the first round runs on a cold allocator
            speeds.push_back(static_cast<double>(done) / elapsed.count());
            allocations_a_simulation =
                static_cast<double>(counts().allocations - before.allocations) / static_cast<double>(done);
        }
    }
    std::sort(speeds.begin(), speeds.end());
    std::cout << " search_sims_per_s=" << speeds[speeds.size() / 2] << " search_sims_per_s_min=" << speeds.front()
              << " search_sims_per_s_max=" << speeds.back() << " search_allocs_per_sim=" << allocations_a_simulation
              << " search_visits_hash=" << visits_hash << '\n';
    return 0;
}
