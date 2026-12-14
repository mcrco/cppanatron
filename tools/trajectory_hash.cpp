// A hash of everything a random game shows, step by step: the gate for
// changes to how the engine keeps its state. Two builds that print the same
// lines play the same games.
//
//   cppanatron_trajectory_hash [GAMES_PER_CELL] [MAX_STEPS]
//
// Cells are players x map x rules. Moves are drawn from playable_actions by
// the tool's own generator; now and then a seat offers a trade or leaves.

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <variant>
#include <vector>

#include "cppanatron/game.hpp"

namespace {

using namespace cppanatron;

struct Hash {
    std::uint64_t value{1469598103934665603ULL};
    void add(std::uint64_t x) {
        for (int i = 0; i < 8; ++i) {
            value ^= (x >> (8 * i)) & 0xFFU;
            value *= 1099511628211ULL;
        }
    }
    void add_int(long long x) { add(static_cast<std::uint64_t>(x)); }
};

void add_coordinate(Hash& h, Coordinate c) {
    h.add_int(c.x);
    h.add_int(c.y);
    h.add_int(c.z);
}

void add_trade(Hash& h, const DomesticTrade& trade) {
    for (int x : trade.offering) h.add_int(x);
    for (int x : trade.asking) h.add_int(x);
    h.add_int(trade.offering_player_index);
}

void add_action(Hash& h, const Action& action) {
    h.add_int(static_cast<int>(action.color));
    h.add_int(static_cast<int>(action.type));
    h.add_int(static_cast<int>(action.value.index()));
    std::visit(
        [&h](const auto& value) {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<T, int>) {
                h.add_int(value);
            } else if constexpr (std::is_same_v<T, Edge>) {
                h.add_int(value.a);
                h.add_int(value.b);
            } else if constexpr (std::is_same_v<T, Resource>) {
                h.add_int(static_cast<int>(value));
            } else if constexpr (std::is_same_v<T, Dice>) {
                h.add_int(value.first);
                h.add_int(value.second);
            } else if constexpr (std::is_same_v<T, RobberMove>) {
                add_coordinate(h, value.coordinate);
                h.add_int(value.victim.has_value() ? static_cast<int>(*value.victim) : -1);
            } else if constexpr (std::is_same_v<T, FlatRobberMove>) {
                add_coordinate(h, value.coordinate);
                h.add_int(value.victim_slot.value_or(-1));
            } else if constexpr (std::is_same_v<T, MaritimeTrade>) {
                for (const auto& card : value.cards) {
                    h.add_int(card.has_value() ? static_cast<int>(*card) : -1);
                }
            } else if constexpr (std::is_same_v<T, DomesticTrade>) {
                add_trade(h, value);
            } else if constexpr (std::is_same_v<T, ConfirmedTrade>) {
                add_trade(h, value.trade);
                h.add_int(static_cast<int>(value.partner));
            } else if constexpr (std::is_same_v<T, std::vector<Resource>>) {
                h.add_int(static_cast<long long>(value.size()));
                for (Resource r : value) h.add_int(static_cast<int>(r));
            }
        },
        action.value);
}

void add_game(Hash& h, const Game& game) {
    const Board& board = game.board();
    h.add_int(game.current_player_index());
    h.add_int(game.current_turn_index());
    h.add_int(game.num_turns());
    h.add_int(game.completed_turns());
    h.add_int(static_cast<int>(game.current_prompt()));
    h.add_int(game.is_initial_build_phase());
    h.add_int(game.is_discarding());
    h.add_int(game.is_road_building());
    h.add_int(game.free_roads_available());
    h.add_int(game.next_roller());
    const auto winner = game.winning_color();
    h.add_int(winner.has_value() ? static_cast<int>(*winner) : -1);
    for (int x : game.resource_bank()) h.add_int(x);
    h.add_int(static_cast<long long>(game.development_cards_remaining()));
    for (DevelopmentCard card : game.development_deck()) h.add_int(static_cast<int>(card));
    for (double p : game.roll_probabilities(game.next_roller())) {
        h.add_int(static_cast<long long>(p * 1e12));
    }
    int seat = 0;
    for (const PlayerState& p : game.players()) {
        h.add_int(p.victory_points);
        h.add_int(p.actual_victory_points);
        h.add_int(p.roads_available);
        h.add_int(p.settlements_available);
        h.add_int(p.cities_available);
        h.add_int(p.has_road);
        h.add_int(p.has_army);
        h.add_int(p.has_rolled);
        h.add_int(p.has_played_development_card_in_turn);
        h.add_int(p.longest_road_length);
        for (int x : p.resources) h.add_int(x);
        for (int x : p.development_cards) h.add_int(x);
        for (int x : p.played_development_cards) h.add_int(x);
        for (bool x : p.development_card_owned_at_start) h.add_int(x);
        h.add_int(static_cast<long long>(p.settlements.size()));
        for (int node : p.settlements) h.add_int(node);
        h.add_int(static_cast<long long>(p.cities.size()));
        for (int node : p.cities) h.add_int(node);
        h.add_int(static_cast<long long>(p.roads.size()));
        for (Edge edge : p.roads) {
            h.add_int(edge.a);
            h.add_int(edge.b);
        }
        h.add_int(p.last_knight_completed_turn);
        h.add_int(p.last_development_card_bought_completed_turn);
        const Color color = game.colors()[static_cast<std::size_t>(seat)];
        h.add_int(game.remaining_discards(color));
        h.add_int(game.has_left(color));
        h.add_int(game.points_short_of_win(seat));
        h.add_int(board.longest_road(color));
        const auto& networks = board.road_components(color);
        h.add_int(static_cast<long long>(networks.size()));
        for (const auto& network : networks) {
            h.add_int(static_cast<long long>(network.size()));
            for (int node : network) h.add_int(node);
        }
        for (int node : board.buildable_node_ids(color)) h.add_int(node);
        h.add_int(-7);
        for (int node : board.buildable_node_ids(color, true)) h.add_int(node);
        h.add_int(-8);
        for (Edge edge : board.buildable_edges(color)) {
            h.add_int(edge.a);
            h.add_int(edge.b);
        }
        h.add_int(-9);
        for (const auto& port : board.player_port_resources(color)) {
            h.add_int(port.has_value() ? static_cast<int>(*port) : -1);
        }
        ++seat;
    }
    for (const auto& [node, building] : board.buildings()) {
        h.add_int(node);
        h.add_int(static_cast<int>(building.color));
        h.add_int(static_cast<int>(building.building));
    }
    for (const auto& [edge, color] : board.roads()) {
        h.add_int(edge.a);
        h.add_int(edge.b);
        h.add_int(static_cast<int>(color));
    }
    add_coordinate(h, board.robber_coordinate());
    const auto holder = board.longest_road_color();
    h.add_int(holder.has_value() ? static_cast<int>(*holder) : -1);
    h.add_int(board.longest_road_holder_length());
    for (const auto& [color, length] : board.road_lengths()) {
        h.add_int(static_cast<int>(color));
        h.add_int(length);
    }
    h.add_int(static_cast<long long>(game.playable_actions().size()));
    for (const Action& action : game.playable_actions()) add_action(h, action);
}

struct Cell {
    std::string name;
    int players;
    MapType map;
    GameRules rules;
    NumberPlacement placement;
};

}  // namespace

int main(int argc, char** argv) {
    const int games = argc > 1 ? std::atoi(argv[1]) : 20;
    const int max_steps = argc > 2 ? std::atoi(argv[2]) : 4000;
    std::vector<Cell> cells;
    for (int players : {2, 3, 4, 6}) {
        for (MapType map : {MapType::base, MapType::mini, MapType::tournament}) {
            GameRules base;
            GameRules openhex;
            openhex.friendly_robber = true;
            openhex.dice_mode = DiceMode::balanced;
            openhex.win_on_turn = true;
            openhex.openhex_roads = true;
            openhex.victory_points_to_win = players == 2 ? 15 : 10;
            openhex.discard_limit = 9;
            GameRules extension;
            extension.resource_bank = {24, 24, 24, 24, 24};
            extension.development_deck = {20, 3, 3, 3, 5};
            const std::string tag =
                std::to_string(players) + "p-map" + std::to_string(static_cast<int>(map));
            cells.push_back({tag + "-base", players, map, base, NumberPlacement::official_spiral});
            cells.push_back({tag + "-openhex", players, map, openhex, NumberPlacement::random});
            cells.push_back({tag + "-ext", players, map, extension, NumberPlacement::random});
        }
    }
    Hash total;
    for (const Cell& cell : cells) {
        Hash h;
        long long steps = 0;
        int finished = 0;
        for (int g = 0; g < games; ++g) {
            const std::uint64_t seed = 1000003ULL * static_cast<std::uint64_t>(g) + 17;
            std::vector<Color> colors(kColors.begin(), kColors.begin() + cell.players);
            Game game(colors, cell.map, seed, cell.rules, cell.placement, seed * 31 + 5);
            std::mt19937_64 rng(seed ^ 0x9E3779B97F4A7C15ULL);
            add_game(h, game);
            for (int step = 0; step < max_steps && !game.winning_color().has_value(); ++step) {
                const std::uint64_t draw = rng();
                const Color mover = game.current_color();
                const bool can_offer =
                    game.current_prompt() == ActionPrompt::play_turn &&
                    game.player(mover).has_rolled && !game.is_road_building() &&
                    (draw >> 8) % 5 != (draw >> 16) % 5 &&
                    game.player(mover).resources[(draw >> 8) % 5] > 0;
                if (draw % 61 == 0 && can_offer) {
                    // A domestic offer: one card for one card.
                    DomesticTrade trade;
                    trade.offering[(draw >> 8) % 5] = 1;
                    trade.asking[(draw >> 16) % 5] = 1;
                    trade.offering_player_index = game.current_player_index();
                    try {
                        game.execute({mover, ActionType::offer_trade, trade});
                        h.add_int(1);
                    } catch (const std::exception&) {
                        h.add_int(2);
                    }
                } else if (draw % 997 == 1 && cell.players > 2) {
                    const Color leaver = colors[(draw >> 8) % colors.size()];
                    try {
                        game.leave(leaver);
                        h.add_int(3);
                    } catch (const std::exception&) {
                        h.add_int(4);
                    }
                } else {
                    const auto& actions = game.playable_actions();
                    if (actions.empty()) {
                        h.add_int(5);
                        break;
                    }
                    const Action action = actions[(draw >> 8) % actions.size()];
                    game.execute(action);
                }
                add_game(h, game);
                // A copy plays on like the original.
                if (draw % 13 == 0) {
                    Game copy = game;
                    h.add_int(copy.search_equivalent(game));
                    game = copy;
                }
                ++steps;
            }
            finished += game.winning_color().has_value() ? 1 : 0;
        }
        std::cout << cell.name << " steps=" << steps << " finished=" << finished << " hash="
                  << std::hex << h.value << std::dec << "\n";
        total.add(h.value);
    }
    std::cout << "total " << std::hex << total.value << std::dec << "\n";
    return 0;
}
