#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

namespace cppanatron {

/** How rolls are drawn. */
enum class DiceMode : std::uint8_t {
    /** Two independent fair dice per roll (the base game). */
    random,
    /** OpenHex's balanced dice (its 1v1 rules), see BalancedDice. */
    balanced,
};

/**
 * Rule settings that vary between games. The defaults are the base game's;
 * the 5-6 player extension uses a bank of 24 per resource and a 34-card deck
 * (20 knights, 3 of each progress card, 5 victory points).
 */
struct GameRules {
    int victory_points_to_win{10};
    int discard_limit{7};
    bool friendly_robber{false};
    /**
     * Starting bank, ordered WOOD, BRICK, SHEEP, WHEAT, ORE. A roll the bank
     * cannot pay in full is settled per resource: a sole claimant takes what
     * is left, several claimants get nothing (OpenHex's rule).
     */
    std::array<int, 5> resource_bank{19, 19, 19, 19, 19};
    /**
     * Starting deck in DevelopmentCard order: knight, year of plenty,
     * monopoly, road building, victory point.
     */
    std::array<int, 5> development_deck{14, 2, 2, 2, 5};
    int roads_per_player{15};
    int settlements_per_player{5};
    int cities_per_player{4};
    DiceMode dice_mode{DiceMode::random};
    /**
     * OpenHex's win: only the seat whose turn it is wins, once the initial
     * placement is over. A seat that reaches the points on another's turn
     * (an award passed on by a cut road or by a seat that left) wins when
     * its turn comes. Off (the base game here): any seat with the points
     * has won.
     */
    bool win_on_turn{false};
    /**
     * OpenHex's Longest Road. A road may end at an opponent's building as
     * well as start at one (Catanatron's may only start there). And the award
     * is decided again among every seat in play after each road and
     * settlement: the one longest road of five or more; on a tie the holder
     * if it is one of the tied, nobody otherwise. (Catanatron's: a longer
     * road takes it; after a cut the first longest road in the order the
     * seats built their first, even below five.)
     */
    bool openhex_roads{false};

    auto operator<=>(const GameRules&) const = default;
};

/**
 * The most pieces a seat and cards a deck can have: a game keeps them in
 * arrays of these sizes (the base game has 15, 5, 4 and 25; the 5-6 player
 * extension's deck has 34).
 */
inline constexpr int kMaxRoadsPerPlayer = 32;
inline constexpr int kMaxSettlementsPerPlayer = 16;
inline constexpr int kMaxCitiesPerPlayer = 16;
inline constexpr int kMaxDevelopmentCards = 64;

/** Throws std::invalid_argument for rules no game can be played under. */
inline void validate_rules(const GameRules& rules) {
    if (rules.victory_points_to_win < 1) {
        throw std::invalid_argument("victory points to win must be positive");
    }
    if (rules.discard_limit < 0) {
        throw std::invalid_argument("discard limit must be non-negative");
    }
    const auto negative = [](const std::array<int, 5>& counts) {
        return std::any_of(counts.begin(), counts.end(), [](int count) { return count < 0; });
    };
    if (negative(rules.resource_bank) || negative(rules.development_deck)) {
        throw std::invalid_argument("bank and deck counts must be non-negative");
    }
    // The initial build phase places two settlements and two roads each.
    if (rules.roads_per_player < 2 || rules.settlements_per_player < 2 ||
        rules.cities_per_player < 0) {
        throw std::invalid_argument(
            "players need at least two roads and two settlements, and no negative cities");
    }
    if (rules.roads_per_player > kMaxRoadsPerPlayer ||
        rules.settlements_per_player > kMaxSettlementsPerPlayer ||
        rules.cities_per_player > kMaxCitiesPerPlayer) {
        throw std::invalid_argument("players have at most 32 roads, 16 settlements and 16 cities");
    }
    long long deck = 0;
    for (int count : rules.development_deck) {
        deck += count;
    }
    if (deck > kMaxDevelopmentCards) {
        throw std::invalid_argument("the development deck has at most 64 cards");
    }
    if (rules.dice_mode != DiceMode::random && rules.dice_mode != DiceMode::balanced) {
        throw std::invalid_argument("unknown dice mode");
    }
}

}  // namespace cppanatron
