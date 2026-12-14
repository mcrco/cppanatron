#pragma once

#include <array>
#include <cstdint>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <utility>
#include <vector>

#include "cppanatron/inline_vector.hpp"
#include "cppanatron/map.hpp"
#include "cppanatron/slot_set.hpp"

namespace cppanatron {

struct BuildingState {
    Color color{};
    Building building{};

    auto operator<=>(const BuildingState&) const = default;
};

/** The road networks a board holds at once, all colors together. */
inline constexpr int kMaxRoadNetworks = 48;

using NodeSet = SlotSet<kMaxLandNodes>;
using EdgeSet = SlotSet<kMaxLandEdges>;

class Board;

/**
 * A board's buildings or roads, read off the board in ascending order of
 * node id or edge: what the std::map they used to be kept in gave. Valid
 * while the board lives and is not changed.
 */
template <typename Key, typename Value>
class PieceView {
public:
    using value_type = std::pair<Key, Value>;

    class iterator {
    public:
        using iterator_category = std::input_iterator_tag;
        using value_type = std::pair<Key, Value>;
        using difference_type = std::ptrdiff_t;
        using pointer = void;
        using reference = value_type;

        [[nodiscard]] value_type operator*() const { return view_->item(slot_); }
        iterator& operator++() {
            slot_ = view_->next(slot_ + 1);
            return *this;
        }
        [[nodiscard]] bool operator==(const iterator& other) const noexcept {
            return slot_ == other.slot_;
        }

    private:
        friend class PieceView;
        iterator(const PieceView* view, int slot) : view_(view), slot_(slot) {}
        const PieceView* view_;
        int slot_;
    };

    [[nodiscard]] iterator begin() const { return {this, next(0)}; }
    [[nodiscard]] iterator end() const { return {this, slots_}; }
    [[nodiscard]] std::size_t size() const noexcept { return static_cast<std::size_t>(count_); }
    [[nodiscard]] bool empty() const noexcept { return count_ == 0; }
    /** The same pieces of the same colors at the same places. */
    [[nodiscard]] bool operator==(const PieceView& other) const {
        return count_ == other.count_ && std::equal(begin(), end(), other.begin(), other.end());
    }

private:
    friend class Board;
    PieceView(const Board* board, int slots, int count)
        : board_(board), slots_(slots), count_(count) {}
    [[nodiscard]] int next(int slot) const;
    [[nodiscard]] value_type item(int slot) const;

    const Board* board_;
    int slots_;
    int count_;
};

using BuildingsView = PieceView<int, BuildingState>;
using RoadsView = PieceView<Edge, Color>;

/**
 * The pieces on a map and what follows from them (road networks, road
 * lengths, Longest Road). Apart from the pointer to its map a board is plain
 * data in arrays indexed by the map's slots: copying one allocates nothing.
 * It plays on maps of at most kMaxLandNodes land nodes and kMaxLandEdges
 * land edges, and holds at most kMaxRoadNetworks road networks.
 */
class Board {
public:
    /** A board on a shared, immutable map. */
    explicit Board(std::shared_ptr<const CatanMap> map);
    /** A board owning its own copy of `map`. */
    explicit Board(CatanMap map);

    [[nodiscard]] const CatanMap& map() const noexcept { return *map_; }
    [[nodiscard]] const std::shared_ptr<const CatanMap>& shared_map() const noexcept {
        return map_;
    }
    /** Every building as (node id, building), ascending. */
    [[nodiscard]] BuildingsView buildings() const noexcept {
        return {this, num_nodes_, num_buildings_};
    }
    /** Every road as (edge, color), ascending. */
    [[nodiscard]] RoadsView roads() const noexcept { return {this, num_edges_, num_roads_}; }
    /** The building at a node, if any. */
    [[nodiscard]] std::optional<BuildingState> building_at(int node_id) const noexcept;
    [[nodiscard]] Coordinate robber_coordinate() const noexcept { return robber_coordinate_; }
    void move_robber(Coordinate coordinate);

    [[nodiscard]] std::vector<int> buildable_node_ids(
        Color color,
        bool initial_build_phase = false) const;
    [[nodiscard]] std::vector<Edge> buildable_edges(Color color) const;
    [[nodiscard]] std::set<std::optional<Resource>> player_port_resources(
        Color color) const;
    /** A color's ports as CatanMap::node_ports bits, over all its buildings. */
    [[nodiscard]] std::uint8_t player_ports(Color color) const noexcept {
        return ports_[static_cast<std::size_t>(color)];
    }

    void build_settlement(Color color, int node_id, bool initial_build_phase = false);
    /**
     * Count roads and decide Longest Road OpenHex's way (GameRules::
     * openhex_roads). To be set before anything is built.
     */
    void count_openhex_roads(bool on) { openhex_roads_ = on; }
    void build_road(Color color, Edge edge);
    void build_city(Color color, int node_id);

    /**
     * Scenario setup: replace every building and road and move the robber.
     *
     * Validates the distance rule and that every road connects to a building
     * of its color (through any nodes, since a later settlement may have cut
     * the road), then rebuilds road networks and lengths from scratch. Nobody
     * holds Longest Road until set_longest_road_holder. `road_order` is the
     * order the colors built their first road (seating order in a game played
     * from the start), which breaks ties when a cut road hands the award on.
     */
    void restore(
        const std::map<int, BuildingState>& buildings,
        const std::map<Edge, Color>& roads,
        Coordinate robber,
        std::span<const Color> road_order = {});
    /**
     * Scenario setup: who holds Longest Road after restore, and the length
     * the award was won with (by default the holder's cached length).
     */
    void set_longest_road_holder(
        std::optional<Color> color, std::optional<int> length = std::nullopt);
    /**
     * `color` left the game (OpenHex's leaveGame): its roads and buildings
     * stay, but it never holds Longest Road again, and the award is decided
     * again among the others (decide_longest_road).
     */
    void retire(Color color);
    /**
     * Scenario setup: a color's cached road length (Catanatron's
     * board.road_lengths entry), which play only ever raises until a cut. The
     * color must have roads.
     */
    void set_road_length(Color color, int length);
    /**
     * Scenario setup: a color's road networks as play keeps them (Catanatron's
     * board.connected_components), replacing the ones restore rebuilt, and
     * its cached road length recomputed from them. They differ from rebuilt
     * ones only at a road built into an opponent's existing building: play
     * leaves that building out of the network, so no road walk starts there.
     * Every node must be on land, and every building of the color in one.
     */
    void set_road_components(Color color, std::vector<std::set<int>> components);
    /** A color's road networks (node sets), in order. */
    [[nodiscard]] std::vector<std::set<int>> road_components(Color color) const;
    /** Cached road lengths in the order colors built their first road. */
    [[nodiscard]] std::vector<std::pair<Color, int>> road_lengths() const;
    /** The length Longest Road was last won with (0 without a holder). */
    [[nodiscard]] int longest_road_holder_length() const noexcept { return road_length_; }

    [[nodiscard]] std::optional<Color> node_color(int node_id) const;
    [[nodiscard]] std::optional<Color> edge_color(Edge edge) const;
    [[nodiscard]] bool is_enemy_node(int node_id, Color color) const;
    [[nodiscard]] bool is_enemy_road(Edge edge, Color color) const;
    [[nodiscard]] bool is_friendly_node(int node_id, Color color) const;
    [[nodiscard]] bool is_friendly_road(Edge edge, Color color) const;
    [[nodiscard]] int longest_road(Color color) const;
    [[nodiscard]] std::optional<Color> longest_road_color() const noexcept {
        return road_color_;
    }

private:
    friend class PieceView<int, BuildingState>;
    friend class PieceView<Edge, Color>;

    /** 0 for no piece, else the owner's color + 1. */
    [[nodiscard]] static constexpr std::uint8_t owner_code(Color color) noexcept {
        return static_cast<std::uint8_t>(static_cast<unsigned>(color) + 1U);
    }
    [[nodiscard]] bool enemy_slot(int node_slot, Color color) const noexcept {
        const std::uint8_t owner = node_owner_[static_cast<std::size_t>(node_slot)];
        return owner != 0 && owner != owner_code(color);
    }
    [[nodiscard]] bool has_length(Color color) const noexcept {
        return ((has_length_ >> static_cast<unsigned>(color)) & 1U) != 0;
    }
    [[nodiscard]] int& length_of(Color color) noexcept {
        has_length_ = static_cast<std::uint8_t>(has_length_ | (1U << static_cast<unsigned>(color)));
        return road_lengths_[static_cast<std::size_t>(color)];
    }
    /** Every node in one of the color's road networks. */
    [[nodiscard]] NodeSet network_nodes(Color color) const noexcept;
    /** The first of the color's networks holding the node (an index into networks_), or -1. */
    [[nodiscard]] int network_index(int node_slot, Color color) const noexcept;
    void add_network(Color color, const NodeSet& nodes);
    void remove_network(int index) noexcept;
    void remove_networks(Color color) noexcept;
    void rebuild_connected_components(Color color);
    [[nodiscard]] int longest_acyclic_path(const NodeSet& component, Color color) const;
    void walk_road(int node_slot, int length, Color color, EdgeSet& used, int& best) const;
    void walk_openhex_road(int node_slot, int length, Color color, EdgeSet& used, int& best) const;
    void reset_buildable() noexcept;

    std::shared_ptr<const CatanMap> map_;
    int num_nodes_{};
    int num_edges_{};
    int num_buildings_{};
    int num_roads_{};
    /** By node slot: the building's owner (owner_code), and whether it is a city. */
    std::array<std::uint8_t, kMaxLandNodes> node_owner_{};
    NodeSet cities_;
    /** By edge slot: the road's owner (owner_code). */
    std::array<std::uint8_t, kMaxLandEdges> edge_owner_{};
    /** Node slots a settlement may still go on by the distance rule. */
    NodeSet buildable_;
    /**
     * Road networks (Catanatron's connected_components) as node slot sets.
     * A color's networks are the entries with its color, in this order.
     */
    std::array<NodeSet, kMaxRoadNetworks> networks_{};
    std::array<Color, kMaxRoadNetworks> network_color_{};
    int num_networks_{};
    /** Cached road lengths by color; has_length_ has a bit per color with one. */
    std::array<int, 6> road_lengths_{};
    std::uint8_t has_length_{};
    /** By color: the ports of its buildings (CatanMap::node_ports bits). */
    std::array<std::uint8_t, 6> ports_{};
    /**
     * Colors in the order they built their first road: Catanatron's
     * road_lengths dict order, which decides ties after a cut.
     */
    InlineVector<Color, 6> road_order_;
    /**
     * OpenHex's Longest Road, among the colors of road_order_: the one
     * longest road of five or more; on a tie the holder if it is one of the
     * tied, nobody otherwise (the award then waits for a longer road).
     */
    void decide_longest_road();
    /**
     * The longest road of `color`: Catanatron's (a road may start at an
     * opponent's building, never end at one), or under openhex_roads_
     * OpenHex's (it may do both; the building only stops it going through).
     */
    [[nodiscard]] int count_longest_road(Color color);
    bool openhex_roads_{false};
    std::optional<Color> road_color_;
    int road_length_{};
    Coordinate robber_coordinate_{};
};

template <>
inline int PieceView<int, BuildingState>::next(int slot) const {
    while (slot < slots_ && board_->node_owner_[static_cast<std::size_t>(slot)] == 0) {
        ++slot;
    }
    return slot;
}

template <>
inline std::pair<int, BuildingState> PieceView<int, BuildingState>::item(int slot) const {
    const auto index = static_cast<std::size_t>(slot);
    return {
        board_->map_->land_node_list()[index],
        BuildingState{
            static_cast<Color>(board_->node_owner_[index] - 1U),
            board_->cities_.test(slot) ? Building::city : Building::settlement}};
}

template <>
inline int PieceView<Edge, Color>::next(int slot) const {
    while (slot < slots_ && board_->edge_owner_[static_cast<std::size_t>(slot)] == 0) {
        ++slot;
    }
    return slot;
}

template <>
inline std::pair<Edge, Color> PieceView<Edge, Color>::item(int slot) const {
    const auto index = static_cast<std::size_t>(slot);
    return {board_->map_->land_edges()[index], static_cast<Color>(board_->edge_owner_[index] - 1U)};
}

}  // namespace cppanatron
