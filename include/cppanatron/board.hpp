#pragma once

#include <array>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "cppanatron/inline_vector.hpp"
#include "cppanatron/map.hpp"
#include "cppanatron/slots.hpp"

namespace cppanatron {

struct BuildingState {
    Color color{};
    Building building{};

    auto operator<=>(const BuildingState&) const = default;
};

/** Buildings by node id and roads by edge (smaller node first), ascending like a std::map. */
using BuildingMap = SlotMap<NodeSlots, BuildingState>;
using RoadMap = SlotMap<EdgeSlots, Color>;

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
    [[nodiscard]] const BuildingMap& buildings() const noexcept { return buildings_; }
    [[nodiscard]] const RoadMap& roads() const noexcept { return roads_; }
    [[nodiscard]] Coordinate robber_coordinate() const noexcept { return robber_coordinate_; }
    void move_robber(Coordinate coordinate);

    [[nodiscard]] std::vector<int> buildable_node_ids(
        Color color,
        bool initial_build_phase = false) const;
    [[nodiscard]] std::vector<Edge> buildable_edges(Color color) const;
    [[nodiscard]] std::set<std::optional<Resource>> player_port_resources(
        Color color) const;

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
        const std::vector<Color>& road_order = {});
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
    [[nodiscard]] const std::vector<int>& neighbors(int node_id) const {
        return map_->neighbors(node_id);
    }
    [[nodiscard]] bool player_network_contains(Color color, int node_id) const;
    [[nodiscard]] std::optional<std::size_t> connected_component_index(
        int node_id,
        Color color) const;
    void rebuild_connected_components(Color color);
    [[nodiscard]] int longest_acyclic_path(
        const NodeSet& component,
        Color color) const;
    /** A color's road networks, in order (two to start with; cuts add more). */
    using Components = InlineVector<NodeSet, 4>;
    [[nodiscard]] Components& components_of(Color color) noexcept {
        return connected_components_[static_cast<std::size_t>(color)];
    }
    [[nodiscard]] const Components& components_of(Color color) const noexcept {
        return connected_components_[static_cast<std::size_t>(color)];
    }
    /** A color's cached road length; none until it builds a road. */
    [[nodiscard]] std::optional<int>& road_length_of(Color color) noexcept {
        return road_lengths_[static_cast<std::size_t>(color)];
    }
    [[nodiscard]] const std::optional<int>& road_length_of(Color color) const noexcept {
        return road_lengths_[static_cast<std::size_t>(color)];
    }

    // A search copies the board for every node of its tree: the state below
    // is stored inside the board (see slots.hpp), by color where it was a
    // std::map keyed by color, so that a copy allocates nothing.
    std::shared_ptr<const CatanMap> map_;
    BuildingMap buildings_;
    RoadMap roads_;
    std::array<Components, kColors.size()> connected_components_;
    std::array<std::optional<int>, kColors.size()> road_lengths_;
    /**
     * Colors in the order they built their first road: Catanatron's
     * road_lengths dict order, which decides ties after a cut.
     */
    InlineVector<Color, kColors.size()> road_order_;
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
    NodeSet board_buildable_ids_;
    Coordinate robber_coordinate_{};
};

}  // namespace cppanatron
