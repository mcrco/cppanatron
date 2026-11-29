#include "cppanatron/board.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace cppanatron {
namespace {

bool contains(const std::vector<int>& values, int value) {
    return std::find(values.begin(), values.end(), value) != values.end();
}

bool contains(const std::vector<Edge>& values, Edge value) {
    value = value.normalized();
    return std::find(values.begin(), values.end(), value) != values.end();
}

}  // namespace

Board::Board(std::shared_ptr<const CatanMap> map) : map_(std::move(map)) {
    if (map_ == nullptr) {
        throw std::invalid_argument("board needs a map");
    }
    buildings_ = BuildingMap(*map_);
    roads_ = RoadMap(*map_);
    board_buildable_ids_ = NodeSet::all(*map_);
    // Like Catanatron, the robber starts on the first desert in tile order.
    for (int tile_index : map_->land_tile_indices()) {
        const auto index = static_cast<std::size_t>(tile_index);
        if (!map_->tiles().at(index).resource.has_value()) {
            robber_coordinate_ = map_->spec().tiles.at(index).coordinate;
            return;
        }
    }
    throw std::invalid_argument("map must contain a desert tile");
}

Board::Board(CatanMap map) : Board(std::make_shared<const CatanMap>(std::move(map))) {}

void Board::move_robber(Coordinate coordinate) {
    const Tile& tile = map_->tile_at(coordinate);
    if (tile.kind != TileKind::land) {
        throw std::invalid_argument("robber must move to a land tile");
    }
    if (coordinate == robber_coordinate_) {
        throw std::invalid_argument("robber must move to a different tile");
    }
    robber_coordinate_ = coordinate;
}

std::optional<Color> Board::node_color(int node_id) const {
    const auto building = buildings_.get(node_id);
    return building.has_value() ? std::optional(building->color) : std::nullopt;
}

std::optional<Color> Board::edge_color(Edge edge) const {
    return roads_.get(edge.normalized());
}

bool Board::is_enemy_node(int node_id, Color color) const {
    const auto owner = node_color(node_id);
    return owner.has_value() && owner != color;
}

bool Board::is_enemy_road(Edge edge, Color color) const {
    const auto owner = edge_color(edge);
    return owner.has_value() && owner != color;
}

bool Board::is_friendly_node(int node_id, Color color) const {
    return node_color(node_id) == color;
}

bool Board::is_friendly_road(Edge edge, Color color) const {
    return edge_color(edge) == color;
}

bool Board::player_network_contains(Color color, int node_id) const {
    const Components& components = components_of(color);
    return std::any_of(
        components.begin(),
        components.end(),
        [node_id](const NodeSet& component) {
            return component.contains(node_id);
        });
}

std::vector<int> Board::buildable_node_ids(Color color, bool initial_build_phase) const {
    std::vector<int> result;
    for (int node_id : board_buildable_ids_) {
        if (initial_build_phase || player_network_contains(color, node_id)) {
            result.push_back(node_id);
        }
    }
    return result;
}

std::vector<Edge> Board::buildable_edges(Color color) const {
    std::vector<Edge> result;
    const auto& edges = map_->land_edges();
    for (std::size_t slot = 0; slot < edges.size(); ++slot) {
        const Edge edge = edges[slot];
        if (roads_.at_slot(slot).has_value()) {
            continue;
        }
        // Roads extend from the player's network but never through an
        // opponent's building.
        const auto expandable = [&](int node_id) {
            return player_network_contains(color, node_id) &&
                   !is_enemy_node(node_id, color);
        };
        if (expandable(edge.a) || expandable(edge.b)) {
            result.push_back(edge);
        }
    }
    return result;
}

std::set<std::optional<Resource>> Board::player_port_resources(Color color) const {
    std::set<std::optional<Resource>> result;
    for (const Tile& tile : map_->tiles()) {
        if (tile.kind != TileKind::port || !tile.port_direction.has_value()) {
            continue;
        }
        const auto [first, second] = port_nodes(tile);
        if (is_friendly_node(first, color) || is_friendly_node(second, color)) {
            result.insert(tile.resource);
        }
    }
    return result;
}

void Board::build_settlement(Color color, int node_id, bool initial_build_phase) {
    const auto buildable = buildable_node_ids(color, initial_build_phase);
    if (!contains(buildable, node_id)) {
        throw std::invalid_argument("invalid settlement placement");
    }
    if (buildings_.contains(node_id)) {
        throw std::invalid_argument("building already exists at node");
    }
    buildings_.set(node_id, BuildingState{color, Building::settlement});
    if (initial_build_phase) {
        components_of(color).push_back(NodeSet(*map_, {node_id}));
    } else {
        // Opponents' roads at the node, by color.
        std::array<int, kColors.size()> adjacent_roads{};
        for (int neighbor : neighbors(node_id)) {
            const Edge edge = Edge{node_id, neighbor}.normalized();
            const auto owner = edge_color(edge);
            if (owner.has_value() && *owner != color) {
                ++adjacent_roads[static_cast<std::size_t>(*owner)];
            }
        }
        // An opponent's settlement can split a road network. Rebuild the cut
        // player's components from the authoritative roads and buildings rather
        // than editing the cache incrementally, which earlier cuts and cycles
        // can leave with overlapping or missing nodes.
        for (Color road_color : kColors) {
            if (adjacent_roads[static_cast<std::size_t>(road_color)] < 2) {
                continue;
            }
            rebuild_connected_components(road_color);

            road_length_of(road_color) = count_longest_road(road_color);
            if (openhex_roads_) {
                decide_longest_road();
                continue;
            }
            // Catanatron's max(road_lengths.items()): the first longest in the
            // order the players built their first road, even below five.
            road_color_.reset();
            road_length_ = 0;
            for (Color candidate : road_order_) {
                const int length = road_length_of(candidate).value();
                if (!road_color_.has_value() || length > road_length_) {
                    road_color_ = candidate;
                    road_length_ = length;
                }
            }
        }
    }
    board_buildable_ids_.erase(node_id);
    for (int neighbor : neighbors(node_id)) {
        board_buildable_ids_.erase(neighbor);
    }
}

void Board::build_road(Color color, Edge edge) {
    edge = edge.normalized();
    if (!contains(buildable_edges(color), edge)) {
        throw std::invalid_argument("invalid road placement");
    }
    roads_.set(edge, color);

    const auto a_index = connected_component_index(edge.a, color);
    const auto b_index = connected_component_index(edge.b, color);
    auto& components = components_of(color);
    std::size_t chosen_index{};
    if (!a_index.has_value() && !is_enemy_node(edge.a, color)) {
        if (!b_index.has_value()) {
            throw std::logic_error("road is disconnected from player network");
        }
        chosen_index = *b_index;
        components[chosen_index].insert(edge.a);
    } else if (!b_index.has_value() && !is_enemy_node(edge.b, color)) {
        if (!a_index.has_value()) {
            throw std::logic_error("road is disconnected from player network");
        }
        chosen_index = *a_index;
        components[chosen_index].insert(edge.b);
    } else if (
        a_index.has_value() && b_index.has_value() && *a_index != *b_index) {
        chosen_index = *a_index;
        components[chosen_index].insert(components[*b_index]);
        components.erase(
            components.begin() + static_cast<std::ptrdiff_t>(*b_index));
        if (*b_index < chosen_index) {
            --chosen_index;
        }
    } else {
        const auto index = a_index.has_value() ? a_index : b_index;
        if (!index.has_value()) {
            throw std::logic_error("road is disconnected from player network");
        }
        chosen_index = *index;
    }

    const int candidate_length =
        longest_acyclic_path(components[chosen_index], color);
    if (!road_length_of(color).has_value()) {
        road_order_.push_back(color);
    }
    if (openhex_roads_) {
        road_length_of(color) = count_longest_road(color);
        decide_longest_road();
        return;
    }
    road_length_of(color) = std::max(road_length_of(color).value_or(0), candidate_length);
    if (candidate_length >= 5 && candidate_length > road_length_) {
        road_color_ = color;
        road_length_ = candidate_length;
    }
}

void Board::build_city(Color color, int node_id) {
    if (buildings_.get(node_id) != BuildingState{color, Building::settlement}) {
        throw std::invalid_argument("city requires a friendly settlement");
    }
    buildings_.set(node_id, BuildingState{color, Building::city});
}

int Board::longest_road(Color color) const {
    return road_length_of(color).value_or(0);
}

std::optional<std::size_t> Board::connected_component_index(
    int node_id,
    Color color) const {
    const Components& components = components_of(color);
    for (std::size_t i = 0; i < components.size(); ++i) {
        if (components[i].contains(node_id)) {
            return i;
        }
    }
    return std::nullopt;
}

void Board::rebuild_connected_components(Color color) {
    std::set<Edge> unvisited;
    for (const auto& [edge, owner] : roads_) {
        if (owner == color) {
            unvisited.insert(edge);
        }
    }

    Components components;
    while (!unvisited.empty()) {
        std::vector<Edge> agenda{*unvisited.begin()};
        unvisited.erase(unvisited.begin());
        NodeSet component(*map_, {agenda.front().a, agenda.front().b});
        while (!agenda.empty()) {
            const Edge edge = agenda.back();
            agenda.pop_back();
            for (int node_id : {edge.a, edge.b}) {
                if (is_enemy_node(node_id, color)) {
                    continue;
                }
                for (int neighbor : neighbors(node_id)) {
                    const auto next = unvisited.find(Edge{node_id, neighbor}.normalized());
                    if (next == unvisited.end()) {
                        continue;
                    }
                    component.insert(next->a);
                    component.insert(next->b);
                    agenda.push_back(*next);
                    unvisited.erase(next);
                }
            }
        }
        components.push_back(std::move(component));
    }

    // Isolated friendly buildings still anchor future roads.
    for (const auto& [node_id, building] : buildings_) {
        const bool connected = std::any_of(
            components.begin(),
            components.end(),
            [node = node_id](const NodeSet& component) {
                return component.contains(node);
            });
        if (building.color == color && !connected) {
            components.push_back(NodeSet(*map_, {node_id}));
        }
    }
    components_of(color) = std::move(components);
}

int Board::longest_acyclic_path(
    const NodeSet& component,
    Color color) const {
    int best = 0;
    // The roads of the walk so far, by edge slot.
    InlineVector<std::uint8_t, kInlineEdges> used(map_->land_edges().size(), 0);
    const auto visit = [&](const auto& self, int node, int length) -> void {
        bool able_to_navigate = false;
        for (int neighbor : neighbors(node)) {
            const auto slot = static_cast<std::size_t>(map_->edge_slot(Edge{node, neighbor}));
            if (roads_.at_slot(slot) != color ||
                is_enemy_node(neighbor, color) || used[slot] != 0) {
                continue;
            }
            used[slot] = 1;
            self(self, neighbor, length + 1);
            used[slot] = 0;
            able_to_navigate = true;
        }
        if (!able_to_navigate) {
            best = std::max(best, length);
        }
    };
    for (int node : component) {
        visit(visit, node, 0);
    }
    return best;
}

void Board::restore(
    const std::map<int, BuildingState>& buildings,
    const std::map<Edge, Color>& roads,
    Coordinate robber,
    const std::vector<Color>& road_order) {
    if (map_->tile_at(robber).kind != TileKind::land) {
        throw std::invalid_argument("robber must be on a land tile");
    }
    const auto edge_name = [](Edge edge) {
        return "(" + std::to_string(edge.a) + ", " + std::to_string(edge.b) + ")";
    };
    const std::set<Edge> land_edges(map_->land_edges().begin(), map_->land_edges().end());
    for (const auto& [node_id, building] : buildings) {
        (void)building;
        if (!map_->land_nodes().contains(node_id)) {
            throw std::invalid_argument("node " + std::to_string(node_id) + " is not on land");
        }
        for (int neighbor : neighbors(node_id)) {
            if (buildings.contains(neighbor)) {
                throw std::invalid_argument(
                    "buildings at nodes " + std::to_string(node_id) + " and " +
                    std::to_string(neighbor) + " break the distance rule");
            }
        }
    }
    for (const auto& [edge, color] : roads) {
        (void)color;
        if (edge != edge.normalized() || !land_edges.contains(edge)) {
            throw std::invalid_argument("road " + edge_name(edge) + " is not a land edge");
        }
    }
    // Every road must reach a building of its color. Walk through any node:
    // an opponent's later settlement may have cut the network in two.
    std::set<Edge> unreached;
    for (const auto& [edge, color] : roads) {
        (void)color;
        unreached.insert(edge);
    }
    for (const auto& [node_id, building] : buildings) {
        std::vector<int> agenda{node_id};
        std::set<int> seen{node_id};
        while (!agenda.empty()) {
            const int node = agenda.back();
            agenda.pop_back();
            for (int neighbor : neighbors(node)) {
                const Edge edge = Edge{node, neighbor}.normalized();
                const auto road = roads.find(edge);
                if (road == roads.end() || road->second != building.color) {
                    continue;
                }
                unreached.erase(edge);
                if (seen.insert(neighbor).second) {
                    agenda.push_back(neighbor);
                }
            }
        }
    }
    if (!unreached.empty()) {
        throw std::invalid_argument(
            "road " + edge_name(*unreached.begin()) +
            " does not connect to a building of its color");
    }

    buildings_.clear();
    for (const auto& [node_id, building] : buildings) {
        buildings_.set(node_id, building);
    }
    roads_.clear();
    for (const auto& [edge, color] : roads) {
        roads_.set(edge, color);
    }
    robber_coordinate_ = robber;
    board_buildable_ids_ = NodeSet::all(*map_);
    for (const auto& [node_id, building] : buildings_) {
        (void)building;
        board_buildable_ids_.erase(node_id);
        for (int neighbor : neighbors(node_id)) {
            board_buildable_ids_.erase(neighbor);
        }
    }
    connected_components_.fill({});
    road_lengths_.fill(std::nullopt);
    std::set<Color> colors;
    for (const auto& [node_id, building] : buildings_) {
        (void)node_id;
        colors.insert(building.color);
    }
    for (Color color : colors) {
        rebuild_connected_components(color);
    }
    // As in play, only players who have built a road have a cached length,
    // kept in the order they built their first one: `road_order` first, then
    // any other color with roads.
    std::vector<Color> order = road_order;
    for (const auto& [edge, color] : roads_) {
        (void)edge;
        if (std::find(order.begin(), order.end(), color) == order.end()) {
            order.push_back(color);
        }
    }
    road_order_.clear();
    for (Color color : order) {
        const bool has_road = std::any_of(roads_.begin(), roads_.end(), [color](const auto& road) {
            return road.second == color;
        });
        if (!has_road) {
            continue;
        }
        road_length_of(color) = count_longest_road(color);
        road_order_.push_back(color);
    }
    road_color_.reset();
    road_length_ = 0;
}

void Board::set_longest_road_holder(std::optional<Color> color, std::optional<int> length) {
    if (length.has_value() && (!color.has_value() || *length < 0)) {
        throw std::invalid_argument("a Longest Road length needs a holder and must be >= 0");
    }
    road_color_ = color;
    road_length_ = color.has_value() ? length.value_or(longest_road(*color)) : 0;
}

void Board::retire(Color color) {
    if (const auto entry = std::find(road_order_.begin(), road_order_.end(), color);
        entry != road_order_.end()) {
        road_order_.erase(entry);
    }
    if (road_color_ == color) {
        road_color_.reset();
    }
    decide_longest_road();
}

int Board::count_longest_road(Color color) {
    int best = 0;
    if (!openhex_roads_) {
        for (const auto& component : components_of(color)) {
            best = std::max(best, longest_acyclic_path(component, color));
        }
        return best;
    }
    NodeSet ends(*map_);
    for (const auto& [edge, owner] : roads_) {
        if (owner == color) {
            ends.insert(edge.a);
            ends.insert(edge.b);
        }
    }
    // The roads of the walk so far, by edge slot.
    InlineVector<std::uint8_t, kInlineEdges> used(map_->land_edges().size(), 0);
    const auto visit = [&](const auto& self, int node, int length) -> void {
        best = std::max(best, length);
        for (int neighbor : neighbors(node)) {
            const auto slot = static_cast<std::size_t>(map_->edge_slot(Edge{node, neighbor}));
            if (roads_.at_slot(slot) != color || used[slot] != 0) {
                continue;
            }
            if (is_enemy_node(neighbor, color)) {
                best = std::max(best, length + 1);
                continue;
            }
            used[slot] = 1;
            self(self, neighbor, length + 1);
            used[slot] = 0;
        }
    };
    for (int node : ends) {
        visit(visit, node, 0);
    }
    return best;
}

void Board::decide_longest_road() {
    int best = 4;
    int tied = 0;
    std::optional<Color> longest;
    for (Color candidate : road_order_) {
        const int length = road_length_of(candidate).value();
        if (length > best) {
            best = length;
            tied = 1;
            longest = candidate;
        } else if (length == best) {
            ++tied;
        }
    }
    if (!longest.has_value()) {
        road_color_.reset();
        road_length_ = 0;
        return;
    }
    if (tied > 1) {
        const bool holder_tied = road_color_.has_value() && road_length_of(*road_color_).value() == best;
        longest = holder_tied ? road_color_ : std::nullopt;
    }
    road_color_ = longest;
    road_length_ = best;
}

void Board::set_road_length(Color color, int length) {
    if (!road_length_of(color).has_value()) {
        throw std::invalid_argument("only a color with roads has a road length");
    }
    if (length < 0) {
        throw std::invalid_argument("road lengths must be >= 0");
    }
    road_length_of(color) = length;
}

void Board::set_road_components(Color color, std::vector<std::set<int>> components) {
    for (const auto& component : components) {
        if (component.empty()) {
            throw std::invalid_argument("a road network has nodes");
        }
        for (int node_id : component) {
            if (!map_->land_nodes().contains(node_id)) {
                throw std::invalid_argument(
                    "network node " + std::to_string(node_id) + " is not on land");
            }
        }
    }
    const auto in_network = [&](int node_id) {
        return std::any_of(components.begin(), components.end(), [node_id](const auto& component) {
            return component.contains(node_id);
        });
    };
    for (const auto& [node_id, building] : buildings_) {
        if (building.color == color && !in_network(node_id)) {
            throw std::invalid_argument(
                "building at node " + std::to_string(node_id) + " is in no road network");
        }
    }
    for (const auto& [edge, owner] : roads_) {
        if (owner == color && !in_network(edge.a) && !in_network(edge.b)) {
            throw std::invalid_argument("a road is in no road network");
        }
    }
    components_of(color).clear();
    for (const auto& component : components) {
        NodeSet nodes(*map_);
        for (int node_id : component) {
            nodes.insert(node_id);
        }
        components_of(color).push_back(std::move(nodes));
    }
    if (road_length_of(color).has_value()) {
        int best = 0;
        for (const auto& component : components_of(color)) {
            best = std::max(best, longest_acyclic_path(component, color));
        }
        road_length_of(color) = best;
    }
}

std::vector<std::set<int>> Board::road_components(Color color) const {
    std::vector<std::set<int>> result;
    for (const NodeSet& component : components_of(color)) {
        result.push_back(component.to_set());
    }
    return result;
}

std::vector<std::pair<Color, int>> Board::road_lengths() const {
    std::vector<std::pair<Color, int>> result;
    for (Color color : road_order_) {
        result.emplace_back(color, road_length_of(color).value());
    }
    return result;
}

}  // namespace cppanatron
