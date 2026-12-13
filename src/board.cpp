#include "cppanatron/board.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace cppanatron {

Board::Board(std::shared_ptr<const CatanMap> map) : map_(std::move(map)) {
    if (map_ == nullptr) {
        throw std::invalid_argument("board needs a map");
    }
    if (map_->num_nodes() > kMaxLandNodes ||
        map_->land_edges().size() > static_cast<std::size_t>(kMaxLandEdges)) {
        throw std::invalid_argument(
            "a board plays on at most " + std::to_string(kMaxLandNodes) + " land nodes and " +
            std::to_string(kMaxLandEdges) + " land edges");
    }
    num_nodes_ = map_->num_nodes();
    num_edges_ = static_cast<int>(map_->land_edges().size());
    reset_buildable();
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

void Board::reset_buildable() noexcept {
    buildable_.clear();
    for (int slot = 0; slot < num_nodes_; ++slot) {
        buildable_.set(slot);
    }
}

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

std::optional<BuildingState> Board::building_at(int node_id) const noexcept {
    const int slot = map_->node_slot(node_id);
    if (slot < 0 || node_owner_[static_cast<std::size_t>(slot)] == 0) {
        return std::nullopt;
    }
    return BuildingState{
        static_cast<Color>(node_owner_[static_cast<std::size_t>(slot)] - 1U),
        cities_.test(slot) ? Building::city : Building::settlement};
}

std::optional<Color> Board::node_color(int node_id) const {
    const int slot = map_->node_slot(node_id);
    if (slot < 0 || node_owner_[static_cast<std::size_t>(slot)] == 0) {
        return std::nullopt;
    }
    return static_cast<Color>(node_owner_[static_cast<std::size_t>(slot)] - 1U);
}

std::optional<Color> Board::edge_color(Edge edge) const {
    const int slot = map_->edge_slot(edge);
    if (slot < 0 || edge_owner_[static_cast<std::size_t>(slot)] == 0) {
        return std::nullopt;
    }
    return static_cast<Color>(edge_owner_[static_cast<std::size_t>(slot)] - 1U);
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

NodeSet Board::network_nodes(Color color) const noexcept {
    NodeSet nodes;
    for (int i = 0; i < num_networks_; ++i) {
        if (network_color_[static_cast<std::size_t>(i)] == color) {
            nodes |= networks_[static_cast<std::size_t>(i)];
        }
    }
    return nodes;
}

int Board::network_index(int node_slot, Color color) const noexcept {
    for (int i = 0; i < num_networks_; ++i) {
        if (network_color_[static_cast<std::size_t>(i)] == color &&
            networks_[static_cast<std::size_t>(i)].test(node_slot)) {
            return i;
        }
    }
    return -1;
}

void Board::add_network(Color color, const NodeSet& nodes) {
    if (num_networks_ == kMaxRoadNetworks) {
        throw std::length_error(
            "a board holds at most " + std::to_string(kMaxRoadNetworks) + " road networks");
    }
    networks_[static_cast<std::size_t>(num_networks_)] = nodes;
    network_color_[static_cast<std::size_t>(num_networks_)] = color;
    ++num_networks_;
}

void Board::remove_network(int index) noexcept {
    for (int i = index; i + 1 < num_networks_; ++i) {
        networks_[static_cast<std::size_t>(i)] = networks_[static_cast<std::size_t>(i + 1)];
        network_color_[static_cast<std::size_t>(i)] =
            network_color_[static_cast<std::size_t>(i + 1)];
    }
    --num_networks_;
    // Unused entries stay empty, so equal boards are equal bytes.
    networks_[static_cast<std::size_t>(num_networks_)].clear();
    network_color_[static_cast<std::size_t>(num_networks_)] = Color{};
}

void Board::remove_networks(Color color) noexcept {
    for (int i = num_networks_ - 1; i >= 0; --i) {
        if (network_color_[static_cast<std::size_t>(i)] == color) {
            remove_network(i);
        }
    }
}

std::vector<int> Board::buildable_node_ids(Color color, bool initial_build_phase) const {
    std::vector<int> result;
    const NodeSet network = initial_build_phase ? NodeSet{} : network_nodes(color);
    const auto& node_ids = map_->land_node_list();
    buildable_.for_each([&](int slot) {
        if (initial_build_phase || network.test(slot)) {
            result.push_back(node_ids[static_cast<std::size_t>(slot)]);
        }
    });
    return result;
}

std::vector<Edge> Board::buildable_edges(Color color) const {
    std::vector<Edge> result;
    const NodeSet network = network_nodes(color);
    // Roads extend from the player's network but never through an
    // opponent's building.
    const auto expandable = [&](int slot) { return network.test(slot) && !enemy_slot(slot, color); };
    const auto& edges = map_->land_edges();
    for (int slot = 0; slot < num_edges_; ++slot) {
        if (edge_owner_[static_cast<std::size_t>(slot)] != 0) {
            continue;
        }
        const auto [a, b] = map_->edge_node_slots(slot);
        if (expandable(a) || expandable(b)) {
            result.push_back(edges[static_cast<std::size_t>(slot)]);
        }
    }
    return result;
}

std::set<std::optional<Resource>> Board::player_port_resources(Color color) const {
    std::set<std::optional<Resource>> result;
    const std::uint8_t ports = player_ports(color);
    if ((ports & kGenericPortBit) != 0) {
        result.insert(std::nullopt);
    }
    for (Resource resource : kResources) {
        if (((ports >> static_cast<unsigned>(resource)) & 1U) != 0) {
            result.insert(resource);
        }
    }
    return result;
}

void Board::build_settlement(Color color, int node_id, bool initial_build_phase) {
    const int slot = map_->node_slot(node_id);
    if (slot < 0 || !buildable_.test(slot) ||
        (!initial_build_phase && network_index(slot, color) < 0)) {
        throw std::invalid_argument("invalid settlement placement");
    }
    if (node_owner_[static_cast<std::size_t>(slot)] != 0) {
        throw std::invalid_argument("building already exists at node");
    }
    const NodeLinks& links = map_->node_links(slot);
    if (initial_build_phase && num_networks_ == kMaxRoadNetworks) {
        throw std::length_error(
            "a board holds at most " + std::to_string(kMaxRoadNetworks) + " road networks");
    }
    node_owner_[static_cast<std::size_t>(slot)] = owner_code(color);
    ++num_buildings_;
    ports_[static_cast<std::size_t>(color)] |= map_->node_ports(node_id);
    if (initial_build_phase) {
        NodeSet nodes;
        nodes.set(slot);
        add_network(color, nodes);
    } else {
        // Roads of each other color at this node, by color.
        std::array<int, 6> adjacent_roads{};
        for (std::size_t i = 0; i < links.count; ++i) {
            const std::uint8_t owner = edge_owner_[static_cast<std::size_t>(links.edges[i])];
            if (owner != 0 && owner != owner_code(color)) {
                ++adjacent_roads[owner - 1U];
            }
        }
        // An opponent's settlement can split a road network. Rebuild the cut
        // player's components from the authoritative roads and buildings rather
        // than editing the cache incrementally, which earlier cuts and cycles
        // can leave with overlapping or missing nodes.
        for (std::size_t owner = 0; owner < adjacent_roads.size(); ++owner) {
            if (adjacent_roads[owner] < 2) {
                continue;
            }
            const Color road_color = static_cast<Color>(owner);
            rebuild_connected_components(road_color);

            length_of(road_color) = count_longest_road(road_color);
            if (openhex_roads_) {
                decide_longest_road();
                continue;
            }
            // Catanatron's max(road_lengths.items()): the first longest in the
            // order the players built their first road, even below five.
            road_color_.reset();
            road_length_ = 0;
            for (Color candidate : road_order_) {
                const int length = road_lengths_[static_cast<std::size_t>(candidate)];
                if (!road_color_.has_value() || length > road_length_) {
                    road_color_ = candidate;
                    road_length_ = length;
                }
            }
        }
    }
    buildable_.reset(slot);
    for (std::size_t i = 0; i < links.count; ++i) {
        buildable_.reset(links.nodes[i]);
    }
}

void Board::build_road(Color color, Edge edge) {
    edge = edge.normalized();
    const int slot = map_->edge_slot(edge);
    if (slot < 0 || edge_owner_[static_cast<std::size_t>(slot)] != 0) {
        throw std::invalid_argument("invalid road placement");
    }
    const auto [a, b] = map_->edge_node_slots(slot);
    int a_index = network_index(a, color);
    int b_index = network_index(b, color);
    const bool a_enemy = enemy_slot(a, color);
    const bool b_enemy = enemy_slot(b, color);
    if (!((a_index >= 0 && !a_enemy) || (b_index >= 0 && !b_enemy))) {
        throw std::invalid_argument("invalid road placement");
    }
    edge_owner_[static_cast<std::size_t>(slot)] = owner_code(color);
    ++num_roads_;

    int chosen_index = -1;
    if (a_index < 0 && !a_enemy) {
        if (b_index < 0) {
            throw std::logic_error("road is disconnected from player network");
        }
        chosen_index = b_index;
        networks_[static_cast<std::size_t>(chosen_index)].set(a);
    } else if (b_index < 0 && !b_enemy) {
        if (a_index < 0) {
            throw std::logic_error("road is disconnected from player network");
        }
        chosen_index = a_index;
        networks_[static_cast<std::size_t>(chosen_index)].set(b);
    } else if (a_index >= 0 && b_index >= 0 && a_index != b_index) {
        chosen_index = a_index;
        networks_[static_cast<std::size_t>(chosen_index)] |=
            networks_[static_cast<std::size_t>(b_index)];
        remove_network(b_index);
        if (b_index < chosen_index) {
            --chosen_index;
        }
    } else {
        chosen_index = a_index >= 0 ? a_index : b_index;
        if (chosen_index < 0) {
            throw std::logic_error("road is disconnected from player network");
        }
    }

    const int candidate_length =
        longest_acyclic_path(networks_[static_cast<std::size_t>(chosen_index)], color);
    if (!has_length(color)) {
        road_order_.push_back(color);
    }
    if (openhex_roads_) {
        length_of(color) = count_longest_road(color);
        decide_longest_road();
        return;
    }
    int& cached_length = length_of(color);
    cached_length = std::max(cached_length, candidate_length);
    if (candidate_length >= 5 && candidate_length > road_length_) {
        road_color_ = color;
        road_length_ = candidate_length;
    }
}

void Board::build_city(Color color, int node_id) {
    const int slot = map_->node_slot(node_id);
    if (slot < 0 || node_owner_[static_cast<std::size_t>(slot)] != owner_code(color) ||
        cities_.test(slot)) {
        throw std::invalid_argument("city requires a friendly settlement");
    }
    cities_.set(slot);
}

int Board::longest_road(Color color) const {
    return has_length(color) ? road_lengths_[static_cast<std::size_t>(color)] : 0;
}

void Board::rebuild_connected_components(Color color) {
    EdgeSet unvisited;
    for (int slot = 0; slot < num_edges_; ++slot) {
        if (edge_owner_[static_cast<std::size_t>(slot)] == owner_code(color)) {
            unvisited.set(slot);
        }
    }

    std::array<NodeSet, kMaxRoadNetworks> components{};
    int count = 0;
    const auto add = [&](const NodeSet& component) {
        if (count == kMaxRoadNetworks) {
            throw std::length_error(
                "a board holds at most " + std::to_string(kMaxRoadNetworks) + " road networks");
        }
        components[static_cast<std::size_t>(count++)] = component;
    };
    std::array<std::int16_t, kMaxLandEdges> agenda{};
    while (unvisited.any()) {
        const int first = unvisited.first();
        unvisited.reset(first);
        int pending = 0;
        agenda[static_cast<std::size_t>(pending++)] = static_cast<std::int16_t>(first);
        NodeSet component;
        {
            const auto [a, b] = map_->edge_node_slots(first);
            component.set(a);
            component.set(b);
        }
        while (pending > 0) {
            const int edge = agenda[static_cast<std::size_t>(--pending)];
            const auto [a, b] = map_->edge_node_slots(edge);
            for (int node : {a, b}) {
                if (enemy_slot(node, color)) {
                    continue;
                }
                const NodeLinks& links = map_->node_links(node);
                for (std::size_t i = 0; i < links.count; ++i) {
                    const int next = links.edges[i];
                    if (!unvisited.test(next)) {
                        continue;
                    }
                    component.set(node);
                    component.set(links.nodes[i]);
                    agenda[static_cast<std::size_t>(pending++)] = static_cast<std::int16_t>(next);
                    unvisited.reset(next);
                }
            }
        }
        add(component);
    }

    // Isolated friendly buildings still anchor future roads.
    for (int slot = 0; slot < num_nodes_; ++slot) {
        if (node_owner_[static_cast<std::size_t>(slot)] != owner_code(color)) {
            continue;
        }
        bool connected = false;
        for (int i = 0; i < count && !connected; ++i) {
            connected = components[static_cast<std::size_t>(i)].test(slot);
        }
        if (!connected) {
            NodeSet component;
            component.set(slot);
            add(component);
        }
    }
    int others = 0;
    for (int i = 0; i < num_networks_; ++i) {
        others += network_color_[static_cast<std::size_t>(i)] == color ? 0 : 1;
    }
    if (others + count > kMaxRoadNetworks) {
        throw std::length_error(
            "a board holds at most " + std::to_string(kMaxRoadNetworks) + " road networks");
    }
    remove_networks(color);
    for (int i = 0; i < count; ++i) {
        add_network(color, components[static_cast<std::size_t>(i)]);
    }
}

void Board::walk_road(int node_slot, int length, Color color, EdgeSet& used, int& best) const {
    bool able_to_navigate = false;
    const NodeLinks& links = map_->node_links(node_slot);
    for (std::size_t i = 0; i < links.count; ++i) {
        const int edge = links.edges[i];
        const int neighbor = links.nodes[i];
        if (edge_owner_[static_cast<std::size_t>(edge)] != owner_code(color) ||
            enemy_slot(neighbor, color) || used.test(edge)) {
            continue;
        }
        used.set(edge);
        walk_road(neighbor, length + 1, color, used, best);
        used.reset(edge);
        able_to_navigate = true;
    }
    if (!able_to_navigate) {
        best = std::max(best, length);
    }
}

void Board::walk_openhex_road(
    int node_slot, int length, Color color, EdgeSet& used, int& best) const {
    best = std::max(best, length);
    const NodeLinks& links = map_->node_links(node_slot);
    for (std::size_t i = 0; i < links.count; ++i) {
        const int edge = links.edges[i];
        const int neighbor = links.nodes[i];
        if (edge_owner_[static_cast<std::size_t>(edge)] != owner_code(color) || used.test(edge)) {
            continue;
        }
        if (enemy_slot(neighbor, color)) {
            best = std::max(best, length + 1);
            continue;
        }
        used.set(edge);
        walk_openhex_road(neighbor, length + 1, color, used, best);
        used.reset(edge);
    }
}

int Board::longest_acyclic_path(const NodeSet& component, Color color) const {
    int best = 0;
    EdgeSet used;
    component.for_each([&](int node) { walk_road(node, 0, color, used, best); });
    return best;
}

void Board::restore(
    const std::map<int, BuildingState>& buildings,
    const std::map<Edge, Color>& roads,
    Coordinate robber,
    std::span<const Color> road_order) {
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
        for (int neighbor : map_->neighbors(node_id)) {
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
            for (int neighbor : map_->neighbors(node)) {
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

    node_owner_ = {};
    cities_.clear();
    edge_owner_ = {};
    ports_ = {};
    num_buildings_ = 0;
    num_roads_ = 0;
    reset_buildable();
    for (const auto& [node_id, building] : buildings) {
        const int slot = map_->node_slot(node_id);
        node_owner_[static_cast<std::size_t>(slot)] = owner_code(building.color);
        if (building.building == Building::city) {
            cities_.set(slot);
        }
        ++num_buildings_;
        ports_[static_cast<std::size_t>(building.color)] |= map_->node_ports(node_id);
        buildable_.reset(slot);
        const NodeLinks& links = map_->node_links(slot);
        for (std::size_t i = 0; i < links.count; ++i) {
            buildable_.reset(links.nodes[i]);
        }
    }
    for (const auto& [edge, color] : roads) {
        edge_owner_[static_cast<std::size_t>(map_->edge_slot(edge))] = owner_code(color);
        ++num_roads_;
    }
    robber_coordinate_ = robber;
    while (num_networks_ > 0) {
        remove_network(num_networks_ - 1);
    }
    road_lengths_ = {};
    has_length_ = 0;
    std::set<Color> colors;
    for (const auto& [node_id, building] : buildings) {
        (void)node_id;
        colors.insert(building.color);
    }
    for (Color color : colors) {
        rebuild_connected_components(color);
    }
    // As in play, only players who have built a road have a cached length,
    // kept in the order they built their first one: `road_order` first, then
    // any other color with roads.
    std::vector<Color> order(road_order.begin(), road_order.end());
    for (const auto& [edge, color] : roads) {
        (void)edge;
        if (std::find(order.begin(), order.end(), color) == order.end()) {
            order.push_back(color);
        }
    }
    road_order_.clear();
    for (Color color : order) {
        const bool has_road = std::any_of(roads.begin(), roads.end(), [color](const auto& road) {
            return road.second == color;
        });
        if (!has_road) {
            continue;
        }
        length_of(color) = count_longest_road(color);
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
    const auto entry = std::find(road_order_.begin(), road_order_.end(), color);
    if (entry != road_order_.end()) {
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
        for (int i = 0; i < num_networks_; ++i) {
            if (network_color_[static_cast<std::size_t>(i)] == color) {
                best = std::max(
                    best, longest_acyclic_path(networks_[static_cast<std::size_t>(i)], color));
            }
        }
        return best;
    }
    NodeSet ends;
    for (int slot = 0; slot < num_edges_; ++slot) {
        if (edge_owner_[static_cast<std::size_t>(slot)] == owner_code(color)) {
            const auto [a, b] = map_->edge_node_slots(slot);
            ends.set(a);
            ends.set(b);
        }
    }
    EdgeSet used;
    ends.for_each([&](int node) { walk_openhex_road(node, 0, color, used, best); });
    return best;
}

void Board::decide_longest_road() {
    int best = 4;
    int tied = 0;
    std::optional<Color> longest;
    for (Color candidate : road_order_) {
        const int length = road_lengths_[static_cast<std::size_t>(candidate)];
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
        if (road_color_.has_value() && !has_length(*road_color_)) {
            throw std::out_of_range("the Longest Road holder has no road length");
        }
        const bool holder_tied =
            road_color_.has_value() &&
            road_lengths_[static_cast<std::size_t>(*road_color_)] == best;
        longest = holder_tied ? road_color_ : std::nullopt;
    }
    road_color_ = longest;
    road_length_ = best;
}

void Board::set_road_length(Color color, int length) {
    if (!has_length(color)) {
        throw std::invalid_argument("only a color with roads has a road length");
    }
    if (length < 0) {
        throw std::invalid_argument("road lengths must be >= 0");
    }
    road_lengths_[static_cast<std::size_t>(color)] = length;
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
    for (const auto& [node_id, building] : buildings()) {
        if (building.color == color && !in_network(node_id)) {
            throw std::invalid_argument(
                "building at node " + std::to_string(node_id) + " is in no road network");
        }
    }
    for (const auto& [edge, owner] : roads()) {
        if (owner == color && !in_network(edge.a) && !in_network(edge.b)) {
            throw std::invalid_argument("a road is in no road network");
        }
    }
    int others = 0;
    for (int i = 0; i < num_networks_; ++i) {
        others += network_color_[static_cast<std::size_t>(i)] == color ? 0 : 1;
    }
    if (static_cast<std::size_t>(others) + components.size() >
        static_cast<std::size_t>(kMaxRoadNetworks)) {
        throw std::invalid_argument(
            "a board holds at most " + std::to_string(kMaxRoadNetworks) + " road networks");
    }
    remove_networks(color);
    for (const auto& component : components) {
        NodeSet nodes;
        for (int node_id : component) {
            nodes.set(map_->node_slot(node_id));
        }
        add_network(color, nodes);
    }
    if (has_length(color)) {
        int best = 0;
        for (int i = 0; i < num_networks_; ++i) {
            if (network_color_[static_cast<std::size_t>(i)] == color) {
                best = std::max(
                    best, longest_acyclic_path(networks_[static_cast<std::size_t>(i)], color));
            }
        }
        road_lengths_[static_cast<std::size_t>(color)] = best;
    }
}

std::vector<std::set<int>> Board::road_components(Color color) const {
    std::vector<std::set<int>> result;
    const auto& node_ids = map_->land_node_list();
    for (int i = 0; i < num_networks_; ++i) {
        if (network_color_[static_cast<std::size_t>(i)] != color) {
            continue;
        }
        std::set<int> nodes;
        networks_[static_cast<std::size_t>(i)].for_each(
            [&](int slot) { nodes.insert(node_ids[static_cast<std::size_t>(slot)]); });
        result.push_back(std::move(nodes));
    }
    return result;
}

std::vector<std::pair<Color, int>> Board::road_lengths() const {
    std::vector<std::pair<Color, int>> result;
    for (Color color : road_order_) {
        result.emplace_back(color, road_lengths_[static_cast<std::size_t>(color)]);
    }
    return result;
}

}  // namespace cppanatron
