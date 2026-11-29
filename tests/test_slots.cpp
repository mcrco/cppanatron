// The containers a game keeps its state in (inline_vector.hpp, slots.hpp)
// against the std::vector, std::set and std::map they replace, on a map
// that fits their inline storage and on one that does not; and what they
// are for: a copy of a game allocates only its list of legal actions.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <map>
#include <memory>
#include <new>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cppanatron/board.hpp"
#include "cppanatron/game.hpp"
#include "cppanatron/inline_vector.hpp"
#include "cppanatron/slots.hpp"

namespace {

std::atomic<std::uint64_t> allocations{0};

}  // namespace

// Count every allocation of the process.
void* operator new(std::size_t size) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* pointer = std::malloc(size == 0 ? 1 : size)) {
        return pointer;
    }
    throw std::bad_alloc();
}
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }

namespace {

using cppanatron::Action;
using cppanatron::Board;
using cppanatron::Building;
using cppanatron::BuildingMap;
using cppanatron::BuildingState;
using cppanatron::CatanMap;
using cppanatron::Color;
using cppanatron::Edge;
using cppanatron::Game;
using cppanatron::InlineVector;
using cppanatron::MapType;
using cppanatron::NodeSet;
using cppanatron::RoadMap;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Callable>
void require_throws(Callable callable, const std::string& message) {
    try {
        callable();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error(message);
}

/** A row of `tiles` land tiles: 4 * tiles + 2 land nodes, 5 * tiles + 1 land edges. */
CatanMap row_map(int tiles) {
    cppanatron::MapSpec spec;
    for (int i = 0; i < tiles; ++i) {
        spec.tiles.push_back({.coordinate = {i, -i, 0}, .kind = cppanatron::TileKind::land,
                              .resource = i == 0 ? std::nullopt : std::optional(cppanatron::Resource::ore),
                              .number = i == 0 ? std::nullopt : std::optional(8),
                              .direction = std::nullopt, .port_resource = std::nullopt});
    }
    return CatanMap::from_spec(spec);
}

/** The base map, inside the inline storage, and a row of 60 tiles, beyond it. */
std::vector<CatanMap> maps() {
    std::vector<CatanMap> result;
    result.push_back(CatanMap::build(MapType::base, 3));
    result.push_back(row_map(60));
    require(result[0].land_node_list().size() <= cppanatron::kInlineNodes &&
                result[0].land_edges().size() <= cppanatron::kInlineEdges,
            "the base map fits the inline storage");
    require(result[1].land_node_list().size() == 242 && result[1].land_edges().size() == 301,
            "a row of 60 tiles is larger than the inline storage");
    return result;
}

void test_inline_vector_reads_like_a_vector() {
    InlineVector<std::string, 4> list;
    std::vector<std::string> reference;
    const auto same = [&] {
        return list.size() == reference.size() && list == reference &&
               std::vector<std::string>(list) == reference && list.empty() == reference.empty();
    };
    std::mt19937_64 rng(5);
    // Grow past the inline four and shrink back, again and again.
    for (int step = 0; step < 4000; ++step) {
        const std::string value = "value " + std::to_string(step);
        const auto draw = rng() % 8;
        const bool grow = (step / 40) % 2 == 0;
        if (reference.empty() || draw < (grow ? 5U : 2U)) {
            list.push_back(value);
            reference.push_back(value);
        } else if (draw == 5) {
            const auto at = static_cast<std::ptrdiff_t>(rng() % reference.size());
            list.erase(list.begin() + at);
            reference.erase(reference.begin() + at);
        } else if (draw == 6) {
            const auto at = static_cast<std::ptrdiff_t>(rng() % (reference.size() + 1));
            list.insert(list.begin() + at, 2, value);
            reference.insert(reference.begin() + at, 2, value);
        } else {
            list.pop_back();
            reference.pop_back();
        }
        require(same(), "an inline vector holds what the vector holds");
        if (!reference.empty()) {
            require(list.front() == reference.front() && list.back() == reference.back() &&
                        list.at(reference.size() - 1) == reference.back(),
                    "front, back and at read the vector's elements");
        }
        const InlineVector<std::string, 4> copy = list;
        require(copy == list && !(copy < list) && !(list < copy), "a copy is equal");
    }
    require_throws([&] { (void)list.at(list.size()); }, "at checks its index");
    list.clear();
    require(list.empty() && list == std::vector<std::string>{}, "clear empties the list");
    list.resize(6, "six");
    require(list == std::vector<std::string>(6, "six"), "resize fills with the value");
    const InlineVector<int, 2> shorter{1, 2};
    const InlineVector<int, 2> longer{1, 2, 0};
    const InlineVector<int, 2> larger{1, 3};
    require(shorter < longer && longer < larger && shorter != longer,
            "lists order like vectors, inline or not");
}

void test_node_set_reads_like_a_set() {
    for (const CatanMap& map : maps()) {
        const auto& nodes = map.land_node_list();
        NodeSet set(map);
        std::set<int> reference;
        require(set.empty() && set.begin() == set.end(), "a new set is empty");
        std::mt19937_64 rng(11);
        for (int step = 0; step < 3000; ++step) {
            const int node = nodes[rng() % nodes.size()];
            if (rng() % 3 == 0) {
                set.erase(node);
                reference.erase(node);
            } else {
                set.insert(node);
                reference.insert(node);
            }
            require(set.contains(node) == reference.contains(node) &&
                        set.size() == reference.size() && set.empty() == reference.empty(),
                    "a node set holds what the set holds");
            if (step % 50 == 0) {
                require(std::equal(set.begin(), set.end(), reference.begin(), reference.end()) &&
                            set.to_set() == reference,
                        "a node set iterates in ascending order");
            }
        }
        const NodeSet all = NodeSet::all(map);
        require(all.to_set() == map.land_nodes(), "all holds every land node");
        NodeSet other(map, {nodes.front(), nodes.back()});
        other.insert(set);
        reference.insert({nodes.front(), nodes.back()});
        require(other.to_set() == reference, "inserting a set is their union");
        const int off_land = map.num_node_ids();
        require(!all.contains(off_land) && !all.contains(-1), "only land nodes are in a set");
        require_throws([&] { set.insert(off_land); }, "a set takes only land nodes");
    }
}

void test_slot_maps_read_like_maps() {
    const std::vector<CatanMap> boards = maps();
    for (const CatanMap& map : boards) {
        const auto& nodes = map.land_node_list();
        const auto& edges = map.land_edges();
        BuildingMap buildings(map);
        RoadMap roads(map);
        std::map<int, BuildingState> building_reference;
        std::map<Edge, Color> road_reference;
        require(buildings.empty() && roads.begin() == roads.end(), "a new map is empty");
        std::mt19937_64 rng(13);
        for (int step = 0; step < 600; ++step) {
            const int node = nodes[rng() % nodes.size()];
            const Edge edge = edges[rng() % edges.size()];
            const BuildingState building{cppanatron::kColors[rng() % 6],
                                         rng() % 2 == 0 ? Building::settlement : Building::city};
            const Color color = cppanatron::kColors[rng() % 6];
            buildings.set(node, building);
            building_reference[node] = building;
            roads.set(edge, color);
            road_reference[edge] = color;
            require(buildings.get(node) == building && buildings.contains(node) &&
                        buildings.find(node)->second == building &&
                        buildings.size() == building_reference.size(),
                    "a building map holds what the map holds");
            require(roads.get(edge) == color && (*roads.find(edge)).first == edge &&
                        roads.at_slot(static_cast<std::size_t>(map.edge_slot(edge))) == color,
                    "a road map holds what the map holds");
            const int other = nodes[rng() % nodes.size()];
            require(buildings.contains(other) == building_reference.contains(other) &&
                        (buildings.find(other) == buildings.end()) ==
                            !building_reference.contains(other),
                    "a node without a building is not in the map");
        }
        require(buildings == building_reference && roads == road_reference,
                "slot maps equal the maps they replace");
        require(std::equal(roads.begin(), roads.end(), road_reference.begin(), road_reference.end(),
                           [](const auto& lhs, const auto& rhs) {
                               return lhs.first == rhs.first && lhs.second == rhs.second;
                           }),
                "a road map iterates in ascending edge order");
        const Edge road = road_reference.begin()->first;
        require(!roads.contains(Edge{road.b, road.a}) && roads.find(Edge{road.b, road.a}) == roads.end(),
                "roads are kept smaller node first");
        require(!buildings.contains(map.num_node_ids()) && !buildings.get(-1).has_value(),
                "a node off the map has no building");
        require_throws([&] { buildings.set(map.num_node_ids(), {}); }, "buildings stand on land");

        // The same contents on another object of the same map are equal.
        const CatanMap twin = CatanMap::from_spec(map.spec());
        RoadMap twin_roads(twin);
        for (const auto& [edge, color] : road_reference) {
            twin_roads.set(edge, color);
        }
        require(twin_roads == roads, "road maps of equal maps compare by content");
        twin_roads.set(road, roads.get(road) == Color::red ? Color::blue : Color::red);
        require(!(twin_roads == roads), "a different road makes them differ");
        roads.clear();
        require(roads.empty() && !roads.contains(road), "clear empties the map");
    }
}

void test_a_board_keeps_any_number_of_road_networks() {
    for (const CatanMap& map : maps()) {
        Board board(std::make_shared<const CatanMap>(map));
        std::vector<std::set<int>> networks;
        for (std::size_t i = 0; i < 7; ++i) {
            networks.push_back({map.land_node_list()[3 * i], map.land_node_list()[3 * i + 1]});
        }
        board.set_road_components(Color::white, networks);
        require(board.road_components(Color::white) == networks, "seven networks, in order");
        require(board.road_components(Color::red).empty(), "the others have none");
        const Board copy = board;
        require(copy.road_components(Color::white) == networks, "a copy keeps them");
    }
}

void test_a_game_copy_allocates_only_its_legal_actions() {
    Game game({Color::red, Color::blue, Color::white}, MapType::base, 2024);
    std::mt19937_64 rng(7);
    for (int step = 0; step < 400 && !game.winning_color().has_value(); ++step) {
        const auto before = allocations.load();
        {
            const std::vector<Action> actions = game.playable_actions();
            (void)actions;
        }
        const auto for_actions = allocations.load() - before;
        {
            const Game copy = game;
            (void)copy;
        }
        const auto for_game = allocations.load() - before - for_actions;
        require(for_game == for_actions,
                "a copy of a game allocates only its list of legal actions");
        game.execute(game.playable_actions()[rng() % game.playable_actions().size()]);
    }
}

}  // namespace

int main() {
    try {
        test_inline_vector_reads_like_a_vector();
        test_node_set_reads_like_a_set();
        test_slot_maps_read_like_maps();
        test_a_board_keeps_any_number_of_road_networks();
        test_a_game_copy_allocates_only_its_legal_actions();
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    std::cout << "cppanatron slots tests passed\n";
    return 0;
}
