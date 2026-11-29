#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>

#include "cppanatron/inline_vector.hpp"
#include "cppanatron/map.hpp"

// A board's sets and maps of nodes and edges, stored by the map's compact
// slots (CatanMap::node_slot, edge_slot) inside the board instead of in
// std::set and std::map nodes on the heap: a search copies the board for
// every node of its tree. Slots ascend with node ids and with edges, so
// these iterate in the order of the containers they replace. The storage
// is inline for maps of up to kInlineNodes land nodes and kInlineEdges land
// edges (the base game has 54 and 72, a hexagon of radius 3 has 96 and 132)
// and on the heap beyond.

namespace cppanatron {

inline constexpr std::size_t kInlineNodes = 128;
inline constexpr std::size_t kInlineEdges = 192;

/**
 * A set of land nodes of one map: a bit per node slot. Reads like a
 * std::set<int> of node ids; an id that is not a land node is never in it.
 */
class NodeSet {
public:
    class const_iterator {
    public:
        using iterator_category = std::input_iterator_tag;
        using value_type = int;
        using difference_type = std::ptrdiff_t;
        using pointer = const int*;
        using reference = int;

        const_iterator() = default;
        [[nodiscard]] int operator*() const {
            const auto slot = 64 * word_ + static_cast<std::size_t>(std::countr_zero(bits_));
            return set_->map_->land_node_list()[slot];
        }
        const_iterator& operator++() {
            bits_ &= bits_ - 1;
            skip_empty_words();
            return *this;
        }
        const_iterator operator++(int) {
            const const_iterator before = *this;
            ++*this;
            return before;
        }
        bool operator==(const const_iterator&) const = default;

    private:
        friend class NodeSet;
        const_iterator(const NodeSet* set, std::size_t word) : set_(set), word_(word) {
            if (word_ < set_->words_.size()) {
                bits_ = set_->words_[word_];
                skip_empty_words();
            }
        }
        void skip_empty_words() {
            while (bits_ == 0 && ++word_ < set_->words_.size()) {
                bits_ = set_->words_[word_];
            }
        }

        const NodeSet* set_{};
        std::size_t word_{};
        /** The nodes of word_ not yet visited. */
        std::uint64_t bits_{};
    };
    using iterator = const_iterator;
    using value_type = int;

    NodeSet() = default;
    /** The empty set, or the given nodes, of `map`. */
    explicit NodeSet(const CatanMap& map, std::initializer_list<int> nodes = {})
        : map_(&map), words_((map.land_node_list().size() + 63) / 64, 0) {
        for (int node_id : nodes) {
            insert(node_id);
        }
    }
    /** Every land node of `map`. */
    [[nodiscard]] static NodeSet all(const CatanMap& map) {
        NodeSet result(map);
        const std::size_t count = map.land_node_list().size();
        for (std::size_t word = 0; word < result.words_.size(); ++word) {
            const std::size_t left = count - 64 * word;
            result.words_[word] = left >= 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << left) - 1;
        }
        return result;
    }

    [[nodiscard]] bool contains(int node_id) const noexcept {
        const int slot = map_ == nullptr ? -1 : map_->node_slot(node_id);
        return slot >= 0 && (words_[word_of(slot)] & bit_of(slot)) != 0;
    }
    void insert(int node_id) {
        const int slot = map_ == nullptr ? -1 : map_->node_slot(node_id);
        if (slot < 0) {
            throw std::invalid_argument("a node set holds land nodes of its map");
        }
        words_[word_of(slot)] |= bit_of(slot);
    }
    /** Add every node of `other`, a set of the same map. */
    void insert(const NodeSet& other) {
        if (other.map_ != map_) {
            throw std::invalid_argument("node sets of different maps");
        }
        for (std::size_t word = 0; word < words_.size(); ++word) {
            words_[word] |= other.words_[word];
        }
    }
    void erase(int node_id) noexcept {
        const int slot = map_ == nullptr ? -1 : map_->node_slot(node_id);
        if (slot >= 0) {
            words_[word_of(slot)] &= ~bit_of(slot);
        }
    }

    [[nodiscard]] bool empty() const noexcept {
        for (const std::uint64_t word : words_) {
            if (word != 0) {
                return false;
            }
        }
        return true;
    }
    [[nodiscard]] std::size_t size() const noexcept {
        std::size_t count = 0;
        for (const std::uint64_t word : words_) {
            count += static_cast<std::size_t>(std::popcount(word));
        }
        return count;
    }
    [[nodiscard]] const_iterator begin() const { return {this, 0}; }
    [[nodiscard]] const_iterator end() const { return {this, words_.size()}; }
    [[nodiscard]] std::set<int> to_set() const { return {begin(), end()}; }

private:
    [[nodiscard]] static std::size_t word_of(int slot) noexcept { return static_cast<std::size_t>(slot) / 64; }
    [[nodiscard]] static std::uint64_t bit_of(int slot) noexcept {
        return std::uint64_t{1} << (static_cast<unsigned>(slot) % 64U);
    }

    const CatanMap* map_{};
    InlineVector<std::uint64_t, kInlineNodes / 64> words_;
};

/** A map's land nodes as the keys of a SlotMap. */
struct NodeSlots {
    using Key = int;
    static constexpr std::size_t kInline = kInlineNodes;
    [[nodiscard]] static std::size_t count(const CatanMap& map) noexcept { return map.land_node_list().size(); }
    [[nodiscard]] static int slot(const CatanMap& map, int node_id) noexcept { return map.node_slot(node_id); }
    [[nodiscard]] static int key(const CatanMap& map, std::size_t slot) { return map.land_node_list()[slot]; }
};

/** A map's land edges, each with its smaller node first, as the keys of a SlotMap. */
struct EdgeSlots {
    using Key = Edge;
    static constexpr std::size_t kInline = kInlineEdges;
    [[nodiscard]] static std::size_t count(const CatanMap& map) noexcept { return map.land_edges().size(); }
    [[nodiscard]] static int slot(const CatanMap& map, Edge edge) noexcept {
        return edge.a <= edge.b ? map.edge_slot(edge) : -1;
    }
    [[nodiscard]] static Edge key(const CatanMap& map, std::size_t slot) { return map.land_edges()[slot]; }
};

/**
 * What stands on the land nodes (Slots = NodeSlots) or land edges
 * (EdgeSlots) of one map: an optional value per slot. Reads like a
 * std::map from node id or edge to Value, in ascending key order, with
 * elements made on the way (an iterator yields a pair, not a reference to
 * one). A key off the map is never in it.
 */
template <typename Slots, typename Value>
class SlotMap {
public:
    using key_type = typename Slots::Key;
    using mapped_type = Value;
    using value_type = std::pair<key_type, Value>;

    class const_iterator {
    public:
        using iterator_category = std::input_iterator_tag;
        using value_type = SlotMap::value_type;
        using difference_type = std::ptrdiff_t;
        using reference = value_type;
        /** Holds the element `->` points at. */
        struct pointer {
            value_type element;
            [[nodiscard]] const value_type* operator->() const noexcept { return &element; }
        };

        const_iterator() = default;
        [[nodiscard]] value_type operator*() const {
            return {Slots::key(*owner_->map_, slot_), *owner_->values_[slot_]};
        }
        [[nodiscard]] pointer operator->() const { return {**this}; }
        const_iterator& operator++() {
            ++slot_;
            skip_empty_slots();
            return *this;
        }
        const_iterator operator++(int) {
            const const_iterator before = *this;
            ++*this;
            return before;
        }
        bool operator==(const const_iterator&) const = default;

    private:
        friend class SlotMap;
        const_iterator(const SlotMap* owner, std::size_t slot) : owner_(owner), slot_(slot) {}
        void skip_empty_slots() {
            while (slot_ < owner_->values_.size() && !owner_->values_[slot_].has_value()) {
                ++slot_;
            }
        }

        const SlotMap* owner_{};
        std::size_t slot_{};
    };
    using iterator = const_iterator;

    SlotMap() = default;
    /** Nothing on any slot of `map`. */
    explicit SlotMap(const CatanMap& map) : map_(&map), values_(Slots::count(map)) {}

    [[nodiscard]] const_iterator begin() const {
        const_iterator first(this, 0);
        first.skip_empty_slots();
        return first;
    }
    [[nodiscard]] const_iterator end() const { return {this, values_.size()}; }
    [[nodiscard]] const_iterator find(const key_type& key) const {
        const int slot = slot_of(key);
        return slot >= 0 && values_[static_cast<std::size_t>(slot)].has_value()
                   ? const_iterator(this, static_cast<std::size_t>(slot))
                   : end();
    }
    [[nodiscard]] bool contains(const key_type& key) const { return get(key).has_value(); }
    /** The value at `key`, if any. */
    [[nodiscard]] std::optional<Value> get(const key_type& key) const {
        const int slot = slot_of(key);
        return slot < 0 ? std::nullopt : values_[static_cast<std::size_t>(slot)];
    }
    /** The value at a slot of the map (CatanMap::node_slot or edge_slot), if any. */
    [[nodiscard]] const std::optional<Value>& at_slot(std::size_t slot) const { return values_[slot]; }
    [[nodiscard]] std::size_t size() const noexcept {
        std::size_t count = 0;
        for (const auto& value : values_) {
            count += value.has_value() ? 1 : 0;
        }
        return count;
    }
    [[nodiscard]] bool empty() const noexcept { return size() == 0; }

    /** Put `value` at `key`, replacing what is there. */
    void set(const key_type& key, Value value) {
        const int slot = slot_of(key);
        if (slot < 0) {
            throw std::invalid_argument("a slot map holds land nodes or land edges of its map");
        }
        values_[static_cast<std::size_t>(slot)] = value;
    }
    void clear() noexcept {
        for (auto& value : values_) {
            value.reset();
        }
    }

    explicit operator std::map<key_type, Value>() const { return {begin(), end()}; }

    /** The same keys with the same values, as for the std::map this replaces. */
    friend bool operator==(const SlotMap& lhs, const SlotMap& rhs) {
        if (lhs.map_ == rhs.map_) {
            return lhs.values_ == rhs.values_;
        }
        auto left = lhs.begin();
        auto right = rhs.begin();
        for (; left != lhs.end() && right != rhs.end(); ++left, ++right) {
            if (*left != *right) {
                return false;
            }
        }
        return left == lhs.end() && right == rhs.end();
    }
    friend bool operator==(const SlotMap& lhs, const std::map<key_type, Value>& rhs) {
        return static_cast<std::map<key_type, Value>>(lhs) == rhs;
    }

private:
    [[nodiscard]] int slot_of(const key_type& key) const noexcept {
        return map_ == nullptr ? -1 : Slots::slot(*map_, key);
    }

    const CatanMap* map_{};
    InlineVector<std::optional<Value>, Slots::kInline> values_;
};

}  // namespace cppanatron
