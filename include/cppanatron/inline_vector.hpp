#pragma once

#include <algorithm>
#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace cppanatron {

/**
 * A vector whose first N elements live inside it, for the short lists of a
 * game's state: a search copies the game for every node, and copying a list
 * of up to N elements allocates nothing. A list that outgrows N moves to
 * the heap whole (and stays there until it is empty), so any length works.
 * It reads like the std::vector it replaces and converts to and from one.
 */
template <typename T, std::size_t N>
class InlineVector {
    // std::vector<bool> packs its bits: it could not hold the overflow.
    static_assert(!std::is_same_v<T, bool>, "InlineVector<bool> is not supported; use std::uint8_t");

public:
    using value_type = T;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using reference = T&;
    using const_reference = const T&;
    using iterator = T*;
    using const_iterator = const T*;

    InlineVector() = default;
    explicit InlineVector(size_type count, const T& value = T()) { resize(count, value); }
    InlineVector(std::initializer_list<T> values) : InlineVector(values.begin(), values.end()) {}
    InlineVector(const std::vector<T>& values) : InlineVector(values.begin(), values.end()) {}
    template <std::input_iterator Iterator>
    InlineVector(Iterator first, Iterator last) {
        for (; first != last; ++first) {
            push_back(*first);
        }
    }

    operator std::vector<T>() const { return std::vector<T>(begin(), end()); }

    [[nodiscard]] size_type size() const noexcept { return heap_.empty() ? size_ : heap_.size(); }
    [[nodiscard]] bool empty() const noexcept { return size() == 0; }
    [[nodiscard]] T* data() noexcept { return heap_.empty() ? inline_.data() : heap_.data(); }
    [[nodiscard]] const T* data() const noexcept { return heap_.empty() ? inline_.data() : heap_.data(); }
    [[nodiscard]] iterator begin() noexcept { return data(); }
    [[nodiscard]] iterator end() noexcept { return data() + size(); }
    [[nodiscard]] const_iterator begin() const noexcept { return data(); }
    [[nodiscard]] const_iterator end() const noexcept { return data() + size(); }
    [[nodiscard]] T& operator[](size_type index) noexcept { return data()[index]; }
    [[nodiscard]] const T& operator[](size_type index) const noexcept { return data()[index]; }
    [[nodiscard]] T& at(size_type index) { return data()[checked(index)]; }
    [[nodiscard]] const T& at(size_type index) const { return data()[checked(index)]; }
    [[nodiscard]] T& front() noexcept { return data()[0]; }
    [[nodiscard]] const T& front() const noexcept { return data()[0]; }
    [[nodiscard]] T& back() noexcept { return data()[size() - 1]; }
    [[nodiscard]] const T& back() const noexcept { return data()[size() - 1]; }

    void push_back(T value) {
        if (!heap_.empty()) {
            heap_.push_back(std::move(value));
        } else if (size_ < N) {
            inline_[size_++] = std::move(value);
        } else {
            heap_.reserve(2 * N + 1);
            heap_.assign(std::make_move_iterator(inline_.begin()), std::make_move_iterator(inline_.end()));
            heap_.push_back(std::move(value));
            inline_.fill(T());
            size_ = 0;
        }
    }

    void pop_back() {
        if (!heap_.empty()) {
            heap_.pop_back();
        } else {
            // An unused slot holds a default value: nothing stale is copied or kept alive.
            inline_[--size_] = T();
        }
    }

    iterator erase(const_iterator position) {
        const auto index = static_cast<size_type>(position - begin());
        std::move(begin() + index + 1, end(), begin() + index);
        pop_back();
        return begin() + index;
    }

    /** `count` copies of `value` before `position`. */
    iterator insert(const_iterator position, size_type count, const T& value) {
        const auto index = static_cast<size_type>(position - begin());
        for (size_type i = 0; i < count; ++i) {
            push_back(value);
        }
        std::rotate(begin() + index, end() - count, end());
        return begin() + index;
    }

    void resize(size_type count, const T& value = T()) {
        while (size() > count) {
            pop_back();
        }
        while (size() < count) {
            push_back(value);
        }
    }

    void clear() noexcept { resize(0); }

    friend bool operator==(const InlineVector& lhs, const InlineVector& rhs) {
        return std::equal(lhs.begin(), lhs.end(), rhs.begin(), rhs.end());
    }
    friend bool operator==(const InlineVector& lhs, const std::vector<T>& rhs) {
        return std::equal(lhs.begin(), lhs.end(), rhs.begin(), rhs.end());
    }
    friend auto operator<=>(const InlineVector& lhs, const InlineVector& rhs) {
        return std::lexicographical_compare_three_way(lhs.begin(), lhs.end(), rhs.begin(), rhs.end());
    }

private:
    [[nodiscard]] size_type checked(size_type index) const {
        if (index >= size()) {
            throw std::out_of_range("InlineVector index out of range");
        }
        return index;
    }

    std::array<T, N> inline_{};
    /** Every element once there are more than N; empty otherwise. */
    std::vector<T> heap_;
    /** Elements in inline_ (0 while they are in heap_). */
    std::uint32_t size_{};
};

}  // namespace cppanatron
