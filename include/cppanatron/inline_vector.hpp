#pragma once

#include <algorithm>
#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace cppanatron {

/**
 * A vector of at most N trivially copyable elements, stored in place: no
 * allocation, and a copy is a copy of bytes. It has std::vector's interface
 * where the engine uses it, and compares like one (by its elements in use).
 * Growing past N throws std::length_error.
 */
template <typename T, std::size_t N>
class InlineVector {
    static_assert(std::is_trivially_copyable_v<T>);
    static_assert(N <= UINT16_MAX);

public:
    using value_type = T;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using reference = T&;
    using const_reference = const T&;
    using pointer = T*;
    using const_pointer = const T*;
    using iterator = T*;
    using const_iterator = const T*;

    constexpr InlineVector() noexcept = default;
    /** `count` value-initialized elements. */
    constexpr explicit InlineVector(std::size_t count) { resize(count); }
    constexpr InlineVector(std::initializer_list<T> values) {
        insert(end(), values.begin(), values.end());
    }
    template <typename Iterator>
    constexpr InlineVector(Iterator first, Iterator last) {
        insert(end(), first, last);
    }

    [[nodiscard]] static constexpr std::size_t capacity() noexcept { return N; }
    [[nodiscard]] constexpr std::size_t size() const noexcept { return size_; }
    [[nodiscard]] constexpr bool empty() const noexcept { return size_ == 0; }

    [[nodiscard]] constexpr T* data() noexcept { return items_.data(); }
    [[nodiscard]] constexpr const T* data() const noexcept { return items_.data(); }
    [[nodiscard]] constexpr iterator begin() noexcept { return data(); }
    [[nodiscard]] constexpr const_iterator begin() const noexcept { return data(); }
    [[nodiscard]] constexpr iterator end() noexcept { return data() + size_; }
    [[nodiscard]] constexpr const_iterator end() const noexcept { return data() + size_; }

    [[nodiscard]] constexpr T& operator[](std::size_t index) noexcept { return items_[index]; }
    [[nodiscard]] constexpr const T& operator[](std::size_t index) const noexcept {
        return items_[index];
    }
    [[nodiscard]] constexpr T& at(std::size_t index) {
        check_index(index);
        return items_[index];
    }
    [[nodiscard]] constexpr const T& at(std::size_t index) const {
        check_index(index);
        return items_[index];
    }
    [[nodiscard]] constexpr T& front() noexcept { return items_[0]; }
    [[nodiscard]] constexpr const T& front() const noexcept { return items_[0]; }
    [[nodiscard]] constexpr T& back() noexcept { return items_[size_ - 1U]; }
    [[nodiscard]] constexpr const T& back() const noexcept { return items_[size_ - 1U]; }

    constexpr void clear() noexcept {
        // Unused slots stay value-initialized, so equal vectors are equal bytes.
        std::fill(begin(), end(), T{});
        size_ = 0;
    }
    constexpr void resize(std::size_t count) {
        check_room(count);
        if (count < size_) {
            std::fill(data() + count, end(), T{});
        }
        size_ = static_cast<std::uint16_t>(count);
    }
    constexpr void push_back(const T& value) {
        check_room(size_ + std::size_t{1});
        items_[size_++] = value;
    }
    constexpr void pop_back() noexcept { items_[--size_] = T{}; }

    constexpr iterator erase(const_iterator position) noexcept {
        const iterator at = begin() + (position - begin());
        std::move(at + 1, end(), at);
        pop_back();
        return at;
    }
    /** `count` copies of `value` before `position`. */
    constexpr iterator insert(const_iterator position, std::size_t count, const T& value) {
        const iterator at = open(position, count);
        std::fill(at, at + count, value);
        return at;
    }
    template <typename Iterator>
        requires(!std::is_integral_v<Iterator>)
    constexpr iterator insert(const_iterator position, Iterator first, Iterator last) {
        const iterator at = open(position, static_cast<std::size_t>(std::distance(first, last)));
        std::copy(first, last, at);
        return at;
    }

    /** The elements as a std::vector. */
    [[nodiscard]] operator std::vector<T>() const { return {begin(), end()}; }  // NOLINT
    [[nodiscard]] bool operator==(const std::vector<T>& other) const noexcept {
        return std::equal(begin(), end(), other.begin(), other.end());
    }
    [[nodiscard]] constexpr bool operator==(const InlineVector& other) const noexcept {
        return std::equal(begin(), end(), other.begin(), other.end());
    }
    [[nodiscard]] constexpr auto operator<=>(const InlineVector& other) const noexcept {
        return std::lexicographical_compare_three_way(begin(), end(), other.begin(), other.end());
    }

private:
    constexpr void check_room(std::size_t count) const {
        if (count > N) {
            throw std::length_error("an inline vector is full");
        }
    }
    constexpr void check_index(std::size_t index) const {
        if (index >= size_) {
            throw std::out_of_range("inline vector index out of range");
        }
    }
    constexpr iterator open(const_iterator position, std::size_t count) {
        check_room(size_ + count);
        const iterator at = begin() + (position - begin());
        std::move_backward(at, end(), end() + count);
        size_ = static_cast<std::uint16_t>(size_ + count);
        return at;
    }

    std::array<T, N> items_{};
    std::uint16_t size_{};
};

}  // namespace cppanatron
