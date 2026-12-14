#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace cppanatron {

/** A set of slots below `Bits`, as bits: stored in place, visited in ascending order. */
template <std::size_t Bits>
class SlotSet {
public:
    [[nodiscard]] constexpr bool test(int slot) const noexcept {
        return ((words_[word(slot)] >> bit(slot)) & 1U) != 0;
    }
    constexpr void set(int slot) noexcept { words_[word(slot)] |= std::uint64_t{1} << bit(slot); }
    constexpr void reset(int slot) noexcept {
        words_[word(slot)] &= ~(std::uint64_t{1} << bit(slot));
    }
    constexpr void clear() noexcept { words_ = {}; }
    [[nodiscard]] constexpr bool any() const noexcept {
        for (std::uint64_t value : words_) {
            if (value != 0) {
                return true;
            }
        }
        return false;
    }
    [[nodiscard]] constexpr int count() const noexcept {
        int total = 0;
        for (std::uint64_t value : words_) {
            total += std::popcount(value);
        }
        return total;
    }
    /** The smallest slot in the set, or -1. */
    [[nodiscard]] constexpr int first() const noexcept {
        for (std::size_t i = 0; i < words_.size(); ++i) {
            if (words_[i] != 0) {
                return static_cast<int>(i * 64U) + std::countr_zero(words_[i]);
            }
        }
        return -1;
    }
    constexpr SlotSet& operator|=(const SlotSet& other) noexcept {
        for (std::size_t i = 0; i < words_.size(); ++i) {
            words_[i] |= other.words_[i];
        }
        return *this;
    }
    /** `visit(slot)` for every slot in the set as it is now, ascending. */
    template <typename Visit>
    constexpr void for_each(Visit&& visit) const {
        for (std::size_t i = 0; i < words_.size(); ++i) {
            for (std::uint64_t rest = words_[i]; rest != 0; rest &= rest - 1U) {
                visit(static_cast<int>(i * 64U) + std::countr_zero(rest));
            }
        }
    }
    [[nodiscard]] constexpr bool operator==(const SlotSet&) const noexcept = default;

private:
    [[nodiscard]] static constexpr std::size_t word(int slot) noexcept {
        return static_cast<std::size_t>(slot) / 64U;
    }
    [[nodiscard]] static constexpr unsigned bit(int slot) noexcept {
        return static_cast<unsigned>(slot) % 64U;
    }

    std::array<std::uint64_t, (Bits + 63U) / 64U> words_{};
};

}  // namespace cppanatron
