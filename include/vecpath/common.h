// Basic types and constants shared by all modules.
#pragma once

#include <chrono>
#include <cstdint>
#include <limits>

namespace vecpath {

using u32 = std::uint32_t;
using u64 = std::uint64_t;

inline constexpr double kInf = std::numeric_limits<double>::infinity();
inline constexpr float kInfF = std::numeric_limits<float>::infinity();

// Wall-clock seconds (only used for build-time reporting, never inside a timed query).
inline double now_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// Default cap on source-side + candidate-side pops per query (all methods that have a pop cap).
inline constexpr u64 kDefaultMaxPops = 500000;

}  // namespace vecpath
