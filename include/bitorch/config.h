#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

#define BITORCH_VERSION_MAJOR 1
#define BITORCH_VERSION_MINOR 0
#define BITORCH_VERSION_PATCH 0
#define BITORCH_VERSION_STRING "1.0.0"

namespace bitorch {

/// Straight-Through Estimator (STE) variants for binary backward pass.
enum class STEType : int {
    /// Clipped STE (HardTanh): d/dx sign(x) = 1 if |x| <= 1 else 0
    Clipped = 0,
    /// Bi-Real Net ApproxSign: d/dx sign(x) = 2 - 2|x| if |x| <= 1 else 0
    ApproxSign = 1,
    /// Identity STE (unclipped): d/dx sign(x) = 1
    Identity = 2,
    /// Tanh STE: d/dx sign(x) = 1 - tanh^2(x)
    Tanh = 3
};

inline STEType parse_ste_type(const std::string& name) {
    if (name == "clipped" || name == "ste" || name == "hardtanh") {
        return STEType::Clipped;
    } else if (name == "approx_sign" || name == "bireal" || name == "approx") {
        return STEType::ApproxSign;
    } else if (name == "identity" || name == "straight") {
        return STEType::Identity;
    } else if (name == "tanh" || name == "tanh_ste") {
        return STEType::Tanh;
    }
    throw std::invalid_argument(
        "Unknown STE '" + name + "' (expected 'clipped', 'approx_sign', 'identity' or 'tanh')");
}

inline std::string ste_type_name(STEType t) {
    switch (t) {
        case STEType::Clipped: return "clipped";
        case STEType::ApproxSign: return "approx_sign";
        case STEType::Identity: return "identity";
        case STEType::Tanh: return "tanh";
    }
    return "approx_sign";
}

/// Number of 64-bit words required to store `n` bits (CPU layout).
inline constexpr int64_t num_words_u64(int64_t n) {
    return (n + 63) / 64;
}

/// Number of 32-bit words required to store `n` bits (CUDA layout).
inline constexpr int64_t num_words_u32(int64_t n) {
    return (n + 31) / 32;
}

/// Query runtime/compile-time hardware backend capabilities.
struct BackendInfo {
    bool has_avx2 = false;
    bool has_popcnt = false;
    bool has_openmp = false;
    bool has_cuda = false;
    int cpu_threads = 1;
};

BackendInfo get_backend_info();

} // namespace bitorch
