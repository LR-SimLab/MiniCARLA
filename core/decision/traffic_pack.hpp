#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>

namespace carla_lite {
// rows is the ordered result of the live CARLA LocalizationStage call.
// No rolling cache of actor plans. The table contains immutable road geometry.
inline bool gather_plan(const int32_t* rows, int n, int size, int capacity,
                        const float* points, const uint64_t* nodes, const uint8_t* options,
                        float* dest, uint64_t* graph, uint8_t* commands) noexcept {
    if (n <= 0 || n > capacity) return false;
    for (int i = 0; i < n; ++i) {
        const int64_t j = rows[i];
        if (j < 0 || j >= size) return false;
        std::memcpy(dest + 5*i, points + 5*j, 5*sizeof(float));
        std::memcpy(graph + 3*i, nodes + 3*j, 3*sizeof(uint64_t));
        commands[i] = options[j];
    }
    return true;
}

// Preserve the float/3.6f quotient on the MotionPlanStage boundary.
inline float velocity(double kmh) noexcept {
    return static_cast<float>(kmh) / 3.6f;
}

// Same individual rounding boundaries as _Vector.__sub__().length().
// Compile without contraction. The BasicAgent polygon and PID are untouched.
inline float vector_distance(double dx, double dy, double dz) noexcept {
    const float x = static_cast<float>(dx), y = static_cast<float>(dy), z = static_cast<float>(dz);
    const float xy = x*x + y*y;
    const float sq = xy + z*z;
    return static_cast<float>(std::sqrt(static_cast<double>(sq)));
}
} // namespace carla_lite
