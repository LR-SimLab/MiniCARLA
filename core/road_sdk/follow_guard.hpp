#pragma once
#include <stdexcept>

namespace mini_road {
// Map::GetNext/GetPrevious enumerate recursively, before a caller can check
// vector size. Keep a per-call budget even when a cycle has no usable length.
// A rejected query returns no partial results. Normal branch order is CARLA's.
struct FollowGuard {
    inline static thread_local unsigned depth = 0;
    inline static thread_local unsigned visits = 0;
    FollowGuard() {
        if (!depth) visits = 0;
        if (depth >= 256 || visits >= 16384)
            throw std::length_error("LibCarla waypoint traversal too large");
        ++visits;
        ++depth;
    }
    ~FollowGuard() { --depth; }
    FollowGuard(const FollowGuard&) = delete;
    FollowGuard& operator=(const FollowGuard&) = delete;
};
}
