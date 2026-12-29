#pragma once
#include <boost/geometry/algorithms/comparable_distance.hpp>
#include <vector>

namespace mini_road {

// Insert the original CARLA segment objects. There is no rasterization,
// simplification, sampling or second projection of the query point.
template<class Tree, class Segments, class IsParking>
void indexParking(Tree& tree, const Segments& elements, IsParking select) {
    for (const auto& element : elements) {
        if (select(element)) tree.InsertElement(element);
    }
}

// A dedicated index avoids traversing a mostly non-parking town for each
// criterion update. A new traversal order must not change tie breaking.
// Boost's nearest results are unordered. Compare the same point-segment
// distances and delegate ties to the original unfiltered tree + predicate.
template<class Tree, class Point, class Original>
auto nearestParking(const Tree& tree, const Point& p, Original original) {
    auto pair = tree.GetNearestNeighbours(p, 2);
    if (pair.size() < 2) return pair;
    const auto a = boost::geometry::comparable_distance(p, pair[0].first);
    const auto b = boost::geometry::comparable_distance(p, pair[1].first);
    if (!(float(a) < float(b)) && !(float(b) < float(a))) return original();
    if (b < a) pair[0] = pair[1];
    pair.pop_back();
    return pair;
}

} // namespace mini_road
