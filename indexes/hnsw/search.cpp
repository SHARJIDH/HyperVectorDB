#include "search.h"

#include <queue>
#include <unordered_set>
#include <algorithm>
#include <limits>

namespace vdb {

idx_t greedy_search(
    const HNSWIndex& index,
    const Vector& query,
    idx_t entry_point,
    size_t layer
) {
    idx_t current = entry_point;
    dist_t current_dist = l2_dispatch(query, index.get_vector(current),
                                       DistanceType::L2_SCALAR);

    bool changed = true;
    while (changed) {
        changed = false;
        const auto& neighbors = index.get_node(current).neighbors[layer];
        for (idx_t neighbor : neighbors) {
            dist_t d = l2_dispatch(query, index.get_vector(neighbor),
                                    DistanceType::L2_SCALAR);
            if (d < current_dist) {
                current = neighbor;
                current_dist = d;
                changed = true;
            }
        }
    }

    return current;
}

std::vector<std::pair<idx_t, dist_t>> beam_search(
    const HNSWIndex& index,
    const Vector& query,
    idx_t entry_point,
    size_t layer,
    size_t ef
) {
    // visited set
    std::unordered_set<idx_t> visited;
    visited.insert(entry_point);

    dist_t ep_dist = l2_dispatch(query, index.get_vector(entry_point),
                                  DistanceType::L2_SCALAR);

    // candidates: min-heap (closest on top)
    auto cmp_min = [](const std::pair<idx_t, dist_t>& a, const std::pair<idx_t, dist_t>& b) {
        return a.second > b.second;
    };
    std::priority_queue<std::pair<idx_t, dist_t>,
                        std::vector<std::pair<idx_t, dist_t>>,
                        decltype(cmp_min)> candidates(cmp_min);

    // results: max-heap (farthest on top) -- keeps best ef results
    auto cmp_max = [](const std::pair<idx_t, dist_t>& a, const std::pair<idx_t, dist_t>& b) {
        return a.second < b.second;
    };
    std::priority_queue<std::pair<idx_t, dist_t>,
                        std::vector<std::pair<idx_t, dist_t>>,
                        decltype(cmp_max)> results(cmp_max);

    candidates.emplace(entry_point, ep_dist);
    results.emplace(entry_point, ep_dist);

    while (!candidates.empty()) {
        auto [c_id, c_dist] = candidates.top();
        candidates.pop();

        // If the closest candidate is farther than the farthest result, stop
        dist_t worst_result = results.top().second;
        if (c_dist > worst_result) {
            break;
        }

        // Expand neighbors
        const auto& node = index.get_node(c_id);
        if (layer < node.neighbors.size()) {
            for (idx_t neighbor : node.neighbors[layer]) {
                if (visited.count(neighbor)) continue;
                visited.insert(neighbor);

                dist_t d = l2_dispatch(query, index.get_vector(neighbor),
                                        DistanceType::L2_SCALAR);

                dist_t worst = results.top().second;
                if (results.size() < ef || d < worst) {
                    candidates.emplace(neighbor, d);
                    results.emplace(neighbor, d);
                    if (results.size() > ef) {
                        results.pop();
                    }
                }
            }
        }
    }

    // Extract results sorted by distance
    std::vector<std::pair<idx_t, dist_t>> output;
    output.reserve(results.size());
    while (!results.empty()) {
        output.push_back(results.top());
        results.pop();
    }
    std::sort(output.begin(), output.end(),
              [](const auto& a, const auto& b) { return a.second < b.second; });

    return output;
}

} // namespace vdb
