#include "neighbor_selection.h"
#include "../../core/distance.h"

#include <algorithm>
#include <queue>

namespace vdb {

std::vector<idx_t> select_neighbors_simple(
    const std::vector<std::pair<idx_t, dist_t>>& candidates,
    size_t M
) {
    // Sort candidates by distance (ascending)
    auto sorted = candidates;
    std::sort(sorted.begin(), sorted.end(),
              [](const auto& a, const auto& b) { return a.second < b.second; });

    std::vector<idx_t> result;
    result.reserve(std::min(M, sorted.size()));
    for (size_t i = 0; i < std::min(M, sorted.size()); ++i) {
        result.push_back(sorted[i].first);
    }
    return result;
}

std::vector<idx_t> select_neighbors_heuristic(
    const std::vector<std::pair<idx_t, dist_t>>& candidates,
    size_t M,
    const std::vector<Vector>& vectors,
    dim_t dim
) {
    if (candidates.size() <= M) {
        std::vector<idx_t> result;
        result.reserve(candidates.size());
        for (const auto& c : candidates) {
            result.push_back(c.first);
        }
        return result;
    }

    // Working queue: min-heap by distance (closest first)
    auto cmp = [](const std::pair<idx_t, dist_t>& a, const std::pair<idx_t, dist_t>& b) {
        return a.second > b.second;
    };
    std::priority_queue<std::pair<idx_t, dist_t>,
                        std::vector<std::pair<idx_t, dist_t>>,
                        decltype(cmp)> working(cmp, candidates);

    std::vector<idx_t> result;
    result.reserve(M);

    // Greedily select neighbors that are closer to the target than
    // to any previously selected neighbor (diversity heuristic)
    while (!working.empty() && result.size() < M) {
        auto [cand_id, cand_dist] = working.top();
        working.pop();

        bool good = true;
        for (idx_t selected_id : result) {
            dist_t dist_to_selected = l2_distance(vectors[cand_id], vectors[selected_id]);
            if (dist_to_selected < cand_dist) {
                good = false;
                break;
            }
        }

        if (good) {
            result.push_back(cand_id);
        }
    }

    // If we didn't get enough from the heuristic, fill with closest remaining
    if (result.size() < M) {
        // Reset working queue
        std::priority_queue<std::pair<idx_t, dist_t>,
                            std::vector<std::pair<idx_t, dist_t>>,
                            decltype(cmp)> remaining(cmp);
        
        for (const auto& c : candidates) {
            bool already_selected = false;
            for (idx_t s : result) {
                if (c.first == s) { already_selected = true; break; }
            }
            if (!already_selected) {
                remaining.push(c);
            }
        }

        while (!remaining.empty() && result.size() < M) {
            result.push_back(remaining.top().first);
            remaining.pop();
        }
    }

    return result;
}

} // namespace vdb
