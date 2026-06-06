#pragma once
#include <vector>
#include <utility>
#include <functional>

#include "../../core/types.h"
#include "../../core/vector.h"
#include "hnsw_graph.h"

namespace vdb {

/// Greedy search at a single layer - finds the closest node to query
/// starting from the entry point, following edges greedily
idx_t greedy_search(
    const HNSWIndex& index,
    const Vector& query,
    idx_t entry_point,
    size_t layer
);

/// Beam search (search-layer from the HNSW paper)
/// Returns ef closest neighbors at the given layer
/// Result is sorted by distance (closest first)
std::vector<std::pair<idx_t, dist_t>> beam_search(
    const HNSWIndex& index,
    const Vector& query,
    idx_t entry_point,
    size_t layer,
    size_t ef
);

} // namespace vdb
