#pragma once
#include <vector>
#include <utility>

#include "../../core/types.h"
#include "../../core/vector.h"

namespace vdb {

/// Simple neighbor selection: keep the closest M neighbors
std::vector<idx_t> select_neighbors_simple(
    const std::vector<std::pair<idx_t, dist_t>>& candidates,
    size_t M
);

/// Heuristic neighbor selection (Algorithm 4 from the HNSW paper)
/// Prefers neighbors that are diverse in direction, not just close
std::vector<idx_t> select_neighbors_heuristic(
    const std::vector<std::pair<idx_t, dist_t>>& candidates,
    size_t M,
    const std::vector<Vector>& vectors,
    dim_t dim
);

} // namespace vdb
