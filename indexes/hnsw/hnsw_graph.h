#pragma once
#include <vector>
#include <random>
#include <mutex>
#include <cstdint>
#include <memory>

#include "../../core/vector.h"
#include "../../core/distance.h"
#include "../../core/types.h"

namespace vdb {

/// Configuration for the HNSW index
struct HNSWConfig {
    size_t M = 16;              // max connections per layer
    size_t M0 = 32;             // max connections at layer 0 (typically 2*M)
    size_t ef_construction = 200; // beam width during construction
    size_t ef_search = 50;      // beam width during search
    size_t max_elements = 100000;
    float ml = 1.0f / log(16.0f); // level multiplier (1/ln(M))
    DistanceType distance = DistanceType::L2_SCALAR;
    unsigned seed = 42;
};

/// A single node in the HNSW graph
struct HNSWNode {
    idx_t id;
    size_t max_layer;  // highest layer this node exists on
    std::vector<std::vector<idx_t>> neighbors; // neighbors[layer] = list of neighbor ids
};

/// The HNSW graph index
class HNSWIndex {
public:
    explicit HNSWIndex(dim_t dim, HNSWConfig cfg = {});

    /// Insert a vector into the index
    void insert(const Vector& v);

    /// Batch insert
    void build(const std::vector<Vector>& data);

    /// Search for k nearest neighbors
    std::vector<std::pair<idx_t, dist_t>> search(const Vector& query, size_t k) const;

    /// Get number of vectors in the index
    size_t size() const { return num_elements_; }

    /// Get the entry point node id
    idx_t entry_point() const { return entry_point_; }

    /// Get max layer in the graph
    size_t max_level() const { return max_level_; }

    /// Access stored vectors
    const Vector& get_vector(idx_t id) const { return vectors_[id]; }

    /// Access node
    const HNSWNode& get_node(idx_t id) const { return nodes_[id]; }

    /// Serialize to binary file
    void save(const std::string& path) const;

    /// Load from binary file
    static HNSWIndex load(const std::string& path);

private:
    /// Randomly assign a layer for a new node
    size_t random_level();

    /// Compute distance between two stored vectors
    dist_t compute_distance(idx_t a, idx_t b) const;

    /// Compute distance between query and stored vector
    dist_t compute_distance(const Vector& query, idx_t b) const;

    dim_t dim_;
    HNSWConfig cfg_;
    size_t num_elements_ = 0;
    size_t max_level_ = 0;
    idx_t entry_point_ = 0;

    std::vector<Vector> vectors_;
    std::vector<HNSWNode> nodes_;
    mutable std::mt19937 rng_;
};

} // namespace vdb
