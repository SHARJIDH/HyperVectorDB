#pragma once
#include <string>
#include <vector>
#include <memory>
#include <variant>

#include "../core/vector.h"
#include "../core/types.h"

namespace vdb {

/// Supported index types
enum class IndexType {
    LINEAR_SCAN,
    KD_TREE,
    IVF,
    HNSW,
    PQ
};

/// Configuration for creating a VectorDB instance
struct VectorDBConfig {
    dim_t dim = 128;
    IndexType index_type = IndexType::HNSW;

    // HNSW params
    size_t hnsw_M = 16;
    size_t hnsw_ef_construction = 200;
    size_t hnsw_ef_search = 50;

    // IVF params
    size_t ivf_nlist = 100;
    size_t ivf_nprobe = 10;

    // PQ params
    size_t pq_M = 8;        // number of subspaces
    size_t pq_ksub = 256;   // centroids per subspace

    // General
    DistanceType distance = DistanceType::L2_SCALAR;
};

/// Search result: vector ID + distance
struct SearchResult {
    idx_t id;
    dist_t distance;
};

/// The unified VectorDB interface.
/// Wraps all index types behind a single API for insert, search, save, load.
class VectorDB {
public:
    /// Create a new database with given config
    explicit VectorDB(const VectorDBConfig& config);
    ~VectorDB();

    // Non-copyable, movable
    VectorDB(const VectorDB&) = delete;
    VectorDB& operator=(const VectorDB&) = delete;
    VectorDB(VectorDB&&) noexcept;
    VectorDB& operator=(VectorDB&&) noexcept;

    /// Insert a single vector. Returns the assigned ID.
    idx_t insert(const std::vector<float>& data);

    /// Insert a batch of vectors. Returns the first assigned ID.
    idx_t insert_batch(const std::vector<std::vector<float>>& data);

    /// Search for k nearest neighbors. Returns results sorted by distance.
    std::vector<SearchResult> search(const std::vector<float>& query, size_t k) const;

    /// Train the index (required for IVF and PQ before search is effective).
    /// Call after inserting training data.
    void train();

    /// Save the database to disk
    void save(const std::string& path) const;

    /// Load a database from disk
    static VectorDB load(const std::string& path);

    /// Get number of vectors
    size_t size() const;

    /// Get dimension
    dim_t dim() const { return config_.dim; }

    /// Get index type
    IndexType index_type() const { return config_.index_type; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    VectorDBConfig config_;
};

} // namespace vdb
