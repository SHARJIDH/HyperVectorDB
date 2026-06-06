#pragma once
#include <vector>
#include <cstdint>
#include <string>

#include "../core/vector.h"
#include "../core/distance.h"
#include "../core/types.h"

namespace vdb {

/// Product Quantization Index
/// Splits vectors into M subspaces, trains a codebook per subspace,
/// then encodes vectors as M-byte codes for fast approximate search.
class PQIndex {
public:
    /// @param dim      Original vector dimension
    /// @param M        Number of subspaces (must divide dim evenly)
    /// @param ksub     Number of centroids per subspace (typically 256)
    PQIndex(dim_t dim, size_t M = 8, size_t ksub = 256);

    /// Train codebooks using k-means on training data
    void train(const std::vector<Vector>& data, size_t max_iters = 20);

    /// Add a vector (encodes it into PQ codes)
    void add(const Vector& v);

    /// Batch add
    void add_batch(const std::vector<Vector>& data);

    /// Search for k approximate nearest neighbors using ADC (Asymmetric Distance Computation)
    std::vector<std::pair<idx_t, dist_t>> search(const Vector& query, size_t k) const;

    /// Get the number of encoded vectors
    size_t size() const { return num_vectors_; }

    /// Check if trained
    bool is_trained() const { return trained_; }

    /// Serialize to file
    void save(const std::string& path) const;

    /// Load from file
    static PQIndex load(const std::string& path);

private:
    /// Encode a single vector into PQ codes
    std::vector<uint8_t> encode(const Vector& v) const;

    /// Compute distance table: for each subspace, distance from query subvector to each centroid
    std::vector<std::vector<dist_t>> compute_distance_table(const Vector& query) const;

    dim_t dim_;
    size_t M_;          // number of subspaces
    size_t ksub_;       // centroids per subspace (max 256 for uint8 codes)
    size_t dsub_;       // dimension per subspace = dim / M
    bool trained_ = false;
    size_t num_vectors_ = 0;

    // Codebooks: codebooks_[m][k] is the k-th centroid for subspace m
    // Stored as flat array: codebooks_[m * ksub * dsub + k * dsub + d]
    std::vector<float> codebooks_;

    // Encoded vectors: codes_[i * M + m] = centroid index for vector i, subspace m
    std::vector<uint8_t> codes_;
};

} // namespace vdb
