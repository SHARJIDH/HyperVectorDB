#include "pq.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <numeric>

namespace vdb {

PQIndex::PQIndex(dim_t dim, size_t M, size_t ksub)
    : dim_(dim), M_(M), ksub_(ksub) {
    assert(dim % M == 0 && "Dimension must be divisible by M");
    assert(ksub <= 256 && "ksub must fit in uint8_t");
    dsub_ = dim / M;
    codebooks_.resize(M_ * ksub_ * dsub_, 0.0f);
}

void PQIndex::train(const std::vector<Vector>& data, size_t max_iters) {
    assert(!data.empty());
    assert(data[0].dim == dim_);

    std::mt19937 rng(42);
    size_t n = data.size();

    // Train each subspace independently with k-means
    for (size_t m = 0; m < M_; ++m) {
        size_t offset = m * dsub_;
        float* codebook = codebooks_.data() + m * ksub_ * dsub_;

        // Initialize centroids randomly from data
        std::vector<size_t> indices(n);
        std::iota(indices.begin(), indices.end(), 0);
        std::shuffle(indices.begin(), indices.end(), rng);

        for (size_t k = 0; k < ksub_ && k < n; ++k) {
            const float* src = data[indices[k]].raw() + offset;
            std::memcpy(codebook + k * dsub_, src, dsub_ * sizeof(float));
        }

        // K-means iterations
        std::vector<size_t> assignments(n);
        std::vector<size_t> counts(ksub_);

        for (size_t iter = 0; iter < max_iters; ++iter) {
            // Assignment step: assign each subvector to nearest centroid
            bool changed = false;
            for (size_t i = 0; i < n; ++i) {
                const float* subvec = data[i].raw() + offset;
                dist_t best_dist = std::numeric_limits<dist_t>::max();
                size_t best_k = 0;

                for (size_t k = 0; k < ksub_; ++k) {
                    const float* centroid = codebook + k * dsub_;
                    dist_t d = 0.0f;
                    for (size_t d_idx = 0; d_idx < dsub_; ++d_idx) {
                        float diff = subvec[d_idx] - centroid[d_idx];
                        d += diff * diff;
                    }
                    if (d < best_dist) {
                        best_dist = d;
                        best_k = k;
                    }
                }

                if (assignments[i] != best_k) {
                    assignments[i] = best_k;
                    changed = true;
                }
            }

            if (!changed) break;

            // Update step: recompute centroids
            std::fill(codebook, codebook + ksub_ * dsub_, 0.0f);
            std::fill(counts.begin(), counts.end(), 0);

            for (size_t i = 0; i < n; ++i) {
                size_t k = assignments[i];
                const float* subvec = data[i].raw() + offset;
                float* centroid = codebook + k * dsub_;
                for (size_t d_idx = 0; d_idx < dsub_; ++d_idx) {
                    centroid[d_idx] += subvec[d_idx];
                }
                counts[k]++;
            }

            for (size_t k = 0; k < ksub_; ++k) {
                if (counts[k] > 0) {
                    float* centroid = codebook + k * dsub_;
                    for (size_t d_idx = 0; d_idx < dsub_; ++d_idx) {
                        centroid[d_idx] /= static_cast<float>(counts[k]);
                    }
                }
            }
        }
    }

    trained_ = true;
}

std::vector<uint8_t> PQIndex::encode(const Vector& v) const {
    assert(trained_);
    assert(v.dim == dim_);

    std::vector<uint8_t> code(M_);

    for (size_t m = 0; m < M_; ++m) {
        size_t offset = m * dsub_;
        const float* subvec = v.raw() + offset;
        const float* codebook = codebooks_.data() + m * ksub_ * dsub_;

        dist_t best_dist = std::numeric_limits<dist_t>::max();
        uint8_t best_k = 0;

        for (size_t k = 0; k < ksub_; ++k) {
            const float* centroid = codebook + k * dsub_;
            dist_t d = 0.0f;
            for (size_t d_idx = 0; d_idx < dsub_; ++d_idx) {
                float diff = subvec[d_idx] - centroid[d_idx];
                d += diff * diff;
            }
            if (d < best_dist) {
                best_dist = d;
                best_k = static_cast<uint8_t>(k);
            }
        }
        code[m] = best_k;
    }

    return code;
}

void PQIndex::add(const Vector& v) {
    assert(trained_);
    auto code = encode(v);
    codes_.insert(codes_.end(), code.begin(), code.end());
    num_vectors_++;
}

void PQIndex::add_batch(const std::vector<Vector>& data) {
    for (const auto& v : data) {
        add(v);
    }
}

std::vector<std::vector<dist_t>> PQIndex::compute_distance_table(const Vector& query) const {
    assert(query.dim == dim_);

    // distance_table[m][k] = L2 distance from query subvector m to centroid k
    std::vector<std::vector<dist_t>> table(M_, std::vector<dist_t>(ksub_));

    for (size_t m = 0; m < M_; ++m) {
        size_t offset = m * dsub_;
        const float* subquery = query.raw() + offset;
        const float* codebook = codebooks_.data() + m * ksub_ * dsub_;

        for (size_t k = 0; k < ksub_; ++k) {
            const float* centroid = codebook + k * dsub_;
            dist_t d = 0.0f;
            for (size_t d_idx = 0; d_idx < dsub_; ++d_idx) {
                float diff = subquery[d_idx] - centroid[d_idx];
                d += diff * diff;
            }
            table[m][k] = d;
        }
    }

    return table;
}

std::vector<std::pair<idx_t, dist_t>> PQIndex::search(const Vector& query, size_t k) const {
    assert(trained_);
    if (num_vectors_ == 0) return {};

    // Precompute distance table (ADC)
    auto table = compute_distance_table(query);

    // Compute approximate distance to each encoded vector
    // Using max-heap to keep top-k closest
    auto cmp = [](const std::pair<idx_t, dist_t>& a, const std::pair<idx_t, dist_t>& b) {
        return a.second < b.second;
    };
    std::priority_queue<std::pair<idx_t, dist_t>,
                        std::vector<std::pair<idx_t, dist_t>>,
                        decltype(cmp)> heap(cmp);

    for (size_t i = 0; i < num_vectors_; ++i) {
        dist_t approx_dist = 0.0f;
        const uint8_t* code = codes_.data() + i * M_;
        for (size_t m = 0; m < M_; ++m) {
            approx_dist += table[m][code[m]];
        }

        if (heap.size() < k) {
            heap.emplace(static_cast<idx_t>(i), approx_dist);
        } else if (approx_dist < heap.top().second) {
            heap.pop();
            heap.emplace(static_cast<idx_t>(i), approx_dist);
        }
    }

    // Extract results
    std::vector<std::pair<idx_t, dist_t>> results;
    results.reserve(heap.size());
    while (!heap.empty()) {
        results.push_back(heap.top());
        heap.pop();
    }
    std::sort(results.begin(), results.end(),
              [](const auto& a, const auto& b) { return a.second < b.second; });

    return results;
}

void PQIndex::save(const std::string& path) const {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot open file: " + path);

    ofs.write(reinterpret_cast<const char*>(&dim_), sizeof(dim_));
    ofs.write(reinterpret_cast<const char*>(&M_), sizeof(M_));
    ofs.write(reinterpret_cast<const char*>(&ksub_), sizeof(ksub_));
    ofs.write(reinterpret_cast<const char*>(&dsub_), sizeof(dsub_));
    ofs.write(reinterpret_cast<const char*>(&trained_), sizeof(trained_));
    ofs.write(reinterpret_cast<const char*>(&num_vectors_), sizeof(num_vectors_));

    // Codebooks
    ofs.write(reinterpret_cast<const char*>(codebooks_.data()),
              codebooks_.size() * sizeof(float));

    // Codes
    ofs.write(reinterpret_cast<const char*>(codes_.data()), codes_.size());
}

PQIndex PQIndex::load(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open file: " + path);

    dim_t dim;
    size_t M, ksub, dsub, num_vectors;
    bool trained;

    ifs.read(reinterpret_cast<char*>(&dim), sizeof(dim));
    ifs.read(reinterpret_cast<char*>(&M), sizeof(M));
    ifs.read(reinterpret_cast<char*>(&ksub), sizeof(ksub));
    ifs.read(reinterpret_cast<char*>(&dsub), sizeof(dsub));
    ifs.read(reinterpret_cast<char*>(&trained), sizeof(trained));
    ifs.read(reinterpret_cast<char*>(&num_vectors), sizeof(num_vectors));

    PQIndex index(dim, M, ksub);
    index.trained_ = trained;
    index.num_vectors_ = num_vectors;

    ifs.read(reinterpret_cast<char*>(index.codebooks_.data()),
             index.codebooks_.size() * sizeof(float));

    index.codes_.resize(num_vectors * M);
    ifs.read(reinterpret_cast<char*>(index.codes_.data()), index.codes_.size());

    return index;
}

} // namespace vdb
