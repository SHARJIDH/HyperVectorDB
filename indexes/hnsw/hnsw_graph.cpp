#include "hnsw_graph.h"
#include "neighbor_selection.h"
#include "search.h"

#include <algorithm>
#include <cassert>
#include <fstream>
#include <iostream>
#include <queue>
#include <unordered_set>

namespace vdb {

HNSWIndex::HNSWIndex(dim_t dim, HNSWConfig cfg)
    : dim_(dim), cfg_(cfg), rng_(cfg.seed) {
    vectors_.reserve(cfg_.max_elements);
    nodes_.reserve(cfg_.max_elements);
}

size_t HNSWIndex::random_level() {
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    float r = dist(rng_);
    size_t level = static_cast<size_t>(-log(r) * cfg_.ml);
    return level;
}

dist_t HNSWIndex::compute_distance(idx_t a, idx_t b) const {
    return l2_dispatch(vectors_[a], vectors_[b], cfg_.distance);
}

dist_t HNSWIndex::compute_distance(const Vector& query, idx_t b) const {
    return l2_dispatch(query, vectors_[b], cfg_.distance);
}

void HNSWIndex::insert(const Vector& v) {
    assert(v.dim == dim_);

    idx_t new_id = static_cast<idx_t>(num_elements_);
    size_t new_level = random_level();

    // Store the vector
    vectors_.push_back(v);

    // Create the node
    HNSWNode node;
    node.id = new_id;
    node.max_layer = new_level;
    node.neighbors.resize(new_level + 1);
    nodes_.push_back(std::move(node));

    num_elements_++;

    // First element: just set as entry point
    if (num_elements_ == 1) {
        entry_point_ = new_id;
        max_level_ = new_level;
        return;
    }

    // Phase 1: Greedily descend from top layer to new_level+1
    idx_t cur_entry = entry_point_;
    for (size_t layer = max_level_; layer > new_level && layer > 0; --layer) {
        cur_entry = greedy_search(*this, v, cur_entry, layer);
    }

    // Phase 2: From min(new_level, max_level) down to layer 0,
    //          do beam search and connect
    size_t start_layer = std::min(new_level, max_level_);
    for (size_t layer = start_layer + 1; layer-- > 0;) {
        size_t M_max = (layer == 0) ? cfg_.M0 : cfg_.M;

        // Beam search to find candidates at this layer
        auto candidates = beam_search(*this, v, cur_entry, layer, cfg_.ef_construction);

        // Select neighbors using heuristic
        auto selected = select_neighbors_heuristic(candidates, M_max, vectors_, dim_);

        // Connect new node to selected neighbors
        nodes_[new_id].neighbors[layer] = selected;

        // Add reverse connections (bidirectional graph)
        for (idx_t neighbor_id : selected) {
            auto& neighbor_list = nodes_[neighbor_id].neighbors[layer];
            neighbor_list.push_back(new_id);

            // If neighbor now has too many connections, prune
            if (neighbor_list.size() > M_max) {
                // Build candidate list with distances
                std::vector<std::pair<idx_t, dist_t>> neighbor_candidates;
                neighbor_candidates.reserve(neighbor_list.size());
                for (idx_t n : neighbor_list) {
                    dist_t d = compute_distance(neighbor_id, n);
                    neighbor_candidates.emplace_back(n, d);
                }
                neighbor_list = select_neighbors_heuristic(
                    neighbor_candidates, M_max, vectors_, dim_);
            }
        }

        // Update entry for next layer
        if (!candidates.empty()) {
            cur_entry = candidates[0].first;
        }
    }

    // Update global entry point if new node has higher level
    if (new_level > max_level_) {
        entry_point_ = new_id;
        max_level_ = new_level;
    }
}

void HNSWIndex::build(const std::vector<Vector>& data) {
    for (const auto& v : data) {
        insert(v);
    }
}

std::vector<std::pair<idx_t, dist_t>> HNSWIndex::search(const Vector& query, size_t k) const {
    if (num_elements_ == 0) return {};

    // Phase 1: Greedy descent from top layer to layer 1
    idx_t cur_entry = entry_point_;
    for (size_t layer = max_level_; layer > 0; --layer) {
        cur_entry = greedy_search(*this, query, cur_entry, layer);
    }

    // Phase 2: Beam search at layer 0
    auto results = beam_search(*this, query, cur_entry, 0, std::max(cfg_.ef_search, k));

    // Return top-k
    if (results.size() > k) {
        results.resize(k);
    }
    return results;
}

void HNSWIndex::save(const std::string& path) const {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot open file for writing: " + path);

    // Header
    ofs.write(reinterpret_cast<const char*>(&dim_), sizeof(dim_));
    ofs.write(reinterpret_cast<const char*>(&num_elements_), sizeof(num_elements_));
    ofs.write(reinterpret_cast<const char*>(&max_level_), sizeof(max_level_));
    ofs.write(reinterpret_cast<const char*>(&entry_point_), sizeof(entry_point_));
    ofs.write(reinterpret_cast<const char*>(&cfg_), sizeof(cfg_));

    // Vectors
    for (size_t i = 0; i < num_elements_; ++i) {
        ofs.write(reinterpret_cast<const char*>(vectors_[i].raw()), dim_ * sizeof(float));
    }

    // Graph structure
    for (size_t i = 0; i < num_elements_; ++i) {
        size_t max_layer = nodes_[i].max_layer;
        ofs.write(reinterpret_cast<const char*>(&max_layer), sizeof(max_layer));
        for (size_t layer = 0; layer <= max_layer; ++layer) {
            size_t num_neighbors = nodes_[i].neighbors[layer].size();
            ofs.write(reinterpret_cast<const char*>(&num_neighbors), sizeof(num_neighbors));
            ofs.write(reinterpret_cast<const char*>(nodes_[i].neighbors[layer].data()),
                      num_neighbors * sizeof(idx_t));
        }
    }
}

HNSWIndex HNSWIndex::load(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open file for reading: " + path);

    dim_t dim;
    size_t num_elements, max_level;
    idx_t entry_point;
    HNSWConfig cfg;

    ifs.read(reinterpret_cast<char*>(&dim), sizeof(dim));
    ifs.read(reinterpret_cast<char*>(&num_elements), sizeof(num_elements));
    ifs.read(reinterpret_cast<char*>(&max_level), sizeof(max_level));
    ifs.read(reinterpret_cast<char*>(&entry_point), sizeof(entry_point));
    ifs.read(reinterpret_cast<char*>(&cfg), sizeof(cfg));

    HNSWIndex index(dim, cfg);
    index.num_elements_ = num_elements;
    index.max_level_ = max_level;
    index.entry_point_ = entry_point;

    // Load vectors
    index.vectors_.resize(num_elements);
    for (size_t i = 0; i < num_elements; ++i) {
        index.vectors_[i] = Vector(dim);
        ifs.read(reinterpret_cast<char*>(index.vectors_[i].raw()), dim * sizeof(float));
    }

    // Load graph structure
    index.nodes_.resize(num_elements);
    for (size_t i = 0; i < num_elements; ++i) {
        size_t max_layer;
        ifs.read(reinterpret_cast<char*>(&max_layer), sizeof(max_layer));
        index.nodes_[i].id = static_cast<idx_t>(i);
        index.nodes_[i].max_layer = max_layer;
        index.nodes_[i].neighbors.resize(max_layer + 1);
        for (size_t layer = 0; layer <= max_layer; ++layer) {
            size_t num_neighbors;
            ifs.read(reinterpret_cast<char*>(&num_neighbors), sizeof(num_neighbors));
            index.nodes_[i].neighbors[layer].resize(num_neighbors);
            ifs.read(reinterpret_cast<char*>(index.nodes_[i].neighbors[layer].data()),
                     num_neighbors * sizeof(idx_t));
        }
    }

    return index;
}

} // namespace vdb
