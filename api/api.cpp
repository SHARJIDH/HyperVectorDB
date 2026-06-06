#include "api.h"

#include "../indexes/linear_scan.h"
#include "../indexes/kd_tree.h"
#include "../indexes/ivf.h"
#include "../indexes/pq.h"
#include "../indexes/hnsw/hnsw_graph.h"
#include "../storage/serialization.h"

#include <stdexcept>
#include <fstream>
#include <cassert>

namespace vdb {

// ─── Internal implementation (pimpl) ────────────────────────────────────────

struct VectorDB::Impl {
    IndexType type;
    std::vector<Vector> all_vectors;  // master copy for persistence & training
    idx_t next_id = 0;

    // Only one of these is active at a time
    std::unique_ptr<LinearScanIndex> linear;
    std::unique_ptr<KDTree> kdtree;
    std::unique_ptr<IVFIndex> ivf;
    std::unique_ptr<HNSWIndex> hnsw;
    std::unique_ptr<PQIndex> pq;

    bool trained = false;
};

// ─── Construction ───────────────────────────────────────────────────────────

VectorDB::VectorDB(const VectorDBConfig& config)
    : impl_(std::make_unique<Impl>()), config_(config) {
    impl_->type = config.index_type;

    switch (config.index_type) {
        case IndexType::LINEAR_SCAN: {
            SearchConfig sc;
            sc.distance = config.distance;
            impl_->linear = std::make_unique<LinearScanIndex>(config.dim, sc);
            break;
        }
        case IndexType::KD_TREE: {
            impl_->kdtree = std::make_unique<KDTree>(config.dim);
            break;
        }
        case IndexType::IVF: {
            SearchConfig sc;
            sc.distance = config.distance;
            impl_->ivf = std::make_unique<IVFIndex>(config.dim, config.ivf_nlist, sc);
            break;
        }
        case IndexType::HNSW: {
            HNSWConfig hcfg;
            hcfg.M = config.hnsw_M;
            hcfg.M0 = config.hnsw_M * 2;
            hcfg.ef_construction = config.hnsw_ef_construction;
            hcfg.ef_search = config.hnsw_ef_search;
            hcfg.distance = config.distance;
            impl_->hnsw = std::make_unique<HNSWIndex>(config.dim, hcfg);
            break;
        }
        case IndexType::PQ: {
            impl_->pq = std::make_unique<PQIndex>(config.dim, config.pq_M, config.pq_ksub);
            break;
        }
    }
}

VectorDB::~VectorDB() = default;
VectorDB::VectorDB(VectorDB&&) noexcept = default;
VectorDB& VectorDB::operator=(VectorDB&&) noexcept = default;

// ─── Insert ─────────────────────────────────────────────────────────────────

idx_t VectorDB::insert(const std::vector<float>& data) {
    if (data.size() != config_.dim) {
        throw std::invalid_argument("Vector dimension mismatch");
    }

    Vector v(config_.dim);
    v.data = data;

    idx_t id = impl_->next_id++;
    impl_->all_vectors.push_back(v);

    switch (impl_->type) {
        case IndexType::LINEAR_SCAN:
            impl_->linear->add(v);
            break;
        case IndexType::KD_TREE:
            // KD-tree needs rebuild; we defer until search/train
            break;
        case IndexType::IVF:
            if (impl_->trained) {
                impl_->ivf->add(v);
            }
            break;
        case IndexType::HNSW:
            impl_->hnsw->insert(v);
            break;
        case IndexType::PQ:
            if (impl_->trained) {
                impl_->pq->add(v);
            }
            break;
    }

    return id;
}

idx_t VectorDB::insert_batch(const std::vector<std::vector<float>>& data) {
    idx_t first_id = impl_->next_id;
    for (const auto& vec : data) {
        insert(vec);
    }
    return first_id;
}

// ─── Train ──────────────────────────────────────────────────────────────────

void VectorDB::train() {
    switch (impl_->type) {
        case IndexType::LINEAR_SCAN:
            // No training needed
            break;
        case IndexType::KD_TREE:
            if (!impl_->all_vectors.empty()) {
                impl_->kdtree->build(impl_->all_vectors);
            }
            break;
        case IndexType::IVF:
            if (!impl_->all_vectors.empty()) {
                impl_->ivf->train(impl_->all_vectors);
                // Add all vectors to the trained index
                for (const auto& v : impl_->all_vectors) {
                    impl_->ivf->add(v);
                }
            }
            break;
        case IndexType::HNSW:
            // HNSW is online — already indexed during insert
            break;
        case IndexType::PQ:
            if (!impl_->all_vectors.empty()) {
                impl_->pq->train(impl_->all_vectors);
                impl_->pq->add_batch(impl_->all_vectors);
            }
            break;
    }
    impl_->trained = true;
}

// ─── Search ─────────────────────────────────────────────────────────────────

std::vector<SearchResult> VectorDB::search(const std::vector<float>& query, size_t k) const {
    if (query.size() != config_.dim) {
        throw std::invalid_argument("Query dimension mismatch");
    }

    Vector q(config_.dim);
    q.data = std::vector<float>(query.begin(), query.end());

    std::vector<SearchResult> results;

    switch (impl_->type) {
        case IndexType::LINEAR_SCAN: {
            auto res = impl_->linear->search(q, k);
            for (const auto& [id, dist] : res) {
                results.push_back({id, dist});
            }
            break;
        }
        case IndexType::KD_TREE: {
            std::vector<size_t> indices, distances;
            impl_->kdtree->search(q, k, indices, distances);
            for (size_t i = 0; i < indices.size(); ++i) {
                results.push_back({static_cast<idx_t>(indices[i]),
                                   static_cast<dist_t>(distances[i])});
            }
            break;
        }
        case IndexType::IVF: {
            auto res = impl_->ivf->search(q, k, config_.ivf_nprobe);
            for (const auto& [id, dist] : res) {
                results.push_back({id, dist});
            }
            break;
        }
        case IndexType::HNSW: {
            auto res = impl_->hnsw->search(q, k);
            for (const auto& [id, dist] : res) {
                results.push_back({id, dist});
            }
            break;
        }
        case IndexType::PQ: {
            auto res = impl_->pq->search(q, k);
            for (const auto& [id, dist] : res) {
                results.push_back({id, dist});
            }
            break;
        }
    }

    return results;
}

// ─── Persistence ────────────────────────────────────────────────────────────

void VectorDB::save(const std::string& path) const {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot open file for writing: " + path);

    // Write header: config
    ofs.write(reinterpret_cast<const char*>(&config_), sizeof(config_));

    // Write vector count
    size_t n = impl_->all_vectors.size();
    ofs.write(reinterpret_cast<const char*>(&n), sizeof(n));

    // Write all vectors (master copy)
    for (const auto& v : impl_->all_vectors) {
        ofs.write(reinterpret_cast<const char*>(v.raw()), config_.dim * sizeof(float));
    }

    // Write trained flag
    ofs.write(reinterpret_cast<const char*>(&impl_->trained), sizeof(bool));
}

VectorDB VectorDB::load(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open file for reading: " + path);

    VectorDBConfig config;
    ifs.read(reinterpret_cast<char*>(&config), sizeof(config));

    VectorDB db(config);

    size_t n;
    ifs.read(reinterpret_cast<char*>(&n), sizeof(n));

    // Read vectors and insert
    for (size_t i = 0; i < n; ++i) {
        std::vector<float> data(config.dim);
        ifs.read(reinterpret_cast<char*>(data.data()), config.dim * sizeof(float));
        db.insert(data);
    }

    bool trained;
    ifs.read(reinterpret_cast<char*>(&trained), sizeof(bool));

    if (trained) {
        db.train();
    }

    return db;
}

// ─── Size ───────────────────────────────────────────────────────────────────

size_t VectorDB::size() const {
    return impl_->all_vectors.size();
}

} // namespace vdb
