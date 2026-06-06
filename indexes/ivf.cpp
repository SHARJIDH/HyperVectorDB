#include "ivf.h"
#include <random>
#include <limits>
#include <cassert>
#include <iostream>
#include <numeric>
#include <algorithm>

using namespace std;

namespace vdb{

    IVFIndex::IVFIndex(dim_t dim , size_t nlist , SearchConfig cfg):
        dim_(dim) , nlist_(nlist) , cfg_(cfg){
            centroids_.reserve(nlist_);
            lists_.resize(nlist_);
        }
    
    void IVFIndex::train(const vector<Vector>& data , size_t max_iters){
        assert(data.size() >= nlist_);

        mt19937 rng(64);
        uniform_int_distribution<size_t> uni(0 , data.size() - 1);

        centroids_.clear();

        // randomly pick k data points to be centroids (k-means++ style init)
        vector<bool> chosen(data.size(), false);
        for(size_t i = 0 ; i < nlist_ ; ++i) {
            size_t idx = uni(rng);
            while (chosen[idx]) idx = uni(rng);
            chosen[idx] = true;
            centroids_.emplace_back(data[idx]);
        }

        vector<size_t> assignments(data.size(), 0);
        
        for(size_t iter = 0 ; iter < max_iters ; ++iter){
            bool changed = false;

            // Assignment step: assign each vector to nearest centroid
            for(size_t i = 0 ; i < data.size() ; ++i) {
                dist_t best_dist = numeric_limits<dist_t>::max();
                size_t best_c = 0;
                for(size_t c = 0 ; c < nlist_ ; ++c) {
                    dist_t d = l2_distance(data[i], centroids_[c]);
                    if(d < best_dist) {
                        best_dist = d;
                        best_c = c;
                    }
                }
                if(assignments[i] != best_c) {
                    assignments[i] = best_c;
                    changed = true;
                }
            }

            if(!changed) break;

            // Update step: recompute centroids
            vector<size_t> counts(nlist_, 0);
            for(auto& centroid : centroids_) {
                fill(centroid.data.begin(), centroid.data.end(), 0.0f);
            }

            for(size_t i = 0 ; i < data.size() ; ++i) {
                size_t c = assignments[i];
                counts[c]++;
                for(dim_t d = 0 ; d < dim_ ; ++d) {
                    centroids_[c].data[d] += data[i].data[d];
                }
            }

            for(size_t c = 0 ; c < nlist_ ; ++c) {
                if(counts[c] > 0) {
                    for(dim_t d = 0 ; d < dim_ ; ++d) {
                        centroids_[c].data[d] /= static_cast<float>(counts[c]);
                    }
                }
            }
        }

        // Initialize empty inverted lists
        lists_.clear();
        lists_.resize(nlist_);
    }

    size_t IVFIndex::assign_centroid(const Vector& v) const {
        dist_t best_dist = numeric_limits<dist_t>::max();
        size_t best_c = 0;
        for(size_t c = 0 ; c < nlist_ ; ++c) {
            dist_t d = l2_distance(v, centroids_[c]);
            if(d < best_dist) {
                best_dist = d;
                best_c = c;
            }
        }
        return best_c;
    }

    void IVFIndex::add(const Vector& v) {
        assert(v.dim == dim_);
        size_t list_id = assign_centroid(v);
        lists_[list_id].push_back(v);
        ntotal_++;
    }

    vector<pair<idx_t, dist_t>> IVFIndex::search(const Vector& query, size_t k, size_t nprobe) const {
        assert(query.dim == dim_);
        nprobe = min(nprobe, nlist_);

        // Find the nprobe closest centroids
        vector<pair<dist_t, size_t>> centroid_dists;
        centroid_dists.reserve(nlist_);
        for(size_t c = 0 ; c < nlist_ ; ++c) {
            dist_t d = l2_distance(query, centroids_[c]);
            centroid_dists.emplace_back(d, c);
        }
        partial_sort(centroid_dists.begin(),
                     centroid_dists.begin() + nprobe,
                     centroid_dists.end());

        // Search within the nprobe closest lists
        // Use a max-heap to keep top-k results
        auto cmp = [](const pair<idx_t, dist_t>& a, const pair<idx_t, dist_t>& b) {
            return a.second < b.second;
        };
        priority_queue<pair<idx_t, dist_t>, vector<pair<idx_t, dist_t>>, decltype(cmp)> heap(cmp);

        idx_t global_idx = 0;
        // We need to track global IDs -- compute offsets
        vector<idx_t> list_offsets(nlist_, 0);
        for(size_t c = 1 ; c < nlist_ ; ++c) {
            list_offsets[c] = list_offsets[c-1] + static_cast<idx_t>(lists_[c-1].size());
        }

        for(size_t p = 0 ; p < nprobe ; ++p) {
            size_t list_id = centroid_dists[p].second;
            idx_t base_idx = list_offsets[list_id];

            for(size_t i = 0 ; i < lists_[list_id].size() ; ++i) {
                dist_t d = l2_dispatch(query, lists_[list_id][i], cfg_.distance);
                idx_t vid = base_idx + static_cast<idx_t>(i);

                if(heap.size() < k) {
                    heap.emplace(vid, d);
                } else if(d < heap.top().second) {
                    heap.pop();
                    heap.emplace(vid, d);
                }
            }
        }

        // Extract results sorted by distance
        vector<pair<idx_t, dist_t>> results;
        results.reserve(heap.size());
        while(!heap.empty()) {
            results.push_back(heap.top());
            heap.pop();
        }
        sort(results.begin(), results.end(),
             [](const auto& a, const auto& b) { return a.second < b.second; });

        return results;
    }
}