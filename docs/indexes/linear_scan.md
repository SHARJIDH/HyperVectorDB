# Linear Scan Index — Brute Force Search

## What Is It?

The simplest possible index: store all vectors, compare the query against every single one, return the closest K.

No tricks. No approximation. 100% accurate, 100% slow.

**This is the baseline every other index is measured against.**

---

## How It Works

```
insert(vector):
    append vector to list
    
search(query, k):
    for each vector v in list:
        compute distance(query, v)
    return top-k closest
```

That's it. The entire algorithm in 4 lines.

---

## Implementation Deep Dive

### `linear_scan.h`

```cpp
class LinearScanIndex {
    dim_t dim_;         // Expected dimension of all vectors
    SearchConfig cfg_;  // Distance type, exec policy, layout
    vector<Vector> aos_;  // Array-of-Structures storage
    VectorBlock soa_;     // Structure-of-Arrays storage (for SIMD)
};
```

### `linear_scan.cpp` — The Search Function

```cpp
vector<pair<idx_t, dist_t>> LinearScanIndex::search(const Vector& query, size_t k) const {
    // Step 1: Compute distance to EVERY vector
    vector<pair<idx_t, dist_t>> results(aos_.size());
    
    auto compute = [&](idx_t i) {
        dist_t d = l2_dispatch(query, aos_[i], cfg_.distance);
        results[i] = {i, d};
    };

    // Step 2: Execute (single-threaded or OpenMP)
    if (cfg_.exec == ExecPolicy::OPENMP) {
        #pragma omp parallel for schedule(static)
        for (idx_t i = 0; i < aos_.size(); i++) compute(i);
    } else {
        for (idx_t i = 0; i < aos_.size(); i++) compute(i);
    }

    // Step 3: Partial sort to find top-k (faster than full sort!)
    if (results.size() > k) {
        nth_element(results.begin(), 
                    results.begin() + k,
                    results.end(),
                    [](auto& a, auto& b) { return a.second < b.second; });
        results.resize(k);
    }

    // Step 4: Sort the top-k by distance
    sort(results.begin(), results.end(),
         [](auto& a, auto& b) { return a.second < b.second; });

    return results;
}
```

### Key Optimization: `nth_element` Instead of Full Sort

```
Full sort:     O(n·log n)  — sorts everything
nth_element:   O(n)         — only partitions around k-th element

For n=1,000,000 and k=10:
  Full sort: ~20,000,000 comparisons
  nth_element: ~1,000,000 comparisons (20x fewer!)
```

`nth_element` puts the k smallest elements in the first k positions (unordered), then we only sort those k elements.

---

## Memory Layouts Explained

### Array of Structures (AoS)
```
Memory layout:
[v0_d0, v0_d1, v0_d2] [v1_d0, v1_d1, v1_d2] [v2_d0, v2_d1, v2_d2]
 └──── vector 0 ─────┘ └──── vector 1 ─────┘ └──── vector 2 ─────┘

Access pattern: for each vector, compute full distance
Cache behavior: ✅ Sequential within one vector
```

### Structure of Arrays (SoA)
```
Memory layout:
[v0_d0, v1_d0, v2_d0] [v0_d1, v1_d1, v2_d1] [v0_d2, v1_d2, v2_d2]
 └──── dimension 0 ───┘ └──── dimension 1 ───┘ └──── dimension 2 ───┘

Access pattern: for each dimension, process ALL vectors at once
SIMD benefit: load 8 values from same dimension, compute in parallel
```

SoA enables a technique called **vertical SIMD** where you process 8 distance computations simultaneously.

---

## Performance Characteristics

| Dataset Size | Dim | Search Time (scalar) | Search Time (SIMD) |
|-------------|-----|---------------------|-------------------|
| 10,000 | 128 | ~2ms | ~0.5ms |
| 100,000 | 128 | ~20ms | ~5ms |
| 1,000,000 | 128 | ~200ms | ~50ms |
| 1,000,000 | 768 | ~1200ms | ~300ms |

**Verdict:** Good enough for datasets under 50K vectors or for computing ground truth. Beyond that, you need a real index.

---

## When To Use Linear Scan

✅ Dataset < 10,000 vectors (it's actually fast enough)
✅ You need 100% exact results (ground truth for benchmarks)
✅ Vectors change frequently (no index maintenance needed)
✅ One-off queries (no point building an index for one search)

❌ Dataset > 100,000 vectors (too slow)
❌ Low latency required (<10ms)
❌ High query throughput required
