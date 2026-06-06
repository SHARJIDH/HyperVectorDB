# Benchmarks — How to Run and Interpret Results

## Available Benchmarks

| Executable | What It Tests | Key Metrics |
|-----------|---------------|-------------|
| `bench_linear` | Linear scan with various configs | Throughput (QPS), latency |
| `bench_ktree` | KD-tree search with ground truth | Recall@K, latency, nodes visited |
| `gen_synth` | Generate synthetic test datasets | N/A (utility) |

---

## Building and Running

```bash
# Build everything
mkdir build && cd build
cmake ..
cmake --build .

# Run benchmarks
./bench/bench_linear --threads 4 --structure aos --type scalar
./bench/bench_ktree --N 100000 --dim 128 --K 10
```

### Linear Scan Options

```
./bench_linear [OPTIONS]
  --threads <N>        Number of threads (default: 1, 0=auto)
  --structure <TYPE>   Memory layout: aos or soa (default: aos)
  --type <TYPE>        Distance: scalar or avx2 (default: scalar)
```

### KD-Tree Options

```
./bench_ktree [OPTIONS]
  --N <count>     Dataset size (default: 100000)
  --dim <d>       Vector dimension (default: 1024)
  --K <k>         Number of neighbors to find (default: 10)
```

---

## Understanding the Results

### Linear Scan Output
```
[Config] Threads: 4, Structure: AoS, Type: AVX2
[Dataset] 100,000 vectors × 128 dimensions
[Insert] 100,000 vectors in 45.2ms (2.2M inserts/sec)
[Search] 1,000 queries × k=10
  Mean latency: 4.8ms
  P99 latency:  6.2ms
  Throughput:   208 QPS
  Recall@10:    100.0% (exact)
```

**Key metrics:**
- **Throughput (QPS):** Queries per second. Higher = better.
- **Latency:** Time for a single query. Lower = better.
- **Recall@10:** Percentage of true top-10 results found. 100% for exact methods.

### KD-Tree Output
```
KD-tree benchmark (with Recall@K)
N=100000  dim=128  K=10

[Build]  Time: 234.5ms
[Search] Time: 12.3ms
  Visited nodes: 45,231 / 100,000 (45.2%)
  Pruned branches: 54,769
  Recall@10: 100.0%
```

**Key metrics:**
- **Visited nodes:** How many nodes the search actually examined. Lower = better pruning.
- **Pruned branches:** Branches skipped entirely. Higher = better.
- **Build time:** One-time cost. Acceptable if searches are much faster.

---

## Interpreting Recall@K

```
Recall@10 = (number of true top-10 in returned results) / 10

Example:
  True top-10:  {3, 7, 12, 15, 22, 31, 45, 67, 89, 91}
  Returned:     {3, 7, 12, 15, 22, 31, 45, 67, 89, 93}  ← missed 91, got 93
  Recall = 9/10 = 90%
```

| Recall | Interpretation |
|--------|---------------|
| 100% | Exact results (linear scan, KD-tree in low dims) |
| 99%+ | Excellent (production HNSW with high ef) |
| 95-99% | Good (default HNSW settings) |
| 90-95% | Acceptable (IVF with moderate nprobe) |
| 70-90% | Poor (PQ alone, or under-tuned parameters) |
| <70% | Broken (bad parameters or degenerate data) |

---

## Expected Performance (Reference Numbers)

These are approximate numbers on a modern machine (Apple M1/M2 or Intel i7):

### Linear Scan

| N | Dim | Scalar (ms) | SIMD (ms) | Speedup |
|---|-----|-------------|-----------|---------|
| 10K | 128 | 1.5 | 0.4 | 3.7x |
| 100K | 128 | 15 | 4 | 3.7x |
| 1M | 128 | 150 | 40 | 3.7x |
| 100K | 768 | 90 | 24 | 3.7x |

### KD-Tree (exact search)

| N | Dim | Build (ms) | Search (ms) | Nodes Visited |
|---|-----|-----------|-------------|---------------|
| 100K | 4 | 50 | 0.01 | ~20 (0.02%) |
| 100K | 16 | 80 | 0.5 | ~5,000 (5%) |
| 100K | 128 | 200 | 12 | ~45,000 (45%) |
| 100K | 768 | 500 | 150 | ~95,000 (95%) ← useless! |

### HNSW (approximate)

| N | Dim | Build (s) | Search (ms) | Recall@10 | ef_search |
|---|-----|-----------|-------------|-----------|-----------|
| 100K | 128 | 5 | 0.3 | 95% | 50 |
| 100K | 128 | 5 | 0.8 | 99% | 200 |
| 1M | 128 | 60 | 0.5 | 95% | 50 |
| 1M | 128 | 60 | 1.5 | 99% | 200 |

### IVF

| N | nlist | nprobe | Search (ms) | Recall@10 |
|---|-------|--------|-------------|-----------|
| 1M | 100 | 1 | 2 | 65% |
| 1M | 100 | 5 | 8 | 88% |
| 1M | 100 | 10 | 15 | 93% |
| 1M | 100 | 50 | 70 | 99% |

### PQ

| N | Dim | M | Bytes/vec | Search (ms) | Recall@10 |
|---|-----|---|-----------|-------------|-----------|
| 1M | 128 | 8 | 8 | 5 | 72% |
| 1M | 128 | 16 | 16 | 8 | 85% |
| 1M | 128 | 32 | 32 | 12 | 92% |

---

## Generating Test Data

```bash
./tools/gen_synth  # Generates synthetic dataset for benchmarking
```

Or create your own:
```cpp
// Generate random vectors
mt19937 rng(42);
normal_distribution<float> dist(0.0f, 1.0f);

vector<Vector> dataset;
for (int i = 0; i < 100000; i++) {
    Vector v(128);
    for (auto& x : v.data) x = dist(rng);
    dataset.push_back(v);
}
```

**Why Gaussian random data?**
- Simulates real embeddings (which tend to be normally distributed)
- Creates a "hard" dataset (all distances are similar → harder to rank)
- Reproducible with fixed seed

---

## How Ground Truth Is Computed

```cpp
// Brute force: compute distance from query to ALL vectors
vector<pair<size_t, float>> all;
for (size_t i = 0; i < N; ++i) {
    float d = l2_distance(query, dataset[i]);
    all.emplace_back(i, d);
}

// Sort by distance, take top-K
nth_element(all.begin(), all.begin() + K, all.end(),
            [](auto& a, auto& b) { return a.second < b.second; });
sort(all.begin(), all.begin() + K, ...);

// These K indices are the ground truth
```

This is the **only way** to verify approximate results are correct — compare against the exact (slow) answer.

---

## Performance Tips

1. **Always use SIMD** (`--type avx2`) for distance computation — 3-4x speedup for free
2. **Use appropriate index** — don't use KD-tree for dim > 20
3. **Tune ef_search** — start at 50, increase until recall@10 > 95%
4. **Pre-warm** — first query after load may be slow (page faults)
5. **Batch when possible** — amortizes overhead
