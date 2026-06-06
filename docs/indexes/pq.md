# Product Quantization (PQ) — Vector Compression for Scale

## What Is It?

Product Quantization compresses vectors from 512 bytes (128 floats × 4 bytes) down to just **8-16 bytes** while still enabling approximate nearest neighbor search. This is a **32-64x compression ratio**.

It works by:
1. Splitting each vector into M sub-vectors
2. Independently quantizing each sub-vector to a codebook entry (like a lookup table)
3. Searching using precomputed lookup tables instead of float math

**Key insight:** You sacrifice accuracy for memory. With PQ, you can fit 1 billion vectors in 16GB of RAM (vs 512GB without compression).

---

## The Idea: Divide and Conquer

```
Original vector (dim=128, 512 bytes):
[0.12, 0.45, 0.78, ..., 0.23, 0.56, 0.89, ..., 0.34, 0.67, 0.11, ..., ...]
 └──── subspace 0 ────┘  └──── subspace 1 ────┘  └──── subspace 2 ────┘ ...
        16 floats              16 floats              16 floats
        (64 bytes)             (64 bytes)             (64 bytes)

After PQ encoding (M=8 subspaces, 8 bytes total):
[  42  |  17  | 203  |  88  | 156  |  71  | 244  |  12  ]
   └ codebook 0 index ┘  └ codebook 1 index ┘  ... (each is 1 byte = 0-255)
```

Each byte indexes into a codebook of 256 "representative sub-vectors" for that subspace.

---

## Phase 1: Training (Learn Codebooks)

For each subspace m (m = 0, 1, ..., M-1):
1. Extract the sub-vector from each training vector
2. Run k-means with k=256 on those sub-vectors
3. The 256 centroids become the codebook for subspace m

```
Training data: 100,000 vectors of dim=128, M=8 subspaces (dsub=16 each)

Subspace 0: Extract dims [0..15] from all 100K vectors → 100K sub-vectors of dim 16
             Run k-means(k=256) → 256 centroids (each dim 16)
             
Subspace 1: Extract dims [16..31] from all 100K vectors → 100K sub-vectors of dim 16
             Run k-means(k=256) → 256 centroids (each dim 16)
             
... (repeat for all 8 subspaces)

Result: 8 codebooks × 256 entries × 16 dims = 32,768 floats = 128KB
```

---

## Phase 2: Encoding (Compress Vectors)

```
encode(vector v):
    code = [] (M bytes)
    for each subspace m:
        sub_v = v[m*dsub : (m+1)*dsub]     # Extract sub-vector
        # Find closest centroid in codebook m
        best_k = argmin distance(sub_v, codebook[m][k]) for k in 0..255
        code[m] = best_k  # Store as 1 byte
    return code
```

**Example:**
```
Vector: [0.12, 0.45, 0.78, 0.23, | 0.56, 0.89, 0.34, 0.67, | ...]
                                     subspace 0         subspace 1

Subspace 0: [0.12, 0.45, 0.78, 0.23]
  Closest centroid in codebook 0 is centroid #42
  → code[0] = 42

Subspace 1: [0.56, 0.89, 0.34, 0.67]
  Closest centroid in codebook 1 is centroid #17
  → code[1] = 17

Final code: [42, 17, ...]  (M bytes instead of dim×4 bytes)
```

---

## Phase 3: Search (Asymmetric Distance Computation)

**ADC (Asymmetric Distance Computation)** — the key trick:

Instead of decompressing each vector and computing distance (expensive), we:
1. Precompute a **distance table** from the query to all codebook entries
2. For each encoded vector, look up distances from the table and sum them

```
search(query, k):
    # Step 1: Build distance table (M × 256 entries)
    # For each subspace m, for each centroid k:
    #   table[m][k] = L2_distance(query_subvector_m, codebook[m][k])
    
    for m in 0..M-1:
        query_sub = query[m*dsub : (m+1)*dsub]
        for k in 0..255:
            table[m][k] = distance(query_sub, codebook[m][k])
    
    # Step 2: Approximate distance to each encoded vector = sum of lookups
    for each encoded vector with code c:
        approx_dist = table[0][c[0]] + table[1][c[1]] + ... + table[M-1][c[M-1]]
        # This is just M integer lookups + M additions!
    
    # Step 3: Return top-k
```

**Why "Asymmetric"?** The query is NOT quantized (full precision), only the database vectors are. This gives better accuracy than symmetric (where both are quantized).

---

## Implementation Deep Dive

### Distance Table Computation
```cpp
vector<vector<dist_t>> PQIndex::compute_distance_table(const Vector& query) const {
    vector<vector<dist_t>> table(M_, vector<dist_t>(ksub_));

    for (size_t m = 0; m < M_; ++m) {
        size_t offset = m * dsub_;
        const float* subquery = query.raw() + offset;  // Query sub-vector
        const float* codebook = codebooks_.data() + m * ksub_ * dsub_;

        for (size_t k = 0; k < ksub_; ++k) {
            const float* centroid = codebook + k * dsub_;
            dist_t d = 0.0f;
            for (size_t d_idx = 0; d_idx < dsub_; ++d_idx) {
                float diff = subquery[d_idx] - centroid[d_idx];
                d += diff * diff;
            }
            table[m][k] = d;  // Pre-computed!
        }
    }
    return table;  // Size: M × 256 = typically 2048 floats = 8KB (fits in L1 cache!)
}
```

### The Fast Scan
```cpp
for (size_t i = 0; i < num_vectors_; ++i) {
    dist_t approx_dist = 0.0f;
    const uint8_t* code = codes_.data() + i * M_;
    
    for (size_t m = 0; m < M_; ++m) {
        approx_dist += table[m][code[m]];  // Just a lookup! No float math!
    }
    
    // Keep top-k in heap...
}
```

**Cost per vector:** M table lookups + M additions = ~16 operations (vs dim=128 operations for exact L2)

---

## Compression Math

| Parameter | Value | Effect |
|-----------|-------|--------|
| dim = 128 | Original: 512 bytes | |
| M = 8 | Code: 8 bytes | 64x compression |
| M = 16 | Code: 16 bytes | 32x compression |
| M = 32 | Code: 32 bytes | 16x compression |
| ksub = 256 | 1 byte per subspace | Maximum for uint8 |

**Memory for 1 billion vectors:**
| Method | Memory |
|--------|--------|
| Raw float32 | 512 GB |
| PQ (M=8) | 8 GB + 128KB codebook |
| PQ (M=16) | 16 GB + 256KB codebook |

---

## Accuracy vs Compression Tradeoff

```
Recall@10 (%)
  100 ┤                                               
      │                               ─────── Raw (no PQ)
   95 ┤                         ─────
      │                   ─────         ← M=32 (32 bytes)
   90 ┤             ─────
      │       ─────                     ← M=16 (16 bytes)
   80 ┤ ─────
      │                                 ← M=8 (8 bytes)
   70 ┤
      │
   60 ┤                                 ← M=4 (4 bytes) 
      └──────────────────────────────────────────────────
        More subspaces → better accuracy but more memory
```

---

## Why PQ Works: Quantization Error

Each sub-vector is replaced by its nearest centroid. The error is:

```
error = Σ ||sub_v_m - centroid[m][code[m]]||²
```

This error decreases with:
- **More subspaces (larger M):** Each sub-vector has fewer dimensions → easier to cluster
- **More centroids (larger ksub):** Finer granularity → closer match
- **More training data:** Better codebooks

---

## PQ vs IVF: When to Use PQ

| Scenario | Use IVF | Use PQ |
|----------|---------|--------|
| Memory is limited | ❌ Still stores full vectors | ✅ 32-64x compression |
| Need fast scan | ✅ Only scans subset | ✅ Table lookups vs float math |
| Need high recall | ✅ Exact distances in lists | ❌ Approximated distances |
| Billion-scale data | ❌ Can't fit in RAM | ✅ Fits easily |

**Best combo: IVF + PQ** (used by Faiss, our architecture supports this too)
- IVF reduces the number of vectors to scan
- PQ compresses those vectors for faster scanning and less memory

---

## Tradeoffs

| Advantage | Disadvantage |
|-----------|-------------|
| Massive compression (32-64x) | Lower accuracy than exact search |
| Fast scan (table lookups) | Requires training phase |
| Enables billion-scale | More complex implementation |
| Fixed memory per vector (M bytes) | Subspace independence assumption |
| Cache-friendly table fits in L1 | Can't easily add dimensions after training |
