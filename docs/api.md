# API & Python Bindings

## The Unified VectorDB Interface

The API layer wraps all five index types behind a single, consistent interface:

```cpp
// C++ usage
#include "api/api.h"

vdb::VectorDBConfig cfg;
cfg.dim = 128;
cfg.index_type = vdb::IndexType::HNSW;
cfg.hnsw_M = 16;
cfg.hnsw_ef_search = 100;

vdb::VectorDB db(cfg);

// Insert vectors
db.insert({0.1f, 0.2f, 0.3f, ...});  // Returns ID 0
db.insert({0.4f, 0.5f, 0.6f, ...});  // Returns ID 1

// Search
auto results = db.search({0.15f, 0.25f, 0.35f, ...}, /*k=*/5);
for (auto& r : results) {
    printf("ID: %u, Distance: %.4f\n", r.id, r.distance);
}

// Persist
db.save("my_index.bin");
auto db2 = vdb::VectorDB::load("my_index.bin");
```

---

## API Design Philosophy

### 1. One Interface, Any Backend

The user doesn't need to know the internals. Switch from linear scan to HNSW by changing one line:

```cpp
cfg.index_type = vdb::IndexType::LINEAR_SCAN;  // Exact, slow
cfg.index_type = vdb::IndexType::HNSW;          // Approximate, fast
cfg.index_type = vdb::IndexType::PQ;            // Compressed, memory-efficient
```

### 2. Pimpl Pattern (Pointer to Implementation)

```cpp
class VectorDB {
    struct Impl;              // Forward declaration
    unique_ptr<Impl> impl_;  // Hidden implementation
};
```

**Why Pimpl?**
- Hides all internal headers from users (faster compilation)
- Can change internals without recompiling user code
- Clean separation of interface and implementation
- Enables Python bindings without exposing C++ templates

### 3. Insert Returns an ID

```cpp
idx_t id = db.insert(vector);  // ID = sequential counter
```

IDs are auto-assigned (0, 1, 2, ...). This keeps things simple and matches the internal array indexing. In a production system you'd map external IDs to internal IDs.

### 4. Train-Then-Search Model

Some indexes (IVF, PQ) need training before they can search effectively:

```cpp
// 1. Insert training data
for (auto& v : training_data) db.insert(v);

// 2. Train (learns clusters/codebooks)
db.train();

// 3. Now search works well
auto results = db.search(query, k);
```

For HNSW and Linear Scan, `train()` is a no-op (they work immediately).

---

## Configuration Reference

```cpp
struct VectorDBConfig {
    // Required
    dim_t dim = 128;                    // Vector dimension
    IndexType index_type = IndexType::HNSW;  // Which algorithm
    
    // HNSW parameters
    size_t hnsw_M = 16;                 // Max edges per node per layer
    size_t hnsw_ef_construction = 200;  // Build-time beam width
    size_t hnsw_ef_search = 50;         // Search-time beam width
    
    // IVF parameters  
    size_t ivf_nlist = 100;             // Number of clusters
    size_t ivf_nprobe = 10;            // Clusters to search
    
    // PQ parameters
    size_t pq_M = 8;                    // Number of subspaces
    size_t pq_ksub = 256;              // Centroids per subspace
    
    // Distance metric
    DistanceType distance = DistanceType::L2_SCALAR;  // Or L2_AVX2 for SIMD
};
```

### Parameter Tuning Guide

| Goal | Adjust | Direction |
|------|--------|-----------|
| Higher recall | `hnsw_ef_search` | Increase (50→200) |
| Faster search | `hnsw_ef_search` | Decrease (50→20) |
| Better graph quality | `hnsw_ef_construction` | Increase (200→500) |
| Less memory (HNSW) | `hnsw_M` | Decrease (16→8) |
| Higher recall (IVF) | `ivf_nprobe` | Increase (10→50) |
| Less memory (PQ) | `pq_M` | Decrease (but accuracy drops) |

---

## Python Bindings (pybind11)

### Building

```bash
mkdir build && cd build
cmake .. -DBUILD_PYTHON_BINDINGS=ON
cmake --build .
```

This produces a `vectordb.so` (or `vectordb.cpython-*.so`) that Python can import directly.

### Python API

```python
import vectordb
import numpy as np

# Create database
cfg = vectordb.VectorDBConfig()
cfg.dim = 128
cfg.index_type = vectordb.IndexType.HNSW
cfg.hnsw_M = 16
cfg.hnsw_ef_search = 100

db = vectordb.VectorDB(cfg)

# Insert vectors (numpy arrays)
vectors = np.random.randn(10000, 128).astype('float32')
for v in vectors:
    db.insert(v)

# Or batch insert
db.insert_batch(vectors)

# Search
query = np.random.randn(128).astype('float32')
results = db.search(query, k=10)

for id, distance in results:
    print(f"ID: {id}, Distance: {distance:.4f}")

# Persistence
db.save("my_db.bin")
db2 = vectordb.VectorDB.load("my_db.bin")
```

### How pybind11 Works

pybind11 generates a C extension module that:
1. Accepts Python objects (numpy arrays, ints, strings)
2. Converts them to C++ types
3. Calls the C++ implementation
4. Converts results back to Python objects

```cpp
// Example: the insert binding
.def("insert", [](VectorDB& db, py::array_t<float> arr) {
    py::buffer_info buf = arr.request();      // Get numpy buffer info
    if (buf.ndim != 1) throw ...;             // Validate shape
    
    // Zero-copy: directly access numpy's memory
    vector<float> vec(
        static_cast<float*>(buf.ptr),         // Start pointer
        static_cast<float*>(buf.ptr) + buf.shape[0]  // End pointer
    );
    
    return db.insert(vec);  // Call C++ implementation
})
```

**Key insight:** numpy arrays and C++ vectors both store contiguous floats. pybind11 makes them interoperable with minimal copying.

---

## Usage Patterns

### Pattern 1: Real-Time Search Service

```python
# Build once (offline)
cfg = vectordb.VectorDBConfig()
cfg.dim = 768  # BERT embeddings
cfg.index_type = vectordb.IndexType.HNSW
cfg.hnsw_ef_construction = 200

db = vectordb.VectorDB(cfg)
db.insert_batch(all_embeddings)  # 1M vectors
db.save("production_index.bin")

# Serve (online, multiple threads can call search)
db = vectordb.VectorDB.load("production_index.bin")

# For each incoming query:
results = db.search(query_embedding, k=10)
```

### Pattern 2: Memory-Constrained (Use PQ)

```python
cfg = vectordb.VectorDBConfig()
cfg.dim = 768
cfg.index_type = vectordb.IndexType.PQ
cfg.pq_M = 48  # 768/48 = 16 dims per subspace
cfg.pq_ksub = 256

db = vectordb.VectorDB(cfg)
db.insert_batch(training_data)
db.train()  # Learn codebooks

# Now each vector uses only 48 bytes instead of 3072!
db.insert_batch(all_data)
results = db.search(query, k=10)
```

### Pattern 3: Exact Search (Small Dataset)

```python
cfg = vectordb.VectorDBConfig()
cfg.dim = 128
cfg.index_type = vectordb.IndexType.LINEAR_SCAN

db = vectordb.VectorDB(cfg)
db.insert_batch(small_dataset)  # <10K vectors

# 100% exact results, no training needed
results = db.search(query, k=5)
```

---

## Error Handling

```python
# Dimension mismatch → raises RuntimeError
cfg.dim = 128
db = vectordb.VectorDB(cfg)
db.insert(np.zeros(256, dtype='float32'))  # ERROR: expected 128, got 256

# Wrong shape → raises RuntimeError  
db.insert(np.zeros((10, 128), dtype='float32'))  # ERROR: expected 1D array
# Use insert_batch for 2D arrays

# File not found → raises RuntimeError
db = vectordb.VectorDB.load("nonexistent.bin")  # ERROR
```

---

## Limitations of Current API

| Limitation | Why | Future Work |
|-----------|-----|-------------|
| No delete operation | HNSW doesn't support efficient deletion | Tombstone-based soft delete |
| No update operation | Would need delete + re-insert | Version-based updates |
| No metadata filtering | Pure vector search only | Add pre/post filtering |
| No multi-index support | Single index per VectorDB | Composite indexes |
| Sequential IDs only | Simple and fast | External ID mapping |
| No GPU support | CPU-only implementation | CUDA kernels for distance |
