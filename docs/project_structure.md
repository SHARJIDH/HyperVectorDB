# Project Structure — File-by-File Reference

## Directory Tree

```
vector_db_from_scratch/
├── CMakeLists.txt              ← Top-level build file
├── README.md                   ← Project overview
├── .gitignore                  ← Build artifacts excluded
│
├── core/                       ← Foundation layer (no dependencies)
│   ├── CMakeLists.txt          ← Builds libvdb_core.a
│   ├── types.h                 ← Type aliases (dim_t, idx_t, dist_t) and enums
│   ├── vector.h                ← Vector struct declaration
│   ├── vector.cpp              ← Vector::norm(), Vector::normalize()
│   ├── vector_block.h          ← Contiguous multi-vector storage (SoA)
│   ├── distance.h              ← Distance function declarations + dispatch
│   ├── distance.cpp            ← L2 and cosine distance (scalar loops)
│   ├── simd.h                  ← SIMD function declaration
│   └── simd.cpp                ← L2 with ARM NEON / x86 AVX2 / scalar fallback
│
├── indexes/                    ← All index implementations
│   ├── CMakeLists.txt          ← Builds libvdb_indexes.a (links vdb_core + vdb_hnsw)
│   ├── linear_scan.h           ← LinearScanIndex class declaration
│   ├── linear_scan.cpp         ← Brute-force search with nth_element
│   ├── kd_tree.h               ← KDTree class with Node struct
│   ├── kd_tree.cpp             ← Recursive build + search with pruning
│   ├── ivf.h                   ← IVFIndex class declaration
│   ├── ivf.cpp                 ← K-means training + inverted list search
│   ├── pq.h                    ← PQIndex class declaration
│   ├── pq.cpp                  ← Codebook training + ADC search
│   │
│   └── hnsw/                   ← HNSW sub-module (most complex)
│       ├── CMakeLists.txt      ← Builds libvdb_hnsw.a
│       ├── hnsw_graph.h        ← HNSWIndex class, HNSWNode, HNSWConfig
│       ├── hnsw_graph.cpp      ← Insert logic, save/load, random_level
│       ├── neighbor_selection.h ← Neighbor selection function declarations
│       ├── neighbor_selection.cpp ← Simple + heuristic selection algorithms
│       ├── search.h            ← Search function declarations
│       └── search.cpp          ← Greedy search + beam search implementations
│
├── storage/                    ← Persistence layer
│   ├── CMakeLists.txt          ← Builds libvdb_storage.a
│   ├── serialization.h         ← Serializer class with template helpers
│   ├── serialization.cpp       ← save_vectors/load_vectors (binary format)
│   ├── mmap.h                  ← MmapFile + MmapVectors classes
│   └── mmap.cpp                ← POSIX mmap implementation
│
├── api/                        ← Unified interface + Python bindings
│   ├── CMakeLists.txt          ← Builds libvdb_api.a + optional vectordb Python module
│   ├── api.h                   ← VectorDB class (public API), VectorDBConfig, SearchResult
│   ├── api.cpp                 ← Implementation (pimpl pattern, dispatches to indexes)
│   └── python_bindings.cpp     ← pybind11 module exposing VectorDB to Python
│
├── bench/                      ← Benchmarking tools
│   ├── CMakeLists.txt          ← Builds bench_linear and bench_ktree executables
│   ├── bench_linear.cpp        ← Linear scan benchmark with CLI args
│   ├── bench_ktree.cpp         ← KD-tree benchmark with recall measurement
│   ├── dataset_loader.h        ← Dataset struct + loader declarations
│   ├── dataset_loader.cpp      ← load_fvecs() and load_bin() implementations
│   └── metrics.h               ← Timer class + recall_at_k() function
│
├── tools/                      ← Utility programs
│   ├── CMakeLists.txt          ← Builds gen_synth executable
│   └── generate_synthetic_dataset.cpp  ← Random vector dataset generator
│
├── cmake/                      ← CMake modules
│   └── pybind11.cmake          ← FetchContent for pybind11 (auto-downloads)
│
└── docs/                       ← This documentation
    └── ...
```

---

## File-by-File Detailed Description

### `CMakeLists.txt` (Root)

```cmake
cmake_minimum_required(VERSION 3.16)   # Minimum CMake version
project(vector_db LANGUAGES CXX)       # Project name, C++ only

set(CMAKE_CXX_STANDARD 17)            # Use C++17 (for structured bindings, etc.)
set(CMAKE_CXX_STANDARD_REQUIRED ON)   # Fail if compiler doesn't support C++17

add_subdirectory(core)                 # Build order matters! Core first.
add_subdirectory(storage)              # Storage depends on core.
add_subdirectory(indexes)              # Indexes depend on core + hnsw.
add_subdirectory(api)                  # API depends on everything.
add_subdirectory(bench)                # Benchmarks depend on indexes.
add_subdirectory(tools)                # Tools are standalone.
```

### `core/types.h`

**Purpose:** Single source of truth for all type definitions used across the project.

| Symbol | Type | Purpose |
|--------|------|---------|
| `dim_t` | `size_t` | Vector dimension (128, 768, 1536, etc.) |
| `idx_t` | `uint32_t` | Vector ID (4B max) |
| `dist_t` | `float` | Distance value (squared L2 or cosine) |
| `DistanceType` | enum | Choose between scalar/SIMD computation |
| `ExecPolicy` | enum | Single-thread or OpenMP |
| `LayoutType` | enum | AoS or SoA memory layout |
| `SearchConfig` | struct | Bundles the above into one config object |

### `core/vector.h` + `core/vector.cpp`

**Purpose:** The fundamental data unit — a dense float vector.

| Member/Method | Purpose |
|--------------|---------|
| `dim` | Number of dimensions |
| `data` | `std::vector<float>` holding the values |
| `raw()` | Get `float*` for SIMD or raw access |
| `norm()` | Compute L2 norm (magnitude) |
| `normalize()` | Scale to unit length |

### `core/distance.h` + `core/distance.cpp`

**Purpose:** Distance computation between two vectors.

| Function | What It Computes |
|----------|-----------------|
| `l2_distance(a, b)` | Σ(aᵢ - bᵢ)² (squared Euclidean) |
| `cosine_distance(a, b)` | 1 - (a·b)/(‖a‖·‖b‖) |
| `l2_dispatch(a, b, type)` | Routes to scalar or SIMD based on config |

### `core/simd.h` + `core/simd.cpp`

**Purpose:** Hardware-accelerated L2 distance.

```
Platform detection:
  __aarch64__  → ARM NEON (Apple Silicon, AWS Graviton)
  __x86_64__   → AVX2 (Intel, AMD)
  else         → Scalar fallback
```

### `indexes/linear_scan.cpp`

**Key functions:**
| Function | Lines | Purpose |
|----------|-------|---------|
| `add(v)` | Append to AoS (+ optionally SoA) | O(1) |
| `search(query, k)` | Full scan + nth_element for top-k | O(n·d) |
| `batch_search(queries, k)` | Run search for each query | O(q·n·d) |

### `indexes/kd_tree.cpp`

**Key functions:**
| Function | Purpose | Complexity |
|----------|---------|-----------|
| `build(data)` | Create tree from vectors | O(n·log n) |
| `build_recursive(indices, depth)` | Recursive split on median | O(n) per level |
| `search(query, k, ...)` | Initialize heap, call recursive | O(1) setup |
| `search_recursive(node, ...)` | DFS with pruning | O(log n) to O(n) |

### `indexes/ivf.cpp`

**Key functions:**
| Function | Purpose |
|----------|---------|
| `train(data, iters)` | K-means: assign + update loop |
| `assign_centroid(v)` | Find nearest centroid for a vector |
| `add(v)` | Insert into correct inverted list |
| `search(query, k, nprobe)` | Scan top-nprobe lists, return top-k |

### `indexes/pq.cpp`

**Key functions:**
| Function | Purpose |
|----------|---------|
| `train(data, iters)` | K-means per subspace → codebooks |
| `encode(v)` | Vector → M-byte code |
| `compute_distance_table(query)` | Precompute M×256 lookup table |
| `search(query, k)` | ADC scan: sum table lookups per code |
| `save/load(path)` | Binary persistence |

### `indexes/hnsw/hnsw_graph.cpp`

**Key functions:**
| Function | Lines | Purpose |
|----------|-------|---------|
| `random_level()` | ~5 | Exponential distribution for layer assignment |
| `insert(v)` | ~60 | Full HNSW insert (greedy descent + connect) |
| `build(data)` | ~3 | Batch insert (calls insert N times) |
| `search(query, k)` | ~15 | Greedy descent + beam search at L0 |
| `save/load(path)` | ~50 | Binary format: header + vectors + graph |

### `indexes/hnsw/search.cpp`

| Function | Algorithm | Purpose |
|----------|-----------|---------|
| `greedy_search(...)` | Hill climbing | Find local min at one layer |
| `beam_search(...)` | BFS with bounded frontier | Find ef best at one layer |

### `indexes/hnsw/neighbor_selection.cpp`

| Function | Algorithm | Purpose |
|----------|-----------|---------|
| `select_neighbors_simple(...)` | Sort + truncate | Keep M closest |
| `select_neighbors_heuristic(...)` | Diversity selection | Keep M diverse neighbors |

### `api/api.cpp`

**Pattern:** Pimpl + switch dispatch

```
insert() → switch(index_type) → calls linear/kdtree/ivf/hnsw/pq insert
search() → switch(index_type) → calls appropriate search method
train()  → switch(index_type) → trains IVF/PQ, builds KD-tree, no-op for HNSW
save()   → writes config + vectors + trained flag
load()   → reads config, creates VectorDB, inserts all vectors, optionally trains
```

### `bench/metrics.h`

| Class/Function | Purpose |
|----------------|---------|
| `Timer` | RAII timer using `chrono::high_resolution_clock` |
| `recall_at_k(gt, results)` | Compute overlap between ground truth and results |

### `bench/dataset_loader.cpp`

| Function | Purpose |
|----------|---------|
| `load_fvecs(path)` | Load .fvecs format (common in ANN benchmarks) |
| `load_bin(path)` | Load simple binary format [n, dim, data...] |

---

## Build Targets Summary

| Target | Type | Output | Links |
|--------|------|--------|-------|
| `vdb_core` | Static lib | `libvdb_core.a` | (none) |
| `vdb_storage` | Static lib | `libvdb_storage.a` | vdb_core |
| `vdb_hnsw` | Static lib | `libvdb_hnsw.a` | vdb_core |
| `vdb_indexes` | Static lib | `libvdb_indexes.a` | vdb_core, vdb_hnsw |
| `vdb_api` | Static lib | `libvdb_api.a` | vdb_core, vdb_indexes, vdb_hnsw, vdb_storage |
| `bench_linear` | Executable | `bench_linear` | vdb_indexes, vdb_core |
| `bench_ktree` | Executable | `bench_ktree` | vdb_indexes, vdb_core |
| `gen_synth` | Executable | `gen_synth` | (none) |
| `vectordb` | Python module | `vectordb.so` | vdb_api (optional) |

---

## Code Statistics

| Component | Header Lines | Source Lines | Total |
|-----------|-------------|-------------|-------|
| Core | ~100 | ~100 | ~200 |
| Linear Scan | ~30 | ~70 | ~100 |
| KD-Tree | ~60 | ~100 | ~160 |
| IVF | ~40 | ~160 | ~200 |
| PQ | ~65 | ~250 | ~315 |
| HNSW | ~90 | ~300 | ~390 |
| Storage | ~80 | ~100 | ~180 |
| API | ~100 | ~230 | ~330 |
| Bench/Tools | ~50 | ~400 | ~450 |
| **Total** | | | **~2,325** |

All hand-written. No generated code. No copy-paste from libraries.
