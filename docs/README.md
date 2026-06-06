# HyperVectorDB Documentation

> A complete vector database built from scratch in C++ — no Faiss, no Annoy, no shortcuts.

## 📚 Table of Contents

| Document | What You'll Learn |
|----------|-------------------|
| [Architecture Overview](./architecture.md) | System design, data flow diagrams, how all components connect |
| [Project Structure](./project_structure.md) | Every file explained, what each line does |
| [Core Layer](./core.md) | Vectors, distance functions, SIMD acceleration — the foundation |
| [Indexes Overview](./indexes/overview.md) | Comparison of all 5 index types with complexity analysis |
| [Linear Scan](./indexes/linear_scan.md) | Brute-force search, memory layouts (AoS vs SoA) |
| [KD-Tree](./indexes/kd_tree.md) | Recursive space partitioning, pruning, curse of dimensionality |
| [IVF (Inverted File)](./indexes/ivf.md) | K-means clustering, inverted lists, nprobe tradeoff |
| [Product Quantization](./indexes/pq.md) | Vector compression, codebook training, ADC search |
| [HNSW Deep Dive](./indexes/hnsw.md) | The crown jewel — multi-layer graphs, why it beats everything |
| [Storage Layer](./storage.md) | Serialization format, memory-mapped files, zero-copy access |
| [API & Python Bindings](./api.md) | Unified interface, pybind11, usage examples |
| [Tradeoffs & Design Decisions](./tradeoffs.md) | Why HNSW? Why C++? Memory vs speed. Every decision explained |
| [Benchmarks](./benchmarks.md) | How to run, interpret, and understand performance results |

## 🎯 Quick Start

```bash
mkdir build && cd build
cmake ..
cmake --build .
```

```python
# Python usage (build with -DBUILD_PYTHON_BINDINGS=ON)
import vectordb
import numpy as np

cfg = vectordb.VectorDBConfig()
cfg.dim = 128
cfg.index_type = vectordb.IndexType.HNSW

db = vectordb.VectorDB(cfg)
db.insert(np.random.randn(128).astype('float32'))
db.train()
results = db.search(np.random.randn(128).astype('float32'), k=10)
```

## 🧠 The Big Picture

A vector database answers one question: **"Given a query vector, find the K most similar vectors in a dataset of millions."**

This sounds simple. It's not. Here's why:

1. **Brute force** (comparing against every vector) is O(n×d) — too slow at scale
2. **Traditional indexes** (B-trees, hash tables) don't work for high-dimensional continuous data
3. **Approximate methods** trade accuracy for 1000x speed — but the algorithms are complex

This project implements the complete spectrum:

```
Exact (slow)                                          Approximate (fast)
────────────────────────────────────────────────────────────────────────►
Linear Scan → KD-Tree → IVF → PQ → HNSW
    O(nd)      O(log n)*   O(n/k)   O(n/k)    O(log n)
                                    + compression
```

*KD-tree degrades to O(n) in high dimensions — see [tradeoffs.md](./tradeoffs.md)
