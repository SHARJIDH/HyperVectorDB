# Tradeoffs & Design Decisions

Every engineering decision is a tradeoff. This document explains **why** we made each choice.

---

## Decision 1: Why C++?

| Alternative | Why We Didn't Use It |
|-------------|---------------------|
| Python | 100x slower for compute-heavy loops. Good for API, bad for inner loops |
| Rust | Equivalent performance, but less ecosystem for SIMD intrinsics and benchmarks |
| Go | Garbage collector causes latency spikes during search |
| Java | JIT warmup, GC pauses, no manual memory layout control |

**Why C++:**
- Zero-cost abstractions (templates compile away)
- Manual memory layout (critical for cache performance)
- Direct SIMD intrinsics access
- Industry standard for this domain (Faiss, hnswlib, Annoy all C++)
- `std::vector` gives contiguous memory with zero overhead
- Move semantics avoid copies

**Tradeoff:** Harder to write, more bugs possible, no garbage collection. We accept this for the 10-100x performance gain.

---

## Decision 2: Why HNSW as the Primary Index?

### The Landscape of ANN Algorithms

```
                    High Recall
                        │
                        │    ★ HNSW
                        │
                        │         IVF-HNSW
                        │
                        │    IVF-PQ
                        │
                        │
                        │  PQ
                        │
                        │         LSH
                        │
                    Low Recall
                        └──────────────────────────
                       Slow                    Fast
                      Search                  Search
```

HNSW consistently sits at the **Pareto-optimal frontier** (best recall for any given speed).

### Head-to-Head Comparison

| Criterion | HNSW | IVF | PQ | KD-Tree | LSH |
|-----------|------|-----|-----|---------|-----|
| Recall at 1ms | 97% | 85% | 70% | N/A (too slow) | 60% |
| Works at dim>100 | ✅ | ✅ | ✅ | ❌ | ✅ |
| Online inserts | ✅ | ❌ (retrain) | ❌ (retrain) | ❌ (rebuild) | ✅ |
| Memory efficiency | 1.3x | 1.0x | 0.03x | 2x | 10x |
| Implementation complexity | High | Medium | Medium | Low | Medium |

**HNSW wins on speed/recall.** The only scenarios where others win:
- **PQ wins** when memory is the bottleneck (billion-scale, limited RAM)
- **IVF wins** for batch workloads where you can parallelize across clusters
- **Linear scan wins** when n < 10,000 (overhead of index isn't worth it)

---

## Decision 3: Squared L2 Distance (No sqrt)

```cpp
// We return THIS (squared):
sum += (a[i] - b[i]) * (a[i] - b[i]);

// NOT this (true Euclidean):
return sqrt(sum);  // ← We skip this step
```

**Why:**
- `sqrt` costs ~20 CPU cycles. For a brute-force scan of 1M vectors, that's 20M wasted cycles.
- For **ranking** (which is all we do), squared distance preserves ordering: if a² < b², then a < b.
- The only time you need true distance is for display purposes (which the user can do themselves).

**Tradeoff:** Distance values are not in "natural" units. Users see 27.0 instead of 5.196. But the ranking is identical.

---

## Decision 4: idx_t = uint32_t (Not uint64_t)

```cpp
using idx_t = uint32_t;  // 4 bytes, max 4,294,967,296 vectors
```

**Why not uint64_t?**

HNSW stores neighbor lists: `vector<vector<idx_t>> neighbors`. Each node has ~M=16 neighbors per layer.

| Type | Bytes/ID | Memory for 1M nodes × 16 neighbors |
|------|----------|--------------------------------------|
| uint32_t | 4 | 64 MB |
| uint64_t | 8 | 128 MB |

That's **64 MB wasted** for no practical benefit — nobody has 4 billion vectors in a single process.

**Tradeoff:** Limited to ~4B vectors per index. If you need more, shard across multiple indexes.

---

## Decision 5: M=16, M0=32 (HNSW Parameters)

The paper recommends M0 = 2×M for layer 0.

**Why M=16?**

```
M=4:  Too few connections → graph is disconnected or has long paths
      Search gets stuck in dead ends. Recall drops below 90%.
      
M=16: Sweet spot. ~97% recall, reasonable memory.
      Each node explores 16 neighbors per hop.
      
M=64: Diminishing returns. 99.5% recall but:
      - 4x memory vs M=16
      - 4x slower insert (more neighbors to update)
      - Search is also slower (more candidates to evaluate per hop)
```

**Why M0=2M for layer 0?**
Layer 0 is where the final, most precise search happens. More connections here = higher recall at the final step, without affecting upper layers.

---

## Decision 6: Heuristic vs Simple Neighbor Selection

### Simple: Just pick the M closest
```
Pros: Fast, simple, obvious
Cons: All neighbors in same direction → dead ends from other angles
```

### Heuristic: Pick diverse neighbors
```
Pros: Navigable from any direction, much higher recall
Cons: Slightly slower selection (O(M²) comparison during build)
```

**We use heuristic** because the build-time cost is negligible compared to the massive search-time quality improvement.

**Real example of the difference:**

```
Node X at position (5, 5). Closest 4 nodes: A(4.9, 5.1), B(5.1, 4.9), C(4.8, 5.0), D(5.0, 4.8)

Simple selection: picks A, B, C, D (all within distance 0.3)
  → Query from (10, 10)? NONE of these neighbors point toward it!
  → Search takes many hops.

Heuristic selection: picks A(nearby), E(8, 3), F(2, 8), G(7, 7)
  → Query from (10, 10)? G points that way! One hop.
  → Query from (0, 0)? F is in that direction! 
  → Navigable from ANY angle.
```

---

## Decision 7: Beam Search vs Greedy for Layer 0

Upper layers use greedy (single best neighbor). Layer 0 uses beam search (multiple candidates).

**Why?**
- Upper layers are sparse (few nodes) → greedy finds the right region quickly
- Layer 0 is dense → greedy can get trapped in local minimum
- Beam search with ef candidates explores multiple paths → escapes local minima

```
Greedy at layer 0 (ef=1):
  Start → A → B → C → STUCK (C's neighbors are all farther)
  Recall: 80%
  
Beam search at layer 0 (ef=50):
  Start → {A, D, E} → {B, F, G, H} → {C, I, J} → finds true nearest!
  Recall: 97%
```

**Tradeoff:** ef=50 means exploring 50 nodes instead of ~5. But layer 0 is where accuracy matters most, and 50 distance computations at dim=128 takes only ~0.1ms.

---

## Decision 8: AoS vs SoA for Linear Scan

We support both:

**AoS (Array of Structures):**
```
[v0_full] [v1_full] [v2_full] ...
Good for: Random access to single vectors, simple code
Cache: One vector = one cache line read (good locality)
```

**SoA (Structure of Arrays):**
```
[all_dim0_values] [all_dim1_values] ...
Good for: SIMD across multiple vectors simultaneously
Cache: Process 8 vectors per SIMD instruction
```

**When to use which:**
- AoS: Default, simple, good enough for most cases
- SoA: When you need absolute maximum brute-force throughput and dim is small

**Tradeoff:** SoA is faster for scan but uses 2x memory (we store both), and converting AoS→SoA has upfront cost.

---

## Decision 9: No External Dependencies (for algorithms)

The ONLY external dependency is pybind11 (for Python bindings, optional). Every algorithm is written from scratch.

**Why?**
1. **Learning:** Can't learn by calling `faiss.IndexHNSW()` — you learn by writing the heap, the priority queue, the graph walk
2. **Control:** We control memory layout, threading model, and can optimize for our exact use case
3. **Portability:** No dependency hell, compiles on any C++17 compiler
4. **Understanding:** When something is slow, we know exactly which line to fix

**Tradeoff:** Less battle-tested than Faiss (which has been used by billions of queries). But we get complete understanding and control.

---

## Decision 10: POSIX mmap for Storage

```cpp
void* mapped = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
```

**vs alternatives:**

| Approach | Pros | Cons |
|----------|------|------|
| `fread()` into RAM | Simple, portable | Must fit in RAM, slow startup |
| **mmap** | OS handles paging, instant startup, can exceed RAM | Not portable to Windows, complex error handling |
| Custom paging | Full control | Extremely complex, reinventing the wheel |

**Why mmap:**
- **Instant startup:** File is "loaded" immediately (just page table entries, no data copied)
- **Exceeds RAM:** OS pages in/out as needed. Can search 100GB dataset with 8GB RAM.
- **Zero-copy:** No `memcpy` from kernel buffer to user buffer. The mapped region IS your data.

**Tradeoff:** POSIX-only (doesn't work on Windows without `CreateFileMapping`). We accept this since the primary deployment target is Linux/macOS servers.

---

## Decision 11: Float32 (Not Float16 or Int8)

| Precision | Bytes | SIMD Throughput | Accuracy |
|-----------|-------|-----------------|----------|
| float32 | 4 | 8/register (AVX2) | Full |
| float16 | 2 | 16/register | Slight loss |
| int8 | 1 | 32/register | Noticeable loss |

**We chose float32 because:**
- It's what embeddings models output (OpenAI, Cohere, etc.)
- No quantization error in storage
- Good enough SIMD throughput for our scale
- Simpler implementation (no dequantization logic)

**When you'd want float16/int8:**
- Serving billions of vectors where memory cost is dominant
- Willing to trade 1-2% recall for 2-4x memory savings
- GPU deployment (where float16 has native hardware support)

---

## Decision 12: Priority Queue Based Top-K

We use `std::priority_queue` (binary heap) for maintaining top-k during search:

```cpp
priority_queue<pair<dist_t, idx_t>> heap;  // max-heap
// Insert: O(log k)
// Pop worst: O(log k)
// Check worst: O(1)
```

**Alternatives:**
| Structure | Insert | Query worst | Memory |
|-----------|--------|-------------|--------|
| Sorted array | O(k) | O(1) | O(k) |
| **Binary heap** | O(log k) | O(1) | O(k) |
| Tournament tree | O(log k) | O(1) | O(k) |
| Unsorted + nth_element | O(1) amortized | O(k) at end | O(k) |

For k=10 and millions of comparisons, binary heap is ideal:
- O(1) to check "is this candidate better than my worst?" (just peek at top)
- O(log 10) = ~3 operations when we do insert/remove
- 99.9% of candidates are rejected at the O(1) peek step

---

## Summary: The Design Philosophy

```
┌──────────────────────────────────────────────────┐
│  GUIDING PRINCIPLES:                              │
│                                                    │
│  1. Correct first, fast second                    │
│  2. Measure before optimizing                     │
│  3. Cache-friendly data layout wins               │
│  4. Approximate is acceptable (with knobs)        │
│  5. Simple implementations of complex algorithms  │
│  6. No dependencies for core logic                │
│  7. Readable code > clever code                   │
└──────────────────────────────────────────────────┘
```
