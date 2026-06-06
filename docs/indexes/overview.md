# Index Algorithms — Overview & Comparison

## The Fundamental Problem

You have **1 million vectors** of dimension 768 (typical for text embeddings). A user sends a query. Find the 10 most similar vectors.

**Brute force:** Compare against all 1M → 1,000,000 × 768 = 768M float operations. At 10 GFLOPS, that's ~77ms per query. For 1000 QPS (queries/sec), you need 77 CPU cores.

**We need indexes.** Here are the five we implement, from simplest to most sophisticated:

---

## Comparison Table

| Index | Build Time | Search Time | Memory | Accuracy | Best For |
|-------|-----------|-------------|--------|----------|----------|
| **Linear Scan** | O(1) per insert | O(n·d) | 1x (raw data) | 100% (exact) | Small datasets (<10K), ground truth |
| **KD-Tree** | O(n·log n) | O(log n) to O(n) | ~2x | 100% (exact) | Low dimensions (<20d), exact search |
| **IVF** | O(n·k·iters) | O(n/nlist × nprobe) | 1x + centroids | 90-99% | Medium datasets, good speed/recall |
| **PQ** | O(n·k·iters·M) | O(n·M) | 1/4x to 1/32x | 70-95% | Huge datasets, memory-constrained |
| **HNSW** | O(n·log n·M) | O(log n) | ~1.5x | 95-99.9% | Production use, best speed/recall |

---

## Visual Intuition

### Linear Scan — "Check Everything"
```
Query: ★

Dataset:  ● ● ● ● ● ● ● ● ● ● ● ● ● ● ●
          ↑ ↑ ↑ ↑ ↑ ↑ ↑ ↑ ↑ ↑ ↑ ↑ ↑ ↑ ↑
          Compare each one. Keep the closest k.
```

### KD-Tree — "Divide Space in Half, Recursively"
```
          ┌───────────────────────────┐
          │           │               │
          │     ●     │    ●     ●    │
          │   ● ─ ─ ─│─ ─ ─ ─ ─ ─ ─ │
          │     ●     │         ●     │
          │───────────│───────────────│
          │           │    ★ (query)  │
          │  ●    ●   │       ●       │
          │     ●     │    ●          │
          └───────────────────────────┘
          
Only search the quadrant containing ★, skip the rest!
(But in high dimensions, all quadrants overlap... 😞)
```

### IVF — "Cluster First, Then Only Search Nearby Clusters"
```
Cluster 1: [●●●●●]     Cluster 2: [●●●●●●]
Cluster 3: [●●●]       Cluster 4: [●●●●●●●]  ← ★ is near here!
Cluster 5: [●●●●]      Cluster 6: [●●●●●]

Only scan Cluster 4 (and maybe Cluster 2) → skip 80% of data!
```

### PQ — "Compress Vectors, Search in Compressed Space"
```
Original:  [0.12, 0.45, 0.78, 0.23, 0.56, 0.89, 0.34, 0.67]  ← 32 bytes
             \_________/    \_________/    \_________/    \_________/
              subspace 1     subspace 2     subspace 3     subspace 4

Encoded:   [  code=42  ,   code=17   ,   code=203  ,   code=88   ]  ← 4 bytes!

8x compression. Search using lookup tables instead of float math.
```

### HNSW — "A Highway System for Vectors"
```
Layer 3 (express):     A ─────────── B ─────────── C
                       │                             │
Layer 2 (highway):     A ──── D ──── B ──── E ──── C ──── F
                       │      │      │      │      │      │
Layer 1 (local):       A─G─D─H─I─B─J─K─E─L─C─M─F─N─O─P
                       │ │ │ │ │ │ │ │ │ │ │ │ │ │ │ │ │
Layer 0 (all nodes):   A G D H I B J K E L C M F N O P Q R S T ...

Start at top layer → zoom in → arrive at answer in O(log n) hops!
```

---

## When To Use Each

```
                    Small data          Large data
                    (<100K vectors)     (>1M vectors)
                    ┌───────────────────────────────┐
Need exact answer?  │ Linear Scan      │ Not feasible │
                    │ or KD-Tree(if d<20)            │
                    ├───────────────────────────────┤
Need fast + accurate│ HNSW             │ HNSW         │
                    │                  │              │
                    ├───────────────────────────────┤
Memory constrained? │ IVF              │ PQ or IVF+PQ │
                    │                  │              │
                    ├───────────────────────────────┤
Batch workload?     │ IVF              │ IVF+PQ       │
(offline analysis)  │                  │              │
                    └───────────────────────────────┘
```

---

## Complexity Deep Dive

### Search Complexity

| Index | Best Case | Typical | Worst Case |
|-------|-----------|---------|------------|
| Linear | Θ(n·d) | Θ(n·d) | Θ(n·d) |
| KD-Tree | O(log n) | O(n^(1-1/d)) | O(n) when d>20 |
| IVF | O(n/nlist) | O(n·nprobe/nlist) | O(n) when nprobe=nlist |
| PQ | O(n·M) | O(n·M) | O(n·M) |
| HNSW | O(log n) | O(log n · ef) | O(n) (degenerate graph) |

### Build Complexity

| Index | Time | Space |
|-------|------|-------|
| Linear | O(1) per insert | n·d floats |
| KD-Tree | O(n·log n) | n·d + n nodes |
| IVF | O(n·nlist·iterations) | n·d + nlist·d centroids |
| PQ | O(n·M·ksub·iterations) | n·M bytes + M·ksub·dsub codebook |
| HNSW | O(n·log(n)·M·ef_construction) | n·d + n·M·layers edges |

---

## The Key Insight: Approximate Nearest Neighbor (ANN)

All indexes except Linear Scan and KD-Tree are **approximate**. They might miss the true nearest neighbor but find something very close, orders of magnitude faster.

**Recall@K** measures accuracy: "Of the true top-K results, how many did we find?"

```
True top-10:     {3, 7, 12, 15, 22, 31, 45, 67, 89, 91}
HNSW returned:   {3, 7, 12, 15, 22, 31, 45, 67, 89, 93}  ← Recall = 9/10 = 90%
IVF returned:    {3, 7, 12, 15, 22, 45, 67, 89, 102, 91}  ← Recall = 8/10 = 80%
PQ returned:     {3, 7, 12, 22, 45, 67, 89, 91, 150, 200} ← Recall = 7/10 = 70%
```

In practice, HNSW achieves 95-99% recall at 100x the speed of brute force.
