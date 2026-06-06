# IVF (Inverted File Index) — Clustering-Based Search

## What Is It?

IVF divides the vector space into **clusters** using k-means, then at search time only looks in the few clusters closest to the query. Instead of scanning 1M vectors, you scan 1M/100 = 10K vectors.

It's like organizing a library into sections: "If you want sci-fi, go to aisle 3" — you don't check every book in the building.

---

## The Algorithm

### Phase 1: Training (K-Means Clustering)

```
train(data, nlist=100, iterations=20):
    # Initialize centroids randomly
    centroids = random_sample(data, nlist)
    
    repeat until convergence:
        # Assignment: each vector → nearest centroid
        for each vector v in data:
            assignments[v] = argmin distance(v, centroid) for all centroids
        
        # Update: recompute centroids as mean of assigned vectors
        for each cluster c:
            centroids[c] = mean(vectors assigned to c)
```

### Visual Example

```
Before clustering (1000 points, want 4 clusters):

    ●  ●   ●                    ●  ●  ●  ●
  ●  ●  ●  ●                  ●  ●  ●  ●  ●
    ●  ●  ●                      ●  ●  ●
                    →
  ●  ●  ●  ●                  ●  ●  ●  ●  ●
    ●  ●  ●  ●                  ●  ●  ●  ●
  ●  ●  ●                        ●  ●  ●

After clustering:

    Cluster 1 (C1=★)            Cluster 2 (C2=★)
    ●  ●   ●                    ●  ●  ●  ●
  ●  ★  ●  ●                  ●  ●  ★  ●  ●
    ●  ●  ●                      ●  ●  ●

    Cluster 3 (C3=★)            Cluster 4 (C4=★)
  ●  ●  ●  ●                  ●  ●  ●  ●  ●
    ●  ★  ●  ●                  ●  ★  ●  ●
  ●  ●  ●                        ●  ●  ●
```

### Phase 2: Adding Vectors

```
add(vector v):
    # Find which cluster v belongs to
    nearest_centroid = argmin distance(v, centroid) for all centroids
    
    # Add v to that cluster's inverted list
    lists[nearest_centroid].append(v)
```

### Phase 3: Searching

```
search(query, k, nprobe):
    # Step 1: Find the nprobe closest centroids to the query
    closest_centroids = top_nprobe(distance(query, centroid) for all centroids)
    
    # Step 2: Only scan vectors in those clusters
    candidates = []
    for each centroid c in closest_centroids:
        for each vector v in lists[c]:
            candidates.append((distance(query, v), v.id))
    
    # Step 3: Return top-k from candidates
    return top_k(candidates)
```

---

## Implementation Deep Dive

### K-Means Training

```cpp
void IVFIndex::train(const vector<Vector>& data, size_t max_iters) {
    // Random initialization
    for (size_t i = 0; i < nlist_; ++i) {
        centroids_.emplace_back(data[random_index]);
    }

    for (size_t iter = 0; iter < max_iters; ++iter) {
        bool changed = false;

        // ASSIGNMENT STEP: O(n × nlist)
        for (size_t i = 0; i < data.size(); ++i) {
            dist_t best_dist = INFINITY;
            size_t best_c = 0;
            for (size_t c = 0; c < nlist_; ++c) {
                dist_t d = l2_distance(data[i], centroids_[c]);
                if (d < best_dist) {
                    best_dist = d;
                    best_c = c;
                }
            }
            if (assignments[i] != best_c) {
                assignments[i] = best_c;
                changed = true;
            }
        }

        if (!changed) break;  // Converged!

        // UPDATE STEP: O(n × dim)
        // Zero out centroids
        // Accumulate all vectors per cluster
        // Divide by count → new centroid = mean
        for (size_t i = 0; i < data.size(); ++i) {
            centroids_[assignments[i]] += data[i];  // Sum
            counts[assignments[i]]++;
        }
        for (size_t c = 0; c < nlist_; ++c) {
            centroids_[c] /= counts[c];  // Mean
        }
    }
}
```

### The nprobe Tradeoff

`nprobe` controls how many clusters to search:

```
nprobe = 1:   Search 1 cluster  → Fast (1% of data), low recall (~70%)
nprobe = 5:   Search 5 clusters → Moderate (5% of data), good recall (~90%)
nprobe = 10:  Search 10 clusters → Slower (10% of data), high recall (~95%)
nprobe = nlist: Search all       → Same as linear scan (100% recall)
```

```
Recall (%)
  100 ┤                                          ─────────
      │                                    ─────
   95 ┤                              ─────
      │                        ─────
   90 ┤                  ─────
      │            ─────
   80 ┤      ─────
      │─────
   70 ┤
      └──────┬──────┬──────┬──────┬──────┬──────┬──────── nprobe
             1      2      5      10     20     50
```

---

## Centroids: How Many? (nlist)

| nlist | Vectors per list (1M total) | Search time | Recall |
|-------|----------------------------|-------------|--------|
| 10 | 100,000 | Still slow | Very high |
| 100 | 10,000 | Good | Good |
| 1000 | 1,000 | Fast | Requires higher nprobe |
| 10000 | 100 | Very fast | Requires very high nprobe |

**Rule of thumb:** `nlist = sqrt(n)` is a good starting point.
- 1M vectors → nlist ≈ 1000
- 10M vectors → nlist ≈ 3162

---

## K-Means: Why It Works

K-means finds natural clusters in the data by iteratively:
1. Assigning each point to nearest centroid (Voronoi partitioning)
2. Moving centroids to the mean of their assigned points

**Convergence:** K-means always converges (objective function monotonically decreases), though possibly to a local minimum.

**Initialization matters:** Random init can produce bad clusters. Our implementation uses random sampling from the data, which works well in practice for vector data (better than random points in space).

---

## Example Walkthrough

```
Dataset: 100 vectors in 3D
nlist = 4 (4 clusters)
nprobe = 2 (search 2 closest clusters)

After training:
  Centroid 0 = [1.2, 3.4, 2.1]  → List 0: 28 vectors
  Centroid 1 = [5.6, 1.2, 4.3]  → List 1: 22 vectors  
  Centroid 2 = [3.1, 7.8, 1.5]  → List 2: 31 vectors
  Centroid 3 = [8.2, 5.5, 6.7]  → List 3: 19 vectors

Query = [5.0, 2.0, 4.0]

Step 1: Distance to each centroid:
  dist(query, C0) = (5-1.2)² + (2-3.4)² + (4-2.1)² = 14.44 + 1.96 + 3.61 = 20.01
  dist(query, C1) = (5-5.6)² + (2-1.2)² + (4-4.3)² = 0.36 + 0.64 + 0.09 = 1.09  ← closest!
  dist(query, C2) = (5-3.1)² + (2-7.8)² + (4-1.5)² = 3.61 + 33.64 + 6.25 = 43.5
  dist(query, C3) = (5-8.2)² + (2-5.5)² + (4-6.7)² = 10.24 + 12.25 + 7.29 = 29.78

Step 2: Top-2 centroids: C1 (1.09), C0 (20.01)

Step 3: Scan List 1 (22 vectors) + List 0 (28 vectors) = 50 vectors
         (Instead of all 100 — 50% savings with nprobe=2)

Step 4: Return top-k from those 50 candidates
```

---

## Tradeoffs

| Advantage | Disadvantage |
|-----------|-------------|
| Simple and effective | Requires training phase |
| Adjustable accuracy (nprobe) | K-means can find bad clusters |
| Works in any dimension | Search time still O(n/nlist × nprobe) |
| Can combine with PQ (IVF-PQ) | Not easily updateable after training |
| Good for batch workloads | Cold clusters waste space |

---

## IVF vs HNSW: When to Prefer IVF

- **Lower memory:** IVF only stores vectors + small centroid table
- **Batch-friendly:** Can easily parallelize across clusters
- **Predictable timing:** Search time is proportional to nprobe
- **Simpler to tune:** Only two parameters (nlist, nprobe)

But HNSW typically gives better recall at the same search speed.
