# HNSW (Hierarchical Navigable Small World) — The Crown Jewel

## Why HNSW Exists

HNSW is the **state-of-the-art algorithm** for approximate nearest neighbor search. It's what powers:
- Pinecone, Weaviate, Qdrant, Milvus (production vector databases)
- Redis Vector Search
- Elasticsearch dense vector search
- Meta's FAISS (as one of its best options)

**Key properties:**
- O(log n) search time (even in high dimensions!)
- 95-99.9% recall
- No training phase needed (online construction)
- Handles millions of vectors efficiently

---

## The Core Idea: Small World Graphs

### What's a Navigable Small World?

Imagine a social network where:
- Everyone has ~20 friends (connections)
- You can reach ANY person in ~6 hops ("six degrees of separation")
- When searching for someone, you greedily jump to the friend closest to your target

This is a **Navigable Small World** (NSW) graph. Now imagine building this for vectors:
- Each vector is a "person"
- Connections go to similar vectors
- Search = greedy walk toward the query

### What's the "Hierarchical" Part?

NSW has a problem: with millions of nodes, greedy search gets stuck in local minima (it can't make "big jumps"). HNSW solves this with **layers** — like a highway system:

```
Layer 3 (express lanes — very few nodes):
    A ━━━━━━━━━━━━━━━━━━━━━━━━━━ B
    
Layer 2 (highways — some nodes):
    A ━━━━━━━━ C ━━━━━━━━ B ━━━━━━━━ D

Layer 1 (streets — more nodes):
    A ━━ E ━━ C ━━ F ━━ G ━━ B ━━ H ━━ D ━━ I

Layer 0 (all nodes — every vector is here):
    A─E─J─C─K─F─L─G─M─B─N─H─O─D─P─I─Q─R─S─T─...
```

**Search strategy:**
1. Start at the top layer (few nodes, big jumps)
2. Greedily navigate to nearest node at this layer
3. Drop down one layer (more nodes, finer resolution)
4. Repeat until layer 0
5. Do a thorough beam search at layer 0

This gives O(log n) hops total — just like binary search!

---

## Algorithm Details

### Layer Assignment

When inserting a new node, it gets assigned a random layer:

```cpp
size_t HNSWIndex::random_level() {
    // Exponential distribution: most nodes at layer 0, few at top
    float r = uniform_random(0, 1);
    size_t level = floor(-log(r) * mL);  // mL = 1/ln(M)
    return level;
}
```

**Distribution of nodes across layers:**

```
Layer 0:  ████████████████████████████████  100% of nodes (1,000,000)
Layer 1:  ████████                           ~6% of nodes (60,000)
Layer 2:  ███                                ~0.4% of nodes (4,000)
Layer 3:  █                                  ~0.02% of nodes (200)
Layer 4:  ▌                                  ~0.001% (10 nodes)
```

This creates a natural hierarchy: top layers have express routes, bottom layers have local detail.

**Why exponential?** It guarantees O(log n) layers. With n=1M nodes:
- Expected max layer = log(n) / log(M) ≈ 5 layers (for M=16)

---

### Insert Algorithm (The Most Complex Part)

```
INSERT(new_vector, graph):
    1. Assign level L = random_level()
    2. Create node with empty neighbor lists for layers 0..L
    
    3. PHASE 1 — Greedy descent (layers max_level → L+1):
       entry = current_entry_point
       for layer = max_level down to L+1:
           entry = greedy_closest_node(new_vector, entry, layer)
       # Now 'entry' is a good starting point for the detailed search
    
    4. PHASE 2 — Connect at each layer (layers min(L, max_level) → 0):
       for layer = min(L, max_level) down to 0:
           # Find ef_construction nearest neighbors at this layer
           candidates = beam_search(new_vector, entry, layer, ef_construction)
           
           # Select M best neighbors (using heuristic)
           neighbors = select_neighbors_heuristic(candidates, M)
           
           # Add edges: new_node ↔ each neighbor (bidirectional)
           new_node.neighbors[layer] = neighbors
           for n in neighbors:
               n.neighbors[layer].add(new_node)
               
               # If neighbor has too many connections, prune
               if n.neighbors[layer].size > M_max:
                   n.neighbors[layer] = select_neighbors(n, M_max)
           
           # Update entry point for next layer
           entry = closest in candidates
    
    5. If L > max_level:
       update entry_point to new_node
```

---

### Greedy Search (Single Layer)

The simplest search: follow edges, always moving closer to the target.

```cpp
idx_t greedy_search(const HNSWIndex& index, const Vector& query,
                    idx_t entry_point, size_t layer) {
    idx_t current = entry_point;
    dist_t current_dist = distance(query, index.get_vector(current));

    bool changed = true;
    while (changed) {
        changed = false;
        // Check all neighbors of current node at this layer
        for (idx_t neighbor : index.get_node(current).neighbors[layer]) {
            dist_t d = distance(query, index.get_vector(neighbor));
            if (d < current_dist) {
                current = neighbor;       // Move to this neighbor
                current_dist = d;
                changed = true;           // Keep going
            }
        }
    }
    return current;  // Local minimum (closest we can get greedily)
}
```

**Complexity:** O(M × hops) where hops ≈ log(n)/log(M) per layer

**Weakness:** Can get stuck in local minima at layer 0 (that's why we use beam search there)

---

### Beam Search (The Workhorse)

Beam search maintains a **frontier** of the best `ef` candidates seen so far, exploring outward from each:

```cpp
vector<pair<idx_t, dist_t>> beam_search(..., size_t ef) {
    // Two priority queues:
    // candidates (min-heap): nodes to explore next, closest first
    // results (max-heap): best ef results, farthest on top (for easy replacement)
    
    visited = {entry_point}
    candidates = min_heap{(entry_point, dist)}
    results = max_heap{(entry_point, dist)}
    
    while candidates not empty:
        (c_id, c_dist) = candidates.pop_closest()
        
        // STOPPING CONDITION: if closest candidate is farther than worst result
        if c_dist > results.farthest_distance():
            break  // No point exploring further
        
        // EXPAND: check all neighbors of c_id
        for neighbor in graph[c_id].neighbors[layer]:
            if neighbor in visited: continue
            visited.add(neighbor)
            
            d = distance(query, vector[neighbor])
            
            if results.size < ef OR d < results.farthest_distance():
                candidates.push(neighbor, d)
                results.push(neighbor, d)
                if results.size > ef:
                    results.pop_farthest()  // Keep only best ef
    
    return results sorted by distance
}
```

**Key parameters:**
- `ef` = beam width. Larger ef → more nodes explored → higher recall but slower
- At construction time: `ef_construction` (typically 200) — thorough search for quality edges
- At query time: `ef_search` (typically 50-200) — adjustable recall/speed tradeoff

---

### Neighbor Selection: Simple vs Heuristic

#### Simple Selection
Just keep the M closest:
```
select_simple(candidates, M):
    sort by distance
    return first M
```

#### Heuristic Selection (Algorithm 4 from the paper)

The heuristic prefers **diverse** neighbors — not just close ones:

```
select_heuristic(candidates, M):
    working_queue = sorted candidates (closest first)
    result = []
    
    while working_queue not empty AND result.size < M:
        candidate = working_queue.pop_closest()
        
        # KEY CHECK: is this candidate closer to target than to ANY
        # already-selected neighbor?
        good = true
        for selected in result:
            if distance(candidate, selected) < distance(candidate, target):
                good = false  # Too close to an existing neighbor → redundant
                break
        
        if good:
            result.add(candidate)
    
    return result
```

**Why this matters — visual intuition:**

```
Simple selection (just closest):       Heuristic (diverse):
                                       
        B                                      B
       /                                      / 
  A───C   (A, B, C all in same direction)    A     D  (spread in all directions)
       \                                      \   /
        D                                      C
                                               
If query comes from the right,            No matter where query comes from,
none of A's neighbors help!               some neighbor points toward it!
```

The heuristic creates a graph where every node has neighbors in **diverse directions**, making it navigable from any angle.

---

## Parameters and Their Effects

### M (Max connections per layer)

```
M = 4:   Few edges → small memory, fast insert, but poor recall (dead ends)
M = 16:  Default  → good balance of memory, speed, and recall
M = 32:  Many edges → high recall, more memory, slower insert
M = 64:  Overkill → diminishing returns, much more memory
```

| M | Memory/vector (approx) | Build time | Search recall@10 |
|---|----------------------|------------|-----------------|
| 4 | 32 bytes of edges | Fast | ~85% |
| 8 | 64 bytes | | ~92% |
| 16 | 128 bytes | Moderate | ~97% |
| 32 | 256 bytes | Slow | ~99% |
| 64 | 512 bytes | Very slow | ~99.5% |

### ef_construction (Build-time beam width)

How thoroughly we search for good neighbors during insert:

```
ef_construction = 40:   Fast build, okay quality graph
ef_construction = 100:  Good balance
ef_construction = 200:  High quality graph (our default)
ef_construction = 500:  Diminishing returns, very slow build
```

Higher ef_construction = better graph topology = better search recall.
But it only affects build time, not search time.

### ef_search (Query-time beam width)

```
ef_search = 10:   Very fast search (~0.1ms), lower recall (~80%)
ef_search = 50:   Fast search (~0.5ms), good recall (~95%)
ef_search = 100:  Moderate (~1ms), high recall (~98%)
ef_search = 200:  Slower (~2ms), very high recall (~99.5%)
ef_search = 500:  Slow (~5ms), near-perfect recall (~99.9%)
```

**This is the knob users turn at runtime** to trade speed for accuracy.

---

## Why HNSW Beats Everything

### vs KD-Tree
- KD-Tree dies in high dimensions (>20). HNSW works great at dim=768, 1536.
- KD-Tree gives exact results but is too slow. HNSW gives 99% accuracy in 1% of the time.

### vs IVF
- IVF search time is O(n × nprobe / nlist) — still linear in n!
- HNSW search time is O(log n) — sublinear!
- At 10M vectors, HNSW is 10-50x faster than IVF for the same recall.

### vs PQ
- PQ gives poor recall (70-90%) due to quantization error
- HNSW gives 95-99.9% recall with exact distances
- PQ is only better when memory is the constraint (not speed)

### The Numbers (typical benchmark, 1M vectors, dim=128)

| Method | QPS | Recall@10 | Memory |
|--------|-----|-----------|--------|
| Linear scan | 15 | 100% | 512 MB |
| KD-Tree | 5 (worse!) | 100% | 1 GB |
| IVF (nprobe=32) | 2,000 | 92% | 520 MB |
| PQ (M=8) | 5,000 | 75% | 8 MB |
| **HNSW (ef=50)** | **5,000** | **97%** | **700 MB** |
| **HNSW (ef=200)** | **1,500** | **99.5%** | **700 MB** |

HNSW dominates the speed/recall Pareto frontier.

---

## Memory Layout in Our Implementation

```cpp
struct HNSWNode {
    idx_t id;
    size_t max_layer;
    vector<vector<idx_t>> neighbors;  // neighbors[layer] = list of neighbor IDs
};

class HNSWIndex {
    vector<Vector> vectors_;    // All stored vectors (for distance computation)
    vector<HNSWNode> nodes_;   // Graph structure
    idx_t entry_point_;        // Starting node for search
    size_t max_level_;         // Current highest layer
};
```

**Memory per vector (M=16, avg ~1.3 layers):**
- Vector data: dim × 4 bytes (e.g., 512 bytes for dim=128)
- Layer 0 neighbors: M0 × 4 = 128 bytes (up to 32 neighbors)
- Higher layer neighbors: M × 4 × 0.3 (average) ≈ 20 bytes
- Total overhead: ~150 bytes per vector (~30% overhead over raw data)

---

## Persistence (Save/Load)

Our binary format:
```
[Header]
  dim_t dim
  size_t num_elements
  size_t max_level
  idx_t entry_point
  HNSWConfig (struct, fixed size)

[Vectors] (contiguous float data)
  float[dim] × num_elements

[Graph Structure]
  For each node:
    size_t max_layer
    For each layer 0..max_layer:
      size_t num_neighbors
      idx_t[num_neighbors] (neighbor IDs)
```

This allows full state restoration without rebuilding the graph.

---

## Common Pitfalls and Gotchas

1. **ef_search must be ≥ k** — if you want top-10, ef must be at least 10 (we enforce `max(ef_search, k)`)

2. **First vector is special** — it becomes entry point, but may end up at layer 0 later. That's fine.

3. **Graph quality depends on insert order** — random order is best. Sorted data can create poor topology.

4. **Memory usage is hard to predict** — depends on random layer assignments. Average is predictable, worst case is not.

5. **Not easily deletable** — removing a node requires reconnecting all its neighbors. Most implementations mark as deleted but don't remove edges.

---

## The Paper

Original paper: "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs" by Malkov & Yashunin, 2016.

Key contributions:
- The layer structure (hierarchical) for O(log n) search
- The neighbor selection heuristic for navigability
- The theoretical analysis showing logarithmic scaling

Our implementation follows the paper's algorithms faithfully:
- Algorithm 1: INSERT
- Algorithm 2: SEARCH-LAYER (our `beam_search`)
- Algorithm 3: SELECT-NEIGHBORS-SIMPLE
- Algorithm 4: SELECT-NEIGHBORS-HEURISTIC (our `select_neighbors_heuristic`)
- Algorithm 5: K-NN-SEARCH (our `HNSWIndex::search`)
