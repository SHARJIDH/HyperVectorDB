# KD-Tree Index — Space Partitioning

## What Is It?

A **K-Dimensional Tree** recursively splits the dataset along one dimension at a time, creating a binary tree where each node divides space with a hyperplane.

Think of it as repeatedly cutting a room in half — first left/right, then top/bottom, then front/back — creating smaller and smaller boxes until each box contains one point.

---

## The Algorithm

### Build Phase

```
build(points, depth=0):
    if points is empty: return null
    
    axis = depth % dimensions          ← cycle through x, y, z, x, y, z...
    sort points by axis dimension
    median = middle element
    
    node.point = median
    node.axis = axis
    node.left  = build(left half, depth+1)
    node.right = build(right half, depth+1)
    
    return node
```

### Visual Example (2D)

```
Points: (2,3), (5,4), (9,6), (4,7), (8,1), (7,2)

Step 1: Split on X-axis at median X=5
         x=5
          │
   (2,3)  │  (9,6)
   (4,7)  │  (8,1)
          │  (7,2)
   (5,4) is the root

Step 2: Left subtree splits on Y-axis at median Y=3
         x=5
          │
     y=3──│
     │    │  ...
  (2,3)   │
     │    │
  (4,7)   │

Final tree:
              (5,4) [split on x]
             /              \
       (2,3) [split on y]    (8,1) [split on y]
       /     \              /     \
    null    (4,7)        (7,2)   (9,6)
```

### Search Phase (K-Nearest Neighbors)

```
search(node, query, k, heap):
    if node is null: return
    
    # Check this node
    dist = distance(node.point, query)
    if heap.size < k or dist < heap.worst:
        heap.insert(dist, node.id)
    
    # Decide which side to search first
    diff = query[node.axis] - node.split_value
    near_side = left if diff <= 0 else right
    far_side  = the other one
    
    # Always search the near side
    search(near_side, query, k, heap)
    
    # PRUNING: only search far side if it MIGHT contain closer points
    if diff² < heap.worst_distance:
        search(far_side, query, k, heap)  ← might find something!
    else:
        SKIP far side entirely  ← PRUNE! This is where the speedup comes from
```

---

## Implementation Deep Dive

### Node Structure
```cpp
struct Node {
    size_t index;           // Index of the vector stored here
    size_t axis;            // Which dimension this node splits on
    float split;            // The split value (value at that dimension)
    unique_ptr<Node> left;  // Points with value < split on axis
    unique_ptr<Node> right; // Points with value >= split on axis
};
```

### The Pruning Logic (The Key Insight)
```cpp
float diff = query.data[node->axis] - node->split;  // Distance to splitting plane
const Node* near = diff <= 0 ? node->left.get() : node->right.get();
const Node* far  = diff <= 0 ? node->right.get() : node->left.get();

search_recursive(near, query, k, heap, stats);  // Always search near side

// PRUNING DECISION:
float worst = heap.size() < k ? infinity : heap.top().first;

if (diff * diff < worst) {
    search_recursive(far, query, k, heap, stats);  // Far side might help
} else {
    stats->pruned_branches++;  // SKIP! Everything on far side is too far
}
```

**Why `diff²`?** The split is a hyperplane perpendicular to one axis. `diff` is the distance from the query to that hyperplane. If the closest point we've found so far is closer than the hyperplane distance, nothing on the far side can possibly be closer.

### Build with `nth_element`
```cpp
nth_element(indices.begin(),
            indices.begin() + mid,
            indices.end(),
            [&](size_t a, size_t b) {
                return (*data_)[a].data[axis] < (*data_)[b].data[axis];
            });
```

`nth_element` is O(n) and partially sorts so the median is in the middle. We don't need a full sort — just need to split in half.

---

## The Curse of Dimensionality 🎯

KD-Trees work brilliantly in low dimensions but **degrade to linear scan** in high dimensions:

```
Dimension  | Pruning Rate | Effective Search Time
-----------|--------------|-----------------------
    2      |     90%      | O(log n) — nearly perfect
    5      |     75%      | O(n^0.5) — still good  
   10      |     50%      | O(n^0.7) — getting worse
   20      |     20%      | O(n^0.9) — barely helps
   50      |      5%      | O(n) — basically linear scan
  128      |      1%      | O(n) — completely useless
  768      |      0%      | O(n) — worse than linear (overhead!)
```

**Why?** In high dimensions:
- All points are roughly equidistant (concentration of measure)
- The hyperplane barely separates nearby points
- Almost every branch needs to be searched
- The tree overhead (pointer chasing) makes it slower than a flat scan

**Rule of thumb:** KD-Trees are only useful for dimensions ≤ 20.

---

## Example Walkthrough

```
Dataset (3D): 
  v0 = [1, 5, 3]
  v1 = [4, 2, 7]
  v2 = [7, 8, 1]
  v3 = [3, 6, 5]
  v4 = [9, 1, 4]

Build (depth 0, axis = 0 → split on X):
  Sorted by X: v0(1), v3(3), v1(4), v2(7), v4(9)
  Median: v1(4) → root
  Left: {v0, v3}  Right: {v2, v4}

Build left (depth 1, axis = 1 → split on Y):
  Sorted by Y: v0(5), v3(6)
  Median: v3(6)
  Left: {v0}  Right: {}

Query: [5, 3, 6], k=2

Step 1: Root is v1=[4,2,7]. dist²=(5-4)²+(3-2)²+(6-7)²=1+1+1=3
        heap = [(3, v1)]
        diff = 5-4 = 1 (query X > split X) → go right first

Step 2: Right subtree, axis=1. Node v2=[7,8,1]. dist²=4+25+25=54
        heap = [(3, v1), ...] — v2 too far, keep v1 closer
        Check v4=[9,1,4]. dist²=16+4+4=24. heap = [(24, v4), (3, v1)]
        
Step 3: Check far side (left subtree)?
        diff² = 1² = 1 < heap.worst (24) → YES, must check left!
        
Step 4: Left subtree. Node v3=[3,6,5]. dist²=4+9+1=14.
        14 < 24 → replace! heap = [(14, v3), (3, v1)]
        Check v0=[1,5,3]. dist²=16+4+9=29. 29 > 14 → skip.

Result: [(3, v1), (14, v3)] = v1 and v3 are the 2 nearest neighbors ✓
```

---

## Tradeoffs

| Advantage | Disadvantage |
|-----------|-------------|
| 100% exact results | Degrades in high dimensions (>20) |
| O(log n) in low dims | O(n) in high dims |
| Simple to implement | Not updatable (full rebuild needed) |
| No training needed | Memory overhead (tree nodes + pointers) |
| Good for range queries | Poor for very large k |
