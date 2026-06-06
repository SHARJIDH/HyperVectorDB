# System Architecture

## High-Level Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                        USER APPLICATION                               │
│                   (C++ / Python via pybind11)                         │
└─────────────────────────────────┬───────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│                          API LAYER (api/)                             │
│  ┌─────────────┐  ┌──────────┐  ┌──────────┐  ┌────────────────┐   │
│  │  VectorDB   │  │  insert  │  │  search  │  │  save / load   │   │
│  │  (unified)  │  │          │  │          │  │                │   │
│  └──────┬──────┘  └────┬─────┘  └────┬─────┘  └───────┬────────┘   │
└─────────┼──────────────┼─────────────┼─────────────────┼───────────┘
          │              │             │                 │
          ▼              ▼             ▼                 ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        INDEX LAYER (indexes/)                         │
│                                                                       │
│  ┌──────────┐  ┌────────┐  ┌─────┐  ┌─────┐  ┌───────────────┐    │
│  │  Linear  │  │KD-Tree │  │ IVF │  │ PQ  │  │     HNSW      │    │
│  │  Scan    │  │        │  │     │  │     │  │               │    │
│  └────┬─────┘  └───┬────┘  └──┬──┘  └──┬──┘  └───────┬───────┘    │
│       │             │          │        │             │             │
└───────┼─────────────┼──────────┼────────┼─────────────┼─────────────┘
        │             │          │        │             │
        ▼             ▼          ▼        ▼             ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        CORE LAYER (core/)                             │
│                                                                       │
│  ┌──────────┐  ┌────────────────────┐  ┌──────────────────────┐     │
│  │  Vector  │  │ Distance Functions │  │   SIMD Acceleration  │     │
│  │  struct  │  │ (L2, Cosine)       │  │ (NEON / AVX2)        │     │
│  └──────────┘  └────────────────────┘  └──────────────────────┘     │
│                                                                       │
│  ┌──────────────┐  ┌────────────┐                                    │
│  │  VectorBlock │  │   Types    │                                    │
│  │  (SoA data)  │  │ (idx, dim) │                                    │
│  └──────────────┘  └────────────┘                                    │
└─────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      STORAGE LAYER (storage/)                         │
│                                                                       │
│  ┌───────────────────────┐  ┌──────────────────────────────────┐    │
│  │    Serialization      │  │        Memory-Mapped Files       │    │
│  │  (binary save/load)   │  │  (zero-copy read from disk)      │    │
│  └───────────────────────┘  └──────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────┘
```

## Data Flow: Insert Operation

```
User calls: db.insert([0.1, 0.2, 0.3, ...])
                    │
                    ▼
        ┌─────────────────────┐
        │  Validate dimension  │
        │  (query.dim == cfg)  │
        └──────────┬──────────┘
                   │
                   ▼
        ┌─────────────────────┐
        │  Create Vector obj   │
        │  Assign ID = next_id │
        └──────────┬──────────┘
                   │
                   ▼
        ┌─────────────────────┐
        │  Store in master     │
        │  vector list         │
        │  (for persistence)   │
        └──────────┬──────────┘
                   │
                   ▼
    ┌──────────────┴──────────────┐
    │   Which index type?          │
    ├──────────────────────────────┤
    │ LINEAR → append to list      │
    │ KD_TREE → defer (need build) │
    │ IVF → assign to centroid     │
    │ HNSW → insert into graph     │
    │ PQ → encode & store code     │
    └──────────────────────────────┘
```

## Data Flow: Search Operation

```
User calls: db.search([0.5, 0.6, 0.7, ...], k=10)
                    │
                    ▼
        ┌─────────────────────┐
        │  Validate dimension  │
        └──────────┬──────────┘
                   │
                   ▼
    ┌──────────────┴──────────────────────────────────────┐
    │                   INDEX DISPATCH                      │
    ├──────────────────────────────────────────────────────┤
    │                                                      │
    │  LINEAR:  Scan all vectors, keep top-k heap          │
    │                                                      │
    │  KD_TREE: Recursive search with branch pruning       │
    │                                                      │
    │  IVF:    Find nprobe closest centroids               │
    │          → Scan those inverted lists only             │
    │                                                      │
    │  HNSW:   Greedy descent from top layer               │
    │          → Beam search at layer 0                    │
    │                                                      │
    │  PQ:     Build distance table (M × 256)              │
    │          → Scan codes with table lookups             │
    │                                                      │
    └──────────────────────────┬───────────────────────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │  Return top-k results │
                    │  sorted by distance   │
                    └─────────────────────┘
```

## Data Flow: HNSW Insert (Detailed)

This is the most complex operation in the system:

```
insert(vector v):
    │
    ▼
┌─────────────────────────────────────┐
│ 1. Assign random level L            │
│    L = floor(-ln(uniform) × mL)     │
│    Typically: L=0 (63%), L=1 (23%), │
│    L=2 (9%), L=3 (3%), ...          │
└──────────────────┬──────────────────┘
                   │
                   ▼
┌─────────────────────────────────────┐
│ 2. PHASE 1: Greedy descent          │
│    From top layer → L+1             │
│    At each layer: follow edges to    │
│    the single closest node           │
│                                      │
│    Layer 4: ●───●───●───◆           │
│    Layer 3: ●───●───◆───●───●       │
│    Layer 2: ●───◆───●───●───●───●   │
│         (◆ = current closest)        │
└──────────────────┬──────────────────┘
                   │
                   ▼
┌─────────────────────────────────────┐
│ 3. PHASE 2: Beam search & connect   │
│    From layer min(L, max_level) → 0 │
│                                      │
│    At EACH layer:                    │
│    a) beam_search(ef_construction)   │
│       → find ef closest candidates   │
│    b) select_neighbors_heuristic(M)  │
│       → pick diverse M neighbors     │
│    c) Add bidirectional edges         │
│    d) Prune any neighbor > M edges   │
└──────────────────┬──────────────────┘
                   │
                   ▼
┌─────────────────────────────────────┐
│ 4. Update entry point if L > max    │
└─────────────────────────────────────┘
```

## Memory Layout

```
┌─────────────── HNSWIndex ───────────────┐
│                                          │
│  vectors_: [v0][v1][v2][v3]...[vN]       │  ← raw float arrays
│                                          │
│  nodes_:                                 │
│  ┌─────────────────────────────────┐     │
│  │ Node 0:                         │     │
│  │   max_layer = 2                 │     │
│  │   neighbors[0] = [3, 7, 12, 5] │     │  ← layer 0 (densest)
│  │   neighbors[1] = [7, 12]       │     │  ← layer 1
│  │   neighbors[2] = [12]          │     │  ← layer 2 (sparsest)
│  ├─────────────────────────────────┤     │
│  │ Node 1:                         │     │
│  │   max_layer = 0                 │     │
│  │   neighbors[0] = [0, 4, 9]     │     │  ← only exists at layer 0
│  ├─────────────────────────────────┤     │
│  │ ...                             │     │
│  └─────────────────────────────────┘     │
│                                          │
│  entry_point_ = 42                       │  ← node with highest layer
│  max_level_ = 4                          │
└──────────────────────────────────────────┘
```

## Dependency Graph (Build Order)

```
vdb_core  ←─── vdb_storage
    ↑               ↑
    │               │
vdb_hnsw            │
    ↑               │
    │               │
vdb_indexes ────────┘
    ↑
    │
vdb_api
    ↑
    │
bench_linear, bench_ktree, gen_synth
```

Each library only depends on the layers below it. No circular dependencies.

## Thread Safety Model

```
Current model: SINGLE-WRITER, MULTI-READER

┌──────────────────────────────────────────┐
│  Insert operations:  NOT thread-safe     │
│  Search operations:  Thread-safe (const) │
│  Train operations:   NOT thread-safe     │
│  Save/Load:          NOT thread-safe     │
└──────────────────────────────────────────┘

Typical usage pattern:
  1. Build phase:    single-threaded inserts
  2. Freeze:         call train() if needed
  3. Serve phase:    multi-threaded searches (all const)
```

This is the same model used by Faiss, Annoy, and most production vector DBs.
The index is built offline, then served read-only.
