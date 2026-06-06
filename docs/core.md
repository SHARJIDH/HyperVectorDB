# Core Layer — The Foundation

The core layer provides the fundamental building blocks every index uses: vectors, distance computation, and SIMD-accelerated math.

---

## `types.h` — Type Aliases and Enums

```cpp
using dim_t = size_t;      // Vector dimension (e.g., 128, 768, 1536)
using idx_t = uint32_t;    // Vector ID (supports up to ~4 billion vectors)
using dist_t = float;      // Distance value (32-bit float precision)
```

### Why these types?

| Type | Choice | Reasoning |
|------|--------|-----------|
| `dim_t` | `size_t` | Dimensions are never negative, matches STL container sizes |
| `idx_t` | `uint32_t` | 4B vectors is plenty; using 64-bit would waste cache space in neighbor lists |
| `dist_t` | `float` | 32-bit is sufficient precision for similarity ranking; 64-bit doubles would halve SIMD throughput |

### Enums Explained

```cpp
enum class DistanceType {
    L2_SCALAR,   // Pure C++ loop — portable, debuggable
    L2_AVX2      // SIMD-accelerated (ARM NEON on Apple Silicon, AVX2 on Intel/AMD)
};
```

**Why have both?** The scalar version is:
- Debuggable (you can step through it)
- Portable (works on any CPU)
- Reference implementation (to verify SIMD gives same results)

The SIMD version is 4-8x faster but platform-specific.

```cpp
enum class ExecPolicy {
    SINGLE_THREAD,  // Simple, no overhead
    OPENMP          // Parallel across CPU cores
};
```

```cpp
enum class LayoutType {
    AOS,  // Array of Structures: [x0,y0,z0] [x1,y1,z1] [x2,y2,z2]
    SOA   // Structure of Arrays:  [x0,x1,x2] [y0,y1,y2] [z0,z1,z2]
};
```

**AoS vs SoA — why it matters:**

```
AoS (Array of Structures):
  Memory: [v0_dim0, v0_dim1, v0_dim2, ..., v1_dim0, v1_dim1, ...]
  
  ✅ Good for: accessing all dimensions of ONE vector (random access pattern)
  ❌ Bad for: scanning one dimension across ALL vectors

SoA (Structure of Arrays):  
  Memory: [v0_dim0, v1_dim0, v2_dim0, ..., v0_dim1, v1_dim1, ...]
  
  ✅ Good for: SIMD across multiple vectors simultaneously (8 vectors at once)
  ❌ Bad for: accessing a single full vector
```

For brute-force scan where you compare a query against thousands of vectors, SoA allows processing 8 vectors per SIMD instruction.

---

## `vector.h` / `vector.cpp` — The Vector Struct

```cpp
struct Vector {
    dim_t dim;              // How many dimensions (e.g., 128)
    vector<float> data;     // The actual float values

    Vector() : dim(0) {}
    explicit Vector(dim_t d) : dim(d), data(d, 0.0f) {}

    float* raw() { return data.data(); }             // Get raw pointer (for SIMD)
    const float* raw() const { return data.data(); } // Const version

    float norm() const;    // Euclidean norm: sqrt(sum of squares)
    void normalize();      // Divide by norm (make unit length)
};
```

### Line-by-Line Explanation

```cpp
float Vector::norm() const {
    float sum = 0.0f;
    for (float v : data) {    // Iterate every dimension
        sum += v * v;          // Square each component
    }
    return sqrt(sum);          // sqrt(x0² + x1² + ... + xn²)
}
```

This is the **Euclidean norm** (L2 norm). A vector [3, 4] has norm 5 (Pythagorean theorem).

```cpp
void Vector::normalize() {
    float n = norm();
    if (n > 0.0f) {           // Guard against zero-division
        for (float& v : data) {
            v /= n;            // Each component divided by total length
        }
    }
}
```

After normalization, the vector has length 1.0. This is critical for cosine similarity:
- **Cosine distance of normalized vectors = 1 - dot product**
- Much cheaper to compute (no need for sqrt)

---

## `distance.h` / `distance.cpp` — Distance Functions

### L2 (Euclidean) Squared Distance

```cpp
dist_t l2_distance(const Vector& a, const Vector& b) {
    assert(a.dim == b.dim);   // Sanity check: can't compare vectors of different sizes
    
    float sum = 0.0f;
    for (dim_t i = 0; i < a.dim; ++i) {
        float d = a.data[i] - b.data[i];  // Difference per dimension
        sum += d * d;                       // Square it (always positive)
    }
    return sum;  // NOTE: returns squared distance (avoids expensive sqrt)
}
```

**Why squared distance?** We never take the final `sqrt()` because:
1. `sqrt` is expensive (~20 CPU cycles vs 1 for multiply)
2. For **ranking** (who's closest?), sqrt doesn't change the ordering:
   - If `a² < b²`, then `a < b` (for positive values)
3. Every comparison we make is relative, not absolute

**Example:**
```
Vector a = [1.0, 2.0, 3.0]
Vector b = [4.0, 5.0, 6.0]

L2² = (1-4)² + (2-5)² + (3-6)² = 9 + 9 + 9 = 27
L2  = sqrt(27) = 5.196  ← we skip this step
```

### Cosine Distance

```cpp
dist_t cosine_distance(const Vector& a, const Vector& b) {
    assert(a.dim == b.dim);

    float dot = 0.0f;  // Dot product: measures alignment
    float na = 0.0f;   // Norm² of a
    float nb = 0.0f;   // Norm² of b

    for (dim_t i = 0; i < a.dim; ++i) {
        dot += a.data[i] * b.data[i];  // Sum of products
        na  += a.data[i] * a.data[i];  // Sum of squares (a)
        nb  += b.data[i] * b.data[i];  // Sum of squares (b)
    }

    if (na == 0.0f || nb == 0.0f) return 1.0f;  // Zero vector → max distance

    return 1.0f - (dot / (sqrt(na) * sqrt(nb)));  // 1 - cosine_similarity
}
```

**Cosine similarity** measures the **angle** between two vectors, ignoring magnitude:
- 1.0 = identical direction (distance = 0)
- 0.0 = perpendicular (distance = 1)
- -1.0 = opposite direction (distance = 2)

**When to use which:**
| Metric | Use Case |
|--------|----------|
| L2 (Euclidean) | Image embeddings, where magnitude matters |
| Cosine | Text/NLP embeddings (BERT, OpenAI), where direction = meaning |

### The Dispatch Function

```cpp
inline dist_t l2_dispatch(const Vector& a, const Vector& b, DistanceType type) {
    if (type == DistanceType::L2_AVX2) {
        return l2_avx2(a.raw(), b.raw(), a.dim);  // SIMD path
    }
    return l2_distance(a, b);  // Scalar path
}
```

This is a **compile-time strategy pattern**. The caller decides which implementation to use. In production, you'd always use SIMD; the scalar path exists for testing and portability.

---

## `simd.h` / `simd.cpp` — Hardware Acceleration

### What is SIMD?

**S**ingle **I**nstruction, **M**ultiple **D**ata — process 4 or 8 floats in a single CPU instruction.

```
Scalar (1 at a time):          SIMD (4 at a time with NEON):
a[0] - b[0] = d[0]            [a0,a1,a2,a3] - [b0,b1,b2,b3] = [d0,d1,d2,d3]
a[1] - b[1] = d[1]            ← ONE instruction does all 4!
a[2] - b[2] = d[2]
a[3] - b[3] = d[3]
```

### ARM NEON Implementation (Apple Silicon)

```cpp
float l2_avx2(const float* a, const float* b, size_t dim) {
    float32x4_t sum = vdupq_n_f32(0.0f);    // sum = [0, 0, 0, 0]  (4 accumulators)
    size_t i = 0;

    for (; i + 4 <= dim; i += 4) {            // Process 4 floats per iteration
        float32x4_t va = vld1q_f32(a + i);   // Load 4 floats from a
        float32x4_t vb = vld1q_f32(b + i);   // Load 4 floats from b
        float32x4_t diff = vsubq_f32(va, vb); // diff = a - b (4 at once)
        sum = vfmaq_f32(sum, diff, diff);      // sum += diff * diff (fused multiply-add)
    }

    float res = vaddvq_f32(sum);  // Horizontal add: sum[0]+sum[1]+sum[2]+sum[3]

    // Handle remaining elements (if dim not divisible by 4)
    for (; i < dim; ++i) {
        float d = a[i] - b[i];
        res += d * d;
    }

    return res;
}
```

### Line-by-line breakdown:

| Line | What it does | CPU cycles |
|------|-------------|-----------|
| `vdupq_n_f32(0)` | Create register of 4 zeros | 1 |
| `vld1q_f32(a+i)` | Load 128 bits (4 floats) from memory | 1-3 |
| `vsubq_f32(va,vb)` | Subtract 4 pairs simultaneously | 1 |
| `vfmaq_f32(sum,d,d)` | Fused multiply-add: `sum += d*d` | 1 |
| `vaddvq_f32(sum)` | Reduce 4 accumulators to 1 scalar | 3 |

**Speed comparison for dim=128:**
- Scalar: 128 subtracts + 128 multiplies + 128 adds = ~384 operations
- NEON: 32 iterations × 3 instructions + cleanup = ~100 operations
- **~4x speedup** (in practice 3-4x due to memory bandwidth)

### AVX2 Version (Intel/AMD — processes 8 at a time)

```cpp
// Processes 8 floats per iteration (256-bit registers)
__m256 sum = _mm256_setzero_ps();           // 8 accumulators
__m256 va = _mm256_loadu_ps(a + i);         // Load 8 floats
__m256 diff = _mm256_sub_ps(va, vb);        // 8 subtractions
sum = _mm256_fmadd_ps(diff, diff, sum);     // 8 fused multiply-adds
```

AVX2 gives **~8x throughput** per instruction over scalar. Combined with out-of-order execution, real speedup is 5-7x.

---

## `vector_block.h` — SoA Memory Layout

```cpp
struct VectorBlock {
    dim_t dim;           // Dimension of each vector
    size_t size;         // Number of vectors stored
    vector<float> data;  // Flat array: size × dim floats

    VectorBlock(size_t n, dim_t d) : dim(d), size(n), data(n * d) {}

    float* row(size_t i) {
        return data.data() + i * dim;  // Pointer to i-th vector's data
    }
};
```

This stores multiple vectors in a **contiguous flat array** (row-major). It's more cache-friendly than a `vector<Vector>` because there's no pointer indirection — all data is in one allocation.

```
vector<Vector> (AoS with pointers):
┌────────┐     ┌──────────────┐
│ ptr ───┼────→│ 0.1 0.2 0.3  │  (heap allocation 1)
├────────┤     └──────────────┘
│ ptr ───┼────→│ 0.4 0.5 0.6  │  (heap allocation 2)  ← cache miss!
├────────┤     └──────────────┘
│ ptr ───┼────→│ 0.7 0.8 0.9  │  (heap allocation 3)  ← cache miss!
└────────┘     └──────────────┘

VectorBlock (contiguous):
┌─────────────────────────────────────┐
│ 0.1 0.2 0.3 │ 0.4 0.5 0.6 │ 0.7 0.8 0.9 │  (ONE allocation)
└─────────────────────────────────────┘
  ← sequential memory access = CPU prefetcher works perfectly
```

**Impact:** For a scan of 100K vectors, the contiguous layout can be 2-3x faster due to:
1. No pointer chasing
2. Hardware prefetcher predicts sequential access
3. Fewer TLB (Translation Lookaside Buffer) misses
