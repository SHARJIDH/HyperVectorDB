# Storage Layer — Persistence & Memory-Mapped Access

## Overview

The storage layer handles two critical concerns:
1. **Serialization:** Saving index state to disk and loading it back
2. **Memory Mapping:** Accessing large vector files without loading everything into RAM

---

## Serialization (`storage/serialization.h/cpp`)

### What It Does

Converts in-memory data structures to a binary file format and back.

```
In Memory:                              On Disk:
┌──────────────┐                        ┌──────────────────────┐
│ dim_t dim=128│     save_vectors()     │ 0x80 0x00 ... (dim)  │
│ count = 1000 │  ──────────────────→   │ 0xE8 0x03 ... (count)│
│ Vector[0]    │                        │ float × 128          │
│ Vector[1]    │     load_vectors()     │ float × 128          │
│ ...          │  ←──────────────────   │ ...                  │
└──────────────┘                        └──────────────────────┘
```

### Binary Format

```
┌─────────────────────────────────────────────────────┐
│  Offset 0:   dim_t dim         (8 bytes, size_t)    │
│  Offset 8:   size_t count      (8 bytes)            │
│  Offset 16:  float[dim]        (first vector)       │
│  Offset 16 + dim×4: float[dim] (second vector)      │
│  ...                                                 │
│  Offset 16 + count×dim×4: END                       │
└─────────────────────────────────────────────────────┘
```

**Why binary, not JSON/CSV/Protobuf?**

| Format | 1M vectors × 128 dim | Read speed | Complexity |
|--------|----------------------|------------|------------|
| JSON | ~2 GB | 30 seconds | High (parsing) |
| CSV | ~1.5 GB | 20 seconds | Medium |
| Protobuf | ~520 MB | 3 seconds | Medium (schema) |
| **Raw binary** | **512 MB** | **0.5 seconds** | **Minimal** |

Raw binary is:
- **Fastest:** `fread` directly into a float array. No parsing, no conversion.
- **Smallest:** No delimiters, no field names, no type tags.
- **Simplest:** One line of code to read, one to write.

**Tradeoff:** Not human-readable, not portable across endianness (but all modern systems are little-endian).

### Template Helpers

```cpp
// Write any POD (Plain Old Data) type
template<typename T>
static void write_value(ofstream& ofs, const T& val) {
    ofs.write(reinterpret_cast<const char*>(&val), sizeof(T));
}

// Read any POD type
template<typename T>
static T read_value(ifstream& ifs) {
    T val;
    ifs.read(reinterpret_cast<char*>(&val), sizeof(T));
    return val;
}

// Write a vector of POD values
template<typename T>
static void write_vector(ofstream& ofs, const vector<T>& vec) {
    size_t sz = vec.size();
    ofs.write(reinterpret_cast<const char*>(&sz), sizeof(sz));
    ofs.write(reinterpret_cast<const char*>(vec.data()), sz * sizeof(T));
}
```

These are building blocks that each index uses for its own `save()`/`load()` methods.

---

## Memory-Mapped Files (`storage/mmap.h/cpp`)

### What Is mmap?

`mmap` tells the operating system: "Map this file into my address space. Let me access it like an array, but don't actually load it into RAM until I touch each page."

```
Traditional file I/O:                    Memory-Mapped:
┌────────────┐    fread()    ┌────┐     ┌────────────┐     ┌────┐
│  Disk File │ ─────────────→│ RAM│     │  Disk File │     │ RAM│
│  (2 GB)    │  copies all!  │2 GB│     │  (2 GB)    │     │4 KB│ (only pages touched)
└────────────┘               └────┘     └────────────┘     └────┘
                                              │                ↑
Time: 20 seconds                              │  Page fault    │
RAM: 2 GB needed                              └────────────────┘
                                        Time: Instant (no upfront copy)
                                        RAM: Only pages actually accessed
```

### How It Works (OS-Level)

```
1. mmap() call → OS creates page table entries pointing to file
   (No data is read from disk yet!)

2. User accesses address in mapped region
   → CPU raises PAGE FAULT (this address has no physical page!)
   
3. OS page fault handler:
   a) Allocates a 4KB physical page
   b) Reads 4KB from disk into that page
   c) Updates page table
   d) Resumes user code (now the access succeeds)

4. If RAM is full, OS evicts least-recently-used pages
   (They're clean — just disk data — so no write-back needed)
```

### Our Implementation

```cpp
class MmapFile {
    char* data_ = nullptr;   // Pointer to mapped region
    size_t size_ = 0;        // File size
    int fd_ = -1;            // File descriptor

    void open(const string& path) {
        fd_ = ::open(path.c_str(), O_RDONLY);      // Open file
        
        struct stat st;
        fstat(fd_, &st);                            // Get file size
        size_ = st.st_size;
        
        // THE KEY CALL:
        void* mapped = mmap(
            nullptr,        // Let OS choose address
            size_,          // Map entire file
            PROT_READ,      // Read-only access
            MAP_PRIVATE,    // Private copy-on-write
            fd_,            // File descriptor
            0               // Offset (start of file)
        );
        
        // Tell OS we'll read sequentially (helps prefetching)
        madvise(mapped, size_, MADV_SEQUENTIAL);
        
        data_ = static_cast<char*>(mapped);
    }

    void close() {
        munmap(data_, size_);  // Unmap
        ::close(fd_);          // Close file
    }
};
```

### MmapVectors — High-Level Wrapper

```cpp
class MmapVectors {
    MmapFile file_;
    size_t dim_, count_, header_size_;

    void open(const string& path) {
        file_.open(path);
        // Read header directly from mapped memory (no fread!)
        memcpy(&dim_, file_.data(), sizeof(size_t));
        memcpy(&count_, file_.data() + sizeof(size_t), sizeof(size_t));
        header_size_ = 2 * sizeof(size_t);
    }

    // Get pointer to the i-th vector — ZERO COPY!
    const float* get(size_t i) const {
        size_t offset = header_size_ + i * dim_ * sizeof(float);
        return reinterpret_cast<const float*>(file_.data() + offset);
    }
};
```

**Usage example:**
```cpp
MmapVectors vecs;
vecs.open("vectors.bin");  // Instant (no data loaded)

// Access vector #42 — OS loads just that 4KB page from disk
const float* v42 = vecs.get(42);  

// Compute distance — data flows disk→RAM→CPU seamlessly
float dist = l2_from_raw(query, v42, dim);
```

### When to Use mmap

```
┌──────────────────────────────────────────────────────┐
│ Dataset fits in RAM?                                  │
│   YES → Just load into std::vector (simpler)         │
│   NO  → Use mmap (essential)                         │
│                                                       │
│ Access pattern:                                       │
│   Sequential scan → mmap with MADV_SEQUENTIAL        │
│   Random access   → mmap with MADV_RANDOM            │
│   One-time read   → fread might be faster (no faults)│
│                                                       │
│ Latency-sensitive (real-time search)?                 │
│   YES → Pre-load into RAM (mlock or fread)           │
│   NO  → mmap is fine (page faults add ~100μs each)  │
└──────────────────────────────────────────────────────┘
```

### mmap Tradeoffs

| Advantage | Disadvantage |
|-----------|-------------|
| Instant "load" (no upfront I/O) | Page faults cause unpredictable latency |
| Can work with files larger than RAM | First access to each page is slow (~100μs) |
| OS handles caching automatically | POSIX-only (not Windows without extra code) |
| No malloc/free management | Can't easily modify mapped data |
| Multiple processes can share pages | Error handling is complex (SIGBUS) |
| Zero-copy: no memcpy from kernel | Sequential access may be slower than buffered fread |

### Performance Numbers

| Operation | fread (load all) | mmap (first access) | mmap (cached) |
|-----------|-----------------|--------------------|--------------| 
| Open 1GB file | 2.5 seconds | 0.001 seconds | 0.001 seconds |
| Access vector #0 | 0 (already in RAM) | 0.1ms (page fault) | 0 (cached) |
| Sequential scan | 2.5s (all in RAM) | 3s (faults + I/O) | 0.5s (cached) |
| Random access × 1000 | 0 (all in RAM) | 100ms (faults) | 0 (cached) |

**Rule of thumb:** If you access most of the file, `fread` is faster. If you access a small fraction, `mmap` wins massively.

---

## Integration with Indexes

Each index has its own `save()`/`load()` using the serialization helpers:

```
HNSW save format:
  [Header: dim, n, max_level, entry_point, config]
  [Vectors: n × dim floats]
  [Graph: for each node → layer count, then per-layer neighbor lists]

PQ save format:
  [Header: dim, M, ksub, dsub, trained, num_vectors]
  [Codebooks: M × ksub × dsub floats]
  [Codes: num_vectors × M bytes]

VectorDB save format:
  [VectorDBConfig struct]
  [Vector count]
  [All vectors (raw floats)]
  [Trained flag]
  → On load: recreates index and re-inserts everything
```

The design allows each index to have its own optimized format while the unified API handles the routing.
