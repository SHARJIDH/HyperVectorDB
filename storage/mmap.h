#pragma once
#include <string>
#include <cstddef>
#include <stdexcept>

namespace vdb {

/// Memory-mapped file for read-only access to large vector datasets.
/// Avoids loading entire files into RAM -- the OS pages data in on demand.
class MmapFile {
public:
    MmapFile() = default;
    ~MmapFile();

    // Non-copyable
    MmapFile(const MmapFile&) = delete;
    MmapFile& operator=(const MmapFile&) = delete;

    // Movable
    MmapFile(MmapFile&& other) noexcept;
    MmapFile& operator=(MmapFile&& other) noexcept;

    /// Open a file and memory-map it (read-only)
    void open(const std::string& path);

    /// Close the mapping
    void close();

    /// Is the file currently mapped?
    bool is_open() const { return data_ != nullptr; }

    /// Get pointer to mapped data
    const char* data() const { return data_; }

    /// Get pointer at byte offset
    const char* at(size_t offset) const;

    /// Get typed pointer at byte offset
    template<typename T>
    const T* at_typed(size_t offset) const {
        return reinterpret_cast<const T*>(data_ + offset);
    }

    /// File size in bytes
    size_t size() const { return size_; }

private:
    char* data_ = nullptr;
    size_t size_ = 0;
    int fd_ = -1;
};

/// Read-only access to a flat vector file via mmap.
/// Expected file format: [dim_t dim][size_t count][float data[count * dim]]
class MmapVectors {
public:
    MmapVectors() = default;

    /// Open a vector file
    void open(const std::string& path);

    /// Get dimension
    size_t dim() const { return dim_; }

    /// Get number of vectors
    size_t count() const { return count_; }

    /// Get pointer to the i-th vector's data
    const float* get(size_t i) const;

    /// Is open
    bool is_open() const { return file_.is_open(); }

private:
    MmapFile file_;
    size_t dim_ = 0;
    size_t count_ = 0;
    size_t header_size_ = 0;
};

} // namespace vdb
