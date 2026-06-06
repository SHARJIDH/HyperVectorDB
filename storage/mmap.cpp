#include "mmap.h"

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>

namespace vdb {

MmapFile::~MmapFile() {
    close();
}

MmapFile::MmapFile(MmapFile&& other) noexcept
    : data_(other.data_), size_(other.size_), fd_(other.fd_) {
    other.data_ = nullptr;
    other.size_ = 0;
    other.fd_ = -1;
}

MmapFile& MmapFile::operator=(MmapFile&& other) noexcept {
    if (this != &other) {
        close();
        data_ = other.data_;
        size_ = other.size_;
        fd_ = other.fd_;
        other.data_ = nullptr;
        other.size_ = 0;
        other.fd_ = -1;
    }
    return *this;
}

void MmapFile::open(const std::string& path) {
    close(); // close any existing mapping

    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        throw std::runtime_error("MmapFile: cannot open file: " + path);
    }

    struct stat st;
    if (fstat(fd_, &st) != 0) {
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("MmapFile: cannot stat file: " + path);
    }

    size_ = static_cast<size_t>(st.st_size);
    if (size_ == 0) {
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("MmapFile: file is empty: " + path);
    }

    void* mapped = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped == MAP_FAILED) {
        ::close(fd_);
        fd_ = -1;
        throw std::runtime_error("MmapFile: mmap failed: " + path);
    }

    // Advise the kernel we'll read sequentially
    madvise(mapped, size_, MADV_SEQUENTIAL);

    data_ = static_cast<char*>(mapped);
}

void MmapFile::close() {
    if (data_) {
        munmap(data_, size_);
        data_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    size_ = 0;
}

const char* MmapFile::at(size_t offset) const {
    if (offset >= size_) {
        throw std::runtime_error("MmapFile: offset out of bounds");
    }
    return data_ + offset;
}

// --- MmapVectors ---

void MmapVectors::open(const std::string& path) {
    file_.open(path);

    // Read header: [dim_t dim][size_t count]
    header_size_ = sizeof(size_t) + sizeof(size_t);
    if (file_.size() < header_size_) {
        throw std::runtime_error("MmapVectors: file too small for header");
    }

    std::memcpy(&dim_, file_.data(), sizeof(size_t));
    std::memcpy(&count_, file_.data() + sizeof(size_t), sizeof(size_t));

    size_t expected = header_size_ + count_ * dim_ * sizeof(float);
    if (file_.size() < expected) {
        throw std::runtime_error("MmapVectors: file size mismatch");
    }
}

const float* MmapVectors::get(size_t i) const {
    if (i >= count_) {
        throw std::runtime_error("MmapVectors: index out of bounds");
    }
    size_t offset = header_size_ + i * dim_ * sizeof(float);
    return reinterpret_cast<const float*>(file_.data() + offset);
}

} // namespace vdb
