#pragma once
#include <string>
#include <vector>
#include <fstream>

#include "../core/vector.h"
#include "../core/types.h"

namespace vdb {

/// Binary serialization utilities for vectors and indexes.
/// Format: simple header + raw data. No compression.
class Serializer {
public:
    /// Save a collection of vectors to binary file
    /// Format: [dim_t dim][size_t count][float data...]
    static void save_vectors(const std::string& path, const std::vector<Vector>& vectors);

    /// Load vectors from binary file
    static std::vector<Vector> load_vectors(const std::string& path);

    /// Generic binary write helpers
    static void write_raw(std::ofstream& ofs, const void* data, size_t bytes);
    static void read_raw(std::ifstream& ifs, void* data, size_t bytes);

    /// Write a single POD value
    template<typename T>
    static void write_value(std::ofstream& ofs, const T& val) {
        ofs.write(reinterpret_cast<const char*>(&val), sizeof(T));
    }

    /// Read a single POD value
    template<typename T>
    static T read_value(std::ifstream& ifs) {
        T val;
        ifs.read(reinterpret_cast<char*>(&val), sizeof(T));
        return val;
    }

    /// Write a vector of POD values
    template<typename T>
    static void write_vector(std::ofstream& ofs, const std::vector<T>& vec) {
        size_t sz = vec.size();
        ofs.write(reinterpret_cast<const char*>(&sz), sizeof(sz));
        if (sz > 0) {
            ofs.write(reinterpret_cast<const char*>(vec.data()), sz * sizeof(T));
        }
    }

    /// Read a vector of POD values
    template<typename T>
    static std::vector<T> read_vector(std::ifstream& ifs) {
        size_t sz;
        ifs.read(reinterpret_cast<char*>(&sz), sizeof(sz));
        std::vector<T> vec(sz);
        if (sz > 0) {
            ifs.read(reinterpret_cast<char*>(vec.data()), sz * sizeof(T));
        }
        return vec;
    }
};

} // namespace vdb
