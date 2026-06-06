#include "serialization.h"

#include <stdexcept>

namespace vdb {

void Serializer::save_vectors(const std::string& path, const std::vector<Vector>& vectors) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot open file for writing: " + path);

    if (vectors.empty()) {
        dim_t dim = 0;
        size_t count = 0;
        ofs.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        ofs.write(reinterpret_cast<const char*>(&count), sizeof(count));
        return;
    }

    dim_t dim = vectors[0].dim;
    size_t count = vectors.size();

    ofs.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
    ofs.write(reinterpret_cast<const char*>(&count), sizeof(count));

    for (const auto& v : vectors) {
        ofs.write(reinterpret_cast<const char*>(v.raw()), dim * sizeof(float));
    }
}

std::vector<Vector> Serializer::load_vectors(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open file for reading: " + path);

    dim_t dim;
    size_t count;
    ifs.read(reinterpret_cast<char*>(&dim), sizeof(dim));
    ifs.read(reinterpret_cast<char*>(&count), sizeof(count));

    std::vector<Vector> vectors;
    vectors.reserve(count);

    for (size_t i = 0; i < count; ++i) {
        Vector v(dim);
        ifs.read(reinterpret_cast<char*>(v.raw()), dim * sizeof(float));
        vectors.push_back(std::move(v));
    }

    return vectors;
}

void Serializer::write_raw(std::ofstream& ofs, const void* data, size_t bytes) {
    ofs.write(reinterpret_cast<const char*>(data), bytes);
}

void Serializer::read_raw(std::ifstream& ifs, void* data, size_t bytes) {
    ifs.read(reinterpret_cast<char*>(data), bytes);
}

} // namespace vdb
