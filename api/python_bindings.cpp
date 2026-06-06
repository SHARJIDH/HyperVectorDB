#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

#include "api.h"

namespace py = pybind11;

PYBIND11_MODULE(vectordb, m) {
    m.doc() = "Vector Database from Scratch - Python bindings";

    // Enums
    py::enum_<vdb::IndexType>(m, "IndexType")
        .value("LINEAR_SCAN", vdb::IndexType::LINEAR_SCAN)
        .value("KD_TREE", vdb::IndexType::KD_TREE)
        .value("IVF", vdb::IndexType::IVF)
        .value("HNSW", vdb::IndexType::HNSW)
        .value("PQ", vdb::IndexType::PQ);

    py::enum_<vdb::DistanceType>(m, "DistanceType")
        .value("L2_SCALAR", vdb::DistanceType::L2_SCALAR)
        .value("L2_AVX2", vdb::DistanceType::L2_AVX2);

    // Config
    py::class_<vdb::VectorDBConfig>(m, "VectorDBConfig")
        .def(py::init<>())
        .def_readwrite("dim", &vdb::VectorDBConfig::dim)
        .def_readwrite("index_type", &vdb::VectorDBConfig::index_type)
        .def_readwrite("hnsw_M", &vdb::VectorDBConfig::hnsw_M)
        .def_readwrite("hnsw_ef_construction", &vdb::VectorDBConfig::hnsw_ef_construction)
        .def_readwrite("hnsw_ef_search", &vdb::VectorDBConfig::hnsw_ef_search)
        .def_readwrite("ivf_nlist", &vdb::VectorDBConfig::ivf_nlist)
        .def_readwrite("ivf_nprobe", &vdb::VectorDBConfig::ivf_nprobe)
        .def_readwrite("pq_M", &vdb::VectorDBConfig::pq_M)
        .def_readwrite("pq_ksub", &vdb::VectorDBConfig::pq_ksub)
        .def_readwrite("distance", &vdb::VectorDBConfig::distance);

    // SearchResult
    py::class_<vdb::SearchResult>(m, "SearchResult")
        .def_readonly("id", &vdb::SearchResult::id)
        .def_readonly("distance", &vdb::SearchResult::distance)
        .def("__repr__", [](const vdb::SearchResult& r) {
            return "SearchResult(id=" + std::to_string(r.id) +
                   ", distance=" + std::to_string(r.distance) + ")";
        });

    // VectorDB
    py::class_<vdb::VectorDB>(m, "VectorDB")
        .def(py::init<const vdb::VectorDBConfig&>(), py::arg("config"))
        .def("insert", [](vdb::VectorDB& db, py::array_t<float> arr) {
            py::buffer_info buf = arr.request();
            if (buf.ndim != 1) throw std::runtime_error("Expected 1D array");
            std::vector<float> vec(static_cast<float*>(buf.ptr),
                                   static_cast<float*>(buf.ptr) + buf.shape[0]);
            return db.insert(vec);
        }, py::arg("vector"), "Insert a single vector, returns its ID")
        .def("insert_batch", [](vdb::VectorDB& db, py::array_t<float> arr) {
            py::buffer_info buf = arr.request();
            if (buf.ndim != 2) throw std::runtime_error("Expected 2D array (n x dim)");
            size_t n = buf.shape[0];
            size_t dim = buf.shape[1];
            float* ptr = static_cast<float*>(buf.ptr);
            std::vector<std::vector<float>> batch;
            batch.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                batch.emplace_back(ptr + i * dim, ptr + (i + 1) * dim);
            }
            return db.insert_batch(batch);
        }, py::arg("vectors"), "Insert a batch of vectors (2D numpy array)")
        .def("search", [](const vdb::VectorDB& db, py::array_t<float> arr, size_t k) {
            py::buffer_info buf = arr.request();
            if (buf.ndim != 1) throw std::runtime_error("Expected 1D array");
            std::vector<float> query(static_cast<float*>(buf.ptr),
                                     static_cast<float*>(buf.ptr) + buf.shape[0]);
            auto results = db.search(query, k);

            // Return as numpy structured array for convenience
            py::list out;
            for (const auto& r : results) {
                out.append(py::make_tuple(r.id, r.distance));
            }
            return out;
        }, py::arg("query"), py::arg("k") = 10, "Search for k nearest neighbors")
        .def("train", &vdb::VectorDB::train, "Train the index (required for IVF/PQ)")
        .def("save", &vdb::VectorDB::save, py::arg("path"), "Save database to file")
        .def_static("load", &vdb::VectorDB::load, py::arg("path"), "Load database from file")
        .def_property_readonly("size", &vdb::VectorDB::size)
        .def_property_readonly("dim", &vdb::VectorDB::dim)
        .def_property_readonly("index_type", &vdb::VectorDB::index_type);
}
