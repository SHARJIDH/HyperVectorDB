add_subdirectory(hnsw)

add_library(vdb_indexes
    linear_scan.cpp
    kd_tree.cpp
    ivf.cpp
    pq.cpp
)

target_link_libraries(vdb_indexes PUBLIC vdb_core vdb_hnsw)
target_include_directories(vdb_indexes PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
