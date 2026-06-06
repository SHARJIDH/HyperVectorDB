add_library(vdb_hnsw
    hnsw_graph.cpp
    neighbor_selection.cpp
    search.cpp
)

target_link_libraries(vdb_hnsw PUBLIC vdb_core)
target_include_directories(vdb_hnsw PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
