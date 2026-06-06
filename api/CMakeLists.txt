# API library (C++)
add_library(vdb_api
    api.cpp
)

target_link_libraries(vdb_api PUBLIC
    vdb_core
    vdb_indexes
    vdb_hnsw
    vdb_storage
)
target_include_directories(vdb_api PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# Python bindings (optional, only if pybind11 is available)
option(BUILD_PYTHON_BINDINGS "Build Python bindings" OFF)

if(BUILD_PYTHON_BINDINGS)
    include(${CMAKE_SOURCE_DIR}/cmake/pybind11.cmake)
    pybind11_add_module(vectordb python_bindings.cpp)
    target_link_libraries(vectordb PRIVATE vdb_api)
endif()
