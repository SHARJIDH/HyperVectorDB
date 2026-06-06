add_library(vdb_storage
    serialization.cpp
    mmap.cpp
)

target_link_libraries(vdb_storage PUBLIC vdb_core)
target_include_directories(vdb_storage PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
