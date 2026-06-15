cmake_minimum_required(VERSION 3.18)
project(deadline_scheduler CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# --- build type ---
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG   "-g -O0 -fsanitize=address,undefined")

# --- include paths ---
include_directories(${CMAKE_SOURCE_DIR}/include)

# --- llama.cpp integration (optional) ---
# Set LLAMA_CPP_DIR to your llama.cpp source directory when configuring:
#   cmake -DLLAMA_CPP_DIR=/path/to/llama.cpp ..
#
# If not set, the project builds in stub mode (no real inference,
# scheduler logic and benchmarks still work with simulated latency).

option(LLAMA_CPP_DIR "" "Path to llama.cpp source directory")

if(LLAMA_CPP_DIR)
    message(STATUS "llama.cpp found at: ${LLAMA_CPP_DIR}")

    add_subdirectory(${LLAMA_CPP_DIR} ${CMAKE_BINARY_DIR}/llama_build)

    set(LLAMA_AVAILABLE TRUE)
    add_compile_definitions(LLAMA_CPP_AVAILABLE)

    # detect Metal (Apple Silicon)
    if(APPLE)
        find_library(METAL_LIB Metal)
        if(METAL_LIB)
            message(STATUS "Metal backend available")
            add_compile_definitions(GGML_USE_METAL)
        endif()
    endif()

    # detect CUDA
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        message(STATUS "CUDA backend available: ${CUDAToolkit_VERSION}")
        add_compile_definitions(GGML_USE_CUDA)
    endif()

else()
    message(STATUS "LLAMA_CPP_DIR not set — building in stub mode")
    message(STATUS "To enable real inference: cmake -DLLAMA_CPP_DIR=/path/to/llama.cpp ..")
    set(LLAMA_AVAILABLE FALSE)
endif()

# --- benchmark executable ---
add_executable(benchmark benchmarks/benchmark.cpp)

target_include_directories(benchmark PRIVATE ${CMAKE_SOURCE_DIR}/include)

if(LLAMA_AVAILABLE)
    target_link_libraries(benchmark PRIVATE llama)
    target_include_directories(benchmark PRIVATE ${LLAMA_CPP_DIR})
endif()

# pthreads
find_package(Threads REQUIRED)
target_link_libraries(benchmark PRIVATE Threads::Threads)

# --- unit tests ---
# Uses a minimal single-header test framework (no external dependencies).
enable_testing()

add_executable(test_scheduler
    tests/test_scheduler.cpp
    tests/test_utilization.cpp
    tests/test_metrics.cpp
)
target_include_directories(test_scheduler PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(test_scheduler PRIVATE Threads::Threads)

add_test(NAME scheduler_tests COMMAND test_scheduler)

# --- install results directory ---
file(MAKE_DIRECTORY ${CMAKE_SOURCE_DIR}/results)

message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ standard: ${CMAKE_CXX_STANDARD}")
