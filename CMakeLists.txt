# Build targets for all three programming models: CUDA, SYCL, Kokkos

# Example configuration:
#
# mkdir build && cd build
#
## CUDA:
# cmake .. -DCMAKE_CUDA_COMPILER=nvcc
# make -j$(nproc) cuda_bench_tiles
#
## SYCL (AdaptiveCpp):
# cmake .. -DCMAKE_CXX_COMPILER=acpp "-DSYCL_FLAGS=-O3;--acpp-targets=cuda:sm_80"
#
## Kokkos:
# cmake .. -DKokkos_DIR=$KOKKOS_ROOT  # Either module or spack
# make -j$(nproc) kokkos_bench_tiles

cmake_minimum_required(VERSION 3.20)
project(smhpc-experiment LANGUAGES CXX)

# CUDA
# Requires CMAKE_CUDA_COMPILER to set to nvcc
option(WITH_CUDA "Build CUDA targets" ON)

if(WITH_CUDA)
    # Flag because NVCC 12.x rejects GCC > 12
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -allow-unsupported-compiler")
    enable_language(CUDA)
    add_executable(cuda_bench_tiles ${CMAKE_SOURCE_DIR}/src/cuda/bench_tiles.cu)
    set_target_properties(cuda_bench_tiles PROPERTIES CUDA_ARCHITECTURES "80" CUDA_STANDARD 17)
endif()

# SYCL
# Requires SYCL-capable compiler like acpp
option(WITH_SYCL "Build SYCL targets" ON)
if(WITH_SYCL)
    set(SYCL_FLAGS "" CACHE STRING "Extra SYCL compiler flags as semicolon-separated list")
    add_executable(sycl_bench_tiles ${CMAKE_SOURCE_DIR}/src/sycl/bench_tiles.cpp)
    foreach(flag ${SYCL_FLAGS})
        target_compile_options(sycl_bench_tiles PRIVATE ${flag})
        target_link_options(sycl_bench_tiles PRIVATE ${flag})
    endforeach()
endif()

# Kokkos
# Requires existing Kokkos build via find_package
option(WITH_KOKKOS "Build Kokkos targets" ON)
if(WITH_KOKKOS)
    find_package(Kokkos REQUIRED)
    add_executable(kokkos_bench_tiles ${CMAKE_SOURCE_DIR}/src/kokkos/bench_tiles.cpp)
    target_link_libraries(kokkos_bench_tiles PRIVATE Kokkos::kokkos)
endif()
