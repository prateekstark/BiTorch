cmake_minimum_required(VERSION 3.18)
project(BiTorch LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(BITORCH_ENABLE_CUDA "Build CUDA kernels if available" ON)
option(BITORCH_BUILD_PYTHON "Build Python C++ extension module (_C)" ON)
option(BITORCH_BUILD_TESTS "Build C++ unit tests" ON)
option(BITORCH_BUILD_BENCHMARKS "Build C++ benchmarks" ON)

# Default to Release build with aggressive optimizations
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Find Python (from starkml or active environment)
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

# Auto-discover Torch CMake prefix path from Python if not explicitly provided
if(NOT DEFINED CMAKE_PREFIX_PATH)
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
        OUTPUT_VARIABLE TORCH_CMAKE_PREFIX
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    list(APPEND CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX}")
endif()

# Check CUDA availability
if(BITORCH_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 20)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        set(BITORCH_CUDA_FOUND ON)
        message(STATUS "BiTorch: CUDA enabled (${CMAKE_CUDA_COMPILER})")
    else()
        set(BITORCH_CUDA_FOUND OFF)
        message(STATUS "BiTorch: CUDA compiler not found, building CPU-only")
    endif()
else()
    set(BITORCH_CUDA_FOUND OFF)
endif()

# Auto-discover conda CUDA toolkit layout (targets/x86_64-linux/include)
if(BITORCH_CUDA_FOUND)
    get_filename_component(_NVCC_BIN_DIR "${CMAKE_CUDA_COMPILER}" DIRECTORY)
    get_filename_component(_CUDA_ROOT_GUESS "${_NVCC_BIN_DIR}" DIRECTORY)
    if(EXISTS "${_CUDA_ROOT_GUESS}/targets/x86_64-linux/include/cuda_runtime.h")
        if(NOT DEFINED CUDA_TOOLKIT_ROOT_DIR)
            set(CUDA_TOOLKIT_ROOT_DIR "${_CUDA_ROOT_GUESS}" CACHE PATH "" FORCE)
            set(CUDAToolkit_ROOT "${_CUDA_ROOT_GUESS}" CACHE PATH "" FORCE)
        endif()
        set(CUDA_INCLUDE_DIRS "${_CUDA_ROOT_GUESS}/targets/x86_64-linux/include" CACHE PATH "" FORCE)
        list(APPEND CMAKE_INCLUDE_PATH "${_CUDA_ROOT_GUESS}/targets/x86_64-linux/include")
    endif()
endif()

find_package(Torch REQUIRED)
find_package(OpenMP)

# Core sources
set(BITORCH_CPU_SOURCES
    csrc/cpu/pack_avx2.cpp
    csrc/cpu/bgemm_avx2.cpp
    csrc/cpu/w1a32_avx2.cpp
    csrc/cpu/w1a8_avx2.cpp
    csrc/cpu/w8_avx2.cpp
    csrc/cpu/bconv2d_cpu.cpp
    csrc/cpu/ste_cpu.cpp
)

set(BITORCH_CORE_SOURCES
    csrc/core/binary_tensor.cpp
    csrc/core/functional.cpp
    csrc/core/nn.cpp
    csrc/core/optim.cpp
    csrc/core/hebbian_ff.cpp
)

set(BITORCH_CUDA_SOURCES
    csrc/cuda/pack_cuda.cu
    csrc/cuda/bgemm_cuda.cu
    csrc/cuda/w1a32_cuda.cu
    csrc/cuda/w1a8_cuda.cu
    csrc/cuda/w8_cuda.cu
    csrc/cuda/bconv2d_cuda.cu
    csrc/cuda/ste_cuda.cu
    csrc/cuda/hebbian_ff_cuda.cu
)

if(BITORCH_CUDA_FOUND)
    add_library(bitorch_core SHARED
        ${BITORCH_CPU_SOURCES}
        ${BITORCH_CORE_SOURCES}
        ${BITORCH_CUDA_SOURCES}
    )
    target_compile_definitions(bitorch_core PUBLIC BITORCH_WITH_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set_target_properties(bitorch_core PROPERTIES CUDA_ARCHITECTURES "native")
    endif()
    target_compile_options(bitorch_core PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Wno-deprecated-gpu-targets>
    )
else()
    add_library(bitorch_core SHARED
        ${BITORCH_CPU_SOURCES}
        ${BITORCH_CORE_SOURCES}
    )
endif()

target_include_directories(bitorch_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${TORCH_INCLUDE_DIRS}
)

# Portable per-architecture SIMD flags (x86_64 AVX-512/AVX2, ARM64 NEON, generic fallback)
option(BITORCH_PORTABLE "Build portable binary without -march=native" OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    if(BITORCH_PORTABLE)
        set(BITORCH_CXX_ARCH_FLAGS -mavx2 -mpopcnt -mfma)
    else()
        set(BITORCH_CXX_ARCH_FLAGS -march=native)
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    if(BITORCH_PORTABLE)
        set(BITORCH_CXX_ARCH_FLAGS -march=armv8-a+simd)
    else()
        set(BITORCH_CXX_ARCH_FLAGS -mcpu=native)
    endif()
else()
    set(BITORCH_CXX_ARCH_FLAGS "")
endif()

target_compile_options(bitorch_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 ${BITORCH_CXX_ARCH_FLAGS} -funroll-loops -Wall -Wextra -Wno-unused-parameter>
)

target_link_libraries(bitorch_core PUBLIC ${TORCH_LIBRARIES})
if(OpenMP_CXX_FOUND)
    target_link_libraries(bitorch_core PUBLIC OpenMP::OpenMP_CXX)
endif()

# Ensure RPATH finds libtorch & libbitorch_core without manual LD_LIBRARY_PATH
set_target_properties(bitorch_core PROPERTIES
    BUILD_RPATH "${TORCH_INSTALL_PREFIX}/lib"
    INSTALL_RPATH "$ORIGIN:${TORCH_INSTALL_PREFIX}/lib"
)

# ============================================================================
# Python Extension Module (bitorch._C)
# ============================================================================
if(BITORCH_BUILD_PYTHON)
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))"
        OUTPUT_VARIABLE PYTHON_EXT_SUFFIX
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))"
        OUTPUT_VARIABLE TORCH_LIB_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )

    add_library(bitorch_python MODULE csrc/python/bindings.cpp)
    target_link_libraries(bitorch_python PRIVATE
        bitorch_core
        ${TORCH_LIBRARIES}
        "${TORCH_LIB_DIR}/libtorch_python.so"
        Python3::Module
    )
    target_include_directories(bitorch_python PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${TORCH_INCLUDE_DIRS}
        ${Python3_INCLUDE_DIRS}
    )
    target_compile_options(bitorch_python PRIVATE -O3 -Wall -Wno-unused-parameter)
    set_target_properties(bitorch_python PROPERTIES
        PREFIX ""
        OUTPUT_NAME "_C"
        SUFFIX "${PYTHON_EXT_SUFFIX}"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python/bitorch"
        BUILD_RPATH "${CMAKE_BINARY_DIR}:${TORCH_LIB_DIR}"
        INSTALL_RPATH "$ORIGIN:${TORCH_LIB_DIR}"
    )
    # Also copy libbitorch_core next to _C so python/bitorch is self-contained
    add_custom_command(TARGET bitorch_python POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:bitorch_core>
            "${CMAKE_CURRENT_SOURCE_DIR}/python/bitorch/"
    )
endif()

# Find conda/env lib directory for transitive MKL/CUDA/cuDNN shared libs
get_filename_component(_PY_BIN_DIR "${Python3_EXECUTABLE}" DIRECTORY)
get_filename_component(_ENV_ROOT_DIR "${_PY_BIN_DIR}" DIRECTORY)
set(ENV_LIB_DIR "${_ENV_ROOT_DIR}/lib")

# ============================================================================
# C++ Tests
# ============================================================================
if(BITORCH_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/cpp/test_bitorch_cpp.cpp")
    add_executable(test_bitorch_cpp tests/cpp/test_bitorch_cpp.cpp)
    target_link_libraries(test_bitorch_cpp PRIVATE bitorch_core ${TORCH_LIBRARIES})
    target_link_options(test_bitorch_cpp PRIVATE "-Wl,-rpath-link,${ENV_LIB_DIR}" "-Wl,-rpath-link,${TORCH_INSTALL_PREFIX}/lib")
    set_target_properties(test_bitorch_cpp PROPERTIES
        BUILD_RPATH "${CMAKE_BINARY_DIR}:${TORCH_INSTALL_PREFIX}/lib:${ENV_LIB_DIR}"
    )
endif()

# ============================================================================
# C++ Benchmarks
# ============================================================================
if(BITORCH_BUILD_BENCHMARKS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/cpp/bench_bitorch_vs_libtorch.cpp")
    add_executable(bench_bitorch_vs_libtorch benchmarks/cpp/bench_bitorch_vs_libtorch.cpp)
    target_link_libraries(bench_bitorch_vs_libtorch PRIVATE bitorch_core ${TORCH_LIBRARIES})
    target_link_options(bench_bitorch_vs_libtorch PRIVATE "-Wl,-rpath-link,${ENV_LIB_DIR}" "-Wl,-rpath-link,${TORCH_INSTALL_PREFIX}/lib")
    set_target_properties(bench_bitorch_vs_libtorch PROPERTIES
        BUILD_RPATH "${CMAKE_BINARY_DIR}:${TORCH_INSTALL_PREFIX}/lib:${ENV_LIB_DIR}"
    )
endif()

# ============================================================================
# C++ Examples
# ============================================================================
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/cpp/train_100m_zero_autograd.cpp")
    add_executable(train_100m_zero_autograd examples/cpp/train_100m_zero_autograd.cpp)
    target_link_libraries(train_100m_zero_autograd PRIVATE bitorch_core ${TORCH_LIBRARIES})
    target_link_options(train_100m_zero_autograd PRIVATE "-Wl,-rpath-link,${ENV_LIB_DIR}" "-Wl,-rpath-link,${TORCH_INSTALL_PREFIX}/lib")
    set_target_properties(train_100m_zero_autograd PROPERTIES
        BUILD_RPATH "${CMAKE_BINARY_DIR}:${TORCH_INSTALL_PREFIX}/lib:${ENV_LIB_DIR}"
    )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/cpp/train_bayesbinn_shakespeare.cpp")
    add_executable(train_bayesbinn_shakespeare examples/cpp/train_bayesbinn_shakespeare.cpp)
    target_link_libraries(train_bayesbinn_shakespeare PRIVATE bitorch_core ${TORCH_LIBRARIES})
    target_link_options(train_bayesbinn_shakespeare PRIVATE "-Wl,-rpath-link,${ENV_LIB_DIR}" "-Wl,-rpath-link,${TORCH_INSTALL_PREFIX}/lib")
    set_target_properties(train_bayesbinn_shakespeare PROPERTIES
        BUILD_RPATH "${CMAKE_BINARY_DIR}:${TORCH_INSTALL_PREFIX}/lib:${ENV_LIB_DIR}"
    )
endif()
