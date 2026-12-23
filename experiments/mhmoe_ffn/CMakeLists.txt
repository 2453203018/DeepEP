# Copyright (c) 2026, MH-MoE AscendC FFN CV Fused Operator
# Supports both standalone build (AscendC kernel + host lib + CPU tests without Torch)
# and DeepEP root build (via -DDEEPEP_BUILD_MHMOE_FFN=ON).

cmake_minimum_required(VERSION 3.20)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(mhmoe_ffn LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    get_filename_component(DEEPEP_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
else()
    set(DEEPEP_ROOT "${PROJECT_SOURCE_DIR}")
endif()

if(NOT DEFINED ASCEND_HOME_PATH OR "${ASCEND_HOME_PATH}" STREQUAL "")
    if(DEFINED ENV{ASCEND_HOME_PATH} AND NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
        set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
    elseif(DEFINED ENV{ASCEND_TOOLKIT_HOME} AND NOT "$ENV{ASCEND_TOOLKIT_HOME}" STREQUAL "")
        set(ASCEND_HOME_PATH "$ENV{ASCEND_TOOLKIT_HOME}")
    else()
        set(ASCEND_HOME_PATH "/usr/local/Ascend/cann")
    endif()
endif()

if(NOT DEFINED CATLASS_ROOT OR "${CATLASS_ROOT}" STREQUAL "")
    set(CATLASS_ROOT "${DEEPEP_ROOT}/third-party/catlass")
endif()

option(MHMOE_FFN_BUILD_DEVICE "Compile Ascend950 AscendC kernel library via bisheng" ON)
option(MHMOE_FFN_BUILD_TESTS "Build CPU golden reference and tiling unit tests" ON)
option(MHMOE_FFN_BUILD_TORCH "Build PyTorch/torch_npu pybind11 extension" OFF)

# ---------------------------------------------------------------------------
# 1. AscendC Device Kernel Library (libmhmoe_ffn_kernel.so)
# ---------------------------------------------------------------------------
if(MHMOE_FFN_BUILD_DEVICE)
    find_program(BISHENG bisheng
        PATHS "${ASCEND_HOME_PATH}/tools/bisheng_compiler/bin" "${ASCEND_HOME_PATH}/bin"
        REQUIRED)

    set(mhmoe_include_dirs
        "${DEEPEP_ROOT}"
        "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
        "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels"
        "${CATLASS_ROOT}/include"
        "${CATLASS_ROOT}/examples/common"
        "${ASCEND_HOME_PATH}/include"
        "${ASCEND_HOME_PATH}/pkg_inc"
        "${ASCEND_HOME_PATH}/include/ascendc"
        "${ASCEND_HOME_PATH}/include/experiment/runtime"
        "${ASCEND_HOME_PATH}/pkg_inc/runtime"
        "${ASCEND_HOME_PATH}/aarch64-linux/include"
        "${ASCEND_HOME_PATH}/aarch64-linux/pkg_inc"
        "${ASCEND_HOME_PATH}/aarch64-linux/asc/include"
        "${ASCEND_HOME_PATH}/compiler/tikcpp"
        "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw"
        "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/interface"
        "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/impl")

    set(mhmoe_device_flags
        -O2 -std=c++17 -fPIC -xasc --npu-arch=dav-3510
        --cce-auto-infer-kernel-type=false --cce-auto-sync=off
        -DL2_CACHE_HINT -DCATLASS_ARCH=3510 -DNOT_DYNAMIC_COMPILE
        -DHIGH_PERFORMANCE=1)

    find_file(mhmoe_api_header ascendc_api_version.h
        PATHS "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/lib"
              "${ASCEND_HOME_PATH}/aarch64-linux/tikcpp/tikcfw/lib"
        NO_DEFAULT_PATH)
    if(mhmoe_api_header)
        file(STRINGS "${mhmoe_api_header}" mhmoe_api_version REGEX "^#define ASCENDC_API_VERSION [0-9]+")
        string(REGEX REPLACE ".*ASCENDC_API_VERSION ([0-9]+).*" "\\1" mhmoe_api_version "${mhmoe_api_version}")
        list(APPEND mhmoe_device_flags "-DASCENDC_API_VERSION=${mhmoe_api_version}")
    endif()

    foreach(inc IN LISTS mhmoe_include_dirs)
        if(EXISTS "${inc}")
            list(APPEND mhmoe_device_flags "-I${inc}")
        endif()
    endforeach()

    file(GLOB_RECURSE mhmoe_device_headers CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/csrc/*.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/*.hpp")
    set(mhmoe_entry_source "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mhmoe_ffn_kernel.cpp")
    set(mhmoe_kernel_obj "${CMAKE_CURRENT_BINARY_DIR}/mhmoe_ffn_kernel.o")
    set(mhmoe_kernel_lib "${CMAKE_CURRENT_BINARY_DIR}/libmhmoe_ffn_kernel.so")

    add_custom_command(OUTPUT "${mhmoe_kernel_obj}"
        COMMAND "${BISHENG}" ${mhmoe_device_flags} -c "${mhmoe_entry_source}" -o "${mhmoe_kernel_obj}"
        DEPENDS "${mhmoe_entry_source}" ${mhmoe_device_headers}
        COMMENT "Compiling Ascend950 MH-MoE FFN CV kernel with bisheng"
        VERBATIM)

    add_custom_command(OUTPUT "${mhmoe_kernel_lib}"
        COMMAND "${BISHENG}" -shared --cce-fatobj-link "${mhmoe_kernel_obj}"
            "-L${ASCEND_HOME_PATH}/lib64"
            -Wl,--no-as-needed -lruntime -lascendcl -lplatform -ldl
            -Wl,--as-needed -lstdc++ -lm "-Wl,-rpath,$ORIGIN"
            -Wl,-soname,libmhmoe_ffn_kernel.so -o "${mhmoe_kernel_lib}"
        DEPENDS "${mhmoe_kernel_obj}"
        COMMENT "Linking Ascend950 libmhmoe_ffn_kernel.so"
        VERBATIM)

    add_custom_target(mhmoe_ffn_device ALL DEPENDS "${mhmoe_kernel_lib}")
    add_library(mhmoe_ffn_kernel SHARED IMPORTED)
    set_target_properties(mhmoe_ffn_kernel PROPERTIES IMPORTED_LOCATION "${mhmoe_kernel_lib}")

    add_library(mhmoe_ffn_host STATIC csrc/mhmoe_ffn_host.cpp)
    target_include_directories(mhmoe_ffn_host PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/csrc")
    target_compile_options(mhmoe_ffn_host PRIVATE -O2 -Wall -Wextra)
    add_dependencies(mhmoe_ffn_host mhmoe_ffn_device)
    target_link_libraries(mhmoe_ffn_host PUBLIC mhmoe_ffn_kernel)
endif()

# ---------------------------------------------------------------------------
# 2. CPU Golden Reference & Tiling Unit Tests
# ---------------------------------------------------------------------------
if(MHMOE_FFN_BUILD_TESTS)
    add_executable(mhmoe_ffn_cpu_tests tests/test_mhmoe_ffn_cpu.cpp)
    target_include_directories(mhmoe_ffn_cpu_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/csrc")
    target_compile_options(mhmoe_ffn_cpu_tests PRIVATE -O2 -Wall -Wextra -Werror)

    if(MHMOE_FFN_BUILD_DEVICE)
        add_executable(bench_mhmoe_ffn_npu tests/bench_mhmoe_ffn_npu.cpp)
        target_include_directories(bench_mhmoe_ffn_npu PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
            "${ASCEND_HOME_PATH}/include"
            "${ASCEND_HOME_PATH}/include/experiment/runtime")
        target_link_directories(bench_mhmoe_ffn_npu PRIVATE "${ASCEND_HOME_PATH}/lib64")
        target_link_libraries(bench_mhmoe_ffn_npu PRIVATE mhmoe_ffn_host ascendcl runtime)
        target_compile_options(bench_mhmoe_ffn_npu PRIVATE -O2 -Wall -Wextra)
        set_target_properties(bench_mhmoe_ffn_npu PROPERTIES
            BUILD_RPATH "${CMAKE_CURRENT_BINARY_DIR};${ASCEND_HOME_PATH}/lib64")
    endif()
endif()

# ---------------------------------------------------------------------------
# 3. Optional PyTorch / torch_npu Extension
# ---------------------------------------------------------------------------
if(MHMOE_FFN_BUILD_TORCH)
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)
    execute_process(COMMAND "${Python_EXECUTABLE}" -c
        "import torch,torch_npu; from pathlib import Path; print(torch.utils.cmake_prefix_path); print(Path(torch_npu.__file__).parent)"
        OUTPUT_VARIABLE mhmoe_fw_paths OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    string(REPLACE "\n" ";" mhmoe_fw_paths "${mhmoe_fw_paths}")
    list(GET mhmoe_fw_paths 0 mhmoe_torch_cmake)
    list(GET mhmoe_fw_paths 1 mhmoe_torch_npu_root)
    list(APPEND CMAKE_PREFIX_PATH "${mhmoe_torch_cmake}")
    find_package(Torch REQUIRED)
    find_library(MHMOE_TORCH_NPU_LIB torch_npu PATHS "${mhmoe_torch_npu_root}/lib" NO_DEFAULT_PATH REQUIRED)
    find_library(MHMOE_TORCH_PYTHON_LIB torch_python PATHS "${TORCH_INSTALL_PREFIX}/lib" NO_DEFAULT_PATH REQUIRED)

    pybind11_add_module(mhmoe_ffn_ext csrc/bindings.cpp csrc/mhmoe_ffn_host.cpp)
    set_target_properties(mhmoe_ffn_ext PROPERTIES OUTPUT_NAME _C
        INSTALL_RPATH "$ORIGIN" INSTALL_RPATH_USE_LINK_PATH FALSE)
    target_include_directories(mhmoe_ffn_ext PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
        ${TORCH_INCLUDE_DIRS} "${mhmoe_torch_npu_root}/include" "${mhmoe_torch_npu_root}/..")
    target_link_libraries(mhmoe_ffn_ext PRIVATE ${TORCH_LIBRARIES} "${MHMOE_TORCH_PYTHON_LIB}"
        "${MHMOE_TORCH_NPU_LIB}" mhmoe_ffn_kernel)
    add_dependencies(mhmoe_ffn_ext mhmoe_ffn_device)

    install(TARGETS mhmoe_ffn_ext LIBRARY DESTINATION ../deep_ep_experimental/mhmoe_ffn)
    install(FILES "${mhmoe_kernel_lib}" DESTINATION ../deep_ep_experimental/mhmoe_ffn)
endif()
