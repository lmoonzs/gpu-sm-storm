cmake_minimum_required(VERSION 3.20)
cmake_policy(SET CMP0091 NEW)

option(GPU_SM_STORM_FATBIN "Build fatbin targeting multiple CUDA architectures" OFF)
option(GPU_SM_STORM_STATIC_CUDART "Link CUDA Runtime statically so hosts only need the NVIDIA driver" ON)
option(GPU_SM_STORM_PTXAS_VERBOSE "Print ptxas register, SMEM, and spill diagnostics" OFF)

# Capture whether the user explicitly provided CMAKE_CUDA_ARCHITECTURES before project() initializes it.
set(_user_cuda_archs "")
if(DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
    set(_user_cuda_archs "${CMAKE_CUDA_ARCHITECTURES}")
endif()

project(gpu-sm-storm VERSION 0.1.2 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(MSVC AND GPU_SM_STORM_STATIC_CUDART)
    # Statically link MSVC runtime (/MT) alongside cudart_static.lib so Windows users
    # do not need Visual C++ Redistributable or CUDA Toolkit installed.
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

if(_user_cuda_archs)
    set(_target_cuda_archs "${_user_cuda_archs}")
elseif(GPU_SM_STORM_FATBIN)
    set(_target_cuda_archs 75 80 86 89)
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.0")
        list(APPEND _target_cuda_archs 90)
    endif()
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
        list(APPEND _target_cuda_archs 120)
    endif()
else()
    set(_target_cuda_archs native)
endif()

add_executable(gpu-sm-storm
    src/main.cu
)

target_include_directories(gpu-sm-storm PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_options(gpu-sm-storm PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${GPU_SM_STORM_PTXAS_VERBOSE}>>:-Xptxas=-v>
)

if(GPU_SM_STORM_STATIC_CUDART)
    set(_cuda_rt Static)
else()
    set(_cuda_rt Shared)
endif()

set_target_properties(gpu-sm-storm PROPERTIES
    CUDA_ARCHITECTURES "${_target_cuda_archs}"
    CUDA_RUNTIME_LIBRARY "${_cuda_rt}"
    CUDA_SEPARABLE_COMPILATION OFF
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

install(TARGETS gpu-sm-storm RUNTIME DESTINATION bin)
install(PROGRAMS tools/gpu_sm_storm_report.py DESTINATION bin RENAME gpu-sm-storm-report)
