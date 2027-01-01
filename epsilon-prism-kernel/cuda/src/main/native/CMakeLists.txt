cmake_minimum_required(VERSION 3.28)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  message(FATAL_ERROR "Set CMAKE_CUDA_ARCHITECTURES to the GPU architectures to build the kernels for")
endif()
project(prism_cuda LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

function(prism_configure target)
  # 積和は、ソースが fusedMultiplyAdd と書いた所だけにする。
  target_compile_options(${target} PRIVATE --expt-relaxed-constexpr --fmad=false)
  if(MSVC)
    target_compile_options(${target} PRIVATE -Xcompiler=/utf-8)
    target_compile_definitions(${target} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  else()
    target_compile_options(${target} PRIVATE -Xcompiler=-Wall,-fvisibility=hidden)
  endif()
endfunction()

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../../common/src/main/native/kernels.cmake")

prism_library(prism_cuda CUDA OFF backend/runtime.cu)
if(PRISM_CHECKED)
  prism_library(prism_cuda_checked CUDA ON backend/runtime.cu)
endif()
