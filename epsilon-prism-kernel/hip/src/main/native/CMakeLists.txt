cmake_minimum_required(VERSION 3.28)

set(CMAKE_HIP_ARCHITECTURES gfx1100 CACHE STRING "The GPU architectures to build the kernels for")
foreach(arch IN LISTS CMAKE_HIP_ARCHITECTURES)
  if(arch MATCHES "^gfx(90a|942)(:|$)")
    message(FATAL_ERROR "PRISM requires wave32 WMMA. ${arch} only supports wave64. Select an RDNA 3 or RDNA 4 GPU.")
  endif()
endforeach()
project(prism_hip LANGUAGES CXX HIP)

set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)
# HIP のランタイムは、DJL が読み込んだ物を使う。ライブラリに ROCm の場所を書くと、別の物を読み込んでしまう。
set(CMAKE_SKIP_RPATH ON)

list(JOIN CMAKE_HIP_ARCHITECTURES " " PRISM_HIP_ARCHITECTURES)

function(prism_configure target)
  target_compile_definitions(${target} PRIVATE "PRISM_HIP_ARCHITECTURES=\"${PRISM_HIP_ARCHITECTURES}\"")
  # 積和は、ソースが fusedMultiplyAdd と書いた所だけにする。
  target_compile_options(${target} PRIVATE
    -ffp-contract=off -fvisibility=hidden -fvisibility-inlines-hidden -Wall -Wextra)
endfunction()

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../../common/src/main/native/kernels.cmake")

prism_library(prism_hip HIP OFF backend/runtime.cc)
target_link_options(prism_hip PRIVATE -fno-rtlib-add-rpath)
if(PRISM_CHECKED)
  prism_library(prism_hip_checked HIP ON backend/runtime.cc)
  target_link_options(prism_hip_checked PRIVATE -fno-rtlib-add-rpath)
endif()
