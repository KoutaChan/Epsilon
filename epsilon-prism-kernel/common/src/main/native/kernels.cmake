# カーネルの共有ライブラリの組み方。HIP と CUDA の CMakeLists.txt が、GPU の言語を有効にしてから読み込む。

option(PRISM_CHECKED "Also build the library that checks GPU accesses instrumented with Bounds" OFF)

find_package(JNI REQUIRED COMPONENTS JVM)

set(PRISM_COMMON "${CMAKE_CURRENT_LIST_DIR}")

# V4 の推論と学習のソースは、四麻と三麻で 1 回ずつコンパイルする。
file(GLOB PRISM_RULE_SOURCES CONFIGURE_DEPENDS
  "${PRISM_COMMON}/inference/transition/*.cu"
  "${PRISM_COMMON}/training/*.cu")
file(GLOB PRISM_SOURCES CONFIGURE_DEPENDS
  "${PRISM_COMMON}/bindings/*.cu"
  "${PRISM_COMMON}/inference/*.cu"
  "${PRISM_COMMON}/inference/composed/*.cu"
  "${PRISM_COMMON}/training/*.cc")

# 学習は、読み込み済みの libtorch から関数を引くので Linux だけで動く。
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  list(FILTER PRISM_RULE_SOURCES EXCLUDE REGEX "/training/")
  list(FILTER PRISM_SOURCES EXCLUDE REGEX "/training/|/training_jni")
endif()

# 共有ライブラリ name を組んで、jar の中の場所に置く。
#
# language は GPU の言語、checked は配列の添字を検査するか、残りは、その GPU だけのソース。コンパイルの設定は、呼び出し側が関数
# prism_configure(<target>) で足す。
function(prism_library name language checked)
  set(targets ${name})
  set(objects)
  foreach(rule four three)
    add_library(${name}_${rule} OBJECT ${PRISM_RULE_SOURCES})
    target_compile_definitions(${name}_${rule} PRIVATE PRISM_RULE=${rule})
    list(APPEND targets ${name}_${rule})
    list(APPEND objects $<TARGET_OBJECTS:${name}_${rule}>)
  endforeach()
  add_library(${name} SHARED ${PRISM_SOURCES} ${ARGN} ${objects})
  set_source_files_properties(${PRISM_RULE_SOURCES} ${PRISM_SOURCES} ${ARGN} PROPERTIES LANGUAGE ${language})
  foreach(target IN LISTS targets)
    set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(${target} PRIVATE PRISM_CHECKED=$<BOOL:${checked}>)
    target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${PRISM_COMMON}" ${JNI_INCLUDE_DIRS})
    prism_configure(${target})
  endforeach()
  target_link_libraries(${name} PRIVATE ${CMAKE_DL_LIBS})
  if(WIN32)
    set(directory native/windows-x86_64)
  else()
    set(directory native/linux-x86_64)
  endif()
  install(TARGETS ${name}
    LIBRARY DESTINATION ${directory}
    RUNTIME DESTINATION ${directory}
    ARCHIVE EXCLUDE_FROM_ALL DESTINATION lib)
endfunction()
