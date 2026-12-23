# Builds periscope-graph (periscope_graph.cpp) with llama.cpp in it. build.py runs this; it passes LLAMA_CPP, the folder
# of llama.cpp's source at the commit it is pinned to.
cmake_minimum_required(VERSION 3.18)
project(periscope_graph C CXX)
if (NOT EXISTS "${LLAMA_CPP}/include/llama.h")
    message(FATAL_ERROR "Run engine/native/build.py, or pass -DLLAMA_CPP=<llama.cpp's source folder>")
endif()
option(PERISCOPE_TINY_MODELS "Also build the program that writes llama.cpp's tiny test models, and llama-quantize" OFF)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/bin>")     # the same place with every generator
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")     # no Visual C++ runtime to install

# One small program that runs on every computer of its kind: nothing is computed in it but in the tests, so no GPU, no
# OpenMP and no processor extensions. llama.cpp needs its CPU backend to start.
foreach (off
    BUILD_SHARED_LIBS GGML_NATIVE GGML_OPENMP GGML_METAL GGML_BLAS GGML_ACCELERATE GGML_LLAMAFILE GGML_CPU_REPACK
    GGML_CPU_KLEIDIAI GGML_BACKEND_DL GGML_CCACHE GGML_SSE42 GGML_AVX GGML_AVX2 GGML_BMI2 GGML_FMA GGML_F16C
    GGML_BUILD_TESTS GGML_BUILD_EXAMPLES LLAMA_BUILD_TESTS LLAMA_BUILD_TOOLS LLAMA_BUILD_EXAMPLES LLAMA_BUILD_SERVER
    LLAMA_BUILD_APP LLAMA_OPENSSL LLAMA_ALL_WARNINGS)
    set(${off} OFF CACHE BOOL "" FORCE)
endforeach()
set(LLAMA_BUILD_COMMON ${PERISCOPE_TINY_MODELS} CACHE BOOL "" FORCE)
if (NOT MSVC)
    # Unused functions and the names for a debugger are left out of the program, and so are the folders it was built in
    # (llama.cpp's checks name their source file, which would put the builder's home folder into every download).
    add_compile_options(-ffunction-sections -fdata-sections "-ffile-prefix-map=${LLAMA_CPP}/=" "-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=")
    if (APPLE)
        add_link_options(-Wl,-dead_strip -Wl,-S -Wl,-x)
    else()
        add_link_options(-Wl,--gc-sections -Wl,-s)
    endif()
endif()
add_subdirectory("${LLAMA_CPP}" llama EXCLUDE_FROM_ALL)

find_package(Threads REQUIRED)
add_executable(periscope-graph periscope_graph.cpp)
target_include_directories(periscope-graph PRIVATE "${LLAMA_CPP}/src" "${LLAMA_CPP}/ggml/src")
target_link_libraries(periscope-graph PRIVATE llama ggml Threads::Threads)
target_compile_definitions(periscope-graph PRIVATE "LLAMA_CPP_TAG=\"${LLAMA_CPP_TAG}\"" "LLAMA_CPP_COMMIT=\"${LLAMA_CPP_COMMIT}\"")
if (UNIX AND NOT APPLE)
    target_link_options(periscope-graph PRIVATE -static-libgcc -static-libstdc++)
elseif (MSVC)
    target_link_options(periscope-graph PRIVATE /STACK:8388608)     # as elsewhere: llama.cpp walks its graphs recursively
endif()

if (PERISCOPE_TINY_MODELS)
    add_executable(tiny-models "${LLAMA_CPP}/tests/test-llama-archs.cpp")
    target_link_libraries(tiny-models PRIVATE llama-common)
    add_executable(llama-quantize "${LLAMA_CPP}/tools/quantize/main.cpp" "${LLAMA_CPP}/tools/quantize/quantize.cpp")
    target_include_directories(llama-quantize PRIVATE "${LLAMA_CPP}/tools/quantize")
    target_link_libraries(llama-quantize PRIVATE llama-common llama Threads::Threads)
endif()
