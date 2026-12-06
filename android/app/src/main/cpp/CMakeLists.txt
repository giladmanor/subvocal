cmake_minimum_required(VERSION 3.22)
project(subvocal_jni C CXX)

set(CMAKE_CXX_STANDARD 17)
set(WHISPER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/whisper.cpp)
if (NOT EXISTS ${WHISPER_DIR}/CMakeLists.txt)
    message(FATAL_ERROR "whisper.cpp is not in ${WHISPER_DIR}. Run android/tools/fetch_whisper_cpp.sh.")
endif()

# whisper.cpp is very slow without optimization. The debug build of Gradle uses -O0,
# thus we add -O3 for all build types. The last -O flag on the command line wins.
add_compile_options(-O3)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(WHISPER_ALL_WARNINGS OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
# OpenMP needs libomp.so in the APK. The thread pool of ggml is sufficient.
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
# ARMv8.2-A with dot product and fp16 (most phones from 2018 and later).
# An older CPU stops the app with SIGILL.
set(GGML_CPU_ARM_ARCH "armv8.2-a+dotprod+fp16" CACHE STRING "" FORCE)

add_subdirectory(${WHISPER_DIR} whisper.cpp)

add_library(subvocal_jni SHARED whisper_jni.cpp correct.cpp)
target_link_libraries(subvocal_jni PRIVATE whisper log android)

# --- llama.cpp for the on-device LLM correction (libsubvocal_llm.so) ---
#
# whisper.cpp and llama.cpp each contain ggml, at different versions. Both make the CMake
# targets "ggml", "ggml-base", and "ggml-cpu", thus one CMake project cannot add both.
# ExternalProject builds llama.cpp in its own CMake build, as static libraries.
# libsubvocal_llm.so links them, and --exclude-libs,ALL makes all their symbols local.
# The version script exports only the JNI functions. Thus libsubvocal_llm.so has its own
# hidden copy of ggml, and it cannot clash with the ggml in libsubvocal_jni.so.
include(ExternalProject)
set(LLAMA_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/llama.cpp)
if (NOT EXISTS ${LLAMA_DIR}/CMakeLists.txt)
    message(FATAL_ERROR "llama.cpp is not in ${LLAMA_DIR}. Run android/tools/fetch_llama_cpp.sh.")
endif()
set(LLAMA_BIN ${CMAKE_CURRENT_BINARY_DIR}/llama.cpp)
set(LLAMA_LIBS
    ${LLAMA_BIN}/src/libllama.a
    ${LLAMA_BIN}/ggml/src/libggml.a
    ${LLAMA_BIN}/ggml/src/libggml-cpu.a
    ${LLAMA_BIN}/ggml/src/libggml-base.a)
ExternalProject_Add(llama_build
    SOURCE_DIR ${LLAMA_DIR}
    BINARY_DIR ${LLAMA_BIN}
    CMAKE_ARGS
        -DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}
        -DANDROID_ABI=${ANDROID_ABI}
        -DANDROID_PLATFORM=${ANDROID_PLATFORM}
        -DANDROID_STL=${ANDROID_STL}
        -DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}
        # Always optimize. The debug build of Gradle uses -O0, and then the LLM is very slow.
        -DCMAKE_BUILD_TYPE=Release
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON
        -DCMAKE_C_FLAGS=-fvisibility=hidden
        -DCMAKE_CXX_FLAGS=-fvisibility=hidden
        -DBUILD_SHARED_LIBS=OFF
        -DLLAMA_BUILD_COMMON=OFF
        -DLLAMA_BUILD_TESTS=OFF
        -DLLAMA_BUILD_TOOLS=OFF
        -DLLAMA_BUILD_EXAMPLES=OFF
        -DLLAMA_BUILD_SERVER=OFF
        -DLLAMA_BUILD_APP=OFF
        -DLLAMA_OPENSSL=OFF
        -DLLAMA_ALL_WARNINGS=OFF
        -DGGML_NATIVE=OFF
        -DGGML_OPENMP=OFF
        -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16
    BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target llama
    INSTALL_COMMAND ""
    BUILD_BYPRODUCTS ${LLAMA_LIBS}
)

add_library(subvocal_llm SHARED llm_jni.cpp)
add_dependencies(subvocal_llm llama_build)
target_include_directories(subvocal_llm PRIVATE ${LLAMA_DIR}/include ${LLAMA_DIR}/ggml/include)
target_link_libraries(subvocal_llm PRIVATE ${LLAMA_LIBS} log android m dl)
target_link_options(subvocal_llm PRIVATE
    -Wl,--exclude-libs,ALL
    -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/llm_exports.map)
