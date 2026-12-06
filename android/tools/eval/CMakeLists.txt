# A laptop tool that transcribes clips with whisper.cpp and the parameters of the Android app.
# subvocal/eval_ggml.py builds and runs it.
cmake_minimum_required(VERSION 3.14)
project(subvocal_eval C CXX)
set(CMAKE_CXX_STANDARD 17)
set(WHISPER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/whisper.cpp)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_SERVER OFF CACHE BOOL "" FORCE)
add_subdirectory(${WHISPER_DIR} whisper.cpp)
add_executable(eval_ggml eval_ggml.cpp)
target_link_libraries(eval_ggml PRIVATE whisper)

# The correction of version 2 on pairs of clips. It uses the C++ code of the app.
set(APP_CPP ${CMAKE_CURRENT_SOURCE_DIR}/../../app/src/main/cpp)
add_executable(eval_correct eval_correct.cpp ${APP_CPP}/correct.cpp)
target_include_directories(eval_correct PRIVATE ${APP_CPP})
target_link_libraries(eval_correct PRIVATE whisper)
