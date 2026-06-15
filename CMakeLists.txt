cmake_minimum_required(VERSION 3.18)
project(tensorrt_vision_server LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall -Wextra")

set(CUDA_TOOLKIT_ROOT_DIR "/usr/local/cuda-12.4")
set(CUDA_INCLUDE_DIRS "${CUDA_TOOLKIT_ROOT_DIR}/include")
set(CUDA_LIBRARIES_DIR "${CUDA_TOOLKIT_ROOT_DIR}/lib64")

set(TENSORRT_INCLUDE_DIR "/usr/include/x86_64-linux-gnu")
set(TENSORRT_LIB_DIR "/usr/lib/x86_64-linux-gnu")
set(CROW_INCLUDE_DIR "/usr/local/include")

find_package(Python3 COMPONENTS Interpreter REQUIRED)
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c
        "import site; from pathlib import Path; roots=[Path(p)/'tensorrt_libs' for p in site.getsitepackages()]; print(next(str(p) for p in roots if p.is_dir()), end='')"
    OUTPUT_VARIABLE TENSORRT_PIP_LIB_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)

if(TENSORRT_PIP_LIB_DIR)
    message(STATUS "Using pip TensorRT libraries: ${TENSORRT_PIP_LIB_DIR}")
    set(TENSORRT_LIB_DIR "${TENSORRT_PIP_LIB_DIR}")
else()
    message(WARNING "pip tensorrt_libs not found; falling back to system TensorRT at ${TENSORRT_LIB_DIR}")
endif()

find_package(CUDA REQUIRED)

include_directories(
    ${CMAKE_SOURCE_DIR}/server
    ${CUDA_INCLUDE_DIRS}
    ${TENSORRT_INCLUDE_DIR}
    ${CROW_INCLUDE_DIR}
)

link_directories(
    ${CUDA_LIBRARIES_DIR}
    ${TENSORRT_LIB_DIR}
)

add_executable(trt_server
    server/main.cpp
    server/trt_engine.cpp
    server/stb_image_impl.cpp
)

target_link_libraries(trt_server
    nvinfer
    cudart
    pthread
)

set_target_properties(trt_server PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/build
    OUTPUT_NAME trt_server
    BUILD_RPATH "${TENSORRT_LIB_DIR};${CUDA_LIBRARIES_DIR};/usr/lib/wsl/lib"
    INSTALL_RPATH "${TENSORRT_LIB_DIR};${CUDA_LIBRARIES_DIR};/usr/lib/wsl/lib"
)
