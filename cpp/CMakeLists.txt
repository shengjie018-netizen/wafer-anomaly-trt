cmake_minimum_required(VERSION 3.16)
project(wafer_anomaly_trt VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(TENSORRT_INC "" CACHE PATH "Path to TensorRT include directory (containing NvInfer.h)")
set(TENSORRT_LIB "" CACHE PATH "Path to TensorRT lib directory (containing libnvinfer.so)")
set(CUDA_INC "" CACHE PATH "Path to CUDA include directory (containing cuda_runtime_api.h)")
set(CUDA_LIB "" CACHE PATH "Path to CUDA lib directory (containing libcudart.so)")

find_package(Threads REQUIRED)

add_library(trt_anomaly STATIC
    src/trt_engine.cpp
    src/tiling_pipeline.cpp
)

target_include_directories(trt_anomaly PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${TENSORRT_INC}
    ${CUDA_INC}
)

target_link_directories(trt_anomaly PUBLIC
    ${TENSORRT_LIB}
    ${CUDA_LIB}
)

if(MSVC)
    target_compile_options(trt_anomaly PUBLIC /W4 /O2)
else()
    target_compile_options(trt_anomaly PUBLIC -Wall -Wextra -O3)
endif()

target_link_libraries(trt_anomaly PUBLIC
    nvinfer
    nvonnxparser
    cudart
    Threads::Threads
)

add_executable(trt_anomaly_demo src/main_trt_demo.cpp)
target_link_libraries(trt_anomaly_demo PRIVATE trt_anomaly)
