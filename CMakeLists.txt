cmake_minimum_required(VERSION 3.18)
project(minirt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)   # 측정용이므로 기본값을 Release(-O3)로
endif()

# Jetson은 nvcc가 PATH에 없는 경우가 많아 기본 위치를 힌트로 준다.
if(NOT DEFINED CUDAToolkit_ROOT)
  set(CUDAToolkit_ROOT /usr/local/cuda)
endif()
find_package(CUDAToolkit REQUIRED)   # CUDA::cudart 타깃 제공

# TensorRT는 CMake 패키지를 제공하지 않아 직접 찾는다 (JetPack 기본 경로).
find_path(TRT_INCLUDE_DIR NvInfer.h PATHS /usr/include/aarch64-linux-gnu /usr/include)
find_library(TRT_NVINFER nvinfer PATHS /usr/lib/aarch64-linux-gnu)
if(NOT TRT_INCLUDE_DIR OR NOT TRT_NVINFER)
  message(FATAL_ERROR "TensorRT not found")
endif()

# 런타임 코어: 실행에 필요한 것만 링크 (ONNX 파서 제외 → 4주차 용량 비교 근거)
add_library(minirt_core src/runner.cpp)
target_include_directories(minirt_core PUBLIC include ${TRT_INCLUDE_DIR})
target_link_libraries(minirt_core PUBLIC ${TRT_NVINFER} CUDA::cudart)
target_compile_options(minirt_core PRIVATE -Wall -Wextra)

# 1회 추론 + 정확도 검증
add_executable(run_once tools/run_once.cpp)
target_link_libraries(run_once PRIVATE minirt_core)

# 엔진 빌드 전용: ONNX 파서는 이 실행파일에만 링크
find_library(TRT_ONNXPARSER nvonnxparser PATHS /usr/lib/aarch64-linux-gnu)
add_executable(build_engine tools/build_engine.cpp)
target_link_libraries(build_engine PRIVATE minirt_core ${TRT_ONNXPARSER})

# 지연/처리량 측정 -> CSV
add_executable(bench tools/bench.cpp)
target_link_libraries(bench PRIVATE minirt_core)
