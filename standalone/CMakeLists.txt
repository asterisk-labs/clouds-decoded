cmake_minimum_required(VERSION 3.24)
# A100 and L4; set before project(), which otherwise picks nvcc's default.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 80 89)
endif()
project(clouds_decoded_rt LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})
add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>" "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>")

find_package(CUDAToolkit REQUIRED)
find_package(ZLIB REQUIRED)

set(CD_TRT_INCLUDE "" CACHE PATH "TensorRT headers (NvInferRuntime.h)")
set(CD_TRT_LIB_DIR "" CACHE PATH "Directory with libnvinfer.so.10")
set(CD_NVIMGCODEC_ROOT "" CACHE PATH "nvImageCodec root (include/, libnvimgcodec.so.0)")

add_library(cd_nvinfer SHARED IMPORTED)
set_target_properties(cd_nvinfer PROPERTIES
  IMPORTED_LOCATION "${CD_TRT_LIB_DIR}/libnvinfer.so.10"
  INTERFACE_INCLUDE_DIRECTORIES "${CD_TRT_INCLUDE}")

add_library(cd_nvimgcodec SHARED IMPORTED)
set_target_properties(cd_nvimgcodec PROPERTIES
  IMPORTED_LOCATION "${CD_NVIMGCODEC_ROOT}/libnvimgcodec.so.0"
  INTERFACE_INCLUDE_DIRECTORIES "${CD_NVIMGCODEC_ROOT}/include")

add_library(cd_common STATIC
  src/common/scene.cpp
  src/common/trt.cpp)
target_include_directories(cd_common PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(cd_common PUBLIC CUDA::cudart_static cd_nvinfer)

add_library(cd_testing STATIC
  src/common/npy.cpp
  src/common/golden.cpp)
target_link_libraries(cd_testing PUBLIC cd_common)

add_executable(test_common tests/test_common.cpp)
target_link_libraries(test_common PRIVATE cd_testing)

foreach(stage io mask height albedo props)
  add_subdirectory(src/${stage})
endforeach()

add_executable(clouds-decoded-rt src/main.cpp)
target_link_libraries(clouds-decoded-rt PRIVATE cd_io cd_mask cd_height cd_albedo cd_props cd_common)
