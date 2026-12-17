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

add_library(cd_common STATIC
  src/common/scene.cpp)
target_include_directories(cd_common PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(cd_common PUBLIC CUDA::cudart_static)

