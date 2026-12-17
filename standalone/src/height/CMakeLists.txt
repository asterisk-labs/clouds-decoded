add_library(cd_height STATIC
  height.cpp
  height_kernels.cu)
target_include_directories(cd_height PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(cd_height PUBLIC cd_common)

add_executable(test_height ${PROJECT_SOURCE_DIR}/tests/test_height.cpp)
target_link_libraries(test_height PRIVATE cd_height cd_testing)
target_include_directories(test_height PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
