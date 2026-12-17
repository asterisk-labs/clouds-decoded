add_library(cd_albedo STATIC
  albedo.cu
  datadriven.cu
  numpy_random.cpp)
target_include_directories(cd_albedo PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(cd_albedo PUBLIC cd_common PRIVATE cd_io)

add_executable(test_albedo ${PROJECT_SOURCE_DIR}/tests/test_albedo.cpp)
target_link_libraries(test_albedo PRIVATE cd_albedo cd_testing)
