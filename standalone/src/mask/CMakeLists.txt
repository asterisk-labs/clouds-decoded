add_library(cd_mask STATIC cloud_mask.cu)
target_link_libraries(cd_mask PUBLIC cd_common)
target_include_directories(cd_mask PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

add_executable(test_mask ${PROJECT_SOURCE_DIR}/tests/test_mask.cpp)
target_link_libraries(test_mask PRIVATE cd_mask cd_testing)
target_include_directories(test_mask PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
