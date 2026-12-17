add_library(cd_props STATIC refocus.cu refl2prop.cu)
target_include_directories(cd_props PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(cd_props PUBLIC cd_common)
# Refocus matches scipy's double-precision operation order.
target_compile_options(cd_props PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-fmad=false>)

add_executable(test_props ${PROJECT_SOURCE_DIR}/tests/test_props.cpp)
target_link_libraries(test_props PRIVATE cd_props cd_testing)
