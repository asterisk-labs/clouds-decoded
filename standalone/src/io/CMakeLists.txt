add_library(cd_io STATIC
  xml.cpp
  jp2_gpu.cpp
  utm.cpp
  angle_grids.cpp
  footprint_angle.cu
  safe_reader.cpp
  geotiff.cpp)
target_link_libraries(cd_io PUBLIC cd_common PRIVATE cd_nvimgcodec ZLIB::ZLIB ${CMAKE_DL_LIBS})

add_executable(test_io ${PROJECT_SOURCE_DIR}/tests/test_io.cpp)
target_include_directories(test_io PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(test_io PRIVATE cd_io cd_testing)
