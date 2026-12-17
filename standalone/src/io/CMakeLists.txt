add_library(cd_io STATIC
  xml.cpp
  jp2_gpu.cpp
  utm.cpp
  footprint_angle.cu
  safe_reader.cpp)
target_link_libraries(cd_io PUBLIC cd_common PRIVATE cd_nvimgcodec ${CMAKE_DL_LIBS})
