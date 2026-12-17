add_library(cd_io STATIC
  jp2_gpu.cpp)
target_link_libraries(cd_io PUBLIC cd_common PRIVATE cd_nvimgcodec ${CMAKE_DL_LIBS})
