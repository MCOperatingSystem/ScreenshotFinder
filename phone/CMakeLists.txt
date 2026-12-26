# libpicture.so for phones
cmake_minimum_required(VERSION 3.18)
project(picture C)
set(CMAKE_BUILD_TYPE Release)
add_library(picture SHARED picture.c)
target_compile_options(picture PRIVATE -O3 -Wall)
target_link_options(picture PRIVATE -Wl,-z,max-page-size=16384)
target_link_libraries(picture m)
