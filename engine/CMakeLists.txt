cmake_minimum_required(VERSION 3.16)
project(moviematch_engine CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(MSVC)
  add_compile_options(/W4 /permissive- /utf-8)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
else()
  add_compile_options(-Wall -Wextra)
endif()

# Core library: no OpenMP or MPI, shared by the serial and (Phase 3) parallel engines.
add_library(mmcore STATIC
  src/csr.cpp
  src/linalg.cpp
  src/io.cpp
  src/als.cpp
  src/recommend.cpp
  src/partition.cpp)
target_include_directories(mmcore PUBLIC include)

# Phase 2: serial prototype.
add_executable(mm_serial serial/mm_serial.cpp)
target_link_libraries(mm_serial PRIVATE mmcore)

# Unit tests.
add_executable(test_engine tests/test_engine.cpp)
target_link_libraries(test_engine PRIVATE mmcore)

enable_testing()
add_test(NAME engine_unit_tests COMMAND test_engine)

# Phase 3: parallel engine (OpenMP + MPI). On Windows this finds MS-MPI through
# the MSMPI_INC / MSMPI_LIB64 variables its SDK installer sets.
find_package(OpenMP)
find_package(MPI COMPONENTS CXX)
if(OpenMP_CXX_FOUND AND MPI_CXX_FOUND)
  add_executable(mm_engine
    parallel/mm_engine.cpp
    parallel/omp_als.cpp
    parallel/omp_recommend.cpp)
  target_include_directories(mm_engine PRIVATE parallel)
  target_link_libraries(mm_engine PRIVATE mmcore OpenMP::OpenMP_CXX MPI::MPI_CXX)
else()
  message(STATUS "OpenMP or MPI not found: skipping mm_engine")
endif()
