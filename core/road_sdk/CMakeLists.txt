cmake_minimum_required(VERSION 3.20)
project(road_sdk LANGUAGES CXX)

# Only the projected LibCarla source tree is on the include path. Unrelated
# RPC, rendering and UE sources are deliberately unavailable to this target.
set(src "${CMAKE_BINARY_DIR}/source")
file(GLOB_RECURSE road_files "${src}/carla/*.cpp")
set(third "${src}/third-party/odrSpiral/odrSpiral.cpp" "${src}/third-party/pugixml/pugixml.cpp")
if(NOT EXISTS "${src}/lane_change.inl" OR NOT EXISTS "${BOOST_ROOT}/boost/geometry.hpp")
  message(FATAL_ERROR "Prepare the pinned sources with tools/decision_road_sdk.py")
endif()
add_library(lite_road SHARED road.cpp ${road_files} ${third})
target_include_directories(lite_road PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${src}" "${src}/third-party" "${BOOST_ROOT}")
target_compile_features(lite_road PRIVATE cxx_std_17)
target_compile_definitions(lite_road PRIVATE NOMINMAX BOOST_ALL_NO_LIB LIBCARLA_LOG_LEVEL=100)
set_target_properties(lite_road PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES)
# Keep the memory-heavy Boost Rtree headers in a single precompiled header.
set_source_files_properties(${third} PROPERTIES SKIP_PRECOMPILE_HEADERS ON)
# Keep the generated PCH include in ASCII. Some CMake/MSBuild combinations
# put an absolute ANSI path into the generated header even with /utf-8.
target_precompile_headers(lite_road PRIVATE <precompiled.h>)
if(MSVC)
  target_compile_options(lite_road PRIVATE /MP1 /bigobj /utf-8 /fp:precise /EHsc /Zc:__cplusplus)
  target_link_options(lite_road PRIVATE /INCREMENTAL:NO /OPT:REF /OPT:ICF)
endif()
