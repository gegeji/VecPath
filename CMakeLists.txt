cmake_minimum_required(VERSION 3.14)
project(vecpath CXX)

# C++17 without GNU extensions (-std=c++17).
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release RelWithDebInfo MinSizeRel)

# Release = -O3 -DNDEBUG (CMake default). Together with -march=native and -fopenmp (OpenMP below)
# this is the flag set of the paper runs: -O3 -march=native -DNDEBUG -fopenmp -std=c++17.
# -ffp-contract=fast is GCC's default for C++ and is stated explicitly because results depend on
# it: the compiler fuses a*b+c into FMA instructions, both in hnswlib's distance kernels and in
# the search loops. Bit-identical results across builds need the same setting.
add_compile_options(-march=native -ffp-contract=fast -Wall -Wextra)

# AppleClang has no OpenMP runtime of its own: use Homebrew's libomp unless OpenMP_ROOT is given.
if(APPLE AND NOT DEFINED OpenMP_ROOT AND NOT DEFINED ENV{OpenMP_ROOT})
    foreach(prefix /opt/homebrew/opt/libomp /usr/local/opt/libomp)
        if(EXISTS ${prefix}/include/omp.h)
            set(OpenMP_ROOT ${prefix})
            break()
        endif()
    endforeach()
endif()
find_package(OpenMP REQUIRED)
find_package(Boost REQUIRED COMPONENTS program_options)
include(CTest)

# include/vecpath: VecPath and baselines. include/hnswlib: vendored hnswlib (see include/hnswlib/VENDORED.md).
include_directories(include)

# RoutingKit (github.com/RoutingKit/RoutingKit), optional: the contraction hierarchy of the CH
# baselines in the paper. RoutingKit has no CMake build; its CH sources are compiled here with the
# flags above. Give a checkout with -DROUTINGKIT_DIR=<path>, put one at third_party/RoutingKit, or
# let CMake download the tested commit with -DVECPATH_FETCH_ROUTINGKIT=ON. Without RoutingKit the
# drivers use the built-in CH (include/vecpath/ch.h) and reject --rkch; rk_ch_build is not built.
set(ROUTINGKIT_DIR "" CACHE PATH "RoutingKit source checkout (enables the RoutingKit CH)")
option(VECPATH_FETCH_ROUTINGKIT "Download RoutingKit if ROUTINGKIT_DIR is not set" OFF)
set(VECPATH_ROUTINGKIT_COMMIT c4a4e26f7844e56394864b11e443f3d6e296ae87)  # the commit the paper used
if(NOT ROUTINGKIT_DIR AND EXISTS ${CMAKE_SOURCE_DIR}/third_party/RoutingKit/src/contraction_hierarchy.cpp)
    set(ROUTINGKIT_DIR ${CMAKE_SOURCE_DIR}/third_party/RoutingKit CACHE PATH "" FORCE)
endif()
if(NOT ROUTINGKIT_DIR AND VECPATH_FETCH_ROUTINGKIT)
    include(FetchContent)
    FetchContent_Declare(routingkit
        GIT_REPOSITORY https://github.com/RoutingKit/RoutingKit.git
        GIT_TAG ${VECPATH_ROUTINGKIT_COMMIT})
    FetchContent_MakeAvailable(routingkit)  # sources only: RoutingKit has no CMakeLists.txt
    set(ROUTINGKIT_DIR ${routingkit_SOURCE_DIR})
endif()
if(ROUTINGKIT_DIR)
    if(NOT EXISTS ${ROUTINGKIT_DIR}/src/contraction_hierarchy.cpp)
        message(FATAL_ERROR "ROUTINGKIT_DIR=${ROUTINGKIT_DIR} is not a RoutingKit checkout")
    endif()
    add_library(routingkit_ch STATIC
        ${ROUTINGKIT_DIR}/src/contraction_hierarchy.cpp ${ROUTINGKIT_DIR}/src/bit_vector.cpp
        ${ROUTINGKIT_DIR}/src/bit_select.cpp ${ROUTINGKIT_DIR}/src/graph_util.cpp
        ${ROUTINGKIT_DIR}/src/id_mapper.cpp ${ROUTINGKIT_DIR}/src/timer.cpp
        ${ROUTINGKIT_DIR}/src/vector_io.cpp)
    target_include_directories(routingkit_ch SYSTEM PUBLIC ${ROUTINGKIT_DIR}/include)
    target_compile_definitions(routingkit_ch PUBLIC VECPATH_WITH_ROUTINGKIT)
    target_compile_options(routingkit_ch PRIVATE -w)
    message(STATUS "RoutingKit CH: ${ROUTINGKIT_DIR}")
else()
    message(STATUS "RoutingKit CH: not configured (built-in CH only; -DROUTINGKIT_DIR=<checkout> or "
                   "-DVECPATH_FETCH_ROUTINGKIT=ON for --rkch and rk_ch_build)")
endif()

find_package(ZLIB REQUIRED)

# Data preparation
add_executable(prepare_graph      src/prepare_graph.cpp)
add_executable(hnsw_build         src/hnsw_build.cpp)
add_executable(lm_build           src/lm_build.cpp)
add_executable(hub_build          src/hub_build.cpp)
add_executable(truth_k            src/truth_k.cpp)
# VecPath
add_executable(vecpath_search     src/vecpath_search.cpp)
# Literature baselines (include/vecpath/baselines/)
add_executable(netfirst_search    src/netfirst_search.cpp)
add_executable(ssrq_search        src/ssrq_search.cpp)
add_executable(vf_ch_search       src/vf_ch_search.cpp)
# Internal controls (include/vecpath/ablations/): VecPath-Sched + CH (+ ALT), VF + CH + ALT, w/o Shared
add_executable(vecpath_ch_search  src/vecpath_ch_search.cpp)
add_executable(per_cand_search    src/per_cand_search.cpp)
# Data-driven check of the candidate iterator against hnswlib's searchKnn
add_executable(iterator_vs_searchknn tests/iterator_vs_searchknn.cpp)

foreach(tgt IN ITEMS
        prepare_graph hnsw_build lm_build hub_build truth_k vecpath_search netfirst_search
        ssrq_search vf_ch_search vecpath_ch_search per_cand_search iterator_vs_searchknn)
    target_link_libraries(${tgt} Boost::program_options OpenMP::OpenMP_CXX)
endforeach()
target_link_libraries(prepare_graph ZLIB::ZLIB)
if(ROUTINGKIT_DIR)
    add_executable(rk_ch_build src/rk_ch_build.cpp)
    target_link_libraries(rk_ch_build routingkit_ch Boost::program_options OpenMP::OpenMP_CXX)
    target_link_libraries(vf_ch_search routingkit_ch)
    target_link_libraries(vecpath_ch_search routingkit_ch)
endif()

if(BUILD_TESTING)
    add_executable(unit_tests tests/unit_tests.cpp)
    target_link_libraries(unit_tests OpenMP::OpenMP_CXX)
    add_test(NAME unit_tests COMMAND unit_tests)
    add_executable(search_tests tests/search_tests.cpp)
    target_link_libraries(search_tests OpenMP::OpenMP_CXX)
    add_test(NAME search_tests COMMAND search_tests)
    add_executable(baseline_tests tests/baseline_tests.cpp)
    target_link_libraries(baseline_tests OpenMP::OpenMP_CXX)
    if(ROUTINGKIT_DIR)
        target_link_libraries(baseline_tests routingkit_ch)
    endif()
    add_test(NAME baseline_tests COMMAND baseline_tests)
endif()
