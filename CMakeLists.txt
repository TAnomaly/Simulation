cmake_minimum_required(VERSION 3.25)
project(HayatAI LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -march=native -mtune=native -flto -ffast-math")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -funroll-loops -fomit-frame-pointer -DNDEBUG")

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -Wpedantic -mavx2 -mfma)
endif()

find_package(PkgConfig REQUIRED)
pkg_check_modules(RAYLIB REQUIRED raylib)

# Tetris DQN (2D)
add_executable(tetris_dqn
    main_dqn.cpp
    renderer.cpp
)

target_include_directories(tetris_dqn PRIVATE
    ${RAYLIB_INCLUDE_DIRS}
)

if(RAYLIB_CFLAGS_OTHER)
    target_compile_options(tetris_dqn PRIVATE ${RAYLIB_CFLAGS_OTHER})
endif()

target_link_libraries(tetris_dqn PRIVATE
    ${RAYLIB_LIBRARIES}
)

if(RAYLIB_LDFLAGS_OTHER)
    target_link_options(tetris_dqn PRIVATE ${RAYLIB_LDFLAGS_OTHER})
endif()

# Robot Walking DQN (3D)
add_executable(robot_ai
    main_robot.cpp
    robot_renderer.cpp
)

target_include_directories(robot_ai PRIVATE
    ${RAYLIB_INCLUDE_DIRS}
)

if(RAYLIB_CFLAGS_OTHER)
    target_compile_options(robot_ai PRIVATE ${RAYLIB_CFLAGS_OTHER})
endif()

target_link_libraries(robot_ai PRIVATE
    ${RAYLIB_LIBRARIES}
)

if(RAYLIB_LDFLAGS_OTHER)
    target_link_options(robot_ai PRIVATE ${RAYLIB_LDFLAGS_OTHER})
endif()

# Humanoid Walking AI (Unity-Style Editor)
add_executable(humanoid_ai
    main_humanoid.cpp
    editor_renderer.cpp
    raygui.cpp
)

target_include_directories(humanoid_ai PRIVATE
    ${RAYLIB_INCLUDE_DIRS}
)

if(RAYLIB_CFLAGS_OTHER)
    target_compile_options(humanoid_ai PRIVATE ${RAYLIB_CFLAGS_OTHER})
endif()

target_link_libraries(humanoid_ai PRIVATE
    ${RAYLIB_LIBRARIES}
)

if(RAYLIB_LDFLAGS_OTHER)
    target_link_options(humanoid_ai PRIVATE ${RAYLIB_LDFLAGS_OTHER})
endif()

# Python Bindings (PyBind11 for C++ DQN)
find_package(Python3 COMPONENTS Interpreter Development)
if(Python3_FOUND)
    message(STATUS "Python3 found: ${Python3_EXECUTABLE}")
    message(STATUS "Python3 include: ${Python3_INCLUDE_DIRS}")

    # Download pybind11 if not available
    include(FetchContent)
    FetchContent_Declare(
        pybind11
        GIT_REPOSITORY https://github.com/pybind/pybind11.git
        GIT_TAG v2.11.1
    )
    FetchContent_MakeAvailable(pybind11)

    # Build C++ DQN as Python module (Standard DQN)
    pybind11_add_module(dqn_cpp dqn_pybind.cpp)
    target_compile_features(dqn_cpp PRIVATE cxx_std_23)
    target_compile_options(dqn_cpp PRIVATE -O3 -march=native -ffast-math -mavx2 -mfma)

    # Copy to build directory
    add_custom_command(TARGET dqn_cpp POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy
            $<TARGET_FILE:dqn_cpp>
            ${CMAKE_SOURCE_DIR}/dqn_cpp$<TARGET_FILE_SUFFIX:dqn_cpp>
        COMMENT "Copying dqn_cpp module to source directory"
    )

    # Build Advanced DQN algorithms as Python module
    # (Noisy Networks, C51, ICM, etc.)
    pybind11_add_module(advanced_dqn_cpp advanced_dqn_pybind.cpp)
    target_compile_features(advanced_dqn_cpp PRIVATE cxx_std_23)
    target_compile_options(advanced_dqn_cpp PRIVATE -O3 -march=native -ffast-math -mavx2 -mfma)

    # Copy to source directory
    add_custom_command(TARGET advanced_dqn_cpp POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy
            $<TARGET_FILE:advanced_dqn_cpp>
            ${CMAKE_SOURCE_DIR}/advanced_dqn_cpp$<TARGET_FILE_SUFFIX:advanced_dqn_cpp>
        COMMENT "Copying advanced_dqn_cpp module to source directory"
    )
else()
    message(WARNING "Python3 not found, skipping DQN Python bindings")
endif()

# Ensure runtime can load the assets for both targets
add_custom_command(TARGET robot_ai POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_SOURCE_DIR}/buster_drone.glb
        $<TARGET_FILE_DIR:robot_ai>/buster_drone.glb
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${CMAKE_SOURCE_DIR}/maple_tree.glb
        $<TARGET_FILE_DIR:robot_ai>/maple_tree.glb
    COMMENT "Copying GLB assets to build directory"
)
