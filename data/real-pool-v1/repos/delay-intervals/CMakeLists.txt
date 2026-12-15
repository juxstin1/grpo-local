cmake_minimum_required(VERSION 3.22)
project(Delay-Intervals)
set(CMAKE_CXX_STANDARD 20)

# JUCE (9.0.2) is installed at /opt/JUCE on this machine.
add_subdirectory(/opt/JUCE ${CMAKE_BINARY_DIR}/JUCE)

if (MSVC)
    add_compile_options(/Wall)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

add_subdirectory(plugin)
