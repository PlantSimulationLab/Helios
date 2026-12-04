# Helios standard CMakeLists.txt file version 1.10
cmake_minimum_required(VERSION 3.15)
project(helios)

set( BASE_DIRECTORY "../.." )
set( EXECUTABLE_NAME "SimpleCanopySingleCrownDiag" )
set( SOURCE_FILES "main.cpp" )
set( PLUGINS "canopygenerator;radiation;simplecanopy;" )

include( "${BASE_DIRECTORY}/core/CMake_project.txt" )
