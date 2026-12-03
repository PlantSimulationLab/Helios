cmake_minimum_required(VERSION 3.15)

project(helios)

# Automatically include plantarchitecture dependency if not already loaded.
# plantarchitecture itself pulls in collisiondetection.
if(NOT "plantarchitecture" IN_LIST PLUGINS AND NOT TARGET plantarchitecture)
    message(STATUS "[SimpleCanopy] Automatically loading plantarchitecture dependency")
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../plantarchitecture" "${CMAKE_BINARY_DIR}/plugins/plantarchitecture_auto")
endif()
if(NOT "collisiondetection" IN_LIST PLUGINS AND NOT TARGET collisiondetection)
    message(STATUS "[SimpleCanopy] Automatically loading collisiondetection dependency")
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../collisiondetection" "${CMAKE_BINARY_DIR}/plugins/collisiondetection_auto")
    target_link_libraries(collisiondetection PUBLIC helios)
endif()
# The proxy leaves take the leaf ellipse of the "Graefe" model from the boundary-layer conductance plug-in.
if(NOT "boundarylayerconductance" IN_LIST PLUGINS AND NOT TARGET boundarylayerconductance)
    message(STATUS "[SimpleCanopy] Automatically loading boundarylayerconductance dependency")
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../boundarylayerconductance" "${CMAKE_BINARY_DIR}/plugins/boundarylayerconductance_auto")
    target_link_libraries(boundarylayerconductance PUBLIC helios)
endif()

add_library(simplecanopy STATIC
        "src/SimpleCanopyModel.cpp"
        "tests/selfTest.cpp"
)

target_include_directories(simplecanopy PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")

target_link_libraries(simplecanopy PUBLIC plantarchitecture collisiondetection boundarylayerconductance)
add_dependencies(simplecanopy plantarchitecture collisiondetection boundarylayerconductance)

if(BUILD_TESTS)
    # The integration tests run the leaf-level plug-ins on the proxy leaves; these plug-ins are
    # dependencies of the tests only, not of the simplecanopy library.
    foreach(TEST_DEPENDENCY stomatalconductance energybalance photosynthesis)
        if(NOT "${TEST_DEPENDENCY}" IN_LIST PLUGINS AND NOT TARGET ${TEST_DEPENDENCY})
            message(STATUS "[SimpleCanopy] Automatically loading ${TEST_DEPENDENCY} for the integration tests")
            add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../${TEST_DEPENDENCY}" "${CMAKE_BINARY_DIR}/plugins/${TEST_DEPENDENCY}_auto")
            target_link_libraries(${TEST_DEPENDENCY} PUBLIC helios)
        endif()
    endforeach()
    # Leaf-resolved reference for the integration tests (projects/SimpleCanopyFixtureGenerator).
    file(COPY tests/fixtures DESTINATION ${CMAKE_BINARY_DIR}/plugins/simplecanopy/tests/)
    add_executable(simplecanopy_tests "tests/TestMain.cpp" "tests/IntegrationTest.cpp")
    target_link_libraries(simplecanopy_tests PRIVATE simplecanopy boundarylayerconductance stomatalconductance energybalance photosynthesis)
    add_test(NAME simplecanopy_tests COMMAND simplecanopy_tests)
endif()
