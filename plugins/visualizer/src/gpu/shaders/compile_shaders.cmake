# Recompiles the path tracer's GPU shaders to the committed SPIR-V (spirv/*.spv) and records the hash of their sources (spirv/SOURCES.sha256).
# Run it after editing any shader source, from anywhere:
#
#   cmake -P plugins/visualizer/src/gpu/shaders/compile_shaders.cmake
#
# It needs glslangValidator: on the PATH (Vulkan SDK; brew install glslang; apt install glslang-tools), or given with
# -DGLSLANG_VALIDATOR=<path> before -P. Commit the changed .spv files and SOURCES.sha256 with the shader sources.

cmake_minimum_required(VERSION 3.15)

get_filename_component(shader_directory "${CMAKE_CURRENT_LIST_DIR}" ABSOLUTE)
include("${shader_directory}/ShaderSources.cmake")
helios_path_tracer_shader_sources("${shader_directory}" compute_shaders all_sources source_hash)

if(NOT GLSLANG_VALIDATOR)
	find_program(GLSLANG_VALIDATOR glslangValidator)
endif()
if(NOT GLSLANG_VALIDATOR)
	message(FATAL_ERROR "glslangValidator was not found. Install it (Vulkan SDK; on macOS: brew install glslang; on Ubuntu: apt install glslang-tools), "
		"or build it from plugins/radiation/lib/glslang-16.2.0, and run again (with -DGLSLANG_VALIDATOR=<path> before -P if it is not on the PATH).")
endif()
execute_process(COMMAND "${GLSLANG_VALIDATOR}" --version OUTPUT_VARIABLE glslang_version_output)
string(REGEX MATCH "Glslang Version: [^\n]*" glslang_version "${glslang_version_output}")

set(spirv_directory "${shader_directory}/spirv")
file(MAKE_DIRECTORY "${spirv_directory}")
set(expected_spirv "")
foreach(shader ${compute_shaders})
	get_filename_component(shader_name "${shader}" NAME_WE)
	set(output "${spirv_directory}/${shader_name}.spv")
	list(APPEND expected_spirv "${output}")
	execute_process(COMMAND "${GLSLANG_VALIDATOR}" ${HELIOS_PATH_TRACER_GLSLANG_FLAGS} -I${shader_directory} -o "${output}" "${shader}"
		RESULT_VARIABLE result OUTPUT_VARIABLE output_text ERROR_VARIABLE error_text)
	if(NOT result EQUAL 0)
		message(FATAL_ERROR "Compiling ${shader_name}.comp failed:\n${output_text}${error_text}")
	endif()
	message(STATUS "Compiled ${shader_name}.comp")
	if(shader_name IN_LIST HELIOS_PATH_TRACER_HARDWARE_SHADERS)
		set(hardware_output "${spirv_directory}/${shader_name}${HELIOS_PATH_TRACER_HARDWARE_SUFFIX}.spv")
		list(APPEND expected_spirv "${hardware_output}")
		execute_process(COMMAND "${GLSLANG_VALIDATOR}" ${HELIOS_PATH_TRACER_HARDWARE_GLSLANG_FLAGS} -I${shader_directory} -o "${hardware_output}" "${shader}"
			RESULT_VARIABLE result OUTPUT_VARIABLE output_text ERROR_VARIABLE error_text)
		if(NOT result EQUAL 0)
			message(FATAL_ERROR "Compiling ${shader_name}.comp for hardware traversal failed:\n${output_text}${error_text}")
		endif()
		message(STATUS "Compiled ${shader_name}.comp for hardware traversal")
	endif()
endforeach()

# SPIR-V of shaders that no longer exist would otherwise stay embedded
file(GLOB existing_spirv "${spirv_directory}/*.spv")
foreach(spirv ${existing_spirv})
	if(NOT spirv IN_LIST expected_spirv)
		file(REMOVE "${spirv}")
		message(STATUS "Removed ${spirv}, whose shader no longer exists")
	endif()
endforeach()

file(WRITE "${spirv_directory}/SOURCES.sha256" "${source_hash}\n# SHA-256 of the GLSL sources in plugins/visualizer/src/gpu/shaders that the .spv files here were compiled from\n# (written by compile_shaders.cmake with ${glslang_version}). Do not edit; recompile the shaders instead.\n")
message(STATUS "Recorded the source hash ${source_hash}")
