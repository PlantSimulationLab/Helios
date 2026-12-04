# The GLSL sources of the path tracer's GPU shaders and the hash that ties the committed SPIR-V to them.
# Included by the Visualizer's CMakeLists.txt (which checks the hash and embeds the SPIR-V) and by compile_shaders.cmake (which
# recompiles the SPIR-V and records the hash), so both compute it the same way.

# Sets <compute_var> to the shaders (*.comp, each compiled to spirv/<name>.spv) and <all_var> to every source file, both sorted and
# absolute, and <hash_var> to the SHA-256 of the sources. Line endings are ignored, so a checkout with CRLF line endings gives the same hash.
function(helios_path_tracer_shader_sources shader_directory compute_var all_var hash_var)
	file(GLOB compute_shaders "${shader_directory}/*.comp")
	file(GLOB include_files "${shader_directory}/common/*.glsl")
	list(SORT compute_shaders)
	list(SORT include_files)
	set(all_sources ${compute_shaders} ${include_files})
	set(combined "")
	foreach(source ${all_sources})
		file(RELATIVE_PATH relative_name "${shader_directory}" "${source}")
		file(READ "${source}" content)
		string(REPLACE "\r" "" content "${content}")
		string(APPEND combined "${relative_name}\n${content}\n")
	endforeach()
	string(SHA256 hash "${combined}")
	set(${compute_var} ${compute_shaders} PARENT_SCOPE)
	set(${all_var} ${all_sources} PARENT_SCOPE)
	set(${hash_var} ${hash} PARENT_SCOPE)
endfunction()

# Flags the shaders are compiled with (compile_shaders.cmake); changing them requires recompiling
set(HELIOS_PATH_TRACER_GLSLANG_FLAGS -V --target-env vulkan1.1)

# The shaders that trace rays are compiled a second time, to spirv/<name>_hardware.spv, with the scene traversed by the device's
# ray-tracing hardware (TRAVERSAL_HARDWARE in common/traversal.glsl). Ray queries need GLSL 4.60 (given here, so that the #version line
# and with it the SPIR-V of the software variants stays as it is) and SPIR-V 1.4, which a Vulkan 1.1 device takes with VK_KHR_spirv_1_4.
set(HELIOS_PATH_TRACER_HARDWARE_SHADERS first_hit radiance ray_query)
set(HELIOS_PATH_TRACER_HARDWARE_SUFFIX "_hardware")
set(HELIOS_PATH_TRACER_HARDWARE_GLSLANG_FLAGS -V --target-env vulkan1.1 --target-env spirv1.4 --glsl-version 460 -DTRAVERSAL_HARDWARE=1)
