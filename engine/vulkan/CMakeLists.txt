# engine/vulkan - opt-in strata-poly on Vulkan 1.3 for Intel integrated GPUs.
# Separate project, like engine/sycl and engine/metal.  Default CUDA/HIP/SYCL/Metal builds are unchanged.
#
#   cmake -S engine/vulkan -B build-poly-vulkan -G Ninja
#   cmake --build build-poly-vulkan --target strata-poly
#   ctest --test-dir build-poly-vulkan -L poly --output-on-failure
cmake_minimum_required(VERSION 3.24)
file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/../CMakeLists.txt _strata_proj REGEX "^project\\(strata VERSION [0-9.]+")
string(REGEX MATCH "VERSION ([0-9.]+)" _m "${_strata_proj}")
if(CMAKE_MATCH_1)
  set(STRATA_VK_VERSION ${CMAKE_MATCH_1})
else()
  set(STRATA_VK_VERSION 0.1.66)
endif()
project(strata_vulkan VERSION ${STRATA_VK_VERSION} LANGUAGES C CXX)
set(STRATA_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/..)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
if(MSVC)
  add_compile_options(/EHsc /utf-8 /Zc:__cplusplus)
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

# Locate the Vulkan SDK.  A missing SDK is a hard error: this project must not fall through to CUDA or SYCL.
set(_vk_hints)
if(DEFINED ENV{VULKAN_SDK} AND NOT "$ENV{VULKAN_SDK}" STREQUAL "")
  list(APPEND _vk_hints "$ENV{VULKAN_SDK}")
endif()
if(WIN32)
  file(GLOB _vk_sdk_dirs LIST_DIRECTORIES true "C:/VulkanSDK/*")
  list(APPEND _vk_hints ${_vk_sdk_dirs})
endif()
find_path(STRATA_VULKAN_INCLUDE vulkan/vulkan.h HINTS ${_vk_hints} PATH_SUFFIXES Include include)
find_library(STRATA_VULKAN_LIB NAMES vulkan vulkan-1 HINTS ${_vk_hints} PATH_SUFFIXES Lib lib)
find_program(STRATA_GLSLC glslc HINTS ${_vk_hints} PATH_SUFFIXES Bin bin)
if(NOT STRATA_VULKAN_INCLUDE OR NOT STRATA_VULKAN_LIB)
  message(FATAL_ERROR
    "Vulkan SDK not found. Install the LunarG Vulkan SDK (headers + vulkan-1) and set VULKAN_SDK. "
    "The Vulkan engine does not fall back to CUDA or SYCL.")
endif()
if(NOT STRATA_GLSLC)
  message(FATAL_ERROR
    "glslc not found. Install the LunarG Vulkan SDK so shaders/*.comp can be compiled to SPIR-V. "
    "The Vulkan engine does not fall back to CUDA or SYCL.")
endif()
message(STATUS "Vulkan include: ${STRATA_VULKAN_INCLUDE}")
message(STATUS "Vulkan library: ${STRATA_VULKAN_LIB}")
message(STATUS "glslc: ${STRATA_GLSLC}")

find_package(Threads REQUIRED)
include(CTest)

add_library(strata_vk_caps STATIC src/poly/caps.cpp)
target_include_directories(strata_vk_caps PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_library(strata_poly_vulkan_gpu STATIC src/poly/runtime.cpp)
target_include_directories(strata_poly_vulkan_gpu BEFORE PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include/poly_compat
  ${STRATA_ROOT}/metal/include
  ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(strata_poly_vulkan_gpu PRIVATE ${STRATA_VULKAN_INCLUDE})
target_compile_definitions(strata_poly_vulkan_gpu PUBLIC STRATA_GPU_VULKAN=1)
target_compile_definitions(strata_poly_vulkan_gpu PRIVATE
  STRATA_VK_SHADER_DIR_DEFAULT="${CMAKE_CURRENT_BINARY_DIR}/shaders")
target_link_libraries(strata_poly_vulkan_gpu PUBLIC strata_vk_caps ${STRATA_VULKAN_LIB} Threads::Threads)
if(WIN32)
  target_link_libraries(strata_poly_vulkan_gpu PUBLIC dxgi)
endif()

add_executable(strata_vk_probe tools/probe.cpp)
target_link_libraries(strata_vk_probe PRIVATE strata_poly_vulkan_gpu)
target_include_directories(strata_vk_probe PRIVATE ${STRATA_ROOT}/metal/include ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(BUILD_TESTING)
  add_executable(poly_vk_caps_test poly_tests/caps_test.cpp)
  target_link_libraries(poly_vk_caps_test PRIVATE strata_vk_caps)
  add_test(NAME poly_vk_caps COMMAND poly_vk_caps_test)
  set_tests_properties(poly_vk_caps PROPERTIES LABELS "poly;vulkan;cpu")
  add_test(NAME poly_vk_probe COMMAND strata_vk_probe)
  set_tests_properties(poly_vk_probe PROPERTIES LABELS "poly;vulkan;gpu")
endif()

# ---- strata-poly host + Vulkan kernels ----------------------------------------------------------------
set(_poly_src ${STRATA_ROOT}/src)
set(STRATA_QUANT_ROOT ${STRATA_ROOT})
set(STRATA_CPU_X86 ON)
include(${STRATA_ROOT}/cmake/backends/quant.cmake)
strata_quant_layer()

add_library(strata_spec STATIC ${_poly_src}/spec/suffix_drafter.cpp ${_poly_src}/spec/controller.cpp
            ${_poly_src}/spec/draft_policy.cpp ${_poly_src}/spec/draft_source.cpp)
target_include_directories(strata_spec PUBLIC ${STRATA_ROOT}/include)

file(GLOB STRATA_VK_SHADERS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.comp)
set(_spv_out)
foreach(src ${STRATA_VK_SHADERS})
  get_filename_component(name ${src} NAME_WE)
  set(spv ${CMAKE_CURRENT_BINARY_DIR}/shaders/${name}.spv)
  set(spv_nofp64 ${CMAKE_CURRENT_BINARY_DIR}/shaders/${name}_nofp64.spv)
  add_custom_command(OUTPUT ${spv} ${spv_nofp64}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/shaders
    COMMAND ${STRATA_GLSLC} -O --target-env=vulkan1.3 -I${CMAKE_CURRENT_SOURCE_DIR}/shaders -o ${spv} ${src}
    COMMAND ${CMAKE_COMMAND} -E copy ${spv} ${spv_nofp64}
    DEPENDS ${src} ${CMAKE_CURRENT_SOURCE_DIR}/shaders/vk_common.glsl ${CMAKE_CURRENT_SOURCE_DIR}/shaders/vk_weights.glsl
    COMMENT "glslc ${name}.comp")
  list(APPEND _spv_out ${spv} ${spv_nofp64})
endforeach()
add_custom_target(strata_vk_shaders DEPENDS ${_spv_out})

set(_poly_kernels
  src/poly/basic.cpp src/poly/blas.cpp src/poly/mmvq.cpp src/poly/mmq.cpp
  src/poly/inkling.cpp src/poly/inkling_attend.cpp src/poly/inkling_draft.cpp
  src/poly/qwen4.cpp src/poly/qwen4_qsa.cpp src/poly/qwen4_gdn.cpp src/poly/qwen4_extra.cpp
  src/poly/dflash2_kernels.cpp)
add_library(strata_poly_vulkan_kernels STATIC
  src/poly/host.cpp src/poly/unported.cpp src/poly/dflash2.cpp src/poly/dmtp_unported.cpp
  src/poly/draft_head.cpp src/poly/launch.cpp
  ${_poly_kernels})
target_include_directories(strata_poly_vulkan_kernels BEFORE PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include/poly_compat
  ${STRATA_ROOT}/metal/include
  ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(strata_poly_vulkan_kernels PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
  ${STRATA_ROOT}/include ${_poly_src}/poly ${_poly_src} ${STRATA_VULKAN_INCLUDE})
target_compile_definitions(strata_poly_vulkan_kernels PUBLIC STRATA_GPU_VULKAN=1)
target_link_libraries(strata_poly_vulkan_kernels PUBLIC strata_poly_vulkan_gpu)
add_dependencies(strata_poly_vulkan_kernels strata_vk_shaders)
if(MSVC)
  target_compile_options(strata_poly_vulkan_kernels PRIVATE /FIvk_host_extra.hpp /bigobj)
else()
  target_compile_options(strata_poly_vulkan_kernels PRIVATE -include vk_host_extra.hpp)
endif()

add_library(strata_poly_vulkan_engine OBJECT
  ${_poly_src}/poly/engine.cpp ${_poly_src}/poly/engine_kv_cow.cpp ${_poly_src}/poly/engine_state_io.cpp
  ${_poly_src}/poly/prefetch_expert_async.cpp ${_poly_src}/poly/engine_dispatch_summary.cpp
  ${_poly_src}/poly/engine_mirror_stage.cpp ${_poly_src}/poly/engine_stage_plan.cpp
  ${_poly_src}/poly/engine_vmm.cpp ${_poly_src}/poly/engine_moe_prefill.cpp
  ${_poly_src}/poly/cuda_window_graph.cpp ${_poly_src}/poly/dense_vmm_elastic.cpp
  ${_poly_src}/poly/spec/lend_lite.cpp ${_poly_src}/poly/engine_muse_ops.cpp
  ${_poly_src}/poly/muse_glimmer.cpp ${_poly_src}/poly/muse_glimmer_state.cpp ${_poly_src}/poly/muse_glimmer_exec.cpp
  ${_poly_src}/poly/expert_card.cpp
  ${_poly_src}/poly/glm5next.cpp ${_poly_src}/poly/nemochonk.cpp ${_poly_src}/poly/qwen35.cpp ${_poly_src}/poly/qwen35_compact.cpp ${_poly_src}/poly/gemma4.cpp
  ${_poly_src}/poly/deepseek4.cpp ${_poly_src}/poly/lfm2moe.cpp ${_poly_src}/poly/flint.cpp
  ${_poly_src}/poly/kolibri1.cpp ${_poly_src}/poly/laguna.cpp ${_poly_src}/poly/qwen4.cpp
  ${_poly_src}/poly/qwen4_state_io.cpp ${_poly_src}/poly/qwen4_draft_head.cpp ${_poly_src}/poly/qwen4_cuda_solo_decode.cpp
  ${_poly_src}/poly/qwen4_cuda_qsa_prefill.cpp ${_poly_src}/poly/qwen4_cuda_bmtp_ro.cpp
  ${_poly_src}/poly/qwen4_batch_tree16.cpp ${_poly_src}/poly/qwen4_solo_tree16_presubmit.cpp
  ${_poly_src}/poly/tree_leviathan.cpp ${_poly_src}/poly/solo_tree16_leviathan.cpp ${_poly_src}/poly/ple_dequant_simd.cpp
  ${_poly_src}/poly/inkling2.cpp
  ${_poly_src}/poly/inkling2_pictures.cpp ${_poly_src}/poly/cpu_experts.cpp ${_poly_src}/poly/spill.cpp
  ${_poly_src}/poly/basinkv.cpp ${_poly_src}/poly/cold_lut_cache.cpp ${_poly_src}/poly/win_direct_io.cpp
  ${_poly_src}/ngram/ple_reader.cpp ${_poly_src}/platform/direct_file.cpp
  ${_poly_src}/core/conversation_memory.cpp ${_poly_src}/core/conversation_file.cpp
  ${_poly_src}/platform/memory.cpp)
set_source_files_properties(${_poly_src}/poly/basinkv.cpp PROPERTIES COMPILE_DEFINITIONS STRATA_BASINKV_HOST_ONLY=1)
target_include_directories(strata_poly_vulkan_engine BEFORE PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include/poly_compat
  ${STRATA_ROOT}/metal/include
  ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(strata_poly_vulkan_engine PUBLIC ${STRATA_ROOT}/include ${_poly_src}/poly ${_poly_src})
target_compile_definitions(strata_poly_vulkan_engine PUBLIC STRATA_GPU_VULKAN=1
  STRATA_VERSION="${PROJECT_VERSION}-vulkan-poly")
if(MSVC)
  target_compile_options(strata_poly_vulkan_engine PRIVATE /FIvk_host_extra.hpp /bigobj /wd4244 /wd4267 /wd4996)
  target_sources(strata_poly_vulkan_engine PRIVATE ${_poly_src}/poly/cpu_iq2xs_avx2.cpp)
  set_source_files_properties(${_poly_src}/poly/cpu_iq2xs_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  set_property(SOURCE ${_poly_src}/poly/cpu_experts.cpp APPEND PROPERTY COMPILE_DEFINITIONS STRATA_POLY_HAVE_IQ2XS_AVX2=1)
else()
  target_compile_options(strata_poly_vulkan_engine PRIVATE -include vk_host_extra.hpp)
endif()
target_link_libraries(strata_poly_vulkan_engine PUBLIC strata_poly_vulkan_kernels strata_poly_vulkan_gpu
                      strata_spec strata_quant Threads::Threads)

if(NOT TARGET strata_poly_xgrammar)
  add_subdirectory(${STRATA_ROOT}/third_party/xgrammar ${CMAKE_CURRENT_BINARY_DIR}/xgrammar EXCLUDE_FROM_ALL)
endif()
add_executable(strata-poly ${_poly_src}/poly/main.cpp ${_poly_src}/poly/cli_options.cpp ${_poly_src}/poly/main_cli_helpers.cpp
               ${_poly_src}/poly/duplex_session.cpp ${_poly_src}/poly/grammar.cpp)
target_include_directories(strata-poly BEFORE PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include/poly_compat ${STRATA_ROOT}/metal/include
  ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include ${_poly_src}/poly ${_poly_src})
target_compile_definitions(strata-poly PRIVATE STRATA_GPU_VULKAN=1)
if(MSVC)
  target_compile_options(strata-poly PRIVATE /FIvk_host_extra.hpp /bigobj)
else()
  target_compile_options(strata-poly PRIVATE -include vk_host_extra.hpp)
endif()
target_link_libraries(strata-poly PRIVATE strata_poly_vulkan_engine strata_poly_xgrammar)

add_executable(poly_logits_dump ${_poly_src}/poly/logits_dump.cpp)
target_include_directories(poly_logits_dump BEFORE PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include/poly_compat ${STRATA_ROOT}/metal/include
  ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include ${_poly_src}/poly ${_poly_src})
target_compile_definitions(poly_logits_dump PRIVATE STRATA_GPU_VULKAN=1)
if(MSVC)
  target_compile_options(poly_logits_dump PRIVATE /FIvk_host_extra.hpp /bigobj)
else()
  target_compile_options(poly_logits_dump PRIVATE -include vk_host_extra.hpp)
endif()
target_link_libraries(poly_logits_dump PRIVATE strata_poly_vulkan_engine)

if(BUILD_TESTING)
  add_executable(poly_grammar_test ${_poly_src}/poly/grammar_test.cpp ${_poly_src}/poly/grammar.cpp)
  target_include_directories(poly_grammar_test PRIVATE ${_poly_src}/poly ${STRATA_ROOT}/include)
  target_link_libraries(poly_grammar_test PRIVATE strata_poly_xgrammar Threads::Threads)
  add_test(NAME poly_grammar_test COMMAND poly_grammar_test)
  set_tests_properties(poly_grammar_test PROPERTIES LABELS "poly;cpu")
  add_executable(poly_vk_kernel_test poly_tests/kernel_parity.cpp)
  target_include_directories(poly_vk_kernel_test BEFORE PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include/poly_compat ${STRATA_ROOT}/metal/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src/poly
    ${STRATA_ROOT}/include ${_poly_src}/poly ${_poly_src})
  target_compile_definitions(poly_vk_kernel_test PRIVATE STRATA_GPU_VULKAN=1)
  if(MSVC)
    target_compile_options(poly_vk_kernel_test PRIVATE /FIvk_host_extra.hpp /bigobj)
  else()
    target_compile_options(poly_vk_kernel_test PRIVATE -include vk_host_extra.hpp)
  endif()
  target_link_libraries(poly_vk_kernel_test PRIVATE strata_poly_vulkan_kernels strata_poly_vulkan_gpu)
  add_dependencies(poly_vk_kernel_test strata_vk_shaders)
  add_test(NAME poly_vk_kernel_parity COMMAND poly_vk_kernel_test)
  set_tests_properties(poly_vk_kernel_parity PROPERTIES LABELS "poly;vulkan;gpu")
endif()

