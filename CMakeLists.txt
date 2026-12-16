# SPDX-License-Identifier: Apache-2.0
# Modified for XE Imagen from xe-serve (2026 contributors).
cmake_minimum_required(VERSION 3.20)
project(xe_imagen VERSION 0.1.0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(XE_SANITIZER "" CACHE STRING "Instrument XE targets: address,undefined or thread")
if(XE_SANITIZER)
    if(NOT XE_SANITIZER MATCHES "^(address,undefined|thread)$")
        message(FATAL_ERROR "Unsupported XE_SANITIZER")
    endif()
    add_compile_options(-fsanitize=${XE_SANITIZER} -fno-omit-frame-pointer -fno-sanitize-recover=all)
    add_link_options(-fsanitize=${XE_SANITIZER})
    # Limit compiler memory use for large translation units in CI.
    add_compile_options(-O1)
else()
    set(XE_OPT -O3)
endif()

find_package(Threads REQUIRED)
add_executable(test_imagegen_layout_gpu EXCLUDE_FROM_ALL
    tests/test_imagegen_layout_gpu.cpp src/imagegen/device.cpp src/imagegen/backends/ideogram/block.cpp
    src/safetensors.cpp src/l0_runtime.cpp)
target_compile_definitions(test_imagegen_layout_gpu PRIVATE XE_IMAGEGEN_METRICS)
target_include_directories(test_imagegen_layout_gpu PRIVATE src)
target_compile_options(test_imagegen_layout_gpu PRIVATE -O2 -Wall -Wextra)
target_link_libraries(test_imagegen_layout_gpu PRIVATE ze_loader Threads::Threads)

set(BACKEND_PLANS
    src/imagegen/backends/anima/plan.cpp
    src/imagegen/backends/ideogram/plan.cpp
    src/imagegen/backends/flux3/plan.cpp)
set(BACKEND_REQUESTS
    src/imagegen/backends/anima/request.cpp
    src/imagegen/backends/ideogram/request.cpp
    src/imagegen/backends/flux3/request.cpp)

# Extend conversion diagnostics to production code shared by the CLI and tests.
set_property(SOURCE src/safetensors.cpp src/imagegen/encoder.cpp src/imagegen/backends/anima/tokenizer.cpp
             APPEND PROPERTY COMPILE_OPTIONS -Wconversion)

set(XE_GENERATION_SOURCES
    src/imagegen/device.cpp
    src/imagegen/backends/ideogram/block.cpp
    src/imagegen/denoise.cpp
    src/imagegen/condition.cpp
    src/imagegen/decoder.cpp
    src/imagegen/encoder.cpp
    src/imagegen/generate.cpp
    src/imagegen/rendering.cpp
    src/imagegen/backends/ideogram/render.cpp
    src/imagegen/backends/flux3/render.cpp
    src/imagegen/backends/flux3/state.cpp
    src/imagegen/backends/anima/render.cpp
    src/imagegen/backends/anima/tokenizer.cpp
    src/imagegen/backends/anima/network.cpp
    src/imagegen/backends/anima/vae.cpp
    ${BACKEND_REQUESTS}
    src/imagegen/magic.cpp
    src/imagegen/magic_vision.cpp
    src/imagegen/magic_prompt.cpp
    src/imagegen/request.cpp
    src/imagegen/structured.cpp
    src/imagegen/prompt.cpp
    src/imagegen/snapback.cpp
    src/imagegen/sampling.cpp
    src/imagegen/plan.cpp
    ${BACKEND_PLANS}
    src/safetensors.cpp
    src/l0_runtime.cpp
)
add_executable(xe-imagen src/imagegen/main.cpp src/imagegen/backends/ideogram/run_block.cpp ${XE_GENERATION_SOURCES})
find_package(PNG REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(ICU REQUIRED COMPONENTS uc i18n)
find_package(JPEG QUIET)
if(JPEG_FOUND)
    target_compile_definitions(xe-imagen PRIVATE XE_IMAGEGEN_JPEG)
    target_link_libraries(xe-imagen PRIVATE JPEG::JPEG)
endif()
target_compile_definitions(xe-imagen PRIVATE XE_IMAGEGEN_METRICS)
target_compile_definitions(xe-imagen PRIVATE XE_IMAGEN_VERSION="${PROJECT_VERSION}-alpha")
target_include_directories(xe-imagen PRIVATE src)
target_compile_options(xe-imagen PRIVATE ${XE_OPT} -Wall -Wextra)
target_link_libraries(xe-imagen PRIVATE ze_loader Threads::Threads PNG::PNG ICU::uc ICU::i18n nlohmann_json::nlohmann_json)
# SHA-NI acceleration for multi-GiB checkpoints; portable implementation otherwise.
set(XE_GEMMA_SOURCE "" CACHE PATH "Local llama.cpp source for EmbeddingGemma 2")
if(XE_GEMMA_SOURCE)
    find_package(OpenSSL REQUIRED COMPONENTS Crypto)
else()
    find_package(OpenSSL QUIET COMPONENTS Crypto)
endif()
if(OpenSSL_FOUND)
    target_link_libraries(xe-imagen PRIVATE OpenSSL::Crypto)
    target_compile_definitions(xe-imagen PRIVATE XE_IMAGEGEN_OPENSSL)
endif()

# Only this integration executable intercepts Level Zero allocations.
add_executable(test_imagegen_fault_gpu EXCLUDE_FROM_ALL tests/test_imagegen_fault_gpu.cpp ${XE_GENERATION_SOURCES})
target_include_directories(test_imagegen_fault_gpu PRIVATE src)
if(JPEG_FOUND)
    target_compile_definitions(test_imagegen_fault_gpu PRIVATE XE_IMAGEGEN_JPEG)
    target_link_libraries(test_imagegen_fault_gpu PRIVATE JPEG::JPEG)
endif()
target_compile_definitions(test_imagegen_fault_gpu PRIVATE XE_IMAGEGEN_METRICS)
target_compile_options(test_imagegen_fault_gpu PRIVATE -O2 -Wall -Wextra -UNDEBUG)
target_link_options(test_imagegen_fault_gpu PRIVATE -Wl,--wrap=zeMemAllocDevice -Wl,--wrap=zeMemFree
    -Wl,--wrap=zeCommandListAppendLaunchKernel)
target_link_libraries(test_imagegen_fault_gpu PRIVATE ze_loader Threads::Threads PNG::PNG ICU::uc ICU::i18n nlohmann_json::nlohmann_json)
if(OpenSSL_FOUND)
    target_link_libraries(test_imagegen_fault_gpu PRIVATE OpenSSL::Crypto)
    target_compile_definitions(test_imagegen_fault_gpu PRIVATE XE_IMAGEGEN_OPENSSL)
endif()

# Bundle the Vue application and both AOT targets in the CLI itself.
find_program(NODE node REQUIRED)
find_program(NPM npm REQUIRED)
file(GLOB_RECURSE STUDIO_SOURCES CONFIGURE_DEPENDS web/src/*)
file(GLOB KERNEL_SOURCES CONFIGURE_DEPENDS kernels/*.cl kernels/*.clh kernels/*.def kernels/modules.mjs)
file(GLOB THIRD_PARTY_NOTICES CONFIGURE_DEPENDS third_party/*-LICENSE.txt)
add_custom_command(OUTPUT studio.stamp
    COMMAND "${NPM}" run build
    COMMAND "${CMAKE_COMMAND}" -E touch "${CMAKE_CURRENT_BINARY_DIR}/studio.stamp"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/web"
    DEPENDS ${STUDIO_SOURCES} web/index.html web/vite.config.js web/tsconfig.json web/package.json web/package-lock.json VERBATIM)
add_custom_command(OUTPUT kernels.stamp
    COMMAND "${CMAKE_COMMAND}" -E env ONLY_STEMS= ./kernels/build_all.sh
    COMMAND "${CMAKE_COMMAND}" -E touch "${CMAKE_CURRENT_BINARY_DIR}/kernels.stamp"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    DEPENDS ${KERNEL_SOURCES} kernels/build.mjs kernels/build_all.sh VERBATIM)
add_custom_command(OUTPUT embedded.cpp
    COMMAND "${NODE}" tools/embed.mjs "${CMAKE_CURRENT_BINARY_DIR}/embedded.cpp"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    DEPENDS studio.stamp kernels.stamp tools/embed.mjs LICENSE NOTICE ${THIRD_PARTY_NOTICES} VERBATIM)
target_sources(xe-imagen PRIVATE embedded.cpp src/imagegen/prepare.cpp src/imagegen/server.cpp src/imagegen/http.cpp)
target_compile_definitions(xe-imagen PRIVATE XE_EMBEDDED_ASSETS)

option(XE_TESTS "Build the CPU regression suites" OFF)
if(XE_TESTS)
    enable_testing()
    function(cpu_suite suite)
        set(test test_imagegen_${suite})
        add_executable(${test} tests/${test}.cpp ${ARGN})
        target_include_directories(${test} PRIVATE src)
        target_compile_definitions(${test} PRIVATE XE_SAFETENSORS_CPU_ONLY)
        target_compile_options(${test} PRIVATE -UNDEBUG -Wall -Wextra)
        target_link_libraries(${test} PRIVATE Threads::Threads PNG::PNG ICU::uc ICU::i18n nlohmann_json::nlohmann_json)
        add_test(NAME ${test} COMMAND ${test})
    endfunction()
    foreach(suite geometry convrot packed_cache residency admission)
        cpu_suite(${suite})
    endforeach()
    cpu_suite(plan src/imagegen/plan.cpp ${BACKEND_PLANS})
    foreach(suite prompt snapback structured magic_prompt)
        cpu_suite(${suite} src/imagegen/${suite}.cpp)
    endforeach()
    foreach(suite json_mini host_util anima_tokenizer)
        cpu_suite(${suite})
        target_compile_options(test_imagegen_${suite} PRIVATE -Wconversion)
    endforeach()
    cpu_suite(safetensors src/safetensors.cpp)
    cpu_suite(embedder src/imagegen/embedding.cpp)
    set_tests_properties(test_imagegen_embedder PROPERTIES TIMEOUT 20)
    set_source_files_properties(tests/test_imagegen_safetensors.cpp PROPERTIES COMPILE_OPTIONS -Wconversion)
    cpu_suite(block src/safetensors.cpp)
    cpu_suite(pixels src/safetensors.cpp)
    cpu_suite(sampling src/imagegen/prompt.cpp src/imagegen/sampling.cpp)
    cpu_suite(request ${BACKEND_REQUESTS} src/imagegen/request.cpp src/imagegen/structured.cpp src/imagegen/snapback.cpp
                      src/imagegen/sampling.cpp src/imagegen/prompt.cpp)
    if(JPEG_FOUND)
        cpu_suite(magic_vision src/imagegen/magic_vision.cpp)
        target_compile_definitions(test_imagegen_magic_vision PRIVATE XE_IMAGEGEN_JPEG)
        target_link_libraries(test_imagegen_magic_vision PRIVATE JPEG::JPEG)
    endif()
    add_test(NAME benchmark_harness COMMAND "${NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/benchmarks.mjs")
    add_test(NAME sampling_bench COMMAND "${NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/sampling_bench.mjs" $<TARGET_FILE:xe-imagen>)
    add_test(NAME studio_http COMMAND "${NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/http.mjs" $<TARGET_FILE:xe-imagen>)
    add_test(NAME studio_shutdown COMMAND "${NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/worker-shutdown.mjs" $<TARGET_FILE:xe-imagen>)
    add_test(NAME studio_gallery COMMAND "${NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/gallery.mjs" $<TARGET_FILE:xe-imagen>
             $<$<BOOL:${XE_GEMMA_SOURCE}>:--search>)
endif()

# Optional, statically linked multimodal gallery search. Build from a local
# pinned llama.cpp tree. Never fetch dependencies or model weights at runtime.
find_package(SQLite3 REQUIRED)
if(TARGET SQLite3::SQLite3)
    target_link_libraries(xe-imagen PRIVATE SQLite3::SQLite3)
else()
    target_link_libraries(xe-imagen PRIVATE SQLite::SQLite3)
endif()
if(XE_GEMMA_SOURCE)
    enable_language(C)
    foreach(opt BUILD_SHARED_LIBS LLAMA_BUILD_COMMON LLAMA_BUILD_TESTS LLAMA_BUILD_TOOLS
            LLAMA_BUILD_EXAMPLES LLAMA_BUILD_SERVER LLAMA_BUILD_APP LLAMA_BUILD_UI
            LLAMA_OPENSSL GGML_BACKEND_DL GGML_CUDA GGML_OPENMP MTMD_VIDEO GGML_NATIVE)
        set(${opt} OFF CACHE BOOL "" FORCE)
    endforeach()
    set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
    # Keep absolute checkout paths out of llama.cpp's __FILE__ diagnostics.
    if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$" AND CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang)$")
        add_compile_options("-fmacro-prefix-map=${XE_GEMMA_SOURCE}=llama.cpp")
    endif()
    add_subdirectory("${XE_GEMMA_SOURCE}" gemma EXCLUDE_FROM_ALL)
    target_link_libraries(xe-imagen PRIVATE llama mtmd)
    target_compile_definitions(xe-imagen PRIVATE XE_GEMMA)
endif()
target_sources(xe-imagen PRIVATE src/imagegen/embedding.cpp src/imagegen/gallery.cpp)

# Apply our warning policy only to XE targets. Instrumented builds of the
# pinned llama.cpp also compile libstdc++ regex headers with GCC 13.
get_property(xe_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
foreach(target IN LISTS xe_targets)
    target_compile_options(${target} PRIVATE -Werror=return-type -Werror=uninitialized)
endforeach()
