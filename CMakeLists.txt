cmake_minimum_required(VERSION 3.24)
project(gaudi2_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
list(APPEND CMAKE_MODULE_PATH ${CMAKE_SOURCE_DIR}/cmake)
find_package(SynapseAI REQUIRED)
find_package(Threads REQUIRED)

# Custom TPC kernels (GDN decode/verify, fused norm+quant, ...), loaded through GC_KERNEL_PATH at runtime.
add_subdirectory(tpc/flashinfer_gaudi)

add_library(g2e_core STATIC src/runtime.cpp src/graph.cpp src/weights.cpp src/ops.cpp src/qwen35.cpp src/gdn.cpp src/dspine.cpp src/dspeed.cpp src/generator.cpp src/vision.cpp src/image.cpp src/prefix_cache.cpp src/direct_mme.cpp src/direct_gdn.cpp src/direct_attn.cpp src/direct_tree.cpp src/h3_direct_attn.cpp src/h3_dit.cpp src/h3_text_encoder.cpp src/h3_video_vae.cpp src/h3_audio_vae.cpp src/qwen21_dit.cpp src/qwen21_vae.cpp src/inkling2.cpp src/inkling2_direct.cpp src/inkling2_dprefill.cpp src/inkling2_dspark.cpp src/inkling_vision.cpp src/qwen4_exp.cpp src/qwen4_exp_direct.cpp src/qwen4_exp_verify8.cpp src/qwen4_exp_verify16.cpp src/qwen4_exp_dprefill.cpp src/qwen4_dflash2.cpp src/qwen4_moe.cpp src/qwen4_moe_direct.cpp src/qwen4_moe_verify.cpp src/qwen4_moe_mtp.cpp src/qwen4_moe_dprefill.cpp)
target_include_directories(g2e_core PUBLIC include)
target_include_directories(g2e_core SYSTEM PRIVATE third_party
    /usr/include/habanalabs /usr/include/drm /usr/include/libpng16
    /opt/habanalabs/src/hl-thunk/include/uapi /opt/habanalabs/src/hl-thunk/include/specs)
target_link_libraries(g2e_core PUBLIC SynapseAI::SynapseAI Threads::Threads ${CMAKE_DL_LIBS} scal hl-thunk png16)
target_link_directories(g2e_core PUBLIC /usr/lib/habanalabs)
target_compile_options(g2e_core PRIVATE -Wall -Wextra)
target_compile_definitions(g2e_core PRIVATE
    G2E_TPC_LIB="$<TARGET_FILE:flashinfer_gaudi_kernels>"
    G2E_TPC_OBJ_DIR="$<TARGET_FILE_DIR:flashinfer_gaudi_kernels>"
    G2E_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
add_dependencies(g2e_core flashinfer_gaudi_kernels)

# ---- text: tokenizer + chat template (vendored llama.cpp unicode/json/jinja, MIT)
file(GLOB G2E_JINJA_SOURCES third_party/llama/jinja/*.cpp)
add_library(g2e_text STATIC src/tokenizer.cpp third_party/llama/unicode.cpp third_party/llama/unicode-data.cpp
            third_party/llama/json.cpp third_party/llama/common_unicode.cpp ${G2E_JINJA_SOURCES})
target_include_directories(g2e_text PUBLIC include third_party PRIVATE third_party/llama)

# ---- OpenAI-compatible server
add_executable(g2e_server apps/g2e_server.cpp src/qwen3_parser.cpp src/inkling_parser.cpp third_party/httplib/httplib.cpp)
target_include_directories(g2e_server PRIVATE third_party)
target_link_libraries(g2e_server PRIVATE g2e_core g2e_text)

# ---- MiniMax-H3 native audio-video generation CLI & OpenAI/ComfyUI server
add_executable(g2e_h3_cli apps/g2e_h3_cli.cpp src/h3_pipeline.cpp)
target_include_directories(g2e_h3_cli PRIVATE third_party)
target_link_libraries(g2e_h3_cli PRIVATE g2e_core g2e_text)

add_executable(g2e_h3_server apps/g2e_h3_server.cpp src/h3_pipeline.cpp third_party/httplib/httplib.cpp)
target_include_directories(g2e_h3_server PRIVATE third_party)
target_link_libraries(g2e_h3_server PRIVATE g2e_core g2e_text)

# ---- Qwen-Image-2.1-Turbo native T2I / Image-Edit verification & OpenAI/ComfyUI server

add_executable(g2e_qwen21_server apps/g2e_qwen21_server.cpp src/qwen21_pipeline.cpp third_party/httplib/httplib.cpp)
target_include_directories(g2e_qwen21_server PRIVATE third_party)
target_link_libraries(g2e_qwen21_server PRIVATE g2e_core g2e_text)

# ---- MiniMax-H3-Image native 6-step PDD T2I / Multi-Ref Edit verification & HTTP server

add_executable(g2e_h3_image_server apps/g2e_h3_image_server.cpp src/h3_image_pipeline.cpp third_party/httplib/httplib.cpp)
target_include_directories(g2e_h3_image_server PRIVATE third_party)
target_link_libraries(g2e_h3_image_server PRIVATE g2e_core g2e_text)

# ---- Inkling-2-Mini correctness / speed test
add_executable(inkling2_test apps/inkling2_test.cpp)
target_link_libraries(inkling2_test PRIVATE g2e_core)

add_executable(ink_direct_tool apps/ink_direct_tool.cpp)
target_link_libraries(ink_direct_tool PRIVATE g2e_core)

add_executable(inkling_vision_test apps/inkling_vision_test.cpp)
target_link_libraries(inkling_vision_test PRIVATE g2e_core)

add_executable(ink_kernel_test apps/ink_kernel_test.cpp)
target_link_libraries(ink_kernel_test PRIVATE g2e_core)
