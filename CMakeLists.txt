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

# Custom TPC kernels (per-model shared libraries + legacy umbrella flashinfer_gaudi_kernels).
add_subdirectory(tpc/flashinfer_gaudi)

set(G2E_SYSTEM_INCLUDES
    third_party
    /usr/include/habanalabs
    /usr/include/drm
    /usr/include/libpng16
    /opt/habanalabs/src/hl-thunk/include/uapi
    /opt/habanalabs/src/hl-thunk/include/specs)

function(g2e_configure_module TARGET_NAME)
  target_include_directories(${TARGET_NAME} PUBLIC include)
  target_include_directories(${TARGET_NAME} SYSTEM PRIVATE ${G2E_SYSTEM_INCLUDES})
  target_compile_options(${TARGET_NAME} PRIVATE -Wall -Wextra)
  target_compile_definitions(${TARGET_NAME} PRIVATE
      G2E_TPC_OBJ_DIR="$<TARGET_FILE_DIR:flashinfer_gaudi_kernels>"
      G2E_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
endfunction()

# ---- Shared runtime, graph/recipe cache, weights, ops, GDN helpers, vision, DirectRuntime ----
add_library(g2e_base STATIC
    src/runtime.cpp
    src/graph.cpp
    src/weights.cpp
    src/ops.cpp
    src/gdn.cpp
    src/image.cpp
    src/vision.cpp
    src/direct_mme.cpp)
g2e_configure_module(g2e_base)
target_link_libraries(g2e_base PUBLIC SynapseAI::SynapseAI Threads::Threads ${CMAKE_DL_LIBS} scal hl-thunk png16)
target_link_directories(g2e_base PUBLIC /usr/lib/habanalabs)
# Fallback default TPC library path for legacy tests that do not call g2e::set_default_tpc_lib().
target_compile_definitions(g2e_base PRIVATE G2E_TPC_LIB="$<TARGET_FILE:flashinfer_gaudi_kernels>")

# ---- Isolated per-model engine modules (zero cross-model coupling) ----
add_library(g2e_dflash2 STATIC src/qwen4_dflash2.cpp src/qwen4_ple.cpp)
g2e_configure_module(g2e_dflash2)
target_link_libraries(g2e_dflash2 PUBLIC g2e_base)

add_library(g2e_qwen35 STATIC
    src/qwen35.cpp
    src/dspine.cpp
    src/dspeed.cpp
    src/generator.cpp
    src/prefix_cache.cpp
    src/direct_gdn.cpp
    src/direct_attn.cpp
    src/direct_tree.cpp)
g2e_configure_module(g2e_qwen35)
target_link_libraries(g2e_qwen35 PUBLIC g2e_base)

add_library(g2e_qwen4_moe STATIC
    src/qwen4_moe.cpp
    src/qwen4_moe_direct.cpp
    src/qwen4_moe_verify.cpp
    src/qwen4_moe_mtp.cpp
    src/qwen4_moe_dprefill.cpp)
g2e_configure_module(g2e_qwen4_moe)
target_link_libraries(g2e_qwen4_moe PUBLIC g2e_base g2e_dflash2)

add_library(g2e_qwen4_exp STATIC
    src/qwen4_exp.cpp
    src/qwen4_exp_direct.cpp
    src/qwen4_exp_verify8.cpp
    src/qwen4_exp_verify16.cpp
    src/qwen4_exp_dprefill.cpp)
g2e_configure_module(g2e_qwen4_exp)
target_link_libraries(g2e_qwen4_exp PUBLIC g2e_base g2e_dflash2)

add_library(g2e_inkling2 STATIC
    src/inkling2.cpp
    src/inkling2_direct.cpp
    src/inkling2_dprefill.cpp
    src/inkling2_dspark.cpp
    src/inkling_vision.cpp)
g2e_configure_module(g2e_inkling2)
target_link_libraries(g2e_inkling2 PUBLIC g2e_base)

add_library(g2e_media_text STATIC src/h3_text_encoder.cpp)
g2e_configure_module(g2e_media_text)
target_link_libraries(g2e_media_text PUBLIC g2e_base)

add_library(g2e_h3 STATIC
    src/h3_direct_attn.cpp
    src/h3_dit.cpp
    src/h3_video_vae.cpp
    src/h3_audio_vae.cpp)
g2e_configure_module(g2e_h3)
target_link_libraries(g2e_h3 PUBLIC g2e_base g2e_media_text)

add_library(g2e_qwen21 STATIC
    src/qwen21_dit.cpp
    src/qwen21_vae.cpp)
g2e_configure_module(g2e_qwen21)
target_link_libraries(g2e_qwen21 PUBLIC g2e_base g2e_media_text)

add_library(g2e_nemochonk_vision STATIC src/nemochonk_vision.cpp)
g2e_configure_module(g2e_nemochonk_vision)
target_link_libraries(g2e_nemochonk_vision PUBLIC g2e_base)

add_library(g2e_mistral5 STATIC
    src/mistral5.cpp
    src/mistral5_direct.cpp
    src/mistral5_direct_decode.cpp
    src/mistral5_direct_batch.cpp
    src/mistral5_direct_prefill.cpp)
g2e_configure_module(g2e_mistral5)
target_link_libraries(g2e_mistral5 PUBLIC g2e_base g2e_nemochonk_vision)

add_library(g2e_muse_vision STATIC src/muse_vision.cpp src/muse_video.cpp)
g2e_configure_module(g2e_muse_vision)
target_link_libraries(g2e_muse_vision PUBLIC g2e_base)

add_library(g2e_muse15 STATIC
    src/muse15.cpp
    src/muse15_mme_templates.cpp
    src/muse15_direct.cpp
    src/muse15_dflash2.cpp)
g2e_configure_module(g2e_muse15)
target_link_libraries(g2e_muse15 PUBLIC g2e_base g2e_muse_vision)

add_executable(muse15_mme_capture apps/muse15_mme_capture.cpp)
target_include_directories(muse15_mme_capture PRIVATE third_party)
target_link_libraries(muse15_mme_capture PRIVATE g2e_muse15)
target_compile_options(muse15_mme_capture PRIVATE -Wall -Wextra)
add_dependencies(muse15_mme_capture g2e_tpc_muse15_objs)

# Backwards-compatible umbrella target for unit tests and tools.
add_library(g2e_core INTERFACE)
target_link_libraries(g2e_core INTERFACE
    g2e_base g2e_dflash2 g2e_qwen35 g2e_qwen4_moe g2e_qwen4_exp g2e_inkling2 g2e_h3 g2e_qwen21)
add_dependencies(g2e_core flashinfer_gaudi_kernels)

# ---- text: tokenizer + chat template (vendored llama.cpp unicode/json/jinja, MIT) ----
file(GLOB G2E_JINJA_SOURCES third_party/llama/jinja/*.cpp)
add_library(g2e_text STATIC src/tokenizer.cpp third_party/llama/unicode.cpp third_party/llama/unicode-data.cpp
            third_party/llama/json.cpp third_party/llama/common_unicode.cpp ${G2E_JINJA_SOURCES})
target_include_directories(g2e_text PUBLIC include third_party PRIVATE third_party/llama)

# ---- Shared OpenAI HTTP frontend & isolated per-model server backends ----
add_library(g2e_server_frontend STATIC
    apps/server/frontend.cpp
    src/qwen3_parser.cpp
    src/inkling_parser.cpp
    src/mistral_parser.cpp
    src/muse_parser.cpp
    third_party/httplib/httplib.cpp)
target_include_directories(g2e_server_frontend PUBLIC apps third_party)
target_link_libraries(g2e_server_frontend PUBLIC g2e_base g2e_text)

add_library(g2e_srv_qwen35 STATIC apps/server/backend_qwen35.cpp)
target_link_libraries(g2e_srv_qwen35 PUBLIC g2e_qwen35 g2e_server_frontend)

add_library(g2e_srv_qwen4_moe STATIC apps/server/backend_qwen4_moe.cpp)
target_link_libraries(g2e_srv_qwen4_moe PUBLIC g2e_qwen4_moe g2e_server_frontend)

add_library(g2e_srv_qwen4_exp STATIC apps/server/backend_qwen4_exp.cpp)
target_link_libraries(g2e_srv_qwen4_exp PUBLIC g2e_qwen4_exp g2e_server_frontend)

add_library(g2e_srv_inkling2 STATIC apps/server/backend_inkling2.cpp)
target_link_libraries(g2e_srv_inkling2 PUBLIC g2e_inkling2 g2e_server_frontend)

add_library(g2e_srv_mistral5 STATIC apps/server/backend_mistral5.cpp)
target_link_libraries(g2e_srv_mistral5 PUBLIC g2e_mistral5 g2e_server_frontend)

add_library(g2e_srv_muse15 STATIC apps/server/backend_muse15.cpp)
target_link_libraries(g2e_srv_muse15 PUBLIC g2e_muse15 g2e_server_frontend)
target_compile_definitions(g2e_srv_muse15 PRIVATE G2E_TPC_OBJ_DIR="$<TARGET_FILE_DIR:flashinfer_gaudi_kernels>")
target_compile_options(g2e_srv_muse15 PRIVATE -Wall -Wextra)

# Dedicated isolated model servers: each links ONLY its own engine + its own TPC .so library.
add_executable(g2e_qwen35_server apps/g2e_qwen35_server.cpp)
target_link_libraries(g2e_qwen35_server PRIVATE g2e_srv_qwen35)
target_compile_definitions(g2e_qwen35_server PRIVATE G2E_TPC_LIB="$<TARGET_FILE:g2e_tpc_qwen35>")
add_dependencies(g2e_qwen35_server g2e_tpc_qwen35 g2e_tpc_qwen35_objs)

add_executable(g2e_qwen4_moe_server apps/g2e_qwen4_moe_server.cpp)
target_link_libraries(g2e_qwen4_moe_server PRIVATE g2e_srv_qwen4_moe)
target_compile_definitions(g2e_qwen4_moe_server PRIVATE G2E_TPC_LIB="$<TARGET_FILE:g2e_tpc_qwen4_moe>")
add_dependencies(g2e_qwen4_moe_server g2e_tpc_qwen4_moe g2e_tpc_qwen4_moe_objs)

add_executable(g2e_qwen4_exp_server apps/g2e_qwen4_exp_server.cpp)
target_link_libraries(g2e_qwen4_exp_server PRIVATE g2e_srv_qwen4_exp)
target_compile_definitions(g2e_qwen4_exp_server PRIVATE G2E_TPC_LIB="$<TARGET_FILE:g2e_tpc_qwen4_exp>")
add_dependencies(g2e_qwen4_exp_server g2e_tpc_qwen4_exp g2e_tpc_qwen4_exp_objs)

add_executable(g2e_inkling2_server apps/g2e_inkling2_server.cpp)
target_link_libraries(g2e_inkling2_server PRIVATE g2e_srv_inkling2)
target_compile_definitions(g2e_inkling2_server PRIVATE G2E_TPC_LIB="$<TARGET_FILE:g2e_tpc_inkling>")
add_dependencies(g2e_inkling2_server g2e_tpc_inkling g2e_tpc_inkling_objs)

add_executable(g2e_mistral5_server apps/g2e_mistral5_server.cpp)
target_link_libraries(g2e_mistral5_server PRIVATE g2e_srv_mistral5)
target_compile_definitions(g2e_mistral5_server PRIVATE G2E_TPC_LIB="$<TARGET_FILE:g2e_tpc_mistral5>")
add_dependencies(g2e_mistral5_server g2e_tpc_mistral5 g2e_tpc_mistral5_objs)

add_executable(g2e_muse15_server apps/g2e_muse15_server.cpp)
target_link_libraries(g2e_muse15_server PRIVATE g2e_srv_muse15)
add_dependencies(g2e_muse15_server g2e_tpc_muse15_objs)

# Backwards-compatible auto-dispatching server wrapper (probes .g2w header and loads that model's isolated TPC .so).
add_executable(g2e_server apps/g2e_server.cpp)
target_link_libraries(g2e_server PRIVATE g2e_srv_qwen35 g2e_srv_qwen4_moe g2e_srv_qwen4_exp g2e_srv_inkling2 g2e_srv_mistral5)
target_compile_definitions(g2e_server PRIVATE
    G2E_TPC_LIB_QWEN35="$<TARGET_FILE:g2e_tpc_qwen35>"
    G2E_TPC_LIB_QWEN4_MOE="$<TARGET_FILE:g2e_tpc_qwen4_moe>"
    G2E_TPC_LIB_QWEN4_EXP="$<TARGET_FILE:g2e_tpc_qwen4_exp>"
    G2E_TPC_LIB_INKLING="$<TARGET_FILE:g2e_tpc_inkling>"
    G2E_TPC_LIB_MISTRAL5="$<TARGET_FILE:g2e_tpc_mistral5>")
add_dependencies(g2e_server
    g2e_tpc_qwen35 g2e_tpc_qwen35_objs
    g2e_tpc_qwen4_moe g2e_tpc_qwen4_moe_objs
    g2e_tpc_qwen4_exp g2e_tpc_qwen4_exp_objs
    g2e_tpc_inkling g2e_tpc_inkling_objs
    g2e_tpc_mistral5 g2e_tpc_mistral5_objs)

# ---- Isolated private Qwen4 Direct-SCAL (Native FP8 / BF16) backend (opt-in, zero cross-model coupling) ----
option(G2E_BUILD_QWEN4_DIRECT "Build isolated private Qwen4 Direct-SCAL (FP8/BF16) backend" ON)
set(G2E_QWEN4_DIRECT_ROOT "${CMAKE_SOURCE_DIR}/third_party/qwen4_direct")
if(G2E_BUILD_QWEN4_DIRECT AND EXISTS "${G2E_QWEN4_DIRECT_ROOT}/direct/qwen4_model.cpp")
    find_package(OpenMP QUIET)
    set(Q4D_RUNTIME_DIR "${G2E_QWEN4_DIRECT_ROOT}/runtime")
    set(Q4D_DIRECT_DIR  "${G2E_QWEN4_DIRECT_ROOT}/direct")
    set(Q4D_TP_DIR      "${Q4D_RUNTIME_DIR}/third_party")

    add_library(g2e_qwen4_direct_rt STATIC
        "${Q4D_RUNTIME_DIR}/direct_runtime.cpp"
        "${Q4D_RUNTIME_DIR}/ep4w_loader.cpp")
    target_compile_definitions(g2e_qwen4_direct_rt PUBLIC
        QWEN4_BF16_DEFAULT_ROOT="${G2E_QWEN4_DIRECT_ROOT}")
    target_include_directories(g2e_qwen4_direct_rt PUBLIC
        "${Q4D_DIRECT_DIR}"
        "${Q4D_RUNTIME_DIR}")
    target_include_directories(g2e_qwen4_direct_rt SYSTEM PRIVATE
        "${Q4D_TP_DIR}"
        "${Q4D_TP_DIR}/gaudi2_direct/hcl"
        "${Q4D_TP_DIR}/gaudi2_direct/synapseai-core"
        ${G2E_SYSTEM_INCLUDES})
    target_link_directories(g2e_qwen4_direct_rt PUBLIC /usr/lib/habanalabs)
    target_link_libraries(g2e_qwen4_direct_rt PUBLIC
        SynapseAI::SynapseAI scal hl-thunk Threads::Threads ${CMAKE_DL_LIBS})
    target_link_options(g2e_qwen4_direct_rt PUBLIC "-Wl,-rpath,/usr/lib/habanalabs")
    if(OpenMP_CXX_FOUND)
        target_link_libraries(g2e_qwen4_direct_rt PUBLIC OpenMP::OpenMP_CXX)
    endif()
    target_compile_options(g2e_qwen4_direct_rt PRIVATE -O3 -fno-omit-frame-pointer -Wall -Wextra -Wno-unused-parameter)

    add_library(g2e_qwen4_direct STATIC
        "${Q4D_DIRECT_DIR}/qwen4_model.cpp"
        "${Q4D_DIRECT_DIR}/dflash2_drafter.cpp")
    target_link_libraries(g2e_qwen4_direct PUBLIC g2e_qwen4_direct_rt)
    target_compile_options(g2e_qwen4_direct PRIVATE -O3 -march=native -Wall -Wextra -Wno-unused-parameter)

    add_library(g2e_srv_qwen4_direct STATIC apps/server/backend_qwen4_direct.cpp)
    target_compile_definitions(g2e_srv_qwen4_direct PUBLIC
        G2E_HAVE_QWEN4_DIRECT=1
        G2E_QWEN4_DIRECT_ROOT="${G2E_QWEN4_DIRECT_ROOT}")
    target_link_libraries(g2e_srv_qwen4_direct PUBLIC g2e_qwen4_direct g2e_server_frontend)
    target_compile_options(g2e_srv_qwen4_direct PRIVATE -O3 -march=native -Wall -Wextra -Wno-unused-parameter)

    add_executable(g2e_qwen4_direct_server apps/g2e_qwen4_direct_server.cpp)
    target_link_libraries(g2e_qwen4_direct_server PRIVATE g2e_srv_qwen4_direct)

    add_executable(g2e_qwen4_direct_dump_mme "${Q4D_DIRECT_DIR}/dump_qwen4_mme_descs.cpp")
    target_link_libraries(g2e_qwen4_direct_dump_mme PRIVATE g2e_qwen4_direct_rt)

    target_link_libraries(g2e_server PRIVATE g2e_srv_qwen4_direct)
endif()

# ---- MiniMax-H3 native audio-video generation CLI & OpenAI/ComfyUI server ----
add_executable(g2e_h3_cli apps/g2e_h3_cli.cpp src/h3_pipeline.cpp)
target_include_directories(g2e_h3_cli PRIVATE third_party)
target_link_libraries(g2e_h3_cli PRIVATE g2e_h3 g2e_text)
target_compile_definitions(g2e_h3_cli PRIVATE G2E_TPC_LIB="$<TARGET_FILE:g2e_tpc_h3>")
add_dependencies(g2e_h3_cli g2e_tpc_h3 g2e_tpc_h3_objs)

add_executable(g2e_h3_server apps/g2e_h3_server.cpp src/h3_pipeline.cpp third_party/httplib/httplib.cpp)
target_include_directories(g2e_h3_server PRIVATE third_party)
target_link_libraries(g2e_h3_server PRIVATE g2e_h3 g2e_text)
target_compile_definitions(g2e_h3_server PRIVATE G2E_TPC_LIB="$<TARGET_FILE:g2e_tpc_h3>")
add_dependencies(g2e_h3_server g2e_tpc_h3 g2e_tpc_h3_objs)

# ---- Qwen-Image-2.1-Turbo native T2I / Image-Edit verification & OpenAI/ComfyUI server ----

add_executable(g2e_qwen21_server apps/g2e_qwen21_server.cpp src/qwen21_pipeline.cpp third_party/httplib/httplib.cpp)
target_include_directories(g2e_qwen21_server PRIVATE third_party)
target_link_libraries(g2e_qwen21_server PRIVATE g2e_qwen21 g2e_text)
target_compile_definitions(g2e_qwen21_server PRIVATE G2E_TPC_LIB="$<TARGET_FILE:g2e_tpc_h3>")
add_dependencies(g2e_qwen21_server g2e_tpc_h3 g2e_tpc_h3_objs)

# ---- MiniMax-H3-Image native 6-step PDD T2I / Multi-Ref Edit verification & HTTP server ----

add_executable(g2e_h3_image_server apps/g2e_h3_image_server.cpp src/h3_image_pipeline.cpp third_party/httplib/httplib.cpp)
target_include_directories(g2e_h3_image_server PRIVATE third_party)
target_link_libraries(g2e_h3_image_server PRIVATE g2e_h3 g2e_text)
target_compile_definitions(g2e_h3_image_server PRIVATE G2E_TPC_LIB="$<TARGET_FILE:g2e_tpc_h3>")
add_dependencies(g2e_h3_image_server g2e_tpc_h3 g2e_tpc_h3_objs)

# ---- Inkling-2-Mini correctness / speed test ----
add_executable(inkling2_test apps/inkling2_test.cpp)
target_link_libraries(inkling2_test PRIVATE g2e_core)

add_executable(ink_direct_tool apps/ink_direct_tool.cpp)
target_link_libraries(ink_direct_tool PRIVATE g2e_core)

add_executable(inkling_vision_test apps/inkling_vision_test.cpp)
target_link_libraries(inkling_vision_test PRIVATE g2e_core)

add_executable(ink_kernel_test apps/ink_kernel_test.cpp)
target_link_libraries(ink_kernel_test PRIVATE g2e_core)

# ---- NemoChonk Nano Pixtral vision parity test ----
add_executable(nemochonk_vision_test apps/nemochonk_vision_test.cpp)
target_link_libraries(nemochonk_vision_test PRIVATE g2e_nemochonk_vision)
target_include_directories(nemochonk_vision_test PRIVATE third_party)
target_compile_options(nemochonk_vision_test PRIVATE -Wall -Wextra)

# ---- Muse-Glimmer-1.5-30B isolated unit test, parity & benchmark ----
add_executable(g2e_test_muse15 tests/test_muse15.cpp)
target_include_directories(g2e_test_muse15 PRIVATE third_party)
target_link_libraries(g2e_test_muse15 PRIVATE g2e_muse15 g2e_text)
target_compile_definitions(g2e_test_muse15 PRIVATE G2E_TPC_OBJ_DIR="$<TARGET_FILE_DIR:flashinfer_gaudi_kernels>")
target_compile_options(g2e_test_muse15 PRIVATE -Wall -Wextra)
add_dependencies(g2e_test_muse15 g2e_tpc_muse15_objs)

if(EXISTS "${CMAKE_SOURCE_DIR}/apps/muse15_accuracy_test.cpp")
  find_package(ZLIB QUIET)
  add_executable(muse15_accuracy_test apps/muse15_accuracy_test.cpp)
  target_include_directories(muse15_accuracy_test PRIVATE third_party)
  target_link_libraries(muse15_accuracy_test PRIVATE g2e_muse15 g2e_text)
  target_compile_definitions(muse15_accuracy_test PRIVATE G2E_TPC_OBJ_DIR="$<TARGET_FILE_DIR:flashinfer_gaudi_kernels>")
  target_compile_options(muse15_accuracy_test PRIVATE -Wall -Wextra)
  if(ZLIB_FOUND)
    target_link_libraries(muse15_accuracy_test PRIVATE ZLIB::ZLIB)
  endif()
  add_dependencies(muse15_accuracy_test g2e_tpc_muse15_objs)
endif()

# ---- Muse-Glimmer-1.5-30B vision & canonical video parity tests ----
if(EXISTS "${CMAKE_SOURCE_DIR}/apps/muse_vision_test.cpp")
  add_executable(muse_vision_test apps/muse_vision_test.cpp)
  target_link_libraries(muse_vision_test PRIVATE g2e_muse15 g2e_text)
  target_include_directories(muse_vision_test PRIVATE third_party)
  target_compile_definitions(muse_vision_test PRIVATE G2E_TPC_OBJ_DIR="$<TARGET_FILE_DIR:flashinfer_gaudi_kernels>")
  target_compile_options(muse_vision_test PRIVATE -Wall -Wextra)
  add_dependencies(muse_vision_test g2e_tpc_muse15_objs)
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/apps/muse_video_test.cpp")
  add_executable(muse_video_test apps/muse_video_test.cpp)
  target_link_libraries(muse_video_test PRIVATE g2e_muse_vision g2e_text)
  target_include_directories(muse_video_test PRIVATE third_party apps)
  target_compile_options(muse_video_test PRIVATE -Wall -Wextra)
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/apps/muse_parser_test.cpp")
  add_executable(muse_parser_test apps/muse_parser_test.cpp src/muse_parser.cpp src/qwen3_parser.cpp)
  target_link_libraries(muse_parser_test PRIVATE g2e_text)
  target_include_directories(muse_parser_test PRIVATE include third_party)
  target_compile_options(muse_parser_test PRIVATE -Wall -Wextra)
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/apps/muse_verify_unit_test.cpp")
  add_executable(muse_verify_unit_test apps/muse_verify_unit_test.cpp)
  target_link_libraries(muse_verify_unit_test PRIVATE g2e_server_frontend)
  target_include_directories(muse_verify_unit_test PRIVATE include apps third_party)
  target_compile_options(muse_verify_unit_test PRIVATE -Wall -Wextra)
endif()
