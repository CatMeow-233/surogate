# Fork-owned native wiring. csrc/CMakeLists.txt includes this file once, from
# the fork's two-line hook after the surogate-common link libraries; every other
# fork native change is made here or under fork/native, never in csrc/.
get_filename_component(SUROGATE_FORK_NATIVE_DIR "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
include("${CMAKE_CURRENT_LIST_DIR}/training_openmp.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/cpu_step_kernels.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/flash_intgrid.cmake")   # T115

# The fork include root stays PRIVATE so that consumers of surogate-common do
# not pick it up; only targets that compile fork code get it. Fork sources that
# upstream code calls (T3's expert weight gradients, T14/T15's host loops of the
# cpu_training step, T21's CPU AdamW checkpoint state, T24's NVFP4 Four Over Six
# kernels, T34-T37's FP8 frozen-weight operands, T71's tail-bucket KD row pass) are compiled into the library, so the fork tests link against the code
# production runs.
function(surogate_fork_configure_common target)
    surogate_enable_training_openmp(${target})
    target_include_directories(${target} PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")
    target_sources(${target} PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/src/moe_weight_grad.cpp")
    target_sources(${target} PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/src/cpu_adamw_checkpoint.cpp")
    target_sources(${target} PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/src/nvfp4_4o6.cu")   # T24: the 4/6 kernels
    # T34-T37: FP8 operands of frozen weights (amax store, direct QLoRA kernels, CompiledExecutor members)
    target_sources(${target} PRIVATE
        "${SUROGATE_FORK_NATIVE_DIR}/src/fp8_frozen_weights.cpp"
        "${SUROGATE_FORK_NATIVE_DIR}/src/fp8_frozen_direct.cu"
        "${SUROGATE_FORK_NATIVE_DIR}/src/fp8_frozen_dispatch.cpp")
    target_sources(${target} PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/src/kd_tail_bucket.cu")   # T71: the tail-bucket row pass
    # T97: the stream-K training NVFP4 GEMM and SUROGATE_FORK_FP4_SCHED (matmul_cutlass_fp4_sm120.cu calls both)
    target_sources(${target} PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/src/nvfp4_sm120_streamk.cu")
    target_sources(${target} PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/src/gdn_varlen.cpp")   # T102: varlen gated delta rule
    target_sources(${target} PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/src/frozen_base_storage.cpp")   # T113/T114: resident quantized frozen base
    target_sources(${target} PRIVATE   # T107-T109: LM-head pass planning and the graph-safe compaction kernels
        "${SUROGATE_FORK_NATIVE_DIR}/src/lmhead_passes.cpp"
        "${SUROGATE_FORK_NATIVE_DIR}/src/lmhead_dispatch.cpp"
        "${SUROGATE_FORK_NATIVE_DIR}/src/lmhead_passes.cu")
    target_sources(${target} PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/src/keep_attention_dispatch.cpp")   # T117: kept att/lse
    target_sources(${target} PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/src/keep_gemm_dispatch.cpp")   # T130: kept projection outputs
    target_sources(${target} PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/src/fp8_trainable_images.cpp")   # T135: trainable FP8 images
    target_sources(${target} PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/src/wgrad_lane.cpp")   # T147: the wgrad lane
    target_sources(${target} PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/src/gdn_keep_dispatch.cpp")   # T133: kept GDN o, H, VNew
    target_sources(${target} PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/src/moe_lean_saves_dispatch.cpp")   # T132: MoE X/A rematerialized
    # T110: per-tensor FP8 GEMM on the unit-scale block-scaled instruction (kernels.cpp's dispatcher calls it)
    target_sources(${target} PRIVATE
        "${SUROGATE_FORK_NATIVE_DIR}/src/fp8_bs_gemm.cu"
        "${SUROGATE_FORK_NATIVE_DIR}/src/fp8_bs_dispatch.cpp")
    # T112: frozen routed experts on the same instruction (the gate_up/down forwards call it)
    target_sources(${target} PRIVATE
        "${SUROGATE_FORK_NATIVE_DIR}/src/moe_fp8_bs_gemm.cu"
        "${SUROGATE_FORK_NATIVE_DIR}/src/moe_fp8_bs_dispatch.cpp")
    # T151: frozen expert input gradients on the T112 kernel (the gate_up/down backward call it)
    target_sources(${target} PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/src/moe_fp8_dgrad_dispatch.cpp")
    # T121-T123: resident block gradients, the pipelined CPU update and the norms taken during the last backward
    target_sources(${target} PRIVATE
        "${SUROGATE_FORK_NATIVE_DIR}/src/cpu_grad_resident.cu"
        "${SUROGATE_FORK_NATIVE_DIR}/src/cpu_grad_store_fork.cpp"
        "${SUROGATE_FORK_NATIVE_DIR}/src/cpu_step_pipeline.cpp"
        "${SUROGATE_FORK_NATIVE_DIR}/src/cpu_step_slot.cpp"
        "${SUROGATE_FORK_NATIVE_DIR}/src/cpu_norm_partials.cpp")
    # T137: the split embedding update and its row gather
    target_sources(${target} PRIVATE
        "${SUROGATE_FORK_NATIVE_DIR}/src/cpu_embed_split.cpp"
        "${SUROGATE_FORK_NATIVE_DIR}/src/cpu_embed_split.cu")
    # T138: the device-resident AdamW moments of the first blocks (protocol and kernel)
    target_sources(${target} PRIVATE
        "${SUROGATE_FORK_NATIVE_DIR}/src/cpu_resident_state.cpp"
        "${SUROGATE_FORK_NATIVE_DIR}/src/cpu_resident_state.cu")
    surogate_fork_add_cpu_step_kernels(${target})
    # T115: the integer-grid dQ backward of FA2 varlen (static library plus the backend source)
    surogate_fork_add_flash_intgrid(${target})
endfunction()

# The test targets are defined after the hook, so they are attached once the
# csrc directory has been processed (cmake_language(DEFER) needs CMake 3.19).
# The fork's test cases live in fork/native/tests and join the upstream test
# executables, so ctest and --list-tests see the same names as before.
function(_surogate_fork_attach_tests)
    if(TARGET integration-tests)
        target_include_directories(integration-tests PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")
        target_sources(integration-tests PRIVATE
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-moe-grouped-gemm.cu"
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-lora-fused-dx.cu"
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-fp8-quant.cpp"
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-nvfp4-4o6.cu"
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-adamw8-sr.cu"
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-kd-tail-bucket.cu"
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-lmhead-passes.cu"
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-flash-intgrid.cu"   # T115
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-embed-split.cu"     # T137
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-wgrad-lane.cpp"     # T147
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-resident-state.cu"  # T138
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-moe-fp8-dgrad.cpp"  # T151
        )
    endif()
    if(TARGET dsl-run-state-tests)
        target_include_directories(dsl-run-state-tests PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")
        target_sources(dsl-run-state-tests PRIVATE
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-dispatch-pp-host-copy.cpp"
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-tied-lm-head.cpp"
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-doc-mask-staging.cpp"
        )
    endif()
endfunction()
cmake_language(DEFER DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" CALL _surogate_fork_attach_tests)

# The training extension module (_surogate, PYTHON_BINDING builds) is defined after the hook too.
# py_train.cpp's train_step_graphed includes two header-only fork files, surogate_fork/doc_mask_staging.h
# (T17) and surogate_fork/full_step_warmup.h (T20), so the module needs only the fork include root
# (PRIVATE, like surogate-common's).
function(_surogate_fork_attach_binding)
    if(TARGET _surogate)
        target_include_directories(_surogate PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")
    endif()
endfunction()
cmake_language(DEFER DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" CALL _surogate_fork_attach_binding)

# T58's GPU checks and bench (serve tests and benches only). Upstream's sinfer_linear_ggml_k_test
# compares every decode width of a K-quant projection with one 300-column launch bit for bit and
# the fused SwiGLU with the unfused projections; ctest runs it again with the column kernels taking
# every K-quant batch of 2..8 columns at every row count, once per kernel, and once more with four
# rows to a block. sinfer_ggml_columns_bench (bench/ggml-columns, run.sh there) copies
# sinfer_ggml_qkv_quant_bench's include directories, options and libraries and lands beside it.
function(_surogate_fork_attach_ggml_columns)
    if(TARGET sinfer_linear_ggml_k_test)
        set(_all "SUROGATE_SERVE_GGML_DECODE_COLUMNS_MAX=8;SUROGATE_SERVE_GGML_DECODE_COLUMNS_MIN_ROWS=0")
        add_test(NAME sinfer_linear_ggml_k_columns_lean_test COMMAND sinfer_linear_ggml_k_test)
        add_test(NAME sinfer_linear_ggml_k_columns_plain_test COMMAND sinfer_linear_ggml_k_test)
        add_test(NAME sinfer_linear_ggml_k_columns_lean_rows4_test COMMAND sinfer_linear_ggml_k_test)
        set_tests_properties(sinfer_linear_ggml_k_columns_lean_test sinfer_linear_ggml_k_columns_plain_test
            sinfer_linear_ggml_k_columns_lean_rows4_test PROPERTIES SKIP_RETURN_CODE 77
            # Without gen_fixture.py's files only the zero-weight cases run, whose outputs are zero
            # whatever column a lane computes: such a run must fail, not pass.
            FAIL_REGULAR_EXPRESSION "Only built-in zero-weight cases ran")
        set_tests_properties(sinfer_linear_ggml_k_columns_lean_test PROPERTIES
            ENVIRONMENT "SUROGATE_SERVE_GGML_DECODE_COLUMNS=1;${_all}")
        set_tests_properties(sinfer_linear_ggml_k_columns_plain_test PROPERTIES
            ENVIRONMENT "SUROGATE_SERVE_GGML_DECODE_COLUMNS=2;${_all}")
        set_tests_properties(sinfer_linear_ggml_k_columns_lean_rows4_test PROPERTIES
            ENVIRONMENT "SUROGATE_SERVE_GGML_DECODE_COLUMNS=1;SUROGATE_SERVE_GGML_DECODE_COLUMNS_ROWS_PER_BLOCK=4;${_all}")
        # T82: the one-column launches in blocks of 2, 4 and 8 rows, at 32 and at 48 warps, against
        # the same 300-column reference; the zero-weight-only run fails here too.
        foreach(_rows 2 4 8 2w48 4w48 8w48)
            add_test(NAME sinfer_linear_ggml_k_rows${_rows}_test COMMAND sinfer_linear_ggml_k_test)
            string(REGEX REPLACE "w48$" "" _height "${_rows}")
            set(_env "SUROGATE_FORK_GGML_DECODE_ROWS=${_height}")
            if(_rows MATCHES "w48$")
                list(APPEND _env "SUROGATE_FORK_GGML_DECODE_ROWS_WARPS=48")
            endif()
            set_tests_properties(sinfer_linear_ggml_k_rows${_rows}_test PROPERTIES SKIP_RETURN_CODE 77
                FAIL_REGULAR_EXPRESSION "Only built-in zero-weight cases ran" ENVIRONMENT "${_env}")
        endforeach()
    endif()
    if(TARGET sinfer_ggml_qkv_quant_bench)
        add_executable(sinfer_ggml_columns_bench EXCLUDE_FROM_ALL
            "${SUROGATE_FORK_NATIVE_DIR}/bench/ggml-columns/ggml_columns_bench.cu")
        foreach(property INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS LINK_LIBRARIES
                         CUDA_ARCHITECTURES)
            get_target_property(value sinfer_ggml_qkv_quant_bench ${property})
            if(value)
                set_property(TARGET sinfer_ggml_columns_bench PROPERTY ${property} "${value}")
            endif()
        endforeach()
        target_include_directories(sinfer_ggml_columns_bench PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")
        get_target_property(bench_dir sinfer_ggml_qkv_quant_bench BINARY_DIR)
        set_target_properties(sinfer_ggml_columns_bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${bench_dir}")
    endif()
endfunction()

# The serve engine's op library is defined after the hook too, inside if(SUROGATE_BUILD_SERVE), and
# exists only in a serve build. T16: the small-T decode units of the GQA shapes the fork registers in
# csrc/src/serve/ops/kernel/gqa_attention_geometry.cuh join sinfer_ops beside upstream's, and the
# fork include root gives its wrapper and prompt launcher surogate_fork/gqa_fork_shapes.h. Without
# them a serve build fails: the registry declares each unit extern (an undefined reference at link)
# and the two sources include the header. T46: the NVFP4 plans of linear_add, attn_input_proj and
# gdn_input_proj include surogate_fork/nvfp4_generic_gemv_fused.h and call the launchers of
# serve/nvfp4_generic_gemv_fused.cu, which joins sinfer_ops the same way.
function(_surogate_fork_attach_serve)
    if(TARGET sinfer_ops)
        target_include_directories(sinfer_ops PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")
        target_sources(sinfer_ops PRIVATE
            "${SUROGATE_FORK_NATIVE_DIR}/serve/gqa_attention_decode_gqa128_32q8.cu"
            "${SUROGATE_FORK_NATIVE_DIR}/serve/gqa_attention_decode_gqa128_40q8.cu"
            "${SUROGATE_FORK_NATIVE_DIR}/serve/gqa_attention_decode_gqa128_32q32.cu"
            # T62, T63: GGUF decode launch fusion; ggml_dispatch.cpp and ggml_swiglu.cu call it.
            "${SUROGATE_FORK_NATIVE_DIR}/serve/ggml/ggml_decode_fusion.cu"
            # T58: the weight-once K-quant column kernels that ggml_linear.cu and ggml_swiglu.cu call.
            "${SUROGATE_FORK_NATIVE_DIR}/serve/ggml_dense_columns.cu"
            "${SUROGATE_FORK_NATIVE_DIR}/serve/ggml_swiglu_columns.cu"
            # T82: one-column K-quant decode in blocks of several rows (T58's hook calls it).
            "${SUROGATE_FORK_NATIVE_DIR}/serve/ggml_decode_rows.cu"
            # T89: the dependent-launch twins that rmsnorm.cu, ggml_q8_1.cu, ggml_linear.cu and
            # ggml_swiglu.cu call (and ggml_decode_fusion.cu's switch).
            "${SUROGATE_FORK_NATIVE_DIR}/serve/decode_pdl.cu"
            # T145: the switch and counters of the one-token NVFP4 GEMV dependent launches; the twins
            # are templates (surogate_fork/nvfp4_decode_pdl.cuh) that six upstream NVFP4 decode TUs
            # instantiate and call.
            "${SUROGATE_FORK_NATIVE_DIR}/serve/nvfp4_decode_pdl.cu"
        )
        # T46: the one-token NVFP4 GEMV that the linear_add, attn_input_proj and gdn_input_proj
        # plans call for generic shapes under SUROGATE_SERVE_NVFP4_GENERIC_GEMV_FUSED=1 (an
        # undefined reference at link without it).
        target_sources(sinfer_ops PRIVATE
            "${SUROGATE_FORK_NATIVE_DIR}/serve/nvfp4_generic_gemv_fused.cu")
        # T144: the two-strip twin of the fused Gated DeltaNet prefill kernel that chunked/launch.cu
        # calls under SUROGATE_FORK_SERVE_GDN_FUSED_STRIPS=2 (an undefined reference at link without it).
        target_sources(sinfer_ops PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/serve/gdn_fused_strips.cu")
    endif()
    # T141: the stream-K twin of the sm_12x block-scaled FP8 GEMM's 128-token tile, which fp8_block_sm120_gemm.cu
    # calls under SUROGATE_FORK_SERVE_FP8BS_STREAMK (an undefined reference at link without it), and the fork
    # include root for the header that unit includes. Without sm_12x targets the archive is upstream's stub, which
    # includes neither.
    if(TARGET sinfer_fp8_block_sm120 AND SUROGATE_SERVE_FP4_ARCHS)
        target_include_directories(sinfer_fp8_block_sm120 PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")
        target_sources(sinfer_fp8_block_sm120 PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/serve/fp8bs_streamk_wide.cu")
    endif()
    # T146: the fused-MoE chain's switch, fold hand-off and counters. trtllm_moe.cu and the vendored
    # cutlass_fused_moe_kernels.cuh (through surogate_fork/trtllm_moe_fold.cuh) include fork headers
    # and call it; only the real (sm_12x) library has them, the stub build has neither. The include
    # root goes to the three sources that use it, not to the target: on the target it would change the
    # command of every grouped-GEMM instantiation and rebuild them all (6-8 GB of host memory each).
    if(TARGET sinfer_trtllm_moe AND SINFER_TRTLLM_MOE_REAL)
        target_sources(sinfer_trtllm_moe PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/serve/trtllm_moe_chain.cu")
        set_property(SOURCE
            "${CMAKE_CURRENT_SOURCE_DIR}/src/serve/ops/sparse_moe/trtllm/trtllm_moe.cu"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/third_party/trtllm_moe/fused_moe/cutlass_backend/cutlass_fused_moe_instantiation.cu"
            "${SUROGATE_FORK_NATIVE_DIR}/serve/trtllm_moe_chain.cu"
            APPEND PROPERTY INCLUDE_DIRECTORIES "${SUROGATE_FORK_NATIVE_DIR}/include")
    endif()
    # sinfer_engine compiles the serve files that include fork headers: registry.cpp, the family
    # runtime headers the variant TUs instantiate and decoder_state.cpp (T66-T68; program.h also
    # includes T43's header-only constraint_stage.h), and residual_policy.h and
    # text_context_impl.h, which open T63's norm windows. T42's sampler_fp32.cuh and
    # sampler_fp32_speculative.cuh are included by ops/launcher sources of sinfer_ops, above.
    if(TARGET sinfer_engine)
        target_include_directories(sinfer_engine PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")
    endif()
    # T153: artifact/binder.cpp (sinfer_artifact) includes surogate_fork/offload_guard.h, the tied-head guard of
    # --offload-embeddings that Binder::set_offload calls.
    if(TARGET sinfer_artifact)
        target_include_directories(sinfer_artifact PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")
    endif()
    _surogate_fork_attach_ggml_columns()
    # T42's GPU case (serve tests only): upstream's speculative-round test, whose wide and nucleus distribution cases
    # run speculative_accept_wide_kernel, once more with the fork's FP32 kernel (its unset run is upstream's entry).
    if(TARGET sinfer_speculative_round_test)
        add_test(NAME sinfer_speculative_round_sampler_fp32_test COMMAND sinfer_speculative_round_test)
        set_tests_properties(sinfer_speculative_round_sampler_fp32_test PROPERTIES
            SKIP_RETURN_CODE 77 ENVIRONMENT "SUROGATE_SERVE_SAMPLER_FP32=1")
        # Upstream's cases stop at 4099 tokens, below the multi-chunk boundary rescan (vocabularies past 65,536).
        # sinfer_sampler_fp32_wide_test (tests/test-fork-sampler-fp32.cu) runs the device functions at 128,256 and
        # 151,936 tokens and the public sample() on a 151,936-token row; it copies the upstream test's include
        # directories, options and libraries, lands beside it and joins serve-tests. ctest runs it with the switch
        # at 0 and at 1.
        add_executable(sinfer_sampler_fp32_wide_test EXCLUDE_FROM_ALL
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-sampler-fp32.cu")
        foreach(property INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS LINK_LIBRARIES)
            get_target_property(value sinfer_speculative_round_test ${property})
            if(value)
                set_property(TARGET sinfer_sampler_fp32_wide_test PROPERTY ${property} "${value}")
            endif()
        endforeach()
        target_include_directories(sinfer_sampler_fp32_wide_test PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")
        get_target_property(test_dir sinfer_speculative_round_test BINARY_DIR)
        set_target_properties(sinfer_sampler_fp32_wide_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${test_dir}")
        if(TARGET serve-tests)
            add_dependencies(serve-tests sinfer_sampler_fp32_wide_test)
        endif()
        add_test(NAME sinfer_sampler_fp32_wide_test COMMAND sinfer_sampler_fp32_wide_test)
        add_test(NAME sinfer_sampler_fp32_wide_on_test COMMAND sinfer_sampler_fp32_wide_test)
        set_tests_properties(sinfer_sampler_fp32_wide_test sinfer_sampler_fp32_wide_on_test PROPERTIES
            SKIP_RETURN_CODE 77 TIMEOUT 300)
        set_tests_properties(sinfer_sampler_fp32_wide_test PROPERTIES ENVIRONMENT "SUROGATE_SERVE_SAMPLER_FP32=0")
        set_tests_properties(sinfer_sampler_fp32_wide_on_test PROPERTIES ENVIRONMENT "SUROGATE_SERVE_SAMPLER_FP32=1")
        # T127, T128 (tests/test-fork-sampler-bounded.cu): the bounded top-128 route and the split-row draw against
        # upstream's route on 262,144- and 151,936-token rows, bit for bit; switches unset, with T42 on, and with both
        # switches on (through the launcher hooks). Same include directories, options and libraries as T42's.
        add_executable(sinfer_sampler_bounded_test EXCLUDE_FROM_ALL
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-sampler-bounded.cu")
        foreach(property INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS LINK_LIBRARIES)
            get_target_property(value sinfer_speculative_round_test ${property})
            if(value)
                set_property(TARGET sinfer_sampler_bounded_test PROPERTY ${property} "${value}")
            endif()
        endforeach()
        target_include_directories(sinfer_sampler_bounded_test PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")
        set_target_properties(sinfer_sampler_bounded_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${test_dir}")
        if(TARGET serve-tests)
            add_dependencies(serve-tests sinfer_sampler_bounded_test)
        endif()
        add_test(NAME sinfer_sampler_bounded_test COMMAND sinfer_sampler_bounded_test)
        add_test(NAME sinfer_sampler_bounded_fp32_test COMMAND sinfer_sampler_bounded_test)
        add_test(NAME sinfer_sampler_bounded_on_test COMMAND sinfer_sampler_bounded_test)
        # T148: the same binary with SUROGATE_FORK_SERVE_SORT_TILE=16, so ops::sample() (its reference) sorts the 32
        # columns in two tiles of 16 while the direct route sorts all 32 at once in upstream's layout.
        add_test(NAME sinfer_sampler_sort_tile_test COMMAND sinfer_sampler_bounded_test)
        set_tests_properties(sinfer_sampler_bounded_test sinfer_sampler_bounded_fp32_test
            sinfer_sampler_bounded_on_test sinfer_sampler_sort_tile_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
        set_tests_properties(sinfer_sampler_sort_tile_test PROPERTIES ENVIRONMENT "SUROGATE_FORK_SERVE_SORT_TILE=16")
        set_tests_properties(sinfer_sampler_bounded_fp32_test PROPERTIES ENVIRONMENT "SUROGATE_SERVE_SAMPLER_FP32=1")
        set_tests_properties(sinfer_sampler_bounded_on_test PROPERTIES
            ENVIRONMENT "SUROGATE_SERVE_SAMPLER_BOUNDED=1;SUROGATE_SERVE_SAMPLER_SPLIT_ROW=1")
    endif()
    # T16's GPU cases (serve tests only). Upstream's test_gqa_attention.cpp reads the fork header
    # (its registration contract exempts the KV pair the fork withholds with the switch off), so
    # sinfer_gqa_attention_test gets the fork include directory first. sinfer_gqa_fork_shapes_test
    # compiles that harness with the three fork shapes' cases (tests/test-fork-gqa-shapes.cpp); it
    # copies sinfer_gqa_attention_test's include directories, options and libraries, lands beside
    # it and joins serve-tests. ctest runs it with SUROGATE_SERVE_GQA_FORK_SHAPES=0 and =1, and
    # upstream's own test with =1 (its unset run is upstream's sinfer_gqa_attention_test).
    if(TARGET sinfer_gqa_attention_test)
        target_include_directories(sinfer_gqa_attention_test PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")
        add_executable(sinfer_gqa_fork_shapes_test EXCLUDE_FROM_ALL
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-gqa-shapes.cpp")
        foreach(property INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS LINK_LIBRARIES)
            get_target_property(value sinfer_gqa_attention_test ${property})
            if(value)
                set_property(TARGET sinfer_gqa_fork_shapes_test PROPERTY ${property} "${value}")
            endif()
        endforeach()
        get_target_property(test_dir sinfer_gqa_attention_test BINARY_DIR)
        set_target_properties(sinfer_gqa_fork_shapes_test PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${test_dir}")
        if(TARGET serve-tests)
            add_dependencies(serve-tests sinfer_gqa_fork_shapes_test)
        endif()
        add_test(NAME sinfer_gqa_fork_shapes_test COMMAND sinfer_gqa_fork_shapes_test)
        add_test(NAME sinfer_gqa_fork_shapes_on_test COMMAND sinfer_gqa_fork_shapes_test)
        add_test(NAME sinfer_gqa_attention_fork_shapes_on_test COMMAND sinfer_gqa_attention_test)
        set_tests_properties(sinfer_gqa_fork_shapes_test sinfer_gqa_fork_shapes_on_test
            sinfer_gqa_attention_fork_shapes_on_test PROPERTIES SKIP_RETURN_CODE 77)
        set_tests_properties(sinfer_gqa_fork_shapes_test PROPERTIES
            ENVIRONMENT "SUROGATE_SERVE_GQA_FORK_SHAPES=0")
        set_tests_properties(sinfer_gqa_fork_shapes_on_test sinfer_gqa_attention_fork_shapes_on_test
            PROPERTIES ENVIRONMENT "SUROGATE_SERVE_GQA_FORK_SHAPES=1")
        # T129: upstream's attention cases (prompt, cached and packed prompts, query-batch invariance) once more with
        # the prompt kernel's tiles started longest first.
        add_test(NAME sinfer_gqa_attention_prompt_lpt_test COMMAND sinfer_gqa_attention_test)
        set_tests_properties(sinfer_gqa_attention_prompt_lpt_test PROPERTIES
            SKIP_RETURN_CODE 77 ENVIRONMENT "SUROGATE_SERVE_GQA_PROMPT_ORDER=lpt")
    endif()
    # T144's GPU cases (serve tests only): tests/test-fork-gdn-fused-strips.cpp runs the two-strip twin and upstream's
    # fused kernel on the same inputs and compares out and the end state word for word; it copies
    # sinfer_gated_delta_net_test's include directories, options and libraries and lands beside it. Upstream's own
    # Gated DeltaNet cases run once more on the fused route with the twin (the hook in chunked/launch.cu).
    if(TARGET sinfer_gated_delta_net_test)
        add_executable(sinfer_gdn_fused_strips_test EXCLUDE_FROM_ALL
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-gdn-fused-strips.cpp")
        foreach(property INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS LINK_LIBRARIES)
            get_target_property(value sinfer_gated_delta_net_test ${property})
            if(value)
                set_property(TARGET sinfer_gdn_fused_strips_test PROPERTY ${property} "${value}")
            endif()
        endforeach()
        target_include_directories(sinfer_gdn_fused_strips_test PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")
        get_target_property(test_dir sinfer_gated_delta_net_test BINARY_DIR)
        set_target_properties(sinfer_gdn_fused_strips_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${test_dir}")
        if(TARGET serve-tests)
            add_dependencies(serve-tests sinfer_gdn_fused_strips_test)
        endif()
        add_test(NAME sinfer_gdn_fused_strips_test COMMAND sinfer_gdn_fused_strips_test)
        add_test(NAME sinfer_gated_delta_net_fused_strips_on_test COMMAND sinfer_gated_delta_net_test)
        set_tests_properties(sinfer_gdn_fused_strips_test sinfer_gated_delta_net_fused_strips_on_test PROPERTIES
            SKIP_RETURN_CODE 77 TIMEOUT 600)
        set_tests_properties(sinfer_gated_delta_net_fused_strips_on_test PROPERTIES
            ENVIRONMENT "SUROGATE_SERVE_GDN_PREFILL=fused;SUROGATE_FORK_SERVE_GDN_FUSED_STRIPS=2")
    endif()
    # T141's GPU cases (serve tests only): tests/test-fork-fp8bs-streamk.cpp runs block-scaled FP8 linears of Qwen3-8B
    # prompt shapes eagerly (the stream-K twin where the switch takes the shape), as a graph captured on the same
    # stream (the twin too: the stream holds its workspace) and as a graph captured on a stream that never ran an
    # eager call (upstream's kernel) and compares them; it copies sinfer_linear_fp8_block_test's include
    # directories, options and libraries and lands beside it. ctest runs it with the switch at 0, 1 and force.
    # Upstream's sinfer_linear_fp8_block_test is not run with the switch: its bits are upstream's kernel's, which
    # split tiles do not keep (fork/docs/performance.md, T141).
    if(TARGET sinfer_linear_fp8_block_test)
        add_executable(sinfer_fp8bs_streamk_test EXCLUDE_FROM_ALL
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-fp8bs-streamk.cpp")
        foreach(property INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS LINK_LIBRARIES)
            get_target_property(value sinfer_linear_fp8_block_test ${property})
            if(value)
                set_property(TARGET sinfer_fp8bs_streamk_test PROPERTY ${property} "${value}")
            endif()
        endforeach()
        target_include_directories(sinfer_fp8bs_streamk_test PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")
        get_target_property(test_dir sinfer_linear_fp8_block_test BINARY_DIR)
        set_target_properties(sinfer_fp8bs_streamk_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${test_dir}")
        if(TARGET serve-tests)
            add_dependencies(serve-tests sinfer_fp8bs_streamk_test)
        endif()
        foreach(_setting "0;0" "1;1" "force;force")
            list(GET _setting 0 _name)
            list(GET _setting 1 _value)
            add_test(NAME sinfer_fp8bs_streamk_${_name}_test COMMAND sinfer_fp8bs_streamk_test)
            set_tests_properties(sinfer_fp8bs_streamk_${_name}_test PROPERTIES
                SKIP_RETURN_CODE 77 TIMEOUT 900 ENVIRONMENT "SUROGATE_FORK_SERVE_FP8BS_STREAMK=${_value}")
        endforeach()
    endif()
    # T142's GPU cases (serve tests only): tests/test-fork-prompt-kv-split.cpp runs ops::gqa_attention_cached on
    # e4m3 caches of Qwen3-8B's and Qwen3.5-9B's query groups with the prompt KV split off and on (its test hook) in one
    # process: upstream's bits where the device rule does not split, a float64 bound where it does, the census, and a
    # graph captured at a short history replayed at a long one. It copies sinfer_gqa_long_context_test's include
    # directories, options and libraries and lands beside it.
    if(TARGET sinfer_gqa_long_context_test)
        add_executable(sinfer_prompt_kv_split_test EXCLUDE_FROM_ALL
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-prompt-kv-split.cpp")
        foreach(property INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS LINK_LIBRARIES)
            get_target_property(value sinfer_gqa_long_context_test ${property})
            if(value)
                set_property(TARGET sinfer_prompt_kv_split_test PROPERTY ${property} "${value}")
            endif()
        endforeach()
        target_include_directories(sinfer_prompt_kv_split_test PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")
        get_target_property(test_dir sinfer_gqa_long_context_test BINARY_DIR)
        set_target_properties(sinfer_prompt_kv_split_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${test_dir}")
        if(TARGET serve-tests)
            add_dependencies(serve-tests sinfer_prompt_kv_split_test)
        endif()
        add_test(NAME sinfer_prompt_kv_split_test COMMAND sinfer_prompt_kv_split_test)
        set_tests_properties(sinfer_prompt_kv_split_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
    endif()
    # T95, T96 GPU cases (serve tests only): upstream's GQA tests (precision against a reference,
    # query and packed-prompt batch invariance, contexts past 256K) with the fine and long partition
    # tables and with the decode ring. Their unset runs are upstream's entries.
    if(TARGET sinfer_gqa_attention_test AND TARGET sinfer_gqa_long_context_test)
        foreach(_setting "fine_partitions_on;SUROGATE_SERVE_GQA_FINE_PARTITIONS=1"
                         "long_partitions_on;SUROGATE_SERVE_GQA_FINE_PARTITIONS=long"
                         "decode_ring_on;SUROGATE_SERVE_GQA_DECODE_RING=1")
            list(GET _setting 0 _name)
            list(GET _setting 1 _env)
            foreach(_test sinfer_gqa_attention_test sinfer_gqa_long_context_test)
                string(REPLACE "_test" "_${_name}_test" _entry "${_test}")
                add_test(NAME ${_entry} COMMAND ${_test})
                set_tests_properties(${_entry} PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "${_env}")
            endforeach()
        endforeach()
    endif()
    # T46's GPU check and bench (serve tests only): tests/test-fork-nvfp4-generic-gemv.cpp runs
    # linear_add, attn_input_proj and gdn_input_proj at one token on generic NVFP4 shapes through the
    # public ops. It copies upstream's sinfer_linear_add_nvfp4_test's include directories, options and
    # libraries, adds the fork include root, lands beside it and joins serve-tests. ctest runs it with
    # SUROGATE_SERVE_NVFP4_GENERIC_GEMV_FUSED=0 (upstream's W4A4 route) and =1 (the fork GEMV);
    # `sinfer_nvfp4_generic_gemv_fused_test bench` also times the four 9B projections and three
    # shapes under 4096 rows (Qwen3.5-2B and 0.8B).
    if(TARGET sinfer_linear_add_nvfp4_test)
        add_executable(sinfer_nvfp4_generic_gemv_fused_test EXCLUDE_FROM_ALL
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-nvfp4-generic-gemv.cpp")
        foreach(property INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS LINK_LIBRARIES)
            get_target_property(value sinfer_linear_add_nvfp4_test ${property})
            if(value)
                set_property(TARGET sinfer_nvfp4_generic_gemv_fused_test PROPERTY ${property} "${value}")
            endif()
        endforeach()
        target_include_directories(sinfer_nvfp4_generic_gemv_fused_test PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")
        get_target_property(test_dir sinfer_linear_add_nvfp4_test BINARY_DIR)
        set_target_properties(sinfer_nvfp4_generic_gemv_fused_test PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${test_dir}")
        if(TARGET serve-tests)
            add_dependencies(serve-tests sinfer_nvfp4_generic_gemv_fused_test)
        endif()
        add_test(NAME sinfer_nvfp4_generic_gemv_fused_test COMMAND sinfer_nvfp4_generic_gemv_fused_test)
        add_test(NAME sinfer_nvfp4_generic_gemv_fused_on_test COMMAND sinfer_nvfp4_generic_gemv_fused_test)
        set_tests_properties(sinfer_nvfp4_generic_gemv_fused_test sinfer_nvfp4_generic_gemv_fused_on_test
            PROPERTIES SKIP_RETURN_CODE 77)
        set_tests_properties(sinfer_nvfp4_generic_gemv_fused_test PROPERTIES
            ENVIRONMENT "SUROGATE_SERVE_NVFP4_GENERIC_GEMV_FUSED=0")
        set_tests_properties(sinfer_nvfp4_generic_gemv_fused_on_test PROPERTIES
            ENVIRONMENT "SUROGATE_SERVE_NVFP4_GENERIC_GEMV_FUSED=1")
    endif()
    # T62, T63's GPU case: the fused launches against the upstream launches, bit for bit.
    if(TARGET sinfer_ops AND COMMAND sinfer_add_op_test)
        sinfer_add_op_test(sinfer_fork_ggml_decode_fusion_test
            SOURCES "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-ggml-decode-fusion.cpp"
            LIBRARIES sinfer_ops)
        set_target_properties(sinfer_fork_ggml_decode_fusion_test PROPERTIES EXCLUDE_FROM_ALL ON)
        target_include_directories(sinfer_fork_ggml_decode_fusion_test PRIVATE
            "${SUROGATE_FORK_NATIVE_DIR}/include")
        if(TARGET serve-tests)
            add_dependencies(serve-tests sinfer_fork_ggml_decode_fusion_test)
        endif()
        # T82: the fused grid in blocks of four rows against the per-range launches, which then
        # take T82's own kernel (sinfer_linear_ggml_k_rows4_test ties that one to upstream's bits).
        add_test(NAME sinfer_fork_ggml_decode_fusion_rows4_test COMMAND sinfer_fork_ggml_decode_fusion_test)
        set_tests_properties(sinfer_fork_ggml_decode_fusion_rows4_test PROPERTIES SKIP_RETURN_CODE 77
            ENVIRONMENT "SUROGATE_FORK_GGML_DECODE_ROWS=4")
    endif()
    # T86: concurrent_executor.h reads SUROGATE_FORK_SERVE_MTP_PACKED_PREFILL through a fork header;
    # upstream's executor test compiles that header outside sinfer_engine.
    if(TARGET sinfer_executor_failure_lock_test)
        target_include_directories(sinfer_executor_failure_lock_test PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")
    endif()
    # T89's GPU case: the decode chain, and the same chain through T62's and T63's call sites, with
    # SUROGATE_FORK_SERVE_DECODE_PDL and T62+T63 at 0/0, 1/0, 0/1 and 1/1, eager and from replayed
    # graphs, bit for bit, with the dependent launches of every kind counted (the test runs the four
    # settings as children itself); and T62/T63's case again with the dependent launches on, which its
    # children inherit (that one checks bits only: it does not read T89's launch counts).
    if(TARGET sinfer_ops AND COMMAND sinfer_add_op_test)
        sinfer_add_op_test(sinfer_fork_decode_pdl_test
            SOURCES "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-decode-pdl.cpp"
            LIBRARIES sinfer_ops)
        set_target_properties(sinfer_fork_decode_pdl_test PROPERTIES EXCLUDE_FROM_ALL ON)
        target_include_directories(sinfer_fork_decode_pdl_test PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")
        if(TARGET serve-tests)
            add_dependencies(serve-tests sinfer_fork_decode_pdl_test)
        endif()
        if(TARGET sinfer_fork_ggml_decode_fusion_test)
            add_test(NAME sinfer_fork_ggml_decode_fusion_pdl_test COMMAND sinfer_fork_ggml_decode_fusion_test)
            set_tests_properties(sinfer_fork_ggml_decode_fusion_pdl_test PROPERTIES SKIP_RETURN_CODE 77
                ENVIRONMENT "SUROGATE_FORK_SERVE_DECODE_PDL=1")
        endif()
    endif()
    # T145's GPU case: the one-token NVFP4 GEMV launchers the hooks sit in (two chains, behind ops::rmsnorm) with
    # T89 / T145 at 0/0, 0/1, 0/2, 1/0, 1/1, 1/2, eager and from replayed graphs, bit for bit, with the dependent
    # launches of each kind and mode counted (the test runs the six settings as children itself).
    if(TARGET sinfer_ops AND COMMAND sinfer_add_op_test)
        sinfer_add_op_test(sinfer_fork_nvfp4_decode_pdl_test
            SOURCES "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-nvfp4-decode-pdl.cpp"
            LIBRARIES sinfer_ops)
        set_target_properties(sinfer_fork_nvfp4_decode_pdl_test PROPERTIES EXCLUDE_FROM_ALL ON)
        target_include_directories(sinfer_fork_nvfp4_decode_pdl_test PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")
        if(TARGET serve-tests)
            add_dependencies(serve-tests sinfer_fork_nvfp4_decode_pdl_test)
        endif()
    endif()
    # T89's machine-code check, no GPU needed: fork/tools/pdl_sass_check.py on the objects of
    # decode_pdl.cu and ggml_decode_fusion.cu that sinfer_ops archives (whole-archived into
    # libsinfer.so unchanged, no device link), every cubin of sm_90 and above in them: the 20 twins
    # and T62/T63's 14 Dependent instantiations, R1+R2+R3, exactly 34 per architecture.
    if(TARGET sinfer_ops)
        set(_t89_sm90 OFF)
        foreach(_arch IN LISTS SUROGATE_SERVE_CUDA_ARCHS)
            string(REGEX MATCH "^[0-9]+" _num "${_arch}")
            if(_num AND _num GREATER_EQUAL 90)
                set(_t89_sm90 ON)
            endif()
        endforeach()
        find_program(SUROGATE_FORK_PYTHON3 NAMES python3)
        find_program(SUROGATE_FORK_CUOBJDUMP NAMES cuobjdump HINTS "${CUDAToolkit_BIN_DIR}")
        if(_t89_sm90 AND SUROGATE_FORK_PYTHON3 AND SUROGATE_FORK_CUOBJDUMP)
            add_test(NAME sinfer_fork_decode_pdl_sass_test COMMAND "${SUROGATE_FORK_PYTHON3}" -I
                "${SUROGATE_FORK_NATIVE_DIR}/../tools/pdl_sass_check.py"
                --select "^_ZN13surogate_fork(10decode_pdl.*_twin|18ggml_decode_fusion.*Lb1EEEv)"
                --min-arch 90 --expect-per-arch 34 --require-trigger
                --cuobjdump "${SUROGATE_FORK_CUOBJDUMP}"
                "$<FILTER:$<TARGET_OBJECTS:sinfer_ops>,INCLUDE,/decode_pdl\\.cu\\.o$>"
                "$<FILTER:$<TARGET_OBJECTS:sinfer_ops>,INCLUDE,/ggml_decode_fusion\\.cu\\.o$>"
                COMMAND_EXPAND_LISTS)
            # T145: the same checker on the six upstream NVFP4 decode TUs that instantiate the GEMV twins
            # (surogate_fork/nvfp4_decode_pdl.cuh): 40 kernels, each in a Wait and a Prefetch form, R1+R2+R3,
            # exactly 80 per architecture. R1 lets the Prefetch forms' L2 prefetches (CCTL.*.PF*) pass.
            add_test(NAME sinfer_fork_nvfp4_decode_pdl_sass_test COMMAND "${SUROGATE_FORK_PYTHON3}" -I
                "${SUROGATE_FORK_NATIVE_DIR}/../tools/pdl_sass_check.py"
                --select "^_ZN13surogate_fork16nvfp4_decode_pdl.*_twinI"
                --min-arch 90 --expect-per-arch 80 --require-trigger
                --cuobjdump "${SUROGATE_FORK_CUOBJDUMP}"
                "$<FILTER:$<TARGET_OBJECTS:sinfer_ops>,INCLUDE,/nvfp4_gemv\\.cu\\.o$>"
                "$<FILTER:$<TARGET_OBJECTS:sinfer_ops>,INCLUDE,/nvfp4_attn_input_decode\\.cu\\.o$>"
                "$<FILTER:$<TARGET_OBJECTS:sinfer_ops>,INCLUDE,/nvfp4_gdn_input_decode\\.cu\\.o$>"
                "$<FILTER:$<TARGET_OBJECTS:sinfer_ops>,INCLUDE,/nvfp4_gdn_snapshot_decode\\.cu\\.o$>"
                "$<FILTER:$<TARGET_OBJECTS:sinfer_ops>,INCLUDE,/nvfp4_linear_add_decode\\.cu\\.o$>"
                "$<FILTER:$<TARGET_OBJECTS:sinfer_ops>,INCLUDE,/nvfp4_linear_swiglu_decode\\.cu\\.o$>"
                COMMAND_EXPAND_LISTS)
        endif()
    endif()
    # T146's GPU case: the vendored fused MoE through trtllm_moe::prepare/run (a 35B-A3B layer's routed half,
    # two layers on one workspace, rounds of 32, 7, 128, 2 tokens), the switch at 0..3 in child processes,
    # eager and from replayed graphs, bit for bit, with the dependent and folded rounds counted.
    if(TARGET sinfer_ops AND SINFER_TRTLLM_MOE_REAL AND COMMAND sinfer_add_op_test)
        sinfer_add_op_test(sinfer_fork_trtllm_moe_chain_test
            SOURCES "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-trtllm-moe-chain.cpp"
            LIBRARIES sinfer_ops)
        set_target_properties(sinfer_fork_trtllm_moe_chain_test PROPERTIES EXCLUDE_FROM_ALL ON)
        target_include_directories(sinfer_fork_trtllm_moe_chain_test PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")
        set_tests_properties(sinfer_fork_trtllm_moe_chain_test PROPERTIES TIMEOUT 1800)
        if(TARGET serve-tests)
            add_dependencies(serve-tests sinfer_fork_trtllm_moe_chain_test)
        endif()
    endif()
    # T146's machine-code check, no GPU needed: fork/tools/trtllm_moe_chain_sass_check.py on the vendored
    # runner's objects (the chain's kernels and the 11 grouped-GEMM TUs): R1/R2 with the two exceptions
    # surogate_fork/trtllm_moe_chain.h argues, the prefix rule for the GEMMs, the fold's 4 instantiations
    # and 88 GEMM kernels per FP4 architecture.
    # COMMAND_EXPAND_LISTS: the grouped-GEMM filter matches 11 objects, which without it reach the checker as one
    # semicolon-joined path.
    if(TARGET sinfer_trtllm_moe AND SINFER_TRTLLM_MOE_REAL)
        find_program(SUROGATE_FORK_PYTHON3 NAMES python3)
        find_program(SUROGATE_FORK_CUOBJDUMP NAMES cuobjdump HINTS "${CUDAToolkit_BIN_DIR}")
        if(SUROGATE_FORK_PYTHON3 AND SUROGATE_FORK_CUOBJDUMP)
            list(LENGTH SUROGATE_SERVE_FP4_ARCHS _t146_archs)
            math(EXPR _t146_folded "4 * ${_t146_archs}")
            math(EXPR _t146_gemm "88 * ${_t146_archs}")
            add_test(NAME sinfer_fork_trtllm_moe_chain_sass_test COMMAND "${SUROGATE_FORK_PYTHON3}" -I
                "${SUROGATE_FORK_NATIVE_DIR}/../tools/trtllm_moe_chain_sass_check.py"
                --expect "folded=${_t146_folded}" --expect "gemm=${_t146_gemm}"
                --cuobjdump "${SUROGATE_FORK_CUOBJDUMP}"
                "$<FILTER:$<TARGET_OBJECTS:sinfer_trtllm_moe>,INCLUDE,/cutlass_fused_moe_instantiation\\.cu\\.o$>"
                "$<FILTER:$<TARGET_OBJECTS:sinfer_trtllm_moe>,INCLUDE,/cutlass_kernel_file_gemm_grouped_sm120_.*\\.o$>"
                COMMAND_EXPAND_LISTS)
        endif()
    endif()
    # T98's GPU check (serve tests only): tests/test-fork-nvfp4-sm120-widths.cpp runs every CUTLASS tile against
    # cuBLASLt at each width 2..63 the SM 12.0 tile table answers (upstream's route bench checks 8, 32 and 128). It
    # takes upstream's route bench's sources for the weight generator (linear_test_common.cpp), its include
    # directories, options and libraries, adds the fork include root, lands beside it and joins serve-tests.
    if(TARGET sinfer_nvfp4_route_bench)
        get_target_property(_t98_dir sinfer_nvfp4_route_bench SOURCE_DIR)
        add_executable(sinfer_fork_nvfp4_sm120_widths_test EXCLUDE_FROM_ALL
            "${SUROGATE_FORK_NATIVE_DIR}/tests/test-fork-nvfp4-sm120-widths.cpp"
            "${_t98_dir}/ops/linear/linear_test_common.cpp")
        foreach(property INCLUDE_DIRECTORIES COMPILE_DEFINITIONS COMPILE_OPTIONS LINK_LIBRARIES)
            get_target_property(value sinfer_nvfp4_route_bench ${property})
            if(value)
                set_property(TARGET sinfer_fork_nvfp4_sm120_widths_test PROPERTY ${property} "${value}")
            endif()
        endforeach()
        target_include_directories(sinfer_fork_nvfp4_sm120_widths_test PRIVATE "${SUROGATE_FORK_NATIVE_DIR}/include")
        get_target_property(test_dir sinfer_nvfp4_route_bench BINARY_DIR)
        set_target_properties(sinfer_fork_nvfp4_sm120_widths_test PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${test_dir}")
        if(TARGET serve-tests)
            add_dependencies(serve-tests sinfer_fork_nvfp4_sm120_widths_test)
        endif()
        add_test(NAME sinfer_fork_nvfp4_sm120_widths_test COMMAND sinfer_fork_nvfp4_sm120_widths_test)
        set_tests_properties(sinfer_fork_nvfp4_sm120_widths_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
    endif()
endfunction()
cmake_language(DEFER DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" CALL _surogate_fork_attach_serve)
