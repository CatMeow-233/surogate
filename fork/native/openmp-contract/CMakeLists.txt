# Standalone host regression for the same OpenMP wiring as surogate-common.
# No CUDA compiler, CUDA headers, driver or GPU is needed for this contract.
cmake_minimum_required(VERSION 3.25)
project(SurogateTrainingOpenMPContract LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# The csrc/CMakeLists.txt hook itself must give surogate-common this wiring (configure-time check).
include(${CMAKE_CURRENT_SOURCE_DIR}/hook_contract.cmake)

include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/training_openmp.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/cpu_step_kernels.cmake)
find_package(Threads REQUIRED)
# team.cpp compiles surogate_fork/omp_team.h with the same helper as surogate-common's cpu_adamw.cpp, and the
# library carries the production cpu_step_kernels.cpp with its own flags (ledgers T14, T15), at -O3 as in the
# trainer's Release build, so that the checks run the vectorized clones.
add_library(training-openmp-probe SHARED probe.cpp team.cpp)
surogate_enable_training_openmp(training-openmp-probe)
target_include_directories(training-openmp-probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../include)
surogate_fork_add_cpu_step_kernels(training-openmp-probe)
set_property(SOURCE "${SUROGATE_FORK_CPU_STEP_KERNELS_SRC}" "${SUROGATE_FORK_CPU_ADAMW8BIT_SRC}"
    APPEND PROPERTY COMPILE_OPTIONS -O3)

add_executable(training-openmp-contract check.cpp)
target_link_libraries(training-openmp-contract PRIVATE training-openmp-probe)

add_executable(training-openmp-team team_check.cpp)
target_link_libraries(training-openmp-team PRIVATE training-openmp-probe Threads::Threads)

add_executable(cpu-step-contract cpu_step_check.cpp)
target_include_directories(cpu-step-contract PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../include)
# Its reference loops are compiled as surogate-common's Release build compiles cpu_adamw.cpp (-O3, the compiler's
# default contraction), so that a baseline ISA with FMA fuses them as it fuses upstream's (ledger T15).
set_source_files_properties(cpu_step_check.cpp PROPERTIES COMPILE_OPTIONS -O3)
target_link_libraries(cpu-step-contract PRIVATE training-openmp-probe Threads::Threads)

# The 8-bit CPU AdamW state (ledger T38) against a scalar reference compiled without vectorization or contraction,
# so that only the arithmetic the header states can make the two agree.
add_executable(cpu-adamw8bit-contract cpu_adamw8bit_check.cpp)
target_include_directories(cpu-adamw8bit-contract PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../include)
set_source_files_properties(cpu_adamw8bit_check.cpp PROPERTIES COMPILE_OPTIONS "-O1;-ffp-contract=off")
surogate_enable_training_openmp(cpu-adamw8bit-contract)
target_link_libraries(cpu-adamw8bit-contract PRIVATE training-openmp-probe)
# The same check against one library per ISA of the target_clones set (x86-64-v4, AVX2, baseline), each built
# with that -march and no clones, as fork/native/bench/cpu-optimizer/step.sh builds T15's loops: the library
# above runs only the clone this CPU selects. A test whose ISA the CPU lacks exits 77 (skipped).
set(SUROGATE_FORK_ADAMW8BIT_ISAS)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(SUROGATE_FORK_ADAMW8BIT_ISAS baseline avx2 x86-64-v4)
endif()
foreach(isa IN LISTS SUROGATE_FORK_ADAMW8BIT_ISAS)
    if(isa STREQUAL "baseline")
        set(isa_flags -march=x86-64)
    elseif(isa STREQUAL "avx2")
        set(isa_flags -march=x86-64 -mavx2)
    else()
        set(isa_flags -march=${isa})
    endif()
    add_library(cpu-adamw8bit-${isa} SHARED "${SUROGATE_FORK_CPU_ADAMW8BIT_SRC}")
    surogate_enable_training_openmp(cpu-adamw8bit-${isa})
    target_include_directories(cpu-adamw8bit-${isa} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../include)
    target_compile_options(cpu-adamw8bit-${isa} PRIVATE ${isa_flags})
    target_compile_definitions(cpu-adamw8bit-${isa} PRIVATE "SUROGATE_FORK_SIMD_CLONES=")
    add_executable(cpu-adamw8bit-contract-${isa} cpu_adamw8bit_check.cpp)
    target_include_directories(cpu-adamw8bit-contract-${isa} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../include)
    target_compile_definitions(cpu-adamw8bit-contract-${isa} PRIVATE "CPU_ADAMW8BIT_ISA=\"${isa}\"")
    if(NOT isa STREQUAL "baseline")
        target_compile_definitions(cpu-adamw8bit-contract-${isa} PRIVATE "CPU_ADAMW8BIT_ISA_FEATURE=\"${isa}\"")
    endif()
    surogate_enable_training_openmp(cpu-adamw8bit-contract-${isa})
    target_link_libraries(cpu-adamw8bit-contract-${isa} PRIVATE cpu-adamw8bit-${isa})
endforeach()

enable_testing()
add_test(NAME training-openmp-contract COMMAND training-openmp-contract)
# An explicit user/runtime thread limit can prevent a second worker. Report that
# as skipped, not as evidence that multithreaded execution was exercised.
set_tests_properties(training-openmp-contract PROPERTIES SKIP_RETURN_CODE 77)
# Team sizes under CPU pinning, the serial threshold and the ordered norm (surogate_fork/omp_team.h). Checks
# that need more CPUs than the process may use print "skipped" and the rest still run.
add_test(NAME training-openmp-team COMMAND training-openmp-team)
# The host loops of the cpu_training step against the upstream loops, bit for bit, and the host-gradient
# overwrite protocol against the upstream memset (ledgers T13-T15).
add_test(NAME cpu-step-contract COMMAND cpu-step-contract)
# The 8-bit CPU AdamW state against its scalar reference and float64 (ledger T38), with the switch set and unset:
# the step functions do not read it, the program checks that it is read once and only "1" turns it on.
add_test(NAME cpu-adamw8bit-contract COMMAND cpu-adamw8bit-contract)
set_tests_properties(cpu-adamw8bit-contract PROPERTIES
    ENVIRONMENT "SUROGATE_FORK_CPU_ADAMW_8BIT=1;CPU_ADAMW8BIT_EXPECT=1")
add_test(NAME cpu-adamw8bit-contract-switch-off COMMAND cpu-adamw8bit-contract switch-only)
set_tests_properties(cpu-adamw8bit-contract-switch-off PROPERTIES
    ENVIRONMENT "SUROGATE_FORK_CPU_ADAMW_8BIT=true;CPU_ADAMW8BIT_EXPECT=0")
foreach(isa IN LISTS SUROGATE_FORK_ADAMW8BIT_ISAS)
    add_test(NAME cpu-adamw8bit-contract-${isa} COMMAND cpu-adamw8bit-contract-${isa})
    set_tests_properties(cpu-adamw8bit-contract-${isa} PROPERTIES SKIP_RETURN_CODE 77
        ENVIRONMENT "SUROGATE_FORK_CPU_ADAMW_8BIT=1;CPU_ADAMW8BIT_EXPECT=1")
endforeach()
