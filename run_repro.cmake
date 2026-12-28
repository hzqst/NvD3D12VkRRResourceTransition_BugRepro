cmake_minimum_required(VERSION 3.20)
if(NOT DEFINED REPRO_EXE)
    message(FATAL_ERROR "Pass -DREPRO_EXE=<executable>.")
endif()
if(NOT DEFINED ADAPTER)
    set(ADAPTER -1)
endif()
if(NOT DEFINED FRAMES)
    set(FRAMES 4)
endif()

function(run_case label feature)
    message(STATUS "=== ${label} ===")
    # Every case is a fresh process.
    execute_process(
        COMMAND "${REPRO_EXE}" --feature "${feature}" --adapter "${ADAPTER}" --frames "${FRAMES}"
        RESULT_VARIABLE result
        TIMEOUT 120
    )
    if(NOT "${result}" MATCHES "^[01]$")
        message(FATAL_ERROR "${label}: setup/API failure, unsupported GPU or timeout (${result}); this is not a layout reproduction.")
    endif()
    set(case_result "${result}" PARENT_SCOPE)
endfunction()

# Control: DLSS Super Resolution goes through the same application code and must declare correct layouts.
run_case("control: DLSS Super Resolution" sr)
if(NOT case_result EQUAL 0)
    message(FATAL_ERROR "The DLSS Super Resolution control declared a wrong layout; cannot attribute the result to DLSS-RR.")
endif()

run_case("DLSS Ray Reconstruction" rr)
if(case_result EQUAL 1)
    message(STATUS "REPRODUCED: DLSS-RR declared a wrong old layout for its own images; the DLSS Super Resolution control is correct.")
else()
    message(STATUS "NOT REPRODUCED: DLSS-RR and DLSS Super Resolution declared correct layouts on this GPU/driver.")
endif()
# The runner succeeds when the experiment completed. The executable returns 1 for wrong layouts and 2 for errors.
