# Vitis HLS flow for the BLAZE GCN kernel (top = GCN_2L_to_matrix).
# Normally invoked by scripts/run.sh, which sets the environment variables below.
#
#   BLAZE_PROJ   HLS project directory               (default: <root>/build/cora)
#   BLAZE_DATASET  TB argument: Cora | Citeseer | PubMed (default: Cora)
#   BLAZE_STEPS  any of "csim csynth cosim"          (default: all three)
#
# csim / csynth (re)create the project. "cosim" alone reuses an existing csynth
# result in BLAZE_PROJ (no -reset, no add_files).

set ROOT [file dirname [file dirname [file normalize [info script]]]]
set SRC  ${ROOT}/src
set TB   ${ROOT}/tb
set CNPY ${ROOT}/third_party/cnpy

set PROJ ${ROOT}/build/cora
if {[info exists ::env(BLAZE_PROJ)]}  { set PROJ $::env(BLAZE_PROJ) }
set DSNAME Cora
if {[info exists ::env(BLAZE_DATASET)]} { set DSNAME $::env(BLAZE_DATASET) }
set STEPS "csim csynth cosim"
if {[info exists ::env(BLAZE_STEPS)]} { set STEPS $::env(BLAZE_STEPS) }

set CLOCK_NS 3.33
set PART     xcu280-fsvh2892-2L-e

proc has_step {s} { global STEPS; return [expr {[lsearch $STEPS $s] >= 0}] }
proc stamp {msg} { puts "\[BLAZE\] $msg @ [clock format [clock seconds] -format {%Y-%m-%d %H:%M:%S}] ([clock seconds])" }

if {[has_step csim] || [has_step csynth]} {
    open_project -reset $PROJ
    set_top GCN_2L_to_matrix
    foreach f {GCN_2L_top.cpp layer_one_stream.cpp layer_two_stream.cpp X1W2.cpp CSC_sche_CU.cpp} {
        add_files ${SRC}/$f -cflags "-I${SRC}"
    }
    foreach f {GCN_2L_top.hpp layer_one_stream.hpp layer_two_stream.hpp X1W2.hpp CSC_sche_CU.hpp
               L1_load_rollbin.hpp L2_load_X_rollbin.hpp common.hpp} {
        add_files ${SRC}/$f
    }
    add_files -tb ${TB}/GCN_2L_synth_test.cpp -cflags "-I${SRC} -I${CNPY}"
    add_files -tb ${CNPY}/cnpy.cpp -cflags "-I${CNPY}"
    add_files -tb ${CNPY}/cnpy.h   -cflags "-I${CNPY}"
    open_solution -reset sol1 -flow_target vitis
    set_part $PART
    create_clock -period $CLOCK_NS -name default
} else {
    open_project $PROJ
    open_solution sol1
}

if {[has_step csim]} {
    stamp "csim start"
    csim_design -ldflags {-lz} -argv $DSNAME
    stamp "csim end"
}
if {[has_step csynth]} {
    stamp "csynth start"
    csynth_design
    stamp "csynth end"
}
if {[has_step cosim]} {
    # Dataflow profiling only; no FIFO sizing, so cosim.rpt reports the cycle count
    # at the synthesized FIFO depths.
    config_cosim -enable_dataflow_profiling
    stamp "cosim start"
    cosim_design -rtl verilog -tool xsim -argv $DSNAME -ldflags "-lz"
    stamp "cosim end"
}
exit
