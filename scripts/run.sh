#!/usr/bin/env bash
# Usage: ./scripts/run.sh <cora|citeseer|pubmed> [csim|csynth|cosim|all]
#
#   csim    C simulation (TB checks kernel accuracy against its reference model)
#   csynth  C synthesis
#   cosim   C/RTL co-simulation (reuses the csynth result in the build directory)
#   all     csim -> csynth -> cosim in one Vitis HLS session (default)
#
# Environment:
#   BUILD_DIR   HLS project directory (default: <repo>/build/<dataset>)
#   vitis_hls must be on PATH, or XILINX_HLS must point at a Vitis HLS 2023.2 install.
set -u

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

DS=${1:-}
STEP=${2:-all}
case "$DS" in
    cora)     DSNAME=Cora ;;
    citeseer) DSNAME=Citeseer ;;
    pubmed)   DSNAME=PubMed ;;
    *) echo "usage: $0 <cora|citeseer|pubmed> [csim|csynth|cosim|all]" >&2; exit 2 ;;
esac
case "$STEP" in
    csim|csynth|cosim) STEPS=$STEP ;;
    all)               STEPS="csim csynth cosim" ;;
    *) echo "usage: $0 <cora|citeseer|pubmed> [csim|csynth|cosim|all]" >&2; exit 2 ;;
esac

if ! command -v vitis_hls >/dev/null 2>&1; then
    if [ -n "${XILINX_HLS:-}" ] && [ -f "$XILINX_HLS/settings64.sh" ]; then
        # shellcheck disable=SC1091
        source "$XILINX_HLS/settings64.sh"
    else
        echo "vitis_hls not found: put it on PATH or set XILINX_HLS" >&2
        exit 2
    fi
fi

PROJ=${BUILD_DIR:-$ROOT/build/$DS}
mkdir -p "$PROJ"
PROJ=$(cd "$PROJ" && pwd)

export BLAZE_PROJ=$PROJ BLAZE_DATASET=$DSNAME BLAZE_STEPS="$STEPS"
export BLAZE_DATA_DIR=$ROOT/data

TS=$(date +%Y%m%d_%H%M%S)
LOG=$PROJ/run_${STEP}_${TS}.log
echo "dataset=$DS (TB argument $DSNAME)  steps=\"$STEPS\"  project=$PROJ"
echo "log: $LOG"

T0=$(date +%s)
# vitis_hls writes its own vitis_hls.log into the cwd; keep it inside the build dir.
( cd "$PROJ" && vitis_hls -f "$ROOT/scripts/run_hls.tcl" ) > "$LOG" 2>&1
RC=$?
T1=$(date +%s)
echo "EXIT=$RC" >> "$LOG"

echo "---------------- summary ----------------"
echo "vitis_hls exit code : $RC   (wall $((T1 - T0)) s)"
grep -E '^\[BLAZE\]' "$LOG"
grep -E '^\[(Acc|PASS|FAIL)\]' "$LOG" | sed 's/^/TB: /'

STATUS=PASS
[ "$RC" -eq 0 ] || STATUS=FAIL
if [[ " $STEPS " == *" cosim "* ]]; then
    RTL_DONE=$(grep -c '1 / 1 \[100.00%\]' "$LOG")
    COSIM_PASS=$(grep -c 'C/RTL co-simulation finished: PASS' "$LOG")
    echo "cosim: RTL '1 / 1 [100.00%]' lines = $RTL_DONE, 'finished: PASS' lines = $COSIM_PASS"
    { [ "$RTL_DONE" -ge 1 ] && [ "$COSIM_PASS" -ge 1 ]; } || STATUS=FAIL
    RPT=$PROJ/sol1/sim/report/GCN_2L_to_matrix_cosim.rpt
    if [ -f "$RPT" ]; then
        CYC=$(awk -F'|' '/Verilog/ {gsub(/ /, "", $4); print $4}' "$RPT")
        echo "cosim latency (cycles, $RPT): $CYC"
    fi
fi
echo "RESULT: $STATUS"
[ "$STATUS" = PASS ]
