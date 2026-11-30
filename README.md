# BLAZE GCN kernel (Vitis HLS)

Two-layer GCN inference kernel for node classification, written in Vitis HLS C++ (top function `GCN_2L_to_matrix`), with a C testbench, scripts that run C simulation, C synthesis and C/RTL co-simulation, and the three citation datasets (Cora, CiteSeer, PubMed) in the sparse format the testbench reads.

## Scope

- Included: the synthesizable GCN kernel (`src/`), the testbench (`tb/`), the input graphs, pre-trained weights and labels (`data/`), and the HLS flow (`scripts/`).
- Not included: host code, `v++` link / bitstream build, on-board runs.
- Arithmetic: all features, weights and accumulators are `ap_fixed<32,16>` (`PE_type` in `src/common.hpp`).
- Aggregation: the adjacency matrix is binary (CSR row pointers and column indices, no edge weights), so `A x (XW)` is an unweighted neighbour sum computed with adders.
- Verification: the testbench reads the graph, the features and the pre-trained weights W1/W2 from `data/`, runs the kernel and a double-precision software reference model of the same computation, and computes the classification accuracy of both against the dataset labels over all nodes. The test passes when the kernel accuracy is within 1 percentage point of the reference model accuracy.

## Requirements

- Linux
- AMD/Xilinx Vitis HLS 2023.2, with the Alveo U280 part `xcu280-fsvh2892-2L-e`
- zlib (`-lz`, used by cnpy in the testbench)

## How to run

```
./scripts/run.sh cora            # csim -> csynth -> cosim, one Vitis HLS session
./scripts/run.sh cora csim       # a single step: csim | csynth | cosim
./scripts/run.sh citeseer all
./scripts/run.sh pubmed all
```

- `vitis_hls` must be on `PATH`, or `XILINX_HLS` must point at the install (the script then sources `$XILINX_HLS/settings64.sh`).
- The testbench reads `data/<DS>/` (the script sets `BLAZE_DATA_DIR` to `data/`).
- The HLS project goes to `build/<dataset>/` (override with `BUILD_DIR=...`). The full log is `build/<dataset>/run_<step>_<timestamp>.log`.
- `cosim` on its own reuses the csynth result already in the build directory. `csim` or `csynth` on its own recreates the project, which removes the reports of earlier csynth / cosim runs in that directory.
- Target clock 3.33 ns (300 MHz). Co-simulation runs with dataflow profiling only (no FIFO sizing), so `sol1/sim/report/GCN_2L_to_matrix_cosim.rpt` reports the cycle count at the synthesized FIFO depths.
- The script prints the testbench result, the co-simulation latency in cycles, and `RESULT: PASS|FAIL`.

## Measured results

Vitis HLS 2023.2, part `xcu280-fsvh2892-2L-e`, target clock 3.33 ns.

C simulation (`./scripts/run.sh <dataset> csim`), accuracy over all nodes:

| Dataset | Kernel | Reference model | Result | Wall time |
|---|---|---|---|---|
| Cora     | 79.39% (2,150/2,708)   | 79.39% (2,150/2,708)   | PASS | 3 min |
| CiteSeer | 65.43% (2,177/3,327)   | 65.43% (2,177/3,327)   | PASS | 3 min |
| PubMed   | 76.89% (15,161/19,717) | 76.90% (15,162/19,717) | PASS | 12 min |

C/RTL co-simulation (Cora): PASS, latency **91,445 cycles**, the Verilog `Latency` field of `sol1/sim/report/GCN_2L_to_matrix_cosim.rpt`; the report is in `results/`. A full Cora run (`./scripts/run.sh cora all`) takes about 26 min on an 8-core Linux host.

## Layout

```
src/          synthesizable kernel (top = GCN_2L_to_matrix)
tb/           C testbench (GCN_2L_synth_test.cpp)
third_party/  cnpy (MIT, Carl Rogers; see third_party/cnpy/LICENSE) for reading .npy files
data/<DS>/    <DS>_A_row.npy, <DS>_A_col.npy        adjacency, CSR
              <DS>_X_coo_{row,col,value}.npy         features, COO
              conv{1,2}.lin.weight_trans.bin         pre-trained W1, W2 (format: see tb/)
              <DS>_labels.npy                        node labels (int64)
scripts/      run.sh, run_hls.tcl
results/      cosim report of the run quoted above
LICENSE       PolyForm Noncommercial License 1.0.0
CITATION.cff  citation metadata
```

## License

Copyright (c) 2026 Feng Yan and Oliver Sinnen. Released under the [PolyForm Noncommercial License 1.0.0](LICENSE): use, modification and redistribution are permitted for noncommercial purposes only. `third_party/cnpy` is under the MIT License. The graphs, features and labels in `data/` are converted from the public Cora, CiteSeer and PubMed citation datasets (Sen et al., AI Magazine, 2008) and are not covered by this license.

## Citation

If you use this code, please cite:

F. Yan and O. Sinnen, "A Real-time SpDMM-Chain Accelerator for GCN Inference on FPGA," *ACM Transactions on Reconfigurable Technology and Systems*, 2026. https://doi.org/10.1145/3871847

Machine-readable metadata is in `CITATION.cff`.
