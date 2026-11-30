// C testbench for GCN_2L_to_matrix.
// Usage: csim.exe <Cora|Citeseer|PubMed>
// Reads data/<DS>/, runs the kernel and checks its accuracy against a double-precision reference model.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common.hpp"
#include "GCN_2L_top.hpp"
#include "cnpy.h"

// W1_pack[col * W_itera + r][lane] = W1[r * 16 + lane][col]
static void pack_W1(const PE_type* W1_logical_rm, PE_v16* W1_pack) {
    const int W_itera = INPUT_FEATURES / 16;
    for (int col = 0; col < DENSE_COLS; ++col) {
        for (int r = 0; r < W_itera; ++r) {
            PE_v16 vec;
            for (int lane = 0; lane < 16; ++lane) {
                vec[lane] = W1_logical_rm[(r * 16 + lane) * DENSE_COLS + col];
            }
            W1_pack[col * W_itera + r] = vec;
        }
    }
}

// W2_pack[c][k] = W2[k][c]
static void pack_W2(const PE_type* W2_logical_rm, PE_v16* W2_pack) {
    for (int c = 0; c < DENSE_COLS_2; ++c) {
        PE_v16 col_v;
        for (int k = 0; k < DENSE_COLS; ++k) {
            col_v[k] = W2_logical_rm[k * DENSE_COLS_2 + c];
        }
        W2_pack[c] = col_v;
    }
}

// Data directory: $BLAZE_DATA_DIR/<name>/ (default: data/<name>/).
static std::string real_dataset_base(const std::string& name) {
    const char* env = std::getenv("BLAZE_DATA_DIR");
    std::string base = env ? std::string(env)
                           : std::string("data");
    return base + "/" + name + "/";
}

// Weight file: uint32 {total, rows, cols}, then float32 row-major. Returns cols.
static int load_weights_bin(const std::string& path, PE_type* W_rm,
                            int max_rows, int max_cols) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open weight file " + path);
    uint32_t hdr[3];
    f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    const int total = (int)hdr[0], rows = (int)hdr[1], cols = (int)hdr[2];
    if (!f || total != rows * cols || rows > max_rows || cols > max_cols)
        throw std::runtime_error("bad weight file header " + path);
    std::vector<float> buf((size_t)total);
    f.read(reinterpret_cast<char*>(buf.data()), sizeof(float) * (size_t)total);
    if (!f) throw std::runtime_error("short weight file " + path);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            W_rm[r * max_cols + c] = PE_type(buf[(size_t)r * cols + c]);
    std::cout << "[Data] loaded " << path << " (" << rows << " x " << cols << ")"
              << std::endl;
    return cols;
}

static void load_real_csr_A(const std::string& dataset_name,
                            std::vector<S_rptr>& A_row_ptr,
                            std::vector<S_idx>& A_col_idx,
                            int& n_act) {
    std::string base = real_dataset_base(dataset_name);
    cnpy::NpyArray row_arr = cnpy::npy_load(base + dataset_name + "_A_row.npy");
    cnpy::NpyArray col_arr = cnpy::npy_load(base + dataset_name + "_A_col.npy");
    if (row_arr.word_size != sizeof(int) || col_arr.word_size != sizeof(int)) {
        throw std::runtime_error("Real CSR npy word_size mismatch (expected int32)");
    }
    int* row_data = row_arr.data<int>();
    int* col_data = col_arr.data<int>();
    A_row_ptr.assign(row_data, row_data + row_arr.shape[0]);
    A_col_idx.assign(col_data, col_data + col_arr.shape[0]);
    n_act = (int)row_arr.shape[0] - 1;
}

static void load_real_coo_X(const std::string& dataset_name,
                            std::vector<COO_packet>& X_coo) {
    std::string base = real_dataset_base(dataset_name);
    cnpy::NpyArray row_arr = cnpy::npy_load(base + dataset_name + "_X_coo_row.npy");
    cnpy::NpyArray col_arr = cnpy::npy_load(base + dataset_name + "_X_coo_col.npy");
    cnpy::NpyArray val_arr = cnpy::npy_load(base + dataset_name + "_X_coo_value.npy");
    int* row_data = row_arr.data<int>();
    int* col_data = col_arr.data<int>();
    float* val_data = val_arr.data<float>();
    size_t nnz = row_arr.shape[0];
    X_coo.clear();
    X_coo.reserve(nnz);
    for (size_t i = 0; i < nnz; ++i) {
        COO_packet pkt;
        pkt.row = (S_idx)row_data[i];
        pkt.col = (S_idx_col)col_data[i];
        pkt.value = PE_type(val_data[i]);
        pkt.is_end = 0;
        X_coo.push_back(pkt);
    }
}

// Reference model: log_softmax(A * ReLU(A * X * W1) * W2) in double precision.
static void compute_baseline_full(const std::vector<S_rptr>& A_row_ptr,
                                  const std::vector<S_idx>& A_col_idx,
                                  const std::vector<COO_packet>& X_coo,
                                  const PE_type* W1_rm,
                                  const PE_type* W2_rm,
                                  int n_act,
                                  PE_type* Y_sw) {
    std::vector<double> XW1((size_t)Sparse_X_Rows * DENSE_COLS, 0.0);
    for (const auto& pkt : X_coo) {
        if (double(pkt.value) == 0.0) continue;
        int r = (int)pkt.row;
        int c = (int)pkt.col;
        for (int k = 0; k < DENSE_COLS; ++k) {
            XW1[(size_t)r * DENSE_COLS + k] +=
                double(pkt.value) * double(W1_rm[c * DENSE_COLS + k]);
        }
    }
    std::vector<double> AXW1((size_t)Sparse_X_Rows * DENSE_COLS, 0.0);
    for (int r = 0; r < n_act; ++r) {
        for (int p = A_row_ptr[r]; p < A_row_ptr[r + 1]; ++p) {
            int col = (int)A_col_idx[p];
            for (int k = 0; k < DENSE_COLS; ++k) {
                AXW1[(size_t)r * DENSE_COLS + k] +=
                    XW1[(size_t)col * DENSE_COLS + k];
            }
        }
        for (int k = 0; k < DENSE_COLS; ++k) {
            double& v = AXW1[(size_t)r * DENSE_COLS + k];
            if (v < 0.0) v = 0.0;
        }
    }
    std::vector<double> AXW1_W2((size_t)Sparse_X_Rows * DENSE_COLS_2, 0.0);
    for (int r = 0; r < n_act; ++r) {
        for (int c = 0; c < DENSE_COLS_2; ++c) {
            double acc = 0.0;
            for (int k = 0; k < DENSE_COLS; ++k) {
                acc += AXW1[(size_t)r * DENSE_COLS + k] *
                       double(W2_rm[k * DENSE_COLS_2 + c]);
            }
            AXW1_W2[(size_t)r * DENSE_COLS_2 + c] = acc;
        }
    }
    for (int r = 0; r < n_act; ++r) {
        double y[DENSE_COLS_2] = {0};
        for (int p = A_row_ptr[r]; p < A_row_ptr[r + 1]; ++p) {
            int col = (int)A_col_idx[p];
            for (int c = 0; c < DENSE_COLS_2; ++c) {
                y[c] += AXW1_W2[(size_t)col * DENSE_COLS_2 + c];
            }
        }
        double mx = y[0];
        for (int c = 1; c < DENSE_COLS_2; ++c) if (y[c] > mx) mx = y[c];
        double sum_exp = 0.0;
        for (int c = 0; c < DENSE_COLS_2; ++c) sum_exp += std::exp(y[c] - mx);
        double log_sum = std::log(sum_exp);
        for (int c = 0; c < DENSE_COLS_2; ++c) {
            Y_sw[r * DENSE_COLS_2 + c] = PE_type((y[c] - mx) - log_sum);
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: " << argv[0] << " <Cora|Citeseer|PubMed>" << std::endl;
        return 2;
    }
    const std::string ds_name = argv[1];
    std::cout << "==== GCN_2L_to_matrix testbench, dataset " << ds_name << " ====" << std::endl;

    // ---- 1. A (CSR) ----
    std::vector<S_rptr> A_row_ptr;
    std::vector<S_idx> A_col_idx;
    int N_ACT = 0;
    load_real_csr_A(ds_name, A_row_ptr, A_col_idx, N_ACT);
    const int A_nnz_real = (int)A_col_idx.size();
    std::cout << "[Data] A: N=" << N_ACT << " NNZ=" << A_nnz_real << std::endl;
    if (N_ACT > MAX_NODES || A_nnz_real > A_NNZ) {
        std::cout << "[FATAL] graph exceeds the kernel size limits (MAX_NODES=" << MAX_NODES
                  << ", A_NNZ=" << A_NNZ << ")" << std::endl;
        return 2;
    }

    // ---- 2. Pack A; buffer sizes match the m_axi depths ----
    const int N_ROW_VEC = CSR_ROW_HBM_VECS_W;
    std::vector<S_rptr_v16> csr_row_ptr_v(N_ROW_VEC);
    for (int v = 0; v < N_ROW_VEC; ++v) {
        for (int j = 0; j < 16; ++j) {
            int idx = v * 16 + j;
            S_rptr val = (idx < (int)A_row_ptr.size()) ? A_row_ptr[idx]
                        : (S_rptr)A_nnz_real;
            csr_row_ptr_v[v][j] = val;
        }
    }
    const int COL_PAD_VEC = (A_NNZ + 31) / 32;
    std::vector<S_idx_v32> csr_col_idx_v(COL_PAD_VEC);
    for (int v = 0; v < COL_PAD_VEC; ++v) {
        for (int j = 0; j < 32; ++j) {
            int idx = v * 32 + j;
            S_idx val = (idx < A_nnz_real) ? A_col_idx[idx] : (S_idx)0;
            csr_col_idx_v[v][j] = val;
        }
    }

    // ---- 3. X (COO), zero-padded to X_NNZ ----
    std::vector<COO_packet> X_coo;
    load_real_coo_X(ds_name, X_coo);
    const int X_NNZ_REAL = (int)X_coo.size();
    std::cout << "[Data] X: NNZ=" << X_NNZ_REAL << " (padded to X_NNZ=" << X_NNZ << ")"
              << std::endl;
    if (X_NNZ_REAL > X_NNZ) {
        std::cout << "[FATAL] X exceeds the kernel size limit (X_NNZ=" << X_NNZ << ")" << std::endl;
        return 2;
    }
    int pad_idx = 0;
    while ((int)X_coo.size() < X_NNZ) {
        COO_packet pkt;
        pkt.row = (S_idx)(pad_idx % std::max(1, N_ACT));
        pkt.col = (S_idx_col)0;
        pkt.value = PE_type(0);
        pkt.is_end = 0;
        X_coo.push_back(pkt);
        pad_idx++;
    }
    // One half of X per scheduler path: real entries first, zero padding after.
    std::vector<COO_packet_v8> feat_0(HALF_NNZ_V8);
    std::vector<COO_packet_v8> feat_1(HALF_NNZ_V8);
    int real_per_half = (X_NNZ_REAL + 1) / 2;
    for (int i = 0; i < HALF_NNZ_V8; ++i) {
        for (int j = 0; j < 8; ++j) {
            int idx_in_half = i * 8 + j;
            COO_packet pkt0, pkt1;
            if (idx_in_half < real_per_half) {
                pkt0 = X_coo[idx_in_half];
            } else {
                pkt0 = X_coo[(idx_in_half - real_per_half) % std::max(1, X_NNZ_REAL) + 0];
                pkt0.value = PE_type(0);
            }
            int feat1_real_count = X_NNZ_REAL - real_per_half;
            if (idx_in_half < feat1_real_count) {
                pkt1 = X_coo[real_per_half + idx_in_half];
            } else {
                pkt1 = X_coo[idx_in_half % std::max(1, X_NNZ_REAL)];
                pkt1.value = PE_type(0);
            }
            set_packet_to_v8(feat_0[i], j, pkt0);
            set_packet_to_v8(feat_1[i], j, pkt1);
        }
    }

    // ---- 4. W1, W2 (W2 columns >= num_classes stay zero) ----
    PE_type* W1_logical = new PE_type[INPUT_FEATURES * DENSE_COLS]();
    PE_type* W2_logical = new PE_type[DENSE_COLS * DENSE_COLS_2]();
    std::vector<PE_v16> W1_pack(INPUT_FEATURES);
    std::vector<PE_v16> W2_pack(DENSE_COLS_2);
    const std::string base = real_dataset_base(ds_name);
    load_weights_bin(base + "conv1.lin.weight_trans.bin", W1_logical, INPUT_FEATURES, DENSE_COLS);
    const int num_classes = load_weights_bin(base + "conv2.lin.weight_trans.bin",
                                             W2_logical, DENSE_COLS, DENSE_COLS_2);
    pack_W1(W1_logical, W1_pack.data());
    pack_W2(W2_logical, W2_pack.data());

    // Kernel output, one row per node
    std::vector<PE_v8> output_combined(Sparse_A_Rows);
    for (int r = 0; r < Sparse_A_Rows; ++r) {
        for (int c = 0; c < 8; ++c) {
            output_combined[r][c] = PE_type(0);
        }
    }

    // ---- 5. Reference model ----
    std::cout << "[SW] Computing full baseline ("<< N_ACT <<" rows)..."
              << std::endl;
    std::vector<PE_type> Y_sw(N_ACT * DENSE_COLS_2, PE_type(0));
    compute_baseline_full(A_row_ptr, A_col_idx, X_coo, W1_logical, W2_logical,
                          N_ACT, Y_sw.data());

    // ---- 6. Kernel ----
    std::cout << "[HW] Calling GCN_2L_to_matrix..." << std::endl;
    int actual_nodes = N_ACT;
    // W1 rows streamed per column: highest X column index + 1, 16-aligned.
    int max_x_col = 0;
    for (const auto& pkt : X_coo) {
        if ((int)pkt.col > max_x_col) max_x_col = (int)pkt.col;
    }
    int actual_in_features = ((max_x_col + 1 + 15) / 16) * 16;
    if (actual_in_features > INPUT_FEATURES) actual_in_features = INPUT_FEATURES;
    if (actual_in_features < 16)             actual_in_features = 16;
    // X entries read by the two scheduler paths (16-aligned).
    int actual_half_real = (X_NNZ_REAL + 1) / 2;
    int actual_x_nnz = ((actual_half_real + 7) / 8) * 16;
    if (actual_x_nnz > X_NNZ) actual_x_nnz = X_NNZ;
    int actual_a_nnz = A_nnz_real;
    int actual_out_features = DENSE_COLS_2;
    // W1_pack column stride: INPUT_FEATURES / 16 = 2^8
    int log2_W_itera_aligned = 8;
    GCN_2L_to_matrix(csr_row_ptr_v.data(), csr_col_idx_v.data(),
                     feat_0.data(), feat_1.data(),
                     W1_pack.data(), W2_pack.data(),
                     output_combined.data(),
                     actual_nodes, actual_in_features, actual_x_nnz, actual_a_nnz,
                     actual_out_features, log2_W_itera_aligned);
    std::cout << "[HW] GCN_2L_to_matrix returned" << std::endl;

    std::vector<PE_v8>& output = output_combined;

    // ---- 7. Check: kernel accuracy within 1 percentage point of the reference model ----
    // Accuracy = argmax over the first num_classes columns against the labels, all nodes.
    const std::string lpath = base + ds_name + "_labels.npy";
    cnpy::NpyArray lab = cnpy::npy_load(lpath);
    if (lab.word_size != sizeof(int64_t) || (int)lab.shape[0] < N_ACT)
        throw std::runtime_error("bad label file " + lpath);
    const int64_t* y = lab.data<int64_t>();
    int hit_hw = 0, hit_sw = 0;
    for (int r = 0; r < N_ACT; ++r) {
        int ah = 0, as = 0;
        for (int c = 1; c < num_classes; ++c) {
            if (output[r][c] > output[r][ah]) ah = c;
            if (Y_sw[r * DENSE_COLS_2 + c] > Y_sw[r * DENSE_COLS_2 + as]) as = c;
        }
        hit_hw += (ah == y[r]);
        hit_sw += (as == y[r]);
    }
    const double acc_hw = 100.0 * hit_hw / N_ACT;
    const double acc_sw = 100.0 * hit_sw / N_ACT;
    const double acc_diff = std::fabs(acc_hw - acc_sw);
    const double acc_limit = 1.0;
    std::cout << std::fixed << std::setprecision(2)
              << "[Acc] " << ds_name << " " << num_classes << " classes, all "
              << N_ACT << " nodes: kernel " << acc_hw << "% (" << hit_hw << "/"
              << N_ACT << "), reference model " << acc_sw << "% (" << hit_sw
              << "/" << N_ACT << ")" << std::endl;
    int rc = (acc_diff <= acc_limit) ? 0 : 1;
    std::cout << (rc == 0 ? "[PASS] " : "[FAIL] ") << "accuracy difference "
              << acc_diff << " percentage points (limit " << acc_limit << ")"
              << std::defaultfloat << std::endl;

    delete[] W1_logical;
    delete[] W2_logical;
    return rc;
}
