#pragma once

#include <stdint.h>
#include <ap_int.h>
#include <ap_fixed.h>
#if defined(__SYNTHESIS__) || defined(__VITIS_HLS__)
#include <hls_stream.h>
#include "hls_vector.h"
#include "hls_math.h"
#endif
#include <iostream>

typedef ap_fixed<32, 16, (ap_q_mode)5, (ap_o_mode)3, 0> PE_type;

typedef ap_uint<16> S_idx;
typedef ap_uint<32> S_rptr;
typedef ap_uint<15> S_idx_col;

#if defined(__SYNTHESIS__) || defined(__VITIS_HLS__)
typedef hls::vector<PE_type, 2> PE_v2;
typedef hls::vector<PE_type, 4> PE_v4;
typedef hls::vector<PE_type, 8> PE_v8;
typedef hls::vector<PE_type, 16> PE_v16;
typedef hls::vector<S_idx, 32> S_idx_v32;
typedef hls::vector<S_rptr, 16> S_rptr_v16;
#else
template<typename T, int N>
struct host_dummy_hls_vector {
    T data[N];
    T &operator[](int i) { return data[i]; }
    const T &operator[](int i) const { return data[i]; }
};
typedef host_dummy_hls_vector<PE_type, 2> PE_v2;
typedef host_dummy_hls_vector<PE_type, 4> PE_v4;
typedef host_dummy_hls_vector<PE_type, 8> PE_v8;
typedef host_dummy_hls_vector<PE_type, 16> PE_v16;
typedef host_dummy_hls_vector<S_idx, 32> S_idx_v32;
typedef host_dummy_hls_vector<S_rptr, 16> S_rptr_v16;
#endif

const int MAX_NODES = 20480;
const int MAX_INPUT_FEATURES = 4096;
const int MAX_X_NNZ = 1048576;
const int MAX_A_NNZ = 131072;

const int Sparse_A_Rows = MAX_NODES;
const int Sparse_A_Cols = MAX_NODES;
const int Sparse_X_Rows = MAX_NODES;
const int Sparse_X_Cols = MAX_INPUT_FEATURES;
const int INPUT_FEATURES = MAX_INPUT_FEATURES;
const int X_NNZ = MAX_X_NNZ;
const int A_NNZ = MAX_A_NNZ;

const int DENSE_COLS = 16;
const int DENSE_COLS_2 = 8;
const int W2_HBM_VECS = ((DENSE_COLS_2 + 15) / 16) * 16;
const int CSR_COL_VECS_RAW = (A_NNZ + 31) / 32;
const int CSR_COL_HBM_VECS = ((CSR_COL_VECS_RAW + 15) / 16) * 16;
const int W1_CACHE_VECS = DENSE_COLS * (Sparse_X_Cols / 16);
const int W1_HBM_VECS = ((W1_CACHE_VECS + 15) / 16) * 16;
const int ROW_PTR_VECS_W = (MAX_NODES + 1 + 15) / 16;
const int CSR_ROW_HBM_VECS_W = ((ROW_PTR_VECS_W + 15) / 16) * 16;
const int OUT_L2_HBM_ELEMS = ((Sparse_A_Rows + 15) / 16) * 16;
const int NUM_OUTPUT_COLS = 16;

const int NUM_CUS_A = 4;
const int MAX_PACKS_PER_CU_A = (A_NNZ/NUM_CUS_A/2) * 12 / 10;
const int AVG_PACKS_PER_ROW_A = 4;
const int MAX_PACKS_PER_ROW_A = 84;
const int NUM_SCHEDULERS = 2;
const int NUM_BLOCKS = 1;
const int NUM_CUS_XW = 4;

const int CUS_PER_BLOCK = 8;
const int CUS_PER_BLOCK_BITS = (CUS_PER_BLOCK == 2) ? 1 :
    (CUS_PER_BLOCK == 4) ? 2 :
    (CUS_PER_BLOCK == 8) ? 3 :
    (CUS_PER_BLOCK == 16) ? 4 :
    (CUS_PER_BLOCK == 32) ? 5 :
    (CUS_PER_BLOCK == 64) ? 6 : 4;
const int NUM_CUS_TOTAL = NUM_SCHEDULERS * CUS_PER_BLOCK * NUM_BLOCKS;
const int HALF_NNZ = X_NNZ / 2;
const int HALF_NNZ_V8 = (HALF_NNZ + 7) / 8;
const int FEATURE_PKT_HBM_VECS = ((HALF_NNZ_V8 + 15) / 16) * 16;
const int ROWS_PER_BLOCK = Sparse_X_Rows / NUM_BLOCKS;

const int MAX_ROWS_PER_CU_A = (MAX_NODES/NUM_CUS_A)*11/10;
const S_idx Sparse_end = 63668;

typedef struct work_pack {
    S_idx row_idx;
    S_idx col_idx[2];
    bool both_valid;
    bool last;
} work_pack;

struct COO_packet {
    S_idx row;
    S_idx_col col;
    PE_type value;
    ap_uint<1> is_end;
};

typedef ap_uint<64> COO_packet_flat;
typedef ap_uint<512> COO_packet_v8;

inline COO_packet_flat pack_COO(const COO_packet& p) {
    #pragma HLS INLINE
    COO_packet_flat pkt;
    pkt.range(63, 48) = p.row;
    pkt.range(47, 33) = p.col;
    pkt.range(32, 1) = p.value.range(31, 0);
    pkt.range(0, 0) = p.is_end;
    return pkt;
}

inline COO_packet unpack_COO(COO_packet_flat pkt) {
    #pragma HLS INLINE
    COO_packet p;
    p.row = pkt.range(63, 48);
    p.col = pkt.range(47, 33);
    p.value.range(31, 0) = pkt.range(32, 1);
    p.is_end = pkt.range(0, 0);
    return p;
}

inline COO_packet get_packet_from_v8(const COO_packet_v8& v8, int idx) {
    #pragma HLS INLINE
    return unpack_COO(v8.range(idx * 64 + 63, idx * 64));
}

inline void set_packet_to_v8(COO_packet_v8& v8, int idx, const COO_packet& p) {
    #pragma HLS INLINE
    v8.range(idx * 64 + 63, idx * 64) = pack_COO(p);
}

struct result_element {
    S_idx row_idx;
    PE_type value;
    bool is_col_end;
};

// L1 wire format: end flag [511], row index [510:495], packed values [494:0].
typedef ap_uint<512> L1_packet;

inline L1_packet pack_L1_packet(const PE_v16& data, S_idx row_idx, bool is_end) {
    #pragma HLS INLINE
    L1_packet p = 0;

    PACK_FIRST_15: for (int i = 0; i < 15; i++) {
        #pragma HLS UNROLL
        p.range(i * 31 + 30, i * 31) = data[i].range(30, 0);
    }

    p.range(494, 465) = data[15].range(29, 0);
    p.range(510, 495) = row_idx;
    p.range(511, 511) = is_end ? 1 : 0;
    return p;
}

inline void unpack_L1_packet(const L1_packet& p, PE_v16& data, S_idx& row_idx, bool& is_end) {
    #pragma HLS INLINE

    UNPACK_FIRST_15: for (int i = 0; i < 15; i++) {
        #pragma HLS UNROLL
        PE_type x;
        x.range(30, 0) = p.range(i * 31 + 30, i * 31);
        x.range(31, 31) = p.range(i * 31 + 30, i * 31 + 30);
        data[i] = x;
    }

    PE_type x15;
    x15.range(29, 0) = p.range(494, 465);
    x15.range(31, 30) = (p.range(494, 494) == 1) ? ap_uint<2>(3) : ap_uint<2>(0);
    data[15] = x15;

    row_idx = p.range(510, 495);
    is_end = (p.range(511, 511) == 1);
}

struct softmax_pack {
    PE_v8 data;
    S_idx row_idx;
    bool is_end;
};
