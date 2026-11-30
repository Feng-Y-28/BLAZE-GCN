#include "layer_one_stream.hpp"
#include "CSC_sche_CU.hpp"
#include "L1_load_rollbin.hpp"

void layer_one_stream(
    hls::stream<work_pack> l1_work_streams[NUM_CUS_A],
    const COO_packet_v8* feature_packet_0,
    const COO_packet_v8* feature_packet_1,
    const PE_v16* W1,
    hls::stream<L1_packet> L1_result_out[NUM_CUS_A],
    int actual_half_nnz_v8,
    int actual_in_features,
    int actual_nodes,
    int log2_W_itera_aligned
) {
    #pragma HLS INTERFACE m_axi port=feature_packet_0 offset=slave bundle=gmem0 depth=FEATURE_PKT_HBM_VECS \
            latency=64 num_read_outstanding=8 max_read_burst_length=64
    #pragma HLS INTERFACE m_axi port=feature_packet_1 offset=slave bundle=gmem2 depth=FEATURE_PKT_HBM_VECS \
            latency=64 num_read_outstanding=8 max_read_burst_length=64
    #pragma HLS INTERFACE m_axi port=W1 offset=slave bundle=gmem3 depth=W1_HBM_VECS \
            latency=64 num_read_outstanding=4 max_read_burst_length=64

    #pragma HLS INTERFACE s_axilite port=feature_packet_0 bundle=control
    #pragma HLS INTERFACE s_axilite port=feature_packet_1 bundle=control
    #pragma HLS INTERFACE s_axilite port=W1 bundle=control
    #pragma HLS INTERFACE s_axilite port=return bundle=control

    hls::stream<PE_v16> xw_result_stream;
    #pragma HLS STREAM variable=xw_result_stream depth=128

    hls::stream<PE_v16> dense_col_forward[NUM_CUS_A];
    #pragma HLS STREAM variable=dense_col_forward depth=128

    #pragma HLS dataflow

    L1_XW(
        feature_packet_0,
        feature_packet_1,
        W1,
        xw_result_stream,
        actual_half_nnz_v8,
        actual_in_features,
        actual_nodes,
        log2_W_itera_aligned
    );

    CU_A_unit_stream<0, Sparse_X_Rows, MAX_PACKS_PER_CU_A, NUM_OUTPUT_COLS>(
        l1_work_streams[0],
        xw_result_stream,
        dense_col_forward[0],
        L1_result_out[0],
        actual_nodes
    );

    CU_A_unit_stream<1, Sparse_X_Rows, MAX_PACKS_PER_CU_A, NUM_OUTPUT_COLS>(
        l1_work_streams[1],
        dense_col_forward[0],
        dense_col_forward[1],
        L1_result_out[1],
        actual_nodes
    );

    CU_A_unit_stream<2, Sparse_X_Rows, MAX_PACKS_PER_CU_A, NUM_OUTPUT_COLS>(
        l1_work_streams[2],
        dense_col_forward[1],
        dense_col_forward[2],
        L1_result_out[2],
        actual_nodes
    );

    CU_A_unit_stream<3, Sparse_X_Rows, MAX_PACKS_PER_CU_A, NUM_OUTPUT_COLS>(
        l1_work_streams[3],
        dense_col_forward[2],
        dense_col_forward[3],
        L1_result_out[3],
        actual_nodes
    );

    drain_out_L1(dense_col_forward[3], actual_nodes);
}

void drain_out_L1(hls::stream<PE_v16> &dense_col_out, int actual_nodes) {
    const int W_itera = (actual_nodes + 15) / 16;
    int total_vectors = DENSE_COLS * W_itera;

    Drain_Loop: for (int i = 0; i < total_vectors; i++) {
        #pragma HLS LOOP_TRIPCOUNT avg=Sparse_A_Cols max=Sparse_A_Cols
        #pragma HLS PIPELINE II=1
        dense_col_out.read();
    }
}
