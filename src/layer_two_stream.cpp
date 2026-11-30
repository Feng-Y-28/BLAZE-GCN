#include "layer_two_stream.hpp"
#include "X1W2.hpp"

static inline bool all_done_4cu(bool cu_done[NUM_CUS_A]) {
    #pragma HLS INLINE
    for (int i = 0; i < NUM_CUS_A; i++) {
        if (!cu_done[i]) return false;
    }
    return true;
}

// CU streams may finish out of order; write each row at its original index.
static void collect_L2_res_to_matrix_4way_lanemask(
    hls::stream<softmax_pack> cu_results[NUM_CUS_A],
    PE_v8* out_L2,
    int actual_out_features
) {
    #pragma HLS ARRAY_PARTITION variable=out_L2 cyclic factor=4 dim=1
    bool cu_done[NUM_CUS_A] = {false, false, false, false};
    while (!all_done_4cu(cu_done)) {
        #pragma HLS LOOP_TRIPCOUNT avg=Sparse_A_Rows max=Sparse_A_Rows
        #pragma HLS PIPELINE II=1
        for (int cu = 0; cu < NUM_CUS_A; cu++) {
            #pragma HLS UNROLL
            if (!cu_done[cu] && !cu_results[cu].empty()) {
                softmax_pack pkt = cu_results[cu].read();
                if (pkt.is_end) {
                    cu_done[cu] = true;
                } else {
                    PE_v8 out_data;
                    for (int j = 0; j < 8; ++j) {
                        #pragma HLS UNROLL
                        out_data[j] = (j < actual_out_features) ? pkt.data[j] : PE_type(0);
                    }
                    out_L2[pkt.row_idx] = out_data;
                }
            }
        }
    }
}

void L2_top_to_matrix(
    hls::stream<work_pack> l2_work_streams[NUM_CUS_A],
    hls::stream<L1_packet> L1_result_streams[NUM_CUS_A],
    PE_v16* dense_W2,
    PE_v8* out_L2,
    int actual_nodes,
    int actual_out_features
) {
    hls::stream<PE_v16> x1w2_result_stream;
    #pragma HLS STREAM variable=x1w2_result_stream depth=1024

    hls::stream<PE_v16> cu_col_forward[NUM_CUS_A];
    #pragma HLS STREAM variable=cu_col_forward depth=1024

    hls::stream<softmax_pack> cu_raw_streams[NUM_CUS_A];
    #pragma HLS STREAM variable=cu_raw_streams depth=512

    hls::stream<softmax_pack> softmax_streams[NUM_CUS_A];
    #pragma HLS STREAM variable=softmax_streams depth=16

    #pragma HLS DATAFLOW

    X1W2_stream(
        L1_result_streams,
        dense_W2,
        x1w2_result_stream,
        actual_nodes
    );

    CU_A_unit_stream_L2<0, Sparse_X_Rows, MAX_PACKS_PER_CU_A, DENSE_COLS_2>(
        l2_work_streams[0],
        x1w2_result_stream,
        cu_col_forward[0],
        cu_raw_streams[0],
        actual_nodes
    );

    CU_A_unit_stream_L2<1, Sparse_X_Rows, MAX_PACKS_PER_CU_A, DENSE_COLS_2>(
        l2_work_streams[1],
        cu_col_forward[0],
        cu_col_forward[1],
        cu_raw_streams[1],
        actual_nodes
    );

    CU_A_unit_stream_L2<2, Sparse_X_Rows, MAX_PACKS_PER_CU_A, DENSE_COLS_2>(
        l2_work_streams[2],
        cu_col_forward[1],
        cu_col_forward[2],
        cu_raw_streams[2],
        actual_nodes
    );

    CU_A_unit_stream_L2<3, Sparse_X_Rows, MAX_PACKS_PER_CU_A, DENSE_COLS_2>(
        l2_work_streams[3],
        cu_col_forward[2],
        cu_col_forward[3],
        cu_raw_streams[3],
        actual_nodes
    );

    drain_out_L2(cu_col_forward[3], actual_nodes);

    log_softmax_stream(cu_raw_streams[0], softmax_streams[0]);
    log_softmax_stream(cu_raw_streams[1], softmax_streams[1]);
    log_softmax_stream(cu_raw_streams[2], softmax_streams[2]);
    log_softmax_stream(cu_raw_streams[3], softmax_streams[3]);

    collect_L2_res_to_matrix_4way_lanemask(softmax_streams, out_L2, actual_out_features);
}
