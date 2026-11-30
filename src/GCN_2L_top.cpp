#include "GCN_2L_top.hpp"
#include "L1_load_rollbin.hpp"

extern "C" {
void GCN_2L_to_matrix(
    S_rptr_v16* csr_row_ptr,
    S_idx_v32* csr_col_indices,
	COO_packet_v8* feature_packet_0,
	COO_packet_v8* feature_packet_1,
	PE_v16* W1,
	PE_v16* W2,
	PE_v8* out_L2,
    int actual_nodes,
    int actual_in_features,
    int actual_x_nnz,
    int actual_a_nnz,
    int actual_out_features,
    int log2_W_itera_aligned
) {
#pragma HLS INTERFACE m_axi port=feature_packet_0 offset=slave bundle=gmem0 depth=FEATURE_PKT_HBM_VECS \
                            latency=64 num_read_outstanding=8 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=feature_packet_1 offset=slave bundle=gmem2 depth=FEATURE_PKT_HBM_VECS \
                            latency=64 num_read_outstanding=8 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=W1 offset=slave bundle=gmem1 depth=W1_HBM_VECS \
					latency=64 num_read_outstanding=4 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=csr_row_ptr offset=slave bundle=gmem4 depth=CSR_ROW_HBM_VECS_W\
					latency=64 num_read_outstanding=4 max_read_burst_length=16
#pragma HLS INTERFACE m_axi port=csr_col_indices offset=slave bundle=gmem5 depth=CSR_COL_HBM_VECS\
					latency=64 num_read_outstanding=8 max_read_burst_length=64

#pragma HLS INTERFACE m_axi port=W2 offset=slave bundle=gmem7 depth=W2_HBM_VECS \
					latency=64 num_read_outstanding=4 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=out_L2 offset=slave bundle=gmem8 depth=OUT_L2_HBM_ELEMS \
					latency=64 num_write_outstanding=8 max_write_burst_length=64

#pragma HLS INTERFACE s_axilite port=csr_row_ptr bundle=control
#pragma HLS INTERFACE s_axilite port=csr_col_indices bundle=control
#pragma HLS INTERFACE s_axilite port=feature_packet_0 bundle=control
#pragma HLS INTERFACE s_axilite port=feature_packet_1 bundle=control
#pragma HLS INTERFACE s_axilite port=W1 bundle=control
#pragma HLS INTERFACE s_axilite port=W2 bundle=control
#pragma HLS INTERFACE s_axilite port=out_L2 bundle=control
#pragma HLS INTERFACE s_axilite port=actual_nodes bundle=control
#pragma HLS INTERFACE s_axilite port=actual_in_features bundle=control
#pragma HLS INTERFACE s_axilite port=actual_x_nnz bundle=control
#pragma HLS INTERFACE s_axilite port=actual_a_nnz bundle=control
#pragma HLS INTERFACE s_axilite port=actual_out_features bundle=control
#pragma HLS INTERFACE s_axilite port=log2_W_itera_aligned bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

	int actual_half_nnz_v8 = actual_x_nnz / 16;

	hls::stream<work_pack> l1_work_streams[NUM_CUS_A];
	#pragma HLS STREAM variable=l1_work_streams depth=4
	hls::stream<work_pack> l2_work_streams[NUM_CUS_A];
	#pragma HLS STREAM variable=l2_work_streams depth=4
	hls::stream<L1_packet> L1_result_out[NUM_CUS_A];
	#pragma HLS STREAM variable=L1_result_out depth=64
	#pragma HLS BIND_STORAGE variable=L1_result_out type=fifo impl=bram

	#pragma HLS DATAFLOW

	CSR_of_edge<NUM_CUS_A>(
		csr_row_ptr, csr_col_indices,
		l1_work_streams, l2_work_streams,
		Sparse_X_Rows, actual_nodes,
		actual_a_nnz
	);

	layer_one_stream(
		l1_work_streams,
		feature_packet_0, feature_packet_1,
		W1,
		L1_result_out,
		actual_half_nnz_v8,
		actual_in_features,
		actual_nodes,
		log2_W_itera_aligned
	);

	L2_top_to_matrix(
		l2_work_streams,
		L1_result_out,
		W2,
		out_L2,
		actual_nodes,
		actual_out_features
	);
}
}
