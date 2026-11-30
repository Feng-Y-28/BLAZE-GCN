#include "common.hpp"

// Stream ReLU(A * (X * W1)) as row packets, one stream per CU.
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
);

void drain_out_L1(hls::stream<PE_v16> &dense_col_out, int actual_nodes);
