#include "common.hpp"
#include <hls_stream.h>
#include "layer_one_stream.hpp"
#include "layer_two_stream.hpp"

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
);
}
