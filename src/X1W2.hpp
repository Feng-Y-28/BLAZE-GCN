#pragma once

#include "common.hpp"
#include "layer_one_stream.hpp"

void Broadcast_dense_col(
    PE_v16* dense_W2,
    hls::stream<PE_v16>& output_to_first_cu
);

void X1W2_unit(
	hls::stream<L1_packet>& left_in,
	hls::stream<PE_v16>& right_col_in,
	hls::stream<PE_v16>& right_col_to_next,
	hls::stream<result_element>& output
);

void collect_output(
    hls::stream<result_element> cu_out[NUM_CUS_XW],
    hls::stream<PE_v16>& one_res_col,
    int actual_nodes
);

void X1W2_stream(
    hls::stream<L1_packet> left_input[NUM_CUS_A],
    PE_v16* dense_W2,
    hls::stream<PE_v16>& output,
    int actual_nodes
);
