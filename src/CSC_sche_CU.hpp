#include "common.hpp"

void send_wl_half(
    const COO_packet_v8* feature_packet,
    int start_idx,
    int end_idx,
    hls::stream<COO_packet> &output_portA,
    hls::stream<COO_packet> &output_portB
);

void scheduler_path0(
    const COO_packet_v8* feature_packet_0,
    int actual_half_nnz_v8,
    hls::stream<COO_packet> &output_portA,
    hls::stream<COO_packet> &output_portB
);

void scheduler_path1(
    const COO_packet_v8* feature_packet_1,
    int actual_half_nnz_v8,
    hls::stream<COO_packet> &output_portA,
    hls::stream<COO_packet> &output_portB
);

void CU_XW(
    hls::stream<COO_packet> &input_port,
    hls::stream<PE_v16> &dense_col_a_in,
    hls::stream<PE_v16> &dense_col_a_out,
    hls::stream<PE_v16> &dense_col_b_in,
    hls::stream<PE_v16> &dense_col_b_out,
    hls::stream<PE_v16> &output,
    int actual_in_features,
    int actual_nodes
);

void drain_out(hls::stream<PE_v16> &dense_col_out, int actual_in_features);

void Broadcast_dense_col(
    const PE_v16* in1,
    hls::stream<PE_v16> &out_a,
    hls::stream<PE_v16> &out_b,
    int actual_in_features,
    int log2_W_itera_aligned
);

void result_collector(
    hls::stream<PE_v16> cu_results[NUM_SCHEDULERS],
    hls::stream<PE_v16> &result_stream,
    int actual_nodes
);

void router_4way(
    hls::stream<COO_packet> &in_port,
    hls::stream<COO_packet> cu_port[CUS_PER_BLOCK / 2]
);

void merge_results(
    hls::stream<PE_v16> in_streams[CUS_PER_BLOCK],
    hls::stream<PE_v16> &out,
    int actual_nodes
);

void L1_XW(
    const COO_packet_v8* feature_packet_0,
    const COO_packet_v8* feature_packet_1,
    const PE_v16* dense_B,
    hls::stream<PE_v16> &result_stream,
    int actual_half_nnz_v8,
    int actual_in_features,
    int actual_nodes,
    int log2_W_itera_aligned
);
