#include "CSC_sche_CU.hpp"

#ifndef __SYNTHESIS__
#include <cassert>
#include <iostream>
#endif

void send_wl_half(
    const COO_packet_v8* feature_packet,
    int start_idx,
    int end_idx,
    hls::stream<COO_packet> &output_portA,
    hls::stream<COO_packet> &output_portB
){
    Send_wl_half: for (int i = start_idx; i < end_idx; i++) {
        #pragma HLS LOOP_TRIPCOUNT avg=HALF_NNZ_V8 max=HALF_NNZ_V8
        #pragma HLS PIPELINE II=8

        COO_packet_v8 vec8 = feature_packet[i];

        for (int j = 0; j < 8; j++) {
            #pragma HLS UNROLL
            COO_packet pkt = get_packet_from_v8(vec8, j);
            pkt.is_end = 0;

            unsigned int h = (unsigned int)pkt.row * 2654435761u;
            int cu_id = (int)(h >> (32 - CUS_PER_BLOCK_BITS));

            if (cu_id < (CUS_PER_BLOCK / 2)) {
                output_portA.write(pkt);
            } else {
                output_portB.write(pkt);
            }
        }
    }

    COO_packet end_pkt;
    end_pkt.row = 0;
    end_pkt.col = 0;
    end_pkt.value = 0;
    end_pkt.is_end = 1;
    output_portA.write(end_pkt);
    output_portB.write(end_pkt);
}

void scheduler_path0(
    const COO_packet_v8* feature_packet_0,
    int actual_half_nnz_v8,
    hls::stream<COO_packet> &output_portA,
    hls::stream<COO_packet> &output_portB
){
    #pragma HLS INLINE off
    send_wl_half(feature_packet_0, 0, actual_half_nnz_v8, output_portA, output_portB);
}

void scheduler_path1(
    const COO_packet_v8* feature_packet_1,
    int actual_half_nnz_v8,
    hls::stream<COO_packet> &output_portA,
    hls::stream<COO_packet> &output_portB
){
    #pragma HLS INLINE off
    send_wl_half(feature_packet_1, 0, actual_half_nnz_v8, output_portA, output_portB);
}

void router_4way(
    hls::stream<COO_packet> &in_port,
    hls::stream<COO_packet> cu_port[CUS_PER_BLOCK / 2]
){
    #pragma HLS INLINE off

    const int EXPECTED_PKTS = HALF_NNZ_V8 * 4 + 1;

    bool done = false;
    int count = 0;

    Router4x_Loop: while (!done) {
        #pragma HLS LOOP_TRIPCOUNT avg=(HALF_NNZ/2) max=(EXPECTED_PKTS)
        #pragma HLS PIPELINE II=1

        COO_packet pkt;
        if (in_port.read_nb(pkt)) {
            count++;
            if (pkt.is_end) {
                done = true;
            } else {
                unsigned int h = (unsigned int)pkt.row * 2654435761u;
                int cu_id = (int)(h >> (32 - CUS_PER_BLOCK_BITS));
                int sub_cu = cu_id & 0x3;
                cu_port[sub_cu].write(pkt);
            }
        }
    }

    COO_packet end_pkt;
    end_pkt.row = 0;
    end_pkt.col = 0;
    end_pkt.value = 0;
    end_pkt.is_end = 1;

    Send_End_4x: for (int s = 0; s < (CUS_PER_BLOCK / 2); ++s) {
        #pragma HLS UNROLL
        cu_port[s].write(end_pkt);
    }
}

static const int QDEPTH = 32768;

void CU_XW(
    hls::stream<COO_packet> &input_port,
    hls::stream<PE_v16> &dense_col_a_in,
    hls::stream<PE_v16> &dense_col_a_out,
    hls::stream<PE_v16> &dense_col_b_in,
    hls::stream<PE_v16> &dense_col_b_out,
    hls::stream<PE_v16> &output,
    int actual_in_features,
    int actual_nodes
){
    #pragma HLS INLINE off

    const int GROUPS = 4;
    const int GROUP_ROWS_MAX = (ROWS_PER_BLOCK + GROUPS - 1) / GROUPS;
    const int local_iter_max = (ROWS_PER_BLOCK + 15) / 16;
    const int reset_iters = (actual_nodes + GROUPS - 1) / GROUPS;
    const int local_iter = (actual_nodes + 15) / 16;
    const int W_itera = actual_in_features / 16;

    // Queues for each pair of accumulator banks grow from opposite ends of one array.
    COO_packet_flat q01[QDEPTH];
    COO_packet_flat q23[QDEPTH];
    #pragma HLS BIND_STORAGE variable=q01 type=ram_t2p impl=uram
    #pragma HLS BIND_STORAGE variable=q23 type=ram_t2p impl=uram

    PE_type acc_g0[GROUP_ROWS_MAX];
    PE_type acc_g1[GROUP_ROWS_MAX];
    PE_type acc_g2[GROUP_ROWS_MAX];
    PE_type acc_g3[GROUP_ROWS_MAX];
    #pragma HLS BIND_STORAGE variable=acc_g0 type=ram_2p impl=lutram
    #pragma HLS BIND_STORAGE variable=acc_g1 type=ram_2p impl=lutram
    #pragma HLS BIND_STORAGE variable=acc_g2 type=ram_2p impl=lutram
    #pragma HLS BIND_STORAGE variable=acc_g3 type=ram_2p impl=lutram
    #pragma HLS ARRAY_PARTITION variable=acc_g0 cyclic factor=4
    #pragma HLS ARRAY_PARTITION variable=acc_g1 cyclic factor=4
    #pragma HLS ARRAY_PARTITION variable=acc_g2 cyclic factor=4
    #pragma HLS ARRAY_PARTITION variable=acc_g3 cyclic factor=4

    PE_type dense_col_x[Sparse_X_Cols];
    PE_type dense_col_y[Sparse_X_Cols];

    int wp0 = 0;
    int wp1 = QDEPTH;
    int wp2 = 0;
    int wp3 = QDEPTH;
    bool port_done = false;
    Receive_X: while (!port_done) {
        #pragma HLS LOOP_TRIPCOUNT avg=(X_NNZ / NUM_CUS_TOTAL) max=(X_NNZ / NUM_CUS_TOTAL * 5 / 4)
        #pragma HLS PIPELINE II=1
        COO_packet pkt = input_port.read();
        if (pkt.is_end) {
            port_done = true;
        } else {
            S_idx lr = pkt.row / NUM_BLOCKS;
            ap_uint<2> g = (ap_uint<2>)(lr & 3);
            COO_packet_flat flat = pack_COO(pkt);
            if (g == 0) { q01[wp0] = flat; wp0++; }
            else if (g == 1) { wp1--; q01[wp1] = flat; }
            else if (g == 2) { q23[wp2] = flat; wp2++; }
            else { wp3--; q23[wp3] = flat; }
        }
    }
    const int len0 = wp0;
    const int len1 = QDEPTH - wp1;
    const int len2 = wp2;
    const int len3 = QDEPTH - wp3;
#ifndef __SYNTHESIS__
    if (len0 + len1 > QDEPTH || len2 + len3 > QDEPTH) {
        std::cerr << "[CU_XW] queue overflow: len=" << len0 << "," << len1 << ","
                  << len2 << "," << len3 << " QDEPTH=" << QDEPTH << std::endl;
        assert(0 && "four-queue storage overflow (envelope violated)");
    }
#endif
    int max_rounds = len0;
    if (len1 > max_rounds) max_rounds = len1;
    if (len2 > max_rounds) max_rounds = len2;
    if (len3 > max_rounds) max_rounds = len3;

    PE_v16 result;
    const int actual_rows_total = local_iter * 16;

    const int reset_blks = (reset_iters + 3) / 4;
    Reset_Acc_Once: for (int r = 0; r < reset_blks; ++r) {
        #pragma HLS LOOP_TRIPCOUNT avg=((GROUP_ROWS_MAX + 3) / 4) max=((GROUP_ROWS_MAX + 3) / 4)
        #pragma HLS PIPELINE II=1
        for (int u = 0; u < 4; ++u) {
            #pragma HLS UNROLL
            const int idx = r * 4 + u;
            if (idx < reset_iters) {
                acc_g0[idx] = 0; acc_g1[idx] = 0; acc_g2[idx] = 0; acc_g3[idx] = 0;
            }
        }
    }

    Dense_Column_Loop: for (int dc = 0; dc < DENSE_COLS; ++dc) {
        #pragma HLS LOOP_TRIPCOUNT avg=DENSE_COLS max=DENSE_COLS
        const bool use_b = (dc & 1);

        Load_Dense_Col: for (int i = 0; i < W_itera; ++i) {
            #pragma HLS LOOP_TRIPCOUNT avg=(Sparse_X_Cols/16) max=(Sparse_X_Cols/16)
            #pragma HLS PIPELINE II=1
            PE_v16 vec;
            if (use_b) { vec = dense_col_b_in.read(); dense_col_b_out.write(vec); }
            else { vec = dense_col_a_in.read(); dense_col_a_out.write(vec); }
            for (int j = 0; j < 16; ++j) {
                #pragma HLS UNROLL
                dense_col_x[i*16 + j] = vec[j];
                dense_col_y[i*16 + j] = vec[j];
            }
        }

        Round_Robin: for (int round = 0; round < max_rounds; ++round) {
            #pragma HLS LOOP_TRIPCOUNT avg=(X_NNZ / NUM_CUS_TOTAL / 4) max=(X_NNZ / NUM_CUS_TOTAL / 2)
            #pragma HLS PIPELINE II=3
            const bool v0 = (round < len0);
            const bool v1 = (round < len1);
            const bool v2 = (round < len2);
            const bool v3 = (round < len3);
            COO_packet p0 = unpack_COO(q01[round]);
            COO_packet p1 = unpack_COO(q01[QDEPTH - 1 - round]);
            COO_packet p2 = unpack_COO(q23[round]);
            COO_packet p3 = unpack_COO(q23[QDEPTH - 1 - round]);
            const S_idx_col c0 = v0 ? p0.col : (S_idx_col)0;
            const S_idx_col c1 = v1 ? p1.col : (S_idx_col)0;
            const S_idx_col c2 = v2 ? p2.col : (S_idx_col)0;
            const S_idx_col c3 = v3 ? p3.col : (S_idx_col)0;
            PE_type prod0 = p0.value * dense_col_x[c0];
            PE_type prod1 = p1.value * dense_col_x[c1];
            PE_type prod2 = p2.value * dense_col_y[c2];
            PE_type prod3 = p3.value * dense_col_y[c3];
            int base0 = (int)((S_idx)(p0.row / NUM_BLOCKS) >> 2);
            int base1 = (int)((S_idx)(p1.row / NUM_BLOCKS) >> 2);
            int base2 = (int)((S_idx)(p2.row / NUM_BLOCKS) >> 2);
            int base3 = (int)((S_idx)(p3.row / NUM_BLOCKS) >> 2);
            if (v0) acc_g0[base0] += prod0;
            if (v1) acc_g1[base1] += prod1;
            if (v2) acc_g2[base2] += prod2;
            if (v3) acc_g3[base3] += prod3;
        }

        Output_Column: for (int blk = 0; blk < local_iter; ++blk) {
            #pragma HLS LOOP_TRIPCOUNT avg=local_iter_max max=local_iter_max
            #pragma HLS PIPELINE II=1
            #pragma HLS DEPENDENCE variable=acc_g0 type=inter dependent=false
            #pragma HLS DEPENDENCE variable=acc_g1 type=inter dependent=false
            #pragma HLS DEPENDENCE variable=acc_g2 type=inter dependent=false
            #pragma HLS DEPENDENCE variable=acc_g3 type=inter dependent=false
            for (int j = 0; j < 16; ++j) {
                #pragma HLS UNROLL
                const int flat = blk * 16 + j;
                const int base = blk * 4 + (j >> 2);
                PE_type v = 0;
                if (flat < actual_rows_total) {
                    if ((j & 3) == 0) { v = acc_g0[base]; acc_g0[base] = 0; }
                    else if ((j & 3) == 1) { v = acc_g1[base]; acc_g1[base] = 0; }
                    else if ((j & 3) == 2) { v = acc_g2[base]; acc_g2[base] = 0; }
                    else { v = acc_g3[base]; acc_g3[base] = 0; }
                }
                result[j] = v;
            }
            output.write(result);
        }
    }
}

void Broadcast_dense_col(
    const PE_v16* in1,
    hls::stream<PE_v16> &out_a,
    hls::stream<PE_v16> &out_b,
    int actual_in_features,
    int log2_W_itera_aligned
){
    #pragma HLS INTERFACE m_axi port=in1 offset=slave bundle=gmem1 depth=W1_HBM_VECS\
                latency=64 num_read_outstanding=4 max_read_burst_length=64
    #pragma HLS INTERFACE axis port=out_a
    #pragma HLS INTERFACE axis port=out_b
    #pragma HLS INLINE off

    const int W_itera_real = actual_in_features / 16;

    for (int pair = 0; pair < DENSE_COLS / 2; pair++) {
        #pragma HLS LOOP_TRIPCOUNT avg=(DENSE_COLS / 2) max=(DENSE_COLS / 2)
        const int col_a = 2 * pair;
        const int col_b = 2 * pair + 1;
        Emit_A: for (int r = 0; r < W_itera_real; r++) {
            #pragma HLS LOOP_TRIPCOUNT avg=(Sparse_X_Cols/16) max=(Sparse_X_Cols/16)
            #pragma HLS PIPELINE II=1
            const int idx = (col_a << log2_W_itera_aligned) + r;
            PE_v16 vec = in1[idx];
            out_a.write(vec);
        }
        Emit_B: for (int r = 0; r < W_itera_real; r++) {
            #pragma HLS LOOP_TRIPCOUNT avg=(Sparse_X_Cols/16) max=(Sparse_X_Cols/16)
            #pragma HLS PIPELINE II=1
            const int idx = (col_b << log2_W_itera_aligned) + r;
            PE_v16 vec = in1[idx];
            out_b.write(vec);
        }
    }
}

void drain_out(hls::stream<PE_v16> &dense_col_out, int actual_in_features) {
    const int W_itera = actual_in_features / 16;
    const int total_vectors = (DENSE_COLS / 2) * W_itera;

    Drain_Loop: for (int i = 0; i < total_vectors; i++) {
        #pragma HLS LOOP_TRIPCOUNT avg=((DENSE_COLS/2)*Sparse_X_Cols/16) max=((DENSE_COLS/2)*Sparse_X_Cols/16)
        #pragma HLS PIPELINE II=1
        dense_col_out.read();
    }
}

void merge_2to1(
    hls::stream<PE_v16> &in_A,
    hls::stream<PE_v16> &in_B,
    hls::stream<PE_v16> &out,
    int actual_nodes
) {
    #pragma HLS INLINE off

    const int local_iter = (actual_nodes + 15) / 16;
    const int total_iter = DENSE_COLS * local_iter;

    Merge_2to1_Loop:
    for (int iter = 0; iter < total_iter; ++iter) {
        #pragma HLS LOOP_TRIPCOUNT avg=(DENSE_COLS*((ROWS_PER_BLOCK+15)/16)) max=(DENSE_COLS*((ROWS_PER_BLOCK+15)/16))
        #pragma HLS PIPELINE II=2

        PE_v16 a = in_A.read();
        PE_v16 b = in_B.read();

        PE_v16 sum;
        for (int i = 0; i < 16; ++i) {
            #pragma HLS UNROLL
            sum[i] = a[i] + b[i];
        }

        out.write(sum);
    }
}

void merge_results(
    hls::stream<PE_v16> in_streams[CUS_PER_BLOCK],
    hls::stream<PE_v16> &out,
    int actual_nodes
) {
    #pragma HLS INLINE off
    #pragma HLS DATAFLOW

    hls::stream<PE_v16> level1_0("level1_0");
    hls::stream<PE_v16> level1_1("level1_1");
    hls::stream<PE_v16> level1_2("level1_2");
    hls::stream<PE_v16> level1_3("level1_3");
    #pragma HLS STREAM variable=level1_0 depth=16
    #pragma HLS STREAM variable=level1_1 depth=16
    #pragma HLS STREAM variable=level1_2 depth=16
    #pragma HLS STREAM variable=level1_3 depth=16

    hls::stream<PE_v16> level2_0("level2_0");
    hls::stream<PE_v16> level2_1("level2_1");
    #pragma HLS STREAM variable=level2_0 depth=16
    #pragma HLS STREAM variable=level2_1 depth=16

    merge_2to1(in_streams[0], in_streams[1], level1_0, actual_nodes);
    merge_2to1(in_streams[2], in_streams[3], level1_1, actual_nodes);
    merge_2to1(in_streams[4], in_streams[5], level1_2, actual_nodes);
    merge_2to1(in_streams[6], in_streams[7], level1_3, actual_nodes);

    merge_2to1(level1_0, level1_1, level2_0, actual_nodes);
    merge_2to1(level1_2, level1_3, level2_1, actual_nodes);

    merge_2to1(level2_0, level2_1, out, actual_nodes);
}

void result_collector(
    hls::stream<PE_v16> cu_results[NUM_SCHEDULERS],
    hls::stream<PE_v16> &result_stream,
    int actual_nodes
) {
    static const int ALIGNED_ROWS_PER_BLOCK = ((ROWS_PER_BLOCK + 15) / 16) * 16;

    PE_type result_column_buf[NUM_SCHEDULERS][ALIGNED_ROWS_PER_BLOCK];
    #pragma HLS ARRAY_PARTITION variable=result_column_buf complete dim=1
    #pragma HLS ARRAY_PARTITION variable=result_column_buf cyclic factor=16 dim=2
    #pragma HLS DEPENDENCE variable=result_column_buf intra false

    const int local_iter_max = (ROWS_PER_BLOCK + 15) / 16;
    const int local_iter = (actual_nodes + 15) / 16;
    const int actual_rows = local_iter * 16;
    const int PACK_WIDTH = 16;

    Collect_Cols: for (int dense_col_idx = 0; dense_col_idx < DENSE_COLS; dense_col_idx++) {
        #pragma HLS LOOP_TRIPCOUNT avg=DENSE_COLS max=DENSE_COLS

        Each_Read: for (int chunk = 0; chunk < local_iter; chunk++) {
            #pragma HLS LOOP_TRIPCOUNT avg=local_iter_max max=local_iter_max
            ALL_PATH_R: for (int path = 0; path < NUM_SCHEDULERS; ++path) {
                #pragma HLS UNROLL
                PE_v16 vec = cu_results[path].read();
                int base = chunk * 16;
                for (int i = 0; i < 16; ++i) {
                    #pragma HLS UNROLL
                    result_column_buf[path][base + i] = vec[i];
                }
            }
        }

        OUTPUT_CURRENT_COL: for (int vec_idx = 0; vec_idx < local_iter; vec_idx++) {
            #pragma HLS PIPELINE II=1
            #pragma HLS LOOP_TRIPCOUNT avg=local_iter_max max=local_iter_max

            PE_v16 packed_values;
            #pragma HLS ARRAY_PARTITION variable=packed_values complete

            int base_row = vec_idx * PACK_WIDTH;

            PACK_16: for (int offset = 0; offset < PACK_WIDTH; ++offset) {
                #pragma HLS UNROLL
                int row = base_row + offset;

                if (row < actual_rows) {
                    packed_values[offset] = result_column_buf[0][row] + result_column_buf[1][row];
                } else {
                    packed_values[offset] = 0;
                }
            }

            result_stream.write(packed_values);
        }
    }
}

void L1_XW(
    const COO_packet_v8* feature_packet_0,
    const COO_packet_v8* feature_packet_1,
    const PE_v16* dense_B,
    hls::stream<PE_v16> &result_stream,
    int actual_half_nnz_v8,
    int actual_in_features,
    int actual_nodes,
    int log2_W_itera_aligned
){
    #pragma HLS INTERFACE m_axi port=feature_packet_0 offset=slave bundle=gmem0 depth=FEATURE_PKT_HBM_VECS \
            latency=64 num_read_outstanding=8 max_read_burst_length=16 \
            num_write_outstanding=1 max_write_burst_length=1
    #pragma HLS INTERFACE m_axi port=feature_packet_1 offset=slave bundle=gmem2 depth=FEATURE_PKT_HBM_VECS \
            latency=64 num_read_outstanding=8 max_read_burst_length=16 \
            num_write_outstanding=1 max_write_burst_length=1
    #pragma HLS INTERFACE m_axi port=dense_B offset=slave bundle=gmem1 depth=W1_HBM_VECS \
            latency=64 num_read_outstanding=4 max_read_burst_length=64 \
            num_write_outstanding=1 max_write_burst_length=1
    #pragma HLS INTERFACE s_axilite port=feature_packet_0 bundle=control
    #pragma HLS INTERFACE s_axilite port=feature_packet_1 bundle=control
    #pragma HLS INTERFACE s_axilite port=dense_B bundle=control
    #pragma HLS INTERFACE s_axilite port=return bundle=control

    hls::stream<PE_v16> cu_results[NUM_CUS_TOTAL];
    #pragma HLS STREAM variable=cu_results depth=256
    #pragma HLS BIND_STORAGE variable=cu_results type=fifo impl=srl

    hls::stream<PE_v16> merged_results[NUM_SCHEDULERS];
    #pragma HLS STREAM variable=merged_results depth=16

    hls::stream<COO_packet> path0_portA;
    hls::stream<COO_packet> path0_portB;
    #pragma HLS STREAM variable=path0_portA depth=64
    #pragma HLS STREAM variable=path0_portB depth=64

    hls::stream<COO_packet> path1_portA;
    hls::stream<COO_packet> path1_portB;
    #pragma HLS STREAM variable=path1_portA depth=64
    #pragma HLS STREAM variable=path1_portB depth=64

    hls::stream<COO_packet> cu_input_port[NUM_CUS_TOTAL];
    #pragma HLS STREAM variable=cu_input_port depth=64

    hls::stream<PE_v16> dense_col_source_a;
    hls::stream<PE_v16> dense_col_source_b;
    hls::stream<PE_v16> dense_col_forward_a[NUM_CUS_TOTAL];
    hls::stream<PE_v16> dense_col_forward_b[NUM_CUS_TOTAL];
    #pragma HLS STREAM variable=dense_col_forward_a depth=32
    #pragma HLS STREAM variable=dense_col_forward_b depth=32
    #pragma HLS STREAM variable=dense_col_source_a depth=256
    #pragma HLS STREAM variable=dense_col_source_b depth=256

    #pragma HLS dataflow

    Broadcast_dense_col(dense_B, dense_col_source_a, dense_col_source_b, actual_in_features, log2_W_itera_aligned);

    scheduler_path0(feature_packet_0, actual_half_nnz_v8, path0_portA, path0_portB);
    router_4way(path0_portA, &cu_input_port[0]);
    router_4way(path0_portB, &cu_input_port[4]);

    scheduler_path1(feature_packet_1, actual_half_nnz_v8, path1_portA, path1_portB);
    router_4way(path1_portA, &cu_input_port[8]);
    router_4way(path1_portB, &cu_input_port[12]);

    CU_XW(cu_input_port[0], dense_col_source_a, dense_col_forward_a[0], dense_col_source_b, dense_col_forward_b[0], cu_results[0], actual_in_features, actual_nodes);
    CU_XW(cu_input_port[1], dense_col_forward_a[0], dense_col_forward_a[1], dense_col_forward_b[0], dense_col_forward_b[1], cu_results[1], actual_in_features, actual_nodes);
    CU_XW(cu_input_port[2], dense_col_forward_a[1], dense_col_forward_a[2], dense_col_forward_b[1], dense_col_forward_b[2], cu_results[2], actual_in_features, actual_nodes);
    CU_XW(cu_input_port[3], dense_col_forward_a[2], dense_col_forward_a[3], dense_col_forward_b[2], dense_col_forward_b[3], cu_results[3], actual_in_features, actual_nodes);
    CU_XW(cu_input_port[4], dense_col_forward_a[3], dense_col_forward_a[4], dense_col_forward_b[3], dense_col_forward_b[4], cu_results[4], actual_in_features, actual_nodes);
    CU_XW(cu_input_port[5], dense_col_forward_a[4], dense_col_forward_a[5], dense_col_forward_b[4], dense_col_forward_b[5], cu_results[5], actual_in_features, actual_nodes);
    CU_XW(cu_input_port[6], dense_col_forward_a[5], dense_col_forward_a[6], dense_col_forward_b[5], dense_col_forward_b[6], cu_results[6], actual_in_features, actual_nodes);
    CU_XW(cu_input_port[7], dense_col_forward_a[6], dense_col_forward_a[7], dense_col_forward_b[6], dense_col_forward_b[7], cu_results[7], actual_in_features, actual_nodes);
    CU_XW(cu_input_port[8], dense_col_forward_a[7], dense_col_forward_a[8], dense_col_forward_b[7], dense_col_forward_b[8], cu_results[8], actual_in_features, actual_nodes);
    CU_XW(cu_input_port[9], dense_col_forward_a[8], dense_col_forward_a[9], dense_col_forward_b[8], dense_col_forward_b[9], cu_results[9], actual_in_features, actual_nodes);
    CU_XW(cu_input_port[10], dense_col_forward_a[9], dense_col_forward_a[10], dense_col_forward_b[9], dense_col_forward_b[10], cu_results[10], actual_in_features, actual_nodes);
    CU_XW(cu_input_port[11], dense_col_forward_a[10], dense_col_forward_a[11], dense_col_forward_b[10], dense_col_forward_b[11], cu_results[11], actual_in_features, actual_nodes);
    CU_XW(cu_input_port[12], dense_col_forward_a[11], dense_col_forward_a[12], dense_col_forward_b[11], dense_col_forward_b[12], cu_results[12], actual_in_features, actual_nodes);
    CU_XW(cu_input_port[13], dense_col_forward_a[12], dense_col_forward_a[13], dense_col_forward_b[12], dense_col_forward_b[13], cu_results[13], actual_in_features, actual_nodes);
    CU_XW(cu_input_port[14], dense_col_forward_a[13], dense_col_forward_a[14], dense_col_forward_b[13], dense_col_forward_b[14], cu_results[14], actual_in_features, actual_nodes);
    CU_XW(cu_input_port[15], dense_col_forward_a[14], dense_col_forward_a[15], dense_col_forward_b[14], dense_col_forward_b[15], cu_results[15], actual_in_features, actual_nodes);

    drain_out(dense_col_forward_a[NUM_CUS_TOTAL - 1], actual_in_features);
    drain_out(dense_col_forward_b[NUM_CUS_TOTAL - 1], actual_in_features);

    merge_results(&cu_results[0 * CUS_PER_BLOCK], merged_results[0], actual_nodes);
    merge_results(&cu_results[1 * CUS_PER_BLOCK], merged_results[1], actual_nodes);

    result_collector(merged_results, result_stream, actual_nodes);
}
