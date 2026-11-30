#include "X1W2.hpp"
#include "L1_load_rollbin.hpp"

static inline ap_uint<512> pack_pe_v16(const PE_v16 &v) {
    #pragma HLS INLINE
    ap_uint<512> p = 0;
    for (int i = 0; i < DENSE_COLS; i++) {
        #pragma HLS UNROLL
        p.range(i * 32 + 31, i * 32) = v[i].range(31, 0);
    }
    return p;
}

static inline PE_v16 unpack_pe_v16(const ap_uint<512> &p) {
    #pragma HLS INLINE
    PE_v16 v;
    for (int i = 0; i < DENSE_COLS; i++) {
        #pragma HLS UNROLL
        PE_type x;
        x.range(31, 0) = p.range(i * 32 + 31, i * 32);
        v[i] = x;
    }
    return v;
}

void Broadcast_dense_col(
    PE_v16* dense_W2,
    hls::stream<PE_v16>& output_to_first_cu
){
    Broadcast_W2: for(int col = 0; col < DENSE_COLS_2; col++) {
        #pragma HLS LOOP_TRIPCOUNT avg=DENSE_COLS_2 max=DENSE_COLS_2
        #pragma HLS PIPELINE II=1

        PE_v16 col_data = dense_W2[col];

        output_to_first_cu.write(col_data);
    }
}

void X1W2_unit(
    hls::stream<L1_packet>& left_in,
    hls::stream<PE_v16>& right_col_in,
    hls::stream<PE_v16>& right_col_to_next,
    hls::stream<result_element>& output
) {
    PE_v16 right_col;
    right_col = right_col_in.read();
    right_col_to_next.write(right_col);

    ap_uint<512> left_row_local[MAX_ROWS_PER_CU_A];
    S_idx local_left_row_idx[MAX_ROWS_PER_CU_A];
    #pragma HLS BIND_STORAGE variable=left_row_local type=ram_1p impl=uram
    #pragma HLS BIND_STORAGE variable=local_left_row_idx type=ram_1p impl=uram

    PE_v16 W2_cols[W2_HBM_VECS];
    #pragma HLS ARRAY_PARTITION variable=W2_cols complete dim=1
    W2_cols[0] = right_col;

    int count = 0;

    L1_packet pkt_flat = left_in.read();
    PE_v16 pkt_data;
    S_idx pkt_row_idx;
    bool pkt_is_end;
    unpack_L1_packet(pkt_flat, pkt_data, pkt_row_idx, pkt_is_end);

    // Compute the first W2 column as rows arrive; cache the rows for the remaining columns.
    X1W2_P1: while (!pkt_is_end) {
        #pragma HLS PIPELINE II=1
        #pragma HLS LOOP_TRIPCOUNT avg=(Sparse_A_Rows/NUM_CUS_A) max=MAX_ROWS_PER_CU_A

        PE_v16 left_row_data = pkt_data;
        S_idx current_idx = pkt_row_idx;

        PE_type result = 0;
        P1_MAC: for (int j = 0; j < DENSE_COLS; j++) {
            #pragma HLS UNROLL
            result += left_row_data[j] * W2_cols[0][j];
        }

        result_element elem;
        elem.row_idx = current_idx;
        elem.value = result;
        elem.is_col_end = false;
        output.write(elem);

        left_row_local[count] = pack_pe_v16(left_row_data);
        local_left_row_idx[count] = current_idx;
        count++;

        pkt_flat = left_in.read();
        unpack_L1_packet(pkt_flat, pkt_data, pkt_row_idx, pkt_is_end);
    }
    result_element end_marker;
    end_marker.row_idx = 0;
    end_marker.value = 0;
    end_marker.is_col_end = true;
    output.write(end_marker);

    Prefetch_W2: for(int col = 1; col < DENSE_COLS_2; col++) {
        #pragma HLS PIPELINE II=1
        #pragma HLS LOOP_TRIPCOUNT avg=(DENSE_COLS_2-1) max=(DENSE_COLS_2-1)
        PE_v16 w2_col = right_col_in.read();
        W2_cols[col] = w2_col;
        right_col_to_next.write(w2_col);
    }

    X1W2_P2:for(int col =1; col < DENSE_COLS_2; col++) {
        #pragma HLS LOOP_FLATTEN off
        #pragma HLS LOOP_TRIPCOUNT avg=(DENSE_COLS_2-1) max=(DENSE_COLS_2-1)

        Local_load: for(int i = 0; i < count; i++) {
            #pragma HLS LOOP_TRIPCOUNT avg=(Sparse_A_Rows/NUM_CUS_A) max=MAX_ROWS_PER_CU_A
            #pragma HLS PIPELINE II=1
            PE_v16 left_row = unpack_pe_v16(left_row_local[i]);
            S_idx row_idx = local_left_row_idx[i];

            PE_type result = 0;
            MAC_X1W2: for (int j = 0; j < DENSE_COLS; j++) {
                #pragma HLS UNROLL
                result += left_row[j] * W2_cols[col][j];
            }

            result_element elem;
            elem.row_idx = row_idx;
            elem.value = result;
            elem.is_col_end = false;
            output.write(elem);
        }
        result_element end_marker_p2;
        end_marker_p2.row_idx = 0;
        end_marker_p2.value = 0;
        end_marker_p2.is_col_end = true;
        output.write(end_marker_p2);
    }
}

static void drain_w2_chain(hls::stream<PE_v16>& w2_last) {
    #pragma HLS INLINE off
    Drain_W2: for (int col = 0; col < DENSE_COLS_2; col++) {
        #pragma HLS PIPELINE II=1
        #pragma HLS LOOP_TRIPCOUNT avg=DENSE_COLS_2 max=DENSE_COLS_2
        (void)w2_last.read();
    }
}

void collect_output(
    hls::stream<result_element> cu_out[NUM_CUS_XW],
    hls::stream<PE_v16>& one_res_col,
    int actual_nodes
) {
    PE_type res_col_buf[Sparse_X_Rows];
    #pragma HLS ARRAY_PARTITION variable=res_col_buf cyclic factor=8 dim=1
    #pragma HLS DEPENDENCE variable=res_col_buf intra false
    #pragma HLS DEPENDENCE variable=res_col_buf inter false
    #pragma HLS BIND_STORAGE variable=res_col_buf type=ram_t2p impl=uram latency=1

    const int NUM_BANKS = 8;
    const int INIT_ITERS_MAX = (Sparse_X_Rows + NUM_BANKS - 1) / NUM_BANKS;
    const int INIT_ITERS = (actual_nodes + NUM_BANKS - 1) / NUM_BANKS;
    const int actual_buf_rows = INIT_ITERS * NUM_BANKS;

    ini_col: for (int iter = 0; iter < INIT_ITERS; iter++) {
        #pragma HLS PIPELINE II=2
        #pragma HLS LOOP_TRIPCOUNT avg=INIT_ITERS_MAX max=INIT_ITERS_MAX

        INIT_BANKS: for (int bank = 0; bank < NUM_BANKS; bank++) {
            #pragma HLS UNROLL
            int idx = iter * NUM_BANKS + bank;
            if (idx < actual_buf_rows) {
                res_col_buf[idx] = 0;
            }
        }
    }

    One_column: for (int col = 0; col < DENSE_COLS_2; col++) {
        #pragma HLS LOOP_TRIPCOUNT avg=DENSE_COLS_2 max=DENSE_COLS_2

        bool cu_done[NUM_CUS_XW];
        #pragma HLS ARRAY_PARTITION variable=cu_done complete dim=1

        INIT_CU_DONE: for (int i = 0; i < NUM_CUS_XW; i++) {
            #pragma HLS UNROLL
            cu_done[i] = false;
        }

        bool all_done = false;

        COLLECT_LOOP: while (!all_done) {
            #pragma HLS LOOP_TRIPCOUNT avg=(NUM_CUS_XW*MAX_ROWS_PER_CU_A) max=(NUM_CUS_XW*MAX_ROWS_PER_CU_A)
            #pragma HLS PIPELINE II=2

            POLL_CUS: for (int cu = 0; cu < NUM_CUS_XW; cu++) {
                #pragma HLS UNROLL

                if (!cu_done[cu] && !cu_out[cu].empty()) {
                    result_element elem = cu_out[cu].read();
                    if (elem.is_col_end) {
                        cu_done[cu] = true;
                    } else {
                        res_col_buf[elem.row_idx] = elem.value;
                    }
                }
            }

            all_done = cu_done[0] && cu_done[1] && cu_done[2] && cu_done[3];
        }

        const int ROWS_PER_PACKET = 16;
        const int NUM_PACKETS_MAX = Sparse_X_Rows / ROWS_PER_PACKET;
        const int NUM_PACKETS = (actual_nodes + ROWS_PER_PACKET - 1) / ROWS_PER_PACKET;

        OUTPUT_COL: for (int pkt = 0; pkt < NUM_PACKETS; pkt++) {
            #pragma HLS PIPELINE II=1
            #pragma HLS LOOP_TRIPCOUNT avg=NUM_PACKETS_MAX max=NUM_PACKETS_MAX

            PE_v16 col_packet;
            PACK_LOOP: for (int i = 0; i < ROWS_PER_PACKET; i++) {
                #pragma HLS UNROLL
                col_packet[i] = res_col_buf[pkt * ROWS_PER_PACKET + i];
            }

            one_res_col.write(col_packet);
        }
    }
}

void X1W2_stream(
    hls::stream<L1_packet> left_input[NUM_CUS_A],
    PE_v16* dense_W2,
    hls::stream<PE_v16>& output,
    int actual_nodes
) {
    hls::stream<PE_v16> w2_chain[NUM_CUS_XW + 1];
    #pragma HLS STREAM variable=w2_chain depth=16

    hls::stream<result_element> cu_out[NUM_CUS_XW];
    #pragma HLS STREAM variable=cu_out depth=4096

    #pragma HLS dataflow

    Broadcast_dense_col(dense_W2, w2_chain[0]);

    X1W2_unit(
        left_input[0],
        w2_chain[0],
        w2_chain[1],
        cu_out[0]
    );

    X1W2_unit(
        left_input[1],
        w2_chain[1],
        w2_chain[2],
        cu_out[1]
    );

    X1W2_unit(
        left_input[2],
        w2_chain[2],
        w2_chain[3],
        cu_out[2]
    );

    X1W2_unit(
        left_input[3],
        w2_chain[3],
        w2_chain[4],
        cu_out[3]
    );

    drain_w2_chain(w2_chain[4]);

    collect_output(cu_out, output, actual_nodes);
}
