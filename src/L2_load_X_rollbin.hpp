#include"common.hpp"

inline void find_max_stage(
    hls::stream<softmax_pack>& in_stream,
    hls::stream<PE_type>& max_stream,
    hls::stream<softmax_pack>& data_fifo
) {
    bool done = false;

    softmax_pack pack;
    #pragma HLS ARRAY_PARTITION variable=pack.data complete dim=1

    FIND_MAX_LOOP: while (!done) {
        #pragma HLS LOOP_TRIPCOUNT avg=MAX_ROWS_PER_CU_A max=MAX_ROWS_PER_CU_A
        #pragma HLS PIPELINE II=4

        pack = in_stream.read();

        if (pack.is_end) {
            data_fifo.write(pack);
            max_stream.write(PE_type(0));
            done = true;
        } else {
            PE_type v[8];
            #pragma HLS ARRAY_PARTITION variable=v complete dim=1
            for (int i = 0; i < 8; i++) {
                #pragma HLS UNROLL
                v[i] = pack.data[i];
            }

            PE_type m01 = (v[0] > v[1]) ? v[0] : v[1];
            PE_type m23 = (v[2] > v[3]) ? v[2] : v[3];
            PE_type m45 = (v[4] > v[5]) ? v[4] : v[5];
            PE_type m67 = (v[6] > v[7]) ? v[6] : v[7];
            PE_type m0123 = (m01 > m23) ? m01 : m23;
            PE_type m4567 = (m45 > m67) ? m45 : m67;
            PE_type max_val = (m0123 > m4567) ? m0123 : m4567;

            max_stream.write(max_val);
            data_fifo.write(pack);
        }
    }
}

inline void compute_stage(
    hls::stream<softmax_pack>& data_fifo,
    hls::stream<PE_type>& max_stream,
    hls::stream<softmax_pack>& out_stream
) {
    bool done = false;
    COMPUTE_LOOP: while (!done) {
        #pragma HLS LOOP_TRIPCOUNT avg=MAX_ROWS_PER_CU_A max=MAX_ROWS_PER_CU_A
        #pragma HLS PIPELINE II=4

        softmax_pack pack = data_fifo.read();
        PE_type max_val = max_stream.read();

        if (pack.is_end) {
            softmax_pack end_pkt;
            end_pkt.is_end = true;
            out_stream.write(end_pkt);
            done = true;
        } else {
            PE_v8& vec = pack.data;

            PE_type shifted[8];
            PE_type exp_vals[8];
            #pragma HLS ARRAY_PARTITION variable=shifted complete
            #pragma HLS ARRAY_PARTITION variable=exp_vals complete

            PE_type sum_exp = 0;
            for (int i = 0; i < 8; i++) {
                #pragma HLS UNROLL factor=2
                shifted[i] = vec[i] - max_val;
                exp_vals[i] = hls::exp(shifted[i]);
                sum_exp += exp_vals[i];
            }

            PE_type log_sum = hls::log(sum_exp);

            PE_v8 result;
            for (int i = 0; i < 8; i++) {
                #pragma HLS UNROLL factor=2
                result[i] = shifted[i] - log_sum;
            }

            softmax_pack out_pkt;
            out_pkt.data = result;
            out_pkt.row_idx = pack.row_idx;
            out_pkt.is_end = false;
            out_stream.write(out_pkt);
        }
    }
}

inline void log_softmax_stream(
    hls::stream<softmax_pack>& in_stream,
    hls::stream<softmax_pack>& out_stream
) {
    #pragma HLS DATAFLOW

    hls::stream<PE_type> max_stream;
    hls::stream<softmax_pack> data_fifo;
    #pragma HLS STREAM variable=max_stream depth=16
    #pragma HLS STREAM variable=data_fifo depth=16

    find_max_stage(in_stream, max_stream, data_fifo);

    compute_stage(data_fifo, max_stream, out_stream);
}

template<int ID, int one_col_size=Sparse_X_Rows, int MAX_PACKS=MAX_PACKS_PER_CU_A, int NUM_OUTPUT_COLS=8>
void CU_A_unit_stream_L2(
    hls::stream<work_pack>& work_in,
    hls::stream<PE_v16>& col_stream,
    hls::stream<PE_v16>& col_to_next,
    hls::stream<softmax_pack>& raw_out,
    int actual_nodes
) {
    #pragma HLS INLINE off

    const int ROWS_PER_PACK = 16;
    const int NUM_ROW_CHUNKS_MAX = one_col_size / ROWS_PER_PACK;
    const int num_row_chunks_runtime = (actual_nodes + 15) / 16;

    PE_type temp_col[one_col_size];
    #pragma HLS BIND_STORAGE variable=temp_col type=RAM_2P impl=BRAM
    #pragma HLS ARRAY_RESHAPE variable=temp_col cyclic factor=16 dim=1

    PE_type col_buffer[one_col_size][NUM_OUTPUT_COLS];
    #pragma HLS BIND_STORAGE variable=col_buffer type=RAM_T2P impl=URAM
    #pragma HLS ARRAY_PARTITION variable=col_buffer cyclic factor=2 dim=1
    #pragma HLS ARRAY_RESHAPE variable=col_buffer complete dim=2

    // Drain sparse work before waiting for dense columns so the dispatcher can finish.
    work_pack pack_storage[MAX_PACKS];
    #pragma HLS bind_storage variable=pack_storage type=RAM_2P impl=BRAM

    int stored_packs = 0;
    bool end_received = false;

    RECEIVE_PACKS: while(!end_received) {
        #pragma HLS LOOP_TRIPCOUNT avg=MAX_PACKS max=MAX_PACKS
        #pragma HLS PIPELINE II=1

        work_pack incoming = work_in.read();
        if (incoming.last) {
            end_received = true;
        } else {
            pack_storage[stored_packs++] = incoming;
        }
    }

    PE_v8 first_row_result;
    INIT_FIRST_RESULT: for (int i = 0; i < NUM_OUTPUT_COLS; i++) {
        #pragma HLS UNROLL
        first_row_result[i] = 0;
    }

    S_idx first_row_idx = (stored_packs > 0) ? pack_storage[0].row_idx : S_idx(0);
    int first_row_end = 0;

    FIND_FIRST_ROW_RANGE: for (int i = 0; i < stored_packs; i++) {
        #pragma HLS LOOP_TRIPCOUNT min=1 avg=4 max=139
        if (pack_storage[i].row_idx != first_row_idx) {
            break;
        }
        first_row_end++;
    }

    PROCESS_COLS: for (int col_idx = 0; col_idx < NUM_OUTPUT_COLS; col_idx++) {
        #pragma HLS LOOP_TRIPCOUNT avg=NUM_OUTPUT_COLS max=NUM_OUTPUT_COLS

        RECEIVE_X1W2_COL: for (int rows = 0; rows < num_row_chunks_runtime; rows++) {
            #pragma HLS LOOP_TRIPCOUNT avg=NUM_ROW_CHUNKS_MAX max=NUM_ROW_CHUNKS_MAX
            #pragma HLS PIPELINE II=1
            PE_v16 col_packet = col_stream.read();
            col_to_next.write(col_packet);
            for (int lane = 0; lane < 16; lane++) {
                #pragma HLS UNROLL
                temp_col[rows * 16 + lane] = col_packet[lane];
            }
        }

        const int transfer_rows = num_row_chunks_runtime * 16;
        TRANSFER_TO_BUFFER: for (int r = 0; r < transfer_rows; r++) {
            #pragma HLS LOOP_TRIPCOUNT avg=Sparse_X_Rows max=Sparse_X_Rows
            #pragma HLS PIPELINE II=1
            #pragma HLS UNROLL factor=4
            col_buffer[r][col_idx] = temp_col[r];
        }

        PE_type acc = 0;
        PROCESS_FIRST_ROW: for (int p = 0; p < first_row_end; p++) {
            #pragma HLS LOOP_TRIPCOUNT min=1 avg=2 max=139
            #pragma HLS PIPELINE II=2
            work_pack const& pack = pack_storage[p];
            S_idx idx0 = pack.col_idx[0];
            S_idx idx1 = pack.col_idx[1];
            PE_type val0 = col_buffer[idx0][col_idx];
            PE_type val1 = pack.both_valid ? col_buffer[idx1][col_idx] : PE_type(0);
            acc += val0 + val1;
        }
        first_row_result[col_idx] = acc;
    }

    if (first_row_end > 0) {
        softmax_pack first_pack;
        first_pack.data = first_row_result;
        first_pack.row_idx = first_row_idx;
        first_pack.is_end = false;
        raw_out.write(first_pack);
    }

    PE_v8 vec_result;
    bool row_active = false;
    S_idx active_row = 0;

    PROCESS_PACK_STREAM: for (int pack_cursor = first_row_end; pack_cursor < stored_packs; pack_cursor++) {
        #pragma HLS LOOP_TRIPCOUNT avg=MAX_PACKS_PER_CU_A max=MAX_PACKS_PER_CU_A
        #pragma HLS PIPELINE II=1

        work_pack const& pack_local = pack_storage[pack_cursor];
        S_idx row_id = pack_local.row_idx;

        if (!row_active || row_id != active_row) {
            if (row_active) {
                softmax_pack out_pack;
                out_pack.data = vec_result;
                out_pack.row_idx = active_row;
                out_pack.is_end = false;
                raw_out.write(out_pack);
            }
            active_row = row_id;
            row_active = true;
            RESET_ACCUM: for (int i = 0; i < NUM_OUTPUT_COLS; i++) {
                #pragma HLS UNROLL
                vec_result[i] = 0;
            }
        }

        int idx0 = pack_local.col_idx[0];
        int idx1 = pack_local.col_idx[1];
        bool both = pack_local.both_valid;

        LOAD_AND_MAC_STREAM: for (int c = 0; c < NUM_OUTPUT_COLS; c++) {
            #pragma HLS UNROLL
            PE_type val0 = col_buffer[idx0][c];
            PE_type val1 = both ? col_buffer[idx1][c] : PE_type(0);
            vec_result[c] += val0 + val1;
        }
    }

    if (row_active) {
        softmax_pack last_pack;
        last_pack.data = vec_result;
        last_pack.row_idx = active_row;
        last_pack.is_end = false;
        raw_out.write(last_pack);
    }

    softmax_pack end_pack;
    end_pack.is_end = true;
    raw_out.write(end_pack);
}

static inline void drain_out_L2(hls::stream<PE_v16> &dense_col_out, int actual_nodes) {
    const int NUM_ROW_CHUNKS = (actual_nodes + 15) / 16;
    const int NUM_OUTPUT_COLS_L2 = 8;
    int total_vectors = NUM_OUTPUT_COLS_L2 * NUM_ROW_CHUNKS;

    Drain_Loop_L2: for (int i = 0; i < total_vectors; i++) {
        #pragma HLS LOOP_TRIPCOUNT avg=(8*Sparse_X_Rows/16) max=(8*Sparse_X_Rows/16)
        #pragma HLS PIPELINE II=1
        dense_col_out.read();
    }
}
