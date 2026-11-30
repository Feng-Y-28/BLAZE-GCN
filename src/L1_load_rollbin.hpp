#include"common.hpp"

struct row_assignment {
    S_idx nnz_count;
    S_rptr row_start;
    S_idx target_cu;
};

template<int NUM_CUS_A>
void cache_rowptr_and_greedy_assign(
    S_rptr_v16* row_ptr,
    int actual_nodes,
    hls::stream<row_assignment>& assignments_stream
) {
    #pragma HLS INLINE off

    S_rptr local_row_ptr[Sparse_A_Rows];
    #pragma HLS ARRAY_PARTITION variable=local_row_ptr cyclic factor=4 dim=1
    #pragma HLS BIND_STORAGE variable=local_row_ptr type=RAM_T2P impl=BRAM

    S_idx load0 = 0;
    S_idx load1 = 0;
    S_idx load2 = 0;
    S_idx load3 = 0;

    // Include the terminal CSR pointer for the last row.
    const int NUM_VECS = (actual_nodes + 1 + 15) / 16;
    CACHE_ROW_PTR: for (int v = 0; v < NUM_VECS; v++) {
        #pragma HLS LOOP_TRIPCOUNT avg=(Sparse_A_Rows/16) max=(Sparse_A_Rows/16)
        #pragma HLS PIPELINE II=4

        S_rptr_v16 vec = row_ptr[v];

        UNPACK_ROW_PTR: for (int j = 0; j < 16; j++) {
            #pragma HLS UNROLL
            local_row_ptr[v * 16 + j] = vec[j];
        }
    }

    S_rptr prev_row_end = local_row_ptr[0];
    int next_idx = 1;
    GREEDY_ASSIGNMENT: for (int i = 0; i < actual_nodes; i++) {
        #pragma HLS LOOP_TRIPCOUNT avg=MAX_NODES max=MAX_NODES
        #pragma HLS PIPELINE II=2
        S_rptr row_start = prev_row_end;
        S_rptr row_end = local_row_ptr[next_idx];
        next_idx++;
        prev_row_end = row_end;
        S_idx nnz_count = (S_idx)(row_end - row_start);
        S_idx pack_count = (nnz_count + 1) >> 1;

        S_idx pair01_load = load0;
        S_idx pair01_cu = 0;
        if (load1 < load0) {
            pair01_load = load1;
            pair01_cu = 1;
        }

        S_idx pair23_load = load2;
        S_idx pair23_cu = 2;
        if (load3 < load2) {
            pair23_load = load3;
            pair23_cu = 3;
        }

        bool second_pair_is_smaller = (pair23_load < pair01_load);
        S_idx min_load = second_pair_is_smaller ? pair23_load : pair01_load;
        S_idx min_cu = second_pair_is_smaller ? pair23_cu : pair01_cu;

        row_assignment assign;
        assign.nnz_count = nnz_count;
        assign.row_start = row_start;
        assign.target_cu = min_cu;
        assignments_stream.write(assign);

        switch (min_cu) {
            case 0:
                load0 += pack_count;
                break;
            case 1:
                load1 += pack_count;
                break;
            case 2:
                load2 += pack_count;
                break;
            default:
                load3 += pack_count;
                break;
        }
    }
}

template<int NUM_CUS_A>
void cache_colidx_and_dispatch_seq(
    S_idx_v32* col_idx,
    int actual_nodes,
    int actual_a_nnz,
    hls::stream<row_assignment>& assignments_stream,
    hls::stream<work_pack> work_out[NUM_CUS_A],
    hls::stream<work_pack> work_out_to_L2[NUM_CUS_A],
    int col_boundary
) {
    #pragma HLS INLINE off

    S_idx local_col_idx[A_NNZ];
    #pragma HLS ARRAY_PARTITION variable=local_col_idx cyclic factor=4 dim=1

    row_assignment local_assignments[MAX_NODES];

    const int NUM_COL_VECS_MAX = (A_NNZ + 31) / 32;
    const int num_col_vecs = (actual_a_nnz + 31) / 32;

    CACHE_COL_IDX: for (int v = 0; v < num_col_vecs; v++) {
        #pragma HLS LOOP_TRIPCOUNT avg=(A_NNZ/32) max=(A_NNZ/32)
        #pragma HLS PIPELINE II=8

        S_idx_v32 vec = col_idx[v];

        UNPACK_COL_IDX: for (int j = 0; j < 32; j++) {
            #pragma HLS UNROLL factor=4
            int idx = v * 32 + j;
            if (idx < A_NNZ) {
                local_col_idx[idx] = vec[j];
            }
        }
    }
    (void)NUM_COL_VECS_MAX;

    DRAIN_AND_DISPATCH_L1: for (int assign_idx = 0; assign_idx < actual_nodes; assign_idx++) {
        #pragma HLS LOOP_TRIPCOUNT avg=MAX_NODES max=MAX_NODES
        row_assignment assign = assignments_stream.read();
        local_assignments[assign_idx] = assign;

        S_idx nnz_count = assign.nnz_count;
        S_rptr row_start = assign.row_start;
        S_idx target_cu = assign.target_cu;
        S_idx row_id = assign_idx;

        S_rptr col_idx_pos = row_start;
        S_idx remaining = nnz_count;
        S_idx pack_count = (nnz_count + 1) >> 1;

        SEND_ROW_PACKS_L1: for (int p = 0; p < pack_count; p++) {
            #pragma HLS LOOP_TRIPCOUNT avg=AVG_PACKS_PER_ROW_A max=MAX_PACKS_PER_ROW_A
            #pragma HLS PIPELINE
            work_pack pack;
            pack.row_idx = row_id;
            int send_count = (remaining >= S_idx(2)) ? 2 : int(remaining);

            PACK_COLS_L1: for (int i = 0; i < 2; i++) {
                #pragma HLS UNROLL
                if (i < send_count) {
                    pack.col_idx[i] = local_col_idx[col_idx_pos + i];
                } else {
                    pack.col_idx[i] = 0;
                }
            }

            remaining -= S_idx(send_count);
            col_idx_pos += S_rptr(send_count);
            pack.both_valid = (send_count == 2);
            pack.last = false;

            work_out[target_cu].write(pack);
        }
    }

    work_pack end_pack;
    end_pack.row_idx = Sparse_end;
    end_pack.col_idx[0] = 0;
    end_pack.col_idx[1] = 0;
    end_pack.both_valid = false;
    end_pack.last = true;

    END_L1: for (int cu = 0; cu < NUM_CUS_A; cu++) {
        #pragma HLS UNROLL
        work_out[cu].write(end_pack);
    }

    // Replay the cached assignments only after every L1 stream has received its end packet.
    DISPATCH_L2: for (int assign_idx = 0; assign_idx < actual_nodes; assign_idx++) {
        #pragma HLS LOOP_TRIPCOUNT avg=MAX_NODES max=MAX_NODES
        row_assignment assign = local_assignments[assign_idx];

        S_idx nnz_count = assign.nnz_count;
        S_rptr row_start = assign.row_start;
        S_idx target_cu = assign.target_cu;
        S_idx row_id = assign_idx;

        S_rptr col_idx_pos = row_start;
        S_idx remaining = nnz_count;
        S_idx pack_count = (nnz_count + 1) >> 1;

        SEND_ROW_PACKS_L2: for (int p = 0; p < pack_count; p++) {
            #pragma HLS LOOP_TRIPCOUNT avg=AVG_PACKS_PER_ROW_A max=MAX_PACKS_PER_ROW_A
            #pragma HLS PIPELINE
            work_pack pack;
            pack.row_idx = row_id;
            int send_count = (remaining >= S_idx(2)) ? 2 : int(remaining);

            PACK_COLS_L2: for (int i = 0; i < 2; i++) {
                #pragma HLS UNROLL
                if (i < send_count) {
                    pack.col_idx[i] = local_col_idx[col_idx_pos + i];
                } else {
                    pack.col_idx[i] = 0;
                }
            }

            remaining -= S_idx(send_count);
            col_idx_pos += S_rptr(send_count);
            pack.both_valid = (send_count == 2);
            pack.last = false;

            work_out_to_L2[target_cu].write(pack);
        }
    }

    END_L2: for (int cu = 0; cu < NUM_CUS_A; cu++) {
        #pragma HLS UNROLL
        work_out_to_L2[cu].write(end_pack);
    }

    (void)col_boundary;
}

template<int NUM_CUS_A>
void CSR_of_edge(
    S_rptr_v16* row_ptr,
    S_idx_v32* col_idx,
    hls::stream<work_pack> work_out[NUM_CUS_A],
    hls::stream<work_pack> work_out_to_L2[NUM_CUS_A],
    int col_boundary,
    int actual_nodes,
    int actual_a_nnz
) {
    hls::stream<row_assignment> assignments_stream;
    #pragma HLS STREAM variable=assignments_stream depth=4096

    #pragma HLS dataflow

    cache_rowptr_and_greedy_assign<NUM_CUS_A>(
        row_ptr,
        actual_nodes,
        assignments_stream
    );

    cache_colidx_and_dispatch_seq<NUM_CUS_A>(
        col_idx,
        actual_nodes,
        actual_a_nnz,
        assignments_stream,
        work_out,
        work_out_to_L2,
        col_boundary
    );
}

inline void APPLY_RELU(PE_v16& vec) {
    #pragma HLS INLINE
    for (int i = 0; i < 16; i++) {
        #pragma HLS UNROLL
        vec[i] = (vec[i] < (PE_type)0) ? (PE_type)0 : vec[i];
    }
}

template<int ID, int one_col_size=Sparse_X_Rows, int MAX_PACKS=MAX_PACKS_PER_CU_A, int NUM_OUTPUT_COLS=16>
void CU_A_unit_stream(
    hls::stream<work_pack>& work_in,
    hls::stream<PE_v16>& col_stream,
    hls::stream<PE_v16>& col_to_next,
    hls::stream<L1_packet>& result_out,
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
    #pragma HLS BIND_STORAGE variable=col_buffer type=RAM_T2P impl=URAM latency=1
    #pragma HLS ARRAY_PARTITION variable=col_buffer cyclic factor=2 dim=1
    #pragma HLS ARRAY_RESHAPE variable=col_buffer complete dim=2

    work_pack pack_storage[MAX_PACKS];
    #pragma HLS bind_storage variable=pack_storage type=RAM_2P impl=BRAM

    int stored_packs = 0;
    bool end_received = false;

    RECEIVE_PACKS: while (!end_received) {
        #pragma HLS LOOP_TRIPCOUNT avg=MAX_PACKS max=MAX_PACKS
        #pragma HLS PIPELINE II=1

        work_pack incoming = work_in.read();
        if (incoming.last) {
            end_received = true;
        } else {
            pack_storage[stored_packs++] = incoming;
        }
    }

    PE_v16 first_row_result;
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

        RECEIVE_XW_COL: for (int rows = 0; rows < num_row_chunks_runtime; rows++) {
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
        APPLY_RELU(first_row_result);
        result_out.write(pack_L1_packet(first_row_result, first_row_idx, false));
    }

    PE_v16 vec_result;
    bool row_active = false;
    S_idx active_row = 0;

    PROCESS_PACK_STREAM: for (int pack_cursor = first_row_end; pack_cursor < stored_packs; pack_cursor++) {
        #pragma HLS LOOP_TRIPCOUNT avg=MAX_PACKS_PER_CU_A max=MAX_PACKS_PER_CU_A
        #pragma HLS PIPELINE II=1

        work_pack const& pack_local = pack_storage[pack_cursor];
        S_idx row_id = pack_local.row_idx;

        if (!row_active || row_id != active_row) {
            if (row_active) {
                APPLY_RELU(vec_result);
                result_out.write(pack_L1_packet(vec_result, active_row, false));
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
        APPLY_RELU(vec_result);
        result_out.write(pack_L1_packet(vec_result, active_row, false));
    }

    PE_v16 dummy_data;
    INIT_DUMMY: for (int i = 0; i < NUM_OUTPUT_COLS; i++) {
        #pragma HLS UNROLL
        dummy_data[i] = PE_type(0);
    }
    result_out.write(pack_L1_packet(dummy_data, S_idx(0), true));
}
