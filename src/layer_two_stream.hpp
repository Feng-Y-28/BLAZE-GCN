#pragma once
#include "common.hpp"
#include "L2_load_X_rollbin.hpp"
#include <iomanip>
#include <cmath>
#include <iostream>

void L2_top_to_matrix(
    hls::stream<work_pack> l2_work_streams[NUM_CUS_A],
    hls::stream<L1_packet> L1_result_streams[NUM_CUS_A],
    PE_v16* dense_W2,
    PE_v8* out_L2,
    int actual_nodes,
    int actual_out_features
);
