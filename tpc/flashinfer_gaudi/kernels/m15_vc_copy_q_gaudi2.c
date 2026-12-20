// SPDX-License-Identifier: Apache-2.0
// Muse-Glimmer-1.5 VeriCompact: capture target FP8 query tensor for 1 global guide layer.
// Tensors (dim 0 fastest):
//   q_in  f8 [128, Tb*16, 2]
//   q_out f8 [128, 256, 2, 3]
// Index space: [Tb]. Params: layer_slot (0..2).
void main(tensor q_in, tensor q_out, int layer_slot)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int M = get_dim_size(q_in, 1);  // Tb * 16
    const int Tb = M >> 4;

    for (int t = start[0]; t < end[0]; ++t) {
        if (t >= Tb) continue;
        const int base = t << 4;
        for (int kv = 0; kv < 2; ++kv) {
            for (int g = 0; g < 16; g += 2) {
                int5 ic = {0, base + g, kv, 0, 0};
                int5 oc = {0, base + g, kv, layer_slot, 0};
                v_f8_st_tnsr(oc, q_out, v_f8_ld_tnsr_b(ic, q_in, SW_L0CS));
            }
        }
    }
}
