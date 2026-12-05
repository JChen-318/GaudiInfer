// Chunked gated delta rule (after strata/hpu/src/gdn_chunked.cpp) as a graph fragment, one chunk of C rows.
//
// Per value head h (value head h uses key head h / (HV/HK)), with S the [value][key] state entering the chunk, G the
// within-chunk cumulative log decay and Gamma = exp(G):
//   A[t][u] = beta[t] exp(G[t]-G[u]) (k[t].k[u]) for u < t;  X = (I + A)^-1 (8x8 Newton blocks, then doublings)
//   delta = X (beta v) - X (beta Gamma k) S^T;  out = (Gamma q) S^T + (exp(G[t]-G[u]) (q[t].k[u]))_{u<=t} delta
//   S' = Gamma[C-1] S + delta^T (exp(G[C-1]-G) k)
// q/k must already be L2-normalized (q also scaled); g is the log decay; everything F32.
#pragma once

#include "g2e/ops.hpp"

#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace g2e {

struct GdnChunkDims {
    uint64_t HK, HV, DK, DV;
    uint32_t B = 1;
    bool parallel_scan = false;
    bool use_vlm_inv = false;
};

// Host values of the chunk constants for C in {8, 16, 32, 64}: (name, shape, values). Names: upper [C,C],
// strict, inclusive, lower, eye, diag8, ll8.. [1,C,C].
struct GdnConstant {
    std::string name;
    Shape shape;
    std::vector<float> values;
};
std::vector<GdnConstant> gdn_chunk_constants(uint32_t C);

// Fused prefill GDN path (conv_prep + decay_prep + pure BF16 MME chunks + single-pass gate_quant; default ON,
// opt-out via G2E_OLD_PREFILL_GDN=1).
bool gdn_prefill_fast_enabled();

// Exact set of chunk64 constant names consumed by gdn_chunks_fast / gdn_chunks_prep for `d`
// (single source of truth so callers never drift out of sync with the graph's launch tensors).
std::vector<std::string> gdn_chunks_fast_const_names(const GdnChunkDims& d, bool bf16_u = true);

// Fast BF16-MME chunked GDN for C == 64 (inputs qc/kc [nc*HK, 64, 128] bf16, vc [nc*HV, 64, 128] bf16,
// g/beta [nc*64, HV] f32, state S [HV, 128, 128] f32). Returns (out_c [nc*HV, 64, 128] bf16, S' [HV, 128, 128] f32).
std::pair<TensorId, TensorId> gdn_chunks_fast(Ops& o, const std::string& prefix, uint32_t nc, const GdnChunkDims& d,
                                              const std::function<TensorId(const std::string&, Shape)>& constant,
                                              TensorId state, TensorId qc, TensorId kc, TensorId vc,
                                              TensorId g, TensorId beta);

struct GdnChunkPrep {
    TensorId u, w, qd, kd, p_intra, gl;
};
// Steps 1-4 of gdn_chunks_fast (everything before the sequential chunk state loop), returning BF16/F32 tensors
// ready for DirectPlan SRAM-resident 128-step execution.
GdnChunkPrep gdn_chunks_prep(Ops& o, const std::string& prefix, uint32_t nc, const GdnChunkDims& d,
                             const std::function<TensorId(const std::string&, Shape)>& constant,
                             TensorId qc, TensorId kc, TensorId vc, TensorId g, TensorId beta,
                             bool bf16_u = true);

// `constant(name, shape)` returns the graph tensor holding chunk constant `name` (the caller decides whether it is a
// persistent input and shares it). Returns (core [C, HV, DV], S' [HV, DV, DK]).
std::pair<TensorId, TensorId> gdn_chunk(Ops& o, const std::string& prefix, uint32_t C, const GdnChunkDims& d,
                                        const std::function<TensorId(const std::string&, Shape)>& constant,
                                        TensorId state, TensorId q, TensorId k, TensorId v, TensorId g, TensorId beta);

// nc consecutive chunks of C rows at once (q/k [nc*C, HK, DK], v [nc*C, HV, DV], g/beta [nc*C, HV]): every part that
// does not depend on the state (decays, (I + A)^-1, u, w, ...) runs batched over the chunks; only delta and the
// state update are chained chunk by chunk, and the outputs are batched again over the saved entry states.
// Returns (core [nc*C, HV, DV], S' [HV, DV, DK]).
std::pair<TensorId, TensorId> gdn_chunks(Ops& o, const std::string& prefix, uint32_t C, uint32_t nc, const GdnChunkDims& d,
                                         const std::function<TensorId(const std::string&, Shape)>& constant,
                                         TensorId state, TensorId q, TensorId k, TensorId v, TensorId g, TensorId beta);

}  // namespace g2e
