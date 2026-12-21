// src/models/mistral5/prompt.hpp - the Mistral 5 prompt path (one for every session; one read at a time): a read of more rows than a window runs in chunks of
// up to kMaxChunk rows (fewer for a shorter read: the buffers are sized to it), each one forward of the session's blocks
// over chunk-wide buffers (the DeltaProduct states kept as the rows go). The MXFP8 products run on the FP8 block-scaled
// tensor cores (prefill/moe_mxfp8.hpp), the BF16 ones on cuBLAS with the rows rounded to BF16, the routed experts' MXFP4
// codes widened to E4M3 against MXFP8 rows on the same tensor cores (W4A8), grouped by expert and read in place: the
// card's from the tier, the others copied from the RAM tier into a staging two layers ahead. The squared ReLU of the MLPs
// and the routed experts runs in the up product's epilogue, which writes the down product's MXFP8 rows. The path's
// buffers and the staging are borrowed from the tier's copies while prompts are read (ExpertTier::lend) and given back
// when the conversation decodes again (end).
#pragma once

#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "basalt/prefill/moe_mxfp8.hpp"

namespace basalt::kernels {
struct RouterArgs;
}
namespace basalt::prefill::mmq {
class Context;
}

namespace basalt::models::mistral5 {

class Session;
struct Work;

/// The device buffers of a run of routed-expert products over up to max_pairs (row, slot) pairs.
struct ExpertBufs {
    void* sort_scr = nullptr;
    int32_t *bounds = nullptr, *tok = nullptr, *dst = nullptr, *exp = nullptr, *blk = nullptr;   // [n_expert + 1], [max_pairs] x 3, [n_expert + 1]
    void* xq_h = nullptr;   // MXFP8 planes of H [max_pairs][n_ff_exp]
    /// The MXFP8 hidden planes shared with the dense MLP and the mixer's projection.
    static size_t hidden_bytes(const Geometry& g, int rows);
};

/// The routed experts of `rows` rows' choices ids [rows][n_used] (a negative id: a pair another card computes, left out)
/// over the layer's blobs (device tables [n_expert] of the up and down matrices' addresses): the pairs sorted by expert,
/// the up product (W4A8) on the rows of xq_lat (MXFP8 planes of lat_rows latent rows, gathered by token) with the
/// squared ReLU into H's MXFP8 planes in its epilogue, the down product's FP32 rows to out [pair = row * n_used + slot]
/// [n_latent]. The buffers hold max_pairs pairs (rows * n_used at least) and size the products' grids.
void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st);

class PromptPath {
public:
    static constexpr int kMaxChunk = 16384;
    static constexpr int kMaxHybridChunk = 32768;
    static constexpr int kHomeChunk = 8192;   // the chunk held beside the tier and elastic KV (as DeepSeek/ERNIE hold 8192)
    static constexpr int kMinChunk = 512;
    static constexpr int kSbRing = 8;

    explicit PromptPath(Mistral5Model& m);
    ~PromptPath();
    bool init(std::string& err);
    /// The device bytes it keeps for good (the rest is borrowed while prompts are read).
    static uint64_t bytes(const Geometry&, int64_t) { return 0; }
    /// The device bytes of the prompt path's work buffers for a chunk of `rows` rows, beside its margin.
    static uint64_t buffer_bytes(const Geometry& g, int64_t context, int rows);
    /// The free device bytes held for at least kHomeChunk rows' buffers and margin (wider chunks use extra room).
    static uint64_t reserve_bytes(const Geometry& g, int64_t context);

    /// Before a read of `rows` more rows: the tier lends the room, the buffers (for up to kMaxChunk of them) and the
    /// staging open and the experts' tables are written. Nothing when already begun with buffers that wide.
    /// On a memory shortage, restore the tier and set windows for the rest of this read.
    bool begin(cudaStream_t st, int rows, bool& windows, std::string& err);
    /// The rows a chunk of the open buffers takes.
    int chunk_rows() const { return rows_; }
    /// A pass: up to pass_cap() chunks of chunk_rows() rows, each with its own streams and rows (use), run block by
    /// block, so every chunk of the pass reads each layer's staged experts and those off the card are copied in once a
    /// pass rather than once a chunk. 1 when no expert is off the card or there is no room beside the buffers.
    int pass_cap() const { return (int) pass_streams_.size(); }
    /// The most chunks of a read handed to the path at once, so at most that many rows (times kMaxChunk) to begin().
    int pass_limit() const;
    /// The work's streams and rows to chunk `s` of the pass.
    void use(int s);
    /// Keep each layer's staging after its experts run: every chunk of a pass but its last.
    void hold(bool h) { hold_ = h; }
    /// The room back to the tier (its copies refilled); before a window decodes.
    bool end(cudaStream_t st, std::string& err);
    bool began() const { return began_; }
    /// The device bytes the open buffers and staging hold (0 when not begun): room the prompt already took.
    uint64_t held_bytes() const;
    Work& work() { return *w_; }

    /// The chunk's tokens (null: picture rows) and positions pos0.. to the work's io.
    void stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    /// The first two MoE layers' staging copies, at a chunk's start.
    void start(cudaStream_t st);
    /// y [rows][m.rows] = x [rows][m.K] . m^T on the FP8 tensor cores.
    void mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st);
    /// y [rows][down.rows] = relu2(x . up^T) . down^T (the squared ReLU with the model's soft clamp): H goes from the up
    /// product's epilogue to MXFP8 planes, never to FP32 rows.
    void mlp(const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st);
    /// y [rows][ld_y] = x [rows][K] . w^T (w BF16 [n_out][K], K at most the model width) on the BF16 tensor cores.
    void bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y, cudaStream_t st);
    /// The router and the latent projection of the rows' normed inputs `x` [rows][n_embd]: x rounded to BF16 once for
    /// both products (lat [rows][n_latent] = x . lat_down^T); the router's scores from x's BF16 split hi + lo (two
    /// products, near-FP32), then its choice (ids, rw) as kernels::router_select makes it.
    void route(const float* x, int rows, const uint16_t* router, const float* bias, const basalt::kernels::RouterArgs& ra,
               const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st);
    /// A MoE layer's latent rows `lat` [rows][n_latent] rounded to its experts' MXFP8 input planes (lat_planes()).
    void latent(const float* lat, int rows, cudaStream_t st);
    const void* lat_planes() const { return xq_lat_; }
    /// The routed experts of MoE layer `l` on the planes latent() wrote: choices `ids` [rows][k] (expert_products) into
    /// `out` [rows * k][n_latent] (row r * k + slot); then the layer's staging is free for the layer two after it.
    void experts(int l, const int32_t* ids, int rows, float* out, cudaStream_t st);

    // ---- hybrid MMQ + sub-batched MoE prefill (IQ4_NL/IQ4_XS dense + mixed MXFP4/Q3_K/Q2_K experts) ----
    bool hybrid_mode() const;
    int max_chunk() const { return hybrid_mode() ? kMaxHybridChunk : kMaxChunk; }
    bool hybrid_active() const { return hybrid_; }
    int hybrid_micro_rows() const { return hybrid_micro_; }
    int hybrid_chunk_rows() const { return hybrid_super_; }
    void hybrid_load_streams(int r0, int n, float* dst, cudaStream_t st) const;
    void hybrid_store_streams(int r0, int n, const float* src, cudaStream_t st) const;
    float* hybrid_lat() const { return hy_lat_; }
    float* hybrid_sum_lat() const { return hy_sum_lat_; }
    int32_t* hybrid_ids() const { return hy_ids_; }
    float* hybrid_rw() const { return hy_rw_; }
    /// Runs layer `l`'s experts over all `T` rows (`lat [T][LT]`, `ids/rw [T][k]`), accumulating weighted outputs into
    /// `sum_lat [T][LT]` (zeroed inside). VRAM MXFP4 homes run on FP8 tensor cores while RAM experts double-buffer
    /// through `staging_` into MMQ int8 tensor cores (or FP8 for spilled MXFP4).
    void hybrid_experts(int l, const float* lat, const int32_t* ids, const float* rw, int T, float* sum_lat,
                        cudaStream_t st);
    struct HybridProf {
        bool on = false;
        double non_moe_ms = 0, phase_a_ms = 0, sort_ms = 0, vram_ms = 0;
        double ram_copy_wait_ms = 0, ram_dq_ms = 0, ram_mmq_ms = 0;
        double c_mixer_ms = 0, c_gdp_ms = 0, c_gdp_gemm_ms = 0, c_gdp_scan_ms = 0;
        double c_sdsa_ms = 0, c_sdsa_gemm_ms = 0, c_sdsa_attn_ms = 0, c_shared_ms = 0, c_latup_ms = 0;
        uint64_t ram_bytes = 0, ram_copies = 0, ram_batches = 0, vram_batches = 0;
    };
    HybridProf& hybrid_prof() { return hy_prof_; }
    void hybrid_cache_begin();
    bool hybrid_cache_mx(const Mx8& m, void* stream);
    bool hybrid_can_batch_mx(const Mx8& m, int T, int rows) const;
    bool hybrid_mx_batched(const Mx8& m, const float* x_fp32, int rows, float* y_fp32, cudaStream_t st);
    void bf16_tmp(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                  uint16_t* xb_buf, cudaStream_t st);
    void* hybrid_sb_xq_h() const { return sb_xq_h_; }
    bool hybrid_mlp_batched(const Mx8& up, const Mx8& down, const float* x_fp32, int rows, float* y_fp32, cudaStream_t st);
    bool hybrid_can_batch_mlp(const Mx8& up, const Mx8& down, int rows) const;
    int hybrid_batch_mlp_cap(const Mx8& up, const Mx8& down, int T) const;
    void hybrid_prof_log(int T, double total_ms) const;

private:
    bool hybrid_begin(cudaStream_t st, int rows, bool& windows, std::string& err);
    cudaError_t hybrid_alloc(int super_T, int micro_R, bool gpu_streams, int max_sb_pairs, uint64_t staging_half,
                             int64_t score_cap, uint64_t blas_ws_bytes, int64_t max_mlp_rows, bool has_iq4,
                             int q2_mx_cap, bool need_mmq_experts, bool need_mlp_h);
    void gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, int rows, float* y, int64_t ld_y, bool accumulate,
                 cudaStream_t st);
    void plan_rows(int rows, cudaStream_t st);
    prefill::mxfp8::Product one(const Mx8& m, const void* act, int rows) const;
    void issue(int l);
    cudaError_t alloc_all();
    bool restore_tier(cudaStream_t st, std::string& err);
    void free_all();
    uint64_t work_bytes(int R) const;

    Mistral5Model& m_;
    std::unique_ptr<Work> w_;
    std::unique_ptr<prefill::mmq::Context> mmq_;
    cudaStream_t copy_ = nullptr;
    cudaEvent_t copied_[2] = {}, done_[2] = {}, meta_done_[kSbRing] = {}, staged_ = nullptr;
    int32_t* io_h_ = nullptr;           // pinned [2][kMaxChunk]
    std::vector<void*> bufs_;
    bool began_ = false;
    bool hybrid_ = false;
    int hybrid_micro_ = 0;
    int hybrid_super_ = 0;
    int hybrid_fit_ = kMaxHybridChunk;
    int max_sb_pairs_ = 0;
    uint64_t staging_half_ = 0;
    uint64_t held_hybrid_ = 0;
    uint64_t blas_ws_bytes_ = 0;
    uint16_t* hy_streams_d_ = nullptr;  // BF16 [T][kStreams][E] if on GPU
    uint16_t* hy_streams_h_ = nullptr;  // pinned BF16 [T][kStreams][E] if host-backed
    uint16_t* hy_stream_tmp_ = nullptr; // BF16 [micro_R][kStreams][E] staging when host-backed
    uint8_t* hy_bounce_h_[2] = {};      // pinned host bounce for pageable RAM experts
    uint64_t hy_bounce_half_ = 0;
    uint8_t* hy_q2mx_buf_ = nullptr;    // [q2_mx_cap] MXFP8-expanded Q2_K experts (also reused for IQ4_NL dense cache)
    uint64_t iq4_mx_buf_bytes_ = 0;     // usable byte size of hy_q2mx_buf_ when IQ4_NL -> MXFP8 is enabled
    uint64_t hy_cache_used_ = 0;
    std::vector<std::pair<const uint8_t*, uint64_t>> hy_cache_;
    int q2_mx_cap_ = 0;
    const uint8_t** hy_dq_src_d_[2] = {};
    uint8_t** hy_dq_dst_d_[2] = {};
    const uint8_t** hy_dq_src_h_[2] = {};
    uint8_t** hy_dq_dst_h_[2] = {};
    struct CopyPool;
    std::unique_ptr<CopyPool> copy_pool_;
    HybridProf hy_prof_;
    float* hy_lat_ = nullptr;           // [T][LT]
    float* hy_sum_lat_ = nullptr;       // [T][LT]
    int32_t* hy_ids_ = nullptr;         // [T][k]
    float* hy_rw_ = nullptr;            // [T][k]
    void* hy_xq_lat_mx_ = nullptr;      // MXFP8 planes of hy_lat_ [T][LT]
    float* hy_mlp_h_ = nullptr;         // optional dedicated MLP FP32 hidden if up.rows > gdp.conv_cols()
    float* sb_h_ = nullptr;             // [max_sb_pairs][F] FP32
    float* sb_out_ = nullptr;           // [max_sb_pairs][LT] FP32
    void* sb_xq_h_ = nullptr;           // MXFP8 or q8_1_mmq [max_sb_pairs][F]
    void* sb_xq_lat_ = nullptr;         // q8_1_mmq [max_sb_pairs][LT]
    int32_t* sb_tok_ = nullptr;         // [max_sb_pairs]
    int32_t* sb_dst_ = nullptr;         // [max_sb_pairs]
    int32_t* sb_iota_ = nullptr;        // [max_sb_pairs] 0..max_sb_pairs-1
    int32_t* sb_blk_ = nullptr;         // [n_expert + 1]
    int32_t* sb_bounds_d_[kSbRing] = {};      // [n_expert + 1]
    const void** sb_up_ptrs_d_[kSbRing] = {}; // [n_expert]
    const void** sb_dn_ptrs_d_[kSbRing] = {}; // [n_expert]
    PairSlice* sb_slices_d_[kSbRing] = {};    // [n_expert]
    int32_t* bounds_h_ = nullptr;             // pinned [n_expert + 1]
    int32_t* sb_bounds_h_[kSbRing] = {};      // pinned [n_expert + 1]
    const void** sb_up_ptrs_h_[kSbRing] = {}; // pinned [n_expert]
    const void** sb_dn_ptrs_h_[kSbRing] = {}; // pinned [n_expert]
    PairSlice* sb_slices_h_[kSbRing] = {};    // pinned [n_expert]
    struct ExpertMeta {
        uint8_t gu_type = 0, d_type = 0;
        uint64_t bytes = 0, down_off = 0;
    };
    std::vector<std::vector<ExpertMeta>> hy_meta_;   // [n_moe][n_expert]
    int rows_ = 0;                      // the open buffers' rows
    int fit_ = kMaxChunk;               // the widest buffers the card had room for in this read
    // the buffers of the products
    int32_t *bounds1_ = nullptr, *blk1_ = nullptr;   // {0, rows} and its GEMM blocks, for plan_rows_ rows
    int plan_rows_ = 0;
    void* xq_ = nullptr;                             // MXFP8 planes of a product's input
    uint16_t* xb_ = nullptr;                         // a BF16 product's input rows
    void* blas_ = nullptr;                           // cublasHandle_t
    void* blas_ws_ = nullptr;
    ExpertBufs eb_;
    void* xq_lat_ = nullptr;
    // the experts: [n_moe][n_expert] up and down matrix addresses; the staging of two layers' experts off the card
    const void** up_ptrs_ = nullptr;
    const void** dn_ptrs_ = nullptr;
    uint8_t* staging_ = nullptr;
    int stage_n_ = 0;
    struct Staged {
        int k;
        const uint8_t* host;      // null: homed on a second card (gpu-mode peer), copied in through bounce_
        uint64_t bytes;
        const uint8_t* peer = nullptr;
        int card = -1, bk = -1;   // its second card (ExpertTier::peers) and slot in the bounce
        bool batch = false;       // `host` is page-locked memory: copied in with the layer's others in one batched call
    };
    // A second card's homes have no RAM place: each crosses to page-locked memory on that card's own link, then to the
    // staging on the main card's, as the RAM tier's do (no peer access between the cards; cudaMemcpyPeer through the
    // host runs one leg after the other, slower). Pinned at init for two layers of the most homes a card holds.
    struct Bounce {
        std::vector<cudaStream_t> st;   // [card] on that card
        std::vector<cudaEvent_t> out;   // [card * 2 + layer parity] its copies out landed
        uint8_t* host = nullptr;        // [2][n] slots
        int n = 0;
    } bounce_;
    bool open_bounce(std::string& err);
    uint8_t* bounce_slot(int b, int j) const { return bounce_.host + ((size_t) b * bounce_.n + j) * m_.stage_slot(); }
    std::vector<std::vector<Staged>> ram_;           // [moe layer] the experts copied in, by staging slot
    // the pass: each chunk's streams [rows_][kStreams][E] and rows [2][rows_] (chunk 0's are the work's own)
    static constexpr int kMaxPass = 64;
    static constexpr int kPassChunks = 3;   // the chunks of a pass at most: a stop waits for the pass in hand
    std::vector<float*> pass_streams_;
    std::vector<int32_t*> pass_io_;
    bool hold_ = false;
    // the copies of one layer in one direction, queued by issue() as one batched call (flush_copies)
    std::vector<void*> batch_dst_;
    std::vector<const void*> batch_src_;
    std::vector<size_t> batch_len_;
    bool batch_ok_[3] = {true, true, true};          // [0 out to the bounce, 1 in to the staging, 2 card to card] the runtime took a batched copy
    std::vector<char> direct_;                       // [second card] its experts go card to card: each card reaches the other
    void flush_copies(cudaMemcpyKind kind, cudaStream_t st);
};

}  // namespace basalt::models::mistral5
