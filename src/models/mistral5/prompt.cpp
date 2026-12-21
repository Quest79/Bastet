// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include "models/mistral5/prompt.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <map>
#include <set>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;

constexpr int kTypeIq4Nl = 20;
constexpr int kTypeIq4Xs = 23;
constexpr int kTypeMxfp4 = 39;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kMargin = 256 * kMiB;   // beside the path's own bytes: the products' launch scratch
constexpr uint64_t kHybridMargin = 48 * kMiB;
constexpr uint64_t kHybridMinFloor = 128 * kMiB;

int dense_ggml_type(DenseQuant q) {
    return q == DenseQuant::Iq4Xs ? kTypeIq4Xs : q == DenseQuant::Iq4Nl ? kTypeIq4Nl : -1;
}
uint64_t align256(uint64_t n) { return (n + 255ull) & ~255ull; }

// A chunk's own bytes in a pass beside chunk 0: its streams and its rows.
uint64_t pass_row_bytes(const Geometry& g) { return (uint64_t) kStreams * g.n_embd * 4 + 2 * 4; }

}  // namespace

static_assert(PromptPath::kMaxChunk == kGridRows, "a grid chunk is one chunk of the prompt path");

PromptPath::PromptPath(Mistral5Model& m) : m_(m), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    if (copy_) cudaStreamSynchronize(copy_);
    free_all();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (copy_) cudaStreamDestroy(copy_);
    const auto& peers = m_.tier()->peers();
    for (size_t c = 0; c < bounce_.st.size(); ++c) {
        int prev = 0;
        cudaGetDevice(&prev);
        cudaSetDevice(peers[c]->device());
        if (bounce_.st[c]) {
            cudaStreamSynchronize(bounce_.st[c]);
            cudaStreamDestroy(bounce_.st[c]);
        }
        for (int b = 0; b < 2; ++b)
            if (bounce_.out[c * 2 + b]) cudaEventDestroy(bounce_.out[c * 2 + b]);
        cudaSetDevice(prev);
    }
    if (bounce_.host) cudaFreeHost(bounce_.host);
}

bool PromptPath::open_bounce(std::string& err) {
    core::ExpertTier* tier = m_.tier();
    if (!tier || tier->peers().empty() || tier->peer_homes() <= 0) return true;
    const auto& peers = tier->peers();
    bounce_.st.assign(peers.size(), nullptr);
    bounce_.out.assign(peers.size() * 2, nullptr);
    int prev = 0;
    cudaGetDevice(&prev);
    bool ok = true;
    for (size_t c = 0; c < peers.size() && ok; ++c) {
        cudaSetDevice(peers[c]->device());
        ok = cudaStreamCreateWithFlags(&bounce_.st[c], cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_.out[c * 2 + 1], cudaEventDisableTiming) == cudaSuccess;
    }
    cudaSetDevice(prev);
    // a second card whose memory the main card reaches, and the other way: its experts are copied card to card in one hop in
    // place of two through the bounce. Peer access is enabled here for each pair that allows it.
    direct_.assign(peers.size(), 0);
    const auto reach = [&](int from, int to) {
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, from, to) != cudaSuccess || !can) {
            cudaGetLastError();
            return false;
        }
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(from);
        const cudaError_t e = cudaDeviceEnablePeerAccess(to, 0);
        cudaGetLastError();
        cudaSetDevice(cur);
        return e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled;
    };
    for (size_t c = 0; c < peers.size(); ++c)
        direct_[c] = reach(m_.device(), peers[c]->device()) && reach(peers[c]->device(), m_.device()) &&
                     core::peer_copy_verified(peers[c]->device(), copy_);
    basalt::log::info("basalt mistral5", "the prompt's staging copies the experts of %d of %zu second cards card to card, the others through the host",
                      (int) std::count(direct_.begin(), direct_.end(), 1), peers.size());
    const size_t bytes = (size_t) 2 * tier->peer_homes() * m_.stage_slot();
    if (!ok || cudaHostAlloc((void**) &bounce_.host, bytes, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        bounce_.host = nullptr;
        err = "cannot pin the prompt's bounce of the second card's experts (" + std::to_string(bytes >> 20) + " MiB)";
        return false;
    }
    bounce_.n = tier->peer_homes();
    return true;
}

bool PromptPath::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    for (cudaEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_})
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt's events";
            return false;
        }
    if (cudaHostAlloc((void**) &io_h_, (size_t) 2 * kMaxChunk * 4, cudaHostAllocDefault) != cudaSuccess) {
        io_h_ = nullptr;
        err = "cannot pin the prompt's staging";
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    return open_bounce(err);
}

// The bytes of the buffers alloc_all takes (the staging apart).
uint64_t PromptPath::buffer_bytes(const Geometry& g, int64_t context, int rows) {
    const int64_t R = rows, P = R * g.n_used, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);   // mx8's widest input
    Work w;
    uint64_t sum = 0;
    work_layout(w, g, rows, context, nullptr, &sum);
    sum += mx::act_bytes(R, wide);
    sum += 16 + bk::moe_sort_scratch((int) P, g.n_expert) + 2 * (uint64_t) (g.n_expert + 1) * 4 + 3 * (uint64_t) P * 4 + 6 * 256;
    sum += mx::act_bytes(R, LT);
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    sum += (uint64_t) R * g.n_embd * 2 + kBlasWorkspace;
    return sum + 32 * kMiB;   // the allocations' granules
}

uint64_t PromptPath::reserve_bytes(const Geometry& g, int64_t context) {
    return buffer_bytes(g, context, kHomeChunk) + kMargin;
}

uint64_t PromptPath::work_bytes(int rows) const { return buffer_bytes(m_.geo(), m_.context(), rows); }

cudaError_t PromptPath::alloc_all() {
    const Geometry& g = m_.geo();
    const int64_t R = rows_, P = R * g.n_used, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd);   // mx8's widest input
    bool ok = work_layout(*w_, g, rows_, m_.context(), &bufs_, nullptr);
    const auto a = [&](size_t b) { return core::device_take(bufs_, b, ok); };
    xq_ = a(mx::act_bytes(R, wide));
    bounds1_ = (int32_t*) a(8);
    blk1_ = (int32_t*) a(8);
    eb_.sort_scr = a(bk::moe_sort_scratch((int) P, g.n_expert));
    eb_.bounds = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    eb_.tok = (int32_t*) a((size_t) P * 4), eb_.dst = (int32_t*) a((size_t) P * 4), eb_.exp = (int32_t*) a((size_t) P * 4);
    eb_.xq_h = w_->proj;
    eb_.blk = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    xq_lat_ = a(mx::act_bytes(R, LT));
    up_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    dn_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    xb_ = (uint16_t*) a((size_t) R * g.n_embd * 2);
    blas_ws_bytes_ = kBlasWorkspace;
    blas_ws_ = a(kBlasWorkspace);
    if (!ok) {
        const cudaError_t status = cudaGetLastError();
        return status == cudaSuccess ? cudaErrorUnknown : status;
    }
    plan_rows_ = 0;
    return cudaSuccess;
}

void PromptPath::free_all() {
    mmq_.reset();
    for (void* p : bufs_) cudaFree(p);
    bufs_.clear();
    if (staging_) cudaFree(staging_);
    staging_ = nullptr;
    stage_n_ = 0;
    if (hy_streams_h_) cudaFreeHost(hy_streams_h_);
    hy_streams_h_ = nullptr;
    hy_streams_d_ = nullptr;
    hy_lat_ = hy_sum_lat_ = hy_rw_ = hy_mlp_h_ = sb_h_ = sb_out_ = nullptr;
    hy_ids_ = sb_tok_ = sb_dst_ = sb_iota_ = sb_blk_ = nullptr;
    hy_xq_lat_mx_ = sb_xq_h_ = sb_xq_lat_ = nullptr;
    if (bounds_h_) cudaFreeHost(bounds_h_);
    bounds_h_ = nullptr;
    for (int s = 0; s < 2; ++s) {
        sb_bounds_d_[s] = nullptr;
        sb_up_ptrs_d_[s] = sb_dn_ptrs_d_[s] = nullptr;
        sb_slices_d_[s] = nullptr;
        if (sb_bounds_h_[s]) cudaFreeHost(sb_bounds_h_[s]);
        if (sb_up_ptrs_h_[s]) cudaFreeHost(sb_up_ptrs_h_[s]);
        if (sb_dn_ptrs_h_[s]) cudaFreeHost(sb_dn_ptrs_h_[s]);
        if (sb_slices_h_[s]) cudaFreeHost(sb_slices_h_[s]);
        sb_bounds_h_[s] = nullptr;
        sb_up_ptrs_h_[s] = sb_dn_ptrs_h_[s] = nullptr;
        sb_slices_h_[s] = nullptr;
    }
    hy_meta_.clear();
    hybrid_ = false;
    hybrid_micro_ = hybrid_super_ = max_sb_pairs_ = 0;
    staging_half_ = held_hybrid_ = blas_ws_bytes_ = 0;
    *w_ = Work{};
    eb_ = ExpertBufs{};
    pass_streams_.clear();
    pass_io_.clear();
    hold_ = false;
}

int PromptPath::pass_limit() const { return kPassChunks; }

void PromptPath::use(int s) {
    w_->streams = pass_streams_[(size_t) s];
    w_->io = pass_io_[(size_t) s];
}

bool PromptPath::begin(cudaStream_t st, int rows, bool& windows, std::string& err) {
    // the buffers' rows: the read's, in steps of kMinChunk, at most kMaxChunk
    if (!began_) fit_ = kMaxChunk;   // a fresh read tries the widest buffers again
    const int want = std::min(fit_, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    if (began_ && rows_ >= want) return true;
    if (began_ && !end(st, err)) return false;
    rows_ = want;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    bool any_per_expert = false;
    for (int l = 0; l < g.n_moe; ++l) any_per_expert = any_per_expert || tier->has_per_expert_layer(l);
    if (m_.dense_iq4() || any_per_expert) return hybrid_begin(st, rows, windows, err);
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle();
    const auto fallback = [&] {
        free_all();
        if (!restore_tier(st, err)) return false;
        basalt::log::warn("basalt mistral5", "no room for prompt buffers and staging, reading in decode windows");
        windows = true;
        return true;
    };
    const auto most_off = [&] {
        int most = 0;
        for (int l = 0; l < NL; ++l) {
            int n = 0;
            for (int e = 0; e < NE; ++e) n += tier->locate(l, e).dev == nullptr;
            most = std::max(most, n);
        }
        return most;
    };
    // the room: the buffers, and two layers' staging of the experts off the card, which grows as the tier lends
    uint64_t own = work_bytes(rows_) + kMargin;
    int most = most_off();
    // the streams of the chunks beside the first one of a pass (a pass copies each layer's experts in once for all of them)
    uint64_t extra = most > 0 ? (uint64_t) (std::min(pass_limit(), (rows + rows_ - 1) / rows_) - 1) * rows_ * pass_row_bytes(g) : 0;
    for (int round = 0;; ++round) {
        const uint64_t need = own + extra + 2 * (uint64_t) most * slot;   // above the tier's floor
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for the prompt path";
            return false;
        }
        const uint64_t avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        if (avail >= need) break;
        // lending takes the deepest slots first, so the staging grows only once the layers with the fewest copies give
        // some up: each round asks for what the experts off the card need by then
        const uint64_t short_b = need - avail;
        const bool lent = round < 8 && tier->partial_lend() && tier->lend(need);
        if (!lent && extra > 0) {   // the extra chunks' streams are only worth the room the card can give for them
            extra = 0;
            round = -1;
            continue;
        }
        if (!lent && rows_ > kMinChunk) {   // narrower buffers: more chunks, each with the same copies
            rows_ = fit_ = std::max(kMinChunk, rows_ / 2);
            basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                              (unsigned long long) (short_b >> 20));
            own = work_bytes(rows_) + kMargin;
            round = -1;
            continue;
        }
        if (!lent) {
            basalt::log::warn("basalt mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            return fallback();
        }
        tier->settle();
        most = most_off();
    }
    // The chunks keep the single-chunk row boundaries (each takes the rows one chunk after the other would), so a pass of
    // several reads the same numbers. Their streams were lent room above where the tier could give it; else the room left.
    int pass = 1;
    if (most > 0 && rows > rows_) {
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            err = "cannot query free memory for prompt passes";
            return false;
        }
        const uint64_t need = tier->free_floor() + own + 2 * (uint64_t) most * slot;
        const uint64_t spare = free_b > need ? free_b - need : 0;
        pass = (int) std::min<uint64_t>({(uint64_t) kMaxPass, 1 + spare / (rows_ * pass_row_bytes(g)),
                                        (uint64_t) ((rows + rows_ - 1) / rows_)});
    }
    if (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    cudaError_t status = alloc_all();
    stage_n_ = most;
    if (status == cudaSuccess && most > 0) {
        const size_t bytes = 2 * (size_t) most * slot + 4096;   // zeroed past the last blob: the products read past it
        status = cudaMalloc((void**) &staging_, bytes);
        if (status == cudaSuccess) status = cudaMemsetAsync(staging_, 0, bytes, copy_);
    }
    if (status != cudaSuccess) {
        cudaGetLastError();
        if (status == cudaErrorMemoryAllocation) return fallback();
        free_all();
        err = std::string("cannot prepare the prompt buffers: ") + cudaGetErrorString(status);
        return false;
    }
    pass_streams_.assign(1, w_->streams);
    pass_io_.assign(1, w_->io);
    for (int s = 1; s < pass; ++s) {
        bool ok = true;
        float* sb = (float*) core::device_take(bufs_, (size_t) rows_ * kStreams * g.n_embd * 4, ok);
        int32_t* io = ok ? (int32_t*) core::device_take(bufs_, (size_t) 2 * rows_ * 4, ok) : nullptr;
        if (!ok) {   // fewer chunks a pass: those that fit
            if (cudaGetLastError() == cudaErrorMemoryAllocation) break;
            free_all();
            err = "cannot allocate the prompt pass";
            return false;
        }
        pass_streams_.push_back(sb);
        pass_io_.push_back(io);
    }
    if (pass_cap() > 1)
        basalt::log::info("basalt mistral5", "prompt path: passes of %d chunks of %d rows (the experts off the card copied in once a "
                          "pass)", pass_cap(), rows_);
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    ram_.assign((size_t) NL, {});
    std::vector<const void*> up((size_t) NL * NE), dn((size_t) NL * NE);
    for (int l = 0; l < NL; ++l) {
        int k = 0, nb = 0;
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            const uint8_t* dev = src.dev;
            if (!dev) {
                dev = staging_ + ((size_t) (l & 1) * stage_n_ + k) * slot;
                Staged x{k++, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes};
                x.batch = x.host && tier->pinned_blob(l, e) != nullptr;
                if (!x.host) {   // a second card's home
                    if (!src.peer || nb >= bounce_.n) {
                        free_all();
                        err = "expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place to copy from";
                        return false;
                    }
                    x.peer = src.peer, x.card = tier->peer_card_index(l), x.bk = nb++;
                }
                ram_[(size_t) l].push_back(x);
            }
            up[(size_t) l * NE + e] = dev;
            dn[(size_t) l * NE + e] = dev + L.down_off;
        }
    }
    cudaMemcpyAsync((void*) up_ptrs_, up.data(), up.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync((void*) dn_ptrs_, dn.data(), dn.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        free_all();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    began_ = true;
    return true;
}

bool PromptPath::end(cudaStream_t st, std::string& err) {
    if (!began_) return true;
    began_ = false;
    cudaStreamSynchronize(st);
    cudaStreamSynchronize(copy_);
    free_all();
    return restore_tier(st, err);
}

uint64_t PromptPath::held_bytes() const {
    if (!began_) return 0;
    if (hybrid_) return held_hybrid_;
    return work_bytes(rows_) + (staging_ ? 2 * (uint64_t) stage_n_ * m_.stage_slot() + 4096 : 0);
}

bool PromptPath::restore_tier(cudaStream_t st, std::string& err) {
    core::ExpertTier* tier = m_.tier();
    // Only a capacity shortfall can leave the copies lent. Decode windows can still read the experts from RAM.
    bool no_room = false;
    if (!tier->reclaim(err, true, &no_room)) {
        if (!no_room) return false;
        basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", err.c_str());
        err.clear();
    }
    tier->grow();
    if (!m_.experts()->prompt_begin(st, err)) return false;
    if (cudaStreamSynchronize(st) == cudaSuccess) return true;
    err = "cannot restore the expert tables after the prompt";
    return false;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens ? tokens[i] : 0;
        io_h_[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

void PromptPath::issue(int l) {
    const int b = l & 1;
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    // a layer's second-card homes are all on one card; where it reaches the main card they go card to card (below)
    int card = -1;
    for (const Staged& x : ram_[(size_t) l])
        if (!x.host) {
            card = x.card;
            break;
        }
    const bool direct = card >= 0 && !direct_.empty() && direct_[(size_t) card];
    // otherwise a second card's homes go out to the bounce first, on its own link, once the copies in of this half before have landed
    if (card >= 0 && !direct) {
        cudaSetDevice(m_.tier()->peers()[(size_t) card]->device());
        cudaStreamWaitEvent(bounce_.st[(size_t) card], copied_[b], 0);
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host) continue;
            batch_dst_.push_back(bounce_slot(b, x.bk));
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToHost, bounce_.st[(size_t) card]);
        cudaEventRecord(bounce_.out[(size_t) card * 2 + b], bounce_.st[(size_t) card]);
        cudaSetDevice(m_.device());
    }
    // the RAM homes: the page-locked ones in one call, any other (a file's memory) a call each
    for (const Staged& x : ram_[(size_t) l]) {
        if (!x.host) continue;
        uint8_t* to = staging_ + ((size_t) b * stage_n_ + x.k) * slot;
        if (x.batch) {
            batch_dst_.push_back(to);
            batch_src_.push_back(x.host);
            batch_len_.push_back(x.bytes);
        } else {
            cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
        }
    }
    flush_copies(cudaMemcpyHostToDevice, copy_);   // before the wait below: they run while the second card's leg out is on its link
    if (direct) {   // one hop: the second card's memory into the staging, on the main card's copy stream
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host) continue;
            batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
            batch_src_.push_back(x.peer);
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyDeviceToDevice, copy_);
    } else if (card >= 0) {
        cudaStreamWaitEvent(copy_, bounce_.out[(size_t) card * 2 + b], 0);
        for (const Staged& x : ram_[(size_t) l]) {
            if (x.host) continue;
            batch_dst_.push_back(staging_ + ((size_t) b * stage_n_ + x.k) * slot);
            batch_src_.push_back(bounce_slot(b, x.bk));
            batch_len_.push_back(x.bytes);
        }
        flush_copies(cudaMemcpyHostToDevice, copy_);
    }
    cudaEventRecord(copied_[b], copy_);
}

// The listed copies on `st` as one batched call: one call for a layer's hundreds of experts costs the host far less than a call
// each, which leaves the launches of the kernels behind it waiting. Where the runtime has no batched copy, or refuses the list,
// they go one by one, and so from then on in that direction. The bytes and where they land are the same either way.
void PromptPath::flush_copies(cudaMemcpyKind kind, cudaStream_t st) {
    if (batch_dst_.empty()) return;
    bool& ok = batch_ok_[kind == cudaMemcpyDeviceToHost ? 0 : kind == cudaMemcpyHostToDevice ? 1 : 2];
    if (!(ok && core::memcpy_batch_async(batch_dst_, batch_src_, batch_len_, st))) {
        ok = false;
        for (size_t i = 0; i < batch_dst_.size(); ++i) cudaMemcpyAsync(batch_dst_[i], batch_src_[i], batch_len_[i], kind, st);
    }
    batch_dst_.clear();
    batch_src_.clear();
    batch_len_.clear();
}

void PromptPath::start(cudaStream_t st) {
    if (!staging_) return;
    cudaEventRecord(done_[0], st);   // the chunk before's last reads of the staging come first
    cudaEventRecord(done_[1], st);
    for (int l = 0; l < std::min(2, m_.geo().n_moe); ++l) issue(l);
}

// The one-matrix plan of a chunk's `rows` rows (bounds {0, rows} and its GEMM blocks), written when the rows change.
void PromptPath::plan_rows(int rows, cudaStream_t st) {
    if (rows == plan_rows_) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(bounds1_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mx::plan_blocks(bounds1_, 1, blk1_, st);
    plan_rows_ = rows;
}

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    if (m.quant != DenseQuant::Mxfp8) {
        const int t = dense_ggml_type(m.quant);
        prefill::mmq::quantize(x, nullptr, xq_, t, m.K, m.K, rows, st);
        prefill::mmq::Product p;
        p.w = m.w;
        p.type = t;
        p.w_rows = m.rows;
        p.w_cols = m.K;
        p.n = 1;
        p.xq = xq_;
        p.total_rows = rows;
        p.max_rows = rows;
        p.dst = y;
        p.ld_dst = m.rows;
        mmq_->run(p, st);
        return;
    }
    plan_rows(rows, st);
    mx::quantize_tokens(x, rows, m.K, m.K, xq_, st);
    mx::Product p = one(m, xq_, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, const float* x, int rows, float* y, cudaStream_t st) {
    if (up.quant != DenseQuant::Mxfp8 || down.quant != DenseQuant::Mxfp8) {
        const int dt = dense_ggml_type(down.quant);
        if (dt < 0) throw std::runtime_error("mistral5 prompt mlp: unsupported mixed dense quant");
        float* h_tmp = hy_mlp_h_ ? hy_mlp_h_ : w_->conv;
        mx8(up, x, rows, h_tmp, st);
        prefill::mmq::relu2_quantize(h_tmp, eb_.xq_h, dt, rows, up.rows, m_.geo().clamp, st);
        prefill::mmq::Product d;
        d.w = down.w;
        d.type = dt;
        d.w_rows = down.rows;
        d.w_cols = down.K;
        d.n = 1;
        d.xq = eb_.xq_h;
        d.total_rows = rows;
        d.max_rows = rows;
        d.dst = y;
        d.ld_dst = down.rows;
        mmq_->run(d, st);
        return;
    }
    plan_rows(rows, st);
    mx::quantize_tokens(x, rows, up.K, up.K, xq_, st);
    mx::Product u = one(up, xq_, rows);
    u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
    u.relu2_rows = rows;
    u.relu2_cap = m_.geo().clamp;
    mx::run(u, st);
    mx::Product d = one(down, eb_.xq_h, rows);
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, xb_, (int64_t) rows * K, st);
    gemm_xb(w, n_out, K, rows, y, ld_y, false, st);
}

// y [rows][ld_y] (+)= xb_ [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, int rows, float* y, int64_t ld_y, bool accumulate,
                         cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    const uint64_t ws = blas_ws_bytes_ ? blas_ws_bytes_ : kBlasWorkspace;
    cublasSetWorkspace(h, blas_ws_, ws);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          xb_, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::route(const float* x, int rows, const uint16_t* router, const float* bias, const bk::RouterArgs& ra,
                       const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw, float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd, n = (int64_t) rows * E;
    bk::f32_to_bf16_bulk(x, xb_, n, st);
    gemm_xb(lat_down, g.n_latent, E, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, rows, rlog, g.n_expert, false, st);
    bf16_lo(x, xb_, n, st);
    gemm_xb(router, g.n_expert, E, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

size_t ExpertBufs::hidden_bytes(const Geometry& g, int rows) {
    return std::max(mx::act_bytes((int64_t) rows * g.n_used, g.n_ff_exp), mx::act_bytes(rows, g.n_ff));
}

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st) {
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp;
    bk::moe_sort(ids, rows, g.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, b.exp, st);
    mx::plan_blocks_w4(b.bounds, NE, b.blk, st);
    mx::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = up_blobs;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds;
    up.blk_off = b.blk;
    up.blocks = mx::max_blocks_w4(max_pairs, NE);
    up.ids = b.tok;
    up.w_mxfp4 = true;
    up.relu2_act = b.xq_h;   // the squared ReLU rounded to MXFP8 in the product's epilogue: H never lands in FP32
    up.relu2_rows = max_pairs;
    up.relu2_cap = g.clamp;
    mx::run(up, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.blobs = dn_blobs;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = b.xq_h;
    dn.act_rows = max_pairs;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    dn.dst = out;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

void PromptPath::latent(const float* lat, int rows, cudaStream_t st) {
    const int LT = m_.geo().n_latent;
    mx::quantize_tokens(lat, rows, LT, LT, xq_lat_, st);
}

void PromptPath::experts(int l, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    if (staging_) cudaStreamWaitEvent(st, copied_[l & 1], 0);
    expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                    reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), xq_lat_, rows, ids, rows,
                    (int64_t) rows * g.n_used, out, st);
    if (staging_ && !hold_) {   // only the last chunk releases the layer's staging
        cudaEventRecord(done_[l & 1], st);
        if (l + 2 < g.n_moe) issue(l + 2);
    }
}

void PromptPath::hybrid_load_streams(int r0, int n, float* dst, cudaStream_t st) const {
    const size_t row_floats = (size_t) kStreams * m_.geo().n_embd;
    cudaMemcpyAsync(dst, hy_streams_h_ + (size_t) r0 * row_floats, (size_t) n * row_floats * sizeof(float),
                    cudaMemcpyHostToDevice, st);
}

void PromptPath::hybrid_store_streams(int r0, int n, const float* src, cudaStream_t st) const {
    const size_t row_floats = (size_t) kStreams * m_.geo().n_embd;
    cudaMemcpyAsync(hy_streams_h_ + (size_t) r0 * row_floats, src, (size_t) n * row_floats * sizeof(float),
                    cudaMemcpyDeviceToHost, st);
}

cudaError_t PromptPath::hybrid_alloc(int super_T, int micro_R, bool gpu_streams, int max_sb_pairs, uint64_t staging_half,
                                     int64_t score_cap, uint64_t blas_ws_bytes, int64_t max_mlp_rows, bool has_iq4) {
    namespace mmq = prefill::mmq;
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd, LT = g.n_latent, F = g.n_ff_exp, NE = g.n_expert, K = g.n_used;
    const int64_t wide = std::max<int64_t>({(int64_t) g.n_head * g.head_dim, 2 * E, has_iq4 ? max_mlp_rows : (int64_t) 0});
    bool ok = work_layout(*w_, g, micro_R, m_.context(), &bufs_, nullptr, score_cap);
    const auto a = [&](size_t b) { return core::device_take(bufs_, b, ok); };
    const size_t xq_bytes = std::max(mx::act_bytes(micro_R, wide), has_iq4 ? mmq::q8_bytes(micro_R, wide) : (size_t) 0);
    xq_ = a(xq_bytes);
    bounds1_ = (int32_t*) a(8);
    blk1_ = (int32_t*) a(8);
    const int64_t P_T = (int64_t) super_T * K;
    eb_.sort_scr = a(bk::moe_sort_scratch((int) P_T, (int) NE));
    eb_.bounds = (int32_t*) a((size_t) (NE + 1) * 4);
    eb_.tok = (int32_t*) a((size_t) P_T * 4);
    eb_.dst = (int32_t*) a((size_t) P_T * 4);
    eb_.exp = (int32_t*) a((size_t) P_T * 4);
    eb_.xq_h = w_->proj;
    eb_.blk = (int32_t*) a((size_t) (NE + 1) * 4);
    xq_lat_ = nullptr;
    xb_ = (uint16_t*) a((size_t) micro_R * E * 2);
    blas_ws_bytes_ = blas_ws_bytes;
    blas_ws_ = a(blas_ws_bytes);
    if (has_iq4 && max_mlp_rows > g.gdp.conv_cols())
        hy_mlp_h_ = (float*) a((size_t) micro_R * max_mlp_rows * sizeof(float));
    if (gpu_streams)
        hy_streams_d_ = (float*) a((size_t) super_T * kStreams * E * sizeof(float));
    hy_lat_ = (float*) a((size_t) super_T * LT * sizeof(float));
    hy_sum_lat_ = (float*) a((size_t) super_T * LT * sizeof(float));
    hy_ids_ = (int32_t*) a((size_t) P_T * sizeof(int32_t));
    hy_rw_ = (float*) a((size_t) P_T * sizeof(float));
    hy_xq_lat_mx_ = a(mx::act_bytes(super_T, LT));
    sb_h_ = (float*) a((size_t) max_sb_pairs * F * sizeof(float));
    sb_out_ = (float*) a((size_t) max_sb_pairs * LT * sizeof(float));
    sb_xq_h_ = a(std::max(mx::act_bytes(max_sb_pairs, F), mmq::q8_bytes(max_sb_pairs, F)));
    sb_xq_lat_ = a(mmq::q8_bytes(max_sb_pairs, LT));
    sb_tok_ = (int32_t*) a((size_t) max_sb_pairs * sizeof(int32_t));
    sb_dst_ = (int32_t*) a((size_t) max_sb_pairs * sizeof(int32_t));
    sb_iota_ = (int32_t*) a((size_t) max_sb_pairs * sizeof(int32_t));
    sb_blk_ = (int32_t*) a((size_t) (NE + 1) * sizeof(int32_t));
    for (int s = 0; s < 2; ++s) {
        sb_bounds_d_[s] = (int32_t*) a((size_t) (NE + 1) * sizeof(int32_t));
        sb_up_ptrs_d_[s] = (const void**) a((size_t) NE * sizeof(void*));
        sb_dn_ptrs_d_[s] = (const void**) a((size_t) NE * sizeof(void*));
        sb_slices_d_[s] = (PairSlice*) a((size_t) NE * sizeof(PairSlice));
    }
    if (!ok) {
        const cudaError_t status = cudaGetLastError();
        return status == cudaSuccess ? cudaErrorUnknown : status;
    }
    if (!gpu_streams) {
        const cudaError_t hs = cudaHostAlloc((void**) &hy_streams_h_, (size_t) super_T * kStreams * E * sizeof(float),
                                             cudaHostAllocDefault);
        if (hs != cudaSuccess) return hs;
    }
    if (cudaHostAlloc((void**) &bounds_h_, (size_t) (NE + 1) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess)
        return cudaErrorMemoryAllocation;
    for (int s = 0; s < 2; ++s) {
        if (cudaHostAlloc((void**) &sb_bounds_h_[s], (size_t) (NE + 1) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**) &sb_up_ptrs_h_[s], (size_t) NE * sizeof(void*), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**) &sb_dn_ptrs_h_[s], (size_t) NE * sizeof(void*), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**) &sb_slices_h_[s], (size_t) NE * sizeof(PairSlice), cudaHostAllocDefault) != cudaSuccess)
            return cudaErrorMemoryAllocation;
    }
    const size_t stg_bytes = (size_t) 2 * staging_half + 4096;
    cudaError_t status = cudaMalloc((void**) &staging_, stg_bytes);
    if (status == cudaSuccess) status = cudaMemsetAsync(staging_, 0, stg_bytes, copy_);
    if (status == cudaSuccess) mmq::iota(sb_iota_, max_sb_pairs, copy_);
    if (status == cudaSuccess) status = cudaStreamSynchronize(copy_);
    if (status != cudaSuccess) return status;
    plan_rows_ = 0;
    return cudaSuccess;
}

bool PromptPath::hybrid_begin(cudaStream_t st, int rows, bool& windows, std::string& err) {
    namespace mmq = prefill::mmq;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NL = g.n_moe, NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp, E = g.n_embd, K = g.n_used;
    const int micro_R = 256;
    if (!began_) hybrid_fit_ = kMaxChunk;
    const int want_T = std::min(hybrid_fit_, std::max(micro_R, (rows + micro_R - 1) / micro_R * micro_R));
    if (began_ && hybrid_ && hybrid_super_ >= want_T) return true;
    if (began_ && !end(st, err)) return false;

    const auto fallback = [&](const char* why) {
        free_all();
        basalt::log::warn("basalt mistral5", "hybrid prompt path unavailable (%s), reading in decode windows", why);
        windows = true;
        return true;
    };
    if (!mmq::built()) return fallback("MMQ not built");
    if (!tier->peers().empty()) return fallback("multi-GPU peer mode not supported");

    // Inspect dense quant types and every MoE expert's (gu_type, d_type, bytes, down_off).
    const bool has_iq4 = m_.dense_iq4();
    int64_t max_mlp_rows = g.n_ff;
    int non_moe_blocks = 0;
    std::set<int> dense_types;
    for (const BlockWeights& b : m_.blocks()) {
        if (b.moe.layer < 0) ++non_moe_blocks;
        if (b.b.kind == Kind::Mlp) {
            max_mlp_rows = std::max(max_mlp_rows, b.up.rows);
            if (b.up.quant != DenseQuant::Mxfp8) dense_types.insert(dense_ggml_type(b.up.quant));
            if (b.down.quant != DenseQuant::Mxfp8) dense_types.insert(dense_ggml_type(b.down.quant));
        } else if (b.b.kind == Kind::Gdp) {
            if (b.gdp.in.quant != DenseQuant::Mxfp8) dense_types.insert(dense_ggml_type(b.gdp.in.quant));
            if (b.gdp.out.quant != DenseQuant::Mxfp8) dense_types.insert(dense_ggml_type(b.gdp.out.quant));
        } else {
            if (b.sdsa.qkv.quant != DenseQuant::Mxfp8) dense_types.insert(dense_ggml_type(b.sdsa.qkv.quant));
            if (b.sdsa.out.quant != DenseQuant::Mxfp8) dense_types.insert(dense_ggml_type(b.sdsa.out.quant));
            if (b.sdsa.idx_q.quant != DenseQuant::Mxfp8) dense_types.insert(dense_ggml_type(b.sdsa.idx_q.quant));
        }
        if (b.moe.layer >= 0) {
            max_mlp_rows = std::max(max_mlp_rows, b.moe.sh_up.rows);
            if (b.moe.sh_up.quant != DenseQuant::Mxfp8) dense_types.insert(dense_ggml_type(b.moe.sh_up.quant));
            if (b.moe.sh_down.quant != DenseQuant::Mxfp8) dense_types.insert(dense_ggml_type(b.moe.sh_down.quant));
        }
    }
    for (int t : dense_types) {
        if (t < 0 || !mmq::fits(t, E) || !mmq::fits(t, max_mlp_rows) ||
            !mmq::fits(t, (int64_t) g.gdp.conv_cols() + g.gdp.out_cols()) ||
            !mmq::fits(t, g.gdp.out_cols()) || !mmq::fits(t, (int64_t) g.n_head * g.head_dim + 2 * g.head_dim))
            return fallback("dense quant type not supported by MMQ");
    }

    hy_meta_.assign((size_t) NL, std::vector<ExpertMeta>((size_t) NE));
    std::set<int> exp_types_up, exp_types_dn;
    uint64_t cold_bytes = 0;
    uint64_t max_single_expert = 0;
    for (int l = 0; l < NL; ++l) {
        const ExpertLayer& el = m_.pack().experts[(size_t) l];
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            const uint8_t* host = src.dev ? nullptr : tier->host_blob(l, e);
            if (!src.dev && !host) continue;   // pruned
            const int gt = el.has_per_expert() ? el.expert_gu_type[(size_t) e] : el.gu_type;
            const int dt = el.has_per_expert() ? el.expert_d_type[(size_t) e] : el.d_type;
            const int ut = el.has_per_expert() ? el.expert_up_type[(size_t) e] : el.gu_type;
            const uint64_t eb = el.has_per_expert() ? el.expert_bytes[(size_t) e] : el.blob_bytes;
            if (eb == 0) continue;
            if (gt != ut) return fallback("gated/asymmetric expert up_type != gu_type");
            if (gt != kTypeMxfp4 || dt != kTypeMxfp4) {
                if (!mmq::fits(gt, F) || !mmq::fits(dt, LT)) return fallback("expert quant type not supported by MMQ");
                if (mmq::read_past_bytes(gt, LT) != 0 || mmq::read_past_bytes(dt, F) != 0)
                    return fallback("expert K dimension requires read-past padding");
                exp_types_up.insert(gt);
                exp_types_dn.insert(dt);
            }
            bk::NativeExpertLayout L = bk::native_expert_layout(gt, dt, LT, F);
            bk::native_expert_gateless(L, g.clamp);
            if (L.bytes != eb) return fallback("expert blob size mismatch");
            hy_meta_[(size_t) l][(size_t) e] = {(uint8_t) gt, (uint8_t) dt, eb, L.down_off};
            if (!src.dev) cold_bytes += eb;
            max_single_expert = std::max(max_single_expert, align256(eb));
        }
    }

    if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err) ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }

    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        err = "cannot query free memory for the hybrid prompt path";
        return false;
    }
    const uint64_t safe_floor = std::min<uint64_t>(tier->free_floor(), kHybridMinFloor);
    const uint64_t avail = free_b > safe_floor + kHybridMargin ? free_b - safe_floor - kHybridMargin : 0;

    // Estimate device bytes for a candidate configuration (matches hybrid_alloc + 16 MiB granule margin).
    const int64_t wide = std::max<int64_t>({(int64_t) g.n_head * g.head_dim, 2 * E, has_iq4 ? max_mlp_rows : (int64_t) 0});
    const auto est_bytes = [&](int super_T, bool gpu_streams, int max_sb_pairs, uint64_t stg_half, int64_t sc_cap,
                               uint64_t blas_ws) -> uint64_t {
        Work tmp;
        uint64_t sum = 0;
        work_layout(tmp, g, micro_R, m_.context(), nullptr, &sum, sc_cap);
        sum += std::max(mx::act_bytes(micro_R, wide), has_iq4 ? mmq::q8_bytes(micro_R, wide) : (size_t) 0);
        const int64_t P_T = (int64_t) super_T * K;
        sum += bk::moe_sort_scratch((int) P_T, NE) + (uint64_t) (NE + 1) * 4 * 2 + (uint64_t) P_T * 4 * 3;
        sum += (uint64_t) micro_R * E * 2 + blas_ws;
        if (has_iq4 && max_mlp_rows > g.gdp.conv_cols())
            sum += (uint64_t) micro_R * max_mlp_rows * sizeof(float);
        if (gpu_streams) sum += (uint64_t) super_T * kStreams * E * sizeof(float);
        sum += (uint64_t) super_T * LT * sizeof(float) * 2 + (uint64_t) P_T * 8 + mx::act_bytes(super_T, LT);
        sum += (uint64_t) max_sb_pairs * (F + LT) * sizeof(float);
        sum += std::max(mx::act_bytes(max_sb_pairs, F), mmq::q8_bytes(max_sb_pairs, F)) + mmq::q8_bytes(max_sb_pairs, LT);
        sum += (uint64_t) max_sb_pairs * 12 + (uint64_t) (NE + 1) * 32;
        sum += 2 * stg_half + 4096 + 16 * kMiB;
        return sum;
    };

    const uint64_t min_stg = std::max<uint64_t>(align256(max_single_expert), 16 * kMiB);
    struct Choice {
        bool valid = false, gpu_streams = false;
        int super_T = 0, max_sb_pairs = 0;
        uint64_t stg_half = 0, blas_ws = 0, est = 0;
        int64_t score_cap = 0;
        double cost = 1e30;
    } best;
    const uint64_t blas_ws = avail >= 512 * kMiB ? kBlasWorkspace : (8 * kMiB);
    // Search all score_cap values together so tight VRAM shrinks scratch/staging to unlock larger super_T
    // (each doubling of T halves full PCIe sweeps of RAM experts).
    const int64_t score_caps[] = {1ll << 22, 1ll << 21, 1ll << 20};
    const int ts[] = {16384, 8192, 4096, 2048, 1024, 512, 256};
    const std::pair<int, uint64_t> sbs[] = {
        {2048, 128 * kMiB}, {2048, 64 * kMiB}, {1024, 64 * kMiB}, {1024, 48 * kMiB},
        {1024, 32 * kMiB},  {512, 48 * kMiB},  {512, 32 * kMiB},  {512, 16 * kMiB},
        {256, 16 * kMiB},
    };
    for (int64_t sc : score_caps) {
        for (int cand_T : ts) {
            const int T = std::min(want_T, cand_T);
            if (T < micro_R) continue;
            for (bool gs : {true, false}) {
                for (const auto& sb : sbs) {
                    const uint64_t stg = std::max(sb.second, min_stg);
                    const uint64_t need = est_bytes(T, gs, sb.first, stg, sc, blas_ws);
                    if (need > avail) continue;
                    const double stream_pcie = gs ? 0.0 : (double) (2 * non_moe_blocks + 3 * NL) * kStreams * E * 4.0;
                    // Prefer larger staging, sub-batch pairs, and score_cap when PCIe cost ties.
                    const double tie = -1e-3 * (double) (sb.first + (int) (stg >> 20) + (int) ((sc * 4) >> 20));
                    const double cost = (double) cold_bytes / (double) T + stream_pcie + tie;
                    if (!best.valid || cost < best.cost) best = {true, gs, T, sb.first, stg, blas_ws, need, sc, cost};
                }
            }
        }
    }
    if (!best.valid) {
        basalt::log::warn("basalt mistral5", "hybrid prompt path: only %llu MiB usable (free %llu MiB, floor %llu MiB)",
                          (unsigned long long) (avail >> 20), (unsigned long long) (free_b >> 20),
                          (unsigned long long) (safe_floor >> 20));
        return fallback("insufficient free VRAM");
    }

    cudaError_t status = hybrid_alloc(best.super_T, micro_R, best.gpu_streams, best.max_sb_pairs, best.stg_half,
                                      best.score_cap, best.blas_ws, max_mlp_rows, has_iq4);
    if (status != cudaSuccess) {
        cudaGetLastError();
        if (status == cudaErrorMemoryAllocation) return fallback("CUDA allocation failed");
        free_all();
        err = std::string("cannot prepare hybrid prompt buffers: ") + cudaGetErrorString(status);
        return false;
    }

    mmq_ = std::make_unique<mmq::Context>();
    for (int t : dense_types) mmq::load(t, E, false);
    for (int t : exp_types_up) mmq::load(t, F, true);
    for (int t : exp_types_dn) mmq::load(t, LT, true);

    hybrid_ = true;
    began_ = true;
    hybrid_micro_ = micro_R;
    hybrid_super_ = best.super_T;
    max_sb_pairs_ = best.max_sb_pairs;
    staging_half_ = best.stg_half;
    held_hybrid_ = best.est;
    basalt::log::info("basalt mistral5",
                      "hybrid prompt path: T=%d R=%d streams=%s staging=2x%lluMiB sb_pairs=%d score=%.0fMiB "
                      "(est %.0f MiB / %llu MiB free)",
                      best.super_T, micro_R, best.gpu_streams ? "GPU" : "pinned",
                      (unsigned long long) (best.stg_half >> 20), best.max_sb_pairs,
                      (double) (best.score_cap * 4) / (double) kMiB, (double) best.est / (double) kMiB,
                      (unsigned long long) (free_b >> 20));
    return true;
}

void PromptPath::hybrid_experts(int l, const float* lat, const int32_t* ids, const float* rw, int T, float* sum_lat,
                                cudaStream_t st) {
    namespace mmq = prefill::mmq;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp, K = g.n_used;

    bk::moe_sort(ids, T, K, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, eb_.exp, st);
    cudaMemcpyAsync(bounds_h_, eb_.bounds, (size_t) (NE + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    cudaMemsetAsync(sum_lat, 0, (size_t) T * LT * sizeof(float), st);
    if (cudaStreamSynchronize(st) != cudaSuccess) throw std::runtime_error("mistral5 hybrid moe_sort sync failed");

    struct Item {
        int32_t src_off = 0, len = 0;
        const uint8_t* dev = nullptr;
        const uint8_t* host = nullptr;
        uint64_t bytes = 0, down_off = 0, stage_off = 0;
        bool batch = false;
    };
    struct Batch {
        int ut = 0, dt = 0;
        bool on_vram = false;
        int pair_cnt = 0, max_cnt = 0;
        std::vector<Item> items;
    };

    bool any_mx = false;
    std::map<std::pair<int, int>, std::vector<Item>> vram_groups, ram_groups;
    for (int e = 0; e < NE; ++e) {
        const int32_t b0 = bounds_h_[e], b1 = bounds_h_[e + 1];
        if (b1 <= b0) continue;
        const ExpertMeta& em = hy_meta_[(size_t) l][(size_t) e];
        if (em.bytes == 0) continue;
        const core::ExpertTier::Source src = tier->locate(l, e);
        if (em.gu_type == kTypeMxfp4 && em.d_type == kTypeMxfp4) any_mx = true;
        Item it;
        it.src_off = b0;
        it.len = b1 - b0;
        it.bytes = em.bytes;
        it.down_off = em.down_off;
        if (src.dev) {
            it.dev = src.dev;
            vram_groups[{em.gu_type, em.d_type}].push_back(it);
        } else {
            it.host = tier->host_blob(l, e);
            if (!it.host) continue;
            it.batch = tier->pinned_blob(l, e) != nullptr;
            ram_groups[{em.gu_type, em.d_type}].push_back(it);
        }
    }

    if (any_mx) mx::quantize_tokens(lat, T, LT, LT, hy_xq_lat_mx_, st);

    const auto pack_batches = [&](const std::map<std::pair<int, int>, std::vector<Item>>& groups, bool on_vram,
                                  std::vector<Batch>& out) {
        for (const auto& kv : groups) {
            const int ut = kv.first.first, dt = kv.first.second;
            Batch cur;
            cur.ut = ut;
            cur.dt = dt;
            cur.on_vram = on_vram;
            uint64_t used_b = 0;
            for (const Item& src_it : kv.second) {
                for (int32_t off = 0; off < src_it.len; off += max_sb_pairs_) {
                    Item part = src_it;
                    part.src_off = src_it.src_off + off;
                    part.len = std::min(max_sb_pairs_, src_it.len - off);
                    const uint64_t need_b = on_vram ? 0 : align256(part.bytes);
                    if (!cur.items.empty() &&
                        (cur.pair_cnt + part.len > max_sb_pairs_ || (!on_vram && used_b + need_b > staging_half_))) {
                        out.push_back(std::move(cur));
                        cur = Batch{};
                        cur.ut = ut;
                        cur.dt = dt;
                        cur.on_vram = on_vram;
                        used_b = 0;
                    }
                    part.stage_off = used_b;
                    used_b += need_b;
                    cur.pair_cnt += part.len;
                    cur.max_cnt = std::max(cur.max_cnt, part.len);
                    cur.items.push_back(part);
                }
            }
            if (!cur.items.empty()) out.push_back(std::move(cur));
        }
    };

    std::vector<Batch> vram_plan, ram_plan;
    pack_batches(vram_groups, true, vram_plan);
    pack_batches(ram_groups, false, ram_plan);

    cudaEventRecord(done_[0], st);
    cudaEventRecord(done_[1], st);

    const auto issue_copy = [&](size_t idx) {
        const int slot = (int) (idx & 1);
        const Batch& bt = ram_plan[idx];
        cudaStreamWaitEvent(copy_, done_[slot], 0);
        uint8_t* dst_base = staging_ + (size_t) slot * staging_half_;
        for (const Item& it : bt.items) {
            uint8_t* to = dst_base + it.stage_off;
            if (it.batch) {
                batch_dst_.push_back(to);
                batch_src_.push_back(it.host);
                batch_len_.push_back(it.bytes);
            } else {
                cudaMemcpyAsync(to, it.host, it.bytes, cudaMemcpyHostToDevice, copy_);
            }
        }
        flush_copies(cudaMemcpyHostToDevice, copy_);
        cudaEventRecord(copied_[slot], copy_);
    };

    const auto run_batch = [&](const Batch& bt, int slot, bool wait_copy) {
        if (bt.items.empty() || bt.pair_cnt <= 0) return;
        cudaEventSynchronize(done_[slot]);
        const int G = (int) bt.items.size();
        const uint8_t* stg_base = staging_ + (size_t) slot * staging_half_;
        int32_t acc = 0;
        sb_bounds_h_[slot][0] = 0;
        for (int q = 0; q < G; ++q) {
            const Item& it = bt.items[(size_t) q];
            const uint8_t* base = bt.on_vram ? it.dev : (stg_base + it.stage_off);
            sb_up_ptrs_h_[slot][q] = base;
            sb_dn_ptrs_h_[slot][q] = base + it.down_off;
            sb_slices_h_[slot][q] = {it.src_off, acc, it.len};
            acc += it.len;
            sb_bounds_h_[slot][q + 1] = acc;
        }
        if (wait_copy) cudaStreamWaitEvent(st, copied_[slot], 0);
        cudaMemcpyAsync(sb_bounds_d_[slot], sb_bounds_h_[slot], (size_t) (G + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(sb_up_ptrs_d_[slot], sb_up_ptrs_h_[slot], (size_t) G * sizeof(void*), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(sb_dn_ptrs_d_[slot], sb_dn_ptrs_h_[slot], (size_t) G * sizeof(void*), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(sb_slices_d_[slot], sb_slices_h_[slot], (size_t) G * sizeof(PairSlice), cudaMemcpyHostToDevice, st);
        hybrid_compact_pairs(eb_.tok, eb_.dst, sb_slices_d_[slot], G, sb_tok_, sb_dst_, st);
        if (bt.ut == kTypeMxfp4 && bt.dt == kTypeMxfp4) {
            mx::plan_blocks_w4(sb_bounds_d_[slot], G, sb_blk_, st);
            mx::Product up;
            up.blobs = reinterpret_cast<const unsigned long long*>(sb_up_ptrs_d_[slot]);
            up.w_rows = F;
            up.w_cols = LT;
            up.n = G;
            up.act = hy_xq_lat_mx_;
            up.act_rows = T;
            up.bounds = sb_bounds_d_[slot];
            up.blk_off = sb_blk_;
            up.blocks = mx::max_blocks_w4(bt.pair_cnt, G);
            up.ids = sb_tok_;
            up.w_mxfp4 = true;
            up.relu2_act = sb_xq_h_;
            up.relu2_rows = bt.pair_cnt;
            up.relu2_cap = g.clamp;
            mx::run(up, st);
            mx::Product dn = up;
            dn.relu2_act = nullptr;
            dn.blobs = reinterpret_cast<const unsigned long long*>(sb_dn_ptrs_d_[slot]);
            dn.w_rows = LT;
            dn.w_cols = F;
            dn.act = sb_xq_h_;
            dn.act_rows = bt.pair_cnt;
            dn.ids = nullptr;
            dn.dst_ids = sb_iota_;
            dn.dst = sb_out_;
            dn.ld_dst = LT;
            mx::run(dn, st);
        } else {
            mmq::quantize(lat, sb_tok_, sb_xq_lat_, bt.ut, LT, LT, bt.pair_cnt, st);
            mmq::Product up;
            up.type = bt.ut;
            up.w_ptrs = sb_up_ptrs_d_[slot];
            up.w_rows = F;
            up.w_cols = LT;
            up.n = G;
            up.xq = sb_xq_lat_;
            up.bounds = sb_bounds_d_[slot];
            up.ids = sb_iota_;
            up.total_rows = bt.pair_cnt;
            up.max_rows = bt.max_cnt;
            up.dst = sb_h_;
            up.ld_dst = F;
            mmq_->run(up, st);
            mmq::relu2_quantize(sb_h_, sb_xq_h_, bt.dt, bt.pair_cnt, F, g.clamp, st);
            mmq::Product dn;
            dn.type = bt.dt;
            dn.w_ptrs = sb_dn_ptrs_d_[slot];
            dn.w_rows = LT;
            dn.w_cols = F;
            dn.n = G;
            dn.xq = sb_xq_h_;
            dn.bounds = sb_bounds_d_[slot];
            dn.ids = sb_iota_;
            dn.total_rows = bt.pair_cnt;
            dn.max_rows = bt.max_cnt;
            dn.dst = sb_out_;
            dn.ld_dst = LT;
            mmq_->run(dn, st);
        }
        hybrid_weighted_add(sb_out_, sb_dst_, rw, bt.pair_cnt, K, LT, sum_lat, st);
        cudaEventRecord(done_[slot], st);
    };

    // Kick off first RAM sub-batch copy before running VRAM homes so PCIe overlaps with FP8 tensor cores.
    if (!ram_plan.empty()) issue_copy(0);
    for (const Batch& vb : vram_plan) run_batch(vb, 0, false);
    for (size_t i = 0; i < ram_plan.size(); ++i) {
        if (i + 1 < ram_plan.size()) issue_copy(i + 1);
        run_batch(ram_plan[i], (int) (i & 1), true);
    }
}

}  // namespace basalt::models::mistral5
