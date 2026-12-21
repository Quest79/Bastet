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
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <emmintrin.h>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <thread>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;

constexpr int kTypeQ2K = 10;
constexpr int kTypeIq4Nl = 20;
constexpr int kTypeIq4Xs = 23;
constexpr int kTypeMxfp4 = 39;
constexpr uint64_t kQ2MxBlockBytes = 132;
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

static void memcpy_nt(uint8_t* dst, const uint8_t* src, size_t n) {
    if ((((uintptr_t) dst | (uintptr_t) src) & 15u) == 0 && n >= 4096) {
        size_t i = 0;
        const size_t n16 = n & ~size_t(63);
        for (; i < n16; i += 64) {
            const __m128i a = _mm_loadu_si128((const __m128i*) (src + i));
            const __m128i b = _mm_loadu_si128((const __m128i*) (src + i + 16));
            const __m128i c = _mm_loadu_si128((const __m128i*) (src + i + 32));
            const __m128i d = _mm_loadu_si128((const __m128i*) (src + i + 48));
            _mm_stream_si128((__m128i*) (dst + i), a);
            _mm_stream_si128((__m128i*) (dst + i + 16), b);
            _mm_stream_si128((__m128i*) (dst + i + 32), c);
            _mm_stream_si128((__m128i*) (dst + i + 48), d);
        }
        if (i < n) std::memcpy(dst + i, src + i, n - i);
        _mm_sfence();
        return;
    }
    std::memcpy(dst, src, n);
}

struct PromptPath::CopyPool {
    struct Job {
        uint8_t* dst;
        const uint8_t* src;
        uint64_t bytes;
        uint64_t stage_off;
    };
    explicit CopyPool(int n_workers) {
        workers_.reserve((size_t) n_workers);
        for (int i = 0; i < n_workers; ++i) {
            workers_.emplace_back([this] {
                uint64_t seen = 0;
                for (;;) {
                    const Job* jobs = nullptr;
                    size_t n = 0;
                    {
                        std::unique_lock<std::mutex> lk(mtx_);
                        cv_work_.wait(lk, [&] { return stop_ || gen_ != seen; });
                        if (stop_) return;
                        seen = gen_;
                        jobs = jobs_;
                        n = n_jobs_;
                    }
                    for (;;) {
                        const size_t j = next_.fetch_add(1, std::memory_order_relaxed);
                        if (j >= n) break;
                        memcpy_nt(jobs[j].dst, jobs[j].src, (size_t) jobs[j].bytes);
                    }
                    {
                        std::lock_guard<std::mutex> lk(mtx_);
                        if (--active_ == 0) cv_done_.notify_one();
                    }
                }
            });
        }
        prod_ = std::thread([this] {
            for (;;) {
                int slot = -1;
                std::function<void()> fn;
                {
                    std::unique_lock<std::mutex> lk(pmtx_);
                    pcv_.wait(lk, [&] { return pstop_ || !pqueue_.empty(); });
                    if (pstop_ && pqueue_.empty()) return;
                    slot = pqueue_.front().first;
                    fn = std::move(pqueue_.front().second);
                    pqueue_.erase(pqueue_.begin());
                }
                fn();
                {
                    std::lock_guard<std::mutex> lk(pmtx_);
                    if (slot >= 0 && slot < 2) slot_busy_[slot] = false;
                    --pactive_;
                    pcv_done_.notify_all();
                }
            }
        });
    }
    ~CopyPool() {
        {
            std::lock_guard<std::mutex> lk(pmtx_);
            pstop_ = true;
        }
        pcv_.notify_all();
        if (prod_.joinable()) prod_.join();
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_work_.notify_all();
        for (auto& t : workers_)
            if (t.joinable()) t.join();
    }
    void submit_slot(int slot, std::function<void()> fn) {
        std::lock_guard<std::mutex> lk(pmtx_);
        slot_busy_[slot] = true;
        ++pactive_;
        pqueue_.emplace_back(slot, std::move(fn));
        pcv_.notify_one();
    }
    void wait_slot(int slot) {
        std::unique_lock<std::mutex> lk(pmtx_);
        pcv_done_.wait(lk, [&] { return !slot_busy_[slot]; });
    }
    void wait_idle() {
        std::unique_lock<std::mutex> lk(pmtx_);
        pcv_done_.wait(lk, [&] { return pactive_ == 0 && pqueue_.empty(); });
    }
    void run(const std::vector<Job>& jobs) {
        if (jobs.empty()) return;
        if (jobs.size() == 1 || workers_.empty()) {
            for (const Job& j : jobs) memcpy_nt(j.dst, j.src, (size_t) j.bytes);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            jobs_ = jobs.data();
            n_jobs_ = jobs.size();
            next_.store(0, std::memory_order_relaxed);
            active_ = (int) workers_.size();
            ++gen_;
        }
        cv_work_.notify_all();
        for (;;) {
            const size_t j = next_.fetch_add(1, std::memory_order_relaxed);
            if (j >= jobs.size()) break;
            memcpy_nt(jobs[j].dst, jobs[j].src, (size_t) jobs[j].bytes);
        }
        std::unique_lock<std::mutex> lk(mtx_);
        cv_done_.wait(lk, [&] { return active_ == 0; });
    }

private:
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_work_, cv_done_;
    bool stop_ = false;
    uint64_t gen_ = 0;
    int active_ = 0;
    const Job* jobs_ = nullptr;
    size_t n_jobs_ = 0;
    std::atomic<size_t> next_{0};
    std::thread prod_;
    std::mutex pmtx_;
    std::condition_variable pcv_, pcv_done_;
    std::vector<std::pair<int, std::function<void()>>> pqueue_;
    bool pstop_ = false;
    bool slot_busy_[2] = {false, false};
    int pactive_ = 0;
};

PromptPath::PromptPath(Mistral5Model& m) : m_(m), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    if (copy_) cudaStreamSynchronize(copy_);
    free_all();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_})
        if (e) cudaEventDestroy(e);
    for (int s = 0; s < kSbRing; ++s)
        if (meta_done_[s]) cudaEventDestroy(meta_done_[s]);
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
    for (int s = 0; s < kSbRing; ++s)
        if (cudaEventCreateWithFlags(&meta_done_[s], cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt's metadata events";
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
    hy_stream_tmp_ = nullptr;
    for (int s = 0; s < 2; ++s) {
        if (hy_bounce_h_[s]) cudaFreeHost(hy_bounce_h_[s]);
        hy_bounce_h_[s] = nullptr;
        if (hy_dq_src_h_[s]) cudaFreeHost(hy_dq_src_h_[s]);
        if (hy_dq_dst_h_[s]) cudaFreeHost(hy_dq_dst_h_[s]);
        hy_dq_src_h_[s] = nullptr;
        hy_dq_dst_h_[s] = nullptr;
        hy_dq_src_d_[s] = nullptr;
        hy_dq_dst_d_[s] = nullptr;
    }
    copy_pool_.reset();
    hy_q2mx_buf_ = nullptr;
    iq4_mx_buf_bytes_ = 0;
    hy_cache_used_ = 0;
    hy_cache_.clear();
    q2_mx_cap_ = 0;
    hy_bounce_half_ = 0;
    hy_lat_ = hy_sum_lat_ = hy_rw_ = hy_mlp_h_ = sb_h_ = sb_out_ = nullptr;
    hy_ids_ = sb_tok_ = sb_dst_ = sb_iota_ = sb_blk_ = nullptr;
    hy_xq_lat_mx_ = sb_xq_h_ = sb_xq_lat_ = nullptr;
    if (bounds_h_) cudaFreeHost(bounds_h_);
    bounds_h_ = nullptr;
    for (int s = 0; s < kSbRing; ++s) {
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

bool PromptPath::hybrid_mode() const {
    if (m_.dense_iq4()) return true;
    const core::ExpertTier* tier = m_.tier();
    if (!tier) return false;
    for (int l = 0; l < m_.geo().n_moe; ++l)
        if (tier->has_per_expert_layer(l)) return true;
    return false;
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
    if (hybrid_mode()) return hybrid_begin(st, rows, windows, err);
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

void PromptPath::hybrid_cache_begin() {
    hy_cache_used_ = 0;
    hy_cache_.clear();
}

bool PromptPath::hybrid_cache_mx(const Mx8& m, void* stream) {
    if (m.quant != DenseQuant::Iq4Nl || !hy_q2mx_buf_ || iq4_mx_buf_bytes_ == 0 || (m.rows % 128 != 0) ||
        (m.K % 128 != 0))
        return false;
    for (const auto& kv : hy_cache_)
        if (kv.first == m.w) return true;
    const uint64_t bytes = (uint64_t) m.rows * (uint64_t) (m.K / 128) * kQ2MxBlockBytes;
    const uint64_t off = align256(hy_cache_used_);
    if (off + bytes > iq4_mx_buf_bytes_) return false;
    dequant_iq4nl_to_mxfp8(m.w, hy_q2mx_buf_ + off, m.rows * (m.K / 128), stream);
    hy_cache_.emplace_back(m.w, off);
    hy_cache_used_ = off + bytes;
    return true;
}

int PromptPath::hybrid_batch_mlp_cap(const Mx8& up, const Mx8& down, int T) const {
    if (!hybrid_ || up.quant != DenseQuant::Iq4Nl || down.quant != DenseQuant::Iq4Nl || !hy_q2mx_buf_ ||
        iq4_mx_buf_bytes_ == 0 || (up.rows % 128 != 0) || (up.K % 128 != 0) || (down.rows % 128 != 0) ||
        (down.K % 128 != 0))
        return 0;
    const uint64_t up_mx = (uint64_t) up.rows * (uint64_t) (up.K / 128) * kQ2MxBlockBytes;
    const uint64_t dn_mx = (uint64_t) down.rows * (uint64_t) (down.K / 128) * kQ2MxBlockBytes;
    if (up_mx > iq4_mx_buf_bytes_ || dn_mx > iq4_mx_buf_bytes_) return 0;
    const Geometry& g = m_.geo();
    const uint64_t lat_bytes = (uint64_t) T * (uint64_t) g.n_latent * sizeof(float);
    const uint64_t row_fp32 = (uint64_t) up.K * sizeof(float);
    const uint64_t x_mx_cap = mx::act_bytes(T, g.n_latent);
    const uint64_t h_mx_cap = mx::act_bytes(max_sb_pairs_, g.n_ff_exp);
    int cap = 2048;
    while (cap >= 512) {
        const bool ok_xy = (uint64_t) cap * row_fp32 * 2 <= lat_bytes;
        const bool ok_xmx = mx::act_bytes(cap, up.K) <= x_mx_cap;
        const bool ok_hmx = mx::act_bytes(cap, up.rows) <= h_mx_cap;
        if (ok_xy && ok_xmx && ok_hmx) return cap;
        cap /= 2;
    }
    return 0;
}

bool PromptPath::hybrid_can_batch_mlp(const Mx8& up, const Mx8& down, int rows) const {
    return rows > 0 && rows <= hybrid_batch_mlp_cap(up, down, hybrid_super_);
}

bool PromptPath::hybrid_can_batch_mx(const Mx8& m, int T, int rows) const {
    if (!hybrid_ || rows <= 0 || m.quant != DenseQuant::Iq4Nl || !hy_q2mx_buf_ || iq4_mx_buf_bytes_ == 0 ||
        (m.rows % 128 != 0) || (m.K % 128 != 0))
        return false;
    const uint64_t m_mx = (uint64_t) m.rows * (uint64_t) (m.K / 128) * kQ2MxBlockBytes;
    if (m_mx > iq4_mx_buf_bytes_) return false;
    const Geometry& g = m_.geo();
    const uint64_t lat_bytes = (uint64_t) T * (uint64_t) g.n_latent * sizeof(float);
    const uint64_t need_xy = (uint64_t) rows * ((uint64_t) m.K + (uint64_t) m.rows) * sizeof(float);
    return need_xy <= lat_bytes && mx::act_bytes(rows, m.K) <= mx::act_bytes(T, g.n_latent);
}

bool PromptPath::hybrid_mx_batched(const Mx8& m, const float* x_fp32, int rows, float* y_fp32, cudaStream_t st) {
    if (rows <= 0 || !hybrid_ || m.quant != DenseQuant::Iq4Nl || !hy_q2mx_buf_) return false;
    const uint8_t* w_dev = nullptr;
    for (const auto& kv : hy_cache_)
        if (kv.first == m.w) w_dev = hy_q2mx_buf_ + kv.second;
    if (!w_dev) {
        hy_cache_.clear();
        hy_cache_used_ = 0;
        dequant_iq4nl_to_mxfp8(m.w, hy_q2mx_buf_, m.rows * (m.K / 128), st);
        w_dev = hy_q2mx_buf_;
    }
    plan_rows(rows, st);
    mx::quantize_tokens(x_fp32, rows, m.K, m.K, hy_xq_lat_mx_, st);
    mx::Product p;
    p.base = w_dev;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = hy_xq_lat_mx_;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    p.dst = y_fp32;
    p.ld_dst = m.rows;
    mx::run(p, st);
    return true;
}

void PromptPath::bf16_tmp(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                          uint16_t* xb_buf, cudaStream_t st) {
    bk::f32_to_bf16_bulk(x, xb_buf, (int64_t) rows * K, st);
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    const uint64_t ws = blas_ws_bytes_ ? blas_ws_bytes_ : kBlasWorkspace;
    cublasSetWorkspace(h, blas_ws_, ws);
    const float one = 1.0f, beta = 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          xb_buf, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16_tmp: cuBLAS status " + std::to_string((int) e));
}

bool PromptPath::hybrid_mlp_batched(const Mx8& up, const Mx8& down, const float* x_fp32, int rows, float* y_fp32,
                                    cudaStream_t st) {
    if (rows <= 0 || !hybrid_ || up.quant != DenseQuant::Iq4Nl || down.quant != DenseQuant::Iq4Nl || !hy_q2mx_buf_)
        return false;
    const uint8_t* up_dev = nullptr;
    const uint8_t* dn_dev = nullptr;
    for (const auto& kv : hy_cache_) {
        if (kv.first == up.w) up_dev = hy_q2mx_buf_ + kv.second;
        if (kv.first == down.w) dn_dev = hy_q2mx_buf_ + kv.second;
    }
    uint8_t* tmp_up = nullptr;
    if (!up_dev) {
        dequant_iq4nl_to_mxfp8(up.w, hy_q2mx_buf_, up.rows * (up.K / 128), st);
        tmp_up = hy_q2mx_buf_;
        up_dev = tmp_up;
    }
    plan_rows(rows, st);
    mx::quantize_tokens(x_fp32, rows, up.K, up.K, hy_xq_lat_mx_, st);
    mx::Product u;
    u.base = up_dev;
    u.w_rows = up.rows;
    u.w_cols = up.K;
    u.n = 1;
    u.act = hy_xq_lat_mx_;
    u.act_rows = rows;
    u.bounds = bounds1_;
    u.blk_off = blk1_;
    u.blocks = mx::max_blocks(rows, 1);
    u.relu2_act = sb_xq_h_;
    u.relu2_rows = rows;
    u.relu2_cap = m_.geo().clamp;
    mx::run(u, st);
    if (!dn_dev) {
        const uint64_t dn_mx = (uint64_t) down.rows * (uint64_t) (down.K / 128) * kQ2MxBlockBytes;
        const uint64_t off = align256(hy_cache_used_);
        if (off + dn_mx <= iq4_mx_buf_bytes_) {
            dequant_iq4nl_to_mxfp8(down.w, hy_q2mx_buf_ + off, down.rows * (down.K / 128), st);
            dn_dev = hy_q2mx_buf_ + off;
        } else {
            hy_cache_.clear();
            hy_cache_used_ = 0;
            dequant_iq4nl_to_mxfp8(down.w, hy_q2mx_buf_, down.rows * (down.K / 128), st);
            dn_dev = hy_q2mx_buf_;
        }
    }
    mx::Product d;
    d.base = dn_dev;
    d.w_rows = down.rows;
    d.w_cols = down.K;
    d.n = 1;
    d.act = sb_xq_h_;
    d.act_rows = rows;
    d.bounds = bounds1_;
    d.blk_off = blk1_;
    d.blocks = mx::max_blocks(rows, 1);
    d.dst = y_fp32;
    d.ld_dst = down.rows;
    mx::run(d, st);
    return true;
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    if (m.quant != DenseQuant::Mxfp8) {
        if (m.quant == DenseQuant::Iq4Nl && hy_q2mx_buf_ && iq4_mx_buf_bytes_ > 0 && (m.rows % 128 == 0) &&
            (m.K % 128 == 0)) {
            for (const auto& kv : hy_cache_) {
                if (kv.first == m.w) {
                    plan_rows(rows, st);
                    mx::quantize_tokens(x, rows, m.K, m.K, xq_, st);
                    mx::Product p;
                    p.base = hy_q2mx_buf_ + kv.second;
                    p.w_rows = m.rows;
                    p.w_cols = m.K;
                    p.n = 1;
                    p.act = xq_;
                    p.act_rows = rows;
                    p.bounds = bounds1_;
                    p.blk_off = blk1_;
                    p.blocks = mx::max_blocks(rows, 1);
                    p.dst = y;
                    p.ld_dst = m.rows;
                    mx::run(p, st);
                    return;
                }
            }
            const uint64_t row_mx_bytes = (uint64_t) (m.K / 128) * kQ2MxBlockBytes;
            const int64_t chunk_rows = (int64_t) (iq4_mx_buf_bytes_ / row_mx_bytes) / 128 * 128;
            if (chunk_rows >= 128) {
                hy_cache_.clear();
                hy_cache_used_ = 0;
                plan_rows(rows, st);
                mx::quantize_tokens(x, rows, m.K, m.K, xq_, st);
                const int64_t row_iq_bytes = (m.K / 32) * 18;
                for (int64_t r0 = 0; r0 < m.rows; r0 += chunk_rows) {
                    const int64_t cr = std::min(chunk_rows, m.rows - r0);
                    dequant_iq4nl_to_mxfp8(m.w + (size_t) r0 * (size_t) row_iq_bytes, hy_q2mx_buf_,
                                           cr * (m.K / 128), st);
                    mx::Product p;
                    p.base = hy_q2mx_buf_;
                    p.w_rows = cr;
                    p.w_cols = m.K;
                    p.n = 1;
                    p.act = xq_;
                    p.act_rows = rows;
                    p.bounds = bounds1_;
                    p.blk_off = blk1_;
                    p.blocks = mx::max_blocks(rows, 1);
                    p.dst = y + r0;
                    p.ld_dst = m.rows;
                    mx::run(p, st);
                }
                return;
            }
        }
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
        if (up.quant == DenseQuant::Iq4Nl && down.quant == DenseQuant::Iq4Nl && hy_q2mx_buf_ && iq4_mx_buf_bytes_ > 0 &&
            (up.rows % 128 == 0) && (up.K % 128 == 0) && (down.rows % 128 == 0) && (down.K % 128 == 0)) {
            const uint64_t up_mx = (uint64_t) up.rows * (uint64_t) (up.K / 128) * kQ2MxBlockBytes;
            const uint64_t dn_mx = (uint64_t) down.rows * (uint64_t) (down.K / 128) * kQ2MxBlockBytes;
            if (up_mx <= iq4_mx_buf_bytes_ && dn_mx <= iq4_mx_buf_bytes_) {
                plan_rows(rows, st);
                mx::quantize_tokens(x, rows, up.K, up.K, xq_, st);
                dequant_iq4nl_to_mxfp8(up.w, hy_q2mx_buf_, up.rows * (up.K / 128), st);
                mx::Product u;
                u.base = hy_q2mx_buf_;
                u.w_rows = up.rows;
                u.w_cols = up.K;
                u.n = 1;
                u.act = xq_;
                u.act_rows = rows;
                u.bounds = bounds1_;
                u.blk_off = blk1_;
                u.blocks = mx::max_blocks(rows, 1);
                u.relu2_act = eb_.xq_h;
                u.relu2_rows = rows;
                u.relu2_cap = m_.geo().clamp;
                mx::run(u, st);
                dequant_iq4nl_to_mxfp8(down.w, hy_q2mx_buf_, down.rows * (down.K / 128), st);
                mx::Product d;
                d.base = hy_q2mx_buf_;
                d.w_rows = down.rows;
                d.w_cols = down.K;
                d.n = 1;
                d.act = eb_.xq_h;
                d.act_rows = rows;
                d.bounds = bounds1_;
                d.blk_off = blk1_;
                d.blocks = mx::max_blocks(rows, 1);
                d.dst = y;
                d.ld_dst = down.rows;
                mx::run(d, st);
                return;
            }
        }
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
    const size_t row_elems = (size_t) kStreams * m_.geo().n_embd;
    const int64_t count = (int64_t) n * (int64_t) row_elems;
    if (hy_streams_d_) {
        bf16_to_f32(hy_streams_d_ + (size_t) r0 * row_elems, dst, count, st);
    } else {
        cudaMemcpyAsync(hy_stream_tmp_, hy_streams_h_ + (size_t) r0 * row_elems, (size_t) count * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, st);
        bf16_to_f32(hy_stream_tmp_, dst, count, st);
    }
}

void PromptPath::hybrid_store_streams(int r0, int n, const float* src, cudaStream_t st) const {
    const size_t row_elems = (size_t) kStreams * m_.geo().n_embd;
    const int64_t count = (int64_t) n * (int64_t) row_elems;
    if (hy_streams_d_) {
        f32_to_bf16(src, hy_streams_d_ + (size_t) r0 * row_elems, count, st);
    } else {
        f32_to_bf16(src, hy_stream_tmp_, count, st);
        cudaMemcpyAsync(hy_streams_h_ + (size_t) r0 * row_elems, hy_stream_tmp_, (size_t) count * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost, st);
    }
}

void PromptPath::hybrid_prof_log(int T, double total_ms) const {
    if (!hy_prof_.on) return;
    const double ram_tot = hy_prof_.ram_copy_wait_ms + hy_prof_.ram_mmq_ms;
    const double c_tot = hy_prof_.c_mixer_ms + hy_prof_.c_shared_ms + hy_prof_.c_latup_ms;
    basalt::log::info("basalt mistral5",
                      "hybrid prof (T=%d, %.1f ms, %.1f tok/s): non_moe=%.1fms A=%.1fms sort=%.1fms "
                      "vram=%.1fms(%llu) ram=%.1fms[wait=%.1f,dq=%.1f,mmq=%.1f](%llu cp/%llu bt, %.2f GiB, %.1f GB/s) "
                      "C=%.1fms[gdp=%.1f(g=%.1f,s=%.1f),sdsa=%.1f(g=%.1f,a=%.1f),sh=%.1f,lu=%.1f]",
                      T, total_ms, total_ms > 0 ? (double) T / (total_ms / 1000.0) : 0.0,
                      hy_prof_.non_moe_ms, hy_prof_.phase_a_ms, hy_prof_.sort_ms,
                      hy_prof_.vram_ms, (unsigned long long) hy_prof_.vram_batches,
                      ram_tot, hy_prof_.ram_copy_wait_ms, hy_prof_.ram_dq_ms, hy_prof_.ram_mmq_ms,
                      (unsigned long long) hy_prof_.ram_copies, (unsigned long long) hy_prof_.ram_batches,
                      (double) hy_prof_.ram_bytes / (double) (1ull << 30),
                      ram_tot > 0 ? (double) hy_prof_.ram_bytes / (ram_tot * 1e6) : 0.0,
                      c_tot, hy_prof_.c_gdp_ms, hy_prof_.c_gdp_gemm_ms, hy_prof_.c_gdp_scan_ms,
                      hy_prof_.c_sdsa_ms, hy_prof_.c_sdsa_gemm_ms, hy_prof_.c_sdsa_attn_ms,
                      hy_prof_.c_shared_ms, hy_prof_.c_latup_ms);
}

cudaError_t PromptPath::hybrid_alloc(int super_T, int micro_R, bool gpu_streams, int max_sb_pairs, uint64_t staging_half,
                                     int64_t score_cap, uint64_t blas_ws_bytes, int64_t max_mlp_rows, bool has_iq4,
                                     int q2_mx_cap, bool need_mmq_experts, bool need_mlp_h) {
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
    if (need_mlp_h && max_mlp_rows > g.gdp.conv_cols())
        hy_mlp_h_ = (float*) a((size_t) micro_R * max_mlp_rows * sizeof(float));
    if (gpu_streams)
        hy_streams_d_ = (uint16_t*) a((size_t) super_T * kStreams * E * sizeof(uint16_t));
    else
        hy_stream_tmp_ = (uint16_t*) a((size_t) micro_R * kStreams * E * sizeof(uint16_t));
    q2_mx_cap_ = q2_mx_cap;
    const uint64_t q2mx_mat_bytes = (uint64_t) LT * F / 128 * kQ2MxBlockBytes;
    const uint64_t q2mx_exp_bytes = 2 * q2mx_mat_bytes;
    if (q2_mx_cap > 0) {
        hy_q2mx_buf_ = (uint8_t*) a((size_t) q2_mx_cap * q2mx_exp_bytes + 4096);
        for (int s = 0; s < 2; ++s) {
            hy_dq_src_d_[s] = (const uint8_t**) a((size_t) 2 * q2_mx_cap * sizeof(void*));
            hy_dq_dst_d_[s] = (uint8_t**) a((size_t) 2 * q2_mx_cap * sizeof(void*));
        }
    }
    hy_lat_ = (float*) a((size_t) super_T * LT * sizeof(float));
    hy_sum_lat_ = (float*) a((size_t) super_T * LT * sizeof(float));
    hy_ids_ = (int32_t*) a((size_t) P_T * sizeof(int32_t));
    hy_rw_ = (float*) a((size_t) P_T * sizeof(float));
    hy_xq_lat_mx_ = a(mx::act_bytes(super_T, LT));
    if (need_mmq_experts) sb_h_ = (float*) a((size_t) max_sb_pairs * F * sizeof(float));
    sb_out_ = (float*) a((size_t) max_sb_pairs * LT * sizeof(float));
    sb_xq_h_ = a(need_mmq_experts ? std::max(mx::act_bytes(max_sb_pairs, F), mmq::q8_bytes(max_sb_pairs, F))
                                  : mx::act_bytes(max_sb_pairs, F));
    if (need_mmq_experts) sb_xq_lat_ = a(mmq::q8_bytes(max_sb_pairs, LT));
    sb_tok_ = (int32_t*) a((size_t) max_sb_pairs * sizeof(int32_t));
    sb_dst_ = (int32_t*) a((size_t) max_sb_pairs * sizeof(int32_t));
    sb_iota_ = (int32_t*) a((size_t) max_sb_pairs * sizeof(int32_t));
    sb_blk_ = (int32_t*) a((size_t) (NE + 1) * sizeof(int32_t));
    for (int s = 0; s < kSbRing; ++s) {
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
        const cudaError_t hs = cudaHostAlloc((void**) &hy_streams_h_, (size_t) super_T * kStreams * E * sizeof(uint16_t),
                                             cudaHostAllocDefault);
        if (hs != cudaSuccess) return hs;
    }
    if (cudaHostAlloc((void**) &bounds_h_, (size_t) (NE + 1) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess)
        return cudaErrorMemoryAllocation;
    for (int s = 0; s < kSbRing; ++s) {
        if (cudaHostAlloc((void**) &sb_bounds_h_[s], (size_t) (NE + 1) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**) &sb_up_ptrs_h_[s], (size_t) NE * sizeof(void*), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**) &sb_dn_ptrs_h_[s], (size_t) NE * sizeof(void*), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**) &sb_slices_h_[s], (size_t) NE * sizeof(PairSlice), cudaHostAllocDefault) != cudaSuccess)
            return cudaErrorMemoryAllocation;
    }
    if (q2_mx_cap > 0) {
        for (int s = 0; s < 2; ++s) {
            if (cudaHostAlloc((void**) &hy_dq_src_h_[s], (size_t) 2 * q2_mx_cap * sizeof(void*), cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc((void**) &hy_dq_dst_h_[s], (size_t) 2 * q2_mx_cap * sizeof(void*), cudaHostAllocDefault) != cudaSuccess)
                return cudaErrorMemoryAllocation;
        }
    }
    const size_t stg_bytes = (size_t) 2 * staging_half + 4096;
    cudaError_t status = cudaMalloc((void**) &staging_, stg_bytes);
    if (status == cudaSuccess) status = cudaMemsetAsync(staging_, 0, stg_bytes, copy_);
    if (status == cudaSuccess && q2_mx_cap > 0)
        status = cudaMemsetAsync(hy_q2mx_buf_, 0, (size_t) q2_mx_cap * q2mx_exp_bytes + 4096, copy_);
    if (status == cudaSuccess) mmq::iota(sb_iota_, max_sb_pairs, copy_);
    if (status == cudaSuccess) status = cudaStreamSynchronize(copy_);
    if (status != cudaSuccess) return status;
    // Try to allocate a 2-slot pinned host bounce buffer for pageable RAM layers so PCIe 5.0 DMA runs unblocked.
    for (uint64_t try_b : {std::min<uint64_t>(staging_half, 64 * kMiB), 32 * kMiB}) {
        if (cudaHostAlloc((void**) &hy_bounce_h_[0], (size_t) try_b, cudaHostAllocDefault) == cudaSuccess) {
            if (cudaHostAlloc((void**) &hy_bounce_h_[1], (size_t) try_b, cudaHostAllocDefault) == cudaSuccess) {
                hy_bounce_half_ = try_b;
                break;
            }
            cudaFreeHost(hy_bounce_h_[0]);
            hy_bounce_h_[0] = nullptr;
        }
        cudaGetLastError();
    }
    if (hy_bounce_h_[0]) copy_pool_ = std::make_unique<CopyPool>(5);
    plan_rows_ = 0;
    return cudaSuccess;
}

bool PromptPath::hybrid_begin(cudaStream_t st, int rows, bool& windows, std::string& err) {
    namespace mmq = prefill::mmq;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NL = g.n_moe, NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp, E = g.n_embd, K = g.n_used;
    const int micro_R = 256;
    if (!began_) hybrid_fit_ = kMaxHybridChunk;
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
    const uint64_t q2mx_mat_bytes = (uint64_t) LT * F / 128 * kQ2MxBlockBytes;
    const uint64_t q2mx_exp_bytes = 2 * q2mx_mat_bytes;
    const bool has_non_q2_cold = [&] {
        for (int t : exp_types_up)
            if (t != kTypeQ2K) return true;
        for (int t : exp_types_dn)
            if (t != kTypeQ2K) return true;
        return false;
    }();
    const bool want_iq4_mx = !std::getenv("BASALT_HYBRID_IQ4_MMQ") && dense_types.count(kTypeIq4Nl) &&
                             dense_types.size() == 1 && (E % 128 == 0);
    const auto est_bytes = [&](int super_T, bool gpu_streams, int max_sb_pairs, uint64_t stg_half, int64_t sc_cap,
                               uint64_t blas_ws, int q2_mx_cap) -> uint64_t {
        const bool need_mmq_exp = has_non_q2_cold || q2_mx_cap == 0;
        const bool need_mlp_h = has_iq4 && !(want_iq4_mx && q2_mx_cap > 0);
        Work tmp;
        uint64_t sum = 0;
        work_layout(tmp, g, micro_R, m_.context(), nullptr, &sum, sc_cap);
        sum += std::max(mx::act_bytes(micro_R, wide), has_iq4 ? mmq::q8_bytes(micro_R, wide) : (size_t) 0);
        const int64_t P_T = (int64_t) super_T * K;
        sum += bk::moe_sort_scratch((int) P_T, NE) + (uint64_t) (NE + 1) * 4 * 2 + (uint64_t) P_T * 4 * 3;
        sum += (uint64_t) micro_R * E * 2 + blas_ws;
        if (need_mlp_h && max_mlp_rows > g.gdp.conv_cols())
            sum += (uint64_t) micro_R * max_mlp_rows * sizeof(float);
        if (gpu_streams) sum += (uint64_t) super_T * kStreams * E * sizeof(uint16_t);
        else sum += (uint64_t) micro_R * kStreams * E * sizeof(uint16_t);
        if (q2_mx_cap > 0)
            sum += (uint64_t) q2_mx_cap * q2mx_exp_bytes + 4096 + (uint64_t) q2_mx_cap * 2 * 2 * 2 * sizeof(void*);
        sum += (uint64_t) super_T * LT * sizeof(float) * 2 + (uint64_t) P_T * 8 + mx::act_bytes(super_T, LT);
        if (need_mmq_exp) sum += (uint64_t) max_sb_pairs * F * sizeof(float);
        sum += (uint64_t) max_sb_pairs * LT * sizeof(float);
        sum += (need_mmq_exp ? std::max(mx::act_bytes(max_sb_pairs, F), mmq::q8_bytes(max_sb_pairs, F))
                             : mx::act_bytes(max_sb_pairs, F)) +
               (need_mmq_exp ? mmq::q8_bytes(max_sb_pairs, LT) : 0);
        sum += (uint64_t) max_sb_pairs * 12 + (uint64_t) (NE + 1) * 4 * (kSbRing + 1) +
               (uint64_t) NE * (2 * sizeof(void*) + sizeof(PairSlice)) * kSbRing;
        sum += 2 * stg_half + 4096 + 16 * kMiB;
        return sum;
    };

    const uint64_t min_stg = std::max<uint64_t>(align256(max_single_expert), 16 * kMiB);
    const bool use_q2_mx = !std::getenv("BASALT_HYBRID_Q2_MMQ") && (LT % 256 == 0) && (F % 256 == 0) &&
                           exp_types_up.count(kTypeQ2K) && exp_types_dn.count(kTypeQ2K);
    const int q2_caps_mx[] = {16, 12, 8, 0};
    const int q2_caps_off[] = {0};
    const int* q2_caps = use_q2_mx ? q2_caps_mx : q2_caps_off;
    const int n_q2_caps = use_q2_mx ? 4 : 1;
    struct Choice {
        bool valid = false, gpu_streams = false;
        int super_T = 0, max_sb_pairs = 0, q2_mx_cap = 0;
        uint64_t stg_half = 0, blas_ws = 0, est = 0;
        int64_t score_cap = 0;
        double cost = 1e30;
    } best;
    const uint64_t blas_ws = avail >= 512 * kMiB ? kBlasWorkspace : (8 * kMiB);
    // Search all score_cap values together so tight VRAM shrinks scratch/staging to unlock larger super_T
    // (each doubling of T halves full PCIe sweeps of RAM experts). Streams are BF16 on GPU (~18 KiB/tok).
    const int64_t score_caps[] = {1ll << 22, 1ll << 21, 1ll << 20};
    const int ts[] = {32768, 16384, 8192, 4096, 2048, 1024, 512, 256};
    const std::pair<int, uint64_t> sbs[] = {
        {4096, 64 * kMiB}, {4096, 48 * kMiB}, {4096, 32 * kMiB},
        {2048, 64 * kMiB}, {2048, 48 * kMiB}, {2048, 32 * kMiB},
        {1024, 64 * kMiB}, {1024, 48 * kMiB}, {1024, 32 * kMiB},
        {512, 48 * kMiB},  {512, 32 * kMiB},  {512, 16 * kMiB},  {256, 16 * kMiB},
    };
    for (int64_t sc : score_caps) {
        for (int cand_T : ts) {
            const int T = std::min(want_T, cand_T);
            if (T < micro_R) continue;
            for (bool gs : {true, false}) {
                for (int qi = 0; qi < n_q2_caps; ++qi) {
                    const int qc = q2_caps[qi];
                    for (const auto& sb : sbs) {
                        const uint64_t stg = std::max(sb.second, min_stg);
                        const uint64_t need = est_bytes(T, gs, sb.first, stg, sc, blas_ws, qc);
                        if (need > avail) continue;
                        const double stream_pcie = gs ? 0.0 : (double) (2 * non_moe_blocks + 3 * NL) * kStreams * E * 2.0;
                        // Strongly prefer Q2_K on FP8 tensor cores (qc > 0), wide sub-batches (>= 2048),
                        // and enough buffer (>= gdp.in + gdp.out) to cache dense IQ4_NL once per layer.
                        const uint64_t gdp_need =
                            ((uint64_t) g.gdp.conv_cols() + g.gdp.out_cols()) * (uint64_t) (E / 128) * kQ2MxBlockBytes +
                            align256((uint64_t) E * (uint64_t) (g.gdp.out_cols() / 128) * kQ2MxBlockBytes);
                        const double mmq_pen = (use_q2_mx && qc == 0) ? 2.0 * (double) cold_bytes / (double) T : 0.0;
                        const double gdp_pen = (want_iq4_mx && qc > 0 && (uint64_t) qc * q2mx_exp_bytes < gdp_need)
                                                   ? 1.5 * (double) cold_bytes / (double) T
                                                   : 0.0;
                        const double sb_pen = sb.first < 2048 ? 0.8 * (double) cold_bytes / (double) T : 0.0;
                        const double q2_bonus = qc > 0 ? -0.35 * (double) cold_bytes / (double) T - 1e-1 * (double) qc : 0.0;
                        const double tie = mmq_pen + gdp_pen + sb_pen + q2_bonus - 1e-2 * (double) (sb.first) -
                                           1e-3 * (double) ((int) (stg >> 20) + (int) (sc >> 20));
                        const double cost = (double) cold_bytes / (double) T + stream_pcie + tie;
                        if (!best.valid || cost < best.cost) best = {true, gs, T, sb.first, qc, stg, blas_ws, need, sc, cost};
                    }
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

    const bool best_mmq_exp = has_non_q2_cold || best.q2_mx_cap == 0;
    const bool best_iq4_mx = want_iq4_mx && best.q2_mx_cap > 0;
    cudaError_t status = hybrid_alloc(best.super_T, micro_R, best.gpu_streams, best.max_sb_pairs, best.stg_half,
                                      best.score_cap, best.blas_ws, max_mlp_rows, has_iq4, best.q2_mx_cap,
                                      best_mmq_exp, has_iq4 && !best_iq4_mx);
    if (status != cudaSuccess) {
        cudaGetLastError();
        if (status == cudaErrorMemoryAllocation) return fallback("CUDA allocation failed");
        free_all();
        err = std::string("cannot prepare hybrid prompt buffers: ") + cudaGetErrorString(status);
        return false;
    }
    iq4_mx_buf_bytes_ = best_iq4_mx ? (uint64_t) best.q2_mx_cap * q2mx_exp_bytes : 0;

    mmq_ = std::make_unique<mmq::Context>();
    for (int t : dense_types)
        if (!(best_iq4_mx && t == kTypeIq4Nl)) mmq::load(t, E, false);
    for (int t : exp_types_up)
        if (!(best.q2_mx_cap > 0 && t == kTypeQ2K)) mmq::load(t, F, true);
    for (int t : exp_types_dn)
        if (!(best.q2_mx_cap > 0 && t == kTypeQ2K)) mmq::load(t, LT, true);

    hybrid_ = true;
    began_ = true;
    hybrid_micro_ = micro_R;
    hybrid_super_ = best.super_T;
    max_sb_pairs_ = best.max_sb_pairs;
    staging_half_ = best.stg_half;
    held_hybrid_ = best.est;
    basalt::log::info("basalt mistral5",
                      "hybrid prompt path: T=%d R=%d streams=%s staging=2x%lluMiB sb_pairs=%d q2mx=%d iq4mx=%d score=%.0fMiB "
                      "(est %.0f MiB / %llu MiB free; max_mlp=%lld gdp_in=%lld n_nonmoe=%d)",
                      best.super_T, micro_R, best.gpu_streams ? "GPU-bf16" : "pinned-bf16",
                      (unsigned long long) (best.stg_half >> 20), best.max_sb_pairs, best.q2_mx_cap,
                      best_iq4_mx ? 1 : 0, (double) (best.score_cap * 4) / (double) kMiB,
                      (double) best.est / (double) kMiB, (unsigned long long) (free_b >> 20),
                      (long long) max_mlp_rows, (long long) g.gdp.conv_cols() + g.gdp.out_cols(), non_moe_blocks);
    return true;
}

void PromptPath::hybrid_experts(int l, const float* lat, const int32_t* ids, const float* rw, int T, float* sum_lat,
                                cudaStream_t st) {
    namespace mmq = prefill::mmq;
    using clk = std::chrono::steady_clock;
    const auto t_sort0 = hy_prof_.on ? clk::now() : clk::time_point{};
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp, K = g.n_used;

    bk::moe_sort(ids, T, K, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, eb_.exp, st);
    cudaMemcpyAsync(bounds_h_, eb_.bounds, (size_t) (NE + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    cudaMemsetAsync(sum_lat, 0, (size_t) T * LT * sizeof(float), st);
    if (cudaStreamSynchronize(st) != cudaSuccess) throw std::runtime_error("mistral5 hybrid moe_sort sync failed");
    if (hy_prof_.on) hy_prof_.sort_ms += std::chrono::duration<double, std::milli>(clk::now() - t_sort0).count();

    const uint64_t q2mx_mat_bytes = (uint64_t) LT * F / 128 * kQ2MxBlockBytes;
    const uint64_t q2mx_exp_bytes = 2 * q2mx_mat_bytes;

    struct Item {
        int32_t src_off = 0, len = 0;
        int q2mx_slot = -1;
        const uint8_t* dev = nullptr;
        const uint8_t* host = nullptr;
        uint64_t bytes = 0, down_off = 0, stage_off = 0;
        bool batch = false;
    };
    struct Batch {
        int ut = 0, dt = 0;
        bool on_vram = false, is_q2mx = false;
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
        if ((em.gu_type == kTypeMxfp4 && em.d_type == kTypeMxfp4) ||
            (q2_mx_cap_ > 0 && em.gu_type == kTypeQ2K && em.d_type == kTypeQ2K))
            any_mx = true;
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

    const auto pack_subbatches = [&](int ut, int dt, bool on_vram, bool is_q2mx, const std::vector<Item>& src_items,
                                     std::vector<Batch>& out) {
        Batch cur;
        cur.ut = ut;
        cur.dt = dt;
        cur.on_vram = on_vram;
        cur.is_q2mx = is_q2mx;
        for (const Item& src_it : src_items) {
            for (int32_t off = 0; off < src_it.len; off += max_sb_pairs_) {
                Item part = src_it;
                part.src_off = src_it.src_off + off;
                part.len = std::min(max_sb_pairs_, src_it.len - off);
                if (!cur.items.empty() && cur.pair_cnt + part.len > max_sb_pairs_) {
                    out.push_back(std::move(cur));
                    cur = Batch{};
                    cur.ut = ut;
                    cur.dt = dt;
                    cur.on_vram = on_vram;
                    cur.is_q2mx = is_q2mx;
                }
                cur.pair_cnt += part.len;
                cur.max_cnt = std::max(cur.max_cnt, part.len);
                cur.items.push_back(part);
            }
        }
        if (!cur.items.empty()) out.push_back(std::move(cur));
    };

    // Pack VRAM homes purely by pair count (no copy needed).
    std::vector<Batch> vram_plan;
    for (const auto& kv : vram_groups) pack_subbatches(kv.first.first, kv.first.second, true, false, kv.second, vram_plan);

    // Pack RAM experts into whole-expert StageChunks so every expert crosses PCIe EXACTLY ONCE regardless of max_sb_pairs.
    struct StageChunk {
        std::vector<Item> copies;
        std::vector<Batch> batches;
        bool has_pageable = false;
        bool is_q2mx = false;
    };
    std::vector<StageChunk> ram_chunks;
    for (const auto& kv : ram_groups) {
        const int ut = kv.first.first, dt = kv.first.second;
        const bool is_q2mx = q2_mx_cap_ > 0 && ut == kTypeQ2K && dt == kTypeQ2K;
        StageChunk sc;
        sc.is_q2mx = is_q2mx;
        uint64_t used_b = 0, used_page = 0;
        for (const Item& src_it : kv.second) {
            const uint64_t need_b = align256(src_it.bytes);
            const bool over_stg = used_b + need_b > staging_half_;
            const bool over_q2 = is_q2mx && (int) sc.copies.size() >= q2_mx_cap_;
            const bool over_page = !src_it.batch && hy_bounce_half_ > 0 && used_page + need_b > hy_bounce_half_;
            if (!sc.copies.empty() && (over_stg || over_q2 || over_page)) {
                pack_subbatches(ut, dt, false, sc.is_q2mx, sc.copies, sc.batches);
                ram_chunks.push_back(std::move(sc));
                sc = StageChunk{};
                sc.is_q2mx = is_q2mx;
                used_b = 0;
                used_page = 0;
            }
            Item cp = src_it;
            cp.stage_off = used_b;
            if (is_q2mx) cp.q2mx_slot = (int) sc.copies.size();
            used_b += need_b;
            if (!cp.batch) {
                sc.has_pageable = true;
                used_page += need_b;
            }
            sc.copies.push_back(cp);
        }
        if (!sc.copies.empty()) {
            pack_subbatches(ut, dt, false, sc.is_q2mx, sc.copies, sc.batches);
            ram_chunks.push_back(std::move(sc));
        }
    }

    cudaEventRecord(done_[0], st);
    cudaEventRecord(done_[1], st);

    std::vector<CopyPool::Job> copy_jobs;
    const auto issue_copy = [&](size_t idx) {
        const int slot = (int) (idx & 1);
        const StageChunk& sc = ram_chunks[idx];
        cudaStreamWaitEvent(copy_, done_[slot], 0);
        uint8_t* dst_base = staging_ + (size_t) slot * staging_half_;
        // Collect pageable items into pinned bounce using persistent CopyPool when it fits.
        uint64_t page_bytes = 0;
        for (const Item& it : sc.copies)
            if (!it.batch) page_bytes += align256(it.bytes);
        const bool use_bounce = sc.has_pageable && hy_bounce_h_[slot] != nullptr && page_bytes <= hy_bounce_half_;
        if (use_bounce) {
            if (idx >= 2) cudaEventSynchronize(copied_[slot]);
            copy_jobs.clear();
            copy_jobs.reserve(sc.copies.size());
            uint64_t off = 0;
            for (const Item& it : sc.copies) {
                if (hy_prof_.on) hy_prof_.ram_bytes += it.bytes;
                if (it.batch) {
                    batch_dst_.push_back(dst_base + it.stage_off);
                    batch_src_.push_back(it.host);
                    batch_len_.push_back(it.bytes);
                } else {
                    copy_jobs.push_back({hy_bounce_h_[slot] + off, it.host, it.bytes, it.stage_off});
                    off += align256(it.bytes);
                }
            }
            if (copy_pool_) {
                copy_pool_->run(copy_jobs);
            } else {
                for (const CopyPool::Job& j : copy_jobs) std::memcpy(j.dst, j.src, (size_t) j.bytes);
            }
            for (const CopyPool::Job& j : copy_jobs) {
                batch_dst_.push_back(dst_base + j.stage_off);
                batch_src_.push_back(j.dst);
                batch_len_.push_back(j.bytes);
            }
            flush_copies(cudaMemcpyHostToDevice, copy_);
        } else {
            for (const Item& it : sc.copies) {
                uint8_t* to = dst_base + it.stage_off;
                if (hy_prof_.on) hy_prof_.ram_bytes += it.bytes;
                if (it.batch) {
                    batch_dst_.push_back(to);
                    batch_src_.push_back(it.host);
                    batch_len_.push_back(it.bytes);
                } else {
                    cudaMemcpyAsync(to, it.host, it.bytes, cudaMemcpyHostToDevice, copy_);
                }
            }
            flush_copies(cudaMemcpyHostToDevice, copy_);
        }
        cudaEventRecord(copied_[slot], copy_);
    };

    uint64_t meta_seq = 0;
    const auto run_batch = [&](const Batch& bt, int stg_slot, bool wait_copy, bool record_done) {
        if (bt.items.empty() || bt.pair_cnt <= 0) return;
        const int mslot = (int) (meta_seq & (kSbRing - 1));
        if (meta_seq >= kSbRing) cudaEventSynchronize(meta_done_[mslot]);
        ++meta_seq;
        const int G = (int) bt.items.size();
        const uint8_t* stg_base = staging_ + (size_t) stg_slot * staging_half_;
        int32_t acc = 0;
        sb_bounds_h_[mslot][0] = 0;
        for (int q = 0; q < G; ++q) {
            const Item& it = bt.items[(size_t) q];
            if (bt.is_q2mx) {
                const uint8_t* base = hy_q2mx_buf_ + (size_t) it.q2mx_slot * q2mx_exp_bytes;
                sb_up_ptrs_h_[mslot][q] = base;
                sb_dn_ptrs_h_[mslot][q] = base + q2mx_mat_bytes;
            } else {
                const uint8_t* base = bt.on_vram ? it.dev : (stg_base + it.stage_off);
                sb_up_ptrs_h_[mslot][q] = base;
                sb_dn_ptrs_h_[mslot][q] = base + it.down_off;
            }
            sb_slices_h_[mslot][q] = {it.src_off, acc, it.len};
            acc += it.len;
            sb_bounds_h_[mslot][q + 1] = acc;
        }
        cudaMemcpyAsync(sb_bounds_d_[mslot], sb_bounds_h_[mslot], (size_t) (G + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(sb_up_ptrs_d_[mslot], sb_up_ptrs_h_[mslot], (size_t) G * sizeof(void*), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(sb_dn_ptrs_d_[mslot], sb_dn_ptrs_h_[mslot], (size_t) G * sizeof(void*), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(sb_slices_d_[mslot], sb_slices_h_[mslot], (size_t) G * sizeof(PairSlice), cudaMemcpyHostToDevice, st);
        cudaEventRecord(meta_done_[mslot], st);
        hybrid_compact_pairs(eb_.tok, eb_.dst, sb_slices_d_[mslot], G, sb_tok_, sb_dst_, st);
        if (wait_copy) cudaStreamWaitEvent(st, copied_[stg_slot], 0);
        if (bt.ut == kTypeMxfp4 && bt.dt == kTypeMxfp4) {
            mx::plan_blocks_w4(sb_bounds_d_[mslot], G, sb_blk_, st);
            mx::Product up;
            up.blobs = reinterpret_cast<const unsigned long long*>(sb_up_ptrs_d_[mslot]);
            up.w_rows = F;
            up.w_cols = LT;
            up.n = G;
            up.act = hy_xq_lat_mx_;
            up.act_rows = T;
            up.bounds = sb_bounds_d_[mslot];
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
            dn.blobs = reinterpret_cast<const unsigned long long*>(sb_dn_ptrs_d_[mslot]);
            dn.w_rows = LT;
            dn.w_cols = F;
            dn.act = sb_xq_h_;
            dn.act_rows = bt.pair_cnt;
            dn.ids = nullptr;
            dn.dst_ids = sb_iota_;
            dn.dst = sb_out_;
            dn.ld_dst = LT;
            mx::run(dn, st);
        } else if (bt.is_q2mx) {
            mx::plan_blocks(sb_bounds_d_[mslot], G, sb_blk_, st);
            mx::Product up;
            up.blobs = reinterpret_cast<const unsigned long long*>(sb_up_ptrs_d_[mslot]);
            up.w_rows = F;
            up.w_cols = LT;
            up.n = G;
            up.act = hy_xq_lat_mx_;
            up.act_rows = T;
            up.bounds = sb_bounds_d_[mslot];
            up.blk_off = sb_blk_;
            up.blocks = mx::max_blocks(bt.pair_cnt, G);
            up.ids = sb_tok_;
            up.w_mxfp4 = false;
            up.relu2_act = sb_xq_h_;
            up.relu2_rows = bt.pair_cnt;
            up.relu2_cap = g.clamp;
            mx::run(up, st);
            mx::Product dn = up;
            dn.relu2_act = nullptr;
            dn.blobs = reinterpret_cast<const unsigned long long*>(sb_dn_ptrs_d_[mslot]);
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
            up.w_ptrs = sb_up_ptrs_d_[mslot];
            up.w_rows = F;
            up.w_cols = LT;
            up.n = G;
            up.xq = sb_xq_lat_;
            up.bounds = sb_bounds_d_[mslot];
            up.ids = sb_iota_;
            up.total_rows = bt.pair_cnt;
            up.max_rows = bt.max_cnt;
            up.dst = sb_h_;
            up.ld_dst = F;
            mmq_->run(up, st);
            mmq::relu2_quantize(sb_h_, sb_xq_h_, bt.dt, bt.pair_cnt, F, g.clamp, st);
            mmq::Product dn;
            dn.type = bt.dt;
            dn.w_ptrs = sb_dn_ptrs_d_[mslot];
            dn.w_rows = LT;
            dn.w_cols = F;
            dn.n = G;
            dn.xq = sb_xq_h_;
            dn.bounds = sb_bounds_d_[mslot];
            dn.ids = sb_iota_;
            dn.total_rows = bt.pair_cnt;
            dn.max_rows = bt.max_cnt;
            dn.dst = sb_out_;
            dn.ld_dst = LT;
            mmq_->run(dn, st);
        }
        hybrid_weighted_add(sb_out_, sb_dst_, rw, bt.pair_cnt, K, LT, sum_lat, st);
        if (record_done) cudaEventRecord(done_[stg_slot], st);
    };

    // Kick off first RAM StageChunk copy asynchronously before running VRAM homes so CPU bounce + PCIe overlap GPU.
    const bool use_async_prod = copy_pool_ != nullptr;
    const auto submit_copy = [&](size_t idx) {
        const int slot = (int) (idx & 1);
        if (use_async_prod) copy_pool_->submit_slot(slot, [&, idx] { issue_copy(idx); });
        else issue_copy(idx);
    };
    if (!ram_chunks.empty()) submit_copy(0);
    const auto tv0 = hy_prof_.on ? clk::now() : clk::time_point{};
    for (const Batch& vb : vram_plan) run_batch(vb, 0, false, false);
    if (hy_prof_.on) {
        hy_prof_.vram_batches += vram_plan.size();
        cudaStreamSynchronize(st);
        hy_prof_.vram_ms += std::chrono::duration<double, std::milli>(clk::now() - tv0).count();
    }
    const int64_t q2_mat_blocks = (int64_t) LT * F / 256;
    for (size_t i = 0; i < ram_chunks.size(); ++i) {
        const int slot = (int) (i & 1);
        const auto tw0 = hy_prof_.on ? clk::now() : clk::time_point{};
        if (use_async_prod) copy_pool_->wait_slot(slot);
        if (hy_prof_.on) {
            cudaEventSynchronize(copied_[slot]);
            hy_prof_.ram_copy_wait_ms += std::chrono::duration<double, std::milli>(clk::now() - tw0).count();
        }
        // Start filling the OTHER slot on the background producer BEFORE running this slot's GPU compute.
        if (i + 1 < ram_chunks.size()) submit_copy(i + 1);
        const auto tm0 = hy_prof_.on ? clk::now() : clk::time_point{};
        const StageChunk& sc = ram_chunks[i];
        if (sc.is_q2mx && !sc.copies.empty()) {
            if (i >= 2) cudaEventSynchronize(done_[slot]);
            const int n_q2 = (int) sc.copies.size();
            const uint8_t* stg_base = staging_ + (size_t) slot * staging_half_;
            for (int qi = 0; qi < n_q2; ++qi) {
                const Item& it = sc.copies[(size_t) qi];
                const uint8_t* src_base = stg_base + it.stage_off;
                uint8_t* dst_base = hy_q2mx_buf_ + (size_t) it.q2mx_slot * q2mx_exp_bytes;
                hy_dq_src_h_[slot][2 * qi] = src_base;
                hy_dq_src_h_[slot][2 * qi + 1] = src_base + it.down_off;
                hy_dq_dst_h_[slot][2 * qi] = dst_base;
                hy_dq_dst_h_[slot][2 * qi + 1] = dst_base + q2mx_mat_bytes;
            }
            const size_t ptr_bytes = (size_t) 2 * n_q2 * sizeof(void*);
            cudaMemcpyAsync(hy_dq_src_d_[slot], hy_dq_src_h_[slot], ptr_bytes, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(hy_dq_dst_d_[slot], hy_dq_dst_h_[slot], ptr_bytes, cudaMemcpyHostToDevice, st);
            cudaStreamWaitEvent(st, copied_[slot], 0);
            dequant_q2k_to_mxfp8_batch(hy_dq_src_d_[slot], hy_dq_dst_d_[slot], 2 * n_q2, q2_mat_blocks, st);
            // Release staging_[slot] immediately after dequant so copy_ can refill it during mx::run!
            cudaEventRecord(done_[slot], st);
            if (hy_prof_.on) {
                cudaEventSynchronize(done_[slot]);
                hy_prof_.ram_dq_ms += std::chrono::duration<double, std::milli>(clk::now() - tm0).count();
            }
            const auto tr0 = hy_prof_.on ? clk::now() : clk::time_point{};
            const auto& bts = sc.batches;
            for (size_t bi = 0; bi < bts.size(); ++bi)
                run_batch(bts[bi], slot, false, false);
            if (hy_prof_.on) {
                hy_prof_.ram_copies += 1;
                hy_prof_.ram_batches += sc.batches.size();
                cudaStreamSynchronize(st);
                hy_prof_.ram_mmq_ms += std::chrono::duration<double, std::milli>(clk::now() - tr0).count();
            }
        } else {
            const auto& bts = sc.batches;
            for (size_t bi = 0; bi < bts.size(); ++bi)
                run_batch(bts[bi], slot, bi == 0, bi + 1 == bts.size());
            if (hy_prof_.on) {
                hy_prof_.ram_copies += 1;
                hy_prof_.ram_batches += sc.batches.size();
                cudaStreamSynchronize(st);
                hy_prof_.ram_mmq_ms += std::chrono::duration<double, std::milli>(clk::now() - tm0).count();
            }
        }
    }
    if (use_async_prod) copy_pool_->wait_idle();
    if (hy_bounce_h_[0] && !ram_chunks.empty()) {
        cudaEventSynchronize(copied_[0]);
        if (ram_chunks.size() > 1) cudaEventSynchronize(copied_[1]);
    }
}

}  // namespace basalt::models::mistral5
