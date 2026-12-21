// src/models/mistral5/experts.cpp - see experts.hpp.
#include "models/mistral5/experts.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/cpu.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/peer_direct.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace basalt::models::mistral5 {
namespace cpu = kernels::cpu;

namespace {
// The doorbell's thread spins this long after its last visit or window, then naps a step at a time until the next.
constexpr std::chrono::milliseconds kSpin{20}, kNap{1};
}  // namespace

struct TierExperts::Impl {
    core::ExpertTier* tier = nullptr;
    int n_layers = 0, n_expert = 0, k = 0, width = 0, learn_layers = 0;
    int rows_cap = 0, pairs = 0;         // a window's rows and (row, slot) pairs at most: the model's batch rows
    bool off = false;
    // placement, written between windows: the device tables and their pinned staging; the host's view of each expert
    unsigned long long* d_tab = nullptr;   // [layer][n_expert] card addresses, then [layer][n_expert] the drafter's ring table
    unsigned long long* h_tab = nullptr;   // (0 for an expert the second card holds: the only ones its doorbell takes)
    std::vector<uint8_t> on_card;        // [layer * n_expert + e]
    std::vector<uint8_t> on_peer;        // [layer * n_expert + e] held by the layer's second card
    std::vector<uint8_t> on_file;        // [layer * n_expert + e] mmap'd from file (not in VRAM/peer/RAM)
    std::vector<const uint8_t*> blob;    // [layer * n_expert + e] the host blob of an expert off the card
    bool tables = false;
    // the tier's own tables as the last rebuild read them. The places an expert has change in them, except the card slots'
    // addresses, which change only where slots are lent or taken back, and the code that does that rebuilds (prompt_begin)
    std::vector<int32_t> seen_res, seen_ram;
    std::vector<std::vector<int32_t>> seen_peer;
    bool seen_failed = false;
    std::unique_ptr<PeerDirect> pd;      // the second cards' pairs card to card (null: through the host)
    bool direct_on = false;              // the window being built runs card to card
    // the windows' choices: device [layer][pairs] and pinned host; the rows of the window whose log is pending
    cudaEvent_t log_done = nullptr;
    int32_t* d_log = nullptr;
    int32_t* h_log = nullptr;
    int log_rows = 0;
    std::vector<uint64_t> before;        // [pairs] the recency of a layer's distinct choices before their lookup
    std::vector<uint8_t> row_kept;       // [rows_cap] the pending window's rows its sessions kept (0 until they settle)
    std::vector<cudaEvent_t> done_ev;    // [layer] behind the layer's merge
    // mapped: the bell, the experts' inputs [rows_cap][width], the choices [pairs], the host's rows [pairs][width]
    MoeBell* bell = nullptr;
    MoeBell* bell_dev = nullptr;
    uint32_t* seq = nullptr;
    float* x_m = nullptr;
    float* x_dev = nullptr;
    int32_t* ids_m = nullptr;
    int32_t* ids_dev = nullptr;
    float* out_m = nullptr;
    float* out_dev = nullptr;
    static constexpr int kActSlots = 4;
    uint8_t* acts = nullptr;             // [kActSlots][rows_cap][kNativeActBytes]
    std::vector<uint8_t> quant;          // [kActSlots * rows_cap] a row with a pair off the card
    std::vector<int32_t> uniq;           // [pairs] a layer's distinct choices
    std::vector<cpu::ExpertJobMulti> jobs;
    std::vector<uint8_t> job_file;       // [pairs] 1 if jobs[j].blob is file-backed (mmap)
    std::vector<uint8_t> done_buf;       // [pairs] reusable scratch for v8 mixed-format grouping
    std::vector<int> job_of;
    kernels::NativeExpertLayout layout{};   // the card's experts' kernels, which a second card runs too (same bits)
    std::vector<int32_t> kind;              // [pairs] a visit's pairs the second card computes (2)
    std::thread server;
    std::atomic<bool> stop{false}, napping{false};
    std::atomic<uint32_t> wakes{0};
    std::mutex nap_mu;
    std::condition_variable nap_cv;
    mutable std::mutex err_mu;
    std::string error;
    std::string prof_path;
    std::vector<uint64_t> prof_raw;      // [learn_layers * n_expert]
    std::vector<uint64_t> prof_rank_w;   // [learn_layers * n_expert] weighted by (k - slot)
    uint64_t prof_tokens = 0;

    ~Impl() {
        if (!prof_path.empty() && prof_tokens > 0 && !prof_raw.empty()) {
            if (FILE* f = std::fopen(prof_path.c_str(), "w")) {
                std::fprintf(f, "# tokens=%llu layers=%d experts=%d k=%d\n",
                             (unsigned long long) prof_tokens, learn_layers, n_expert, k);
                std::fprintf(f, "layer,expert,raw_hits,rank_weighted\n");
                for (int l = 0; l < learn_layers; ++l) {
                    const size_t off = (size_t) l * n_expert;
                    for (int e = 0; e < n_expert; ++e) {
                        if (prof_raw[off + e] > 0)
                            std::fprintf(f, "%d,%d,%llu,%llu\n", l, e,
                                         (unsigned long long) prof_raw[off + e],
                                         (unsigned long long) prof_rank_w[off + e]);
                    }
                }
                std::fclose(f);
            }
        }
        if (server.joinable()) {
            std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
            stop.store(true, std::memory_order_seq_cst);
            {
                std::lock_guard<std::mutex> lk(nap_mu);
                nap_cv.notify_all();
            }
            server.join();
        }
        for (cudaEvent_t e : done_ev)
            if (e) cudaEventDestroy(e);
        if (seq) cudaFree(seq);
        if (d_tab) cudaFree(d_tab);
        if (log_done) cudaEventDestroy(log_done);
        if (d_log) cudaFree(d_log);
        for (void* p : {(void*) bell, (void*) x_m, (void*) ids_m, (void*) h_tab, (void*) h_log})
            if (p) cudaFreeHost(p);
        if (acts) platform::free_aligned(acts);
    }

    void fail(const std::string& why) {
        {
            std::lock_guard<std::mutex> lk(err_mu);
            if (error.empty()) error = why;
        }
        basalt::log::error("basalt mistral5", "experts off the card: %s", why.c_str());
        std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
    }

    void run_cpu_jobs(int nj, const cpu::NativeFmt& f) {
        if (nj <= 0) return;
#ifdef _WIN32
        // Partition in-place: RAM-resident jobs [0, n_ram) first, file-backed (mmap) jobs [n_ram, nj) last.
        // Launching RAM jobs on the pool first lets the doorbell thread overlap PrefetchVirtualMemory (NVMe IO)
        // with the worker threads' AVX-512 compute on RAM experts.
        int n_ram = 0;
        for (int i = 0; i < nj; ++i) {
            if (!job_file[(size_t) i]) {
                if (i != n_ram) {
                    std::swap(jobs[(size_t) i], jobs[(size_t) n_ram]);
                    std::swap(job_file[(size_t) i], job_file[(size_t) n_ram]);
                }
                ++n_ram;
            }
        }
        const int n_file = nj - n_ram;
        if (n_file > 0) {
            WIN32_MEMORY_RANGE_ENTRY ranges[64];
            ULONG n_pf = 0;
            for (int j = n_ram; j < nj && n_pf < 64; ++j) {
                ranges[n_pf].VirtualAddress = (PVOID) jobs[(size_t) j].blob;
                ranges[n_pf].NumberOfBytes = (SIZE_T) (jobs[(size_t) j].fmt ? jobs[(size_t) j].fmt->bytes : f.bytes);
                ++n_pf;
            }
            if (n_ram > 0) {
                tier->pool()->start_split_multi_native(f, jobs.data(), n_ram);
                if (n_pf > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), n_pf, ranges, 0);
                tier->pool()->finish_split_multi_native();
                tier->pool()->start_split_multi_native(f, jobs.data() + n_ram, n_file);
                tier->pool()->finish_split_multi_native();
                return;
            }
            if (n_pf > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), n_pf, ranges, 0);
        }
#endif
        tier->pool()->start_split_multi_native(f, jobs.data(), nj);
        tier->pool()->finish_split_multi_native();
    }

    // On the doorbell's thread: the pool computes the layer's pairs off the card, each expert's rows in jobs of up to
    // cpu::MAXT, into the mapped rows of their pairs.
    void run(int layer, int rows, bool peer_only) {
        const int n = rows * k;
        const size_t base = (size_t) layer * n_expert;
        // the second card's pairs first: it computes them from the same rows while the pool does the RAM ones
        core::PeerExperts* peer = tier->peer_for(layer);
        bool peer_on = false;
        if (peer) {
            for (int p = 0; p < n; ++p) {
                const int e = ids_m[p];
                kind[p] = e >= 0 && e < n_expert && on_peer[base + e] ? 2 : 0;
                peer_on = peer_on || kind[p] == 2;
            }
            std::string err;
            if (peer_on && !peer->launch_layout(layer, layout, x_m, ids_m, rows, k, kind.data(), err, out_m)) {
                fail("the second card: " + err);
                return;
            }
        }
        if (!tier->has_per_expert_layer(layer)) {
            std::fill(job_of.begin(), job_of.end(), -1);
            std::fill(quant.begin(), quant.end(), 0);
            int nj = 0;
            for (int p = 0; p < n; ++p) {
                const int e = ids_m[p], r = p / k;
                if (peer_only || e < 0 || e >= n_expert || on_card[base + e] || on_peer[base + e]) continue;
                int& j = job_of[(size_t) e];
                if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
                    j = nj++;
                    jobs[(size_t) j] = cpu::ExpertJobMulti{};
                    jobs[(size_t) j].blob = blob[base + e];
                    job_file[(size_t) j] = on_file[base + e];
                }
                cpu::ExpertJobMulti& job = jobs[(size_t) j];
                job.nact[job.nt] = acts + (size_t) r * cpu::kNativeActBytes;
                job.out[job.nt++] = out_m + (size_t) p * width;
                quant[(size_t) r] = 1;
            }
            const cpu::NativeFmt& f = tier->fmt(layer);
            for (int r = 0; r < rows; ++r)
                if (quant[(size_t) r]) cpu::native_quant_act(f, x_m + (size_t) r * width, acts + (size_t) r * cpu::kNativeActBytes);
            run_cpu_jobs(nj, f);
        } else {
            // v8 mixed-precision layer: batch all non-EXL3/STQ experts that fit in kActSlots activation formats
            // (e.g. MXFP4/Q8_0 and Q2_K/Q8_K) into ONE pool wave so spilled hot experts do not add an extra barrier.
            std::fill_n(done_buf.begin(), (size_t) n, (uint8_t) 0);
            for (int p0 = 0; p0 < n; ++p0) {
                if (done_buf[(size_t) p0]) continue;
                const int e0 = ids_m[p0];
                if (peer_only || e0 < 0 || e0 >= n_expert || on_card[base + e0] || on_peer[base + e0]) {
                    done_buf[(size_t) p0] = 1;
                    continue;
                }
                const cpu::NativeFmt& f0 = tier->fmt_at(layer, e0);
                const bool f0_f32 = f0.gu_act == cpu::kNativeActF32;
                int slot_act[kActSlots] = {-1, -1, -1, -1};
                const cpu::NativeFmt* slot_fmt[kActSlots] = {};
                int n_slots = 0;
                std::fill(job_of.begin(), job_of.end(), -1);
                std::fill(quant.begin(), quant.end(), 0);
                int nj = 0;
                for (int p = p0; p < n; ++p) {
                    if (done_buf[(size_t) p]) continue;
                    const int e = ids_m[p], r = p / k;
                    if (peer_only || e < 0 || e >= n_expert || on_card[base + e] || on_peer[base + e]) {
                        done_buf[(size_t) p] = 1;
                        continue;
                    }
                    const cpu::NativeFmt& fi = tier->fmt_at(layer, e);
                    if (f0_f32) {
                        if (fi.gu_act != f0.gu_act) continue;
                    } else if (fi.gu_act == cpu::kNativeActF32 || fi.n_embd != f0.n_embd || fi.n_ff != f0.n_ff) {
                        continue;
                    }
                    int slot = -1;
                    for (int s = 0; s < n_slots; ++s) {
                        if (slot_act[s] == fi.gu_act) { slot = s; break; }
                    }
                    if (slot < 0) {
                        if (n_slots >= kActSlots) continue;
                        slot = n_slots++;
                        slot_act[slot] = fi.gu_act;
                        slot_fmt[slot] = &fi;
                    }
                    done_buf[(size_t) p] = 1;
                    int& j = job_of[(size_t) e];
                    if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
                        j = nj++;
                        jobs[(size_t) j] = cpu::ExpertJobMulti{};
                        jobs[(size_t) j].blob = blob[base + e];
                        jobs[(size_t) j].fmt = &fi;
                        job_file[(size_t) j] = on_file[base + e];
                    }
                    cpu::ExpertJobMulti& job = jobs[(size_t) j];
                    const size_t aoff = ((size_t) slot * rows_cap + r) * cpu::kNativeActBytes;
                    job.nact[job.nt] = acts + aoff;
                    job.out[job.nt++] = out_m + (size_t) p * width;
                    quant[(size_t) slot * rows_cap + r] = 1;
                }
                for (int s = 0; s < n_slots; ++s)
                    for (int r = 0; r < rows; ++r)
                        if (quant[(size_t) s * rows_cap + r])
                            cpu::native_quant_act(*slot_fmt[s], x_m + (size_t) r * width,
                                                  acts + ((size_t) s * rows_cap + r) * cpu::kNativeActBytes);
                run_cpu_jobs(nj, f0);
            }
        }
        std::string err;
        if (peer_on && !peer->finish(out_m, err)) fail("the second card: " + err);
    }

    void serve() {
        // Stay off the main device: switching away from it can block behind a launch waiting for our merge.
        if (auto* peer = tier->peer()) {
            if (const cudaError_t ce = cudaSetDevice(peer->device()); ce != cudaSuccess) {
                fail(std::string("selecting the peer: ") + cudaGetErrorString(ce));
                return;
            }
        }
        std::atomic_ref<uint32_t> ring(bell->ring), ticket(bell->ticket), fin(bell->done);
        auto busy = std::chrono::steady_clock::now();
        uint32_t seen = wakes.load(std::memory_order_relaxed), spins = 0;
        for (;;) {
            if (const uint32_t w = ring.load(std::memory_order_acquire)) {
                const uint32_t visit = ticket.load(std::memory_order_relaxed);
                ring.store(0, std::memory_order_relaxed);
                run((int) (w >> 8 & 0xffu), (int) (w >> 16), (w & 2u) != 0);
                fin.store(visit, std::memory_order_release);
                busy = std::chrono::steady_clock::now();
                continue;
            }
            if (stop.load(std::memory_order_relaxed)) return;
            basalt::platform::cpu_relax();
            if ((++spins & 63u) != 0) continue;
            const auto now = std::chrono::steady_clock::now();
            if (const uint32_t wk = wakes.load(std::memory_order_acquire); wk != seen) {
                seen = wk;
                busy = now;
            }
            if (now - busy < kSpin) continue;
            std::unique_lock<std::mutex> lk(nap_mu);
            napping.store(true, std::memory_order_seq_cst);
            nap_cv.wait_for(lk, kNap, [&] {
                return wakes.load(std::memory_order_seq_cst) != seen || stop.load(std::memory_order_relaxed) ||
                       ring.load(std::memory_order_acquire) != 0;
            });
            napping.store(false, std::memory_order_relaxed);
        }
    }

    void wake() {
        wakes.fetch_add(1, std::memory_order_seq_cst);
        if (napping.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(nap_mu);
            nap_cv.notify_one();
        }
    }

    size_t tab_n() const { return (size_t) n_layers * n_expert; }

    // The tier's placement into the tables; false when an expert has no place at all.
    bool place(cudaStream_t stream, std::string& err) {
        bool changed = !tables;
        tables = false;   // a failed rebuild or upload must force a full write on retry
        const auto& ram_tab = tier->ram_table();
        for (int l = 0; l < n_layers; ++l) {
            const size_t base = (size_t) l * n_expert;
            for (int e = 0; e < n_expert; ++e) {
                if (tier->is_pruned(l, e)) {
                    changed = changed || h_tab[base + e] != 0 || h_tab[tab_n() + base + e] != 0;
                    if (pd) pd->set(l, e, nullptr);
                    h_tab[base + e] = 0;
                    on_card[base + e] = 0;
                    on_peer[base + e] = 0;
                    on_file[base + e] = 0;
                    h_tab[tab_n() + base + e] = 0;
                    blob[base + e] = nullptr;
                    continue;
                }
                const core::ExpertTier::Source s = tier->locate(l, e);
                unsigned long long t = 0;
                const uint8_t* hb = nullptr;
                if (s.dev) {
                    if (!tier->gpu_type_ok(l, e)) {
                        err = "mistral5: non-MXFP4 expert " + std::to_string(e) + " of layer " + std::to_string(l) +
                              " landed in VRAM";
                        return false;
                    }
                    t = (unsigned long long) s.dev;
                } else if (!s.peer && !(hb = tier->host_blob(l, e))) {
                    err = "mistral5: expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place";
                    return false;
                }
                changed = changed || h_tab[base + e] != t;
                if (pd) pd->set(l, e, s.dev ? nullptr : s.peer);
                h_tab[base + e] = t;
                on_card[base + e] = t != 0;
                on_peer[base + e] = !s.dev && s.peer;
                const bool in_ram = (base + e < ram_tab.size()) && ram_tab[base + e] >= 0;
                on_file[base + e] = (!on_card[base + e] && !on_peer[base + e] && !in_ram) ? 1 : 0;
                const unsigned long long r = on_peer[base + e] ? 0 : 1;
                changed = changed || h_tab[tab_n() + base + e] != r;
                h_tab[tab_n() + base + e] = r;
                blob[base + e] = hb;
            }
        }
        if (pd && !pd->push(stream, stream == nullptr, err)) return false;
        if (changed) {
            const cudaError_t ce = cudaMemcpyAsync(d_tab, h_tab, 2 * tab_n() * sizeof(unsigned long long),
                                                    cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) {
                err = std::string("mistral5: expert tables: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        tier->publish_held(stream);
        remember();
        tables = true;
        return true;
    }

    // The copies the window before carried land and the tables take them.
    bool ready(cudaStream_t stream, std::string& err, bool window = false) {
        tier->settle();
        if (window && tables && unchanged()) return true;   // the tables are what the last rebuild left
        return place(stream, err);
    }

    void remember() {
        seen_res = tier->residency_table();
        seen_ram = tier->ram_table();
        seen_failed = tier->tier_failed();
        const auto& ps = tier->peers();
        seen_peer.resize(ps.size());
        for (size_t i = 0; i < ps.size(); ++i) seen_peer[i] = ps[i]->residency();
    }

    // Whether the tier's tables are what the last rebuild read. A card slot's address is not among them: it changes only
    // where slots are lent or taken back (the prompt path, the image encoder, cache growth, sleep), and every such call
    // is followed by prompt_begin, which rebuilds. A new lend, shrink or take back needs a prompt_begin after it.
    bool unchanged() const {
        if (tier->tier_failed() != seen_failed || tier->residency_table() != seen_res || tier->ram_table() != seen_ram)
            return false;
        const auto& ps = tier->peers();
        if (ps.size() != seen_peer.size()) return false;
        for (size_t i = 0; i < ps.size(); ++i)
            if (ps[i]->residency() != seen_peer[i]) return false;
        return true;
    }

    // The pending window's choices through the tier's lookups and promotions (their copies wait for the next window's
    // merges, issue_copies).
    bool learn(std::string& err) {
        if (log_rows <= 0) return true;
        // Consecutive prompt windows need not sync between launches. Wait only for the preceding read-back.
        if (const cudaError_t ce = core::window_sync::host_sync(log_done); ce != cudaSuccess) {
            err = std::string("choice log fence: ") + cudaGetErrorString(ce);
            return false;
        }
        const int n = log_rows * k;
        if (!prof_path.empty()) {
            for (int r = 0; r < log_rows; ++r) {
                if (!row_kept[r]) continue;
                ++prof_tokens;
                for (int l = 0; l < learn_layers; ++l) {
                    const int32_t* row_ids = h_log + (size_t) l * pairs + (size_t) r * k;
                    const size_t off = (size_t) l * n_expert;
                    for (int j = 0; j < k; ++j) {
                        const int32_t e = row_ids[j];
                        if (e >= 0 && e < n_expert) {
                            prof_raw[off + e] += 1;
                            prof_rank_w[off + e] += (uint64_t) (k - j);
                        }
                    }
                }
            }
        }
        tier->begin_token(log_rows);
        static const bool batch_misses = [] {
            const char* v = std::getenv("BASALT_BATCH_MISSES");
            return !v || v[0] != '0';
        }();
        if (batch_misses && !tier->begin_miss_batch(err)) return false;
        for (int l = 0; l < learn_layers; ++l) {   // the MTP block's experts move with the main layers' only
            const int32_t* ids = h_log + (size_t) l * pairs;
            int nu = 0;
            for (int i = 0; i < n; ++i) {
                const int32_t e = ids[i];
                if (e < 0) continue;
                bool seen = false;
                for (int j = 0; j < nu && !seen; ++j) seen = uniq[j] == e;
                if (!seen) uniq[nu++] = e;
            }
            if (nu == 0) continue;
            tier->stamps_of(l, uniq.data(), nu, before.data());
            core::ExpertTier::Lookup lk;
            if (!tier->lookup(l, uniq.data(), nu, lk, err)) {
                if (batch_misses) {
                    std::string ignore;
                    tier->flush_miss_batch(ignore);
                }
                return false;
            }
            tier->promote(l, lk);
            tier->stamp_rows(l, ids, log_rows, k, row_kept.data(), uniq.data(), nu, before.data());
        }
        if (batch_misses && !tier->flush_miss_batch(err)) return false;
        log_rows = 0;
        return true;
    }
};

TierExperts::TierExperts() : impl_(std::make_unique<Impl>()) {}
TierExperts::~TierExperts() = default;

std::unique_ptr<TierExperts> TierExperts::make(const Mistral5Model& m, core::ExpertTier& tier, float* rows, std::string& err) {
    const Geometry& g = m.geo();
    const int n_layers = (int) m.pack().experts.size();
    const int rows_cap = m.window_rows();
    if (rows_cap < kRows || rows_cap > kBatchCap || g.n_used > 16 || n_layers > 0xff + 1) {
        err = "mistral5: the experts off the card do not fit this geometry";
        return nullptr;
    }
    std::unique_ptr<TierExperts> out(new TierExperts());
    Impl& p = *out->impl_;
    p.tier = &tier;
    p.n_layers = n_layers;
    p.n_expert = g.n_expert;
    p.k = g.n_used;
    p.width = g.n_latent;
    p.rows_cap = rows_cap;
    if (const char* env_prof = std::getenv("BASALT_PROFILE_EXPERTS"); env_prof && env_prof[0] != '\0') {
        p.prof_path = env_prof;
        p.prof_raw.assign((size_t) m.pack().experts.size() * g.n_expert, 0);
        p.prof_rank_w.assign((size_t) m.pack().experts.size() * g.n_expert, 0);
    }
    p.pairs = rows_cap * g.n_used;
    p.quant.assign((size_t) Impl::kActSlots * rows_cap, 0);
    p.row_kept.assign((size_t) rows_cap, 0);
    p.before.assign((size_t) p.pairs, 0);
    p.kind.assign((size_t) p.pairs, 0);
    p.uniq.assign((size_t) p.pairs, 0);
    const size_t tab_n = (size_t) p.n_layers * p.n_expert;
    p.on_card.assign(tab_n, 0);
    p.on_peer.assign(tab_n, 0);
    p.on_file.assign(tab_n, 0);
    p.layout = kernels::native_expert_layout(39, 39, g.n_latent, g.n_ff_exp);
    kernels::native_expert_gateless(p.layout, g.clamp);
    p.blob.assign(tab_n, nullptr);
    p.jobs.resize((size_t) p.pairs);
    p.job_file.assign((size_t) p.pairs, 0);
    p.done_buf.assign((size_t) p.pairs, 0);
    p.job_of.assign((size_t) g.n_expert, -1);
    p.acts = (uint8_t*) platform::alloc_aligned((size_t) Impl::kActSlots * rows_cap * cpu::kNativeActBytes, 64);
    const unsigned mapped = cudaHostAllocMapped | cudaHostAllocPortable;
    if (!p.acts || cudaMalloc(&p.d_tab, 2 * tab_n * sizeof(unsigned long long)) != cudaSuccess ||
        cudaHostAlloc((void**) &p.h_tab, 2 * tab_n * sizeof(unsigned long long), cudaHostAllocDefault) != cudaSuccess ||
        cudaEventCreateWithFlags(&p.log_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaMalloc(&p.d_log, (size_t) p.n_layers * p.pairs * sizeof(int32_t)) != cudaSuccess ||
        cudaHostAlloc((void**) &p.h_log, (size_t) p.n_layers * p.pairs * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &p.bell, sizeof(MoeBell), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.bell_dev, p.bell, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.x_m, (size_t) rows_cap * p.width * sizeof(float), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.x_dev, p.x_m, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.ids_m, (size_t) p.pairs * sizeof(int32_t), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.ids_dev, p.ids_m, 0) != cudaSuccess || !(p.out_m = rows) ||
        cudaHostGetDevicePointer((void**) &p.out_dev, p.out_m, 0) != cudaSuccess ||
        cudaMalloc(&p.seq, sizeof(uint32_t)) != cudaSuccess || cudaMemset(p.seq, 0, sizeof(uint32_t)) != cudaSuccess) {
        cudaGetLastError();
        err = "mistral5: cannot set up the experts' tables and hand-off";
        return nullptr;
    }
    p.done_ev.assign((size_t) p.n_layers, nullptr);
    for (cudaEvent_t& e : p.done_ev)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "mistral5: cannot create the experts' events";
            return nullptr;
        }
    std::memset(p.h_tab, 0, 2 * tab_n * sizeof(unsigned long long));
    *p.bell = MoeBell{};
    tier.settle();
    if (!tier.peers().empty()) {
        std::string why;
        p.pd = PeerDirect::make(tier, g, why);
        if (!p.pd) basalt::log::warn("basalt mistral5", "peer exchange through the host: %s", why.c_str());
    }
    if (!p.place(nullptr, err) || cudaDeviceSynchronize() != cudaSuccess) {
        if (err.empty()) err = "mistral5: cannot write the expert tables";
        return nullptr;
    }
    // the hand-off stays up even with every expert on the card: SLEEP gives the card's copies back
    p.off = true;
    p.learn_layers = g.n_moe;
    if (p.off) {
        p.server = std::thread([&p] { p.serve(); });
        basalt::log::info("basalt mistral5", "experts: the card's from its tables, the others through the doorbell (%d pool workers%s)",
                          tier.pool()->workers(), tier.peer() ? ", beside the second card's" : "");
    }
    return out;
}

bool TierExperts::off_card() const { return impl_->off; }
const unsigned long long* TierExperts::tab(int l) const { return impl_->d_tab + (size_t) l * impl_->n_expert; }

bool TierExperts::begin_window(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (!p.off) return true;
    if (failed(err)) return false;
    // Process the previous window's routing/refills BEFORE rebuilding tables & launching the next window,
    // so read_misses() never overwrites a RAM slot while the doorbell thread is reading it.
    if (!p.learn(err)) return false;
    p.wake();
    return p.ready(stream, err, true);
}

bool TierExperts::launch_peers(int rows, std::string& err) {
    Impl& p = *impl_;
    if (!p.pd || rows > kPeerRows) return true;
    if (failed(err) || !p.pd->post(rows, err)) return false;   // queued by a thread of its own while this one launches the window
    p.direct_on = true;
    return true;
}

void TierExperts::peer_send(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream) {
    Impl& p = *impl_;
    if (p.direct_on && l < p.pd->layers()) mistral5::peer_send(p.pd->link(l), ids, x, rows, p.k, p.width, stream);
}

void TierExperts::ring(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_ring(ids, rows, p.k, tab(l), x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev, p.seq, stream, false,
             p.direct_on && l < p.pd->layers() ? p.pd->link(l).has : nullptr);
    if (l < p.learn_layers) {
        if (const cudaError_t ce = cudaMemcpyAsync(p.d_log + (size_t) l * p.pairs, ids, (size_t) rows * p.k * sizeof(int32_t),
                                                   cudaMemcpyDeviceToDevice, stream);
            ce != cudaSuccess)
            p.fail(std::string("choice log copy: ") + cudaGetErrorString(ce));
    }
}

bool TierExperts::peer() const { return impl_->tier->peer() != nullptr; }

void TierExperts::ring_peer(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_ring(ids, rows, p.k, p.d_tab + p.tab_n() + (size_t) l * p.n_expert, x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev,
             p.seq, stream, /*peer_only=*/true);
}

void TierExperts::merge_peer(int l, int rows, const int32_t* ids, float* out, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_merge(ids, rows, p.k, p.d_tab + p.tab_n() + (size_t) l * p.n_expert, p.out_dev, out, p.width, p.bell_dev, p.seq, stream);
}

void TierExperts::merge(int l, int rows, const int32_t* ids, float* out, cudaStream_t stream, const void* warm,
                        size_t warm_bytes) {
    Impl& p = *impl_;
    moe_merge(ids, rows, p.k, tab(l), p.out_dev, out, p.width, p.bell_dev, p.seq, stream, warm, warm_bytes,
              p.direct_on && l < p.pd->layers() ? p.pd->link(l) : PeerLink{});
    if (l < p.learn_layers) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cs);   // a captured window records the event as its own node
        if (const cudaError_t ce = cudaEventRecordWithFlags(p.done_ev[(size_t) l], stream,
                                                            cs == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault);
            ce != cudaSuccess)
            p.fail(std::string("merge event: ") + cudaGetErrorString(ce));
    }
}

void TierExperts::issue_copies() {
    Impl& p = *impl_;
    if (!p.off) return;
    for (int l = 0; l < p.n_layers; ++l) p.tier->issue_after(l, p.done_ev[(size_t) l]);
}

void TierExperts::end_window(int rows, cudaStream_t stream) {
    Impl& p = *impl_;
    if (!p.off) return;
    p.log_rows = rows;
    if (p.direct_on) {
        if (std::string e; !p.pd->settle(e)) p.fail(e);
        p.pd->end(stream);
        p.direct_on = false;
    }
    std::fill(p.row_kept.begin(), p.row_kept.end(), (uint8_t) 0);
    if (const cudaError_t ce = cudaMemcpyAsync(p.h_log, p.d_log, (size_t) p.n_layers * p.pairs * sizeof(int32_t),
                                               cudaMemcpyDeviceToHost, stream);
        ce != cudaSuccess)
        p.fail(std::string("choice log read-back: ") + cudaGetErrorString(ce));
    if (const cudaError_t ce = cudaEventRecord(p.log_done, stream); ce != cudaSuccess)
        p.fail(std::string("choice log event: ") + cudaGetErrorString(ce));
}

void TierExperts::settle_rows(int row0, int kept) {
    Impl& p = *impl_;
    if (!p.off || p.log_rows <= 0) return;
    for (int r = row0; r < row0 + kept && r < p.log_rows; ++r) p.row_kept[(size_t) r] = 1;
}

bool TierExperts::prompt_begin(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (!p.off) return true;
    if (failed(err)) return false;
    return p.ready(stream, err) && p.learn(err);
}

bool TierExperts::failed(std::string& err) const {
    if (impl_->pd) {
        if (const int word = impl_->pd->lost(); word != 0) {
            const int layer = (word >> 8) - 1;   // the wait's number in the low byte, its layer plus one above it
            err = "mistral5: a wait for the second card gave up (wait " + std::to_string(word & 255) +
                  (layer >= 0 ? ", layer " + std::to_string(layer) : std::string()) + ")";
            return true;
        }
    }
    std::lock_guard<std::mutex> lk(impl_->err_mu);
    if (impl_->error.empty()) return false;
    err = "mistral5: experts off the card: " + impl_->error;
    return true;
}

bool route_dump_enabled() {
    static const bool enabled = [] {
        const char* p = std::getenv("BASALT_DUMP_ROUTE_FILE");
        return p && p[0] != '\0';
    }();
    return enabled;
}

void dump_layer_route(int layer, int rows, int width, int k, const float* lat, const int32_t* ids, const float* rw,
                      const float* ex_rows, cudaStream_t stream) {
    if (!route_dump_enabled() || rows <= 0) return;
    struct Dumper {
        std::mutex mu;
        FILE* f = nullptr;
        float* d_norms = nullptr;
        size_t cap_pairs = 0;
        std::vector<float> h_lat, h_rw, h_ynorm;
        std::vector<int32_t> h_ids;
        Dumper() {
            const char* p = std::getenv("BASALT_DUMP_ROUTE_FILE");
            if (p && p[0] != '\0') f = std::fopen(p, "wb");
            if (!f) basalt::log::warn("basalt mistral5", "BASALT_DUMP_ROUTE_FILE could not be opened: %s", p ? p : "");
        }
        ~Dumper() {
            if (f) std::fclose(f);
            if (d_norms) cudaFree(d_norms);
        }
    };
    static Dumper d;
    std::lock_guard<std::mutex> lk(d.mu);
    if (!d.f) return;
    const size_t n_lat = (size_t) rows * (size_t) width;
    const size_t n_pairs = (size_t) rows * (size_t) k;
    d.h_lat.resize(n_lat);
    d.h_ids.resize(n_pairs);
    d.h_rw.resize(n_pairs);
    const bool has_ynorm = ex_rows != nullptr;
    if (has_ynorm) {
        if (n_pairs > d.cap_pairs) {
            if (d.d_norms) cudaFree(d.d_norms);
            d.d_norms = nullptr;
            if (cudaMalloc(&d.d_norms, n_pairs * sizeof(float)) != cudaSuccess) {
                cudaGetLastError();
                basalt::log::warn("basalt mistral5", "route dump: d_norms cudaMalloc failed");
                return;
            }
            d.cap_pairs = n_pairs;
        }
        d.h_ynorm.resize(n_pairs);
        row_l2_norms(ex_rows, (int) n_pairs, width, d.d_norms, stream);
        cudaMemcpyAsync(d.h_ynorm.data(), d.d_norms, n_pairs * sizeof(float), cudaMemcpyDeviceToHost, stream);
    }
    cudaMemcpyAsync(d.h_lat.data(), lat, n_lat * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(d.h_ids.data(), ids, n_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(d.h_rw.data(), rw, n_pairs * sizeof(float), cudaMemcpyDeviceToHost, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        cudaGetLastError();
        basalt::log::warn("basalt mistral5", "route dump: sync failed at layer %d", layer);
        return;
    }
    struct {
        uint32_t magic;
        int32_t layer, rows, width, k, has_ynorm;
    } hdr{0x3144354du, layer, rows, width, k, has_ynorm ? 1 : 0};
    std::fwrite(&hdr, sizeof(hdr), 1, d.f);
    std::fwrite(d.h_lat.data(), sizeof(float), n_lat, d.f);
    std::fwrite(d.h_ids.data(), sizeof(int32_t), n_pairs, d.f);
    std::fwrite(d.h_rw.data(), sizeof(float), n_pairs, d.f);
    if (has_ynorm) std::fwrite(d.h_ynorm.data(), sizeof(float), n_pairs, d.f);
    std::fflush(d.f);
}

}  // namespace basalt::models::mistral5
