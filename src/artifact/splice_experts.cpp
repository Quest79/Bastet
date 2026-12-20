// src/artifact/splice_experts.cpp - Fast multi-threaded re-quantizer for mistral5 [up | down] expert blobs.
// Reads an MXFP4 experts section from a .basalt file, keeps hot experts byte-exact (MXFP4 = 39), and re-quantizes
// cold experts row-by-row to Q2_0 (42), Q2_K (10), or Q3_K (11) using ggml_quants.
#include "basalt/ggml/ggml.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kTypeMxfp4 = GGML_TYPE_MXFP4;

struct Job {
    int layer = 0;
    int expert = 0;
    int target_type = kTypeMxfp4;
    uint64_t src_off = 0;   // byte offset relative to experts section
    uint64_t dst_off = 0;   // byte offset in output experts.bin
    uint64_t dst_bytes = 0;
};

bool convert_blob(const uint8_t* src, uint8_t* dst, int target_type, int64_t n_latent, int64_t n_ff,
                  uint64_t mxfp4_bytes, uint64_t dst_bytes) {
    if (target_type == kTypeMxfp4) {
        std::memcpy(dst, src, (size_t) mxfp4_bytes);
        return true;
    }
    const ggml_type_traits* src_tr = ggml_get_type_traits((ggml_type) kTypeMxfp4);
    const ggml_type_traits* dst_tr = ggml_get_type_traits((ggml_type) target_type);
    if (!src_tr || !src_tr->to_float || !dst_tr || !dst_tr->from_float_ref) return false;

    const size_t src_up_row = ggml_row_size((ggml_type) kTypeMxfp4, n_latent);
    const size_t src_dn_row = ggml_row_size((ggml_type) kTypeMxfp4, n_ff);
    const size_t dst_up_row = ggml_row_size((ggml_type) target_type, n_latent);
    const size_t dst_dn_row = ggml_row_size((ggml_type) target_type, n_ff);

    const uint64_t expected_dst = (uint64_t) n_ff * dst_up_row + (uint64_t) n_latent * dst_dn_row;
    if (expected_dst != dst_bytes) return false;

    std::vector<float> tmp((size_t) (n_ff > n_latent ? n_ff : n_latent));

    // Up matrix: [n_ff, n_latent]
    const uint8_t* s = src;
    uint8_t* d = dst;
    for (int64_t r = 0; r < n_ff; ++r) {
        src_tr->to_float(s, tmp.data(), n_latent);
        dst_tr->from_float_ref(tmp.data(), d, n_latent);
        s += src_up_row;
        d += dst_up_row;
    }
    // Down matrix: [n_latent, n_ff]
    for (int64_t r = 0; r < n_latent; ++r) {
        src_tr->to_float(s, tmp.data(), n_ff);
        dst_tr->from_float_ref(tmp.data(), d, n_ff);
        s += src_dn_row;
        d += dst_dn_row;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string in_path, plan_path, out_path;
    uint64_t experts_off = 0;
    int64_t n_latent = 768, n_ff = 4096;
    int threads = 8;

    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        const std::string v = argv[i + 1];
        if (k == "--in") in_path = v;
        else if (k == "--plan") plan_path = v;
        else if (k == "--out") out_path = v;
        else if (k == "--experts-offset") experts_off = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "--latent") n_latent = std::strtoll(v.c_str(), nullptr, 10);
        else if (k == "--ff") n_ff = std::strtoll(v.c_str(), nullptr, 10);
        else if (k == "--threads") threads = std::atoi(v.c_str());
    }
    if (in_path.empty() || plan_path.empty() || out_path.empty()) {
        std::fprintf(stderr,
                     "usage: basalt-splice --in PACK --experts-offset OFF --plan PLAN.txt --out EXPERTS.bin "
                     "[--latent 768] [--ff 4096] [--threads 8]\n");
        return 2;
    }
    if (threads < 1) threads = 1;

    const uint64_t mxfp4_bytes =
        (uint64_t) n_ff * ggml_row_size((ggml_type) kTypeMxfp4, n_latent) +
        (uint64_t) n_latent * ggml_row_size((ggml_type) kTypeMxfp4, n_ff);

    std::vector<Job> jobs;
    uint64_t total_out = 0;
    {
        std::ifstream pf(plan_path);
        if (!pf) {
            std::fprintf(stderr, "basalt-splice: cannot open plan %s\n", plan_path.c_str());
            return 1;
        }
        int l = 0, e = 0, t = 0;
        uint64_t soff = 0, dbytes = 0;
        while (pf >> l >> e >> t >> soff >> dbytes) {
            if (t < 0 || dbytes == 0) continue;   // pruned expert: 0 bytes read, converted, or written
            Job j;
            j.layer = l;
            j.expert = e;
            j.target_type = t;
            j.src_off = soff;
            j.dst_off = total_out;
            j.dst_bytes = dbytes;
            total_out += dbytes;
            jobs.push_back(j);
        }
    }
    if (jobs.empty()) {
        std::fprintf(stderr, "basalt-splice: plan is empty\n");
        return 1;
    }

    // Process in batches of 64 experts so peak RAM stays ~300 MiB while keeping sequential output writes fast.
    constexpr size_t kBatch = 64;
    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "basalt-splice: cannot open output %s\n", out_path.c_str());
        return 1;
    }

    std::vector<std::vector<uint8_t>> src_bufs(kBatch, std::vector<uint8_t>((size_t) mxfp4_bytes));
    std::vector<std::vector<uint8_t>> dst_bufs(kBatch);
    std::atomic<bool> failed{false};

    std::ifstream in(in_path, std::ios::binary);
    if (!in) {
        std::fprintf(stderr, "basalt-splice: cannot open input %s\n", in_path.c_str());
        return 1;
    }

    const size_t total = jobs.size();
    for (size_t b0 = 0; b0 < total; b0 += kBatch) {
        const size_t bn = std::min(kBatch, total - b0);
        // Sequential read of batch from input pack
        for (size_t i = 0; i < bn; ++i) {
            const Job& j = jobs[b0 + i];
            in.seekg((std::streamoff) (experts_off + j.src_off), std::ios::beg);
            in.read((char*) src_bufs[i].data(), (std::streamsize) mxfp4_bytes);
            if (!in) {
                std::fprintf(stderr, "basalt-splice: read failed at layer %d expert %d\n", j.layer, j.expert);
                return 1;
            }
            dst_bufs[i].resize((size_t) j.dst_bytes);
        }

        // Parallel convert across worker threads
        std::atomic<size_t> next{0};
        std::vector<std::thread> pool;
        const int nt = (int) std::min<size_t>((size_t) threads, bn);
        pool.reserve((size_t) nt);
        for (int ti = 0; ti < nt; ++ti) {
            pool.emplace_back([&]() {
                for (;;) {
                    const size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= bn || failed.load(std::memory_order_relaxed)) return;
                    const Job& j = jobs[b0 + idx];
                    if (!convert_blob(src_bufs[idx].data(), dst_bufs[idx].data(), j.target_type, n_latent, n_ff,
                                      mxfp4_bytes, j.dst_bytes)) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
        if (failed.load()) {
            std::fprintf(stderr, "basalt-splice: quantize failed in batch %zu\n", b0);
            return 1;
        }

        // Sequential write of batch to output experts.bin
        for (size_t i = 0; i < bn; ++i) {
            out.write((const char*) dst_bufs[i].data(), (std::streamsize) dst_bufs[i].size());
            if (!out) {
                std::fprintf(stderr, "basalt-splice: write failed at batch %zu\n", b0);
                return 1;
            }
        }
        if ((b0 + bn) % 1024 == 0 || b0 + bn == total) {
            std::fprintf(stderr, "basalt-splice: %zu / %zu experts (%.1f%%)\n", b0 + bn, total,
                         100.0 * (double) (b0 + bn) / (double) total);
        }
    }

    out.flush();
    std::fprintf(stderr, "basalt-splice: done, wrote %.2f GiB\n", (double) total_out / (double) (1024.0 * 1024.0 * 1024.0));
    return 0;
}
