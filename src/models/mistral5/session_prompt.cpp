// src/models/mistral5/session_prompt.cpp - a Mistral 5 session's prompt: its chunks, a picture's encoding and its rows.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/kernels/router.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>

namespace basalt::models::mistral5 {

namespace {
constexpr int kStopEvery = 4;   // blocks between looks for a stop inside a pass
}

// Up to `rows` rows at pos0 through the prompt path (tokens, or picture rows `embeds` on the host), as many as a pass of
// its buffers holds, `rows` set to those: the DeltaProduct states kept as they go, the MTP block's caches of the rows whose
// next token is known, the conversation at pos0 + rows.
bool Session::prefill_step(const int32_t* tokens, const float* embeds, int& rows, int64_t pos0, bool& windows, std::string& err) {
    const int E = g_.n_embd;
    const bool tail = rows <= chunk_from();
    if (!windows && !tail && !prompt_->begin(stream_, rows, windows, err)) return false;
    if (windows || tail) {
        rows = std::min(kRows, rows);
        if (embeds && cudaMemcpyAsync(w_.hn, embeds, (size_t) rows * E * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "cannot copy the picture's rows";
            return false;
        }
        return forward(tokens, rows, pos0, 0, embeds ? w_.hn : nullptr, err);
    }
    if (prompt_->hybrid_active()) {
        const int R = prompt_->hybrid_micro_rows();
        int T = std::min(rows, prompt_->hybrid_chunk_rows());
        if (T > R && (T % R) > 0 && (T % R) <= kRows) T -= (T % R);
        rows = T;
        return hybrid_prefill(tokens, embeds, T, pos0, err);
    }
    // a pass of S chunks of R rows, run block by block so that each layer's staged experts serve every chunk of it; a
    // chunk's rows, states and caches go as they would one chunk after the other
    const int R = prompt_->chunk_rows();
    int S = std::max(1, std::min(prompt_->pass_cap(), (rows + R - 1) / R));
    if (S > 1 && rows - (S - 1) * R <= kRows) --S;   // a window-sized tail uses the window kernels
    rows = std::min(rows, S * R);
    Work& w = prompt_->work();
    const auto n_of = [&](int s) { return std::min(R, rows - s * R); };
    const auto at = [&](int s) { return pos0 + (int64_t) s * R; };
    try {
        for (int s = 0; s < S; ++s) {
            prompt_->use(s);
            prompt_->stage(tokens ? tokens + (size_t) s * R : nullptr, n_of(s), at(s), stream_);
            if (embeds) {
                cudaMemcpyAsync(w.hn, embeds + (size_t) s * R * E, (size_t) n_of(s) * E * 4, cudaMemcpyHostToDevice, stream_);
                replicate_streams(w.hn, n_of(s), E, w.streams, stream_);
            } else {
                m_.embed_chunk_streams(tokens ? tokens + (size_t) s * R : nullptr, n_of(s), w.streams, stream_);
            }
        }
        prompt_->start(stream_);
        if (S == 1) body(w, rows, 0, keys_of(pos0 + rows - 1), false);
        bool stopped = false;
        for (int bi = 0; S > 1 && bi < (int) m_.blocks().size(); ++bi) {
            // The host runs well ahead of the card, so a stop is looked for every few blocks after the card has caught up
            // (it is idle for the time the next launches take). A stopped pass leaves the session stale, as a stop between
            // passes does: nothing continues from it.
            if (stop_ && *stop_ && bi > 0 && bi % kStopEvery == 0) {
                cudaStreamSynchronize(stream_);
                if ((*stop_)()) {
                    stopped = true;
                    break;
                }
            }
            for (int s = 0; s < S; ++s) {
                prompt_->use(s);
                prompt_->hold(s + 1 < S);
                body(w, n_of(s), 0, keys_of(at(s) + n_of(s) - 1), false, bi);
            }
        }
        prompt_->hold(false);
        if (stopped) {
            cudaStreamSynchronize(stream_);
            prompt_->use(0);
            rows = 0;
            return true;
        }
        for (int s = 0; s < S; ++s) {
            prompt_->use(s);
            const int n = n_of(s);
            const int64_t p0 = at(s);
            const int32_t* tk = tokens ? tokens + (size_t) s * R : nullptr;
            if (S > 1) {
                const StreamRead read{m_.readout(), m_.output_norm(), w.hn, nullptr};
                stream_step(w.streams, nullptr, nullptr, nullptr, nullptr, g_.max_forget, &read, 1, g_.rms_eps, n, E, stream_);
            }
            if (!m_.mtp()) continue;
            std::vector<int32_t> next((size_t) n);
            for (int i = 0; i < n; ++i) next[(size_t) i] = tk ? tk[i] : g_.img_token;
            if (p0 > 0 && mtp_next_ == p0 - 1) {   // the row before: its state is h_last_
                cudaMemcpyAsync(ds_.w.hn, h_last_, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                if (!mtp_history(w_, p0 - 1, 1, next.data(), ds_.w.hn, err)) return false;
            }
            if (n > 1 && !mtp_history(w, p0, n - 1, next.data() + 1, w.hn, err)) return false;
            cudaMemcpyAsync(h_last_, w.hn + (size_t) (n - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
            mtp_next_ = p0 + n - 1;
        }
        prompt_->use(0);
    } catch (const std::exception& e) {
        prompt_->hold(false);
        err = e.what();
        return false;
    }
    win_pos_ = pos0 + rows;
    win_rows_ = 0;
    return check(err);
}

// Hybrid GPU prefill over T rows (IQ4_NL/IQ4_XS dense + mixed MXFP4/Q3_K/Q2_K experts): runs non-MoE blocks in micro-chunks
// of R rows, and splits each MoE block into Phase A (route all T rows), Phase B (one double-buffered sweep of the layer's
// experts across all T rows), and Phase C (mixer + shared expert + combine routed experts).
bool Session::hybrid_prefill(const int32_t* tokens, const float* embeds, int& T, int64_t pos0, std::string& err) {
    namespace bk = basalt::kernels;
    const int E = g_.n_embd, LT = g_.n_latent, K = g_.n_used;
    const int R = prompt_->hybrid_micro_rows();
    Work& w = prompt_->work();
    using clk = std::chrono::steady_clock;
    auto& prof = prompt_->hybrid_prof();
    prof = PromptPath::HybridProf{};
    prof.on = std::getenv("BASALT_HYBRID_PROF") != nullptr;
    const auto t_pass0 = prof.on ? clk::now() : clk::time_point{};
    const auto load_s = [&](int r0, int n) -> float* {
        prompt_->hybrid_load_streams(r0, n, w.streams, stream_);
        return w.streams;
    };
    const auto store_s = [&](int r0, int n, const float* src) {
        prompt_->hybrid_store_streams(r0, n, src, stream_);
    };
    const auto run_gdp_rows = [&](const BlockWeights& b, bool record_c_gdp) {
        const int64_t P = b.gdp.in.rows;
        const int gdp_mb = prompt_->hybrid_can_batch_mx(b.gdp.in, T, 512) ? 512 : 0;
        if (gdp_mb > 0) {
            float* x_buf = prompt_->hybrid_lat();
            float* proj_buf = x_buf + (size_t) gdp_mb * E;
            for (int b0 = 0; b0 < T; b0 += gdp_mb) {
                const int bn = std::min(gdp_mb, T - b0);
                const auto tc0 = (prof.on && record_c_gdp) ? clk::now() : clk::time_point{};
                const auto tg0 = prof.on ? clk::now() : clk::time_point{};
                for (int r0 = 0; r0 < bn; r0 += R) {
                    const int n = std::min(R, bn - r0);
                    float* sr = load_s(b0 + r0, n);
                    const StreamRead rda{b.attn.read, b.attn_norm, x_buf + (size_t) r0 * E, nullptr};
                    stream_step(sr, nullptr, nullptr, nullptr, nullptr, g_.max_forget, &rda, 1, g_.rms_eps, n, E, stream_);
                }
                prompt_->hybrid_mx_batched(b.gdp.in, x_buf, bn, proj_buf, stream_);
                if (prof.on) {
                    cudaStreamSynchronize(stream_);
                    prof.c_gdp_gemm_ms += std::chrono::duration<double, std::milli>(clk::now() - tg0).count();
                }
                for (int r0 = 0; r0 < bn; r0 += R) {
                    const int n = std::min(R, bn - r0);
                    gdp(w, b, n, false, false, x_buf + (size_t) r0 * E, proj_buf + (size_t) r0 * P);
                    float* sr = load_s(b0 + r0, n);
                    stream_step(sr, w.upd, nullptr, b.attn.write, b.attn.retain, g_.max_forget, nullptr, 0, g_.rms_eps,
                                n, E, stream_);
                    store_s(b0 + r0, n, sr);
                }
                if (prof.on && record_c_gdp) {
                    cudaStreamSynchronize(stream_);
                    const double ms = std::chrono::duration<double, std::milli>(clk::now() - tc0).count();
                    prof.c_mixer_ms += ms;
                    prof.c_gdp_ms += ms;
                }
            }
            return;
        }
        for (int r0 = 0; r0 < T; r0 += R) {
            const int n = std::min(R, T - r0);
            const auto tc0 = (prof.on && record_c_gdp) ? clk::now() : clk::time_point{};
            float* sr = load_s(r0, n);
            const StreamRead rda{b.attn.read, b.attn_norm, w.xa, nullptr};
            stream_step(sr, nullptr, nullptr, nullptr, nullptr, g_.max_forget, &rda, 1, g_.rms_eps, n, E, stream_);
            gdp(w, b, n, false, false);
            stream_step(sr, w.upd, nullptr, b.attn.write, b.attn.retain, g_.max_forget, nullptr, 0, g_.rms_eps, n, E,
                        stream_);
            store_s(r0, n, sr);
            if (prof.on && record_c_gdp) {
                cudaStreamSynchronize(stream_);
                const double ms = std::chrono::duration<double, std::milli>(clk::now() - tc0).count();
                prof.c_mixer_ms += ms;
                prof.c_gdp_ms += ms;
            }
        }
    };
    try {
        for (int r0 = 0; r0 < T; r0 += R) {
            const int n = std::min(R, T - r0);
            if (embeds) {
                cudaMemcpyAsync(w.hn, embeds + (size_t) r0 * E, (size_t) n * E * 4, cudaMemcpyHostToDevice, stream_);
                replicate_streams(w.hn, n, E, w.streams, stream_);
            } else {
                m_.embed_chunk_streams(tokens ? tokens + r0 : nullptr, n, w.streams, stream_);
            }
            store_s(r0, n, w.streams);
        }
        const auto& blocks = m_.blocks();
        bool stopped = false;
        for (size_t bi = 0; bi < blocks.size(); ++bi) {
            if (stop_ && *stop_ && bi > 0 && bi % kStopEvery == 0) {
                cudaStreamSynchronize(stream_);
                if ((*stop_)()) {
                    stopped = true;
                    break;
                }
            }
            const BlockWeights& b = blocks[bi];
            if (b.b.kind == Kind::Mlp) {
                const auto tn0 = prof.on ? clk::now() : clk::time_point{};
                prompt_->hybrid_cache_begin();
                prompt_->hybrid_cache_mx(b.up, stream_);
                prompt_->hybrid_cache_mx(b.down, stream_);
                const int mb = prompt_->hybrid_batch_mlp_cap(b.up, b.down, T);
                if (mb > 0) {
                    float* x_buf = prompt_->hybrid_lat();
                    float* y_buf = x_buf + (size_t) mb * E;
                    for (int b0 = 0; b0 < T; b0 += mb) {
                        const int bn = std::min(mb, T - b0);
                        for (int r0 = 0; r0 < bn; r0 += R) {
                            const int n = std::min(R, bn - r0);
                            float* sr = load_s(b0 + r0, n);
                            const StreamRead rd{b.ffn.read, b.ffn_norm, x_buf + (size_t) r0 * E, nullptr};
                            stream_step(sr, nullptr, nullptr, nullptr, nullptr, g_.max_forget, &rd, 1, g_.rms_eps, n, E,
                                        stream_);
                        }
                        prompt_->hybrid_mlp_batched(b.up, b.down, x_buf, bn, y_buf, stream_);
                        for (int r0 = 0; r0 < bn; r0 += R) {
                            const int n = std::min(R, bn - r0);
                            float* sr = load_s(b0 + r0, n);
                            stream_step(sr, y_buf + (size_t) r0 * E, nullptr, b.ffn.write, b.ffn.retain, g_.max_forget,
                                        nullptr, 0, g_.rms_eps, n, E, stream_);
                            store_s(b0 + r0, n, sr);
                        }
                    }
                } else {
                    for (int r0 = 0; r0 < T; r0 += R) {
                        const int n = std::min(R, T - r0);
                        float* sr = load_s(r0, n);
                        const StreamRead rd{b.ffn.read, b.ffn_norm, w.xf, nullptr};
                        stream_step(sr, nullptr, nullptr, nullptr, nullptr, g_.max_forget, &rd, 1, g_.rms_eps, n, E,
                                    stream_);
                        prompt_->mlp(b.up, b.down, w.xf, n, w.upd, stream_);
                        stream_step(sr, w.upd, nullptr, b.ffn.write, b.ffn.retain, g_.max_forget, nullptr, 0, g_.rms_eps,
                                    n, E, stream_);
                        store_s(r0, n, sr);
                    }
                }
                if (prof.on) {
                    cudaStreamSynchronize(stream_);
                    prof.non_moe_ms += std::chrono::duration<double, std::milli>(clk::now() - tn0).count();
                }
                continue;
            }
            if (b.moe.layer < 0) {
                const auto tn0 = prof.on ? clk::now() : clk::time_point{};
                prompt_->hybrid_cache_begin();
                if (b.b.kind == Kind::Gdp) {
                    if (prompt_->hybrid_cache_mx(b.gdp.in, stream_))
                        prompt_->hybrid_cache_mx(b.gdp.out, stream_);
                    run_gdp_rows(b, false);
                } else {
                    prompt_->hybrid_cache_mx(b.sdsa.qkv, stream_);
                    prompt_->hybrid_cache_mx(b.sdsa.out, stream_);
                    prompt_->hybrid_cache_mx(b.sdsa.idx_q, stream_);
                    for (int r0 = 0; r0 < T; r0 += R) {
                        const int n = std::min(R, T - r0);
                        float* sr = load_s(r0, n);
                        const StreamRead rd{b.attn.read, b.attn_norm, w.xa, nullptr};
                        stream_step(sr, nullptr, nullptr, nullptr, nullptr, g_.max_forget, &rd, 1, g_.rms_eps, n, E,
                                    stream_);
                        prompt_->stage(nullptr, n, pos0 + r0, stream_);
                        sdsa(w, b.sdsa, caches_[(size_t) b.state], w.xa, n, w.io + w.R, keys_of(pos0 + r0 + n - 1), w.upd,
                             false, b.state);
                        stream_step(sr, w.upd, nullptr, b.attn.write, b.attn.retain, g_.max_forget, nullptr, 0, g_.rms_eps,
                                    n, E, stream_);
                        store_s(r0, n, sr);
                    }
                }
                if (prof.on) {
                    cudaStreamSynchronize(stream_);
                    prof.non_moe_ms += std::chrono::duration<double, std::milli>(clk::now() - tn0).count();
                }
                continue;
            }
            // Phase A: route and project all T tokens into latent space.
            const auto ta0 = prof.on ? clk::now() : clk::time_point{};
            bk::RouterArgs ra;
            ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = K, ra.weight_scale = g_.routed_scale;
            ra.gate = bk::RouterGate::Sigmoid;
            ra.alive = m_.alive_tab(b.moe.layer);
            for (int r0 = 0; r0 < T; r0 += R) {
                const int n = std::min(R, T - r0);
                float* sr = load_s(r0, n);
                const StreamRead rd{b.moe.read, b.moe.norm, w.xr, nullptr};
                stream_step(sr, nullptr, nullptr, nullptr, nullptr, g_.max_forget, &rd, 1, g_.rms_eps, n, E, stream_);
                prompt_->route(w.xr, n, b.moe.router.w, b.moe.bias, ra, b.moe.lat_down.w, w.rlog,
                               prompt_->hybrid_ids() + (size_t) r0 * K, prompt_->hybrid_rw() + (size_t) r0 * K,
                               prompt_->hybrid_lat() + (size_t) r0 * LT, stream_);
            }
            if (prof.on) {
                cudaStreamSynchronize(stream_);
                prof.phase_a_ms += std::chrono::duration<double, std::milli>(clk::now() - ta0).count();
            }
            // Phase B: one double-buffered sweep of layer b.moe.layer's experts over all T tokens.
            prompt_->hybrid_experts(b.moe.layer, prompt_->hybrid_lat(), prompt_->hybrid_ids(), prompt_->hybrid_rw(), T,
                                    prompt_->hybrid_sum_lat(), stream_);
            // Phase C1: mixer (weights cached once in hy_q2mx_buf_ instead of re-dequantized per micro-batch).
            prompt_->hybrid_cache_begin();
            if (b.b.kind == Kind::Gdp) {
                if (prompt_->hybrid_cache_mx(b.gdp.in, stream_))
                    prompt_->hybrid_cache_mx(b.gdp.out, stream_);
                run_gdp_rows(b, true);
            } else {
                prompt_->hybrid_cache_mx(b.sdsa.qkv, stream_);
                prompt_->hybrid_cache_mx(b.sdsa.out, stream_);
                prompt_->hybrid_cache_mx(b.sdsa.idx_q, stream_);
                for (int r0 = 0; r0 < T; r0 += R) {
                    const int n = std::min(R, T - r0);
                    const auto tc0 = prof.on ? clk::now() : clk::time_point{};
                    float* sr = load_s(r0, n);
                    const StreamRead rda{b.attn.read, b.attn_norm, w.xa, nullptr};
                    stream_step(sr, nullptr, nullptr, nullptr, nullptr, g_.max_forget, &rda, 1, g_.rms_eps, n, E, stream_);
                    prompt_->stage(nullptr, n, pos0 + r0, stream_);
                    sdsa(w, b.sdsa, caches_[(size_t) b.state], w.xa, n, w.io + w.R, keys_of(pos0 + r0 + n - 1), w.upd,
                         false, b.state);
                    stream_step(sr, w.upd, nullptr, b.attn.write, b.attn.retain, g_.max_forget, nullptr, 0, g_.rms_eps, n, E,
                                stream_);
                    store_s(r0, n, sr);
                    if (prof.on) {
                        cudaStreamSynchronize(stream_);
                        const double ms = std::chrono::duration<double, std::milli>(clk::now() - tc0).count();
                        prof.c_mixer_ms += ms;
                        prof.c_sdsa_ms += ms;
                    }
                }
            }
            // Phase C2: shared expert (cached once & batched across mb rows using idle hy_lat_ / sb_xq_h_) + lat_up.
            prompt_->hybrid_cache_begin();
            prompt_->hybrid_cache_mx(b.moe.sh_up, stream_);
            prompt_->hybrid_cache_mx(b.moe.sh_down, stream_);
            const int sh_mb = prompt_->hybrid_batch_mlp_cap(b.moe.sh_up, b.moe.sh_down, T);
            if (sh_mb > 0) {
                float* x_buf = prompt_->hybrid_lat();
                float* y_buf = x_buf + (size_t) sh_mb * E;
                for (int b0 = 0; b0 < T; b0 += sh_mb) {
                    const int bn = std::min(sh_mb, T - b0);
                    const auto ts0 = prof.on ? clk::now() : clk::time_point{};
                    for (int r0 = 0; r0 < bn; r0 += R) {
                        const int n = std::min(R, bn - r0);
                        float* sr = load_s(b0 + r0, n);
                        const StreamRead rdf{b.ffn.read, b.ffn_norm, x_buf + (size_t) r0 * E, nullptr};
                        stream_step(sr, nullptr, nullptr, nullptr, nullptr, g_.max_forget, &rdf, 1, g_.rms_eps, n, E,
                                    stream_);
                    }
                    prompt_->hybrid_mlp_batched(b.moe.sh_up, b.moe.sh_down, x_buf, bn, y_buf, stream_);
                    if (prof.on) {
                        cudaStreamSynchronize(stream_);
                        prof.c_shared_ms += std::chrono::duration<double, std::milli>(clk::now() - ts0).count();
                    }
                    const auto tl0 = prof.on ? clk::now() : clk::time_point{};
                    const int l_step = (sh_mb >= 1024 && (uint64_t) 1024 * (LT + E) <= (uint64_t) sh_mb * E) ? 1024 : 0;
                    if (l_step > 0 && prompt_->hybrid_sb_xq_h()) {
                        uint16_t* xb_tmp = static_cast<uint16_t*>(prompt_->hybrid_sb_xq_h());
                        for (int l0 = 0; l0 < bn; l0 += l_step) {
                            const int ln = std::min(l_step, bn - l0);
                            float* latn_buf = x_buf;
                            float* routed_buf = x_buf + (size_t) ln * LT;
                            rms_norm_rows(prompt_->hybrid_sum_lat() + (size_t) (b0 + l0) * LT, ln, LT, b.moe.lat_norm,
                                          g_.rms_eps, latn_buf, stream_);
                            prompt_->bf16_tmp(b.moe.lat_up.w, E, LT, latn_buf, ln, routed_buf, E, xb_tmp, stream_);
                            for (int r0 = 0; r0 < ln; r0 += R) {
                                const int n = std::min(R, ln - r0);
                                float* sr = load_s(b0 + l0 + r0, n);
                                stream_step(sr, y_buf + (size_t) (l0 + r0) * E, routed_buf + (size_t) r0 * E,
                                            b.ffn.write, b.ffn.retain, g_.max_forget, nullptr, 0, g_.rms_eps, n, E,
                                            stream_);
                                store_s(b0 + l0 + r0, n, sr);
                            }
                        }
                    } else {
                        for (int r0 = 0; r0 < bn; r0 += R) {
                            const int n = std::min(R, bn - r0);
                            float* sr = load_s(b0 + r0, n);
                            rms_norm_rows(prompt_->hybrid_sum_lat() + (size_t) (b0 + r0) * LT, n, LT, b.moe.lat_norm,
                                          g_.rms_eps, w.latn, stream_);
                            prompt_->bf16(b.moe.lat_up.w, E, LT, w.latn, n, w.routed, E, stream_);
                            stream_step(sr, y_buf + (size_t) r0 * E, w.routed, b.ffn.write, b.ffn.retain, g_.max_forget,
                                        nullptr, 0, g_.rms_eps, n, E, stream_);
                            store_s(b0 + r0, n, sr);
                        }
                    }
                    if (prof.on) {
                        cudaStreamSynchronize(stream_);
                        prof.c_latup_ms += std::chrono::duration<double, std::milli>(clk::now() - tl0).count();
                    }
                }
            } else {
                for (int r0 = 0; r0 < T; r0 += R) {
                    const int n = std::min(R, T - r0);
                    float* sr = load_s(r0, n);
                    const StreamRead rdf{b.ffn.read, b.ffn_norm, w.xf, nullptr};
                    stream_step(sr, nullptr, nullptr, nullptr, nullptr, g_.max_forget, &rdf, 1, g_.rms_eps, n, E,
                                stream_);
                    const auto ts0 = prof.on ? clk::now() : clk::time_point{};
                    shared_expert(w, b.moe, w.xf, n, w.upd, false);
                    if (prof.on) {
                        cudaStreamSynchronize(stream_);
                        prof.c_shared_ms += std::chrono::duration<double, std::milli>(clk::now() - ts0).count();
                    }
                    const auto tl0 = prof.on ? clk::now() : clk::time_point{};
                    rms_norm_rows(prompt_->hybrid_sum_lat() + (size_t) r0 * LT, n, LT, b.moe.lat_norm, g_.rms_eps,
                                  w.latn, stream_);
                    prompt_->bf16(b.moe.lat_up.w, E, LT, w.latn, n, w.routed, E, stream_);
                    stream_step(sr, w.upd, w.routed, b.ffn.write, b.ffn.retain, g_.max_forget, nullptr, 0, g_.rms_eps,
                                n, E, stream_);
                    store_s(r0, n, sr);
                    if (prof.on) {
                        cudaStreamSynchronize(stream_);
                        prof.c_latup_ms += std::chrono::duration<double, std::milli>(clk::now() - tl0).count();
                    }
                }
            }
        }
        if (prof.on) {
            cudaStreamSynchronize(stream_);
            prompt_->hybrid_prof_log(T, std::chrono::duration<double, std::milli>(clk::now() - t_pass0).count());
        }
        if (stopped) {
            cudaStreamSynchronize(stream_);
            T = 0;
            return true;
        }
        if (m_.mtp()) {
            for (int r0 = 0; r0 < T; r0 += R) {
                const int n = std::min(R, T - r0);
                const int64_t p0 = pos0 + r0;
                float* sr = load_s(r0, n);
                const StreamRead read{m_.readout(), m_.output_norm(), w.hn, nullptr};
                stream_step(sr, nullptr, nullptr, nullptr, nullptr, g_.max_forget, &read, 1, g_.rms_eps, n, E, stream_);
                const int32_t* tk = tokens ? tokens + r0 : nullptr;
                std::vector<int32_t> next((size_t) n);
                for (int i = 0; i < n; ++i) next[(size_t) i] = tk ? tk[i] : g_.img_token;
                if (p0 > 0 && mtp_next_ == p0 - 1) {
                    cudaMemcpyAsync(ds_.w.hn, h_last_, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                    if (!mtp_history(w_, p0 - 1, 1, next.data(), ds_.w.hn, err)) return false;
                }
                if (n > 1 && !mtp_history(w, p0, n - 1, next.data() + 1, w.hn, err)) return false;
                cudaMemcpyAsync(h_last_, w.hn + (size_t) (n - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                mtp_next_ = p0 + n - 1;
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    win_pos_ = pos0 + T;
    win_rows_ = 0;
    return check(err);
}

// The prompt path's room back to the tier, before windows decode.
bool Session::prompt_end(std::string& err) { return prompt_->end(stream_, err); }

// The rows from which a read runs as a chunk rather than windows: a chunk copies in every expert the card lacks (about
// a second when most are off it, the time of some 300 rows in windows), so with experts off the card from kCopiedFrom.
int Session::chunk_from() const {
    constexpr int kCopiedFrom = 320;
    return m_.experts()->off_card() ? kCopiedFrom : 2 * kRows;
}

// The bytes the expert copies a lend closed need to open again, before a read that runs as chunks: the server's idle
// conversations leave VRAM for them first (pool_yield_read). Otherwise the conversations a burst of requests left
// beside the card keep its room, and every later prompt reads in windows. 0 while a read holds the copies.
uint64_t Session::prompt_room_wanted(int64_t tokens) {
    if (tokens <= chunk_from() || prompt_->began()) return 0;
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return m_.tier()->closed_wanted(free_b);
}

// A prompt piece: passes of chunks (PromptPath::begin sizes them to the piece and the card's room), a short tail in
// windows of kRows rows (each window's rows kept before the next one).
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    if (model::Result b = ensured(r.pos + r.n_tokens); !b.ok()) return b;
    std::string err;
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    struct StopScope {
        const std::function<bool()>*& p;
        ~StopScope() { p = nullptr; }
    } stop_scope{stop_};
    stop_ = r.stop ? &r.stop : nullptr;
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    m_.draft_ctx(r.tokens, r.n_tokens, -1, stream_);   // the prompt's tokens the draft vocabulary lacks
    int done = 0;
    bool windows = false;
    for (int t0 = 0; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        // the chunks left, spread evenly over the passes they need (7 chunks, 3 a pass: 3, 2, 2), so the last pass is not a lone
        // short tail that waits for a whole sweep of the staging
        const int left = r.n_tokens - t0;
        // Keep a short final read on the same window kernels as a single-chunk pass.
        const int max_c = prompt_->max_chunk();
        const int tail = left % max_c;
        const int bulk = left > tail && tail <= chunk_from() ? left - tail : left;
        const int chunks = (bulk + max_c - 1) / max_c;
        const int passes_left = (chunks + prompt_->pass_limit() - 1) / prompt_->pass_limit();
        int n = std::min(bulk, (chunks + passes_left - 1) / passes_left * max_c);
        if (t0 > 0 && !settle(at, err)) return {model::Status::Error, "mistral5: " + err};
        if (!prefill_step(r.tokens + t0, nullptr, n, at, windows, err)) return {model::Status::Error, "mistral5: " + err};
        if (n == 0) break;   // a stop inside the pass: its rows are not in
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        t0 += n;
        done = t0;
        if (r.progress && (n > kRows || t0 % (64 * kRows) == 0 || t0 == r.n_tokens)) {
            cudaStreamSynchronize(stream_);
            r.progress(t0);
        }
    }
    head_rows_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the prompt failed"};
    if (done == r.n_tokens) stale_ = false;
    return {};
}

// ---- [vision] a picture's block of rows (vision.hpp): its [IMG] rows the encoder's, its breaks and end the tokens' own.
model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                    model::ImageGrid& grid) {
    ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "mistral5: started without --vision"};
    if (std::string e; !prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
    const int E = g_.n_embd;
    std::vector<float> brk((size_t) E), end((size_t) E);
    std::vector<uint16_t> raw((size_t) E);
    for (int t = 0; t < 2; ++t) {
        const int64_t id = t == 0 ? g_.img_break : g_.img_end;
        const uint16_t* h = m_.embedding_row((int32_t) id);
        std::copy(h, h + E, raw.begin());
        float* o = t == 0 ? brk.data() : end.data();
        for (int i = 0; i < E; ++i) {
            const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
            std::memcpy(o + i, &u, 4);
        }
    }
    // the encoder's buffers: what the card has free above the tier's floor, else slots the tier lends for the encode
    // and maps again after it (idea from #3055 by fortun8te)
    std::string err;
    core::ExpertTier* tier = m_.tier();
    const uint64_t room = enc.region_bytes();
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) (void) cudaGetLastError();
    const bool lend = tier && free_b < tier->free_floor() + room;
    if (lend) {
        if (cudaStreamSynchronize(stream_) != cudaSuccess || !m_.experts()->prompt_begin(stream_, err) ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + (err.empty() ? std::string("the session stream failed") : err)};
        tier->settle();
        if (!tier->lend(room))
            return {model::Status::Error, "mistral5: no room on the card for the image encoder (" + std::to_string(room >> 20) +
                                              " MiB)"};
    }
    const bool encoded = enc.encode(data, bytes, brk.data(), end.data(), rows, n_rows, err);
    if (lend) {
        std::string rerr;
        if (!tier->reclaim(rerr, true)) return {model::Status::Error, "mistral5: " + rerr};
        tier->grow();
        if (!m_.experts()->prompt_begin(stream_, rerr) || cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + rerr};
    }
    if (!encoded) return {model::Status::Error, "mistral5: " + err};
    grid = {};
    return {};
}

// The picture's rows read as a prompt's tokens are: chunks, a short block in windows.
model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                          const model::PrefillCallbacks&) {
    if (stale_ && pos > 0) return stale();
    if (n_rows < 1) return {model::Status::Error, "mistral5: a picture of no rows"};
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    if (model::Result b = ensured(pos + n_rows); !b.ok()) return b;
    std::string err;
    stale_ = true;
    if (!settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    const int E = g_.n_embd;
    bool windows = false;
    for (int t0 = 0; t0 < n_rows;) {
        int n = std::min(PromptPath::kMaxChunk, n_rows - t0);
        if (t0 > 0 && !settle(pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        if (!prefill_step(nullptr, rows + (size_t) t0 * E, n, pos + t0, windows, err))
            return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), (size_t) n, g_.img_token);
        t0 += n;
    }
    head_rows_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the picture failed"};
    stale_ = false;
    return {};
}

}  // namespace basalt::models::mistral5
