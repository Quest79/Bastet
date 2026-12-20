// src/kernels/cpu/kq_avx512.cpp - kq_avx2_rows.inc built with AVX-512F/BW/VL/VNNI
// (true 512-bit ZMM vpdpbusd for Q2_K, plus EVEX 256-bit vpdpwssd/vpdpbusd for Q3_K..Q6_K/Q5/Q8).
// Enables VNNI K-quant execution on Zen 4 and other AVX-512 VNNI CPUs that lack VEX AVX-VNNI.
// Only called behind cpu_avx512_ok().
#include "basalt/kernels/cpu/kq_avx2.hpp"

#include "basalt/ggml/ggml.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <cmath>
#include <cstring>
#include <vector>

#define BASALT_KQ_AVX2_VNNI 1
#define BASALT_KQ_AVX512_VNNI 1
#define BASALT_KQ_EXPORT(name) name##_avx512
#include "kq_avx2_rows.inc"
