// sq_simd.h
// SQ8 (per-vector asymmetric uint8 quantization) + SDOT-based search
// + float rerank stage. DEEP100K, distance = 1 - inner product.
#pragma once

// ★ 鲲鹏 920 支持 asimddp 但 GCC 默认未启用，这里显式开启
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+dotprod")

#include <queue>
#include <vector>
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <arm_neon.h>
#include "flat_simd.h"

struct SQIndex {
    size_t base_number = 0;
    size_t vecdim = 0;
    std::vector<uint8_t> codes;
    std::vector<float>   scale;
    std::vector<float>   min_val;
    std::vector<uint32_t> code_sum;
    const float* base_orig = nullptr;
};

inline void sq_build(const float* base, size_t n, size_t d, SQIndex& idx) {
    idx.base_number = n;
    idx.vecdim      = d;
    idx.codes.resize(n * d);
    idx.scale.resize(n);
    idx.min_val.resize(n);
    idx.code_sum.resize(n);
    idx.base_orig = base;

    for (size_t i = 0; i < n; ++i) {
        const float* v = base + i * d;
        float vmin = v[0], vmax = v[0];
        for (size_t j = 1; j < d; ++j) {
            if (v[j] < vmin) vmin = v[j];
            if (v[j] > vmax) vmax = v[j];
        }
        float range     = vmax - vmin;
        float scale     = (range > 1e-8f) ? (range / 255.0f) : 1.0f;
        float inv_scale = 1.0f / scale;

        idx.scale[i]   = scale;
        idx.min_val[i] = vmin;

        uint32_t sum = 0;
        for (size_t j = 0; j < d; ++j) {
            int q = (int)std::lround((v[j] - vmin) * inv_scale);
            if (q < 0) q = 0; else if (q > 255) q = 255;
            idx.codes[i * d + j] = (uint8_t)q;
            sum += (uint32_t)q;
        }
        idx.code_sum[i] = sum;
    }
}

static inline void quantize_query(const float* q, size_t d,
                                  uint8_t* qcode,
                                  float& scale_q, float& min_q,
                                  uint32_t& sum_qcode) {
    float qmin = q[0], qmax = q[0];
    for (size_t j = 1; j < d; ++j) {
        if (q[j] < qmin) qmin = q[j];
        if (q[j] > qmax) qmax = q[j];
    }
    float range     = qmax - qmin;
    float scale     = (range > 1e-8f) ? (range / 255.0f) : 1.0f;
    float inv_scale = 1.0f / scale;

    scale_q = scale;
    min_q   = qmin;

    uint32_t sum = 0;
    for (size_t j = 0; j < d; ++j) {
        int qq = (int)std::lround((q[j] - qmin) * inv_scale);
        if (qq < 0) qq = 0; else if (qq > 255) qq = 255;
        qcode[j] = (uint8_t)qq;
        sum += (uint32_t)qq;
    }
    sum_qcode = sum;
}

static inline uint32_t udot_u8_d96(const uint8_t* __restrict a,
                                   const uint8_t* __restrict b) {
    uint32x4_t acc0 = vdupq_n_u32(0);
    uint32x4_t acc1 = vdupq_n_u32(0);

    uint8x16_t va, vb;
    va = vld1q_u8(a +  0); vb = vld1q_u8(b +  0); acc0 = vdotq_u32(acc0, va, vb);
    va = vld1q_u8(a + 16); vb = vld1q_u8(b + 16); acc1 = vdotq_u32(acc1, va, vb);
    va = vld1q_u8(a + 32); vb = vld1q_u8(b + 32); acc0 = vdotq_u32(acc0, va, vb);
    va = vld1q_u8(a + 48); vb = vld1q_u8(b + 48); acc1 = vdotq_u32(acc1, va, vb);
    va = vld1q_u8(a + 64); vb = vld1q_u8(b + 64); acc0 = vdotq_u32(acc0, va, vb);
    va = vld1q_u8(a + 80); vb = vld1q_u8(b + 80); acc1 = vdotq_u32(acc1, va, vb);

    return vaddvq_u32(vaddq_u32(acc0, acc1));
}

static inline uint32_t udot_u8(const uint8_t* a, const uint8_t* b, size_t d) {
    uint32x4_t acc = vdupq_n_u32(0);
    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        uint8x16_t va = vld1q_u8(a + i);
        uint8x16_t vb = vld1q_u8(b + i);
        acc = vdotq_u32(acc, va, vb);
    }
    uint32_t s = vaddvq_u32(acc);
    for (; i < d; ++i) s += (uint32_t)a[i] * (uint32_t)b[i];
    return s;
}

inline std::priority_queue<std::pair<float, uint32_t>>
sq_search(const SQIndex& idx, const float* query, size_t k, size_t rerank_k)
{
    const size_t n = idx.base_number;
    const size_t d = idx.vecdim;

    std::vector<uint8_t> qcode(d);
    float scale_q, min_q;
    uint32_t sum_qcode;
    quantize_query(query, d, qcode.data(), scale_q, min_q, sum_qcode);

    const float Eq = scale_q * (float)sum_qcode + (float)d * min_q;

    std::priority_queue<std::pair<float, uint32_t>> coarse;

    if (d == 96) {
        const uint8_t* codes_ptr = idx.codes.data();
        const float*    s_ptr    = idx.scale.data();
        const float*    m_ptr    = idx.min_val.data();
        const uint32_t* cs_ptr   = idx.code_sum.data();
        const uint8_t*  qc       = qcode.data();

        for (uint32_t i = 0; i < n; ++i) {
            uint32_t dot   = udot_u8_d96(codes_ptr + (size_t)i * 96, qc);
            float    s_x   = s_ptr[i];
            float    m_x   = m_ptr[i];
            uint32_t sumxi = cs_ptr[i];
            float    ip    = s_x * (scale_q * (float)dot + min_q * (float)sumxi)
                           + m_x * Eq;
            float    dis   = 1.0f - ip;

            if (coarse.size() < rerank_k) {
                coarse.push({dis, i});
            } else if (dis < coarse.top().first) {
                coarse.push({dis, i});
                coarse.pop();
            }
        }
    } else {
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t dot   = udot_u8(idx.codes.data() + (size_t)i * d, qcode.data(), d);
            float    s_x   = idx.scale[i];
            float    m_x   = idx.min_val[i];
            uint32_t sumxi = idx.code_sum[i];
            float    ip    = s_x * (scale_q * (float)dot + min_q * (float)sumxi)
                           + m_x * Eq;
            float    dis   = 1.0f - ip;
            if (coarse.size() < rerank_k) coarse.push({dis, i});
            else if (dis < coarse.top().first) { coarse.push({dis, i}); coarse.pop(); }
        }
    }

    std::priority_queue<std::pair<float, uint32_t>> result;
    while (!coarse.empty()) {
        uint32_t id = coarse.top().second;
        coarse.pop();

        float ip = (d == 96)
                 ? inner_product_neon_d96(idx.base_orig + (size_t)id * 96, query)
                 : inner_product_neon   (idx.base_orig + (size_t)id * d,  query, d);
        float dis = 1.0f - ip;

        if (result.size() < k) {
            result.push({dis, id});
        } else if (dis < result.top().first) {
            result.push({dis, id});
            result.pop();
        }
    }
    return result;
}

#pragma GCC pop_options