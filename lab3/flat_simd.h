// flat_simd.h
// Flat (brute-force) ANN 搜索的 NEON SIMD 加速版本
// DEEP100K: vecdim=96, 距离 = 1 - 内积
#pragma once

#include <queue>
#include <cstdint>
#include <cstddef>
#include <arm_neon.h>

// ---------------------------------------------------------------------------
// 内积计算的 NEON 版本（96 维特化 + 通用回退）
// 思路：
//   - 用 4 个独立 float32x4_t 累加器打破 FMA 数据依赖链 (ILP)
//   - 每轮处理 16 个 float (4 个寄存器)，96 / 16 = 6 轮，完全展开
//   - 96 是 16 的倍数，无尾部处理
//   - 最后做一次水平加法
// ---------------------------------------------------------------------------
static inline float inner_product_neon_d96(const float* __restrict a,
                                           const float* __restrict b) {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);

    // 96 / 16 = 6 轮
    #pragma GCC unroll 6
    for (int i = 0; i < 96; i += 16) {
        float32x4_t a0 = vld1q_f32(a + i);
        float32x4_t a1 = vld1q_f32(a + i + 4);
        float32x4_t a2 = vld1q_f32(a + i + 8);
        float32x4_t a3 = vld1q_f32(a + i + 12);

        float32x4_t b0 = vld1q_f32(b + i);
        float32x4_t b1 = vld1q_f32(b + i + 4);
        float32x4_t b2 = vld1q_f32(b + i + 8);
        float32x4_t b3 = vld1q_f32(b + i + 12);

        s0 = vfmaq_f32(s0, a0, b0);
        s1 = vfmaq_f32(s1, a1, b1);
        s2 = vfmaq_f32(s2, a2, b2);
        s3 = vfmaq_f32(s3, a3, b3);
    }

    // 累加器树形归约
    float32x4_t s01 = vaddq_f32(s0, s1);
    float32x4_t s23 = vaddq_f32(s2, s3);
    float32x4_t s   = vaddq_f32(s01, s23);

    // 水平加：vaddvq_f32 在 ARMv8 上是单指令
    return vaddvq_f32(s);
}

// 通用版本（任意维度），用于稳健性。如果 vecdim 不是 96 自动走这条路
static inline float inner_product_neon(const float* __restrict a,
                                       const float* __restrict b,
                                       size_t d) {
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    float32x4_t s2 = vdupq_n_f32(0.0f);
    float32x4_t s3 = vdupq_n_f32(0.0f);

    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        float32x4_t a0 = vld1q_f32(a + i);
        float32x4_t a1 = vld1q_f32(a + i + 4);
        float32x4_t a2 = vld1q_f32(a + i + 8);
        float32x4_t a3 = vld1q_f32(a + i + 12);
        float32x4_t b0 = vld1q_f32(b + i);
        float32x4_t b1 = vld1q_f32(b + i + 4);
        float32x4_t b2 = vld1q_f32(b + i + 8);
        float32x4_t b3 = vld1q_f32(b + i + 12);
        s0 = vfmaq_f32(s0, a0, b0);
        s1 = vfmaq_f32(s1, a1, b1);
        s2 = vfmaq_f32(s2, a2, b2);
        s3 = vfmaq_f32(s3, a3, b3);
    }
    for (; i + 4 <= d; i += 4) {
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        s0 = vfmaq_f32(s0, va, vb);
    }
    float32x4_t s = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    float sum = vaddvq_f32(s);
    for (; i < d; ++i) sum += a[i] * b[i];
    return sum;
}

// ---------------------------------------------------------------------------
// 主函数：Flat NEON。签名与 flat_search 严格一致
// ---------------------------------------------------------------------------
inline std::priority_queue<std::pair<float, uint32_t>>
flat_search_simd(float* base, float* query,
                 size_t base_number, size_t vecdim, size_t k)
{
    std::priority_queue<std::pair<float, uint32_t>> q;

    if (vecdim == 96) {
        // 特化路径
        for (uint32_t i = 0; i < base_number; ++i) {
            float ip  = inner_product_neon_d96(base + (size_t)i * 96, query);
            float dis = 1.0f - ip;
            if (q.size() < k) {
                q.push({dis, i});
            } else if (dis < q.top().first) {
                q.push({dis, i});
                q.pop();
            }
        }
    } else {
        for (uint32_t i = 0; i < base_number; ++i) {
            float ip  = inner_product_neon(base + (size_t)i * vecdim, query, vecdim);
            float dis = 1.0f - ip;
            if (q.size() < k) {
                q.push({dis, i});
            } else if (dis < q.top().first) {
                q.push({dis, i});
                q.pop();
            }
        }
    }
    return q;
}