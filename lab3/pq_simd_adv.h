// pq_simd_adv.h
// LUT 构建的跨 centroid NEON 并行优化
// 对 pq_simd.h 的 pq_search 函数中 LUT 构建部分的替换
#pragma once

#include "pq_simd.h"

// ---------------------------------------------------------------------------
// 跨 centroid 并行 LUT 构建：一次计算 4 个 centroid 与 query 的内积
// D_sub=6 特化版（M=16 时 D_sub=6）
// ---------------------------------------------------------------------------
static inline void build_lut_4centroids_d6(
    const float* __restrict q,        // query 子向量，6 维
    const float* __restrict C,        // 4 个连续 centroid，每个 6 维，共 24 floats
    float* __restrict L)              // 输出 4 个内积值
{
    // 预加载 query：6 维 = 1个float32x4 + 2个float标量
    float32x4_t vq0 = vld1q_f32(q);           // q[0..3]
    float32x2_t vq1 = vld1_f32(q + 4);        // q[4..5]

    // 4 个累加器，对应 4 个 centroid
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);

    // centroid 0：C[0..5]
    float32x4_t vc0_0 = vld1q_f32(C);
    float32x2_t vc0_1 = vld1_f32(C + 4);
    acc0 = vfmaq_f32(acc0, vc0_0, vq0);
    acc0 = vfmaq_lane_f32(acc0,
               vcombine_f32(vc0_1, vdup_n_f32(0)),
               vq1, 0);
    // 只取前 2 lane 的结果，后面归约

    // centroid 1：C[6..11]
    float32x4_t vc1_0 = vld1q_f32(C + 6);
    float32x2_t vc1_1 = vld1_f32(C + 10);
    acc1 = vfmaq_f32(acc1, vc1_0, vq0);
    acc1 = vfmaq_lane_f32(acc1,
               vcombine_f32(vc1_1, vdup_n_f32(0)),
               vq1, 0);

    // centroid 2：C[12..17]
    float32x4_t vc2_0 = vld1q_f32(C + 12);
    float32x2_t vc2_1 = vld1_f32(C + 16);
    acc2 = vfmaq_f32(acc2, vc2_0, vq0);
    acc2 = vfmaq_lane_f32(acc2,
               vcombine_f32(vc2_1, vdup_n_f32(0)),
               vq1, 0);

    // centroid 3：C[18..23]
    float32x4_t vc3_0 = vld1q_f32(C + 18);
    float32x2_t vc3_1 = vld1_f32(C + 22);
    acc3 = vfmaq_f32(acc3, vc3_0, vq0);
    acc3 = vfmaq_lane_f32(acc3,
               vcombine_f32(vc3_1, vdup_n_f32(0)),
               vq1, 0);

    // 水平归约：vaddvq 对每个累加器求和
    // 注意 acc 的第5、6维用 vfmaq_lane 处理，第5维 ok，第6维需手工处理
    // 简化：直接用 vaddvq_f32（包含了第5、6维的结果，第6维 = q[5]*c[5]）
    // 这里 vq1 中 lane0=q[4], lane1=q[5]
    // 前面 vfmaq_lane_f32 只用了 lane0（q[4]），所以需要额外处理 q[5]
    // 重写为更清晰的 6 维特化：

    // 重新计算（更正确的 6 维版本）
    float ip0 = vaddvq_f32(acc0) + vget_lane_f32(vc0_1, 1) * vget_lane_f32(vq1, 1);
    float ip1 = vaddvq_f32(acc1) + vget_lane_f32(vc1_1, 1) * vget_lane_f32(vq1, 1);
    float ip2 = vaddvq_f32(acc2) + vget_lane_f32(vc2_1, 1) * vget_lane_f32(vq1, 1);
    float ip3 = vaddvq_f32(acc3) + vget_lane_f32(vc3_1, 1) * vget_lane_f32(vq1, 1);

    L[0] = ip0; L[1] = ip1; L[2] = ip2; L[3] = ip3;
}

// ---------------------------------------------------------------------------
// 通用跨 centroid 并行：4 个 centroid 同时计算，D_sub 任意
// ---------------------------------------------------------------------------
static inline void build_lut_subspace_neon(
    const float* __restrict q,
    const float* __restrict Cm,   // 该子空间所有 centroids [Ks * D_sub]
    float* __restrict Lm,         // 输出 [Ks]
    size_t Ks, size_t D_sub)
{
    size_t kk = 0;
    // 4 路并行：每次处理 4 个 centroid
    for (; kk + 4 <= Ks; kk += 4) {
        const float* c0 = Cm + (kk+0) * D_sub;
        const float* c1 = Cm + (kk+1) * D_sub;
        const float* c2 = Cm + (kk+2) * D_sub;
        const float* c3 = Cm + (kk+3) * D_sub;

        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
        float32x4_t a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);

        size_t d = 0;
        for (; d + 4 <= D_sub; d += 4) {
            float32x4_t vq = vld1q_f32(q + d);
            a0 = vfmaq_f32(a0, vld1q_f32(c0 + d), vq);
            a1 = vfmaq_f32(a1, vld1q_f32(c1 + d), vq);
            a2 = vfmaq_f32(a2, vld1q_f32(c2 + d), vq);
            a3 = vfmaq_f32(a3, vld1q_f32(c3 + d), vq);
        }
        float ip0 = vaddvq_f32(a0), ip1 = vaddvq_f32(a1);
        float ip2 = vaddvq_f32(a2), ip3 = vaddvq_f32(a3);
        for (; d < D_sub; ++d) {
            ip0 += c0[d]*q[d]; ip1 += c1[d]*q[d];
            ip2 += c2[d]*q[d]; ip3 += c3[d]*q[d];
        }
        Lm[kk]   = ip0; Lm[kk+1] = ip1;
        Lm[kk+2] = ip2; Lm[kk+3] = ip3;
    }
    // 尾部处理
    for (; kk < Ks; ++kk)
        Lm[kk] = ip_neon_dsub(Cm + kk * D_sub, q, D_sub);
}

// ---------------------------------------------------------------------------
// 替换版 pq_search：使用跨 centroid 并行 LUT 构建
// ---------------------------------------------------------------------------
inline std::priority_queue<std::pair<float, uint32_t>>
pq_search_adv(const PQIndex& idx, const float* query, size_t k, size_t rerank_k)
{
    const size_t M     = idx.M;
    const size_t D_sub = idx.D_sub;
    const size_t Ks    = idx.Ks;
    const size_t n     = idx.base_number;

    // -- 跨 centroid 并行构建 LUT --
    std::vector<float> LUT(M * Ks);
    for (size_t m = 0; m < M; ++m) {
        build_lut_subspace_neon(
            query + m * D_sub,
            idx.centroids.data() + m * Ks * D_sub,
            LUT.data() + m * Ks,
            Ks, D_sub);
    }

    // ADC 扫描和精排：完全复用 pq_search 的逻辑
    std::priority_queue<std::pair<float, uint32_t>> coarse;
    const uint8_t* codes = idx.codes.data();
    const float*   L     = LUT.data();
    float thresh = std::numeric_limits<float>::max();

    uint32_t warmup = (uint32_t)std::min(rerank_k, n);
    for (uint32_t i = 0; i < warmup; ++i) {
        float ip  = (M==16) ? pq_dist_M16(codes+(size_t)i*16, L)
                  : (M== 8) ? pq_dist_M8 (codes+(size_t)i* 8, L)
                  :            pq_dist_M4 (codes+(size_t)i* 4, L);
        coarse.push({1.0f-ip, i});
    }
    if (coarse.size() == rerank_k) thresh = coarse.top().first;

#define PQ_UPD(dis_,id_) do{ if((dis_)<thresh){ \
    coarse.push({(dis_),(id_)}); coarse.pop(); \
    thresh=coarse.top().first; }}while(0)

    uint32_t i = warmup;
    if (M == 16) {
        for (; i+4 <= n; i+=4) {
            float ip0=pq_dist_M16(codes+(size_t)(i+0)*16,L);
            float ip1=pq_dist_M16(codes+(size_t)(i+1)*16,L);
            float ip2=pq_dist_M16(codes+(size_t)(i+2)*16,L);
            float ip3=pq_dist_M16(codes+(size_t)(i+3)*16,L);
            PQ_UPD(1.0f-ip0,i+0); PQ_UPD(1.0f-ip1,i+1);
            PQ_UPD(1.0f-ip2,i+2); PQ_UPD(1.0f-ip3,i+3);
        }
        for (; i < n; ++i) { float d=1.0f-pq_dist_M16(codes+(size_t)i*16,L); PQ_UPD(d,i); }
    } else if (M == 8) {
        for (; i+4 <= n; i+=4) {
            float ip0=pq_dist_M8(codes+(size_t)(i+0)*8,L);
            float ip1=pq_dist_M8(codes+(size_t)(i+1)*8,L);
            float ip2=pq_dist_M8(codes+(size_t)(i+2)*8,L);
            float ip3=pq_dist_M8(codes+(size_t)(i+3)*8,L);
            PQ_UPD(1.0f-ip0,i+0); PQ_UPD(1.0f-ip1,i+1);
            PQ_UPD(1.0f-ip2,i+2); PQ_UPD(1.0f-ip3,i+3);
        }
        for (; i < n; ++i) { float d=1.0f-pq_dist_M8(codes+(size_t)i*8,L); PQ_UPD(d,i); }
    } else {
        for (; i < n; ++i) { float d=1.0f-pq_dist_M4(codes+(size_t)i*4,L); PQ_UPD(d,i); }
    }
#undef PQ_UPD

    std::priority_queue<std::pair<float, uint32_t>> result;
    while (!coarse.empty()) {
        uint32_t id = coarse.top().second; coarse.pop();
        float ip = (idx.vecdim==96)
                 ? inner_product_neon_d96(idx.base_orig+(size_t)id*96, query)
                 : inner_product_neon(idx.base_orig+(size_t)id*idx.vecdim, query, idx.vecdim);
        float dis = 1.0f-ip;
        if (result.size()<k) result.push({dis,id});
        else if (dis<result.top().first){ result.push({dis,id}); result.pop(); }
    }
    return result;
}