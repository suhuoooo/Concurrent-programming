// pq_simd.h
// Product Quantization (M sub-spaces, Ks=256) + ADC + float rerank.
// DEEP100K: vecdim=96, distance = 1 - inner product.
#pragma once

#include <queue>
#include <vector>
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <random>
#include <fstream>
#include <algorithm>
#include <limits>
#include <string>
#include <cstdio>
#include <arm_neon.h>
#include "flat_simd.h"

// ---------------------------------------------------------------------------
// PQ 索引
// ---------------------------------------------------------------------------
struct PQIndex {
    size_t M           = 0;
    size_t D_sub       = 0;
    size_t Ks          = 256;
    size_t base_number = 0;
    size_t vecdim      = 0;
    std::vector<float>    centroids;   // [M * Ks * D_sub]
    std::vector<uint8_t>  codes;       // [base_number * M]
    const float* base_orig = nullptr;
};

// ===========================================================================
// 通用小向量内积 / L2（子空间用）
// ===========================================================================
static inline float l2_sq_neon(const float* a, const float* b, size_t d) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= d; i += 4) {
        float32x4_t diff = vsubq_f32(vld1q_f32(a+i), vld1q_f32(b+i));
        acc = vfmaq_f32(acc, diff, diff);
    }
    float s = vaddvq_f32(acc);
    for (; i < d; ++i) { float t = a[i]-b[i]; s += t*t; }
    return s;
}

static inline float ip_neon_dsub(const float* a, const float* b, size_t d) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= d; i += 4)
        acc = vfmaq_f32(acc, vld1q_f32(a+i), vld1q_f32(b+i));
    float s = vaddvq_f32(acc);
    for (; i < d; ++i) s += a[i]*b[i];
    return s;
}

// ===========================================================================
// KMeans（单子空间）
// ===========================================================================
static void kmeans_subspace(const float* data, size_t n, size_t d,
                            size_t Ks, int n_iter,
                            float* centroids, uint8_t* assign,
                            uint32_t seed)
{
    std::mt19937 rng(seed);
    std::vector<size_t> idx(n);
    for (size_t i = 0; i < n; ++i) idx[i] = i;
    std::shuffle(idx.begin(), idx.end(), rng);
    for (size_t k = 0; k < Ks && k < n; ++k)
        std::memcpy(centroids + k*d, data + idx[k]*d, d*sizeof(float));

    std::vector<double> nc(Ks * d);
    std::vector<size_t> cnt(Ks);

    for (int it = 0; it < n_iter; ++it) {
        for (size_t i = 0; i < n; ++i) {
            const float* x = data + i*d;
            float best = std::numeric_limits<float>::max();
            uint8_t bk = 0;
            for (size_t k = 0; k < Ks; ++k) {
                float dist = l2_sq_neon(x, centroids + k*d, d);
                if (dist < best) { best = dist; bk = (uint8_t)k; }
            }
            assign[i] = bk;
        }
        std::fill(nc.begin(), nc.end(), 0.0);
        std::fill(cnt.begin(), cnt.end(), 0);
        for (size_t i = 0; i < n; ++i) {
            uint8_t k = assign[i];
            const float* x = data + i*d;
            double* dst = nc.data() + (size_t)k*d;
            for (size_t j = 0; j < d; ++j) dst[j] += x[j];
            cnt[k]++;
        }
        for (size_t k = 0; k < Ks; ++k) {
            if (cnt[k] > 0) {
                double inv = 1.0/(double)cnt[k];
                for (size_t j = 0; j < d; ++j)
                    centroids[k*d+j] = (float)(nc[k*d+j]*inv);
            } else {
                size_t r = rng() % n;
                std::memcpy(centroids + k*d, data + r*d, d*sizeof(float));
            }
        }
    }
}

// ===========================================================================
// 离线建索引
// ===========================================================================
inline void pq_build(const float* base, size_t n, size_t d,
                     size_t M, int n_iter, PQIndex& idx,
                     uint32_t seed = 12345)
{
    if (d % M != 0) {
        std::fprintf(stderr, "[PQ] vecdim %zu not divisible by M=%zu\n", d, M);
        return;
    }
    idx.M = M; idx.D_sub = d/M; idx.Ks = 256;
    idx.base_number = n; idx.vecdim = d;
    idx.centroids.assign(M * 256 * idx.D_sub, 0.0f);
    idx.codes.assign(n * M, 0);
    idx.base_orig = base;

    const size_t Ds = idx.D_sub;
    std::vector<float>   sub(n * Ds);
    std::vector<uint8_t> asgn(n);

    for (size_t m = 0; m < M; ++m) {
        for (size_t i = 0; i < n; ++i)
            std::memcpy(sub.data() + i*Ds, base + i*d + m*Ds, Ds*sizeof(float));
        kmeans_subspace(sub.data(), n, Ds, 256, n_iter,
                        idx.centroids.data() + m*256*Ds,
                        asgn.data(), seed + (uint32_t)m);
        for (size_t i = 0; i < n; ++i) idx.codes[i*M + m] = asgn[i];
        std::fprintf(stderr, "[PQ] subspace %zu/%zu done\n", m+1, M);
    }
}

// ===========================================================================
// 索引序列化
// ===========================================================================
inline bool pq_save(const PQIndex& idx, const std::string& path) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    uint64_t M=idx.M, D=idx.D_sub, Ks=idx.Ks, N=idx.base_number, V=idx.vecdim;
    f.write((char*)&M,8); f.write((char*)&D,8); f.write((char*)&Ks,8);
    f.write((char*)&N,8); f.write((char*)&V,8);
    f.write((char*)idx.centroids.data(), idx.centroids.size()*sizeof(float));
    f.write((char*)idx.codes.data(), idx.codes.size());
    return (bool)f;
}

inline bool pq_load(PQIndex& idx, const std::string& path, const float* base) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint64_t M, D, Ks, N, V;
    f.read((char*)&M,8); f.read((char*)&D,8); f.read((char*)&Ks,8);
    f.read((char*)&N,8); f.read((char*)&V,8);
    idx.M=M; idx.D_sub=D; idx.Ks=Ks; idx.base_number=N; idx.vecdim=V;
    idx.centroids.resize(M*Ks*D);
    idx.codes.resize(N*M);
    f.read((char*)idx.centroids.data(), idx.centroids.size()*sizeof(float));
    f.read((char*)idx.codes.data(), idx.codes.size());
    idx.base_orig = base;
    return (bool)f;
}

// ===========================================================================
// ADC 内核：4 累加器 + 完全展开（打破 fadd 依赖链）
// LUT 布局：L[m * 256 + code]
// ===========================================================================
static inline float pq_dist_M16(const uint8_t* __restrict row,
                                const float* __restrict L) {
    float a0 = L[ 0*256+row[ 0]], a1 = L[ 1*256+row[ 1]];
    float a2 = L[ 2*256+row[ 2]], a3 = L[ 3*256+row[ 3]];
    a0 += L[ 4*256+row[ 4]]; a1 += L[ 5*256+row[ 5]];
    a2 += L[ 6*256+row[ 6]]; a3 += L[ 7*256+row[ 7]];
    a0 += L[ 8*256+row[ 8]]; a1 += L[ 9*256+row[ 9]];
    a2 += L[10*256+row[10]]; a3 += L[11*256+row[11]];
    a0 += L[12*256+row[12]]; a1 += L[13*256+row[13]];
    a2 += L[14*256+row[14]]; a3 += L[15*256+row[15]];
    return (a0+a1)+(a2+a3);
}

static inline float pq_dist_M8(const uint8_t* __restrict row,
                               const float* __restrict L) {
    float a0=L[0*256+row[0]], a1=L[1*256+row[1]];
    float a2=L[2*256+row[2]], a3=L[3*256+row[3]];
    a0+=L[4*256+row[4]]; a1+=L[5*256+row[5]];
    a2+=L[6*256+row[6]]; a3+=L[7*256+row[7]];
    return (a0+a1)+(a2+a3);
}

static inline float pq_dist_M4(const uint8_t* __restrict row,
                               const float* __restrict L) {
    return (L[0*256+row[0]]+L[1*256+row[1]])
         + (L[2*256+row[2]]+L[3*256+row[3]]);
}

// ===========================================================================
// 主搜索函数：LUT 构建 + 4 路展开 ADC 扫描 + 精排
// 关键优化：
//   1. 4 路展开让 CPU OOO 执行引擎并行发射多条 load 链
//   2. 缓存 thresh = heap.top()，避免每次都调用 top()
//   3. 仅在 dis < thresh 时才做 heap push/pop（绝大多数向量直接跳过）
// ===========================================================================
inline std::priority_queue<std::pair<float, uint32_t>>
pq_search(const PQIndex& idx, const float* query, size_t k, size_t rerank_k)
{
    const size_t M     = idx.M;
    const size_t D_sub = idx.D_sub;
    const size_t Ks    = idx.Ks;
    const size_t n     = idx.base_number;

    // ---- 构建 LUT (M × 256 floats = 16KB for M=16) ----
    // 整个 LUT 驻留在 L1 cache 中（鲲鹏 920 L1 D-cache 64KB）
    std::vector<float> LUT(M * Ks);
    for (size_t m = 0; m < M; ++m) {
        const float* qm = query + m * D_sub;
        const float* Cm = idx.centroids.data() + m * Ks * D_sub;
        float* Lm       = LUT.data() + m * Ks;
        for (size_t kk = 0; kk < Ks; ++kk)
            Lm[kk] = ip_neon_dsub(Cm + kk * D_sub, qm, D_sub);
    }

    // ---- ADC 扫描：4 路展开 + 阈值缓存 ----
    std::priority_queue<std::pair<float, uint32_t>> coarse;
    const uint8_t* codes = idx.codes.data();
    const float*   L     = LUT.data();

    // 辅助 lambda：更新候选堆，返回新阈值
    float thresh = std::numeric_limits<float>::max();

    // 先把前 rerank_k 条无条件加入（避免 size 判断进入主循环）
    uint32_t warmup = (uint32_t)std::min(rerank_k, n);
    for (uint32_t i = 0; i < warmup; ++i) {
        float ip, dis;
        if      (M == 16) ip = pq_dist_M16(codes + (size_t)i*16, L);
        else if (M ==  8) ip = pq_dist_M8 (codes + (size_t)i* 8, L);
        else if (M ==  4) ip = pq_dist_M4 (codes + (size_t)i* 4, L);
        else {
            const uint8_t* row = codes + (size_t)i*M;
            float a0=0,a1=0,a2=0,a3=0;
            for (size_t m=0; m+4<=M; m+=4) {
                a0+=L[(m+0)*Ks+row[m+0]]; a1+=L[(m+1)*Ks+row[m+1]];
                a2+=L[(m+2)*Ks+row[m+2]]; a3+=L[(m+3)*Ks+row[m+3]];
            }
            ip = (a0+a1)+(a2+a3);
        }
        dis = 1.0f - ip;
        coarse.push({dis, i});
    }
    if (coarse.size() == rerank_k)
        thresh = coarse.top().first;

    // 主循环：4 路展开
#define PQ_UPDATE(dis_, id_) \
    do { if ((dis_) < thresh) { \
        coarse.push({(dis_), (id_)}); coarse.pop(); \
        thresh = coarse.top().first; } } while(0)

    uint32_t i = warmup;

    if (M == 16) {
        for (; i + 4 <= n; i += 4) {
            float ip0 = pq_dist_M16(codes+(size_t)(i+0)*16, L);
            float ip1 = pq_dist_M16(codes+(size_t)(i+1)*16, L);
            float ip2 = pq_dist_M16(codes+(size_t)(i+2)*16, L);
            float ip3 = pq_dist_M16(codes+(size_t)(i+3)*16, L);
            PQ_UPDATE(1.0f-ip0, i+0);
            PQ_UPDATE(1.0f-ip1, i+1);
            PQ_UPDATE(1.0f-ip2, i+2);
            PQ_UPDATE(1.0f-ip3, i+3);
        }
        for (; i < n; ++i) {
            float dis = 1.0f - pq_dist_M16(codes+(size_t)i*16, L);
            PQ_UPDATE(dis, i);
        }
    } else if (M == 8) {
        for (; i + 4 <= n; i += 4) {
            float ip0 = pq_dist_M8(codes+(size_t)(i+0)*8, L);
            float ip1 = pq_dist_M8(codes+(size_t)(i+1)*8, L);
            float ip2 = pq_dist_M8(codes+(size_t)(i+2)*8, L);
            float ip3 = pq_dist_M8(codes+(size_t)(i+3)*8, L);
            PQ_UPDATE(1.0f-ip0, i+0);
            PQ_UPDATE(1.0f-ip1, i+1);
            PQ_UPDATE(1.0f-ip2, i+2);
            PQ_UPDATE(1.0f-ip3, i+3);
        }
        for (; i < n; ++i) {
            float dis = 1.0f - pq_dist_M8(codes+(size_t)i*8, L);
            PQ_UPDATE(dis, i);
        }
    } else if (M == 4) {
        for (; i + 4 <= n; i += 4) {
            float ip0 = pq_dist_M4(codes+(size_t)(i+0)*4, L);
            float ip1 = pq_dist_M4(codes+(size_t)(i+1)*4, L);
            float ip2 = pq_dist_M4(codes+(size_t)(i+2)*4, L);
            float ip3 = pq_dist_M4(codes+(size_t)(i+3)*4, L);
            PQ_UPDATE(1.0f-ip0, i+0);
            PQ_UPDATE(1.0f-ip1, i+1);
            PQ_UPDATE(1.0f-ip2, i+2);
            PQ_UPDATE(1.0f-ip3, i+3);
        }
        for (; i < n; ++i) {
            float dis = 1.0f - pq_dist_M4(codes+(size_t)i*4, L);
            PQ_UPDATE(dis, i);
        }
    } else {
        // 通用版：4 累加器 + 4 路展开
        for (; i + 4 <= n; i += 4) {
            float res[4] = {0,0,0,0};
            for (int t = 0; t < 4; ++t) {
                const uint8_t* row = codes + (size_t)(i+t)*M;
                float a0=0,a1=0,a2=0,a3=0;
                for (size_t m=0; m+4<=M; m+=4) {
                    a0+=L[(m+0)*Ks+row[m+0]]; a1+=L[(m+1)*Ks+row[m+1]];
                    a2+=L[(m+2)*Ks+row[m+2]]; a3+=L[(m+3)*Ks+row[m+3]];
                }
                res[t] = (a0+a1)+(a2+a3);
            }
            PQ_UPDATE(1.0f-res[0], i+0);
            PQ_UPDATE(1.0f-res[1], i+1);
            PQ_UPDATE(1.0f-res[2], i+2);
            PQ_UPDATE(1.0f-res[3], i+3);
        }
        for (; i < n; ++i) {
            const uint8_t* row = codes + (size_t)i*M;
            float a0=0,a1=0,a2=0,a3=0;
            for (size_t m=0; m+4<=M; m+=4) {
                a0+=L[(m+0)*Ks+row[m+0]]; a1+=L[(m+1)*Ks+row[m+1]];
                a2+=L[(m+2)*Ks+row[m+2]]; a3+=L[(m+3)*Ks+row[m+3]];
            }
            PQ_UPDATE(1.0f-(((a0+a1)+(a2+a3))), i);
        }
    }
#undef PQ_UPDATE

    // ---- 精排：对候选用原始 float 重算精确距离 ----
    std::priority_queue<std::pair<float, uint32_t>> result;
    while (!coarse.empty()) {
        uint32_t id = coarse.top().second;
        coarse.pop();
        float ip = (idx.vecdim == 96)
                 ? inner_product_neon_d96(idx.base_orig + (size_t)id*96, query)
                 : inner_product_neon   (idx.base_orig + (size_t)id*idx.vecdim, query, idx.vecdim);
        float dis = 1.0f - ip;
        if (result.size() < k) result.push({dis, id});
        else if (dis < result.top().first) { result.push({dis, id}); result.pop(); }
    }
    return result;
}