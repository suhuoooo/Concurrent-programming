#include <vector>
#include <cstring>
#include <string>
#include <iostream>
#include <fstream>
#include <set>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <sys/time.h>
#include <omp.h>
#include "hnswlib/hnswlib/hnswlib.h"
#include "flat_scan.h"
#include "flat_simd.h"
#include "sq_simd.h"
#include "pq_simd.h"
#include "pq_simd_adv.h"

using namespace hnswlib;

template<typename T>
T *LoadData(std::string data_path, size_t& n, size_t& d)
{
    std::ifstream fin;
    fin.open(data_path, std::ios::in | std::ios::binary);
    fin.read((char*)&n,4);
    fin.read((char*)&d,4);
    T* data = new T[n*d];
    int sz = sizeof(T);
    for(int i = 0; i < n; ++i){
        fin.read(((char*)data + i*d*sz), d*sz);
    }
    fin.close();
    std::cerr<<"load data "<<data_path<<"\n";
    std::cerr<<"dimension: "<<d<<"  number:"<<n<<"  size_per_element:"<<sizeof(T)<<"\n";
    return data;
}

struct SearchResult {
    float recall;
    int64_t latency;
};

int main(int argc, char *argv[])
{
    size_t test_number = 0, base_number = 0;
    size_t test_gt_d = 0, vecdim = 0;

    std::string data_path = "/anndata/";
    auto test_query = LoadData<float>(data_path + "DEEP100K.query.fbin", test_number, vecdim);
    auto test_gt    = LoadData<int>  (data_path + "DEEP100K.gt.query.100k.top100.bin", test_number, test_gt_d);
    auto base       = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", base_number, vecdim);
    test_number = 2000;

    const size_t k = 10;

    // =========================================================
    // ★★★ 只改这一块来切换实验配置 ★★★
    // ---------------------------------------------------------
    // 模式选择（取消注释其中一行）：
    // MODE 1: Flat 原版（baseline）
    // MODE 2: Flat SIMD
    // MODE 3: SQ-SIMD
    // MODE 4: PQ-SIMD M=8
    // MODE 5: PQ-SIMD M=16
    // MODE 6: PQ-SIMD M=4
    // ---------------------------------------------------------
    const int MODE = 4;

    // PQ 参数（MODE 4/5/6 用到）
    const int pq_iter = 12;

    // rerank_k（MODE 3/4/5/6 用到）
    // M=8  建议扫: 10, 50, 100, 200, 500, 1000
    // M=16 已完成: 10, 20, 50, 100, 200, 500, 1000
    const size_t rerank_k = 500;
    // =========================================================

    // ---- 根据 MODE 配置索引路径和 M 值 ----
    std::string pq_path;
    size_t M_pq = 0;
    if      (MODE == 4) { pq_path = "files/pq_M8.index";  M_pq = 8;  }
    else if (MODE == 5) { pq_path = "files/pq_M16.index"; M_pq = 16; }
    else if (MODE == 6) { pq_path = "files/pq_M4.index";  M_pq = 4;  }

    // ---- 构建/加载索引 ----
    SQIndex sq_idx;
    PQIndex pq_idx;

    if (MODE == 3) {
        auto t0 = std::chrono::steady_clock::now();
        sq_build(base, base_number, vecdim, sq_idx);
        auto t1 = std::chrono::steady_clock::now();
        std::cerr << "SQ index built in "
                  << std::chrono::duration_cast<std::chrono::milliseconds>(t1-t0).count()/1000.0
                  << " s\n";
        std::cerr << "rerank_k = " << rerank_k << "\n";
    }
    else if (MODE == 4 || MODE == 5 || MODE == 6) {
        if (pq_load(pq_idx, pq_path, base)) {
            std::cerr << "PQ index loaded from " << pq_path
                      << " (M=" << pq_idx.M << ", D_sub=" << pq_idx.D_sub << ")\n";
            // ★ 安全检查：确保加载的索引 M 值与预期一致
            if (pq_idx.M != M_pq) {
                std::cerr << "ERROR: index M=" << pq_idx.M
                          << " but expected M=" << M_pq << ". Delete the index file and retry.\n";
                return 1;
            }
        } else {
            auto t0 = std::chrono::steady_clock::now();
            pq_build(base, base_number, vecdim, M_pq, pq_iter, pq_idx);
            auto t1 = std::chrono::steady_clock::now();
            double build_s = std::chrono::duration_cast<std::chrono::milliseconds>(t1-t0).count()/1000.0;
            std::cerr << "PQ index built in " << build_s << " s; saving to " << pq_path << "\n";
            pq_save(pq_idx, pq_path);
        }
        std::cerr << "rerank_k = " << rerank_k << "\n";
    }

    // ---- 查询测试 ----
    std::vector<SearchResult> results(test_number);

    for(int i = 0; i < (int)test_number; ++i) {
        const unsigned long Converter = 1000 * 1000;
        struct timeval val;
        gettimeofday(&val, NULL);

        std::priority_queue<std::pair<float, uint32_t>> res;
        if      (MODE == 1) res = flat_search      (base, test_query + i*vecdim, base_number, vecdim, k);
        else if (MODE == 2) res = flat_search_simd (base, test_query + i*vecdim, base_number, vecdim, k);
        else if (MODE == 3) res = sq_search        (sq_idx, test_query + i*vecdim, k, rerank_k);
        else res = pq_search_adv(pq_idx, test_query + i*vecdim, k, rerank_k);

        struct timeval newVal;
        gettimeofday(&newVal, NULL);
        int64_t diff = (newVal.tv_sec * Converter + newVal.tv_usec)
                     - (val.tv_sec   * Converter + val.tv_usec);

        std::set<uint32_t> gtset;
        for(int j = 0; j < (int)k; ++j)
            gtset.insert(test_gt[j + i*test_gt_d]);

        size_t acc = 0;
        while (res.size()) {
            if(gtset.count(res.top().second)) ++acc;
            res.pop();
        }
        results[i] = {(float)acc/k, diff};
    }

    float avg_recall = 0, avg_latency = 0;
    for(int i = 0; i < (int)test_number; ++i) {
        avg_recall  += results[i].recall;
        avg_latency += results[i].latency;
    }
    std::cout << "average recall: "  << avg_recall  / test_number << "\n";
    std::cout << "average latency (us): " << avg_latency / test_number << "\n";
    return 0;
}