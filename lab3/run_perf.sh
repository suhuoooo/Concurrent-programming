#!/bin/bash
# run_perf.sh - 收集所有算法的 perf 指标
# 用法: bash run_perf.sh

cd ~/ann

PERF_EVENTS="cycles:u,instructions:u,cache-references:u,cache-misses:u,L1-dcache-loads:u,L1-dcache-load-misses:u,LLC-loads:u,LLC-load-misses:u"

echo "============================================"
echo "编译（带 dotprod）"
echo "============================================"
g++ main.cc -o main_perf -O2 -fopenmp -lpthread -std=c++11 -march=armv8.2-a+dotprod
echo "编译完成"
echo ""

# ---- 辅助函数 ----
run_perf() {
    local label=$1
    echo "============================================"
    echo "测试: $label"
    echo "============================================"
    perf stat -e ${PERF_EVENTS} ./main_perf 2>&1
    echo ""
}

# ============================================
# MODE 1: Flat scalar baseline
# ============================================
sed -i 's/const int MODE = .*/const int MODE = 1;/' main.cc
sed -i 's/const size_t rerank_k = .*/const size_t rerank_k = 200;/' main.cc
g++ main.cc -o main_perf -O2 -fopenmp -lpthread -std=c++11 -march=armv8.2-a+dotprod
run_perf "MODE1: Flat scalar (baseline)"

# ============================================
# MODE 2: Flat SIMD
# ============================================
sed -i 's/const int MODE = .*/const int MODE = 2;/' main.cc
g++ main.cc -o main_perf -O2 -fopenmp -lpthread -std=c++11 -march=armv8.2-a+dotprod
run_perf "MODE2: Flat SIMD"

# ============================================
# MODE 3: SQ-SIMD rerank_k=20
# ============================================
sed -i 's/const int MODE = .*/const int MODE = 3;/' main.cc
sed -i 's/const size_t rerank_k = .*/const size_t rerank_k = 20;/' main.cc
g++ main.cc -o main_perf -O2 -fopenmp -lpthread -std=c++11 -march=armv8.2-a+dotprod
run_perf "MODE3: SQ-SIMD rerank_k=20"

# ============================================
# MODE 4: PQ M=8 rerank_k=500
# ============================================
sed -i 's/const int MODE = .*/const int MODE = 4;/' main.cc
sed -i 's/const size_t rerank_k = .*/const size_t rerank_k = 500;/' main.cc
g++ main.cc -o main_perf -O2 -fopenmp -lpthread -std=c++11 -march=armv8.2-a+dotprod
run_perf "MODE4: PQ M=8 rerank_k=500"

# ============================================
# MODE 5: PQ M=16 rerank_k=500
# ============================================
sed -i 's/const int MODE = .*/const int MODE = 5;/' main.cc
g++ main.cc -o main_perf -O2 -fopenmp -lpthread -std=c++11 -march=armv8.2-a+dotprod
run_perf "MODE5: PQ M=16 rerank_k=500"

echo "============================================"
echo "全部测试完成，结果见上方输出"
echo "============================================"

# 还原 main.cc 到 PQ M=8 状态
sed -i 's/const int MODE = .*/const int MODE = 4;/' main.cc
sed -i 's/const size_t rerank_k = .*/const size_t rerank_k = 500;/' main.cc
echo "main.cc 已还原为 MODE=4, rerank_k=500"