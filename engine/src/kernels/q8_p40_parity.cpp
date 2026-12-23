// q8_p40_parity.cpp - q8_p40.cuh against the generic Q8_0 kernels: bitwise outputs and time, on random weights with
// varied scales, cycled over enough copies to miss the cache.  Needs an sm_61 card (77 = skipped).
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;
static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}

int main() {
    int dev = 0, mj = 0, mn = 0;
    ck(cudaGetDevice(&dev), "device");
    ck(cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev), "cc");
    ck(cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev), "cc");
    if (mj != 6 || mn != 1) { std::printf("skipped: sm_%d%d\n", mj, mn); return 77; }
    const int shapes[][2] = {{2048, 8192}, {2048, 4096}, {2048, 512}, {2048, 511}, {2048, 1}, {4096, 2048}, {6144, 2048}, {8192, 256},
                             {1024, 2050}, {1280, 2048}, {1792, 511}, {2560, 10240}, {2560, 6144}, {2560, 640}, {6144, 2560}, {2048, 62102}, {2048, 248320}, {2560, 248320}};
    std::mt19937 rng(7);
    int bad = 0;
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    for (const auto& s : shapes) {
        const int n_in = s[0], n_out = s[1];
        const size_t bytes = (size_t) n_out * (n_in / 32) * 34;
        const int copies = std::max(2, (int) std::min<size_t>(16, ((size_t) 512 << 20) / bytes));
        std::vector<uint8_t> h(bytes);
        for (size_t b = 0; b < bytes; b += 34) {   // fp16 scales of both signs over 2^-14 .. 2^0, all 256 byte values
            const uint16_t d = (uint16_t) (((rng() & 1) << 15) | ((1 + rng() % 14) << 10) | (rng() & 0x3ff));
            std::memcpy(&h[b], &d, 2);
            for (int k = 0; k < 32; ++k) h[b + 2 + k] = (uint8_t) rng();
        }
        std::vector<void*> w(copies);
        for (int i = 0; i < copies; ++i) {
            std::rotate(h.begin(), h.begin() + 34, h.end());
            ck(cudaMalloc(&w[i], bytes), "w");
            ck(cudaMemcpy(w[i], h.data(), bytes, cudaMemcpyHostToDevice), "w copy");
        }
        std::vector<float> xh((size_t) n_in * 4);
        for (auto& v : xh) v = std::normal_distribution<float>(0.f, 1.f)(rng);
        float *x = nullptr, *y = nullptr;
        void* xq = nullptr;
        ck(cudaMalloc(&x, xh.size() * 4), "x");
        ck(cudaMemcpy(x, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice), "x copy");
        ck(cudaMalloc(&xq, K::native_q8_1_bytes(n_in, 4)), "xq");
        ck(cudaMalloc(&y, (size_t) n_out * 8 * 4), "y");
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (int pair = 0; pair < 2; ++pair)
            for (int c = 1 + pair; c <= 4; ++c) {
                K::native_quantize_q8_1(x, xq, n_in, c, st);
                const size_t ny = (size_t) n_out * c * (1 + pair);
                std::vector<uint32_t> out[2];
                double us[2] = {0, 0};
                auto call = [&](int i) {
                    if (pair) {
                        if (!K::native_mmvq_pair(8, w[i % copies], w[(i + 1) % copies], xq, y, y + (size_t) n_out * c, n_in, n_out, c, st)) return false;
                    } else K::native_mmvq(8, w[i % copies], xq, y, n_in, n_out, c, st);
                    return true;
                };
                bool ran = true;
                for (int rep = 0; rep < 4 && ran; ++rep) {   // A B B A
                    const int arm = rep == 1 || rep == 2;
                    K::native_mmvq_set_q8_p40(arm);
                    const int iters = n_out > 50000 ? 12 : 100;
                    for (int i = 0; i < 4 && ran; ++i) ran = call(i);
                    cudaEventRecord(e0, st);
                    for (int i = 0; i < iters && ran; ++i) call(i);
                    cudaEventRecord(e1, st);
                    ck(cudaEventSynchronize(e1), "sync");
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    us[arm] += 500.0 * ms / iters;
                    for (int i = 0; i < copies && ran; ++i) {
                        ck(cudaMemsetAsync(y, 0xff, ny * 4, st), "clear");
                        call(i);
                        std::vector<uint32_t> r(ny);
                        ck(cudaStreamSynchronize(st), "sync");
                        ck(cudaMemcpy(r.data(), y, ny * 4, cudaMemcpyDeviceToHost), "read");
                        if (rep < 2) out[arm].insert(out[arm].end(), r.begin(), r.end());
                    }
                }
                if (!ran) { std::printf("%d -> %d pair: no such call\n", n_in, n_out); break; }
                size_t diff = 0;
                for (size_t i = 0; i < out[0].size(); ++i) diff += out[0][i] != out[1][i];
                bad += diff != 0;
                const double mb = bytes * (1.0 + pair);
                std::printf("%4d -> %6d %s %d col: %8.1f -> %8.1f us (%5.1f -> %5.1f GB/s, x%.2f)  %s\n", n_in, n_out, pair ? "pair" : "    ", c,
                            us[0], us[1], mb / us[0] / 1e3, mb / us[1] / 1e3, us[0] / us[1],
                            diff ? "DIFFERENT" : "same bits");
                if (diff) std::printf("    %zu of %zu differ\n", diff, out[0].size());
            }
        for (auto p : w) cudaFree(p);
        cudaFree(x); cudaFree(xq); cudaFree(y);
    }
    std::printf(bad ? "FAILED: %d cases\n" : "PASS\n", bad);
    return bad != 0;
}
