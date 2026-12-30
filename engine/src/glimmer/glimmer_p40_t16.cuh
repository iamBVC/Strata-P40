// SPDX-License-Identifier: MIT
// Q4_K, Q5_K, Q6_K and Q8_0 by Q8_1 matrix products for Pascal (sm_61, Tesla P40): up to 16 tokens for one read of
// the weights.
//
// The portable GEMV takes 3 tokens a pass, so a 16-token draft check reads a Q5_K, Q6_K or Q8_0 matrix six times.
// Here a group of eight lanes owns K = 256 of one row, 32 weights a lane, and a block of 256 threads computes 32 rows
// against one copy of the activations in shared memory.  Narrow matrices: the four groups of a warp share one row and
// divide the tokens, so a small N still fills the card.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace strata::glimmer::p40 {

enum class Q { Q4K, Q5K, Q6K, Q80 };

constexpr int bytes256(Q q) { return q == Q::Q4K ? 144 : q == Q::Q5K ? 176 : q == Q::Q6K ? 210 : 272; }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
__device__ __forceinline__ float half_bits(unsigned v) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(v)));
}

// 32 weights of sub-block b as eight packs of signed bytes; scale[0] for the first 16, scale[1] for the rest (Q6_K,
// integers there); dscale the block's own scale; bias what a unit of activation sum adds.
template <Q F>
__device__ __forceinline__ void decode(const uint8_t* p, bool loads, int first, int b,
                                       int (&q)[8], float& dscale, int (&scale)[2], float& bias) {
    constexpr unsigned mask = 0xffffffffu;
    if constexpr (F == Q::Q4K || F == Q::Q5K) {
        const uint4* w = reinterpret_cast<const uint4*>(p);
        uint4 header = {}, packed = {}, high = {};
        if (loads) {
            if (b == 0) header = __ldg(w);
            packed = __ldg(w + (F == Q::Q5K ? 3 : 1) + b);   // Q5_K: the high bits come before the nibbles
            if (F == Q::Q5K && b < 2) high = __ldg(w + 1 + b);
        }
        const unsigned dm = __shfl_sync(mask, header.x, first);
        const int shift = 8 * (b & 3);
        const unsigned a0 = __shfl_sync(mask, header.y, first) >> shift;
        const unsigned a1 = __shfl_sync(mask, header.z, first) >> shift;
        const unsigned a2 = __shfl_sync(mask, header.w, first) >> shift;
        const unsigned sc = b < 4 ? a0 & 63u : (a2 & 15u) | ((a0 & 192u) >> 2);
        const unsigned mn = b < 4 ? a1 & 63u : ((a2 >> 4) & 15u) | ((a1 & 192u) >> 2);
        dscale = half_bits(dm) * static_cast<float>(sc);
        bias = -half_bits(dm >> 16) * static_cast<float>(mn);
        const int src = first + (b & 6), plane = 4 * (b & 1);
        const unsigned data[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[i] = (__shfl_sync(mask, data[i], src) >> plane) & 0x0f0f0f0fu;
            q[i + 4] = (__shfl_sync(mask, data[i], src + 1) >> plane) & 0x0f0f0f0fu;
        }
        if constexpr (F == Q::Q5K) {
            const unsigned hi[4] = {high.x, high.y, high.z, high.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                q[i] |= ((__shfl_sync(mask, hi[i], first) >> b) & 0x01010101u) << 4;
                q[i + 4] |= ((__shfl_sync(mask, hi[i], first + 1) >> b) & 0x01010101u) << 4;
            }
        }
    } else if constexpr (F == Q::Q6K) {
        // 210-byte blocks are only 2-byte aligned: nine aligned ints cover any eight
        const int g = b >> 2, n = b & 3;
        const uint8_t* lo = p + 64 * g + 32 * (n & 1);
        const uint8_t* hi = p + 128 + 32 * g;
        const unsigned mis = static_cast<unsigned>(reinterpret_cast<std::uintptr_t>(p) & 2u);
        const unsigned* l = reinterpret_cast<const unsigned*>(lo - mis);
        const unsigned* h = reinterpret_cast<const unsigned*>(hi - mis);
        unsigned lv = 0, hv = 0;
        if (loads) { lv = __ldg(l); hv = __ldg(h); }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned ln = 0, hn = 0;
            if (loads && (i < 7 || mis)) { ln = __ldg(l + i + 1); hn = __ldg(h + i + 1); }
            const unsigned x = (mis ? __funnelshift_r(lv, ln, 16) : lv) >> (4 * (n >> 1));
            const unsigned y = (mis ? __funnelshift_r(hv, hn, 16) : hv) >> (2 * n);
            const unsigned v = (x & 0x0f0f0f0fu) | ((y & 0x03030303u) << 4);
            q[i] = static_cast<int>(((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u);   // each byte - 32
            lv = ln; hv = hn;
        }
        unsigned s2 = 0, d = 0;
        if (loads) {
            s2 = __ldg(reinterpret_cast<const unsigned short*>(p + 192 + 2 * b));
            d = __ldg(reinterpret_cast<const unsigned short*>(p + 208));
        }
        scale[0] = static_cast<int>(static_cast<signed char>(s2 & 255u));
        scale[1] = static_cast<int>(static_cast<signed char>(s2 >> 8));
        dscale = half_bits(d);
        bias = 0.0f;
    } else {
        // eight 34-byte blocks = 17 aligned uint4: lane b reads 2b and 2b + 1, and takes 2b + 2 from its neighbour
        const uint4* w = reinterpret_cast<const uint4*>(p);
        uint4 v0 = {}, v1 = {}, v2 = {};
        if (loads) {
            v0 = __ldg(w + 2 * b);
            v1 = __ldg(w + 2 * b + 1);
            if (b == 7) v2 = __ldg(w + 16);
        }
        const int next = first + ((b + 1) & 7);
        const unsigned nx = __shfl_sync(mask, v0.x, next), ny = __shfl_sync(mask, v0.y, next);
        const unsigned nz = __shfl_sync(mask, v0.z, next), nw = __shfl_sync(mask, v0.w, next);
        unsigned r[12] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
                          b == 7 ? v2.x : nx, b == 7 ? v2.y : ny, b == 7 ? v2.z : nz, b == 7 ? v2.w : nw};
        const int dw = b >> 1;
        const unsigned dword = dw == 0 ? r[0] : dw == 1 ? r[1] : dw == 2 ? r[2] : r[3];
        dscale = half_bits((b & 1) ? dword >> 16 : dword);
        bias = 0.0f;
        const int skip = (b + 1) >> 1;   // the weights start 2b + 2 bytes in: whole ints, then half an int for even b
        if (skip & 4) {
#pragma unroll
            for (int i = 0; i < 8; ++i) r[i] = r[i + 4];
        }
        if (skip & 2) {
#pragma unroll
            for (int i = 0; i < 10; ++i) r[i] = r[i + 2];
        }
        if (skip & 1) {
#pragma unroll
            for (int i = 0; i < 11; ++i) r[i] = r[i + 1];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = static_cast<int>((b & 1) == 0 ? __funnelshift_r(r[i], r[i + 1], 16) : r[i]);
    }
}
#endif

template <Q F, int Tokens, bool Narrow>
__global__ void __launch_bounds__(256, 2) k_p40_t16(
    const uint8_t* __restrict__ weights, const int* __restrict__ x,
    float* __restrict__ y, int chunks, int N, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    constexpr int groups = Narrow ? 4 : 1;
    constexpr int rows = 32 / groups;
    constexpr int cols = Tokens / groups;
    constexpr int words = 8 * 9;   // eight Q8_1 blocks: ds, then eight packs of signed bytes
    constexpr unsigned mask = 0xffffffffu;
    constexpr bool biased = F == Q::Q4K || F == Q::Q5K;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int b = lane & 7;
    const int token = Narrow ? (lane >> 3) : 0;
    const int first = lane & 24;            // every group decodes its own row; narrow groups decode the same one
    const int row = static_cast<int>(blockIdx.x) * rows + tid / (8 * groups);
    const bool valid = row < N;
    const uint8_t* w = weights + static_cast<size_t>(valid ? row : 0) * chunks * bytes256(F);

    // two slots, so the barriers of one chunk also protect the readers of the slot's previous use
    // A token's tile: four rows of eight int2 (pack pair i of sub-block b at 8 i + b, so a group's eight lanes read 64
    // consecutive bytes: no bank conflicts), then eight float2: the block's scale, and scale * sum for the formats
    // with a minimum.
    __shared__ int2 tile[2][Tokens][40];
    float sums[cols] = {};
#pragma unroll 1
    for (int k = 0; k < chunks; ++k) {
        constexpr int loaders = 256 / Tokens;
        const int t = tid / loaders;
        const int slot = k & 1;
        const size_t base = (static_cast<size_t>(t) * chunks + k) * words;
#pragma unroll
        for (int offset = 0; offset < words; offset += loaders) {
            const int i = offset + tid % loaders;
            if (i < words) {
                const int v = t < T ? __ldg(x + base + i) : 0;
                const int blk = i / 9, in = i - 9 * blk;
                const int at = in == 0 ? 2 * (32 + blk) : 2 * (8 * ((in - 1) >> 1) + blk) + ((in - 1) & 1);
                const int bits = __float_as_int(half_bits(static_cast<unsigned>(v)));
                reinterpret_cast<int*>(tile[slot][t])[at] = in == 0 ? bits : v;
            }
        }

        int q[8], scale[2] = {};
        float dscale, bias;
        decode<F>(w, valid, first, b, q, dscale, scale, bias);
        w += bytes256(F);
        __syncthreads();
        if constexpr (biased) {
            if (tid < 8 * Tokens) {
                int2* a = &tile[slot][tid >> 3][tid & 7];
                int s = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int2 v = a[8 * i];
                    s = __dp4a(0x01010101, v.y, __dp4a(0x01010101, v.x, s));
                }
                a[32].y = __float_as_int(__int_as_float(a[32].x) * static_cast<float>(s));
            }
            __syncthreads();
        }

#pragma unroll
        for (int j = 0; j < cols; ++j) {
            const int tk = token + j * groups;
            const int2* act = &tile[slot][tk][b];
            int dot = 0;
            if constexpr (F == Q::Q6K) {
                int d0 = 0, d1 = 0;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int2 a = act[8 * i], c = act[8 * i + 16];
                    d0 = __dp4a(q[2 * i + 1], a.y, __dp4a(q[2 * i], a.x, d0));
                    d1 = __dp4a(q[2 * i + 5], c.y, __dp4a(q[2 * i + 4], c.x, d1));
                }
                dot = d0 * scale[0] + d1 * scale[1];
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int2 a = act[8 * i];
                    dot = __dp4a(q[2 * i + 1], a.y, __dp4a(q[2 * i], a.x, dot));
                }
            }
            if constexpr (biased) {
                const int2 d8 = act[32];
                sums[j] = fmaf(dscale * __int_as_float(d8.x), static_cast<float>(dot), fmaf(bias, __int_as_float(d8.y), sums[j]));
            } else {
                sums[j] = fmaf(dscale * __int_as_float(act[32].x), static_cast<float>(dot), sums[j]);
            }
        }
    }

#pragma unroll
    for (int j = 0; j < cols; ++j) {
        float sum = sums[j];
#pragma unroll
        for (int delta = 4; delta; delta >>= 1) sum += __shfl_down_sync(mask, sum, delta);
        const int t = token + j * groups;
        if (b == 0 && valid && t < T) y[static_cast<size_t>(t) * N + row] = sum;
    }
#else
    (void)weights; (void)x; (void)y; (void)chunks; (void)N; (void)T;
#endif
}

template <Q F, int Tokens>
inline void launch_tile(const uint8_t* w, const int* x, float* y, int K, int N, int T, bool narrow, cudaStream_t stream) {
    const unsigned n = static_cast<unsigned>(N);
    if constexpr (Tokens >= 4) {
        if (narrow) {
            k_p40_t16<F, Tokens, true><<<(n + 7) / 8, 256, 0, stream>>>(w, x, y, K / 256, N, T);
            return;
        }
    }
    k_p40_t16<F, Tokens, false><<<(n + 31) / 32, 256, 0, stream>>>(w, x, y, K / 256, N, T);
}

template <Q F>
inline void launch_format(const uint8_t* w, const int* x0, float* y, int K, int N, int T, bool narrow, cudaStream_t stream) {
    for (int t0 = 0; t0 < T; t0 += 16) {
        const int n = T - t0 < 16 ? T - t0 : 16;
        const int* x = x0 + static_cast<size_t>(t0) * (K / 32) * 9;
        float* yt = y + static_cast<size_t>(t0) * N;
        if (n == 1) launch_tile<F, 1>(w, x, yt, K, N, n, narrow, stream);
        else if (n <= 4) launch_tile<F, 4>(w, x, yt, K, N, n, narrow, stream);
        else if (n <= 8) launch_tile<F, 8>(w, x, yt, K, N, n, narrow, stream);
        else launch_tile<F, 16>(w, x, yt, K, N, n, narrow, stream);
    }
}

// Any T, in slices of 16.  narrow: -1 = by N.  false = not a format or shape of this kernel; nothing is written.
inline bool launch(int qtype, const void* weights, const void* x_q8_1, float* y, int K, int N, int T,
                   cudaStream_t stream, int narrow = -1) {
    if ((K & 255) != 0 || K <= 0 || N <= 0 || T < 1 || !weights || !x_q8_1 || !y) return false;
    if ((reinterpret_cast<std::uintptr_t>(weights) & 15u) || (reinterpret_cast<std::uintptr_t>(x_q8_1) & 3u)) return false;
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const int*>(x_q8_1);
    const bool nr = narrow < 0 ? N <= 1024 : narrow != 0;
    switch (qtype) {
        case 8:  launch_format<Q::Q80>(w, x, y, K, N, T, nr, stream); return true;
        case 12: launch_format<Q::Q4K>(w, x, y, K, N, T, nr, stream); return true;
        case 13: launch_format<Q::Q5K>(w, x, y, K, N, T, nr, stream); return true;
        case 14: launch_format<Q::Q6K>(w, x, y, K, N, T, nr, stream); return true;
        default: return false;
    }
}

}  // namespace strata::glimmer::p40
