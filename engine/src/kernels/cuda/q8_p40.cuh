// q8_p40.cuh - the dense Q8_0 GEMV of 1..4 columns for Pascal GP102 (Tesla P40, sm_61).  Included by native_mmvq.cu.
//
// The GGUF's 34-byte blocks leave every weight int 2-byte aligned, so the generic kernel issues five 16-bit loads a
// thread for 8 weights.  A warp owns 8 consecutive blocks = 272 bytes: here it reads them as 34 aligned 8-byte words
// (one a lane, two more on lanes 30 and 31) and each lane takes its bytes with shuffles.  Four rows a block, and each
// warp reduces one of them.
//
// Bitwise native_small_mmvq_kernel / native_mmvq_multi_kernel<SmallTraits<Q80Block, 8>, NC, 4, 1>: a thread owns the
// same two ints (block tid / 4 + 32 it, ints 2 (tid % 4) and + 1), adds the same products in the same order, and the
// cross-warp sum (warp 0, then 1, 2, 3) and the xor tree are the same.
// n_in a multiple of 256 from 1024 on (every warp's 8 blocks are whole and 8-byte aligned; 2560 leaves warps 2 and 3
// idle in the last round, as in the generic kernel), weights 8-byte aligned.  STRATA_Q8_P40=0 turns it off.
template<int NCOLS, bool PAIR>
__launch_bounds__(WARPS * WARP, 2)
__global__ void q8_p40_kernel(const Q80Block* __restrict__ w1, const Q81Block* __restrict__ x, float* __restrict__ y1,
                              int n_in, int n_out, const Q80Block* __restrict__ w2, float* __restrict__ y2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 610
    (void) w1; (void) x; (void) y1; (void) n_in; (void) n_out; (void) w2; (void) y2;
#else
    constexpr int ROWS = WARPS;
    const Q80Block* w = w1;
    float* y = y1;
    int b = int(blockIdx.x);
    if constexpr (PAIR) {
        const int per = (n_out + ROWS - 1) / ROWS;
        if (b >= per) { b -= per; w = w2; y = y2; }
    }
    const int lane = int(threadIdx.x), warp = int(threadIdx.y);
    const int row0 = ROWS * b, nb = n_in / 32;
    const int kqs = 2 * (lane & 3), bl = lane >> 2;
    // this lane's 8 weight bytes start at 34 bl + 2 + 8 (lane % 4) of the warp's 272; the block's scale at 34 bl
    const int at = 34 * bl + 2 + 4 * kqs, wi = at >> 2, l0 = wi >> 1;
    const bool half_off = (at & 2) != 0, odd = (wi & 1) != 0, tail = l0 >= 30;   // lanes 30, 31: words 32, 33 or own
    const int di = (34 * bl) >> 2, dsh = ((34 * bl) & 2) << 3;
    float tmp[ROWS][NCOLS] = {};
#pragma unroll 1
    for (int it0 = 0; it0 < nb; it0 += 32) {
        const int kb = it0 + 8 * warp;
        if (kb >= nb) break;
        int v0[ROWS], v1[ROWS];
        float d0[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int row = row0 + r < n_out ? row0 + r : n_out - 1;   // past the end: read the last row, write nothing
            const uint2* p = reinterpret_cast<const uint2*>(w + std::size_t(row) * nb + kb);
            const uint2 q = __ldg(p + lane);
            const uint2 e = lane >= 30 ? __ldg(p + lane + 2) : make_uint2(0u, 0u);
            const uint32_t ax = __shfl_sync(0xffffffffu, q.x, l0 & 31), ay = __shfl_sync(0xffffffffu, q.y, l0 & 31);
            const uint32_t bx = __shfl_sync(0xffffffffu, q.x, (l0 + 1) & 31), by = __shfl_sync(0xffffffffu, q.y, (l0 + 1) & 31);
            const uint32_t dx = __shfl_sync(0xffffffffu, q.x, di >> 1), dy = __shfl_sync(0xffffffffu, q.y, di >> 1);
            uint32_t a0 = odd ? ay : ax, a1 = odd ? bx : ay;
            const uint32_t a2 = odd ? by : bx;
            if (tail && lane >= 30) { a0 = e.x; a1 = e.y; }   // block 7 starts on an 8-byte word: lanes 28..31 = words 30..33
            v0[r] = int(half_off ? __funnelshift_r(a0, a1, 16) : a0);
            v1[r] = int(half_off ? __funnelshift_r(a1, a2, 16) : a1);
            d0[r] = __half2float(__ushort_as_half((unsigned short) (((di & 1) ? dy : dx) >> dsh)));
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const Q81Block* xb = x + std::size_t(j) * nb + kb + bl;
            const int2 u = make_int2(reinterpret_cast<const int*>(xb->qs)[kqs], reinterpret_cast<const int*>(xb->qs)[kqs + 1]);
            const float d1 = __low2float(xb->ds);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const int sumi = STRATA_DP4A(v1[r], u.y, STRATA_DP4A(v0[r], u.x, 0));
                tmp[r][j] += d0[r] * d1 * float(sumi);
            }
        }
    }
    __shared__ float part[WARPS][ROWS][NCOLS][WARP];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) part[warp][r][j][lane] = tmp[r][j];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {   // warp r reduces row r
        float s = part[0][warp][j][lane];
#pragma unroll
        for (int l = 1; l < WARPS; ++l) s += part[l][warp][j][lane];
        s = warp_sum(s);
        if (lane == 0 && row0 + warp < n_out) y[std::size_t(j) * n_out + row0 + warp] = s;
    }
#endif
}

int g_q8_p40_force = -1;   // native_mmvq_set_q8_p40 (the bench): 0 / 1 = off / on, -1 = the environment
bool q8_p40_on() {
    static const bool env = [] { const char* v = std::getenv("STRATA_Q8_P40"); return v == nullptr || v[0] != '0'; }();
    if (g_q8_p40_force == 0 || (g_q8_p40_force < 0 && !env)) return false;
    static std::atomic<int> ok[16];   // per device: 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) { (void) cudaGetLastError(); return false; }
    int c = ok[dev].load(std::memory_order_relaxed);
    if (c == 0) {
        int maj = 0, mnr = 0;
        cudaFuncAttributes fa{};
        const bool yes = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                         cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess && maj == 6 && mnr == 1 &&
                         cudaFuncGetAttributes(&fa, q8_p40_kernel<1, false>) == cudaSuccess && fa.ptxVersion == 61;
        if (!yes) (void) cudaGetLastError();
        c = yes ? 2 : 1;
        ok[dev].store(c, std::memory_order_relaxed);
    }
    return c == 2;
}

// one matrix (w2 == nullptr) or two of one shape on one input; false = not this kernel's shape or card
bool q8_p40_launch(const void* w1, const void* w2, const void* xq, float* y1, float* y2, int n_in, int n_out, int ncols, void* stream) {
    if (ncols < 1 || ncols > 4 || n_in < 1024 || n_in % 256 != 0 || n_out <= 0 || !g_multi_exact || !q8_p40_on()) return false;
    if (((reinterpret_cast<uintptr_t>(w1) | reinterpret_cast<uintptr_t>(w2)) & 7u) != 0) return false;
    const auto* a = static_cast<const Q80Block*>(w1);
    const auto* b = static_cast<const Q80Block*>(w2);
    const auto* x = static_cast<const Q81Block*>(xq);
    const auto s = static_cast<cudaStream_t>(stream);
    const unsigned per = unsigned((n_out + WARPS - 1) / WARPS);
    const dim3 threads(WARP, WARPS), grid(b ? 2 * per : per);
    switch (ncols + (b ? 4 : 0)) {
        case 1: q8_p40_kernel<1, false><<<grid, threads, 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
        case 2: q8_p40_kernel<2, false><<<grid, threads, 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
        case 3: q8_p40_kernel<3, false><<<grid, threads, 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
        case 4: q8_p40_kernel<4, false><<<grid, threads, 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
        case 5: q8_p40_kernel<1, true><<<grid, threads, 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
        case 6: q8_p40_kernel<2, true><<<grid, threads, 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
        case 7: q8_p40_kernel<3, true><<<grid, threads, 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
        case 8: q8_p40_kernel<4, true><<<grid, threads, 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
    }
    return true;
}
