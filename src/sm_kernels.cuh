#pragma once

#include "common.cuh"
#include <chrono>
#include <string>
#include <vector>

namespace sm_storm {

// ---------------------------------------------------------------------------
// Kernel 1: k_high_reg_dfs
// Profile: 128 threads/block, 3 blocks/SM, ~160-168 regs/thread, 10.7 KB SMEM.
// Stresses upper register-file banks (>128 regs/thread), dense LOP3 bit-plane
// mixing, early-exit divergent warp branches, and dual-run SDC self-check.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t step_planes57(uint32_t g[31], uint32_t h[26], uint32_t kmask) {
    const uint32_t t0 = lop3_u32<0x96>(g[0], g[7], h[3]);
    const uint32_t t1 = lop3_u32<0x6a>(g[14], g[21], h[11]);
    const uint32_t t2 = lop3_u32<0xca>(g[28], h[19], kmask);
    const uint32_t fb = lop3_u32<0x96>(t0, t1, t2);
    const uint32_t hfb = lop3_u32<0x78>(g[5], h[25], lop3_u32<0x87>(h[22], h[24], h[21]));

    const uint32_t g0 = g[0];
#pragma unroll
    for (int i = 0; i < 30; ++i) {
        g[i] = g[i + 1] ^ (((i & 3) == 1) ? g0 : 0u);
    }
    g[30] = fb;

    const uint32_t h0 = h[0];
#pragma unroll
    for (int i = 0; i < 25; ++i) {
        h[i] = h[i + 1] ^ (((i & 3) == 2) ? h0 : 0u);
    }
    h[25] = hfb ^ g[12];
    return lop3_u32<0x96>(g[3], g[17], h[9]) ^ lop3_u32<0x6a>(g[24], h[18], h[23]);
}

__device__ __forceinline__ uint32_t execute_dfs_pass(const uint32_t base_g[31],
                                                     const uint32_t base_h[26],
                                                     const uint32_t* s_tree,
                                                     uint32_t tid,
                                                     uint32_t dfs_steps) {
    uint32_t g[31];
    uint32_t h[26];
#pragma unroll
    for (int i = 0; i < 31; ++i) {
        g[i] = base_g[i];
    }
#pragma unroll
    for (int i = 0; i < 26; ++i) {
        h[i] = base_h[i];
    }
    uint32_t acc = 0u;
    for (uint32_t leaf = 0u; leaf < dfs_steps; ++leaf) {
        const uint32_t km = (leaf & 1u) ? ~0u : 0u;
        uint32_t mask = ~0u;
#pragma unroll
        for (int st = 0; st < 8; ++st) {
            const uint32_t out_bit =
                step_planes57(g, h, km ^ (static_cast<uint32_t>(st) * 0x55aa55aau));
            mask &= ~(out_bit ^ s_tree[(st * 131 + static_cast<int>(tid)) % 2688]);
            if ((st == 4) && (mask == 0u)) {
                break;
            }
        }
        acc = lop3_u32<0x96>(acc, g[leaf % 31u], h[leaf % 26u]) ^ mask;
#pragma unroll
        for (int i = 0; i < 31; ++i) {
            g[i] = base_g[i] ^ ((leaf & (1u << (i & 7))) ? 0xffffffffu : 0u);
        }
#pragma unroll
        for (int i = 0; i < 26; ++i) {
            h[i] = base_h[i] ^ ((leaf & (1u << ((i + 3) & 7))) ? 0xaaaaaaaau : 0u);
        }
    }
    return acc;
}

__global__ __launch_bounds__(128, 3)
void k_high_reg_dfs(const uint32_t* __restrict__ in_data,
                    uint32_t in_words,
                    uint32_t seed,
                    uint32_t dfs_steps,
                    uint32_t* __restrict__ out_buf,
                    SdcReport* rep) {
    __shared__ uint32_t s_tree[2688];  // 10,752 B
    const uint32_t tid = threadIdx.x;
    const uint32_t bid = blockIdx.x;
    const uint32_t smid = get_smid();

    const uint32_t base = (bid * 2688u) % (in_words - 2688u);
    for (int i = static_cast<int>(tid); i < 2688; i += 128) {
        s_tree[i] = in_data[base + static_cast<uint32_t>(i)];
    }
    __syncthreads();

    uint32_t base_g[31];
    uint32_t base_h[26];

#pragma unroll
    for (int i = 0; i < 31; ++i) {
        base_g[i] = s_tree[(tid * 17u + static_cast<uint32_t>(i) * 31u) % 2688u] ^
                    seed ^ (static_cast<uint32_t>(i) * 0x9e3779b9u);
    }
#pragma unroll
    for (int i = 0; i < 26; ++i) {
        base_h[i] = s_tree[(tid * 23u + static_cast<uint32_t>(i) * 41u + 512u) % 2688u] ^
                    (seed * 0x85ebca6bu) ^ (static_cast<uint32_t>(i) * 0x27d4eb2du);
    }

    const uint32_t acc1 = execute_dfs_pass(base_g, base_h, s_tree, tid, dfs_steps);
    const uint32_t acc2 = execute_dfs_pass(base_g, base_h, s_tree, tid, dfs_steps);
    if (acc1 != acc2) {
        record_sdc(rep, smid, bid, tid, acc1, acc2);
    }
    out_buf[bid * 128u + tid] = acc1;
}

// ---------------------------------------------------------------------------
// Kernel 2: k_reg128_smem36k
// Profile: 256 threads/block, 2 blocks/SM, 128 regs/thread (100% RF),
// 36,864 B SMEM (73.7 KB/SM) + 32 KB read-only global LUT via L1/TEX (__ldg).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void k_reg128_smem36k(const uint32_t* __restrict__ ro_lut8k,
                      const uint32_t* __restrict__ in_data,
                      uint32_t in_words,
                      uint32_t seed,
                      uint32_t rounds,
                      uint32_t* __restrict__ out_buf,
                      SdcReport* rep) {
    __shared__ uint32_t s_stage[9216];  // 36,864 B
    const uint32_t tid = threadIdx.x;
    const uint32_t bid = blockIdx.x;
    const uint32_t smid = get_smid();

    const uint32_t base = (bid * 4096u) % (in_words - 9216u);
    for (int i = static_cast<int>(tid); i < 9216; i += 256) {
        s_stage[i] = in_data[base + static_cast<uint32_t>(i)];
    }
    __syncthreads();

    uint32_t reg[48];
#pragma unroll
    for (int i = 0; i < 48; ++i) {
        const uint32_t raw = s_stage[(tid * 36u + static_cast<uint32_t>(i)) % 9216u];
        reg[i] = raw ^ __ldg(&ro_lut8k[(raw ^ seed ^ static_cast<uint32_t>(i)) & 8191u]);
    }

    uint32_t acc = 0u;
    for (uint32_t r = 0u; r < rounds; ++r) {
#pragma unroll
        for (int i = 0; i < 48; ++i) {
            const uint32_t idx = (reg[i] ^ reg[(i + 17) % 48] ^ r) & 8191u;
            const uint32_t lv = __ldg(&ro_lut8k[idx]);
            const uint32_t sv = s_stage[(idx + tid) % 9216u];
            reg[i] = lop3_u32<0x96>(reg[i], lv, sv) ^ rotl32(reg[(i + 7) % 48], 9u);
        }
        acc ^= reg[r % 48u];
    }

    s_stage[tid] = acc;
    __syncthreads();
    const uint32_t chk = __ldg(&ro_lut8k[tid & 8191u]);
    const uint32_t exp_chk = (tid * 0x9e3779b9u) ^ 0x5a5aa5a5u;
    if (chk != exp_chk) {
        record_sdc(rep, smid, bid, tid, exp_chk, chk);
    }
    if (s_stage[tid] != acc) {
        record_sdc(rep, smid, bid, tid, acc, s_stage[tid]);
    }
    out_buf[bid * 256u + tid] = acc;
}

// ---------------------------------------------------------------------------
// Kernel 3: k_smem100k_queue
// Profile: 256 threads/block, 3 blocks/SM, 33,792 B SMEM (101,376 B = 99.0 KB
// out of 100 KB MaxShared carveout) + warp ballot + indirect SMEM LUT + LOP3.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 3)
void k_smem100k_queue(const uint32_t* __restrict__ in_data,
                      uint32_t in_words,
                      uint32_t seed,
                      uint32_t rounds,
                      uint32_t* __restrict__ out_buf,
                      SdcReport* rep) {
    __shared__ uint32_t q_a[4096];
    __shared__ uint32_t q_b[4096];
    __shared__ uint32_t s_lut[256];  // Total static SMEM: 33,792 B
    const uint32_t tid = threadIdx.x;
    const uint32_t bid = blockIdx.x;
    const uint32_t smid = get_smid();
    const uint32_t lane = tid & 31u;

    const uint32_t expected_lut = (tid * 0x27d4eb2du) ^ seed;
    s_lut[tid] = expected_lut;
    const uint32_t base = (bid * 4096u) % (in_words - 4096u);
    for (int i = static_cast<int>(tid); i < 4096; i += 256) {
        const uint32_t v = in_data[base + static_cast<uint32_t>(i)];
        q_a[i] = v;
        q_b[i] = ~v;
    }
    __syncthreads();

    uint32_t acc = 0u;
    for (uint32_t r = 0u; r < rounds; ++r) {
        const uint32_t* src = (r & 1u) ? q_b : q_a;
        uint32_t* dst = (r & 1u) ? q_a : q_b;
        for (int i = static_cast<int>(tid); i < 4096; i += 256) {
            const uint32_t v = src[i];
            const uint32_t lut = s_lut[(v ^ r) & 255u];
            const uint32_t nv = lop3_u32<0x6a>(v, rotl32(v, 7u), lut) ^ __popc(v ^ seed);
            const uint32_t keep = nv & 1u;
            const uint32_t m = __ballot_sync(0xffffffffu, keep != 0u);
            const uint32_t off = __popc(m & ((1u << lane) - 1u));
            dst[(static_cast<uint32_t>(i) ^ (off * 17u)) & 4095u] = nv;
            acc ^= nv;
        }
        __syncthreads();
    }
    if (s_lut[tid] != expected_lut) {
        record_sdc(rep, smid, bid, tid, expected_lut, s_lut[tid]);
    }
    out_buf[bid * 256u + tid] = acc;
}

// ---------------------------------------------------------------------------
// Kernel 4: k_icache_branch
// Large unrolled multi-way state machine stressing L0/L1 instruction cache,
// warp reconvergence, and PC fetch units with dual-run SDC check.
// ---------------------------------------------------------------------------
#define SM_STORM_IC_STEP(a, b, c, d, C0, C1) \
    do {                                     \
        a = lop3_u32<0x96>(a, b, C0);        \
        b = rotl32(b ^ c, 7u) + C1;          \
        c = lop3_u32<0x6a>(c, d, a);         \
        d = rotl32(d ^ a, 13u) ^ b;          \
    } while (0)

#define SM_STORM_IC_BLK8(a, b, c, d, K)                        \
    SM_STORM_IC_STEP(a, b, c, d, (K + 0x11111111u), 0x01u);    \
    SM_STORM_IC_STEP(b, c, d, a, (K + 0x22222222u), 0x03u);    \
    SM_STORM_IC_STEP(c, d, a, b, (K + 0x33333333u), 0x07u);    \
    SM_STORM_IC_STEP(d, a, b, c, (K + 0x44444444u), 0x0fu);    \
    SM_STORM_IC_STEP(a, c, b, d, (K + 0x55555555u), 0x1fu);    \
    SM_STORM_IC_STEP(b, d, a, c, (K + 0x66666666u), 0x3fu);    \
    SM_STORM_IC_STEP(c, a, d, b, (K + 0x77777777u), 0x7fu);    \
    SM_STORM_IC_STEP(d, b, c, a, (K + 0x88888888u), 0xffu)

__device__ __noinline__ uint32_t icache_state_machine(uint32_t x, uint32_t y, uint32_t iters) {
    uint32_t a = x ^ 0x243f6a88u;
    uint32_t b = y ^ 0x85a308d3u;
    uint32_t c = (x + y) ^ 0x13198a2eu;
    uint32_t d = (x ^ (y << 5)) ^ 0x03707344u;
    uint32_t st = (x ^ y) & 15u;

    for (uint32_t it = 0u; it < iters; ++it) {
        switch (st) {
            case 0:  SM_STORM_IC_BLK8(a, b, c, d, 0x10000001u); st = (a ^ it) & 15u; break;
            case 1:  SM_STORM_IC_BLK8(a, b, c, d, 0x20000003u); st = (b ^ it) & 15u; break;
            case 2:  SM_STORM_IC_BLK8(a, b, c, d, 0x30000005u); st = (c ^ it) & 15u; break;
            case 3:  SM_STORM_IC_BLK8(a, b, c, d, 0x40000007u); st = (d ^ it) & 15u; break;
            case 4:  SM_STORM_IC_BLK8(a, b, c, d, 0x50000009u); st = ((a >> 4) ^ it) & 15u; break;
            case 5:  SM_STORM_IC_BLK8(a, b, c, d, 0x6000000bu); st = ((b >> 4) ^ it) & 15u; break;
            case 6:  SM_STORM_IC_BLK8(a, b, c, d, 0x7000000du); st = ((c >> 4) ^ it) & 15u; break;
            case 7:  SM_STORM_IC_BLK8(a, b, c, d, 0x8000000fu); st = ((d >> 4) ^ it) & 15u; break;
            case 8:  SM_STORM_IC_BLK8(a, b, c, d, 0x90000011u); st = ((a >> 8) ^ it) & 15u; break;
            case 9:  SM_STORM_IC_BLK8(a, b, c, d, 0xa0000013u); st = ((b >> 8) ^ it) & 15u; break;
            case 10: SM_STORM_IC_BLK8(a, b, c, d, 0xb0000015u); st = ((c >> 8) ^ it) & 15u; break;
            case 11: SM_STORM_IC_BLK8(a, b, c, d, 0xc0000017u); st = ((d >> 8) ^ it) & 15u; break;
            case 12: SM_STORM_IC_BLK8(a, b, c, d, 0xd0000019u); st = ((a >> 12) ^ it) & 15u; break;
            case 13: SM_STORM_IC_BLK8(a, b, c, d, 0xe000001bu); st = ((b >> 12) ^ it) & 15u; break;
            case 14: SM_STORM_IC_BLK8(a, b, c, d, 0xf000001du); st = ((c >> 12) ^ it) & 15u; break;
            default: SM_STORM_IC_BLK8(a, b, c, d, 0x01234567u); st = ((d >> 12) ^ it) & 15u; break;
        }
        if ((a & 3u) == 1u) {
            SM_STORM_IC_BLK8(a, b, c, d, 0x31415926u);
        } else if ((b & 3u) == 2u) {
            SM_STORM_IC_BLK8(b, c, d, a, 0x27182818u);
        }
    }
    return a ^ b ^ c ^ d;
}

__global__ __launch_bounds__(256, 2)
void k_icache_branch(uint32_t seed,
                     uint32_t iters,
                     uint32_t* __restrict__ out_buf,
                     SdcReport* rep) {
    const uint32_t tid = threadIdx.x;
    const uint32_t bid = blockIdx.x;
    const uint32_t smid = get_smid();
    const uint32_t x = seed ^ (bid * 0x9e3779b9u) ^ (tid * 0x85ebca6bu);
    const uint32_t y = (seed * 0xc2b2ae35u) ^ (bid * 0x27d4eb2du) ^ (tid * 0x165667b1u);
    const uint32_t r1 = icache_state_machine(x, y, iters);
    const uint32_t r2 = icache_state_machine(x, y, iters);
    if (r1 != r2) {
        record_sdc(rep, smid, bid, tid, r1, r2);
    }
    out_buf[bid * 256u + tid] = r1;
}

// ---------------------------------------------------------------------------
// Kernel 5: k_gmem_scatter_tex
// 128 threads/block x 3 blk/SM, 33,792 B SMEM tile-binned 128-bit uint4 flush
// with global L1/TEX checksum readback verification.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 3)
void k_gmem_scatter_tex(uint32_t seed,
                        uint4* __restrict__ dst_buf,
                        uint32_t buf_vec4s,
                        uint32_t passes,
                        uint32_t* __restrict__ out_buf,
                        SdcReport* rep) {
    constexpr int kTileBuckets = 256;
    constexpr int kTileCap = 8;
    __shared__ uint4 s_tile[kTileBuckets * kTileCap];  // 32,768 B
    __shared__ uint32_t s_cnt[kTileBuckets];           // 1,024 B (total 33,792 B)

    const uint32_t tid = threadIdx.x;
    const uint32_t bid = blockIdx.x;
    const uint32_t smid = get_smid();
    const uint32_t region_size = buf_vec4s / gridDim.x;
    const uint32_t region_base = bid * region_size;

    uint32_t acc = 0u;
    for (uint32_t pass = 0u; pass < passes; ++pass) {
        for (int b = static_cast<int>(tid); b < kTileBuckets; b += 128) {
            s_cnt[b] = 0u;
        }
        __syncthreads();

        for (int k = 0; k < 12; ++k) {
            const uint32_t v0 = lop3_u32<0x96>(seed ^ pass, bid * 131u + tid, static_cast<uint32_t>(k) * 0x9e3779b9u);
            const uint32_t v1 = rotl32(v0 ^ 0xa5a55a5au, 11u);
            const uint32_t v2 = lop3_u32<0x6a>(v0, v1, tid ^ pass);
            const uint32_t v3 = v0 ^ v1 ^ v2 ^ 0x55aa33ccu;
            const uint32_t bkt = (v0 ^ (v1 >> 8)) & (kTileBuckets - 1u);
            const uint32_t slot = atomicAdd(&s_cnt[bkt], 1u);
            if (slot < static_cast<uint32_t>(kTileCap)) {
                s_tile[bkt * kTileCap + slot] = make_uint4(v0, v1, v2, v3);
            }
        }
        __syncthreads();

        for (int i = static_cast<int>(tid); i < kTileBuckets * kTileCap; i += 128) {
            const int bkt = i / kTileCap;
            const int slot = i % kTileCap;
            if (static_cast<uint32_t>(slot) < s_cnt[bkt]) {
                const uint4 v = s_tile[i];
                const uint32_t dst_idx = region_base + (static_cast<uint32_t>(i) % region_size);
                dst_buf[dst_idx] = v;
                acc ^= v.x ^ v.y ^ v.z ^ v.w;
            }
        }
        __syncthreads();

        for (int i = static_cast<int>(tid); i < kTileBuckets * kTileCap; i += 128) {
            const int bkt = i / kTileCap;
            const int slot = i % kTileCap;
            if (static_cast<uint32_t>(slot) < s_cnt[bkt]) {
                const uint32_t dst_idx = region_base + (static_cast<uint32_t>(i) % region_size);
                const uint4 r = dst_buf[dst_idx];
                const uint32_t exp_w = r.x ^ r.y ^ r.z ^ 0x55aa33ccu;
                if (r.w != exp_w) {
                    record_sdc(rep, smid, bid, tid, exp_w, r.w, static_cast<uint64_t>(dst_idx) * 16ULL);
                }
            }
        }
        __syncthreads();
    }
    out_buf[bid * 128u + tid] = acc;
}

struct SmTestSummary {
    std::string mode;
    int device_id = 0;
    int sm_count = 0;
    int streams = 0;
    int completed_loops = 0;
    double elapsed_seconds = 0.0;
    SdcReport sdc{};
    int cuda_error = 0;
};

inline int run_sm_suite(int device_id,
                        const std::string& mode,
                        int streams,
                        int loops,
                        double target_seconds,
                        SmTestSummary& summary) {
    summary = SmTestSummary{};
    summary.mode = mode;
    summary.device_id = device_id;
    summary.streams = streams;

    cudaDeviceProp prop{};
    SM_STORM_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    summary.sm_count = prop.multiProcessorCount;

    const int grid = (prop.multiProcessorCount * 6 > 1024) ? (prop.multiProcessorCount * 6) : 1024;
    const uint32_t in_words = 16u * 1024u * 1024u;  // 64 MiB per stream
    const uint32_t vec4_words = static_cast<uint32_t>(grid) * 2048u;  // >= 32 MiB per stream

    SM_STORM_CUDA_CHECK(try_prefer_max_shared(k_high_reg_dfs));
    SM_STORM_CUDA_CHECK(try_prefer_max_shared(k_reg128_smem36k));
    SM_STORM_CUDA_CHECK(try_prefer_max_shared(k_smem100k_queue));
    SM_STORM_CUDA_CHECK(try_prefer_max_shared(k_gmem_scatter_tex));

    std::vector<uint32_t> h_lut(8192u);
    for (uint32_t i = 0u; i < 8192u; ++i) {
        h_lut[i] = (i * 0x9e3779b9u) ^ 0x5a5aa5a5u;
    }
    uint32_t* d_lut = nullptr;
    SM_STORM_CUDA_CHECK(cudaMalloc(&d_lut, h_lut.size() * sizeof(uint32_t)));
    SM_STORM_CUDA_CHECK(cudaMemcpy(d_lut, h_lut.data(), h_lut.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    std::vector<uint32_t> h_seed(1024u * 1024u);
    for (uint32_t i = 0u; i < h_seed.size(); ++i) {
        h_seed[i] = (i * 0x85ebca6bu) ^ 0x13579bdfu;
    }

    const bool need_scatter = (mode == "gmem_scatter" || mode == "storm" || mode == "storm_full");
    std::vector<cudaStream_t> st(static_cast<size_t>(streams));
    std::vector<uint32_t*> d_in(static_cast<size_t>(streams), nullptr);
    std::vector<uint32_t*> d_out(static_cast<size_t>(streams), nullptr);
    std::vector<uint4*> d_vec4(static_cast<size_t>(streams), nullptr);

    SdcReport* d_rep = nullptr;
    SM_STORM_CUDA_CHECK(cudaMalloc(&d_rep, sizeof(SdcReport)));
    SM_STORM_CUDA_CHECK(cudaMemset(d_rep, 0, sizeof(SdcReport)));

    for (int s = 0; s < streams; ++s) {
        const size_t idx = static_cast<size_t>(s);
        SM_STORM_CUDA_CHECK(cudaStreamCreate(&st[idx]));
        SM_STORM_CUDA_CHECK(cudaMalloc(&d_in[idx], static_cast<size_t>(in_words) * sizeof(uint32_t)));
        SM_STORM_CUDA_CHECK(cudaMalloc(&d_out[idx], static_cast<size_t>(grid) * 256u * sizeof(uint32_t)));
        if (need_scatter) {
            SM_STORM_CUDA_CHECK(cudaMalloc(&d_vec4[idx], static_cast<size_t>(vec4_words) * sizeof(uint4)));
        }
        for (size_t off = 0; off < in_words; off += h_seed.size()) {
            SM_STORM_CUDA_CHECK(cudaMemcpyAsync(d_in[idx] + off, h_seed.data(),
                                                h_seed.size() * sizeof(uint32_t),
                                                cudaMemcpyHostToDevice, st[idx]));
        }
    }
    SM_STORM_CUDA_CHECK(cudaDeviceSynchronize());

    const auto t0 = std::chrono::steady_clock::now();
    int completed = 0;
    int err_code = 0;
    const int batch_loops = (target_seconds > 0.0) ? 10 : loops;

    while (true) {
        for (int lp = 0; lp < batch_loops; ++lp) {
            const uint32_t iter_id = static_cast<uint32_t>(completed + lp);
            for (int s = 0; s < streams; ++s) {
                const size_t idx = static_cast<size_t>(s);
                const uint32_t seed = 0x20261210u ^ (iter_id * 0x9e3779b9u) ^ (static_cast<uint32_t>(s) * 0x7f4a7c15u);
                if (mode == "high_reg") {
                    k_high_reg_dfs<<<grid, 128, 0, st[idx]>>>(d_in[idx], in_words, seed, 64u, d_out[idx], d_rep);
                } else if (mode == "reg128_smem36k") {
                    k_reg128_smem36k<<<grid, 256, 0, st[idx]>>>(d_lut, d_in[idx], in_words, seed, 24u, d_out[idx], d_rep);
                } else if (mode == "smem100k") {
                    k_smem100k_queue<<<grid, 256, 0, st[idx]>>>(d_in[idx], in_words, seed, 24u, d_out[idx], d_rep);
                } else if (mode == "icache") {
                    k_icache_branch<<<grid, 256, 0, st[idx]>>>(seed, 128u, d_out[idx], d_rep);
                } else if (mode == "gmem_scatter") {
                    k_gmem_scatter_tex<<<grid, 128, 0, st[idx]>>>(seed, d_vec4[idx], vec4_words, 16u, d_out[idx], d_rep);
                } else if (mode == "storm") {
                    // Signature heterogeneous co-resident SM storm: rapidly interleaves
                    // 128-reg/36KB, 99KB-SMEM, and 166-reg/10KB blocks across concurrent streams.
                    k_reg128_smem36k<<<grid, 256, 0, st[idx]>>>(d_lut, d_in[idx], in_words, seed, 16u, d_out[idx], d_rep);
                    k_smem100k_queue<<<grid, 256, 0, st[idx]>>>(d_in[idx], in_words, seed + 1u, 16u, d_out[idx], d_rep);
                    k_high_reg_dfs<<<grid, 128, 0, st[idx]>>>(d_in[idx], in_words, seed + 2u, 48u, d_out[idx], d_rep);
                } else if (mode == "storm_full") {
                    k_reg128_smem36k<<<grid, 256, 0, st[idx]>>>(d_lut, d_in[idx], in_words, seed, 12u, d_out[idx], d_rep);
                    k_smem100k_queue<<<grid, 256, 0, st[idx]>>>(d_in[idx], in_words, seed + 1u, 12u, d_out[idx], d_rep);
                    k_high_reg_dfs<<<grid, 128, 0, st[idx]>>>(d_in[idx], in_words, seed + 2u, 36u, d_out[idx], d_rep);
                    k_gmem_scatter_tex<<<grid, 128, 0, st[idx]>>>(seed + 3u, d_vec4[idx], vec4_words, 8u, d_out[idx], d_rep);
                    k_icache_branch<<<grid, 256, 0, st[idx]>>>(seed + 4u, 64u, d_out[idx], d_rep);
                } else {
                    err_code = -1;
                    break;
                }
                cudaError_t lerr = cudaGetLastError();
                if (lerr != cudaSuccess) {
                    err_code = static_cast<int>(lerr);
                    break;
                }
            }
            if (err_code != 0) {
                break;
            }
        }
        if (err_code == 0) {
            for (int s = 0; s < streams; ++s) {
                cudaError_t serr = cudaStreamSynchronize(st[static_cast<size_t>(s)]);
                if (serr != cudaSuccess) {
                    err_code = static_cast<int>(serr);
                    break;
                }
            }
        }
        completed += batch_loops;
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (err_code != 0 || target_seconds <= 0.0 || elapsed >= target_seconds) {
            summary.elapsed_seconds = elapsed;
            break;
        }
    }

    summary.completed_loops = completed;
    summary.cuda_error = err_code;
    if (err_code == 0) {
        SM_STORM_CUDA_CHECK(cudaMemcpy(&summary.sdc, d_rep, sizeof(SdcReport), cudaMemcpyDeviceToHost));
    }

    for (int s = 0; s < streams; ++s) {
        const size_t idx = static_cast<size_t>(s);
        if (d_vec4[idx]) cudaFree(d_vec4[idx]);
        if (d_in[idx]) cudaFree(d_in[idx]);
        if (d_out[idx]) cudaFree(d_out[idx]);
        cudaStreamDestroy(st[idx]);
    }
    cudaFree(d_lut);
    cudaFree(d_rep);

    if (err_code != 0) {
        return err_code;
    }
    return summary.sdc.mismatch_count == 0u ? 0 : 10;
}

}  // namespace sm_storm
