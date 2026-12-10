#pragma once

#include "common.cuh"
#include <chrono>
#include <cstdint>
#include <string>

namespace sm_storm {

__device__ __forceinline__ uint32_t vram_pattern_word(uint64_t idx, uint32_t pattern_id, uint32_t seed) {
    switch (pattern_id) {
        case 0:  return 0x55555555u;
        case 1:  return 0xAAAAAAAAu;
        case 2:  return static_cast<uint32_t>(idx ^ (idx >> 32)) ^ seed;
        case 3:  return ~(static_cast<uint32_t>(idx ^ (idx >> 32)) ^ seed);
        default: {
            const uint32_t lo = static_cast<uint32_t>(idx);
            const uint32_t hi = static_cast<uint32_t>(idx >> 32);
            return lop3_u32<0x96>(lo * 0x9e3779b9u, rotl32(hi ^ seed, 13u), 0x85ebca6bu ^ (pattern_id * 0x27d4eb2du));
        }
    }
}

__global__ void k_vram_write(uint4* __restrict__ buf, uint64_t vec4_count, uint32_t pattern_id, uint32_t seed) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < vec4_count; i += stride) {
        const uint64_t base = i * 4ULL;
        const uint32_t w0 = vram_pattern_word(base + 0ULL, pattern_id, seed);
        const uint32_t w1 = vram_pattern_word(base + 1ULL, pattern_id, seed);
        const uint32_t w2 = vram_pattern_word(base + 2ULL, pattern_id, seed);
        const uint32_t w3 = vram_pattern_word(base + 3ULL, pattern_id, seed);
        buf[i] = make_uint4(w0, w1, w2, w3);
    }
}

__global__ void k_vram_verify(const uint4* __restrict__ buf,
                              uint64_t vec4_count,
                              uint32_t pattern_id,
                              uint32_t seed,
                              SdcReport* rep) {
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint32_t smid = get_smid();
    for (uint64_t i = tid; i < vec4_count; i += stride) {
        const uint4 v = buf[i];
        const uint64_t base = i * 4ULL;
        const uint32_t e0 = vram_pattern_word(base + 0ULL, pattern_id, seed);
        const uint32_t e1 = vram_pattern_word(base + 1ULL, pattern_id, seed);
        const uint32_t e2 = vram_pattern_word(base + 2ULL, pattern_id, seed);
        const uint32_t e3 = vram_pattern_word(base + 3ULL, pattern_id, seed);
        if (v.x != e0) record_sdc(rep, smid, blockIdx.x, threadIdx.x, e0, v.x, (base + 0ULL) * 4ULL);
        if (v.y != e1) record_sdc(rep, smid, blockIdx.x, threadIdx.x, e1, v.y, (base + 1ULL) * 4ULL);
        if (v.z != e2) record_sdc(rep, smid, blockIdx.x, threadIdx.x, e2, v.z, (base + 2ULL) * 4ULL);
        if (v.w != e3) record_sdc(rep, smid, blockIdx.x, threadIdx.x, e3, v.w, (base + 3ULL) * 4ULL);
    }
}

struct VramScanSummary {
    uint64_t tested_bytes = 0;
    int patterns_run = 0;
    double elapsed_seconds = 0.0;
    SdcReport sdc{};
    int cuda_error = 0;
};

inline int run_vram_scan(int device_id, size_t requested_mb, int passes, VramScanSummary& summary) {
    summary = VramScanSummary{};
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    SM_STORM_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

    size_t alloc_bytes = 0;
    if (requested_mb > 0) {
        alloc_bytes = requested_mb * 1024ULL * 1024ULL;
        if (alloc_bytes > (free_bytes * 90ULL) / 100ULL) {
            alloc_bytes = (free_bytes * 85ULL) / 100ULL;
        }
    } else {
        // Default: cover 80% of currently free VRAM (leaving safe headroom for display/driver)
        alloc_bytes = (free_bytes * 80ULL) / 100ULL;
    }
    alloc_bytes &= ~15ULL;  // 16-byte uint4 alignment
    if (alloc_bytes < (16ULL << 20)) {
        std::fprintf(stderr, "Insufficient free VRAM for scan (free=%zu B)\n", free_bytes);
        return -2;
    }

    uint4* d_buf = nullptr;
    SdcReport* d_rep = nullptr;
    SM_STORM_CUDA_CHECK(cudaMalloc(&d_buf, alloc_bytes));
    SM_STORM_CUDA_CHECK(cudaMalloc(&d_rep, sizeof(SdcReport)));
    SM_STORM_CUDA_CHECK(cudaMemset(d_rep, 0, sizeof(SdcReport)));

    cudaDeviceProp prop{};
    SM_STORM_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    const int grid = prop.multiProcessorCount * 8;
    const uint64_t vec4_count = alloc_bytes / sizeof(uint4);

    const auto t0 = std::chrono::steady_clock::now();
    int err_code = 0;
    int total_patterns = 0;

    for (int pass = 0; pass < passes && err_code == 0; ++pass) {
        const uint32_t seed = 0x517cc1b7u ^ (static_cast<uint32_t>(pass) * 0x9e3779b9u);
        for (uint32_t pat = 0u; pat < 5u; ++pat) {
            k_vram_write<<<grid, 256>>>(d_buf, vec4_count, pat, seed);
            k_vram_verify<<<grid, 256>>>(d_buf, vec4_count, pat, seed, d_rep);
            cudaError_t serr = cudaDeviceSynchronize();
            if (serr != cudaSuccess) {
                err_code = static_cast<int>(serr);
                break;
            }
            ++total_patterns;
        }
    }

    summary.tested_bytes = alloc_bytes;
    summary.patterns_run = total_patterns;
    summary.elapsed_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    summary.cuda_error = err_code;

    if (err_code == 0) {
        SM_STORM_CUDA_CHECK(cudaMemcpy(&summary.sdc, d_rep, sizeof(SdcReport), cudaMemcpyDeviceToHost));
    }

    cudaFree(d_buf);
    cudaFree(d_rep);

    if (err_code != 0) {
        return err_code;
    }
    return summary.sdc.mismatch_count == 0u ? 0 : 10;
}

}  // namespace sm_storm
