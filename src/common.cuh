#pragma once

#include <cuda_runtime.h>
#include <cstdarg>
#include <cstdint>
#include <cstdio>

namespace sm_storm {

inline FILE*& global_log_file() {
    static FILE* fp = nullptr;
    return fp;
}

inline void log_vprintf(FILE* stream, const char* fmt, va_list ap) {
    va_list ap_copy;
    va_copy(ap_copy, ap);
    std::vfprintf(stream, fmt, ap);
    std::fflush(stream);
    if (FILE* lf = global_log_file(); lf != nullptr) {
        std::vfprintf(lf, fmt, ap_copy);
        std::fflush(lf);
    }
    va_end(ap_copy);
}

inline void log_out(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    log_vprintf(stdout, fmt, ap);
    va_end(ap);
}

inline void log_err(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    log_vprintf(stderr, fmt, ap);
    va_end(ap);
}

#define SM_STORM_CUDA_CHECK(call)                                                                  \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            ::sm_storm::log_err("CUDA_ERROR %s:%d %s -> %d (%s)\n", __FILE__, __LINE__, #call,     \
                                static_cast<int>(err__), cudaGetErrorString(err__));               \
            return static_cast<int>(err__);                                                        \
        }                                                                                          \
    } while (0)

__device__ __forceinline__ uint32_t get_smid() {
    uint32_t smid = 0u;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    return smid;
}

template <int IMM>
__device__ __forceinline__ uint32_t lop3_u32(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 500)
    uint32_t r = 0u;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(r) : "r"(a), "r"(b), "r"(c), "n"(IMM));
    return r;
#else
    if constexpr (IMM == 0x96) {
        return a ^ b ^ c;
    } else if constexpr (IMM == 0x6a) {
        return a ^ (b & c);
    } else if constexpr (IMM == 0xca) {
        return (a & b) | (~a & c);
    } else if constexpr (IMM == 0x78) {
        return a ^ (b | c);
    } else if constexpr (IMM == 0x87) {
        return ~(a ^ (b | c));
    } else {
        return a ^ b ^ c;
    }
#endif
}

__device__ __forceinline__ uint32_t rotl32(uint32_t x, uint32_t n) {
    return (x << n) | (x >> (32u - n));
}

struct SdcReport {
    uint32_t mismatch_count;
    uint32_t first_smid;
    uint32_t first_block;
    uint32_t first_lane;
    uint32_t expected_val;
    uint32_t observed_val;
    uint64_t first_offset;
};

__device__ __forceinline__ void record_sdc(SdcReport* rep,
                                           uint32_t smid,
                                           uint32_t blk,
                                           uint32_t lane,
                                           uint32_t expected_v,
                                           uint32_t observed_v,
                                           uint64_t offset = 0ULL) {
    if (atomicAdd(&rep->mismatch_count, 1u) == 0u) {
        rep->first_smid = smid;
        rep->first_block = blk;
        rep->first_lane = lane;
        rep->expected_val = expected_v;
        rep->observed_val = observed_v;
        rep->first_offset = offset;
    }
}

template <typename KernelFunc>
inline cudaError_t try_prefer_max_shared(KernelFunc fn) {
    cudaError_t err = cudaFuncSetAttribute(
        fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (err == cudaErrorNotSupported) {
        return cudaSuccess;
    }
    return err;
}

}  // namespace sm_storm
