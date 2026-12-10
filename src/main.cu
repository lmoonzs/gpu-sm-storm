#include "sm_kernels.cuh"
#include "vram_scanner.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void print_usage(const char* prog) {
    std::printf(
        "gpu-sm-storm v0.1.1 - Per-SM Co-Residency, 100KB SMEM, SDC & VRAM Hardware Diagnostics\n"
        "\n"
        "Usage: %s [options]\n"
        "\n"
        "Options:\n"
        "  --list-devices          List available CUDA devices and exit\n"
        "  --device <id>           CUDA device index (default: 0)\n"
        "  --mode <name>           Test mode (default: all):\n"
        "                            storm          - 8-stream heterogeneous co-resident SM storm (recommended)\n"
        "                            storm_full     - 8-stream storm mixing all 5 SM kernels\n"
        "                            high_reg       - ~166 regs/thread DFS + LOP3 bit-plane test\n"
        "                            reg128_smem36k - 128 regs + 36KB SMEM + RO L1/TEX LUT test\n"
        "                            smem100k       - 99KB/SM MaxShared carveout + warp ballot test\n"
        "                            icache         - Large switch/branch L0/L1 I-Cache & PC test\n"
        "                            gmem_scatter   - 128-bit uint4 coalesced tile scatter & L1/TEX test\n"
        "                            vram           - Multi-pattern VRAM bit-flip scanner\n"
        "                            all            - Run vram + single kernels + storm + storm_full\n"
        "  --streams <n>           Concurrent CUDA streams for SM tests (default: 8)\n"
        "  --loops <n>             Loop iterations per SM mode when --duration is 0 (default: 40)\n"
        "  --duration <sec>        Minimum run duration in seconds per SM mode (default: 0)\n"
        "  --vram-mb <mb>          VRAM scan size in MiB (default: 0 = auto 80%% free VRAM)\n"
        "  --vram-passes <n>       Number of 5-pattern VRAM passes (default: 1)\n"
        "  --json                  Emit machine-readable JSON lines\n"
        "  -h, --help              Show this help message\n",
        prog);
}

int list_devices() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "cudaGetDeviceCount failed: %s\n", cudaGetErrorString(err));
        return static_cast<int>(err);
    }
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, i) != cudaSuccess) {
            continue;
        }
        std::printf("GPU %d: %s | SM %d.%d | SMs=%d | VRAM=%.1f GiB | MaxSMEM/SM=%zu KiB\n",
                    i, p.name, p.major, p.minor, p.multiProcessorCount,
                    static_cast<double>(p.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
                    p.sharedMemPerMultiprocessor / 1024u);
    }
    return 0;
}

void print_sm_summary(const sm_storm::SmTestSummary& s, bool as_json) {
    const char* status = (s.cuda_error != 0) ? "CUDA_ERROR"
                       : (s.sdc.mismatch_count != 0u) ? "SDC_FAIL"
                                                      : "PASS";
    if (as_json) {
        std::printf(
            "{\"kind\":\"sm_test\",\"mode\":\"%s\",\"device\":%d,\"sm_count\":%d,"
            "\"streams\":%d,\"loops\":%d,\"seconds\":%.3f,\"cuda_error\":%d,"
            "\"sdc_mismatches\":%u,\"first_smid\":%u,\"first_block\":%u,\"first_lane\":%u,"
            "\"expected\":\"0x%08x\",\"observed\":\"0x%08x\",\"status\":\"%s\"}\n",
            s.mode.c_str(), s.device_id, s.sm_count, s.streams, s.completed_loops,
            s.elapsed_seconds, s.cuda_error, s.sdc.mismatch_count, s.sdc.first_smid,
            s.sdc.first_block, s.sdc.first_lane, s.sdc.expected_val, s.sdc.observed_val, status);
    } else {
        std::printf("[%-14s] %-10s | %6.3fs | streams=%d loops=%d | sdc=%u",
                    s.mode.c_str(), status, s.elapsed_seconds, s.streams, s.completed_loops,
                    s.sdc.mismatch_count);
        if (s.cuda_error != 0) {
            std::printf(" | cuda_err=%d (%s)", s.cuda_error,
                        cudaGetErrorString(static_cast<cudaError_t>(s.cuda_error)));
        } else if (s.sdc.mismatch_count > 0u) {
            std::printf(" | first_smid=%u expected=0x%08x observed=0x%08x",
                        s.sdc.first_smid, s.sdc.expected_val, s.sdc.observed_val);
        }
        std::printf("\n");
    }
    std::fflush(stdout);
}

void print_vram_summary(const sm_storm::VramScanSummary& s, int device_id, bool as_json) {
    const char* status = (s.cuda_error != 0) ? "CUDA_ERROR"
                       : (s.sdc.mismatch_count != 0u) ? "VRAM_FAIL"
                                                      : "PASS";
    const double gib = static_cast<double>(s.tested_bytes) / (1024.0 * 1024.0 * 1024.0);
    if (as_json) {
        std::printf(
            "{\"kind\":\"vram_scan\",\"mode\":\"vram\",\"device\":%d,\"tested_bytes\":%llu,"
            "\"patterns\":%d,\"seconds\":%.3f,\"cuda_error\":%d,\"bit_mismatches\":%u,"
            "\"first_smid\":%u,\"first_offset\":%llu,\"expected\":\"0x%08x\",\"observed\":\"0x%08x\","
            "\"xor_mask\":\"0x%08x\",\"status\":\"%s\"}\n",
            device_id, static_cast<unsigned long long>(s.tested_bytes), s.patterns_run,
            s.elapsed_seconds, s.cuda_error, s.sdc.mismatch_count, s.sdc.first_smid,
            static_cast<unsigned long long>(s.sdc.first_offset), s.sdc.expected_val,
            s.sdc.observed_val, s.sdc.expected_val ^ s.sdc.observed_val, status);
    } else {
        std::printf("[%-14s] %-10s | %6.3fs | %.2f GiB x %d patterns | mismatches=%u",
                    "vram", status, s.elapsed_seconds, gib, s.patterns_run, s.sdc.mismatch_count);
        if (s.cuda_error != 0) {
            std::printf(" | cuda_err=%d (%s)", s.cuda_error,
                        cudaGetErrorString(static_cast<cudaError_t>(s.cuda_error)));
        } else if (s.sdc.mismatch_count > 0u) {
            std::printf(" | offset=%llu xor=0x%08x",
                        static_cast<unsigned long long>(s.sdc.first_offset),
                        s.sdc.expected_val ^ s.sdc.observed_val);
        }
        std::printf("\n");
    }
    std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
    int device_id = 0;
    std::string mode = "all";
    int streams = 8;
    int loops = 40;
    double duration = 0.0;
    size_t vram_mb = 0;
    int vram_passes = 1;
    bool as_json = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--list-devices") {
            return list_devices();
        } else if (arg == "--json") {
            as_json = true;
        } else if (arg == "--device" && i + 1 < argc) {
            device_id = std::atoi(argv[++i]);
        } else if (arg == "--mode" && i + 1 < argc) {
            mode = argv[++i];
        } else if (arg == "--streams" && i + 1 < argc) {
            streams = std::atoi(argv[++i]);
        } else if (arg == "--loops" && i + 1 < argc) {
            loops = std::atoi(argv[++i]);
        } else if (arg == "--duration" && i + 1 < argc) {
            duration = std::atof(argv[++i]);
        } else if (arg == "--vram-mb" && i + 1 < argc) {
            vram_mb = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (arg == "--vram-passes" && i + 1 < argc) {
            vram_passes = std::atoi(argv[++i]);
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", arg.c_str());
            return 2;
        }
    }

    if (streams < 1 || streams > 32 || loops < 1 || vram_passes < 1) {
        std::fprintf(stderr, "Invalid numeric parameter (streams=1..32, loops>=1, vram-passes>=1)\n");
        return 2;
    }

    cudaError_t dev_err = cudaSetDevice(device_id);
    if (dev_err != cudaSuccess) {
        std::fprintf(stderr, "cudaSetDevice(%d) failed: %s\n", device_id, cudaGetErrorString(dev_err));
        return static_cast<int>(dev_err);
    }

    cudaDeviceProp prop{};
    dev_err = cudaGetDeviceProperties(&prop, device_id);
    if (dev_err != cudaSuccess) {
        std::fprintf(stderr, "cudaGetDeviceProperties(%d) failed: %s\n", device_id, cudaGetErrorString(dev_err));
        return static_cast<int>(dev_err);
    }

    if (as_json) {
        std::printf("{\"kind\":\"device\",\"device\":%d,\"name\":\"%s\",\"cc\":\"%d.%d\","
                    "\"sm_count\":%d,\"vram_bytes\":%llu,\"max_smem_per_sm\":%zu}\n",
                    device_id, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                    static_cast<unsigned long long>(prop.totalGlobalMem),
                    prop.sharedMemPerMultiprocessor);
    } else {
        std::printf("gpu-sm-storm v0.1.1 | GPU %d: %s (SM %d.%d, %d SMs, %.1f GiB VRAM, %zu KiB SMEM/SM)\n",
                    device_id, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                    static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
                    prop.sharedMemPerMultiprocessor / 1024u);
    }
    std::fflush(stdout);

    int final_rc = 0;

    if (mode == "vram" || mode == "all") {
        sm_storm::VramScanSummary vsum{};
        int rc = sm_storm::run_vram_scan(device_id, vram_mb, vram_passes, vsum);
        print_vram_summary(vsum, device_id, as_json);
        if (rc != 0) {
            return rc;
        }
    }

    if (mode != "vram") {
        std::vector<std::string> sm_modes;
        if (mode == "all") {
            sm_modes = {"high_reg", "reg128_smem36k", "smem100k", "gmem_scatter", "icache",
                        "storm", "storm_full"};
        } else {
            sm_modes = {mode};
        }
        for (const std::string& m : sm_modes) {
            sm_storm::SmTestSummary ssum{};
            int rc = sm_storm::run_sm_suite(device_id, m, streams, loops, duration, ssum);
            print_sm_summary(ssum, as_json);
            if (rc != 0) {
                final_rc = rc;
                break;
            }
        }
    }

    return final_rc;
}
