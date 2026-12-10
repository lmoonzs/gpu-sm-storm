#include "sm_kernels.cuh"
#include "vram_scanner.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <conio.h>
#include <io.h>
#include <windows.h>
#endif

namespace {

std::string format_timestamp(const char* fmt) {
    const std::time_t now = std::time(nullptr);
    std::tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &now);
#else
    localtime_r(&now, &tm_buf);
#endif
    char buf[64] = {};
    if (std::strftime(buf, sizeof(buf), fmt, &tm_buf) == 0) {
        return "unknown";
    }
    return std::string(buf);
}

bool should_auto_pause_on_exit() {
#ifdef _WIN32
    if (!_isatty(_fileno(stdin)) || !_isatty(_fileno(stdout))) {
        return false;
    }
    DWORD pids[2] = {};
    const DWORD count = GetConsoleProcessList(pids, 2);
    // Count == 1 indicates Windows Explorer created a dedicated console window (double-click).
    return count == 1;
#else
    return false;
#endif
}

struct PauseGuard {
    bool enabled = false;

    ~PauseGuard() {
        if (!enabled) {
            return;
        }
        std::printf("\nPress any key to exit...");
        std::fflush(stdout);
#ifdef _WIN32
        FlushConsoleInputBuffer(GetStdHandle(STD_INPUT_HANDLE));
        (void)_getch();
#else
        (void)std::getchar();
#endif
        std::printf("\n");
    }
};

struct LogFileGuard {
    std::string path;

    bool open(const std::string& target_path) {
        FILE* fp = nullptr;
#ifdef _WIN32
        if (fopen_s(&fp, target_path.c_str(), "w") != 0 || !fp) {
            return false;
        }
#else
        fp = std::fopen(target_path.c_str(), "w");
        if (!fp) {
            return false;
        }
#endif
        path = target_path;
        sm_storm::global_log_file() = fp;
        return true;
    }

    ~LogFileGuard() {
        if (FILE* fp = sm_storm::global_log_file(); fp != nullptr) {
            std::fflush(fp);
            std::fclose(fp);
            sm_storm::global_log_file() = nullptr;
        }
    }
};

void print_usage(const char* prog) {
    std::printf(
        "gpu-sm-storm v0.1.3 - Per-SM Co-Residency, 100KB SMEM, SDC & VRAM Hardware Diagnostics\n"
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
        "  --log <path>            Write log to specific file (default: auto gpu-sm-storm_YYYYMMDD_HHMMSS.log)\n"
        "  --no-log                Disable automatic log file creation\n"
        "  --pause                 Wait for a keypress before exiting\n"
        "  --no-pause              Do not wait for a keypress (default: auto-pause on Windows double-click)\n"
        "  --json                  Emit machine-readable JSON lines (disables auto-pause and auto-log)\n"
        "  -h, --help              Show this help message\n",
        prog);
}

int list_devices() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        sm_storm::log_err("cudaGetDeviceCount failed: %s\n", cudaGetErrorString(err));
        return static_cast<int>(err);
    }
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, i) != cudaSuccess) {
            continue;
        }
        sm_storm::log_out("GPU %d: %s | SM %d.%d | SMs=%d | VRAM=%.1f GiB | MaxSMEM/SM=%zu KiB\n",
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
        sm_storm::log_out(
            "{\"kind\":\"sm_test\",\"mode\":\"%s\",\"device\":%d,\"sm_count\":%d,"
            "\"streams\":%d,\"loops\":%d,\"seconds\":%.3f,\"cuda_error\":%d,"
            "\"sdc_mismatches\":%u,\"first_smid\":%u,\"first_block\":%u,\"first_lane\":%u,"
            "\"expected\":\"0x%08x\",\"observed\":\"0x%08x\",\"status\":\"%s\"}\n",
            s.mode.c_str(), s.device_id, s.sm_count, s.streams, s.completed_loops,
            s.elapsed_seconds, s.cuda_error, s.sdc.mismatch_count, s.sdc.first_smid,
            s.sdc.first_block, s.sdc.first_lane, s.sdc.expected_val, s.sdc.observed_val, status);
    } else {
        sm_storm::log_out("[%-14s] %-10s | %6.3fs | streams=%d loops=%d | sdc=%u",
                          s.mode.c_str(), status, s.elapsed_seconds, s.streams, s.completed_loops,
                          s.sdc.mismatch_count);
        if (s.cuda_error != 0) {
            sm_storm::log_out(" | cuda_err=%d (%s)", s.cuda_error,
                              cudaGetErrorString(static_cast<cudaError_t>(s.cuda_error)));
        } else if (s.sdc.mismatch_count > 0u) {
            sm_storm::log_out(" | first_smid=%u expected=0x%08x observed=0x%08x",
                              s.sdc.first_smid, s.sdc.expected_val, s.sdc.observed_val);
        }
        sm_storm::log_out("\n");
    }
}

void print_vram_summary(const sm_storm::VramScanSummary& s, int device_id, bool as_json) {
    const char* status = (s.cuda_error != 0) ? "CUDA_ERROR"
                       : (s.sdc.mismatch_count != 0u) ? "VRAM_FAIL"
                                                      : "PASS";
    const double gib = static_cast<double>(s.tested_bytes) / (1024.0 * 1024.0 * 1024.0);
    if (as_json) {
        sm_storm::log_out(
            "{\"kind\":\"vram_scan\",\"mode\":\"vram\",\"device\":%d,\"tested_bytes\":%llu,"
            "\"patterns\":%d,\"seconds\":%.3f,\"cuda_error\":%d,\"bit_mismatches\":%u,"
            "\"first_smid\":%u,\"first_offset\":%llu,\"expected\":\"0x%08x\",\"observed\":\"0x%08x\","
            "\"xor_mask\":\"0x%08x\",\"status\":\"%s\"}\n",
            device_id, static_cast<unsigned long long>(s.tested_bytes), s.patterns_run,
            s.elapsed_seconds, s.cuda_error, s.sdc.mismatch_count, s.sdc.first_smid,
            static_cast<unsigned long long>(s.sdc.first_offset), s.sdc.expected_val,
            s.sdc.observed_val, s.sdc.expected_val ^ s.sdc.observed_val, status);
    } else {
        sm_storm::log_out("[%-14s] %-10s | %6.3fs | %.2f GiB x %d patterns | mismatches=%u",
                          "vram", status, s.elapsed_seconds, gib, s.patterns_run, s.sdc.mismatch_count);
        if (s.cuda_error != 0) {
            sm_storm::log_out(" | cuda_err=%d (%s)", s.cuda_error,
                              cudaGetErrorString(static_cast<cudaError_t>(s.cuda_error)));
        } else if (s.sdc.mismatch_count > 0u) {
            sm_storm::log_out(" | offset=%llu xor=0x%08x",
                              static_cast<unsigned long long>(s.sdc.first_offset),
                              s.sdc.expected_val ^ s.sdc.observed_val);
        }
        sm_storm::log_out("\n");
    }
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
    bool do_list_devices = false;
    bool show_help = false;
    int pause_mode = 0;  // 0 = auto, 1 = always pause, -1 = never pause
    bool disable_log = false;
    std::string custom_log_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            show_help = true;
        } else if (arg == "--list-devices") {
            do_list_devices = true;
        } else if (arg == "--json") {
            as_json = true;
        } else if (arg == "--pause") {
            pause_mode = 1;
        } else if (arg == "--no-pause") {
            pause_mode = -1;
        } else if (arg == "--no-log") {
            disable_log = true;
        } else if (arg == "--log" && i + 1 < argc) {
            custom_log_path = argv[++i];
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

    if (show_help) {
        print_usage(argv[0]);
        return 0;
    }

    PauseGuard pause_guard;
    if (pause_mode == 1) {
        pause_guard.enabled = true;
    } else if (pause_mode == 0 && !as_json) {
        pause_guard.enabled = should_auto_pause_on_exit();
    }

    if (do_list_devices) {
        return list_devices();
    }

    LogFileGuard log_guard;
    const bool enable_log = !disable_log && (!as_json || !custom_log_path.empty());
    if (enable_log) {
        const std::string target_log =
            custom_log_path.empty()
                ? ("gpu-sm-storm_" + format_timestamp("%Y%m%d_%H%M%S") + ".log")
                : custom_log_path;
        if (!log_guard.open(target_log)) {
            std::fprintf(stderr, "Warning: unable to create log file '%s', continuing without log.\n",
                         target_log.c_str());
        }
    }

    if (streams < 1 || streams > 32 || loops < 1 || vram_passes < 1) {
        sm_storm::log_err("Invalid numeric parameter (streams=1..32, loops>=1, vram-passes>=1)\n");
        return 2;
    }

    cudaError_t dev_err = cudaSetDevice(device_id);
    if (dev_err != cudaSuccess) {
        sm_storm::log_err("cudaSetDevice(%d) failed: %s\n", device_id, cudaGetErrorString(dev_err));
        return static_cast<int>(dev_err);
    }

    cudaDeviceProp prop{};
    dev_err = cudaGetDeviceProperties(&prop, device_id);
    if (dev_err != cudaSuccess) {
        sm_storm::log_err("cudaGetDeviceProperties(%d) failed: %s\n", device_id, cudaGetErrorString(dev_err));
        return static_cast<int>(dev_err);
    }

    if (as_json) {
        sm_storm::log_out("{\"kind\":\"device\",\"device\":%d,\"name\":\"%s\",\"cc\":\"%d.%d\","
                          "\"sm_count\":%d,\"vram_bytes\":%llu,\"max_smem_per_sm\":%zu}\n",
                          device_id, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                          static_cast<unsigned long long>(prop.totalGlobalMem),
                          prop.sharedMemPerMultiprocessor);
    } else {
        sm_storm::log_out("========================================================================\n");
        sm_storm::log_out("gpu-sm-storm v0.1.3 | Started: %s\n", format_timestamp("%Y-%m-%d %H:%M:%S").c_str());
        sm_storm::log_out("GPU %d: %s (SM %d.%d, %d SMs, %.1f GiB VRAM, %zu KiB SMEM/SM)\n",
                          device_id, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                          static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
                          prop.sharedMemPerMultiprocessor / 1024u);
        sm_storm::log_out("Mode: %s | Streams: %d | Loops: %d | Duration: %.1fs\n",
                          mode.c_str(), streams, loops, duration);
        if (!log_guard.path.empty()) {
            sm_storm::log_out("Log File: %s\n", log_guard.path.c_str());
        }
        sm_storm::log_out("========================================================================\n");
    }

    int final_rc = 0;

    if (mode == "vram" || mode == "all") {
        sm_storm::VramScanSummary vsum{};
        int rc = sm_storm::run_vram_scan(device_id, vram_mb, vram_passes, vsum);
        print_vram_summary(vsum, device_id, as_json);
        if (rc != 0) {
            final_rc = rc;
        }
    }

    if (final_rc == 0 && mode != "vram") {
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

    if (!as_json) {
        sm_storm::log_out("========================================================================\n");
        sm_storm::log_out("FINAL VERDICT: %s (exit=%d) | Finished: %s\n",
                          final_rc == 0 ? "PASS" : "FAIL", final_rc,
                          format_timestamp("%Y-%m-%d %H:%M:%S").c_str());
        if (!log_guard.path.empty()) {
            sm_storm::log_out("Log saved to: %s\n", log_guard.path.c_str());
        }
        sm_storm::log_out("========================================================================\n");
    }

    return final_rc;
}
