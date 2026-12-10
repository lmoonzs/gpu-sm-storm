# gpu-sm-storm

**Detect hidden single-SM hardware defects, co-resident partition faults, Silent Data Corruption (SDC), and VRAM bit flips in seconds.**

English | [简体中文](README.zh-CN.md)

---

## Why `gpu-sm-storm` Exists

Conventional open-source GPU stress tools focus on homogeneous workloads:

- **`gpu-burn`** stresses Tensor Core / FP16 / FP32 GEMM throughput and thermal/power limits.
- **`cuda-memtest` / `memtest_vulkan`** scan global VRAM capacity for bad memory cells.
- **3DMark / FurMark / OCCT** run uniform graphics/compute pipelines.

In production clusters running consumer and workstation GPUs (e.g., RTX 4090 / 5090 / 5090 D without ECC or access to closed-source vendor MODS/MATS/Fieldiag suites), a defective Streaming Multiprocessor (SM) can **pass every homogeneous single-kernel test** yet crash or silently corrupt bits under real multi-stream high-occupancy workloads.

### Real-World Case Study (Anonymized)

A post-RMA **RTX 5090 D** (freshly re-pasted and declared healthy by vendor testing):

| Test | Result | Notes |
| --- | --- | --- |
| Standard homogeneous workload (452 W sustained) | Passed | 0 Xids |
| Isolated `high_reg` (~166 regs/thread, 1.1 s) | Passed | 0 Xids |
| Isolated `reg128_smem36k` (128 regs + 36 KiB SMEM, 1.1 s) | Passed | 0 Xids |
| Isolated `smem100k` (99 KiB/SM MaxShared, 0.35 s) | Passed | 0 Xids |
| **`gpu-sm-storm --mode storm` (8-stream co-resident mix)** | **Failed in < 1 s** | `CUDA 700` + `Xid 13` locked to `(GPC 4, TPC 7, SM 1)` |
| Healthy control GPUs (RTX 5090 & identical RTX 5090 D, 3x duration) | **Passed (0 SDC, 0 Xids)** | Verified clean under `compute-sanitizer --tool memcheck` (`0 errors`) |

Even underclocked by `-705 MHz` (`2400 MHz` cap, `450 W` power limit, `43 °C`, `69 W`), the defective SM consistently faulted at `(GPC 4, TPC 7, SM 1)`—proving an irrecoverable silicon defect rather than power supply or cooling issues, and providing ironclad RMA evidence.

---

## What It Tests

1. **Heterogeneous Co-Resident SM Storm (`storm` / `storm_full`)**
   Launches 8 concurrent CUDA streams interleaving kernels with sharply different hardware resource footprints on the same physical SMs simultaneously:
   - `reg128_smem36k`: 256 threads/block × 2 blocks/SM, **128 regs/thread** (100% register file), **36.8 KiB SMEM**, 32 KiB read-only L1/TEX LUT (`__ldg`).
   - `smem100k`: 256 threads/block × 3 blocks/SM, **33.8 KiB SMEM** (**99.0 KiB/SM** under `cudaSharedmemCarveoutMaxShared`), warp ballot + indirect SMEM LUT + `LOP3`.
   - `high_reg`: 128 threads/block × 3 blocks/SM, **~166 regs/thread** (upper register-file banks >128 regs/thread), **10.7 KiB SMEM**, divergent early-exit DFS bit-plane search with dual-run SDC check.
   - `gmem_scatter`: 128 threads/block × 3 blocks/SM, **33.8 KiB SMEM** tile-binned 128-bit `uint4` coalesced global flush + readback checksum.
   - `icache`: Large unrolled 16-way switch/branch state machine hammering L0/L1 instruction cache and PC/warp reconvergence.
2. **Per-SM Silent Data Corruption (SDC) Detection**
   Every kernel self-checks deterministic invariants and records the exact faulting `%smid`, block, lane, expected word, and observed word without relying on a crash.
3. **Multi-Pattern VRAM Bit-Flip Scanner (`vram`)**
   Scans up to 80% of free VRAM (or `--vram-mb`) using 5 patterns (0x55/0xAA checkerboards, address-XOR, inverse address-XOR, and LOP3 PRNG) with exact faulting byte offset and bit-flip XOR mask.
4. **RMA Evidence Wrapper (`tools/gpu_sm_storm_report.py`)**
   Zero-dependency Python 3 wrapper that records `nvidia-smi` identity/VBIOS/power/temperature telemetry, parses Linux `journalctl -k` / `dmesg` `NVRM: Xid` entries (`Xid 13/31/43/...`, `(GPC, TPC, SM)` coordinates, and MMU `GPCCLIENT_*` units), and outputs clean text + JSON RMA reports.

---

## Quick Start

### Option A: Prebuilt Binaries — Linux & Windows (No CUDA Toolkit Required)

Download the latest 6-architecture fatbin (`sm_75` through `sm_120`, statically linked against CUDA 12.8 Runtime) from [GitHub Releases](../../releases):

**Linux (`x86_64`)**:
```bash
sha256sum -c SHA256SUMS.txt --ignore-missing
tar -xzf gpu-sm-storm-v*-linux-x86_64-cuda12.8.tar.gz
cd gpu-sm-storm-v*-linux-x86_64-cuda12.8
./gpu-sm-storm --device 0 --mode all
```

**Windows (`x86_64`, standalone `.exe` — no CUDA Toolkit or VC++ Redist needed)**:
- You can simply **double-click `gpu-sm-storm.exe`** after extracting: it automatically saves `gpu-sm-storm_YYYYMMDD_HHMMSS.log` in the run directory and pauses at `"Press any key to exit..."` when finished (or on error).
- Or run from PowerShell/CMD:
```powershell
Expand-Archive gpu-sm-storm-v*-windows-x86_64-cuda12.8.zip -DestinationPath .
cd gpu-sm-storm-v*-windows-x86_64-cuda12.8
.\gpu-sm-storm.exe --device 0 --mode all
# Optional: generate RMA report with automatic Windows nvlddmkm event correlation
python .\gpu_sm_storm_report.py --binary .\gpu-sm-storm.exe --mode all
```

> Requirements for prebuilt binaries: NVIDIA driver supporting CUDA 12.8+ (R570+); Linux requires glibc >= 2.35 (Ubuntu 22.04/24.04, Debian 12+, Rocky 9+); Windows 10/11 x64 needs no extra runtime DLLs.

### Option B: Build from Source

#### Prerequisites

- Linux (recommended for automatic `journalctl -k` / `dmesg` Xid correlation) or Windows
- CUDA Toolkit (11.8+ / 12.x / 13.x; CUDA 12.8+ for Blackwell `sm_120`)
- CMake >= 3.20 and a C++17 compiler

#### Build

```bash
# Fast build targeting the local GPU architecture (statically links cudart by default)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Or build a multi-architecture fatbin (Turing/Ampere/Ada/Hopper/Blackwell)
cmake -S . -B build-fatbin -DCMAKE_BUILD_TYPE=Release -DGPU_SM_STORM_FATBIN=ON
cmake --build build-fatbin -j
```

### Run Diagnostics

```bash
# List GPUs
./build/gpu-sm-storm --list-devices

# Fast 2-second signature co-resident SM storm check
./build/gpu-sm-storm --device 0 --mode storm --streams 8 --loops 40

# Full suite (VRAM + all individual SM kernels + storm + storm_full)
./build/gpu-sm-storm --device 0 --mode all

# Sustained 30-second SM storm burn-in
./build/gpu-sm-storm --device 0 --mode storm_full --duration 30
```

### Generate an RMA-Ready Report (Linux)

```bash
python3 tools/gpu_sm_storm_report.py \
  --binary ./build/gpu-sm-storm \
  --device 0 \
  --mode all \
  --json-out gpu0.rma-report.json \
  --text-out gpu0.rma-report.txt
```

Example real-world `--mode all` failure output (anonymized):

```text
========================================================================
gpu-sm-storm Hardware Diagnostic Report | VERDICT: FAIL
========================================================================
GPU          : NVIDIA GeForce RTX 5090 D (PCI 00000000:01:00.0)
Telemetry    : Power avg=217.2W peak=349.7W | Temp peak=53C (6 samples)
------------------------------------------------------------------------
  [vram          ] PASS       |  0.026s | 4.00 GiB x 5 patterns | mismatches=0
  [high_reg      ] PASS       |  1.128s | streams=8 loops=40 | sdc=0 | cuda_err=0
  [reg128_smem36k] PASS       |  0.849s | streams=8 loops=40 | sdc=0 | cuda_err=0
  [smem100k      ] PASS       |  0.028s | streams=8 loops=40 | sdc=0 | cuda_err=0
  [gmem_scatter  ] PASS       |  0.093s | streams=8 loops=40 | sdc=0 | cuda_err=0
  [icache        ] PASS       |  0.323s | streams=8 loops=40 | sdc=0 | cuda_err=0
  [storm         ] CUDA_ERROR |  0.121s | streams=8 loops=40 | sdc=0 | cuda_err=700
------------------------------------------------------------------------
Kernel Xids  : 3 (codes=[13, 43])
Faulting SMs : GPC 4, TPC 7, SM 1
  XID: ... NVRM: Xid (PCI:0000:01:00): 13, Graphics SM Warp Exception on (GPC 4, TPC 7, SM 1): Out Of Range Address
========================================================================
```

---

## Verifying Software Cleanliness

All kernels are verified free of out-of-bounds accesses or race conditions using NVIDIA Compute Sanitizer on healthy GPUs:

```bash
compute-sanitizer --tool memcheck ./build/gpu-sm-storm --mode storm_full --streams 4 --loops 1
# Expected: ERROR SUMMARY: 0 errors
```

Run offline parser unit tests (no GPU required):

```bash
python3 -m unittest discover -s tools -p "test_*.py" -v
```

---

## Disclaimer & Scope

- `gpu-sm-storm` is a **diagnostic stressor**, not a replacement for official vendor board-level tools (MODS/MATS/Fieldiag).
- Passing `gpu-sm-storm` does not guarantee zero defects in subsystems it does not exercise (such as NVENC/NVDEC, display outputs, or RT cores).
- Failing reproducibly with `Xid 13`/`Xid 31` pinned to a fixed `(GPC, TPC, SM)` coordinate—especially across reduced clocks/power—is strong evidence of a physical GPU SM defect.

## License

[MIT](LICENSE)
