# gpu-sm-storm

**秒级揪出传统烤机漏网的单 SM 硬件暗病、同 SM 异构混驻故障、静默算错（SDC）与显存位翻转。**

[English](README.md) | 简体中文

---

## 为什么会有 `gpu-sm-storm`

开源社区现有的 GPU 检测工具大多运行**单一均匀内核（Homogeneous Kernel）**：

- **`gpu-burn`**：压 Tensor Core / FP16 / FP32 矩阵乘算力、散热与功耗墙；
- **`cuda-memtest` / `memtest_vulkan`**：扫描显存颗粒坏块；
- **3DMark / FurMark / OCCT**：压图形管线与常规算力。

但在大规模使用 RTX 4090 / 5090 / 5090 D 等消费级显卡的算力机房里（无 ECC、也拿不到 NVIDIA 闭源产线工具 MODS/MATS/Fieldiag），一颗带暗病的物理 SM 完全可能**通过所有单核烤机与返厂常规测试**，却在真实高密度多流混驻业务下瞬间崩溃或静默算错。

### 真实踩坑案例（已脱敏）

一张返厂换完散热材料并“通过厂测”的 **RTX 5090 D**：

| 测试项 | 结果 | 说明 |
| --- | --- | --- |
| 常规单核业务负载（实测连续 452 W） | 通过 | 0 Xid |
| 单独运行 `high_reg`（~166 寄存器/线程，1.1 s） | 通过 | 0 Xid |
| 单独运行 `reg128_smem36k`（128 寄存器 + 36 KiB SMEM，1.1 s） | 通过 | 0 Xid |
| 单独运行 `smem100k`（99 KiB/SM MaxShared，0.35 s） | 通过 | 0 Xid |
| **`gpu-sm-storm --mode storm`（8 流异构混驻风暴）** | **不到 1 秒必现失败** | `CUDA 700` + `Xid 13` 固定锁定 `(GPC 4, TPC 7, SM 1)` |
| 健康对照组（RTX 5090 及同款 RTX 5090 D，3 倍时长加压） | **全部通过（0 SDC / 0 Xid）** | 已过 `compute-sanitizer --tool memcheck`（`0 errors`） |

即使在降频 `-705 MHz`（`2400 MHz` 锁频、`450 W` 功耗墙、`43 °C`、仅 `69 W`）下，同一物理 SM `(GPC 4, TPC 7, SM 1)` 依然稳定复现故障——彻底排除电源与散热嫌疑，直接锁定核心 SM 物理硬伤，为二次 RMA 提供了铁证。

---

## 核心检测模块

1. **异构多流同 SM 混驻风暴（`storm` / `storm_full`）**
   同时用 8 条并发 CUDA Stream 在同一批物理 SM 上高速交替抢占、重划分寄存器文件、Shared Memory 分区与 Warp 槽位：
   - `reg128_smem36k`：256 线程 × 2 blk/SM，**128 寄存器/线程**（100% 满寄存器文件）、**36.8 KiB SMEM** + 32 KiB 全局只读表 L1/TEX 访存（`__ldg`）。
   - `smem100k`：256 线程 × 3 blk/SM，**33.8 KiB SMEM**（开启 `cudaSharedmemCarveoutMaxShared` 后单 SM 实占 **99.0 KiB**）+ Warp Ballot + SMEM 间接查表 + `LOP3`。
   - `high_reg`：128 线程 × 3 blk/SM，**~166 寄存器/线程**（压满 >128 的高位寄存器段）、**10.7 KiB SMEM**、带早退分支的 DFS 位平面双跑自校验。
   - `gmem_scatter`：128 线程 × 3 blk/SM，**33.8 KiB SMEM** 瓦片分桶 + 128 位 `uint4` 合并写回 + L1/TEX 回读校验。
   - `icache`：大体积展开的 16 路状态机分支核，专项压测 L0/L1 指令缓存与 PC/Warp 重聚单元。
2. **逐 SM 静默算错（SDC）检测**
   所有内核均带确定性自校验，即便显卡未崩溃未报 Xid，只要任意位翻转即记录精确的 `%smid`、block、lane 及期望值/实际值。
3. **多模式显存位翻转扫描（`vram`）**
   默认覆盖 80% 空闲显存（或 `--vram-mb` 指定），依次执行 5 种模式（`0x55`/`0xAA` 棋盘、地址异或、反码地址异或、`LOP3` 伪随机），精确输出出错字节偏移与异或位掩码。
4. **一键 RMA 举证报告工具（`tools/gpu_sm_storm_report.py`）**
   零第三方依赖的 Python 3 包装脚本：自动采集 `nvidia-smi` 卡型/VBIOS/驱动/功耗/温度，实时关联 Linux `journalctl -k` / `dmesg` 中的 `NVRM: Xid` 日志，自动解析 `(GPC, TPC, SM)` 坐标与 `GPCCLIENT_*` MMU 单元，输出文本与 JSON 诊断报告。

---

## 快速开始

### 方式一：直接下载预编译二进制（Linux & Windows，免装 CUDA Toolkit）

从 [GitHub Releases](../../releases) 下载最新的 6 架构 Fatbin（内置 `sm_75..sm_120`，已静态链接 CUDA 12.8 Runtime，只需显卡驱动即可运行）：

**Linux（`x86_64`）**：
```bash
sha256sum -c SHA256SUMS.txt --ignore-missing
tar -xzf gpu-sm-storm-v*-linux-x86_64-cuda12.8.tar.gz
cd gpu-sm-storm-v*-linux-x86_64-cuda12.8
./gpu-sm-storm --device 0 --mode all
```

**Windows（`x86_64`，单文件独立 `.exe`，免装 CUDA Toolkit 与 VC++ 运行库）**：
- 解压后可直接**双击运行 `gpu-sm-storm.exe`**：程序会在运行目录自动生成 `gpu-sm-storm_YYYYMMDD_HHMMSS.log` 日志，并在运行完毕或报错后停在“按任意键退出”，不会闪退关闭。
- 也可以在 PowerShell / CMD 中带参数运行：
```powershell
Expand-Archive gpu-sm-storm-v*-windows-x86_64-cuda12.8.zip -DestinationPath .
cd gpu-sm-storm-v*-windows-x86_64-cuda12.8
.\gpu-sm-storm.exe --device 0 --mode all
# 可选：自动关联 Windows 系统日志 nvlddmkm 故障事件并生成报告
python .\gpu_sm_storm_report.py --binary .\gpu-sm-storm.exe --mode all
```

> 预编译包运行要求：支持 CUDA 12.8+ 的 NVIDIA 驱动（R570+）；Linux 需 glibc >= 2.35（Ubuntu 22.04/24.04、Debian 12+、Rocky 9+）；Windows 10/11 64 位无需额外运行库。

### 方式二：从源码编译

#### 环境要求

- Linux（推荐，支持自动关联 `journalctl -k` / `dmesg` Xid 日志）或 Windows
- CUDA Toolkit（11.8+ / 12.x / 13.x；Blackwell `sm_120` 需 CUDA 12.8+）
- CMake >= 3.20 与 C++17 编译器

#### 编译

```bash
# 针对本机显卡架构快速编译（默认静态链接 cudart）
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 或编译多架构通用 Fatbin（Turing / Ampere / Ada / Hopper / Blackwell）
cmake -S . -B build-fatbin -DCMAKE_BUILD_TYPE=Release -DGPU_SM_STORM_FATBIN=ON
cmake --build build-fatbin -j
```

### 运行检测

```bash
# 列出显卡
./build/gpu-sm-storm --list-devices

# 2 秒快速核心测试（推荐：8 流异构同 SM 混驻风暴）
./build/gpu-sm-storm --device 0 --mode storm --streams 8 --loops 40

# 完整验卡（显存扫描 + 5 个单核 + storm + storm_full）
./build/gpu-sm-storm --device 0 --mode all

# 持续 30 秒高强度 SM 混驻烤机
./build/gpu-sm-storm --device 0 --mode storm_full --duration 30
```

### 生成售后 RMA 报告（Linux）

```bash
python3 tools/gpu_sm_storm_report.py \
  --binary ./build/gpu-sm-storm \
  --device 0 \
  --mode all \
  --json-out gpu0.rma-report.json \
  --text-out gpu0.rma-report.txt
```

---

## 零软件越界门禁与单元测试

在健康显卡上可通过 NVIDIA Compute Sanitizer 验证全部内核无越界与竞态：

```bash
compute-sanitizer --tool memcheck ./build/gpu-sm-storm --mode storm_full --streams 4 --loops 1
# 期望输出：ERROR SUMMARY: 0 errors
```

离线运行报告解析器单元测试（无需 GPU）：

```bash
python3 -m unittest discover -s tools -p "test_*.py" -v
```

---

## 使用边界与免责声明

- `gpu-sm-storm` 面向 SM 微架构混驻、静默错算与显存位翻转排查，不替代板卡厂内部工具（MODS/MATS/Fieldiag），未覆盖编解码器（NVENC/NVDEC）、显示输出或光追核心。
- 若同一张卡在不同频率/功耗下稳定复现固定 `(GPC, TPC, SM)` 坐标的 `Xid 13`/`Xid 31`，即可作为极具说服力的硬件故障与 RMA 依据。

## 开源协议

[MIT](LICENSE)
