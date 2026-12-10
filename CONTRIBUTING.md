# Contributing to gpu-sm-storm

Thank you for helping improve GPU hardware reliability diagnostics!

## Areas We Welcome Contributions

- **New defective-GPU field reports**: Anonymized `gpu-sm-storm-report` outputs from GPUs that passed standard 3D/GEMM burn-in tests yet failed `storm` / `storm_full` or reported per-SM SDC.
- **Additional microarchitecture stress profiles**: e.g., Tensor Core / FP8 / BF16 co-resident SDC checks, dynamic shared memory bank conflicts, or warp-group (`wgmma`) stressors for Hopper/Blackwell.
- **Cross-architecture tuning**: Validated register/SMEM occupancy profiles on Turing (`sm_75`), Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_120`).
- **Windows / WDDM support**: Event-log correlation equivalent to Linux `journalctl -k` / `dmesg` `NVRM: Xid` parsing.

## Safety & Verification Rules

Before submitting a pull request affecting any CUDA kernel:

1. Verify zero software memory errors on a healthy GPU with `compute-sanitizer --tool memcheck`:
   ```bash
   compute-sanitizer --tool memcheck ./build/gpu-sm-storm --mode storm_full --streams 4 --loops 1
   ```
2. Run offline Python tests:
   ```bash
   python3 -m unittest discover -s tools -p "test_*.py" -v
   ```
3. Never commit proprietary workloads, private hostnames, IP addresses, or unredacted customer serial numbers.
