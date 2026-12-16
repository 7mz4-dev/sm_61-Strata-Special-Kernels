# GTX 1080 Ti (`sm_61`) Decode Optimization Findings — Pushing Toward 200 tok/s

This report documents the systematic hardware, configuration, profiling, and kernel investigation on **GTX 1080 Ti (`sm_61`, 11 GiB GDDR5X)** + **AMD Ryzen 9 3900X (12-core Zen 2, 2 CCDs x 6 cores, DDR4)** running **Qwen4-35B-A3B IQ4_XS** with Strata (`--batch 1`, single-request latency focus).

All tests were executed using [`sm61/bench/run_5prompt_bench.py`](../bench/run_5prompt_bench.py) with exact output parity verification and 0 CUDA errors.

---

## 1. Headline Progression (`P3_medium_4k`, 7,094 prompt -> 256 output tokens)

| Stage / Arm | Key Changes | Prefill (tok/s) | Decode Cold (tok/s) | Decode Warm (tok/s) | Parity |
|---|---|---:|---:|---:|:---:|
| Wave 4 Baseline (`arm0_ref_b1`) | 175W cap, CUDA P2 `5005 MHz` mem, `int8` KV, `--spec 6` | 1,065.1 | 108.65 | ~120.3 | EXACT |
| Sweep 1B (`arm2_pl250_mem500`) | `250W` PL + `+500 MHz` NVML mem (`5258 MHz`) | 1,202.1 | 118.00 | — | EXACT |
| Sweep 2 (`s2_3_adapt_on`) | `250W` + P0-equiv `+1000 MHz` mem (`5508 MHz`) + `+100` core + `--adapt-async 1` | 1,245.0 | 125.58 | — | EXACT |
| Sweep 3 (`s3_2_plus_sm121`) | + Missing `sm_60` & `sm_89`/`sm_121` `nv_defaults.cpp` fusion stack | 1,248.4 | 128.79 | — | EXACT |
| **Sweep 3 (`s3_5_spec8_full`)** | + `sm_70` bit-exact fusions + `--spec 8` + `STRATA_SPEC_COST=1` | **1,246.6** | **141.12** | **159.37** *(5-prompt run)* | **EXACT** |
| **Sweep 4 (`s4_6_spec10_lk2`)** | + `--kv-resident 8192 --vram-reserve-mib 160` (4,097 slots) + `THP=always` + `--spec 10 --lookup-chain 2` | **1,242.4** | **141.07** | **152.00** | **EXACT** |

### Full 5-Prompt Validation (`s3_5_spec8_full`, 0 CUDA errors)

| Prompt | Input -> Output | Prefill (tok/s) | Decode (tok/s) | Notes |
|---|---|---:|---:|---|
| `P1_tiny_decode` | 99 -> 256 | 245.9 | 99.33 | 82.6% expert cache hit rate |
| `P2_small_code` | 1,678 -> 256 | 1,108.2 | 117.74 | 88.0% expert cache hit rate |
| `P3_medium_4k` | 7,094 -> 256 | 1,245.3 | **159.37** | 88.3% hit rate, 200/243 drafts accepted |
| `P4_large_16k` | 28,427 -> 128 | **1,259.2** | 98.30 | 86.2% expert cache hit rate |
| `P5_huge_52k_needle` | 91,487 -> 24 | 1,238.4 | 95.32 | **2/2 EXACT needles** (`ORION-KESTREL-7492`, `COBALT-VORTEX-3819`) |

---

## 2. Root-Cause Discoveries

### Discovery A: `nv_defaults.cpp` Excluded `sm_61` from ALL Built-In Decode Fusions
In `engine/src/core/nv_defaults.cpp`, Strata maintains curated, bit-exact performance tables for `sm_60` (P100, +17.8%), `sm_70` (V100, 21 flags), `sm_86`/`sm_89`, `sm_120`, and `sm_121`.
However, line 164 checks `mj == 6 && mn == 0` (Tesla P100 only), leaving **GTX 1080 Ti (`sm_61`) with zero decode fusion defaults**!

Enabling the compatible bit-exact decode fusion stack on `sm_61` produced the single largest software decode jump (**+28% to +46%** combined with P0 clocks and `--adapt-async 1`):
- **Adaptive / Graph Overlap:** `--adapt-async 1`, `STRATA_ADAPT_NOWAIT=1`, `STRATA_ADAPT_LAG=2`, `STRATA_ADAPT_OVERLAP=1`, `STRATA_SIDE_MIXER=2`, `STRATA_FUSE_WAIT=2`, `STRATA_FUSE_DECODE=1`, `STRATA_SH_STREAM=1`, `STRATA_DEQUANT_SIDE=1`
- **Cost-Aware Speculative Window:** `STRATA_SPEC_COST=1` with `--spec 8` or `--spec 10 --lookup-chain 2` (dynamically adapts verify width `1..10` to draft confidence instead of paying fixed full-width verify cost on every window)
- **Kernel & PLE Fusions:** `STRATA_HC_UPMIX=1`, `STRATA_QFUSE=1`, `STRATA_LFUSE=1`, `STRATA_PLE_COMPACT=1`, `STRATA_PLE_COPY_STREAM=1`, `STRATA_GU_SWIGLU=1`, `STRATA_QSA_ROWS=1`, `STRATA_ATTN_DAILY=1`, `STRATA_B6_MMVQ_ROWS=1`, `STRATA_GR_UP75=1`, `STRATA_Q80_ROWS1=1`, `STRATA_EXP_MODE=8`, `STRATA_TSUM=1`, `STRATA_SMALL_UNR=3`, `STRATA_GR_NORM_FAST=1`, `STRATA_GDN_SPLIT=1`, `STRATA_NO_MMVQ_ROWS2=1`, `STRATA_CPU_IQ_ALL_EXACT1=1`, `STRATA_GR_Q8_DOWN_MODE=2`, `STRATA_GR_Q8_UP_COLS=16`, `STRATA_GR_Q8_UP_MODE=2`, `STRATA_SCORES_HALVE=1`, `STRATA_SCORES_THREAD=1`, `STRATA_TOPK_SAMPLE=1`, `STRATA_SELECT_LONG=1`
- **CPU Pool & Wave 5A:** `STRATA_POOL_SPIN_US=5000`, `STRATA_CPU_DECODE_ONCE=1` (+1.3% at `--spec 8`, exact parity)

### Discovery B: Pascal CUDA P2 Memory Clock Penalty (`5005` vs `5508 MHz`)
Under CUDA workloads, NVIDIA's Pascal driver forces GTX 1080 Ti into **P2 state (`5005 MHz` effective GDDR5X)** instead of stock **P0 (`5505 MHz`)**, silently losing **-9.1% VRAM bandwidth**. Combined with a `175W` power cap, both prefill and decode were throttled.
- Restoring P0-equivalent clocks via NVML (`250W` PL, `nvmlDeviceSetMemClkVfOffset(+1000)` -> `5508 MHz`, `nvmlDeviceSetGpcClkVfOffset(+100)` -> `1974 MHz`) is rock-solid at `57–62 °C` with 0 errors and lifts prefill from **1,065 -> 1,259 tok/s (+18.2%)** and decode by **+8–9%**.
- Pushing to `+1300 MHz` mem (`5643 MHz`) caused hangs/timeouts; `+1000 MHz` (`5508 MHz`, stock P0 spec) is the safe ceiling.

### Discovery C: Decode-Only `nsys` Profile Reveals the Hard Remaining Bottleneck
Profiling `s3_5_spec8_full` during decode with `nsys profile --trace=cuda,osrt --cuda-graph-trace=node`:

| Rank | Kernel | Share of GPU Decode Time | Avg / Med / Max | Meaning |
|---:|---|---:|---|---|
| **1** | `wait_flag_ge_backoff_kernel` | **49.9%** | 254 µs / 35.6 µs / 20.1 ms | **GPU sitting idle waiting for CPU DDR4 cold-expert GEMV** |
| **2** | `kqexp60::gu_kernel_dp4a_iq4` | 3.4% | 17.5 µs | Resident GPU IQ4_XS gate+up |
| **3** | `kqexp60::down_kq_kernel_dp4a` | 3.4% | 17.1 µs | Resident GPU IQ4_XS down |
| **4** | `bf16_f32_mmvf_multi_kernel` | 1.7% | 26.5 µs | Dense projection |
| **5** | `copy_rows_from_mapped_kernel` | 1.5% | 15.2 µs | Host-mapped cold expert output copy |
| **6** | `wait_copy_i32_backoff_kernel` | 1.1% | 11.1 µs | Host-device sync wait |

- **51.0% of all GPU decode time is spent waiting for the CPU to compute cold experts from DDR4.**
- The GTX 1080 Ti itself computes all resident GPU work + MTP drafting (`1.65 ms/round`) fast enough for **>350 tok/s** if all experts fit in VRAM.

### Discovery D: What Did *Not* Help on `sm_61`
- `STRATA_Q8_SM60=1`: Consumes ~840 MiB extra VRAM (loses 529 expert cache slots, `3962 -> 3433`) and caused OOM at low `--vram-reserve-mib`.
- `STRATA_ADAPT_FETCH=2` + `--pcie-frac 0.15`: Disables `--adapt-async 1` and regressed decode (`141 -> 117–122 tok/s`).
- `STRATA_L2_PF=1` / `STRATA_IQ_PREFETCH=4096`: Regressed decode (`129 -> 126.5 tok/s`).
- `--kv k8v4` / `--kv q4_0` + `--kv-grow`: Added ~150–370 expert slots, but slower V4 dequantization regressed prefill (`1250 -> 1100–1140 tok/s`) and did not beat `int8` decode.
- `10` CPU workers across both Ryzen 3900X CCDs (`0-11`): Slower than `6` workers (`0-6`) due to cross-CCD Infinity Fabric contention on the shared Q8 activation buffer.
