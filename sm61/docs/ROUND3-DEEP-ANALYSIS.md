# Round 3 — Principal CUDA `sm_61` Engineering Specification

## Executive Summary

| Field | Specification |
|---|---|
| Target GPU | NVIDIA GTX 1080 Ti, GP102, `sm_61`, 28 SMs, 11 GiB GDDR5X, 484.4 GB/s theoretical (~390–420 GB/s sustained) |
| Compute Ceilings | 11.34 TFLOPS FP32 (~12.7 boost peak), 45.36 TOPS `__dp4a` INT8; 0.18 TFLOPS FP16 (1:64) |
| Memory Ceilings | 96 KiB shared memory / SM, max 49,152 B dynamic/static per CTA on Pascal; 64K 32-bit registers / SM |
| Reference Host | GTX 1080 Ti 11 GB test host, 12 vCPU, 62 GiB DDR4, CUDA 12.8.93 |
| Base | Strata `781d7d55a` + Round 2 patches; Qwen4-35B-A3B `q4_lite`; `sm61/run/qwen4-35b-sm61.json` |
| Round 2 Baseline | 91K Prefill: 938.87 tok/s (+25.6%); P3 7K Decode: 107.31 tok/s (+16.6%); 0 spills |
| Round 3 Target | Prefill 1,200–1,320+ tok/s; Decode 125–140+ tok/s; every optimization independently feature-flagged and reproducible |

Runtime flags in `sm61/run/qwen4-35b-sm61.json`: `--expert-cache auto`, `--prefill auto:16384`, `--max-context 262144`, `--kv int8`, `--kv-resident 20480`, `--vram-reserve-mib 384`, `--pcie-frac 0`, `--mtp`, `--mtp-hnorm stream`, `--mtp-q4 all`, `--conversation-cache-mib 512`, `--conversation-cache-slots 2`, `--prompt-cache-spread`, `--spec 8`, `--lookup-chain 2`. Environment flags: `STRATA_KQ_DENSE_SM60=1`, `STRATA_KQ_EXPERT_SM60=1`, `STRATA_PATTN_SM60=1`, `STRATA_SELECT_SIMT=4`, `STRATA_SPEC_COST=1`, `STRATA_PF_SORTED_SEQ=1`, `STRATA_ENGINE_READY_S=1800`, `STRATA_PREFILL_LAYER_MAJOR=0`, `STRATA_NO_ARENA_THP=1`, `STRATA_DEQUANT_SIDE=1`, `STRATA_PREFILL_CPU_SHARE=auto`, `STRATA_KQ256=1`, `STRATA_HC_Q8=1`, `STRATA_PREFILL_RING=96`, `STRATA_I8_DEFER=1`, `STRATA_DENSE_MMQ=1`, `STRATA_ARGMAX_ROWS_SM70=1`. Note: `qwen4-35b-sm61.json` runs single-batch (no `--batch 2`), whereas the Round 2 profiling run (`R2-PROFILING-DATA.md`) and `qwen4-35b-sm61-multiagent.json` ran `--spec 6 --batch 2`, where slot 2 reserves ~1.30–1.43 GiB VRAM (~819–896 expert cache slots).

| Rank | ID | Subsystem / Target Files | Bottleneck | E2E Estimate | Risk | Target Metric |
|---:|---|---|---|---:|---|---|
| 1 | R3-P1 | `engine/src/kernels/cuda/i8_expert.cuh`, `iq_kernels.cu`, `prefill.cpp` | Expert Down `Q4_K` runs FP16/FP32 dequant + SGEMM instead of DP4A | Prefill +22–34% | High: quant math, reg pressure | Prefill 1,145–1,260 tok/s |
| 2 | R3-D1 | `verify_kernels.cu`, `verify.cpp`, `peer_experts.cpp`, run profile | Expert cache misses, GPU spin-wait, host DDR4/PCIe snoop | Decode +10–18%, Prefill +2–4% | Medium: cache budget, graph sync | Wait time <200 ms/P3 |
| 3 | R3-D2 | `kq_expert_sm60.cuh`, `kq_dense_sm60.cuh`, `kq_sm60_common.cuh` | Q5/Q6/Q4 decode still on XMAD/FMA | Decode +8–13% | High: unpack/parity | XMAD time well <522 ms |
| 4 | R3-P2 | `gemm.cu`, `prefill.cpp`, `kernels.cu`, `mmq_dense_sm61.cuh` | HC Q8→BF16 expansion, `bf16_to_f32`, narrow SGEMMs | Prefill +8–12% | High: HC parity | HC path <1.4 s/12.5K |
| 5 | R3-D3 | `fused_gr_sm60.cuh`, `cvec.cu`, GR callers | HC FP32 FMA and mini-launches | Decode +4–7% | Medium: rounding/fusion | GR+cvec <220 ms/P3 |
| 6 | R3-P3 | `mmq_dense_sm61.cuh`, `qsa_pattn.cu`, `prefill/kernels.cu` | GDDR5X latency, QSA gather, GDN recurrence | Prefill +4–7% | Med-high: occupancy | Combined 2,757 ms ↓ |

Estimates are interdependent and non-additive; all measurements and hypotheses must be verified A/B on the target GPU before merge.

---

## 1. Roofline & Bottleneck Diagnosis (GP102 `sm_61`)

### 1.1 Hardware Ceilings & Ridge Points

Peak ridge = peak compute / peak bandwidth. FP32: `11.34e12 / 484.4e9 = 23.41 FLOP/B`. INT8 DP4A: `45.36e12 / 484.4e9 = 93.64 OP/B`. At sustained 390–420 GB/s, effective ridges rise to 27.0–29.1 FLOP/B and 108–116.3 OP/B.

| Regs/Thread (256T = 8 Warps/CTA) | Regs/CTA | Theoretical CTAs (65,536 regs/SM) | Warp Residency (GP102 max 64 warps/SM) | Shared Memory Constraint |
|---:|---:|---:|---:|---|
| ≤64 | 16,384 | 4 | 50.0% (32/64 warps) | ≤24 KiB/CTA |
| ≤85 | 21,760 | 3 | 37.5% (24/64 warps) | ≤32 KiB/CTA |
| ≤128 | 32,768 | 2 | 25.0% (16/64 warps) | ≤48 KiB/CTA |

On `sm_61`, `shared_bytes <= 49,152` per CTA is a hard limit: 96 KiB/SM allows two 48 KiB CTAs, never a single 96 KiB CTA. Always verify `ptxas` register counts and actual occupancy alongside `__launch_bounds__`.

### 1.2 Prefill Roofline (FP32 / DP4A Pipe)

Model geometry (`engine/include/strata/core/geometries/q4_lite.hpp:10`, `geometry.hpp:26-66`): `n_embd=2048`; 40 layers (30 GDN + 10 QSA, interval 4); 256 routed experts, top-8; expert & shared FFN 512; QSA 16 Q-heads × 256 = 4096, 2 KV-heads; indexer 4×128, block 4; GDN 32 V-heads × 128 = 4096, 16 K-heads, conv 8192; HC=4, `HCN=8192`, `LR=256`.

| Component | OPs / Token | Share of Total OPs | Relevant Paths |
|---|---:|---:|---|
| Routed MoE | `40*8*3*(2*2048*512) = 4.027 GOP` | 47.4% | Gate/Up/Down; FP32 fallback is critical |
| Shared FFN + Router | ~0.545 GOP | 6.4% | Dense / Router |
| 30 GDN Layers | ~2.27 GOP | 26.7% | Recurrence, Conv, QKV/Out |
| 10 QSA Layers | ~0.95 GOP | 11.2% | Q/K/V, Score, Value |
| 80 HC Sites | `80*2*(2*8192*256)+inj ≈ 0.71 GOP` | 8.4% | Down/Up + Injection |
| **Total** | **~8.50 GOP/token** | **100%** | Analytical balance |

1. **MoE Experts:** 4.027 GOP/token, 36.2–47.9% of Round 2 prefill time (`10.91–12.32 TFLOPS` effective including FP16 dequant = FP32 ceiling). Moving `Q4_K` Down into INT8 `__dp4a` is the #1 structural speedup.
2. **Hyper-Connections:** ~0.71 GOP/token, ~16.9% of prefill time (2,169 ms per 12.5K chunk). Q8→BF16 scratch, 1,296 `bf16_to_f32_kernel` launches, and narrow `cublasSgemm` cap effective throughput at 4.11 TFLOPS (9.1% of DP4A peak).
3. **Dense DP4A MMQ:** ~3.15 GOP/token in ~2.65 s = 14.9–16.5 TOPS (33–36% of DP4A peak). At 108–113 regs/thread (2 CTAs/SM, 25% warp occupancy), adding global-to-register prefetch before `__syncthreads()` can hide GDDR5X latency.

### 1.3 Decode Roofline (GDDR5X, Issue, Host-Sync)

| Expert Tensor | GGUF Type | Bytes |
|---|---|---:|
| Gate | `IQ4_XS` | 557,056 |
| Up | `IQ4_XS` | 557,056 |
| Down | `Q4_K` | 589,824 |
| **Total per Expert Slot** | | **1,703,936 B (1.625 MiB)** |
| Resident Cache (`--batch 2`) | 3,027 slots | 4.8036 GiB (`29.56%` of 10,240 experts) |

P3 verify executes 63 `lm_head` calls per 256 tokens (~4.06 tokens/verify), reading ~3.5–3.8 GiB/verify (~95–102 GB/s E2E vs 280–340 GB/s inside local DP4A kernels). Dominant decode overhead:
1. `wait_flag_ge_kernel`: 409.7 ms (9,600 calls × 42.7 µs) — GPU spin waiting on host CPU expert-miss compute (1.704 MB / 40 GB/s DDR4 ≈ 42.6 µs).
2. Non-DP4A decode: 751.3 ms total — 522.2 ms XMAD (`Q5_K`/`Q6_K`/`Q4_K`) + 229.1 ms FP32 FMA (`fused_gr_sm60.cuh`).
3. Mini-launch overhead: `cvec_kernel` 79.4 ms / 3,159 launches (~25.1 µs/launch).

---

## 2. Ranked Round 3 Optimizations

### Rank 1 [R3-P1]: Native `sm_61` INT8 `__dp4a` MoE Expert Prefill (`Q4_K` Down)

- **Target:** Add `TD==12` (`Q4_K`) Down support in `engine/src/kernels/cuda/i8_expert.cuh:61-64` and instantiate `(23,12)` & `(12,12)` in `iq_kernels.cu:6967-7056`, gated by `STRATA_I8_Q4K_DOWN=1` (`sm_61` only; `sm_60` keeps fallback).
- **Layout & alignment:** `block_q4_K` is 144 B (16B-aligned stride): 16B header (`half2 dm` loaded unaligned-safe + `scales[12]`) followed by 16B-aligned `qs[128]` (8× `uint4`). Same 6-bit scale/min unpack as `TD==13`, no `qh` bitplane; fold min term `-(dmin * group_min) * q8_ds_y` once per 32-element subblock.
- **Shared memory & launch bounds:** On `sm_61`, enforce `TM=2` (`BM=32`, **39,952 B** smem ≤ 49,152 B; never `TM=4` = 51,216 B) with `__launch_bounds__(I8_NT, 2)` (target ≤128 regs, 0 spills, 2 CTAs/SM = 79,904 B ≤ 96 KiB/SM).
- **Optional Cold/Hot Split (`STRATA_PF_EXPERT_COLD_SPLIT=1`):** Route small-token groups (`1 <= M_e <= 8`) to `NCM=8` DP4A decode kernels to avoid `BM=16/32` padding waste (defer until M-histogram justifies).

### Rank 2 [R3-D1]: Expert Cache Budget, Fused Wait-on-Copy & PCIe Snoop Backoff

- **Target:** Reduce 409.7 ms `wait_flag_ge_kernel` overhead (`verify_kernels.cu:1388-1403`, `verify.cpp:493-525, 2881-2959`).
- **Actions:**
  1. Evaluate `--batch 1` single-stream profile (frees ~1.3–1.43 GiB VRAM → +819–896 expert cache slots).
  2. Enable `STRATA_FUSE_WAIT=2` (folds plan wait into `wait_copy_i32_from_mapped`), skip dead `m_flagB_` / `p_ptr2` launches when `--pcie-frac 0` (`STRATA_SKIP_DEAD_PCIE_WAIT=1`), and add `sm_61` `clock64()` polling backoff (`STRATA_WAIT_BACKOFF_SM61=1`, no `__nanosleep` on Pascal) with `__threadfence_system()`.

### Rank 3 [R3-D2]: `sm_61` DP4A Decode GEMVs (`Q4_K` Down + `Q5_K`/`Q6_K` Dense)

- **Target:** Replace 522.2 ms of XMAD decode kernels behind `STRATA_KQ_KQUANT_DP4A=1` (`sm_61` runtime + `__CUDA_ARCH__ >= 610` compile guard; `sm_60` keeps XMAD).
- **Q4_K Expert Down (`kq_expert_sm60.cuh`):** `down_kq_kernel_dp4a<12, 8>` with `NCM=8` (halves weight reads at 5–8 verify tokens), 16B-aligned `uint4` loads for `qs`, unpack nibbles before column loop, XOR-swizzled Q8 smem (`lb * 2 + (i ^ ((lb >> 2) & 1))`), fold min term once per 32-element subblock via `q8.ds.y`.
- **Q5_K & Q6_K Dense (`kq_dense_sm60.cuh`):**
  - `Q5_K (13)`: 176 B (16B-aligned), `uint4` `qs` + aligned `uint32_t` `qh`, unpack/LOP3 before `NCOLS` loop, fold min via `q8.ds.y`, GP102 grid cap `336` (`28 SMs × 12`).
  - `Q6_K (14)`: 210 B (**only 2B-aligned** — never raw `uint4`/`uint2`!), use `load32_q6` / `__funnelshift_r`, form unsigned `u6 = ql | (qh << 4)` in `[0..63]`, precompute `int16_t sum16[2]` in `stage_tile`, and apply `sc_16 * (dp4a_sum - 32 * sum16)` per 16-lane subblock.

### Rank 4 [R3-P2]: Hyper-Connection Prefill `Q8_0` MMQ & GR `uint4` Vectorization

- **Target:** Eliminate `Q8→BF16` expansion, `bf16_to_f32_kernel` (205.7 ms), and narrow FP32 SGEMMs (829.9 ms) behind `STRATA_HC_PREFILL_Q8_MMQ=1` (`prefill.cpp`, `gemm.cu`, `mmq_dense_sm61.cuh`, `prefill/kernels.cu`).
- **Actions:** Feed `wd->hc_q8` / `wu->hc_q8` (`Q8_0`) directly into `gemm_dp4a_sm61_kernel<8>` with BF16 activation quantization (`quant_f16_to_q8_kernel<false, true>`) preserving exact `gr_norm_rs → Down → gr_silu → Up → Inject → gr_mix_r` order; vectorize `gr_mix_r_kernel` & `gr_write_norm_rs_kernel` to 16B `uint4` with strict `(N & 7) == 0` and 16B alignment guards.

### Rank 5 [R3-D3]: Decode HC DP4A & `cvec` Vectorization

- **Target:** Replace 229.1 ms FP32 FMA in `fused_gr_sm60.cuh` and 79.4 ms scalar `cvec_kernel` (`cvec.cu`, `verify.cpp`, `layer.cpp`).
- **Actions:** Behind `STRATA_GR_DP4A_SM61=1`, compute FP32 `ssg` RMSNorm before staging `xs` as `int8_t` + per-32-elem `float` scale (3.56× smaller smem: 9.2 KB vs 32.8 KB at `T=8`), feed `q8_warp_load4` straight to `__dp4a`, and guard `inj_bf16` in FP32. Behind `STRATA_CVEC_VEC4=1`, vectorize `cvec_kernel` to `float4` (`128` threads, 16B alignment guards) and fuse last-layer `gr_write` + `cvec_apply(write=false)` into a single `cvec_apply(write=true)`.

### Rank 6 [R3-P3]: Wave 4 Cross-Field Micro-Tuning

1. **Dense MMQ Software Pipeline (`mmq_dense_sm61.cuh`):** Double-buffered register prefetch (`fragA[2]`, `fragB[2]`) to hide GDDR5X latency on `Q5_K`/`Q8_0` without exceeding 128 regs/thread.
2. **QSA Score 3-CTA & Direct INT8 DP4A (`qsa_pattn.cu`):** `#if __CUDA_ARCH__ == 610 __launch_bounds__(256, 3)` (≤85 regs, 37.5% warp occupancy) and optional direct INT8 DP4A score against `--kv int8`.
3. **GDN Recurrence Pipeline (`prefill/kernels.cu`):** Two-stage register pipeline on `gdn_rec_cols_pipe_kernel` (`__launch_bounds__(128, 4)`, ≤128 regs, exact recurrence order).

---

## 3. Implementation Waves, Verification Gates & Anti-Roadmap

### 3.1 Staged Rollout & Feature Flags

| Wave | Scope | Feature Flags |
|---|---|---|
| 1 | R3-P1 `Q4_K` Down; `--batch 1` budget profile | `STRATA_I8_Q4K_DOWN=1` |
| 2 | R3-D2 `Q5_K`/`Q6_K`/`Q4_K` DP4A; R3-D1 wait fusion | `STRATA_KQ_KQUANT_DP4A=1`, `STRATA_FUSE_WAIT=2` |
| 3 | R3-P2 HC Prefill Q8 MMQ; R3-D1/D3 GR DP4A + `cvec` | `STRATA_HC_PREFILL_Q8_MMQ=1`, `STRATA_GR_DP4A_SM61=1`, `STRATA_CVEC_VEC4=1`, `STRATA_SKIP_DEAD_PCIE_WAIT=1`, `STRATA_WAIT_BACKOFF_SM61=1` |
| 4 | R3-P3 pipeline / QSA 3-CTA / GDN pipe; cold expert split | `STRATA_PF_EXPERT_COLD_SPLIT=1` + per-kernel toggles |

### 3.2 Hard PTXAS, SASS & Numerical Gates

- **PTXAS (`-DCMAKE_CUDA_ARCHITECTURES=61 -Xptxas -v`):** **0 B spill stores / 0 B spill loads** across all new kernels; dynamic/static shared memory ≤ 49,152 B/CTA.
- **SASS (`cuobjdump --dump-sass`):** Must emit `IDP.4A.S8.S8` with zero unintended `HFMA2` on `sm_61`; `sm_60` must retain XMAD/FP32 fallbacks.
- **Numerics:** Decode rel L2 `< 1e-5`, prefill MMQ `< 5e-3`, 100% coherent greedy outputs, and **2/2 verbatim needle recall** at 91K (`ORION-KESTREL-7492`, `COBALT-VORTEX-3819`) + 232K stress gate.

### 3.3 Anti-Roadmap (Explicitly Rejected on 11 GiB `sm_61`)

1. **`STRATA_KV_MAIN_OFF=1` / `STRATA_EMBED_VRAM=1` on 11 GiB:** Measured `-17.4%` prefill and `-51.5%` decode due to expert cache eviction (`3,027 → 910` slots).
2. **FP16 Math (`cublasHgemm`, `HFMA2`, `SIMT=3`):** GP102 FP16 is 1:64 (0.18 TFLOPS) with no Tensor Cores.
3. **Shared memory > 48 KiB/CTA:** Forbidden on Pascal (`i8_expert TM=4` = 51,216 B triggers `cudaErrorInvalidValue`).
4. **`__nanosleep()` in spin-wait kernels:** Volta (`sm_70+`) only; does not compile on `sm_61`.
5. **Synchronous same-layer `--pcie-frac > 0` in decode:** PCIe 3.0 x16 transfer (~142 µs) is slower than CPU DDR4 miss compute (~42.7 µs).
6. **Unaligned `uint4`/`uint2` on `block_q6_K` (210 B, `210 % 4 = 2`) or `block_iq4_xs` (136 B, `136 % 16 = 8`):** Risks misaligned access / IMA crash; use `load32_q6` / `uint2` (`LDG.64`) respectively.
7. **1 CTA/SM mega-tiles (>128 regs at 256T) in `mmq_dense_sm61`:** 12.5% warp occupancy cannot hide Pascal GDDR5X latency without `cp.async`.
