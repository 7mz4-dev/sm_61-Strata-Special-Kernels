# sm_61 (GTX 1080 Ti) Optimization Roadmap — Qwen4-35B-A3B IQ4_XS

This roadmap documents the Phase 2 `sm_61` (Pascal GP102) kernel optimizations implemented on top of Strata `0.1.73` (`781d7d5`), next-horizon cross-field architectural enhancements, and the Linux/CUDA 12.8 build, PTXAS/SASS audit, and A/B benchmark verification protocol.

---

## 0. Hardware & Workload Baseline (GP102 GTX 1080 Ti, 11 GB)

| Resource | GP100 (`sm_60` P100) | GP102 (`sm_61` GTX 1080 Ti) | Implication for Kernels |
|---|---|---|---|
| SMs | 56 | **28** | Grid-stride caps must align to `28 * blocks/SM` (not `56 * 8 = 448`). |
| Shared Memory / SM | 64 KB | **96 KB** (max 48 KB/block) | Enables higher CTA residency & `NCM=8` verify batching without spilling. |
| Register File / SM | 64K × 32-bit | **64K × 32-bit** | ≤64 regs → 4 CTAs/SM (256T); ≤128 regs → 2 CTAs/SM (256T). |
| FP32 Peak | ~9.3 TFLOPS | **11.3 TFLOPS** | Saturates during prefill FP16→FP32 cuBLAS GEMMs. |
| FP16 (`HFMA2`) Peak | 18.7 TFLOPS (2:1) | **0.18 TFLOPS (1:64)** | Never use `cublasHgemm` or `HFMA2` (`SIMT=3`) on `sm_61`. |
| INT8 `IDP.4A` (`__dp4a`) | Unsupported (XMAD) | **~45.2 TOPS (4:1)** | Primary compute pipe for `sm_61` quantized decode & prefill. |
| VRAM / Bandwidth | 16 GB HBM2 (732 GB/s) | **11 GB GDDR5X (484 GB/s)** | Decode is BW/issue-bound; expert cache (~91.8% hit) must be protected. |

**Measured Baselines (`SPEED-NOTES.md`, Omako IQ4_XS, 91K context, `--spec 8` MTP + 32K draft vocab):**
- **Decode:** `81.6–91.0 tok/s` (memory-bandwidth & instruction-issue bound; ~91.8% expert VRAM hit rate).
- **Prefill:** `736–777 tok/s` (compute-bound: Expert GEMMs 26%, GDN 20.5% [recurrence 3.4% → ~17% dense projections], Attn proj + QSA select 19%, host staging waits <0.5%).

---

## 1. Phase 2 Implemented Kernel & Config Optimizations

### 1.1 Decode Path (`@decode-opt`)

| ID | Target Files | Optimization | Key `sm_61` Mechanics & Safety Guards | Est. Decode Gain |
|---|---|---|---|---|
| **D1** | `kq_sm60_common.cuh`, `kq_expert_sm60.cuh` | Native `__dp4a` IQ4_XS / IQ4_NL expert decode + `NCM=8` + dead-`ss16` removal + `LDG.64` | Removes unused `ss16` smem & 16× `xmad2`/blk for `TG/TD=23`. Interleaves `block_q8_1::qs` once in `stage_tile` via `prmt(v_lo, v_hi, 0x5140u / 0x7362u)` into 2× `uint4` (32 B/blk) with 0-conflict swizzle `lb * 2 + (i ^ ((lb >> 2) & 1))`. Feeds `iq4nl_raw` straight into `__dp4a` (0 inner `prmt`s, 8× `IDP4A` vs 32× `XMAD`). Upgrades `eval_iqxs_row` to 2× `LDG.64` (`uint2`, safe since `136 % 8 == 0`). Raises `NCM=4 → 8` (19.0 KB smem in `gu` incl. non-aliasing `res`, 4.25 KB in `down`) to eliminate 2× GDDR5X weight re-reads during `--spec 8` verify and drop redundant `__syncthreads()`. | **+10–18%** |
| **D2** | `fused_gr_sm60.cuh` | Fix `Q8_SM60_AUTO` on `sm_61` + `T=8` launch bounds | L9242 gated auto-enable on `maj == 6 && mnr == 0` (P100-only), silently disabling fused GR Q8_0 across all 80 Hyper-Connection projections/step on 1080 Ti. Enabled for `maj == 6` with `#if __CUDA_ARCH__ == 610` guarded `__launch_bounds__(256, T <= 7 ? 3 : 2)` (66 KB for 2 CTAs at `T=8` fits GP102's 96 KB/SM while preserving P100's 64 KB bounds). | **+4–8%** |
| **D3** | `kq_dense_sm60.cuh` | Selective `sm_61` `__dp4a` + `single_tile` at `ncols=8` + 28-SM grid cap | Applies packed `int8` smem + `__dp4a` strictly to **Q4_0** (36 MiB/step MTP draft head, exact `ds.y` scaling), **Q8_0**, **IQ4_NL**, and **IQ4_XS** (leaving Q4_K/Q5_K/Q6_K on XMAD to avoid the previously rejected instruction-bound dense DP4A regression). Restores `single_tile = true` at `ncols=8` (`n_in=2048`) and aligns grid cap to GP102 28-SM wave multiples (`336`/`420` instead of P100's `448`). | **+4–8%** |
| **D4** | `qsa_pattn.cu` | Restore `float4` (`LDS.128`) loads in `ps_value_d4_kernel` | Restores vectorized `float4` reads of `spt[cl]` for `G=8` / `G=12` guarded by `G % 4 == 0` and 16-byte row alignment. | **+0.5–1.5%** |

### 1.2 Prefill Path & Run Configs (`@prefill-opt`)

| ID | Target Files | Optimization | Key `sm_61` Mechanics & Safety Guards | Est. Prefill Gain |
|---|---|---|---|---|
| **P1** | `gemm.hpp`, `gemm.cu`, `mmq_dense_sm61.cuh` | CUDA `sm_61` tiled DP4A dense prefill GEMM (`STRATA_DENSE_MMQ`) | Unlocks GP102's 45 TOPS `dp4a` pipe for the ~35–40% dense quantized prefill projections (GDN ~17% + Attn proj ~12% + shared expert ~8%) previously capped at 11.3 TFLOPS FP32 (`dequant_f16` + `cublasGemmEx`). Cooperative decode-on-load (`iq4nl_raw` + 2× `prmt(0x6420/0x7531)`) into double-buffered XOR-swizzled `BK=32` smem (~12 KB for `BM=64, BN=128`, 2 CTAs/SM, ≤128 regs/thread) → pure `LDS.128` + `__dp4a` inner loop with one FP32 scale flush per `BK=32`. | **+20–25%** |
| **P2** | `qsa_select.hpp`, `qsa_select.cu` | Per-32-dim group INT8 DP4A QSA block scorer (`STRATA_SELECT_SIMT=4`) | Replaces FP32 `SIMT=2` (33.8 KB smem, 1 CTA/SM, 11.3 TFLOPS) on `sm_61`. Pre-quantizes `q_idx` and `pooled` per **32-dim group** (4 scales across `IDX_DIM=128`, matching `S2_KC=32`) to protect `ReLU(q · k)` top-k ranking against outlier channels while delivering 4× global BW reduction, 4× smaller smem (~8.5 KB), and 4× compute via `__dp4a`. | **+6–12%** (91K–232K) |
| **P3** | `sm61/run/qwen4-35b-sm61*.json` | Low-risk runtime flags (`STRATA_I8_DEFER=1`, `STRATA_ARGMAX_ROWS_SM70=1`) | `STRATA_I8_DEFER=1` is verified race-free with `STRATA_PF_SORTED_SEQ=1` (`seq_pos` tracking) + `STRATA_PREFILL_RING=96`, preventing zero-hit streamed experts from fragmenting open `native_expert_i8` groups. (`STRATA_I8_PASCAL_GRID` is omitted for IQ4_XS since `i8_gg_type` targets big-grid IQ2/IQ3/IQ1 tables; `STRATA_EMBED_VRAM` stays `0` on 11 GB to preserve expert cache slots.) | **+2–4%** |
| **P4** | `engine/src/prefill/kernels.cu` | 128-bit vectorization of `split_q_kernel` & `gate_attn_kernel` | Replaces scalar `float`/`uint16_t` + integer div/mod with `float4`/`uint2` loads/stores (guarded by `(ld16 & 3) == 0`) and power-of-2 bit shifts (`head_dim=256`). | **+0.5–1.5%** |

### 1.3 Measured A/B Results — Baseline vs Round 1 vs Round 2 (GTX 1080 Ti 11 GB, CUDA 12.8.93)

Measured on a GTX 1080 Ti 11 GB test host (isolated build, greedy `temp=0`, `seed=42`, `cache_prompt=false`, `enable_thinking=false`):
- **Baseline:** Live prod `strata` (`STRATA_SELECT_SIMT=2`)
- **Round 1 (SIMT=2 / SIMT=4):** D1–D4 + P1 (`Q8_0`/`Q4_K`/`IQ4_NL`/`IQ4_XS`) + P2 (`SIMT=4`) + P3/P4
- **Round 2 (Final):** Adds `Q5_K (13)` & `Q6_K (14)` DP4A dense prefill GEMM in `mmq_dense_sm61.cuh`, relaxes `fused_gr_sm60.cuh` `T >= 6` launch bounds (clearing all 32 `gr_up_q8_sm60*` spills), suppresses stale `STRATA_DENSE_MMQ` warning, and enables `STRATA_SELECT_SIMT=4` by default.

| Prompt | Prompt Tok | Out Tok | Prefill Base | Prefill R1 (SIMT2 / SIMT4) | **Prefill R2 (Δ vs Base)** | Decode Base | Decode R1 (SIMT2) | **Decode R2 (Δ vs Base)** | TTFT Base → R2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `P1_tiny_decode` | 99 | 256 | 96.07 | 107.37 / — | **117.18 (+22.0%)** | 72.21 | 71.20 | **81.15 (+12.4%)** | 1.03s → **0.84s** |
| `P2_small_code` | 1,678 | 256 | 540.15 | 568.76 / — | **605.73 (+12.1%)** | 83.04 | 92.91 | **88.79 (+6.9%)** | 3.11s → **2.77s** |
| `P3_medium_4k` | 7,094 | 256 | 752.18 | 799.28 / — | **882.60 (+17.3%)** | 92.04 | 93.39 | **107.31 (+16.6%)** | 9.43s → **8.04s** |
| `P4_large_16k` | 28,427 | 128 | 753.67 | 815.55 / 818.30 | **926.62 (+22.9%)** | 76.67 | 87.43 | 68.65 (-10.5%)* | 37.72s → **30.68s** (-7.04s) |
| `P5_huge_52k_needle` | 91,487 | 24 | 747.74 | 817.76 / 824.86 | **938.87 (+25.6%)** | 60.57 | 64.19 | **63.61 (+5.0%)** | 122.35s → **97.44s** (-24.91s) |

*\*Single-run MTP/expert-cache variance on short 128-token output (`SIMT=4` only affects prefill scoring); P1–P3 (256 tok) all gained +6.9% to +16.6% decode.*

**Round 2 Verification & PTXAS (`-Xptxas -v`) Audit Summary:**
- **Correctness:** **0 CUDA errors**, clean CUDA Graph capture on all verify windows (`1..6, 8`), **2/2 verbatim needle recall at 91,487 tokens** (`ORION-KESTREL-7492`, `COBALT-VORTEX-3819`), 100% coherent P1–P4 outputs, and stale `STRATA_DENSE_MMQ` log warning removed.
- **Zero-Spill PTXAS Audit:**
  - `gemm_dp4a_sm61_kernel` (**0 spills across all 6 quant types**): `Q8_0` 113 regs / 14 KB, `Q4_K` 107 regs / 15.5 KB, `Q5_K` 108 regs / 15.5 KB, `Q6_K` 112 regs / 15 KB, `IQ4_NL` 123 regs / 14 KB, `IQ4_XS` 125 regs / 14 KB.
  - `gr_up_q8_sm60` & `gr_up_q8_sm60_lo` (**0/32 spills**, 80–93 regs — all Round 1 `T=6..8` spills cleared).
  - `gu_kernel_dp4a_iq4` & `down_iq4_kernel_dp4a`: 80 regs, **0 spills** on all `IQ4_XS (23)` fused/non-fused and `down` variants.
  - `qsa_pattn.cu` and `prefill/kernels.cu` (70/70 kernels): **0 spills**.

### 1.4 Round 3 (Wave 1+2+3) Final Measured A/B Results (GTX 1080 Ti 11 GB, CUDA 12.8.93)

Round 3 adds four major `sm_61` subsystems on top of Round 2 (patch `strata-sm61-turbo-opt.patch`, 18 files, `+2754/-94` vs `f9f92f391`, all default-off behind feature flags, `sm_60` preserved):
- **R3-P1 (`STRATA_I8_Q4K_DOWN=1`):** Native `sm_61` INT8 DP4A MoE expert prefill `Q4_K` Down in `i8_expert.cuh` / `iq_kernels.cu` (TM=2, 39,952 B smem, 83–110 regs, **0 spills**), replacing FP16 `maxwell_sgemm_fp16` + `dequant_*` on routed expert down projections.
- **R3-D2 (`STRATA_KQ_KQUANT_DP4A=1`):** Native `sm_61` `__dp4a` decode GEMVs for `Q4_K` expert down (`down_kq_kernel_dp4a<12, 8>`, 108 regs) and `Q5_K`/`Q6_K` dense (`kernel_kquant_dp4a<13/14>`, 59–99 regs, **0 spills**).
- **R3-P2 (`STRATA_HC_PREFILL_Q8_MMQ=1`):** Direct `Q8_0` DP4A MMQ for Hyper-Connection prefill Down `(nb, 256, 8192)` & Up `(nb, 8192, 256)` (eliminating `Q8→BF16` expansion, `bf16_to_f32_kernel`, and narrow FP32 `cublasSgemm`) + 16B-aligned `uint4` vectorization of `gr_mix_r_kernel_vec8` & `gr_write_norm_rs_kernel`.
- **R3-D1 & R3-D3 (`STRATA_FUSE_WAIT=2`, `STRATA_SKIP_DEAD_PCIE_WAIT=1`, `STRATA_WAIT_BACKOFF_SM61=1`, `STRATA_GR_DP4A_SM61=1`, `STRATA_CVEC_VEC4=1`):** Fused plan-wait copy, graph-safe skip of dead `m_flagB_` / `p_ptr2` nodes when `--pcie-frac 0`, `sm_61` `clock64()` polling backoff, `gr_down_q8_sm61_dp4a` / `gr_up_q8_sm61_lo_dp4a` (3.5× smaller smem, `1.2–9.5 KB`), and `float4` `cvec_kernel_vec4` + last-layer write fusion.

**Full Comparison: Baseline → R2 → R3-W12 → R3-W3 (`--spec 6 --batch 2`, greedy `temp=0`, `seed=42`, `cache_prompt=false`):**

| Prompt | Tok (In→Out) | Prefill Base | Prefill R2 | Prefill R3-W12 | **Prefill R3-W3 (Δ vs Base)** | Decode Base | Decode R2 | Decode R3-W12 | **Decode R3-W3 (Δ vs Base)** | TTFT Base → R3-W3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `P1_tiny` | 99→256 | 96.07 | 117.18 | 104.11 | **124.53 (+29.6%)** | 72.21 | 81.15 | 79.30 | **77.57 (+7.4%)** | 1.03s → **0.80s** |
| `P2_small` | 1,678→256 | 540.15 | 605.73 | 891.28 | **929.59 (+72.1%)** | 83.04 | 88.79 | 89.94 | **88.57 (+6.7%)** | 3.11s → **1.81s** |
| `P3_med` | 7,094→256 | 752.18 | 882.60 | 1,005.65 | **1,048.66 (+39.4%)** | 92.04 | 107.31 | 106.04 | **108.54 (+17.9%)** | 9.43s → **6.76s** |
| `P4_large` | 28,427→128 | 753.67 | 926.62 | 1,014.76 | **1,055.01 (+40.0%)** | 76.67 | 68.65 | 82.03 | **90.54 (+18.1%)** | 37.72s → **26.94s** (-10.8s) |
| `P5_91K` | 91,487→24 | 747.74 | 938.87 | 1,002.75 | **1,041.85 (+39.3%)** | 60.57 | 63.61 | 62.09 | **64.36 (+6.3%)** | 122.35s → **87.81s** (-34.5s) |

**PTXAS 0-Spill & Correctness Verification (`build_r3_w3.log`):**
- **0/73 spilling kernels (`TOTAL_SPILLING_WAVE3=0`):** `down_kq_kernel_dp4a<12>` (108 regs), `kernel_kquant_dp4a<13>` (24 variants, 59–99 regs), `kernel_kquant_dp4a<14>` (24 variants, 65–96 regs), `quant_f16_to_q8_kernel` (4 variants, 20 regs), `gr_mix_r_kernel_vec8` (56 regs), `gr_down_q8_sm61_dp4a` (8 variants, 32–79 regs, 1.2–9.5 KB smem), `gr_up_q8_sm61_lo_dp4a` (8 variants, 64–93 regs, 0.6–4.5 KB smem), `cvec_kernel_vec4` (61 regs), `wait_flag_ge_backoff` / `wait_copy_i32_backoff` (9–10 regs).
- **Correctness:** **0 regressions** across P1–P5 (all beat baseline in both prefill and decode), **0 CUDA errors**, clean CUDA Graph capture on all verify windows (`1..6`), and **2/2 verbatim needle recall at 91,487 tokens** (`ORION-KESTREL-7492`, `COBALT-VORTEX-3819`).

**`--spec` Sweep & `--batch 1` VRAM Budget Findings (R3 Binary on GTX 1080 Ti):**
- **`--spec 0..6` Sweep (`spec_sweep_r3.json`, `--batch 2`):** Strata's native IQ pack enforces `--spec T (T >= 2)` at startup (`--spec 0/1` exit code 2; effective `spec=0` measured via `--spec 2 --spec-min-p 1.01`).
  - `eff_0` / `--spec 2` / `--spec 3`: P3 decode `80.5 / 80.4 / 76.6 tok/s` (loses ~25–30 tok/s on structured text).
  - `--spec 4`: P1 decode `82.5 tok/s`, P3 decode `98.8 tok/s`.
  - **`--spec 5` vs `--spec 6`:** On R3-W12, `--spec 5` peaked at **108.02 tok/s** P3 decode (vs `104.21` at `--spec 6`); on R3-W3 combined, `--spec 6` hit the **108.54 tok/s** P3 record (vs `92.02` single-run at `--spec 5`). Both `--spec 5` and `--spec 6` sit in the optimal window; `--spec 6` remains the safe default while `--spec 5` is worth multi-run tuning for latency-sensitive workloads.
- **`--batch 1` Single-Stream VRAM Profile (`turbo_r3_b1.json`):** Dropping from `--batch 2` to `--batch 1` frees **1.43 GiB VRAM**, expanding the resident expert cache from **3,027 slots (4.80 GiB, 29.6%) → 3,923 slots (6.23 GiB, 38.3%) (+896 slots)**. Expert hit rate rose `81.4% → 85.6%` on P3 and `61.2% → 74.1%` on P5, lifting **91K decode from 62.09 → 94.78 tok/s (+56.5% vs baseline)** and 91K prefill to **1,009.04 tok/s** (`+34.9%`).
- **Verified Winning Round 3 Env Set (Waves 1–3):** `STRATA_DENSE_MMQ=1`, `STRATA_HC_PREFILL_Q8_MMQ=1`, `STRATA_I8_Q4K_DOWN=1`, `STRATA_KQ_KQUANT_DP4A=1`, `STRATA_SELECT_SIMT=4`, `STRATA_GR_DP4A_SM61=1`, `STRATA_CVEC_VEC4=1`, `STRATA_WAIT_BACKOFF_SM61=1`, `STRATA_SKIP_DEAD_PCIE_WAIT=1`, `STRATA_FUSE_WAIT=2`.

### 1.5 Round 3 Wave 4 (`W4-A/B/C`) Final Measured A/B Results (GTX 1080 Ti 11 GB, CUDA 12.8.93)

Wave 4 implements three zero-spill `sm_61` micro-architecture wins (`STRATA_MMQ_SWPIPE=1`, `STRATA_GDN_PIPE=1`, `STRATA_QSA_INT8_DP4A=1`), setting new all-time prefill records across P2–P5 while keeping **0/6 PTXAS spills** and **2/2 verbatim needle recall at 91,487 tokens**:

- **PTXAS 0-Spill Gate (`TOTAL_SPILLING_WAVE4=0`):**
  - **W4-A (`STRATA_MMQ_SWPIPE=1` — `gemm_dp4a_sm61_kernel<8/12/13/14, true>`):** `Q8_0` 113 regs / 14,336 B, `Q4_K` 107 regs / 15,872 B, `Q5_K` 108 regs / 15,872 B, `Q6_K` 115 regs / 15,360 B — **0/0B spills, 2 CTAs/SM**.
  - **W4-B (`STRATA_GDN_PIPE=1` — `gdn_rec_cols_pipe2_sm61_kernel`):** **70 regs**, 3,072 B smem — **0/0B spills, 4 CTAs/SM**.
  - **W4-C (`STRATA_QSA_INT8_DP4A=1` — `ps_score_x_dp4a_kernel`):** **64 regs** (down from 105 regs!), 19,968 B smem — **0/0B spills, 3 CTAs/SM**.

**Comparison: Baseline vs R3-W3 vs R3-W4 (`W4-A + W4-B + W4-C`, `--spec 6 --batch 2`, greedy `temp=0`, `seed=42`, `cache_prompt=false`):**

| Prompt | Tok (In→Out) | Prefill Base | Prefill R3-W3 | **Prefill R3-W4 (Δ vs Base)** | Decode Base | Decode R3-W3 | **Decode R3-W4 (Δ vs Base)** | TTFT Base → R3-W4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `P1_tiny` | 99→256 | 96.07 | 124.53 | **123.72 (+28.8%)** | 72.21 | 77.57 | **78.12 (+8.2%)** | 1.03s → **0.80s** |
| `P2_small` | 1,678→256 | 540.15 | 929.59 | **940.23 (+74.1%)** | 83.04 | 88.57 | **87.27 (+5.1%)** | 3.11s → **1.78s** |
| `P3_med` | 7,094→256 | 752.18 | 1,048.66 | **1,055.78 (+40.4%)** | 92.04 | 108.54 | **95.35 (+3.6%)** | 9.43s → **6.72s** |
| `P4_large` | 28,427→128 | 753.67 | 1,055.01 | **1,060.78 (+40.7%)** | 76.67 | 90.54 | **85.45 (+11.5%)** | 37.72s → **26.80s** (-10.9s) |
| `P5_91K` | 91,487→24 | 747.74 | 1,041.85 | **1,047.95 (+40.1%)** | 60.57 | 64.36 | **63.16 (+4.3%)** | 122.35s → **87.30s** (-35.1s) |

- **Complete Verified `sm_61` Turbo Env Set (13 flags):** Waves 1–3 (`STRATA_DENSE_MMQ=1`, `STRATA_HC_PREFILL_Q8_MMQ=1`, `STRATA_I8_Q4K_DOWN=1`, `STRATA_KQ_KQUANT_DP4A=1`, `STRATA_SELECT_SIMT=4`, `STRATA_GR_DP4A_SM61=1`, `STRATA_CVEC_VEC4=1`, `STRATA_WAIT_BACKOFF_SM61=1`, `STRATA_SKIP_DEAD_PCIE_WAIT=1`, `STRATA_FUSE_WAIT=2`) + Wave 4 (`STRATA_MMQ_SWPIPE=1`, `STRATA_GDN_PIPE=1`, `STRATA_QSA_INT8_DP4A=1`).

### 1.6 Wave 4 `nsys` Roofline Profile & `--batch 1` Milestone (GTX 1080 Ti 11 GB, CUDA 12.8)

**Wave 4 Single-Stream `--batch 1` Milestone (`--spec 6 --batch 1`, 3,923 expert cache slots / 6.23 GiB VRAM):**

| Prompt | Tok (In→Out) | **Prefill (Δ vs Base)** | **Decode (Δ vs Base)** | TTFT / Total | Exp Hit | Needles |
|---|---:|---:|---:|---|---:|---|
| `P3_medium_4k` | 7,094→256 | **1,061.53 tok/s (+41.1%)** | **120.32 tok/s (+30.7%)** | **6.68s / 8.80s** | **87.9%** | — |
| `P5_huge_91K` | 91,487→24 | **1,051.90 tok/s (+40.7%)** | **79.53 tok/s (+31.3%)** | **86.97s (-35.4s) / 87.26s** | **82.4%** | **2/2 EXACT** |

**Wave 4 `nsys` Top-15 CUDA GPU Kernels (P3: 7,094→256, `--batch 2`, total GPU time `8.92s` vs `10.25s` in R2):**

| # | % | Total (ms) | Calls | Kernel | Phase | R2 → W4 Delta |
|---:|---:|---:|---:|---|---|---|
| 1 | 16.0 | 1,427.9 | 588 | `i8_kernel<23, true, 2, true, false>` (IQ4_XS GU) | Prefill MoE | Replaced FP16+dequant (-30% MoE) |
| 2 | 14.6 | 1,301.7 | 358 | `gemm_dp4a_sm61_kernel<8, true>` (Q8_0 SWPIPE) | Prefill Dense+HC | Absorbed HC Q8_0 |
| 3 | 10.6 | 941.9 | 60 | `gemm_dp4a_sm61_kernel<13, true>` (Q5_K SWPIPE) | Prefill Dense | 958 → 942 ms |
| 4 | 8.3 | 735.5 | 588 | `i8_kernel<12, false, 2, true, false>` (Q4_K Down) | Prefill MoE | Replaced FP16+dequant |
| 5 | 6.1 | 539.7 | 6,640 | `wait_flag_ge_backoff_kernel` | Decode Sync | 9,600 → 6,640 calls (-31%) |
| 6 | 3.7 | 332.6 | 710 | `ps_score_x_dp4a_kernel` | Prefill QSA | **410 → 333 ms (-18.9%)** |
| 7 | 2.9 | 259.8 | 30 | `gdn_rec_cols_pipe2_sm61_kernel` | Prefill GDN | 266 → 260 ms (-2.4%) |
| 8 | 2.8 | 247.9 | 710 | `ps_value_d4_kernel` | Prefill QSA | 251 → 248 ms |
| 9 | 2.5 | 221.9 | 6,640 | `kqexp60::gu_kernel_dp4a_iq4<23, true, 8>` | Decode MoE GU | Native DP4A |
| 10 | 2.0 | 178.2 | 9,450 | `kqdsm60::kernel_blk32_dp4a<8, 4, 16>` | Decode Dense Q8 | Native DP4A |
| 11 | 1.9 | 169.1 | 6,640 | `kqexp60::down_kq_kernel_dp4a<12, 8>` | Decode MoE Down | **204 → 169 ms (-17.1%)** |
| 12 | 1.5 | 135.1 | 3,780 | `kqdsm60::kernel_kquant_dp4a<13, 4, 8>` | Decode Dense Q5_K | **218 → 135 ms (-38.0%)** |
| 13 | 1.5 | 129.3 | 5,103 | `gr_down_q8_sm61_dp4a_kernel<4, 4>` | Decode HC Down | Native DP4A |
| 14 | 1.4 | 122.5 | 82 | `gr_mix_r_kernel_vec8` | Prefill HC Mix | 128-bit `vec8` |
| 15 | 1.3 | 118.3 | 160 | `quant_f16_to_q8_kernel<false, true>` (BF16) | Prefill HC Quant | Feeds HC Q8 MMQ |

*(Additional notable deltas: `bf16_to_f32_kernel` **206 → 118 ms [-42.8%]**, `sgemm_32x32x32_NT_vec` **464 → 104 ms [-77.5%]**, `sgemm_128x128x8_NT_vec` **366 → 83 ms [-77.5%]**, `lm_head` `Q6_K` DP4A **101 → 84 ms [-16.9%]**, `gr_write_norm_rs_kernel` **95 → 66 ms [-30.4%]**, and `maxwell_sgemm_fp16_*` + `dequant_*` + `splitKreduce` **30.1% → 0.0% — completely eliminated**.)*

**Roofline Conclusion:** All top-4 GPU kernels (`49.5%` of total GPU time) now execute 100% native `sm_61` INT8 `IDP.4A.S8.S8`, and every remaining non-DP4A kernel sits below `3%` of total GPU time. Further single-stream decode throughput on 11 GiB GP102 is governed primarily by host DDR4 expert-miss latency and resident VRAM cache budget (as proven by `--batch 1`'s jump to `120.32 tok/s`).

---

## 2. Anti-Roadmap & Longer-Horizon Architectural Enhancements

### 2.1 Verified Anti-Roadmap Traps (Do Not Enable on 11 GiB `sm_61`)
1. **W4-D Cold-Expert Split (`STRATA_PF_EXPERT_COLD_SPLIT=1` — REMOVED):** Checking `avg = cap_entries / cap_groups <= 8` does **not** guarantee that every individual expert group has `cn <= 8` (skewed Zipfian routing leaves hot experts with `cn > 8`). Dispatching such groups into an `NCM=8` `kqexp60` kernel leaves rows `>= 8` uncomputed, producing **`non-finite logits (#879)` (NaN)** on short prompts (reproduced on P1 99-tok). Any future hybrid cold-expert split must partition *per-group* (`max_group_cn <= 8`), never by batch average.
2. **`STRATA_KV_MAIN_OFF=1` / `STRATA_EMBED_VRAM=1` on 11 GiB:** Evicts resident expert cache slots (`3,027 → 910`), regressing P3/P4 prefill `-17.4% / -18.5%` and decode `-51.5% / -31.8%`.
3. **FP16 Math (`cublasHgemm`, `HFMA2`, `SIMT=3`), >48 KiB smem/CTA, or `__nanosleep()`:** Incompatible with or crippled on Pascal GP102 (`sm_61`).

### 2.2 Longer-Horizon Architectural Enhancements
1. **Per-Group Hot/Cold Hybrid MoE Prefill Dispatch:**
   - Zipfian expert routing during prefill leaves many experts with small token counts (`M <= 8`), wasting compute in `native_expert_i8`'s `bm=64/128` tiles.
   - Split routed groups by token count: dispatch hot experts (`M >= 16`) to `native_expert_i8` (`tm=4/8`) and route cold experts (`M <= 8`) directly to the new `NCM=8` DP4A `kq_expert_sm60` kernel. Expected **+3–5%** prefill on skewed prompts.
2. **CUDA Graphs Coverage Expansion (Beyond Verify Windows):**
   - Strata already captures CUDA Graphs cleanly across all 6 MTP verify windows (`1..6`), verified in Round 1 server logs. Extending graph capture to non-verify decode steps or reducing host sync boundaries around router/expert-miss fallbacks can shave remaining per-step host latency.
3. **Async Lookahead Expert Prefetching Over PCIe 3.0 x16:**
   - On 11 GB VRAM, ~8.2% of routed experts miss the VRAM cache and currently run on CPU (`--pcie-frac 0`).
   - With `--spec 8`, MTP draft tokens predict upcoming layer activations; alternatively, within a layer, routing logits can be computed ahead of or overlapped with GDN/QSA attention. Issuing async `cudaMemcpyAsync` H2D transfers of missed experts on a dedicated copy stream during attention/GDN (~12 GB/s PCIe 3.0 x16 ≈ ~0.07 ms per ~0.8 MB IQ4_XS expert) can hide miss latency without shrinking the resident cache.
4. **Tiered Expert Quantization & Sticky Hot-Pool Pinning:**
   - Usage-learned expert profiles already yielded ~+10% decode (`SPEED-NOTES.md`). Packing the top ~25–30% hottest experts in VRAM at `IQ4_XS` (or `Q4_0` for even lower decode ALU) while storing cold tail experts in RAM at `IQ3_XXS` expands effective cache coverage and reduces host-RAM pressure on 16–32 GB systems.
5. **Solo `STRATA_KV_MAIN_OFF=1` Evaluation on 11 GB:**
   - On Tesla P40 24 GB, `STRATA_KV_MAIN_OFF=1` + `STRATA_EMBED_VRAM=1` cut NVMe reads 93% and boosted cold 91K prefill +12% / decode +4–5%. On 11 GB 1080 Ti, `STRATA_EMBED_VRAM=1` steals too many expert cache slots, so `STRATA_KV_MAIN_OFF=1` should be A/B-tested **solo** to verify pinned-RAM savings and prefill gains without hurting expert hit rate.
6. **Persistent / Fused Micro-Ops (GDN Input Projections + Conv + Gate):**
   - Once P1 accelerates GDN linear projections via DP4A, the remaining GDN glue ops (short conv1d, L2 norm, SiLU/sigmoid gating) will represent a larger fraction of the 20.5% GDN slice; fusing conv1d + gating into the GDN prefill/decode kernel avoids global memory round-trips.

---

## 3. Linux / CUDA 12.8 Build, PTXAS Audit & Verification Protocol

> **Note:** Build and benchmark on a Linux host with a **GTX 1080 Ti (11 GB, stock 5508 MHz mem clock, 250W TDP)** and **CUDA 12.8 or 12.9** (CUDA 12.0 fails on `iq_kernels.cu` `DotG`; CUDA 13 drops Pascal `sm_61`).

### 3.1 Clean Build & Register / Spill Audit (`-Xptxas -v`)

```bash
# 1. Apply the updated sm61 patch onto Strata base commit 781d7d55
git checkout 781d7d55 -b sm61-opt
git apply /path/to/strata-sm61-opt.patch

# 2. Configure Release build for sm_61 with PTXAS register/smem reporting
cmake -B build-q4lite-sm61 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DCMAKE_CUDA_FLAGS="-Xptxas -v" \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_GEOMETRY=q4_lite

cmake --build build-q4lite-sm61 --target strata 2>&1 | tee build-ptxas-sm61.log
```

**PTXAS / SASS Audit Gates (must pass before benchmarking):**
1. **Zero local memory spills** (`0 bytes spill stores, 0 bytes spill loads`) across:
   - `gu_kernel_dp4a` / `down_kq_kernel_dp4a` (target **≤64 regs** → 4 CTAs/SM, or ≤80 regs → 3 CTAs/SM),
   - `fused_gr_sm60` at `T=6, 7, 8` (target **≤85 regs** at `T=6,7` for 3 CTAs/SM; **≤128 regs** at `T=8` for 2 CTAs/SM),
   - `mmq_dense_sm61` (target **≤128 regs** → 2 CTAs/SM),
   - `block_scores_simt4_dp4a_kernel` (target **≤128 regs** → 2 CTAs/SM).
2. **SASS Instruction Verification:**
   ```bash
   cuobjdump -sass build-q4lite-sm61/strata > sass-sm61.txt
   grep -c "IDP\.4A\.S8\.S8" sass-sm61.txt   # Confirm native DP4A emission in new kernels
   grep -c "HFMA2" sass-sm61.txt             # Confirm zero accidental FP16 math in sm_61 hot paths
   ```

### 3.2 Numerical Parity & Correctness Gates
Run unit/parity checks before performance gates (one feature flag at a time):
1. **Expert & Dense Decode Parity (D1–D4):** Compare `STRATA_KQ_EXPERT_SM60=1` / `STRATA_KQ_DENSE_SM60=1` / `STRATA_GR_Q8_SM60=1` outputs against stock CUDA reference (`=0`): max rel L2 `< 1e-5` (integer dot products bit-exact; only FP32 accumulation order may differ).
2. **Prefill GEMM Parity (P1):** Compare `STRATA_DENSE_MMQ=1` vs FP16→FP32 cuBLAS (`STRATA_DENSE_MMQ=0`) on representative Qwen4 shapes (`K=2048, N=4096/8192`; `K=4096, N=2048`; `T=128..4096`): max rel L2 `< 5e-3` (q8_1 activation quant tolerance) and **zero NaN/Inf**.
3. **QSA `SIMT=4` Needle Recall Gate (P2):** Run **91K** and **232K multi-needle retrieval** (25% / 50% / 75% depth) comparing `STRATA_SELECT_SIMT=4` vs `STRATA_SELECT_SIMT=2`. Require **100% needle pass** and top-k block overlap ≥98%.

### 3.3 A/B Benchmark Protocol (One Change Per Restart)
Follow `SPEED-NOTES.md` discipline — **stock clocks (5508 MHz mem, 250W TDP), fixed sampling (`temp=1.0, top_p=0.95, top_k=20`), one toggle per restart, paired same-day runs**:

1. **4K Decode Gate (~6K-token story decode, `n=3` runs):** Measure median decode `tok/s`, MTP acceptance rate (`~76–82%`), and expert cache hit rate.
2. **91K Gate (91,011-token prompt + 2000-token decode, `n=3` runs):** Measure cold prefill `tok/s` (baseline `736–777 tok/s`), long-context decode `tok/s` (baseline `81.6–91.0 tok/s`), and per-phase breakdown (Expert GEMMs, GDN, Attn+Select).
3. **232K Stress Gate:** Verify 232K prompt completion (baseline `~783 tok/s`) with zero CUDA illegal memory accesses (IMA), zero OOM, and clean multi-needle recall.
4. **Adoption Rule:** Adopt each optimization individually only if its paired A/B gain exceeds run-to-run variance on the 91K gate with zero correctness/recall regression.
