# Round 2 Hardware Profiling Report — GTX 1080 Ti (`sm_61`, CUDA 12.8)

**Host:** GTX 1080 Ti 11 GiB test host (Driver 580.196.07, CUDA 12.8.93, GCC 13.3, 12 vCPU, 62 GiB RAM)  
**Binary:** Isolated Round 2 `sm_61` build (Strata `781d7d55a` + 4 patches incl. Round 2 `strata-sm61-turbo-opt.patch`)  
**Model:** `Qwen4-35B-A3B` (`q4_lite`, IQ4_XS trunk + IQ4_XS/Q4_K/Q5_K/Q6_K/Q8_0 dense & expert mix, `--kv int8`, `--kv-resident 20480`, `--spec 6`, `--batch 2`, `--max-context 262144`)  
**Active R2 Env Flags:** `STRATA_DENSE_MMQ=1`, `STRATA_I8_DEFER=1`, `STRATA_ARGMAX_ROWS_SM70=1`, `STRATA_SELECT_SIMT=4`, `STRATA_KQ_DENSE_SM60=1`, `STRATA_KQ_EXPERT_SM60=1`, `STRATA_PATTN_SM60=1`, `STRATA_KQ256=1`, `STRATA_HC_Q8=1`, `STRATA_PREFILL_RING=96`, `STRATA_PF_SORTED_SEQ=1`, `STRATA_DEQUANT_SIDE=1`, `STRATA_PREFILL_CPU_SHARE=auto`  
**Verification:** Isolated A/B profiling capture; baseline service verified untouched.

---

## 1. Round 2 A/B Summary (Baseline vs R1 vs R2)

Greedy `temp=0`, `seed=42`, `cache_prompt=false`, `enable_thinking=false` (`bench_5prompts`):

| Prompt | Prompt Tok | Out Tok | Prefill Base | Prefill R1 (SIMT2/4) | **Prefill R2 (Δ)** | Decode Base | Decode R1 | **Decode R2 (Δ)** | TTFT Base → R2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| P1_tiny_decode | 99 | 256 | 96.07 | 107.37 / — | **117.18 (+22.0%)** | 72.21 | 71.20 | **81.15 (+12.4%)** | 1.03s → **0.84s** |
| P2_small_code | 1,678 | 256 | 540.15 | 568.76 / — | **605.73 (+12.1%)** | 83.04 | 92.91 | **88.79 (+6.9%)** | 3.11s → **2.77s** |
| P3_medium_4k | 7,094 | 256 | 752.18 | 799.28 / — | **882.60 (+17.3%)** | 92.04 | 93.39 | **107.31 (+16.6%)** | 9.43s → **8.04s** |
| P4_large_16k | 28,427 | 128 | 753.67 | 815.55 / 818.30 | **926.62 (+22.9%)** | 76.67 | 87.43 | 68.65 (-10.5%*) | 37.72s → **30.68s** |
| P5_huge_52k_needle | 91,487 | 24 | 747.74 | 817.76 / 824.86 | **938.87 (+25.6%)** | 60.57 | 64.19 | **63.61 (+5.0%)** | 122.35s → **97.44s** |

- **P5 91K Needle Recall:** `EXACT_MATCH` (`ORION-KESTREL-7492\nCOBALT-VORTEX-3819`, 2/2 verbatim).
- **Expert Cache (R2 default, 3027 slots / 4.80 GiB):** 81.8% hit on P3, 84.7% hit on P4; KV streaming 98.91% (P3) / 95.15% (P4) VRAM hit.

---

## 2. Built-in Prefill Phase Breakdown (`STRATA_PREFILL_TIMING=1`)

Measured on Round 2 binary with zero profiler overhead distortion:

| Prefill Phase | P3 (7,089 tok, GPU 7,697 ms) | P4 Chunk 1 (12,544 tok, GPU 12,781 ms) | P4 Tail Chunk (3,334 tok, GPU 4,388 ms) | Notes / Target |
|---|---:|---:|---:|---|
| **MoE `gemm gate/up`** | **1,751 ms (22.8%)** | **2,713 ms (21.2%)** | **1,041 ms (23.7%)** | **#1 Bottleneck** — still dequant→FP16 + cuBLAS `maxwell_sgemm_fp16` |
| **MoE `gemm down`** | **928 ms (12.1%)** | **1,385 ms (10.8%)** | **585 ms (13.3%)** | **#2 Bottleneck** — still dequant→FP16 + cuBLAS `maxwell_sgemm_fp16` |
| **MoE `dequant`** | **518 ms (6.7%)** | **533 ms (4.2%)** | **478 ms (10.9%)** | Eliminated if MoE GEMM reads quantized weights via DP4A MMQ! |
| **GDN (in-proj + chunk)** | **995 ms (12.9%)** | **1,798 ms (14.1%)** | **477 ms (10.9%)** | Dense `gemm_dp4a_sm61` (Q5_K/Q8_0) |
| **GDN recurrence + out proj** | 284 + 284 ms (7.4%) | 521 + 523 ms (8.2%) | 133 + 137 ms (6.1%) | `gdn_rec_cols_pipe_kernel` + dense out proj |
| **HC read (down+silu/up/inj/mix)** | 432+286+157+121 = **996 ms (12.9%)** | 786+507+276+216 = **1,785 ms (14.0%)** | 202+137+74+57 = **470 ms (10.7%)** | FP32 `sgemm` + `gr_mix_r_kernel` + `gr_write_norm_rs_kernel` |
| **QSA `attn` (`ps_score`+`ps_value`)** | **645 ms (8.4%)** | **1,220 ms (9.5%)** | **357 ms (8.1%)** | `ps_score_x_kernel<1>` (4.0%) + `ps_value_d4_kernel` (2.4%) |
| **QSA `proj` (Q/K/V/O)** | 477 ms (6.2%) | 846 ms (6.6%) | 229 ms (5.2%) | Dense `gemm_dp4a_sm61` |
| **Router + Shared Expert** | 240 ms (3.1%) | 439 ms (3.4%) | 117 ms (2.7%) | Dense/shared expert |
| **HC `write`** | 217 ms (2.8%) | 384 ms (3.0%) | 104 ms (2.4%) | `gr_write_norm_rs_kernel` + `gr_write_kernel` |
| **QSA `select` (`SIMT=4`)** | **36 ms (0.5%)** | **89 ms (0.7%)** | **65 ms (1.5%)** | Now negligible (<1.5%) thanks to R1 `SIMT=4`! |
| **Host staging / grouping / wait copy** | 31 + 27 + 18 ms (<1.0%) | 65 + 35 + 19 ms (<1.0%) | 133 + 20 + 24 ms | Well hidden by async stream |

**Key Prefill Takeaway:** MoE `dequant + gemm gate/up + gemm down` is **36.2% – 47.9% of total GPU prefill time** (41.6% on 7K, 36.2% on 12.5K full chunk, 47.9% on 3.3K tail chunk)!

---

## 3. Top-25 CUDA GPU Kernels (`nsys profile`, P3: 7,097 prompt + 256 decode)

Captured with `nsys profile -t cuda --cuda-graph-trace=node` (total traced GPU kernel time ≈ 10.25 s covering 7K prefill + 256-tok decode):

| Rank | Time % | Total (ms) | Calls | Avg (µs) | Kernel | Phase |
|---:|---:|---:|---:|---:|---|---|
| 1 | **15.2%** | 1,557.0 | 8,478 | 183.7 | `maxwell_sgemm_fp16_64x64_tn` | Prefill MoE FP16 GEMM |
| 2 | **9.3%** | 958.0 | 60 | 15,967.0 | `mmq_sm61::gemm_dp4a_sm61_kernel<13>` (Q5_K) | Prefill Dense DP4A MMQ |
| 3 | **8.5%** | 871.7 | 198 | 4,402.5 | `mmq_sm61::gemm_dp4a_sm61_kernel<8>` (Q8_0) | Prefill Dense DP4A MMQ |
| 4 | **4.7%** | 481.2 | 1,441 | 333.9 | `maxwell_sgemm_fp16_32x128_tn` | Prefill MoE FP16 GEMM |
| 5 | **4.5%** | 463.8 | 715 | 648.7 | `sgemm_32x32x32_NT_vec` | Prefill HC / FP32 GEMM |
| 6 | **4.0%** | 409.9 | 710 | 577.3 | `ps_score_x_kernel<1>` | Prefill QSA Attn Score |
| 7 | **4.0%** | 409.7 | 9,600 | 42.7 | `wait_flag_ge_kernel` | Decode/Verify Host Sync |
| 8 | **3.7%** | 384.2 | 7,826 | 49.1 | `maxwell_sgemm_fp16_128x32_tn` | Prefill MoE FP16 GEMM |
| 9 | **3.6%** | 366.1 | 134 | 2,732.2 | `sgemm_128x128x8_NT_vec` | Prefill HC / FP32 GEMM |
| 10 | **2.9%** | 294.7 | 9,148 | 32.2 | `dequant_gu_kernel` | Prefill MoE Dequant→FP16 |
| 11 | **2.6%** | 266.1 | 30 | 8,871.1 | `gdn_rec_cols_pipe_kernel` | Prefill GDN Recurrence |
| 12 | **2.4%** | 251.3 | 710 | 353.9 | `ps_value_d4_kernel` | Prefill QSA Attn Value |
| 13 | **2.1%** | 217.7 | 3,780 | 57.6 | **`kqdsm60::kernel_xmad_v6<13, 4, 8>` (Q5_K)** | **Decode Dense (XMAD!)** |
| 14 | **2.1%** | 214.7 | 6,400 | 33.5 | `kqexp60::gu_kernel_dp4a_iq4<23, true, 8>` | Decode Expert GU (DP4A) |
| 15 | **2.0%** | 205.7 | 1,296 | 158.7 | `bf16_to_f32_kernel` | Prefill BF16→FP32 Cast |
| 16 | **2.0%** | 203.8 | 6,400 | 31.9 | **`kqexp60::down_kq_kernel_xmad<12>` (Q4_K)** | **Decode Expert Down (XMAD!)** |
| 17 | **1.9%** | 199.3 | 9,148 | 21.8 | `dequant_flat_kernel<__half>` | Prefill MoE Dequant→FP16 |
| 18 | **1.8%** | 182.6 | 9,450 | 19.3 | `kqdsm60::kernel_blk32_dp4a<8, 4, 16>` (Q8_0) | Decode Dense (DP4A) |
| 19 | **1.7%** | 175.6 | 15,310 | 11.5 | `cublasLt::splitKreduce_kernel` | Prefill MoE FP16 SplitK |
| 20 | **1.2%** | 123.2 | 82 | 1,502.0 | `gr_mix_r_kernel` | Prefill HC Mix |
| 21 | **1.2%** | 122.1 | 5,103 | 23.9 | `gr_down_q8_sm60_kernel<4, 4>` | Decode HC Down |
| 22 | **1.0%** | 107.0 | 5,103 | 21.0 | `gr_up_q8_sm60_lo_kernel<4, 16>` | Decode HC Up |
| 23 | **1.0%** | 100.7 | 63 | 1,597.7 | **`kqdsm60::kernel_xmad_v6<14, 4, 8>` (Q6_K)** | **Decode `lm_head` (XMAD!)** |
| 24 | **0.9%** | 95.2 | 40 | 2,380.9 | `gr_write_norm_rs_kernel` | Prefill HC Write+Norm |
| 25 | **0.8%** | 79.4 | 3,159 | 25.1 | `cvec_kernel` | Control Vector Projection |

---

## 4. Bonus A/B: `STRATA_KV_MAIN_OFF=1` on 11 GiB GTX 1080 Ti

**Result: DO NOT ENABLE on 11 GiB Pascal.** Forcing main-layer KV fully resident shrinks the GPU expert cache from **3,027 slots (4.80 GiB)** down to **910 slots (1.44 GiB)**, collapsing expert cache hit rate and forcing smaller 3,072-token prefill chunks:

| Prompt | R2 Default (KV streaming) | R2 + `STRATA_KV_MAIN_OFF=1` | Delta |
|---|---|---|---|
| **P3 (7K → 256 tok)** | Prefill `882.6`, Decode `107.3`, ExpHit `81.8%` | Prefill `729.3`, Decode `52.0`, ExpHit `56.4%` | **Prefill -17.4%, Decode -51.5%** |
| **P4 (28K → 128 tok)** | Prefill `926.6`, Decode `68.7`, ExpHit `84.7%` | Prefill `755.2`, Decode `46.8`, ExpHit `44.2%` | **Prefill -18.5%, Decode -31.8%** |

---

## 5. Round 2 `-Xptxas -v` Register & Spill Audit (`build_r2.log`)

- **`mmq_sm61::detail::gemm_dp4a_sm61_kernel` (all 6 types):** **0 spills (`0/0B`)** — `Q8_0 (8)`: 113 regs / 14336B smem; `Q4_K (12)`: 107 regs / 15872B; `Q5_K (13)`: 108 regs / 15872B; `Q6_K (14)`: 112 regs / 15360B; `IQ4_NL (20)`: 123 regs / 14336B; `IQ4_XS (23)`: 125 regs / 14336B.
- **`gr_up_q8_sm60` & `gr_up_q8_sm60_lo` (all 32 variants):** **0 spills (`0/32`)** (80–93 regs; all R1 `T=6..8, 16` spills cleared).
- **`gu_kernel_dp4a_iq4` & `down_iq4_kernel_dp4a`:** 80 regs, **0 spills** on `IQ4_XS (23)` and both `down_iq4_kernel_dp4a` variants (only non-fused `gu_kernel_dp4a_iq4<20, false, 8>` has a minor 12/8B spill).

---

## 6. Top-5 Round 3 Optimization Opportunities (Data-Driven)

### Prefill (currently 926–939 tok/s at 28K–91K)
1. **Pascal `sm_61` DP4A INT8 MMQ for MoE Expert GEMMs (`gemm gate/up` + `gemm down` + `dequant` = 36–48% of prefill, 30.1% of total `nsys` GPU time):** Replacing `dequant_gu_kernel` (2.9%) + `dequant_flat_kernel` (1.9%) + `maxwell_sgemm_fp16_*` (23.6%) + `splitKreduce` (1.7%) with a fused DP4A MMQ expert GEMM (for `IQ4_XS` gate/up and `Q4_K` down, plus hot/cold split for small-M experts) is by far the single largest remaining lever (+20–35% prefill potential → **1,100–1,250+ tok/s**).
2. **Hyper-Connection (`hc read` 13–14% + `hc write` 2.8% = ~16% of prefill):** Currently runs FP32 `sgemm_32x32x32_NT_vec` (4.5%) + `sgemm_128x128x8_NT_vec` (3.6%) + `bf16_to_f32_kernel` (2.0%) + `gr_mix_r_kernel` (1.2%) + `gr_write_norm_rs_kernel` (0.9%). Moving HC read/write GEMMs to `sm_61` DP4A Q8_0 (or fusing `bf16_to_f32` / `gr_mix_r`) directly targets ~10–12% of GPU time.
3. **Tune `gemm_dp4a_sm61_kernel` (`Q5_K` 9.3% + `Q8_0` 8.5% = 17.8% of `nsys` GPU time):** Audit occupancy (currently 108–113 regs = 2 CTAs/SM), shared-memory bank conflicts, and K-loop double-buffering/prefetching for `Q5_K` and `Q8_0`.
4. **QSA Prefill Attention (`ps_score_x_kernel<1>` 4.0% + `ps_value_d4_kernel` 2.4% = 6.4%):** Check register count (105/112 regs) and smem (`19,968 B` in `ps_score_x_kernel`) for higher occupancy or vectorized int8 DP4A score accumulation.
5. **GDN Recurrence (`gdn_rec_cols_pipe_kernel` 2.6% / 3.7–4.1% of prefill):** Profile warp utilization / register pressure in `gdn_chunk.cu`.

### Decode (currently 81–107 tok/s on P1–P3)
1. **Port `Q5_K (13)` & `Q6_K (14)` dense decode GEMVs from XMAD to `__dp4a` (`kqdsm60`):** `nsys` reveals `kernel_xmad_v6<13, 4, 8>` (**218 ms, 3,780 calls**) and `kernel_xmad_v6<14, 4, 8>` (`lm_head`, **101 ms, 63 calls @ 1.6 ms/call**) are STILL running `sm_60` XMAD! Porting `Q5_K` and `Q6_K` to `sm_61` `__dp4a` targets **319 ms (~15–18% of decode GPU time)**.
2. **Port `Q4_K (12)` expert down GEMV from XMAD to `__dp4a` (`kqexp60`):** `down_kq_kernel_xmad<12>` takes **204 ms (6,400 calls)** — STILL on `sm_60` XMAD! Adding `down_kq_kernel_dp4a<12>` (and `gu_kernel_dp4a` for `Q4_K`/`Q5_K`/`Q6_K` if used) targets another **~10% of decode GPU time**.
3. **Reduce `wait_flag_ge_kernel` (410 ms, 9,600 calls, 4.0% total):** Investigate whether `--batch 2` (which consumes 1.30 GiB VRAM = ~820 fewer expert cache slots!) or CPU-side expert miss dispatch latency is causing decode sync stalls on `wait_flag_ge_kernel`.
4. **Fused `gr_down_q8_sm60` + `gr_up_q8_sm60_lo` (229 ms combined, 5,103 calls each):** Check if `gr_up` + `gr_down` can further reduce memory traffic or fuse with surrounding norm/residual ops.
5. **Control vector kernel (`cvec_kernel`, 79 ms, 3,159 calls):** Fuse into adjacent residual/norm epilogue when `--control-vector-scaled` is active.
