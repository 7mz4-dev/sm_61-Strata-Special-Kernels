# Strata `sm_61` Turbo V2 (`STRATA_SM61_TURBO=1`)

Incremental CUDA `sm_61` (GTX 1080 Ti / GP102, 11 GiB VRAM) and Zen 2 AVX2 optimizations on top of Wave 5C (`sm61-turbo-v1-baseline`).

- **Full source branch:** `https://github.com/Myrinia/Strata` (`feat/sm61-turbo-v2`, HEAD `c1962ba`, base `sm61-turbo-v1-baseline` `b1a849d46`)
- **Incremental patch:** `sm61/patches/strata-sm61-turbo-v2.patch` (20 files, +1105/-429 lines)
- **Target stack:** `q4_lite` Qwen4-35B-A3B (Swift IQ4_XS trunk + standalone `Q8_0` PLE in RAM + MTP `--spec 8`), GTX 1080 Ti (`sm_61`), Ryzen 9 3900X (Zen 2 AVX2/FMA/F16C, no AVX-VNNI), CUDA 12.8.

## Commit Breakdown (`b1a849d46..c1962ba`)

1. **`570978472` — Phase 2 (Bugfixes, bit-exact quick-wins & turbo defaults):**
   - Enable `SWPIPE=true` for IQ4_XS dense MMQ (`TY == 23`), geometric `Simt4Scratch` growth with OOM fallback and `cudaGetLastError()` clear, `STRATA_SM61_TURBO=1` default profile.
2. **`420a79053` — Phase 3 (Prefill MMQ pipeline, `BM=32`, `Xq` reuse, GR/QSA & Zen 2 AVX2):**
   - Split-phase pipelining in `mmq_dense_sm61.cuh`, `BM=32` small-M tile, `Xq` quantization reuse across gate/up/QKV, GR/QSA prefill tuning, and L1d-friendly `gu_row_dot_once` in `iq_avx2_rows.inl` for cold CPU experts.
3. **`305c068e2` — Phase 4 (Incremental QSA INT8 index cache):**
   - `Simt4IdxCache` keyed by pooled pointer with 64 MiB VRAM budget, `watermark - 2` tail margin for partial pages/MTP rollback, prefix-rewrite watermark clamping (`min(watermark, max(0, first_modified_block - 1))`), and pool release on conversation snapshot/state/session teardown.
4. **`58dc0c978` — Phase 5 (Restore `T>=32` dense MMQ threshold & `BM=32` for `ts<=32`):**
   - Restored optimal `T>=32` dispatch threshold so short `ts<=32` workloads keep `BM=32` with zero regression.
5. **`2d88f2a03` — Phase 6 (Decode speed: unblock skip-PCIe-wait, QSA DP4A decode, `cvec` vec4):**
   - Removed conflicting dead `STRATA_ADAPT_OVERLAP=1` from `sm_61` defaults (unblocking `ver.set_no_pcie_share(true)` and `STRATA_SKIP_DEAD_PCIE_WAIT=1`).
   - Added `sm_61`-only INT8 `__dp4a` score phase `attn_chunk_kernel_pre75_dp4a` (`STRATA_QSA_DECODE_DP4A=1`, 55 regs, 0 spills, 4864 B smem, fused V-fold `64 * n_q` CTAs).
   - Enabled `STRATA_CVEC_VEC4=1` and `STRATA_QSA_DECODE_DP4A=1` under `STRATA_SM61_TURBO=1`.
6. **`c1962ba` — Phase 7 (Kernel launch & tiling tuning):**
   - Auto `TM=3` prefill tiling (`kq_dense_sm60.cuh`), `down_kq` 3-CTA split (`kq_expert_sm60.cuh`), `gr_down` `RPW=2` for `T<=4` (`fused_gr_sm60.cuh`), and `blk32` `TPR=32` (`iq_kernels.cu`).

## Verification & Benchmarks (GTX 1080 Ti `sm_61`, real C++ prompts)

### Parity Gates
- `nv_defaults_test`: PASS
- `qsa_pattn_parity` (`STRATA_QSA_INT8_DP4A=0` bit-exact): 468/468 PASS
- `qsa_select_long_parity` (`STRATA_SCORES_DX=1 STRATA_TOPK_MULTI=1 STRATA_SELECT_SIMT=4`): 172/172 PASS
- `qsa_decode_attn_batch` DP4A vs FP32 (`cap=2048`, `nq=1,4,8`, masked pages): 0 NaNs, `cos=0.99998659`, `mean_abs=0.000484`, `max_abs=0.015081`
- Register/VRAM safety: 0 register spills, 0 OOMs, 0 CUDA-graph evictions

### A/B Results (`v1_prod_turbo` Wave 5C vs `v2_phase6`, `--adapt-every 1`)
- **QSA decode kernel microbench:** `-13.7%` (`nq=1`), `-12.9%` (`nq=4`), `-15.4%` (`nq=8`)
- **Prefill (2k–55k real C++):** `+6.4%` to `+14.6%`
- **Decode:**
  - `short_24`: `+15.4%`
  - `cold_2k`: `+9.6%`
  - `cold_48k`: `+8.6%`
  - `think_48k`: `+0.4%` vs V1 (`+7.3%` vs Phase 5; `21.65 vs 22.24 ms/win`)
- **Production smoke (`:8085`, Swift IQ4_XS + Q8_0 PLE + `--spec 8` + `cvec:1.0`):**
  - Ready in `19.8s`, VRAM `10733/11264 MiB` (`434 MiB` free, 3909 hot-expert slots), `VmLck: 20.27 GiB`
  - Non-thinking `tg=93.1 tok/s`, Thinking `tg=101.4 tok/s`

## Rejected Experiments (Do Not Re-Enable on `sm_61`)
- `STRATA_VERIFY_DEVICE_HITS=1` (slower warm-up: `605 ms` vs `489 ms`)
- `STRATA_QFUSE=0` (slower per window once `STRATA_ADAPT_OVERLAP=1` is removed: `24.56` vs `23.76 ms/win` at 48k)
- `--pool-workers 8` / `10` (thread thrashing vs `--pool-workers 6`)
- `STRATA_ATTN_V3=1` and `STRATA_VERIFY_QDEDUP=1` (net regression)

### Peak Tuned Single-Stream Reference (Wave 5C + NVML +1000 MHz Mem OC / Single-CCD / --spec 10, Qwen4-35B-A3B)
- P3 (7K): **159.37 tok/s** decode (s35_5p_results.json) · **150.69–151.3 tok/s** (--spec 10, champA / s4_6) · **1,245–1,253 tok/s** prefill
- P4 (28K): **1,259.16 tok/s** prefill · **98.3–100.9 tok/s** decode
- P5 (91K needle): **1,238.38 tok/s** prefill (**73.88s** TTFT vs. 122.35s stock = **-48.5s**) · **95.32 tok/s** decode
- Turbo V2 (1a849d46..c1962ba) stacks **+6.4% to +14.6% prefill** and **+8.6% to +15.4% decode** on top of this Wave 5C baseline.

### Multi-GPU & Env Switch Notes
- **`STRATA_SM61_TURBO=1` with `STRATA_SM61_PERF=0`:** `STRATA_SM61_TURBO=1` is now applied independently of `STRATA_SM61_PERF=0`, so users who disable the default `sm_61` base table can still enable the Turbo V2 switch set via the master switch.
- **Multi-GPU split opt-in (`STRATA_I8_SM61_FLOOR=1`):** On single-card GTX 1080 Ti setups, `STRATA_I8_Q4K_DOWN=1` wins across both short and long prompts (default unchanged). On multi-GPU splits (e.g., 1080 Ti + 1070), setting `STRATA_I8_SM61_FLOOR=1` enables the P100 size-threshold rule in `native_expert_i8_floor_gated()` (INT8 for small chunks, FP16 for large prefill chunks) to retain short-turn gains without long-prompt regressions.