# Strata `v0.2.35` — `sm_61` Turbo V2 Standalone Patch (`STRATA_SM61_TURBO=1`)

Complete, self-contained Pascal `sm_61` (GTX 1080 Ti / GP102) Turbo V1 + Turbo V2 patch pack rebased cleanly onto upstream **`Niko1221/Strata` `v0.2.35`** (`1503ce9f3`), addressing the rebase checklist in issues #20 and #22.

Because upstream `v0.2.35` already absorbed `STRATA_EXPERIMENTAL_SM60` plumbing and the base `sm_61` IQ/MMVQ/verify paths, **this single patch replaces the entire legacy 4-patch v0.2.25 chain** — apply it directly onto stock `v0.2.35`.

- **Target upstream base:** `Niko1221/Strata` tag `v0.2.35` (`1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2`)
- **Full source branch:** `https://github.com/Myrinia/Strata` (`feat/sm61-turbo-v2-0235`, `1503ce9f3..e5ea7c841`)
- **Patch file:** `sm61/patches/strata-sm61-turbo-v2-0235.patch` (24 files, `+5546/-57` lines)

## Quick Build (on Upstream Strata `v0.2.35`)

```bash
git clone https://github.com/Niko1221/Strata.git strata-0235
cd strata-0235
git checkout v0.2.35   # 1503ce9f3
git apply ../sm_61-Strata-Special-Kernels/sm61/patches/strata-sm61-turbo-v2-0235.patch

cmake -B build-q4lite-sm61 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite-sm61 -j
```

## Commit Breakdown (`1503ce9f3..e5ea7c841`)

1. **`0c8ff5cfc` — Minimal `sm_61` V1 delta on `v0.2.35`:**
   - Adds Pascal `sm_61` INT8 `__dp4a` dense & expert kernels (`kq_dense_sm60.cuh`, `kq_expert_sm60.cuh`, `kq_sm60_common.cuh`), Q8 GR `sm_60` path (`fused_gr_sm60.cuh`), dense MMQ (`mmq_dense_sm61.cuh`), and HC Q8 MMQ routing without re-porting code already upstream in `v0.2.35`.
2. **`d85020319` — Dedicated `sm_61` `nv_defaults` table + Phase 1 decode unlocks:**
   - Restores dedicated `sm_61` defaults in `nv_defaults.cpp` (resolving the `v0.2.35` switch-table gate from #20), unblocks `STRATA_SKIP_DEAD_PCIE_WAIT=1`, and enables `STRATA_CVEC_VEC4=1` (`cvec.cu`).
3. **`8d3adf04a` — Turbo V2 QSA block scorer, incremental index cache & Zen 2 AVX2:**
   - INT8 `__dp4a` QSA block scorer (`STRATA_SELECT_SIMT=4`) with incremental `Simt4IdxCache` (64 MiB VRAM cap, `watermark - 2` tail margin, prefix-rewrite watermark clamping, clean pool release on snapshot/state/session teardown), `qsa_pattn.cu` Pascal attention geometry + bank-conflict fix, and L1d-friendly Zen 2 AVX2 `iq_avx2_rows.inl`.
4. **`e5ea7c841` — Turbo V2 QSA DP4A decode + MMQ SWPIPE/`Xq`-reuse + 4 kernel patches:**
   - Ports `STRATA_QSA_DECODE_DP4A=1` (`qsa_decode_attn.cu`, 55 regs, 0 spills), `STRATA_QSA_INT8_DP4A=1` (`qsa_pattn.cu`), MMQ dense prefill `SWPIPE`, `BM=32`, vectorized Q8 quant, and `Xq`-reuse cache invalidation.
   - Applies the 4 verified `sm_61` kernel tuning patches (`gr_down_q8` unroll/spill fix + `RPW=2`, `down_kq` DP4A 3-CTA / register-pressure fix, `auto TM=3` prefill & `blk32` 0-spill launch bounds).

## Verification & Benchmarks (GTX 1080 Ti `sm_61`, CUDA 12.8)

- **Parity gates:**
  - `nv_defaults_test`: **PASS**
  - `qsa_pattn_parity`: **468/468 PASS**
  - `qsa_select_long_parity`: **172/172 PASS**
  - **0 register spills**, **0 CUDA errors**
- **5-prompt benchmark on `v0.2.35` (pre- vs. post-`e5ea7c841` Turbo V2 port):**
  - `SumPf`: **`114.58s` → `105.06s`** (**-9.52s / -8.3%**)
  - `Total`: **`122.83s` → `112.60s`** (**-10.23s / -8.3%**)
  - P5 91k needle check: **`2/2` exact match**
- **Peak single-stream ceiling measured on the same GTX 1080 Ti 11 GB (Wave 5C + NVML `+1000 MHz` mem OC / single-CCD / `--spec 10`, Qwen4-35B-A3B):**
  - `P3 (7K)`: **159.37 tok/s** decode (`s35_5p_results.json`) · **150.69–151.3 tok/s** (`--spec 10`, `champA` / `s4_6`) · **1,245–1,253 tok/s** prefill
  - `P4 (28K)`: **1,259.16 tok/s** prefill · **98.3–100.9 tok/s** decode
  - `P5 (91K needle)`: **1,238.38 tok/s** prefill (**73.88s** TTFT vs. 122.35s stock = **-48.5s**) · **95.32 tok/s** decode
  - Turbo V2 stacks **+6.4% to +14.6% prefill** and **+8.6% to +15.4% decode** on top of this Wave 5C baseline.

## Multi-GPU & Env Switch Notes
- **`STRATA_SM61_TURBO=1` with `STRATA_SM61_PERF=0`:** `STRATA_SM61_TURBO=1` is now applied independently of `STRATA_SM61_PERF=0`.
- **Multi-GPU split opt-in (`STRATA_I8_SM61_FLOOR=1`):** Opt-in P100 size-threshold rule in `native_expert_i8_floor_gated()` for multi-GPU splits (default off on single-card `sm_61`).

## License
MIT-licensed (matching `sm_61-Strata-Special-Kernels`, see #23).
