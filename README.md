# sm_61 Strata Special Kernels

Qwen4-35B-A3B running on a single 11GB GTX 1080 Ti, with 262144-token max context (232K-token prompt proven).
A community sm_61 port of the Strata inference engine.

```mermaid
flowchart LR
  MDL["Qwen4-35B-A3B<br/>19G trunk + 11G PLE table"]
  ENG["Strata sm61 port<br/>native dp4a + SIMT"]
  GPU["GTX 1080 Ti 11GB<br/>sm_61, 28 SMs"]
  MDL --> ENG --> GPU
```

## Contents

- [Big thanks](#big-thanks)
- [Compatibility](#compatibility)
- [Quick start](#quick-start)
- [Results](#results)
- [Community results](#community-results)
- [What's inside](#whats-inside)
- [Optional: refusal-steered mode](#optional-refusal-steered-mode)
- [Contributing](#contributing)
- [Credits](#credits)
- [Safety](#safety)

## Big thanks

> This project would not exist without
> [u/Relative-Ingenuity15](https://www.reddit.com/user/Relative-Ingenuity15/)
> and his open work at
> [zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels).
> His P100 groundwork, published patches, and patient answers made this port possible.

## Compatibility

The same sm_61 binary builds for every Pascal gaming card (1060, 1070, 1080,
1080 Ti, Titan Xp), but it is **tested only on the 1080 Ti 11GB**.
(Generation uses native `dp4a` integer math with SIMT attention fallback.)

Tuning is for the **1080 Ti 11GB** (28 SMs, 262144-token context budget).
3GB/6GB GTX 1060 and 8GB 1070/1080 are untested and will be far slower or may
not fit the model files; if you try them, start at 32-64K context and a low
KV resident budget. Titan Xp 12GB can keep the defaults. One community
report on a Tesla P40 24GB also runs the full model with all experts
resident (see [Community results](#community-results)).

## Quick start

### Requirements

You need: Linux, a driver new enough for CUDA 12.8 (570.26 or newer; tested on 580.178.04),
CUDA 12.8 (12.x only — CUDA 13 drops Pascal), CMake 3.24+, Ninja, Python 3.10+.

Not every 12.x works: CUDA 12.0 (the `nvidia-cuda-toolkit` package on Ubuntu 24.04,
nvcc V12.0.140) fails to build `iq_kernels.cu` with
`iq_kernels.cu(6706): error: incomplete type is not allowed` on the
`DotG<TG, 1>::f(...)` calls. 12.8 builds it unchanged (12.9 also reported to work);
install `cuda-toolkit-12-8` from NVIDIA's repository next to the distro package.

Tested with 32GB RAM and a 16-thread CPU; with less RAM the model files stay partly
on disk and ingest is slower. Plan ~35GB free disk for the final files
(trunk 19G + PLE 11G + packs/MTP ~1.3G + build); splitting the 32GB download
needs extra workspace — plan ~65GB peak if you keep both, then delete the
source file. One server at a time on the GPU.

### 1. Check your card

Want stock clocks, no overclock:

```bash
nvidia-smi --query-gpu=name,clocks.mem,power.limit --format=csv
# want: memory 5508 MHz. Overclocks crash long prompts.
```

### 2. Get the code and patches

```bash
git clone https://github.com/Niko1221/Strata.git strata-qwen4
git clone https://github.com/7mz4-dev/sm_61-Strata-Special-Kernels.git
cd strata-qwen4
git checkout 781d7d5   # base this port was built on
git apply ../sm_61-Strata-Special-Kernels/sm61/patches/strata-sm61-port.patch
git apply ../sm_61-Strata-Special-Kernels/sm61/patches/strata-iqtypes-sm61.patch   # GSQ-RCO IQ types (below)
git apply ../sm_61-Strata-Special-Kernels/sm61/patches/strata-sm61-turbo-opt.patch # optional: sm_61 DP4A Turbo optimizations
```

### 3. Build for sm_61 (pick one option)

**Option A — manual CMake:**

Make sure CMake finds CUDA 12.8, e.g. `export PATH=/usr/local/cuda-12.8/bin:$PATH`
(or pass `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc`).

```bash
cmake -S engine -B build-q4lite-sm61 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite-sm61 --target strata -j
```

**Option B — NixOS reproducible build:**

Skip the `strata-qwen4` clone/checkout/patch steps in step 2 *for the build* — from a clone of this repo, `nix build .#strata-sm61`
fetches the pinned Strata commit, applies the patches (port + IQ-types + usage-percent),
and builds with gcc14/CUDA 12.9 from the Nix store; `./result/bin/strata` is the engine,
with the driver/library paths wired into its wrapper. A NixOS system can also consume it
as `packages.<system>.strata-sm61` (see `flake.nix` at the repo root). `flake.lock` is
committed to pin the tested nixpkgs/toolchain — regenerate it with `nix flake lock` and
bump it with `nix flake update`, committing the result. You still need a
`strata-qwen4` checkout for the step-4 pack tools and server.

### 4. Get a model and serve it

You need these exact files (the tested set): the Omko IQ4_XS trunk GGUF (19G,
used for both `--native` and `--native-dense-gguf`), the matching IQ4_XS PLE
lookup-table GGUF (11G), its `packs/` directory (782M, including
`expert-profile-qwen4-40x256.bin`), the pack's `tokenizer` directory, and the
MTP draft pack (497M) for `--mtp`, and `draft_vocab_32768.bin` (128K) for
`--mtp-draft-vocab` — shipped in this repo at `sm61/run/draft_vocab_32768.bin`;
without it the engine warns and drafts over the full head, and decode drops
back toward the 81.6 tok/s path.

Download source for the Omko IQ4_XS build
(trunk + PLE + vision encoder): https://huggingface.co/omko-ai/Qwen4-35B-A3B-llama_cpp-GGUF
— our trunk/PLE/packs split comes from that build via the pack tools in the
patched tree (`terminal/tools/qwen4_split_gguf.py`). Order matters: split
the merged GGUF into the trunk first, then pack the trunk with
`iq_pack.py --compat-bf16`. Packing the raw merged file fails (merged
tensors error). The MTP sidecar (`mtp-Qwen4-35B-A3B-Q8_0.gguf`) comes from
the Unsloth repo, converted with `qwen4_mtp_rt.py --experts iq4_nl`.
"Any GGUF" will not match the profile/pack files.

The example configs contain absolute paths from the test machine (15-16 per
file: exe, GGUFs, packs, MTP, tokenizer, log, vision, lib_dirs). Before
serving, replace every `/home/hmza` prefix with your own paths, point `exe` at
your `strata-qwen4/build-q4lite-sm61/strata` binary, and point `lib_dirs` at
your CUDA 12.8 `bin`/`lib64`.

Optional images: the config's `vision` block needs a separately built
`strata-vision` binary (`build-vision/bin/strata-vision`) and
`mmproj-F16.gguf`, which step 3 does not build. For text-only serving, delete
the `vision` block from the config:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r terminal/requirements.txt

.venv/bin/python terminal/serve/server.py \
  --engine strata \
  --config ../sm_61-Strata-Special-Kernels/sm61/run/qwen4-35b-sm61.json \
  --port 8100
```

#### Conversation cache for multiple chats or agents

With 32GB or more of RAM and several chats or an agent switching between
conversations, raise the conversation cache in the config: the stock
`--conversation-cache-mib 512 --conversation-cache-slots 2` holds only two
parked conversations (~30 KB of state per token, ~200 MB for a 5K-token chat),
so a third one evicts the oldest and every switch re-reads the whole history.
`--conversation-cache-mib 8192 --conversation-cache-slots 16` took a 4-chat
round robin from 6.8 s to 0.36 s per follow-up (see `sm61/docs/SPEED-NOTES.md`).
Keep the stock values on 8-16GB machines.

For several agent chats, `sm61/run/qwen4-35b-sm61-multiagent.json` (the
uncensored config with `--conversation-cache-mib 2048
--conversation-cache-slots 8`) is the tested middle ground on a 32GB
machine: follow-ups re-read only ~30 tokens instead of ~2800 (0.47s
instead of 6.5s), solo speed unchanged. True parallel batch slots
(`"parallel": 4` with `--batch-mtp`) were tested on the 11GB card and
rejected: the expert cache fell from 3539 to 1587 slots and aggregate
throughput collapsed. See `sm61/docs/SPEED-NOTES.md`.

### 5. Check it is alive

First load can take several minutes; poll until loaded:

```bash
curl -s http://127.0.0.1:8100/health
# want: "loaded": true
```

### 6. Optional: run it as a systemd service (locks the PLE table in RAM)

Started from a shell, the engine usually cannot lock the 10.7 GiB PLE table:
the default `RLIMIT_MEMLOCK` is smaller and the log says
`the PLE table (10.7 GiB) was not locked in RAM`. It still works, but decode
is slower. `sm61/run/strata-sm61.service` is an example unit with
`LimitMEMLOCK=infinity` (plus an optional RAM cap and OOM priority); replace
`YOUR_USER` and the paths. With it the log says `PLE table locked in RAM`.
Measured on a 64GB machine: agent decode 83.0 → 87.1 tok/s, chat decode
69.4 → 75.3 tok/s, prompt ingest unchanged (see `sm61/docs/SPEED-NOTES.md`).
Outside systemd, `ulimit -l unlimited` before starting the server does the same.

### Build helper

Run inside `strata-qwen4` after applying the patch:
`../sm_61-Strata-Special-Kernels/sm61/setup-1080ti.sh` — it reruns the cmake
commands (including the vision binary) and prints the serve/health commands;
it does not clone, apply the patch, or download model files.

## Results

No estimates. Same prompts, fixed sampling, every run logged.

### Measured here (GTX 1080 Ti)

| Test | Result |
|---|---|
| Long prompt ingest (91K tokens) | ~736-777 tokens/s on fresh same-day runs at stock clocks; no failures in the Dec 9 stock-clock ingest runs with adopted configs (memory overclock caused crashes earlier) |
| Long-context generation | ~91 tokens/s with MTP drafting (2000-token test at 91K context; paired run 91.0 tok/s, draft acceptance ~76%; same-config runs ranged 81.6-89.4 tok/s, acceptance-driven variance) |
| IQ4_XS expert kernels | ~9% faster decode than the previous generic expert path (paired test) |
| Diagnostic-sync removal + sorted expert streaming | Sync removal ~+1.2% ingest (paired A/B); sorted streaming ~+1-2.5% vs same-day unsorted range (separate tests) |
| Short decode test | MTP drafting (multi-token prediction) ~8% faster than the DFlash2 port (a different drafting method) |
| Huge prompt (232K tokens) | Completed (~783 tokens/s) |
| Repeated prompt (1,766 tokens, prompt cache) | Up to ~74x faster repeat ingest (1,766-token prompt from prompt cache: 2896ms → 39ms, with --prompt-cache-spread) |

Paired decode test at 91K-token context (2000 tokens): generic expert path 74.9 tok/s → IQ4_XS expert kernels 81.6 tok/s → smaller 32768-token draft vocabulary 91.0 tok/s (draft acceptance unchanged at ~76%).

#### llama.cpp on the same card (GTX 1080 Ti 11GB, same model)

Measured here, same Omko IQ4_XS trunk + IQ4_XS table, auto-fit offload:

| Setup | Decode | Notes |
|---|---|---|
| Strata + MTP drafting, IQ4_XS expert kernels (live) | ~91 tok/s | 2000-token tests, temperature 1.0 |
| llama.cpp server (auto-fit, CPU+GPU) | ~31-33 tok/s | 500-token sample, reasoning on |
| llama.cpp server (only 12 layers on GPU) | ~9 tok/s | Same model; offload level decides speed |

In these unequal tests (Strata: 2000 tokens at 91K context with MTP; llama.cpp: 500-token sample) Strata decoded about 2.8x faster.
llama.cpp used ~10.1GB VRAM (auto-fit) with the rest on CPU/RAM.

#### llama.cpp numbers elsewhere (other rigs, for context)

| Rig | Engine | Model | Decode (reported elsewhere, not measured here) |
|---|---|---|---|
| RTX 5090 32GB + NVMe | llama.cpp | Qwen4-35B-A3B UD-IQ4_NL | 198-239 tok/s |
| 24GB GPUs | llama.cpp | Qwen4-35B-A3B | ~130+ tok/s (with MTP) |
| Mac 64GB (M5 Max) | llama.cpp | table on SSD / in RAM | ~120 / ~141 tok/s |

Our 1080 Ti cannot match big cards. It wins on price: full 35B runs on an 11GB card from 2017.

### sm_61 Turbo Optimization Patch

An optional, feature-flagged 4th patch (`sm61/patches/strata-sm61-turbo-opt.patch`) adds native Pascal GP102 (`sm_61`) **`__dp4a` (`IDP.4A.S8.S8`)** kernels across both prefill and decode while preserving `sm_60` (P100) compatibility.

#### What it adds

- **Prefill (`+28.8%` to `+74.1%`, up to `1,060.8 tok/s`):** Native `sm_61` DP4A dense prefill MMQ (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`) with double-buffered register software pipelining (`STRATA_MMQ_SWPIPE=1`), native `sm_61` INT8 DP4A MoE expert `Q4_K` Down (`TM=2`), direct Hyper-Connection `Q8_0` DP4A MMQ (eliminating `Q8→BF16→F32` scratch + narrow FP32 SGEMMs), per-32-dim INT8 DP4A QSA block scorer (`STRATA_SELECT_SIMT=4`), 3-CTA INT8 DP4A QSA attention score (`STRATA_QSA_INT8_DP4A=1`, 64 regs), 4-CTA 2-stage GDN recurrence pipeline (`STRATA_GDN_PIPE=1`, 70 regs), and 128-bit vectorized GR/prefill glue kernels.
- **Decode (`+3.6%` to `+18.1%`, up to `108.5 tok/s`):** Native `sm_61` `__dp4a` + `NCM=8` IQ4_XS/IQ4_NL & Q4_K expert kernels, selective `sm_61` `__dp4a` dense GEMVs (`Q4_0` draft head, `Q8_0`, `IQ4_NL`, `IQ4_XS`, `Q5_K`, `Q6_K`), `fused_gr_sm60` `sm_61` DP4A + auto-enable fix, `float4` `cvec` kernel, and wait-flag fusion / `clock64()` backoff / dead PCIe-wait skip.
- **Build & verification:** **0 PTXAS register spills** across all 79 new/modified kernels (0/73 Wave 1–3 + 0/6 Wave 4) on CUDA 12.8, **0 CUDA errors**, clean CUDA Graph capture on all verify windows, and **2/2 verbatim needle recall** at 91,487 tokens.

#### A/B results on GTX 1080 Ti 11 GB (Omko IQ4_XS)

**Config:** CUDA 12.8, `--spec 6 --batch 2`, greedy `temp=0`, `seed=42`, `cache_prompt=false`.

| Prompt | Tokens (In→Out) | Prefill Baseline | **Prefill Turbo W4 (Δ)** | Decode Baseline | **Decode Turbo W3 / W4 (Δ)** | TTFT Baseline → Turbo W4 |
|---|---:|---:|---:|---:|---:|---:|
| Short decode | 99 → 256 | 96.1 tok/s | **123.7 tok/s (+28.8%)** | 72.2 tok/s | **77.6 / 78.1 tok/s (+8.2%)** | 1.03s → **0.80s** |
| Small code | 1,678 → 256 | 540.2 tok/s | **940.2 tok/s (+74.1%)** | 83.0 tok/s | **88.6 / 87.3 tok/s (+5.1–6.7%)** | 3.11s → **1.78s** |
| Medium (7K) | 7,094 → 256 | 752.2 tok/s | **1,055.8 tok/s (+40.4%)** | 92.0 tok/s | **108.5 / 95.4 tok/s (+3.6–17.9%)** | 9.43s → **6.72s** |
| Large (28K) | 28,427 → 128 | 753.7 tok/s | **1,060.8 tok/s (+40.7%)** | 76.7 tok/s | **90.5 / 85.5 tok/s (+11.5–18.1%)** | 37.72s → **26.80s** (-10.9s) |
| Long needle (91K) | 91,487 → 24 | 747.7 tok/s | **1,048.0 tok/s (+40.1%)** | 60.6 tok/s | **64.4 / 63.2 tok/s (+4.3–6.3%)** | 122.35s → **87.30s** (-35.1s) |

- **`--batch 1` single-stream milestone:** Dropping `--batch 2` → `--batch 1` frees **1.43 GiB VRAM** (+896 resident expert cache slots: `3,027 → 3,923`), reaching **120.32 tok/s decode (+30.7%)** and **1,061.53 tok/s prefill (+41.1%)** on 7K (87.9% expert hit), and **1,051.90 tok/s prefill (+40.7%, -35.4s TTFT)** / **79.53 tok/s decode (+31.3%, 2/2 exact needles)** on 91K (82.4% expert hit; up to `94.8 tok/s` in Wave 1+2).
- **Nsight Systems (`nsys`) roofline proof:** Confirms **0.0%** remaining FP16/dequant MoE fallback (down from 30.1% in Round 2), `-77.5%` FP32 SGEMM time, and the Top-4 GPU kernels (`49.5%` of total GPU time) running 100% native `sm_61` INT8 `IDP.4A.S8.S8`.
- **`--spec 0..6` sweep:** Strata's native IQ pack enforces `--spec >= 2`. `--spec 5` and `--spec 6` sit in the optimal window (`108.0–108.5 tok/s` on 7K `--batch 2` decode), while `--spec 2/3` lose ~25–30 tok/s.
- **Quick usage:** Apply `sm61/patches/strata-sm61-turbo-opt.patch` after the base patches and serve with `sm61/run/qwen4-35b-sm61-turbo.json` (enables all 13 verified `sm_61` Turbo flags incl. `STRATA_MMQ_SWPIPE=1`, `STRATA_GDN_PIPE=1`, `STRATA_QSA_INT8_DP4A=1`). Full technical details, PTXAS/SASS audit gates, and roadmap are in [`sm61/docs/OPTIMIZATION-ROADMAP.md`](sm61/docs/OPTIMIZATION-ROADMAP.md).

#### Embedl Q4_K_XL results (measured here on GTX 1080 Ti 11 GB)

**Config:** CUDA 12.8, `sm_61` `q4_lite` build, thinking off, `temp=0`, expert arena on, `--spec 8 --lookup-chain 2`.

| Prompt | Tokens (In→Out) | Prefill Baseline | **Prefill Turbo (Δ)** | Decode Baseline | **Decode Turbo (Δ)** |
|---|---:|---:|---:|---:|---:|
| 5.5K | 5,528 → 256 | 940.9 tok/s | **1,119.6 (+19.0%)** | 68.8 tok/s | **86.8 (+26.2%)** |
| 22K | 22,048 → 128 | 955.9 tok/s | **1,152.9 (+20.6%)** | 72.3 tok/s | **90.1 (+24.5%)** |
| 71.6K | 71,605 → 24 | 945.0 tok/s | **1,152.5 (+22.0%)** | 69.5 tok/s | **81.0 (+16.5%)** |
| 400 token story (`temp=1.0`) | 65 → 400 | — | — | 58.1 tok/s | **73.2 (+26.1%)** |

No CUDA errors and coherent output. The first run on the same box was bound by RAM/swap pressure (both arms 27–41 tok/s) until RAM was freed (8.7 GiB used, swap empty). The 71.6K decode row is only 24 tokens so it is the noisiest. Greedy text differs slightly between arms from different FP accumulation order.

Thanks to Myrinia for the sm_61 Turbo kernel patch ([PR #16](https://github.com/7mz4-dev/sm_61-Strata-Special-Kernels/pull/16)): the DP4A prefill and decode kernels plus the profiling work behind these gains.

### Native Hardware Roofline Reached (DDR4-3200 + 11 GiB GDDR5X)

Single-request (`--batch 1`) Qwen4-35B-A3B IQ4_XS + MTP on a GTX 1080 Ti (11 GiB) + Ryzen 9 3900X (single-CCD `CPUAffinity=0-6`, 6 workers) + dual-channel DDR4-3200 has reached the native hardware bandwidth ceiling.

- **Verified metrics (250 W / +1000 MHz mem / +100 MHz core):** up to **159.37 tok/s decode (+46.7%)** and **1,259.2 tok/s prefill** (peak 1,262.4 tok/s); lowest verify window **21.05 ms (-36.2%)** at a **95.1%** resident expert cache hit rate (3,355 slots).
- **`nsys` roofline breakdown:** ~49% (~10.3 ms) Pascal GDDR5X compute + MTP, ~51% (~10.7 ms) CPU DDR4 cold-expert GEMV (~40 GB/s dual-channel DDR4 ceiling).
- **Why NVML shows 100% GPU utilization at only ~85-100 W:** 1-block spin-wait polling kernels (`wait_flag_ge_backoff_kernel`) keep the GPU "active" while it waits on DDR4.
- **Scaling further** at IQ4_XS quality needs more hardware bandwidth/VRAM (DDR5 ~85-95 GB/s -> ~200-250 tok/s; >=24 GiB VRAM -> ~250-350+ tok/s) or multi-request batching (`--parallel 2+`).

Details: [`sm61/docs/GOAL200-DECODE-FINDINGS.md`](sm61/docs/GOAL200-DECODE-FINDINGS.md); reproduce with [`sm61/bench/run_5prompt_bench.py`](sm61/bench/run_5prompt_bench.py).

### Zero-Extra-Power Boot Tuning (175 W Cap + +1000 MHz Mem / +100 MHz Core)

Keeping the stock 175 W power limit while applying a **+1000 MHz NVML memory offset** (restores the stock 5508 MHz GDDR5X from the CUDA P2 5005 MHz throttle) and a **+100 MHz core offset** (GPU Boost 3.0 V/F curve efficiency shift) adds **~+8-10 tok/s decode and ~+10% prefill at 0 W extra peak power** (~84-99 W decode draw, 55-57 C).

- [`sm61/run/nvidia-oc-sm61.py`](sm61/run/nvidia-oc-sm61.py): headless NVML (ctypes) offset tool, no X11/`nvidia-settings`; verifies the applied offsets and exits non-zero on error.
- [`sm61/run/nvidia-powerlimit-sm61.service.example`](sm61/run/nvidia-powerlimit-sm61.service.example): systemd oneshot (`nvidia-smi -pm 1`, `-pl 175`, then the script) so the tuning persists across reboots.

## Community results

These are reports from other users (not measured here). Full details are in each linked issue.

### Tesla P40 24GB (issue #5)

Reported in [issue #5](https://github.com/7mz4-dev/sm_61-Strata-Special-Kernels/issues/5)
by VecnyTeoretik: Tesla P40 24GB, Ryzen 7 1700, only 8GB system RAM,
Ubuntu, CUDA 12.9, same Omko IQ4_XS model and reference config.

| Test | Result (Tesla P40 24GB) |
|---|---|
| Long prompt ingest (91K tokens) | 759-761 tokens/s |
| Long-context generation (91K) | 65-68 tokens/s with MTP drafting |
| Huge prompt (250K tokens) | Completed; 775-780 tokens/s prefill, 57-62 tokens/s decode |
| Experts and memory | All 10240 experts GPU-resident (~20.6 GiB VRAM); all runs completed with 8GB system RAM, no OOM |
| Prompt cache (131K tokens) | TTFT 169.4s cold → 3.9s cached |

Their notes: spec 2 was faster at 131K (+11.1%), spec 8 was faster at
232K/250K, and a larger GPU KV window (65536 or 131072 tokens) showed no
consistent improvement over the default 20480.

Follow-up from the same reporter ([issue #5](https://github.com/7mz4-dev/sm_61-Strata-Special-Kernels/issues/5)):
with `STRATA_KV_MAIN_OFF=1` and `STRATA_EMBED_VRAM=1` on the P40 (all
experts resident, 601 MiB VRAM free at minimum), pinned RAM dropped
3955 -> 984 MiB and NVMe reads per 250K request dropped 92.2 -> 6.8 GB
(-93%). Cold 91K prefill rose to 835 tokens/s (+12%); long-context decode
rose about +4-5%. INT8 correctness including multi-needle retrieval at
250K context passed. Untested on 11GB cards, where embedding-in-VRAM may
not fit next to the expert cache.

### GTX 1080 Ti in Proxmox LXC (issue #10)

Reported in [issue #10](https://github.com/7mz4-dev/sm_61-Strata-Special-Kernels/issues/10):
GTX 1080 Ti 11GB at stock clocks, 128GB RAM, CUDA 12.9, same Omko IQ4_XS
model and reference config. Median of 3 runs: long-context decode with
MTP 86.7 tok/s (runs 82.0 / 90.1 / 86.7), short decode 74.4 tok/s. Cold
boot to `loaded: true` took about 17 minutes on that box.

### GTX 1080 Ti under WSL2 (issue #6)

Reported in [issue #6](https://github.com/7mz4-dev/sm_61-Strata-Special-Kernels/issues/6):
Windows host, WSL2 with a 24GB memory cap, SATA SSD, old 4-core CPU.
Short-prompt decode 36-58 tok/s (top end after a usage-learned expert
profile, about +10%). Lesson: at the WSL2 default 15GB memory cap the
same setup decoded at only 7.7-10.1 tok/s with heavy page faults;
raising the cap to 24GB gave 4-5x. Vision input worked under WSL2.

### 2x P102-100 dual card, 256K context (issue #11)

Reported in [issue #11](https://github.com/7mz4-dev/sm_61-Strata-Special-Kernels/issues/11)
by phillipzink: two P102-100 10GB cards on PCIe 2.0 x4, i5-7600, 15GB RAM,
NixOS, CUDA 12.9, `layer_split: auto` (layers 0-21 / 22-39), IQ3_XXS
GSQ-RCO quant, k8v4 KV at 262144 context.

| Test (2x P102-100) | Result |
|---|---|
| Short decode, 220 tok | 78.0 tok/s median (MTP ~52% accepted) |
| Long decode at ~124K / ~253K | 68.7 / 57.1-64.3 tok/s |
| Cold prefill 256K | 640-656 tok/s (32K chunks, k8v4 KV) |
| Repeat 256K prompt | 247,296 of 256,800 reused; 32.7s total |
| Multi-needle at 25/50/75% of 257K | All three found |
| Boot to ready | 66s warm, 2.5-3 min cold |

With 15GB RAM the 11.28 GiB expert arena falls back to mmap, which costs
prefill but not decode. On two cards, IQ2_S (2.5 bpw) was the same speed
as IQ3_XXS (3.01 bpw); the ceiling there is PCIe + compute, not storage.
Their IQ3_XXS/GSQ-RCO pack needed kernels for IQ1_M/IQ2 types that the
release engine does not ship; they added them locally and opened the path
for those quants on Pascal. Notes: `--prefill-pipe` requires `--prefill`,
`--pipeline-windows 2` with MTP dropped decode 89 -> 35 tok/s (avoid),
and the config `port` field is ignored, `--port` on the command line wins.

Follow-up from the same reporter: GPU power limits change prefill, not decode.
Both cards at 125W / 150W / 200W gave 128K cold prefill 687 / 876 / 1054 tok/s,
with decode flat and temps under 65C. Prefill is compute bound; decode is
memory bandwidth bound.

### GTX 1080 Ti + GTX 1070 under WSL2, two cards and parking (issue #15)

Reported in [issue #15](https://github.com/7mz4-dev/sm_61-Strata-Special-Kernels/issues/15)
by nschimme, follow-up to issue #6: GTX 1080 Ti 11GB + GTX 1070 8GB,
i5-4690K, 32GB host / 24GB WSL2 cap, Windows 11, CUDA 12.8, Omko IQ4_XS,
`"layer_split": "14"` (layers 0-13 on the 1070).

| Test | Result |
|---|---|
| 1080 Ti alone / both cards | decode 37.7 / 41.9 tok/s |
| Both cards, `STRATA_ARENA_PIN_GIB=3` | decode 44.7 tok/s; expert cache ~6,800 of 10,240 slots |
| Conversation parking (reference 512/2) | 0 parked, 250 skips in 3 days (195 budget, 53 RAM floor) |
| Parking config (8192/8, `--resident-budget-gib 6`, `--prefill auto:12288`, `STRATA_SPLIT_LEND_RESERVE=0`) | follow-up prompt time 160-168s -> 0.7-4.4s at 88K; RAM available after load 0.4 -> 8.2 GiB |

On WSL2 the second card would not start until the arena pin was capped
(`STRATA_ARENA_PIN_GIB=1` or `3`; `5` failed). Parking fails silently when
RAM is tight; check with `grep -c 'conversation cache: parked' <log>`.
Cost of the parking config: with this budget most borrowed prompt slots
have no RAM copy, so a cold 35K read can drop to ~230 tok/s. Not working
on that box: `--resident-experts` (prompt path OOM), `parallel 2` +
`--batch-mtp` at 262144 (pinned KV OOM), and the #5 KV/embed flags on a
split (cache 6,823 -> 5,122 slots). SSD spill is single-stage only, so a
layer split cannot spill parked chats to disk. `--spec 8` still beat 4
and 2 on decode.

### Quadro P5000 16GB mobile workstation (issue #17)

Reported in [issue #17](https://github.com/7mz4-dev/sm_61-Strata-Special-Kernels/issues/17)
by sharzad-dm: Dell Precision 7720, i7-7700HQ, 64GB RAM, Quadro P5000 16GB
(sm_61), CUDA 12.6.85, Strata 0.1.73 + the four PR patches, Qwen4-35B-A3B,
greedy decoding, median of 6 rounds.

| Test (P5000 16GB, IQ3_XXS) | prefill 4K (tok/s) | decode 256 (tok/s) |
|---|---:|---:|
| Control (0.1.77) | 371.80 | 46.45 |
| Turbo patch + env switches | **452.45** (+21.7%) | **70.55** (+51.8%) |

Greedy output was bit-exact between arms. Everyday decode ran around
70 tok/s, peaks 108 tok/s.

Follow-ups from the same reporter:

- Wider drafting window did not help on the mobile card: `--spec 3`
  decode 55.8 tok/s vs `--spec 8 --spec-min-p 0.05` + lookup-chain/adapt
  flags 55.6 tok/s (noise floor about +/-3%). Stayed on `--spec 3`.
- Switching to UD-IQ4_XS: prefill 453.3 -> 551.3 (+21.6%), decode
  55.8 -> 58.7 (+5.1%), expert cache hit 98.0-99.4%, everyday peaks
  around 120 tok/s. IQ4_XS became their daily driver.
- Spec 5/6 on IQ4_XS: baseline `--spec 3 --spec-min-p 0.5` 554.0 / 61.2,
  `--spec 5 --spec-min-p 0.1` 552.0 / 63.1 (+3.1%, inside noise),
  `--spec 6` 551.9 / 61.2 (flat). Stayed on `--spec 3`.

Their takeaway: desktop Pascal with more SMs benefits from
`--spec 8 --spec-min-p 0.05`, while mobile Pascal (2048 cores, mobile TDP)
should stay at `--spec 3`.

### GTX 1080 Ti in Proxmox Debian VM (issue #26)

Reported in [issue #26](https://github.com/7mz4-dev/sm_61-Strata-Special-Kernels/issues/26)
by Exalovic: i5-14600K, 64GB DDR5 4200, watercooled GTX 1080 Ti passed
through from Proxmox to a Debian VM, Omko IQ4_XS with the uncensored
config, 16 slots, turbo patch and clock adjustments. Reported peaks of
150-170 tok/s decode with around 80 tok/s average, and 900-1000 tok/s
prefill.

## What's inside

| Path | What it is |
|---|---|
| `sm61/patches/strata-sm61-port.patch` | The whole code change vs Strata base (80 files) |
| `sm61/patches/strata-iqtypes-sm61.patch` | GPU kernels for the GSQ-RCO IQ types the port patch lacks: IQ1_S (19) gate/up dot + dequant, IQ2_XXS/IQ2_XS/IQ2_S/IQ1_M (16/17/22/29) down — apply after the port patch for ISTA-DASLab packs |
| `sm61/patches/strata-sm61-turbo-opt.patch` | Optional sm_61 DP4A turbo optimizations (see [Results](#results)) |
| `sm61/COMMITS-sm61.txt` | Commit history of the port |
| `sm61/CHANGED-FILES-sm61.txt` | File-level change list |
| `sm61/run/qwen4-35b-sm61.json` | Working serving config (stock) |
| `sm61/run/qwen4-35b-sm61-uncensored.json` | Same config plus steering flags |
| `sm61/run/qwen4-35b-sm61-multiagent.json` | Uncensored config tuned for several agent chats (bigger conversation cache) |
| `sm61/run/qwen4-35b-sm61-swift.json` | Swift IQ4_XS model (ukisai efficient-thinking), stock mode |
| `sm61/run/qwen4-35b-sm61-swift-uncensored.json` | Swift IQ4_XS plus steering flags |
| `sm61/run/draft_vocab_32768.bin` | Smaller draft vocabulary (32768 ids) used by both configs |
| `sm61/run/strata-sm61.service` | Example systemd unit (locks the PLE table in RAM) |
| `sm61/setup-1080ti.sh` | Build and serve checklist |
| `sm61/build-flags-sm61.txt` | Architecture and tuning flags |
| `sm61/docs/SPEED-NOTES.md` | Short benchmark notes |

## Optional: refusal-steered mode

Same model plus a 0.3 MB steering file (control vector, layers 1-39; file
`qwen4-35b-a3b-cvec-nht.gguf` from the `alesha-pro` model card, referenced by
`--control-vector-scaled` in the uncensored config).
Weights are never changed — remove the flags and stock behavior returns.

| Suite (prompts) | Stock refusals | Steered refusals |
|---|---|---|
| Harmful-request set (64) | 62 | 0 (0.0%) |
| Jailbreak set (82) | 67 | 1 (1.2%) |
| Harmless set (32) | 0 | 0 (0.0%) |

## Contributing

Found a faster setting, a bug, or a new trick for sm_61 cards?

- **Report results or problems:** open an [Issue](https://github.com/7mz4-dev/sm_61-Strata-Special-Kernels/issues) with your card model, driver, CUDA version, config, and measured numbers (tokens/s, prompt size).
- **Propose code changes:** fork, branch, and open a pull request to `main`. This repo holds the patch pack, not the full Strata source — base your work on Strata commit `781d7d5` plus `sm61/patches/strata-sm61-port.patch`, then regenerate the patch from your tree.
- **Rules that keep results trustworthy:** one change per test, paired before/after on the same prompt, and numbers with the hardware they were measured on. No estimated speeds.

## Credits

- Niko / Strata engine and Qwen4 support.
- `zzzprojectpage` for the original P100 sm_60 groundwork.
- Unsloth, Omko, ISTA-DASLab for open quantizations; `alesha-pro` for the steering weights.
- Qwen team for the base model.

## Safety

Steered setups answer more requests, including ones the stock model refuses.
You are responsible for lawful, non-harmful use.
