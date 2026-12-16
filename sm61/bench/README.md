# 5-Prompt Reproducible Benchmark Suite (`sm_61` / Qwen4-35B-A3B)

This directory contains the exact 5-prompt benchmark script used to measure prefill throughput, decode throughput, TTFT, output parity, and long-context needle retrieval on GTX 1080 Ti (`sm_61`, 11 GiB VRAM).

## Prompts Included in `run_5prompt_bench.py`

| ID | Prompt Tokens | Max Output | Focus |
|---|---:|---:|---|
| `P1_tiny_decode` | ~99 | 256 | Pure short-context decode latency & MTP acceptance |
| `P2_small_code` | ~1,678 | 256 | Code generation, medium prefill + decode |
| `P3_medium_4k` | ~7,094 | 256 | Primary A/B decode & prefill comparison target |
| `P4_large_16k` | ~28,427 | 128 | Long-context prefill roofline (`sm_61` DP4A MMQ + QSA) |
| `P5_huge_52k_needle` | ~91,487 | 128 | 91.5K context stability + 2/2 exact needle recall (`ORION-KESTREL-7492`, `COBALT-VORTEX-3819`) |

## Usage

Run against any local OpenAI-compatible Strata server (default `http://127.0.0.1:8085`):

```bash
# Full 5-prompt suite
python3 sm61/bench/run_5prompt_bench.py --url http://127.0.0.1:8085 --out results.json

# Single prompt (e.g. P3_medium_4k for fast A/B sweeps)
python3 sm61/bench/run_5prompt_bench.py --url http://127.0.0.1:8085 --only P3_medium_4k --out p3.json
```

### Parity & Cache Hygiene
- Use `--nonce <tag>` to bust the server's prompt/conversation cache between cold-prefill runs.
- Running the same prompt twice with the same `--nonce` measures both **cold** (full prefill + initial expert cache) and **warm** (KV reused + adapted expert cache) decode throughput.
- Deterministic settings (`temperature=0`) allow exact output comparison across builds and flag combinations.
