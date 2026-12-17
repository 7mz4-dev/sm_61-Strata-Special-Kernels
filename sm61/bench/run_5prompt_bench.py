#!/usr/bin/env python3
import argparse
import json
import os
import random
import time
import urllib.request
import urllib.error

NEEDLE_1 = "ORION-KESTREL-7492"
NEEDLE_2 = "COBALT-VORTEX-3819"

def make_varied_doc(target_words: int, seed: int, needles: list[tuple[float, str]] | None = None) -> str:
    rng = random.Random(seed)
    subsystems = [
        "scheduler", "kv-pager", "expert-router", "dma-ring", "quant-loader",
        "cuda-graph", "tensor-arena", "watchdog", "telemetry-bus", "raft-log",
        "prefetch-queue", "mem-compactor", "numa-balancer", "rpc-gateway", "checkpoint-io",
    ]
    metrics = [
        "p99_latency_ms", "h2d_bandwidth_gbps", "l2_hit_ratio", "warp_occupancy",
        "register_pressure", "sm_utilization", "queue_depth", "eviction_rate",
        "page_faults_sec", "stall_cycles_pct", "throughput_tok_s", "batch_efficiency",
    ]
    actions = [
        "rebalanced shard allocation across NUMA nodes",
        "adjusted ring-buffer watermark to prevent backpressure stalls",
        "coalesced misaligned global memory reads into 128-byte cache lines",
        "pinned host staging buffers to avoid pageable bounce copies",
        "throttled background compaction during peak prefill bursts",
        "enabled asynchronous prefetch for hot expert weights",
        "migrated cold KV cache blocks from HBM to host DRAM",
        "verified deterministic checksum parity across worker replicas",
        "isolated diagnostic polling onto dedicated housekeeping cores",
        "recalibrated thermal power envelope under sustained compute load",
    ]
    paragraphs = []
    words_so_far = 0
    idx = 0
    needle_inserted = [False] * (len(needles) if needles else 0)
    while words_so_far < target_words:
        if needles:
            frac = words_so_far / max(1, target_words)
            for ni, (pos, text) in enumerate(needles):
                if not needle_inserted[ni] and frac >= pos:
                    paragraphs.append(text)
                    words_so_far += len(text.split())
                    needle_inserted[ni] = True
        sub = subsystems[rng.randrange(len(subsystems))]
        met = metrics[rng.randrange(len(metrics))]
        act = actions[rng.randrange(len(actions))]
        val1 = round(rng.uniform(0.12, 99.87), 2)
        val2 = rng.randint(1024, 65536)
        node = f"node-{rng.randint(1, 32):02d}"
        epoch = 1700000000 + idx * 37 + rng.randint(0, 30)
        p = (
            f"[Event #{idx:05d} | ts={epoch} | {node} | {sub}] "
            f"Observed {met}={val1} over window={val2} samples. "
            f"Operator control loop {act}, confirming nominal CRC32=0x{rng.getrandbits(32):08x} "
            f"and residual drift={round(rng.uniform(-0.05, 0.05), 4)} across active lanes."
        )
        paragraphs.append(p)
        words_so_far += len(p.split())
        idx += 1
    if needles:
        for ni, (_, text) in enumerate(needles):
            if not needle_inserted[ni]:
                paragraphs.append(text)
    return "\n".join(paragraphs)

def build_prompts(nonce: str) -> list[dict]:
    prompts = []

    # P1: Tiny (~64-128 tokens), decode-focused, max_tokens=256
    prompts.append({
        "id": "P1_tiny_decode",
        "target_prompt_tokens": "~96",
        "max_tokens": 256,
        "messages": [
            {"role": "system", "content": f"Benchmark run {nonce}. Answer concisely and technically."},
            {"role": "user", "content": (
                "Explain how Pascal (sm_61) GPUs execute INT8 dot products using the __dp4a intrinsic, "
                "why 64-bit register pressure affects occupancy on 64K-register SMs, and three concrete "
                "ways to reduce register spills in quantized GEMV kernels."
            )},
        ],
        "needles": [],
    })

    # P2: Small (~512-1K tokens), code/reasoning, max_tokens=256
    code_doc = make_varied_doc(450, seed=102)
    prompts.append({
        "id": "P2_small_code",
        "target_prompt_tokens": "~768",
        "max_tokens": 256,
        "messages": [
            {"role": "system", "content": f"Benchmark run {nonce}. You are a senior CUDA systems engineer."},
            {"role": "user", "content": (
                "Review the following telemetry excerpt and CUDA kernel snippet, then identify the "
                "primary bottleneck and propose an exact warp-level fix:\n\n"
                "```cuda\n"
                "__global__ void q4_gemv(const uint8_t* __restrict__ W, const int8_t* __restrict__ x,\n"
                "                        const float* __restrict__ scales, float* __restrict__ y, int M, int K) {\n"
                "    int row = blockIdx.x * blockDim.y + threadIdx.y;\n"
                "    if (row >= M) return;\n"
                "    float acc = 0.0f;\n"
                "    for (int k = threadIdx.x * 32; k < K; k += blockDim.x * 32) {\n"
                "        int sum = 0;\n"
                "        for (int i = 0; i < 32; i += 4) {\n"
                "            int w4 = unpack_q4_4(W + row * (K / 2) + (k + i) / 2);\n"
                "            int x4 = *reinterpret_cast<const int*>(x + k + i);\n"
                "            sum = __dp4a(w4, x4, sum);\n"
                "        }\n"
                "        acc += sum * scales[row * (K / 32) + k / 32];\n"
                "    }\n"
                "    atomicAdd(&y[row], acc);\n"
                "}\n```\n\nTelemetry:\n" + code_doc + "\n\nProvide a concise 4-point engineering analysis."
            )},
        ],
        "needles": [],
    })

    # P3: Medium (~4K tokens), technical doc, max_tokens=256
    med_doc = make_varied_doc(2400, seed=103)
    prompts.append({
        "id": "P3_medium_4k",
        "target_prompt_tokens": "~4K",
        "max_tokens": 256,
        "messages": [
            {"role": "system", "content": f"Benchmark run {nonce}. Summarize accurately in bullet points."},
            {"role": "user", "content": (
                "Below is a medium-length distributed inference cluster telemetry report. "
                "Read all entries and summarize: (1) which subsystems appear most frequently, "
                "(2) common mitigation patterns used by the control loop, and (3) recommended "
                "next steps for improving prefill stability.\n\n" + med_doc
            )},
        ],
        "needles": [],
    })

    # P4: Large (~16K tokens), prefill-heavy, max_tokens=128
    large_doc = make_varied_doc(9800, seed=104)
    prompts.append({
        "id": "P4_large_16k",
        "target_prompt_tokens": "~16K",
        "max_tokens": 128,
        "messages": [
            {"role": "system", "content": f"Benchmark run {nonce}. Give a brief structured executive summary."},
            {"role": "user", "content": (
                "Analyze this large multi-node telemetry archive and provide a concise 5-bullet "
                "executive summary of the operational patterns observed.\n\n" + large_doc
            )},
        ],
        "needles": [],
    })

    # P5: Very large (~52K tokens) + 2 needles, max_tokens=128
    needles = [
        (0.24, f"[CRITICAL-AUDIT-RECORD] Primary encryption vault recovery token is {NEEDLE_1} (verified by cluster quorum alpha)."),
        (0.77, f"[CRITICAL-AUDIT-RECORD] Secondary failover satellite beacon code is {NEEDLE_2} (verified by cluster quorum beta)."),
    ]
    huge_doc = make_varied_doc(31500, seed=105, needles=needles)
    prompts.append({
        "id": "P5_huge_52k_needle",
        "target_prompt_tokens": "~52K",
        "max_tokens": 128,
        "messages": [
            {"role": "system", "content": f"Benchmark run {nonce}. Extract exact audit codes faithfully."},
            {"role": "user", "content": (
                "Read the entire telemetry archive below. Embedded inside it are two [CRITICAL-AUDIT-RECORD] "
                "entries: one for the primary encryption vault recovery token, and one for the secondary "
                "failover satellite beacon code. Report both exact codes verbatim and nothing else.\n\n"
                + huge_doc
                + "\n\nRepeat both exact codes verbatim now."
            )},
        ],
        "needles": [NEEDLE_1, NEEDLE_2],
    })

    return prompts

def run_one(url: str, model: str, item: dict) -> dict:
    payload = {
        "model": model,
        "messages": item["messages"],
        "max_tokens": item["max_tokens"],
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = []
    reasoning_chunks = []
    usage = None
    timings = None
    finish_reason = None
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            if "timings" in obj and obj["timings"]:
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                txt = delta.get("content") or ""
                rtxt = delta.get("reasoning_content") or ""
                if (txt or rtxt) and t_first is None:
                    t_first = time.perf_counter()
                if txt:
                    chunks.append(txt)
                if rtxt:
                    reasoning_chunks.append(rtxt)
    t_end = time.perf_counter()

    ttft_s = (t_first - t0) if t_first is not None else (t_end - t0)
    total_s = t_end - t0
    gen_s = max(1e-6, total_s - ttft_s)
    output_text = "".join(chunks)
    reasoning_text = "".join(reasoning_chunks)

    prompt_tokens = (usage or {}).get("prompt_tokens")
    completion_tokens = (usage or {}).get("completion_tokens")
    prefill_tps = (prompt_tokens / ttft_s) if (prompt_tokens and ttft_s > 0) else None
    decode_tps = ((completion_tokens - 1) / gen_s) if (completion_tokens and completion_tokens > 1) else (
        (completion_tokens / gen_s) if completion_tokens else None
    )

    needle_hits = {}
    full_out = output_text + "\n" + reasoning_text
    for n in item.get("needles") or []:
        needle_hits[n] = (n in full_out)

    return {
        "id": item["id"],
        "target_prompt_tokens": item["target_prompt_tokens"],
        "max_tokens": item["max_tokens"],
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": round(ttft_s, 4),
        "gen_s": round(gen_s, 4),
        "total_s": round(total_s, 4),
        "prefill_tps": round(prefill_tps, 2) if prefill_tps is not None else None,
        "decode_tps": round(decode_tps, 2) if decode_tps is not None else None,
        "finish_reason": finish_reason,
        "needle_hits": needle_hits,
        "usage": usage,
        "timings": timings,
        "output": output_text,
        "reasoning": reasoning_text,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8085")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--nonce", default="bench-v1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="Comma-separated prompt IDs to run")
    args = ap.parse_args()

    prompts = build_prompts(args.nonce)
    if args.only:
        allow = set(x.strip() for x in args.only.split(",") if x.strip())
        prompts = [x for x in prompts if x["id"] in allow]
    results = []
    print(f"Running 5-prompt benchmark against {args.url} (model={args.model}, nonce={args.nonce})", flush=True)
    for item in prompts:
        print(f"  -> {item['id']} ({item['target_prompt_tokens']} -> max {item['max_tokens']}) ...", flush=True)
        res = run_one(args.url, args.model, item)
        results.append(res)
        print(
            f"     prompt={res['prompt_tokens']} out={res['completion_tokens']} "
            f"TTFT={res['ttft_s']:.2f}s prefill={res['prefill_tps']} tok/s "
            f"decode={res['decode_tps']} tok/s total={res['total_s']:.2f}s "
            f"needles={res['needle_hits']}",
            flush=True,
        )

    out_obj = {
        "url": args.url,
        "model": args.model,
        "nonce": args.nonce,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "results": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(f"Saved results to {args.out}", flush=True)

if __name__ == "__main__":
    main()
