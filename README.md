# vLLM tuning on one NVIDIA L40S: results

There is no single best vLLM configuration. The right flags depend on the **goal** (throughput, fast first token, smooth streaming, or more models per GPU) and on the **bottleneck** the deployment hits (memory capacity, memory bandwidth or compute).

This repo has the raw results of 17 controlled benchmark runs that test that idea on one GPU, changing one vLLM flag per run.

## Headline findings

| | Finding |
|---|---|
| **78%** | of the KV cache that vLLM reserved by default sat unused at p95 (128 concurrent chat requests) |
| **17.2 GiB** | of GPU memory freed by lowering `--gpu-memory-utilization` from 0.9 to 0.5, for −1% throughput |
| **11×** | faster median time to first token for RAG traffic with `--max-num-batched-tokens 2048` instead of 512; chat traffic prefers 512 |

## Setup

| | |
|---|---|
| GPU | NVIDIA L40S, 46 GB (46,068 MiB), driver 570.195.03 |
| Software | vLLM 0.35.0, `vllm/vllm-openai` container |
| Model | Qwen/Qwen2.5-7B-Instruct, BF16 (14.3 GiB weights), `max-model-len 4096` |
| Load | `vllm bench serve`, random dataset, 400 prompts, fixed lengths, `--ignore-eos`, seed 0, warm-up run discarded |
| Traffic shapes | **chat** 512 tokens in / 256 out · **RAG** 2048 in / 128 out |
| Telemetry | vLLM `/metrics` and `nvidia-smi` sampled every second during each run |

## The framework

| Bottleneck | What limits it | Signal in vLLM metrics | Levers |
|---|---|---|---|
| Memory capacity | KV cache is full | KV usage near 100%, preemptions, waiting queue grows | KV sizing, FP8 KV cache, quantised weights, `max-model-len`, prefix caching |
| Memory bandwidth | Every decode step reads all the weights | Throughput still rises with batch size | `max-num-seqs`, quantisation, speculative decoding, higher-bandwidth GPU |
| Compute | Prefill of long prompts | Time to first token grows with prompt length; batch gains flatten | `max-num-batched-tokens`, prefix caching, FP8 compute |

## Experiment 1: KV cache size (`--gpu-memory-utilization`)

Chat traffic, 128 concurrent requests. Peak KV need ≈ 128 × (512 + 256) = **98,304 tokens**; measured at p95: 97,966 to 98,238.

![KV cache results](results/1_kv_cache.png)

| gpu-mem-util | KV tokens allocated | vs need | KV usage p95 | Output tok/s | p95 TTFT | Preemptions | Peak GPU memory |
|---|---|---|---|---|---|---|---|
| 0.9 | 447,488 | +355% | 22% | 2,385 | 2,816 ms | 0 | 40,831 MiB |
| 0.6 | 206,848 | +110% | 47% | 2,372 | 2,715 ms | 0 | |
| 0.5 | 123,904 | +26% | 79% | 2,363 | 2,902 ms | 0 | 23,169 MiB |
| 0.45 | 81,920 | −17% | 100% | 2,146 | 3,783 ms | 67 | |
| 0.4 | 39,936 | −59% | 100% | 1,515 | 14,322 ms | 103 | |

**Takeaway:** the traffic sets the KV need, not the allocation. Size the KV cache to concurrency × (prompt + output) plus headroom: +26% ran clean and −17% did not.

## Experiment 2: batch width (`--max-num-seqs`)

Chat traffic, 256 concurrent requests.

![Batch width results](results/2_max_num_seqs.png)

| max-num-seqs | Output tok/s | Gain vs previous | p95 TPOT |
|---|---|---|---|
| 32 | 1,082 | | 29.4 ms |
| 64 | 1,720 | +59% | 36.3 ms |
| 128 | 2,462 | +43% | 49.8 ms |
| 256 | 3,134 | +27% | 65.2 ms |

**Takeaway:** 2.9× the throughput for 2.2× the time per token, with shrinking gains: bandwidth-bound moving toward compute-bound. Batch jobs want 256; streaming chat is better at 64 to 128. Time to first token isn't compared here because at small `max-num-seqs` it mostly measures queueing.

## Experiment 3: prefill chunk size (`--max-num-batched-tokens`)

64 concurrent requests, both traffic shapes.

![RAG chunk size results](results/3_batched_tokens_rag.png)

![Chat chunk size results](results/4_batched_tokens_chat.png)

| max-num-batched-tokens | RAG p50 TTFT | RAG p95 TTFT | RAG p95 TPOT | RAG tok/s | Chat p50 TTFT | Chat tok/s |
|---|---|---|---|---|---|---|
| 512 | 8,334 ms | 8,475 ms | 63.3 ms | 544 | **219 ms** | 1,710 |
| 1024 | 972 ms | 6,206 ms | 108.3 ms | 582 | 350 ms | 1,671 |
| 2048 | **754 ms** | 5,632 ms | 109.9 ms | 582 | 482 ms | 1,649 |
| 4096 | 1,278 ms | 5,794 ms | 110.1 ms | 572 | 903 ms | 1,618 |

Chat p95 TPOT stayed between 34.8 and 36.5 ms across all four values.

**Takeaway:** the same flag gives opposite answers. Long RAG prompts need big chunks for a fast first token, at the cost of time per token. Short chat prompts want small chunks so prefill doesn't crowd out decode.

## Same GPU, different goal, different config

| Client goal | Bottleneck it hits | Setting that won | Evidence |
|---|---|---|---|
| Max throughput (batch jobs) | Bandwidth → compute | `max-num-seqs 256` | 3,134 tok/s vs 1,082 at 32 |
| Smooth streaming | Bandwidth | `max-num-seqs 32–64` | p95 TPOT 29–36 ms vs 65 ms |
| Fast first token, chat | Compute (prefill) | `max-num-batched-tokens 512` | p50 TTFT 219 ms vs 903 ms at 4096 |
| Fast first token, RAG | Compute (prefill) | `max-num-batched-tokens 2048` | p50 TTFT 0.75 s vs 8.3 s at 512 |
| More models per GPU | Capacity | `gpu-memory-utilization 0.5` | 17.2 GiB freed, −1% throughput |

## Limits

- One run per setting: differences under about 5% may be noise.
- Synthetic traffic with fixed lengths; real traffic has a long tail.
- One model and one GPU; random prompts, so prefix caching had nothing to reuse.
- At 0.9, experiment 1 had 24.46 GiB of KV cache vs about 29 GiB in experiments 2–4 at the same setting, likely because the default `max-num-batched-tokens` reserves more activation memory.

## What's in `results/`

| Path | Contents |
|---|---|
| `results/report.md` | Auto-generated summary tables for every run |
| `results/<experiment>/run_<flag>=<value>.json` | One summary per run: bench metrics, KV usage percentiles, preemptions, peak GPU memory, KV cache size from the server log |
| `results/<experiment>/bench_<flag>=<value>.json` | Raw `vllm bench serve` result |
| `results/<experiment>/*.stdout.txt`, `server_*.log` | Benchmark output and vLLM server logs |
| `results/<experiment>.png` | Per-experiment charts: throughput, p95 TTFT, p95 TPOT |
| `results/run_all.log`, `gpu.txt`, `vllm_version.txt` | Full run log and environment |

Experiments: `1_kv_cache`, `2_max_num_seqs`, `3_batched_tokens_rag`, `4_batched_tokens_chat`.

## Next

- Three repeats per setting for error bars
- Replay a real traffic trace instead of fixed lengths
- vLLM inside fractional GPUs (HAMi memory and core limits)
- Qwen3-8B and FP8 KV cache

---

Avesh Padaya · December 2026
