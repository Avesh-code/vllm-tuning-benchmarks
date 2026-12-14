# vLLM tuning experiments

## 1_kv_cache: `--gpu-memory-utilization`

Model `Qwen/Qwen2.5-7B-Instruct`, workload `chat` (512 in / 256 out), concurrency 128, 400 prompts, max-model-len 4096, GPU memory 45 GiB.

| value | status | out tok/s | req/s | p95 TTFT ms | p95 TPOT ms | KV cache tokens | KV used p95 | KV used max | preemptions | peak GPU MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.4 | ok | 1,515 | 5.92 | 14,322 | 59.3 | 39,936 | 100% | 100% | 103 | 18,373 |
| 0.45 | ok | 2,146 | 8.38 | 3,783 | 61.1 | 81,920 | 100% | 100% | 67 | 20,873 |
| 0.5 | ok | 2,363 | 9.23 | 2,902 | 49.1 | 123,904 | 79% | 79% | 0 | 23,169 |
| 0.6 | ok | 2,372 | 9.27 | 2,715 | 48.8 | 206,848 | 47% | 48% | 0 | 27,661 |
| 0.9 | ok | 2,385 | 9.32 | 2,816 | 48.5 | 447,488 | 22% | 22% | 0 | 40,831 |

KV cache actually used during the benchmark:

- `gpu-memory-utilization=0.4`: 39,936 KV tokens allocated, p95 use 100% (about 39,936 tokens), 103 preemptions
- `gpu-memory-utilization=0.45`: 81,920 KV tokens allocated, p95 use 100% (about 81,727 tokens), 67 preemptions
- `gpu-memory-utilization=0.5`: 123,904 KV tokens allocated, p95 use 79% (about 98,226 tokens), 0 preemptions
- `gpu-memory-utilization=0.6`: 206,848 KV tokens allocated, p95 use 47% (about 98,238 tokens), 0 preemptions
- `gpu-memory-utilization=0.9`: 447,488 KV tokens allocated, p95 use 22% (about 97,966 tokens), 0 preemptions

![1_kv_cache](1_kv_cache.png)

## 2_max_num_seqs: `--max-num-seqs`

Model `Qwen/Qwen2.5-7B-Instruct`, workload `chat` (512 in / 256 out), concurrency 256, 400 prompts, max-model-len 4096, GPU memory 45 GiB.

| value | status | out tok/s | req/s | p95 TTFT ms | p95 TPOT ms | KV cache tokens | KV used p95 | KV used max | preemptions | peak GPU MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | ok | 1,082 | 4.22 | 54,139 | 29.4 | 512,000 | 5% | 5% | 0 | 43,659 |
| 64 | ok | 1,720 | 6.72 | 29,685 | 36.3 | 509,952 | 10% | 10% | 0 | 43,635 |
| 128 | ok | 2,462 | 9.62 | 16,647 | 49.8 | 506,880 | 19% | 19% | 0 | 43,823 |
| 256 | ok | 3,134 | 12.24 | 6,089 | 65.2 | 510,976 | 36% | 38% | 0 | 44,915 |

KV cache actually used during the benchmark:

- `max-num-seqs=32`: 512,000 KV tokens allocated, p95 use 5% (about 24,579 tokens), 0 preemptions
- `max-num-seqs=64`: 509,952 KV tokens allocated, p95 use 10% (about 49,158 tokens), 0 preemptions
- `max-num-seqs=128`: 506,880 KV tokens allocated, p95 use 19% (about 98,239 tokens), 0 preemptions
- `max-num-seqs=256`: 510,976 KV tokens allocated, p95 use 36% (about 182,294 tokens), 0 preemptions

![2_max_num_seqs](2_max_num_seqs.png)

## 3_batched_tokens_rag: `--max-num-batched-tokens`

Model `Qwen/Qwen2.5-7B-Instruct`, workload `rag` (2048 in / 128 out), concurrency 64, 400 prompts, max-model-len 4096, GPU memory 45 GiB.

| value | status | out tok/s | req/s | p95 TTFT ms | p95 TPOT ms | KV cache tokens | KV used p95 | KV used max | preemptions | peak GPU MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| 512 | ok | 544 | 4.25 | 8,475 | 63.3 | 501,760 | 19% | 25% | 0 | 44,175 |
| 1024 | ok | 582 | 4.55 | 6,206 | 108.3 | 501,760 | 26% | 28% | 0 | 43,537 |
| 2048 | ok | 582 | 4.54 | 5,632 | 109.9 | 510,976 | 27% | 27% | 0 | 44,133 |
| 4096 | ok | 572 | 4.47 | 5,794 | 110.1 | 501,760 | 28% | 28% | 0 | 44,073 |

KV cache actually used during the benchmark:

- `max-num-batched-tokens=512`: 501,760 KV tokens allocated, p95 use 19% (about 95,500 tokens), 0 preemptions
- `max-num-batched-tokens=1024`: 501,760 KV tokens allocated, p95 use 26% (about 132,842 tokens), 0 preemptions
- `max-num-batched-tokens=2048`: 510,976 KV tokens allocated, p95 use 27% (about 138,078 tokens), 0 preemptions
- `max-num-batched-tokens=4096`: 501,760 KV tokens allocated, p95 use 28% (about 139,224 tokens), 0 preemptions

![3_batched_tokens_rag](3_batched_tokens_rag.png)

## 4_batched_tokens_chat: `--max-num-batched-tokens`

Model `Qwen/Qwen2.5-7B-Instruct`, workload `chat` (512 in / 256 out), concurrency 64, 400 prompts, max-model-len 4096, GPU memory 45 GiB.

| value | status | out tok/s | req/s | p95 TTFT ms | p95 TPOT ms | KV cache tokens | KV used p95 | KV used max | preemptions | peak GPU MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| 512 | ok | 1,710 | 6.68 | 1,576 | 34.8 | 468,992 | 10% | 10% | 0 | 44,828 |
| 1024 | ok | 1,671 | 6.53 | 1,392 | 35.7 | 468,992 | 10% | 10% | 0 | 44,076 |
| 2048 | ok | 1,649 | 6.44 | 1,553 | 36.2 | 467,968 | 11% | 11% | 0 | 44,112 |
| 4096 | ok | 1,618 | 6.32 | 1,908 | 36.5 | 462,848 | 11% | 11% | 0 | 44,134 |

KV cache actually used during the benchmark:

- `max-num-batched-tokens=512`: 468,992 KV tokens allocated, p95 use 10% (about 47,827 tokens), 0 preemptions
- `max-num-batched-tokens=1024`: 468,992 KV tokens allocated, p95 use 10% (about 49,069 tokens), 0 preemptions
- `max-num-batched-tokens=2048`: 467,968 KV tokens allocated, p95 use 11% (about 49,158 tokens), 0 preemptions
- `max-num-batched-tokens=4096`: 462,848 KV tokens allocated, p95 use 11% (about 49,158 tokens), 0 preemptions

![4_batched_tokens_chat](4_batched_tokens_chat.png)
