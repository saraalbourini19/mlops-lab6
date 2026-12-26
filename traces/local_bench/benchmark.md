# vLLM CPU Benchmark Summary

- **Endpoint:** `http://127.0.0.1:8000/v1/chat/completions`
- **Model:** `Qwen/Qwen3-0.6B`
- **Requests per concurrency level:** 8
- **Concurrency levels:** 1, 4
- **Max output tokens:** 32
- **Warm-up requests per level:** 1
- **Timestamp (UTC):** 2026-12-26T18:19:44Z

| Concurrency | Requests | Succeeded | Mean TTFT (s) | P95 TTFT (s) | Mean Latency (s) | P95 Latency (s) | Mean Tokens/s | Aggregate Tokens/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 8 | 0.9220 | 0.9543 | 3.9173 | 4.0170 | 7.66 | 7.66 |
| 4 | 8 | 8 | 2.8230 | 3.4494 | 10.4839 | 10.5829 | 2.86 | 11.42 |

_Mean Tokens/s = output tokens / end-to-end latency per successful request. JSON `decode_tokens_per_second` uses output tokens / (total latency - TTFT), excluding prefill. Aggregate Tokens/s = total output tokens / wall-clock time for the concurrency level._
