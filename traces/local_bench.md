# vLLM CPU Benchmark Summary

- **Endpoint:** `http://localhost:8000/v1/chat/completions`
- **Model:** `Qwen/Qwen3-0.6B`
- **Requests per concurrency level:** 8
- **Concurrency levels:** 1, 4
- **Max output tokens:** 32
- **Timestamp (UTC):** 2026-12-26T15:14:54Z

| Concurrency | Requests | Succeeded | Mean TTFT (s) | P95 TTFT (s) | Mean Latency (s) | P95 Latency (s) | Mean Tokens/s | Aggregate Tokens/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 0 | n/a | n/a | n/a | n/a | n/a | 0.00 |
| 4 | 8 | 0 | n/a | n/a | n/a | n/a | n/a | 0.00 |

## Failures

- Concurrency 1, request 0: connection error: [WinError 10061] No connection could be made because the target machine actively refused it
- Concurrency 1, request 1: connection error: [WinError 10061] No connection could be made because the target machine actively refused it
- Concurrency 1, request 2: connection error: [WinError 10061] No connection could be made because the target machine actively refused it
- Concurrency 1, request 3: connection error: [WinError 10061] No connection could be made because the target machine actively refused it
- Concurrency 1, request 4: connection error: [WinError 10061] No connection could be made because the target machine actively refused it
- Concurrency 1, request 5: connection error: [WinError 10061] No connection could be made because the target machine actively refused it
- Concurrency 1, request 6: connection error: [WinError 10061] No connection could be made because the target machine actively refused it
- Concurrency 1, request 7: connection error: [WinError 10061] No connection could be made because the target machine actively refused it
- Concurrency 4, request 0: connection error: [WinError 10061] No connection could be made because the target machine actively refused it
- Concurrency 4, request 1: connection error: [WinError 10061] No connection could be made because the target machine actively refused it
- ... and 6 more failure(s); see the JSON report.

_Mean Tokens/s = output tokens / end-to-end latency per successful request. Aggregate Tokens/s = total output tokens / wall-clock time for the concurrency level._
