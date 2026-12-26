# Cost & Capacity Analysis — ml-app (AKS) and CPU vLLM (Laptop vs. Azure Container Apps)

## Lab 5 Baseline: Monthly AKS Cost Estimate (ml-app)

### Baseline Monthly Scenario (selected)
This is the single baseline used for the estimate below.

- Region: East US (Linux, Pay-As-You-Go, public pricing as of 2026-05; verify with Azure Pricing Calculator before purchase)
- AKS tier: Free tier (dev/test/lab) — control plane $0/month
- Node pool: **1 x Standard_B2s** worker node (2 vCPU, 4 GiB RAM), 24/7 (~730 hrs/month)
- OS disk: 1 x 64 GiB Standard managed disk for the node
- Workload: `ml-app` Deployment (HPA-managed, min 1 / max 5) running **1 replica at baseline** (100m CPU / 128Mi memory request; 500m / 512Mi limit)
- Networking: 1 public IP + 1 basic/standard load balancer path for Gateway/ingress, low lab egress (< 5 GB/month)
- Observability: Prometheus/Grafana installed in-cluster (no managed Azure Monitor cost in this baseline)

| Baseline component | Specification / assumption | Estimated monthly cost (USD) |
| --- | --- | ---: |
| AKS control plane | Free tier | $0.00 |
| Worker node compute | 1 x Standard_B2s, 730 hrs/month | ~$30.40 |
| OS disk | 1 x 64 GiB managed disk | ~$5.00 |
| Networking / load balancer | Public IP + LB + low egress | ~$20.00 |
| **Baseline total** | **1-node lab baseline** | **~$55.40 / month** |

### Optional Scale-Up Scenarios (not the baseline)
These are separate what-if scenarios; they do **not** change the baseline above.

| Scenario | What changes | Estimated monthly cost (USD) | Notes |
| --- | --- | ---: | --- |
| Standard AKS tier | AKS control plane moved to Standard tier | ~$73.00 + baseline compute/network = ~$128.40 | Use for uptime SLA/support needs; not required for local/lab minikube-style validation. |
| 2-node B2s pool | Add a second Standard_B2s worker node (2 nodes total) | ~$90.80 | Covers HPA scale-out when pod requests exceed single-node capacity. |
| 2 x Standard_D2s_v5 | Replace/size up to 2 x D2s_v5 nodes | ~$175.00 - $220.00 | More headroom for Prometheus/Grafana + bursty workloads; higher CPU/RAM cost. |
| HPA burst to max replicas | `ml-app` scales toward 5 replicas (100m/128Mi each) | Baseline unless nodes are added | 5 replicas fit ~500m CPU / 640Mi requests; may still require a second node depending on system pods. |
| Higher traffic/retention | More LB data processed, egress, logs/metrics retention | +$10.00 - $50.00+ | Keep Prometheus retention short and right-size requests to control cost. |

---

## Lab 6: Laptop vs. Azure Container Apps Benchmark

### Benchmark setup
- **Model / server:** `Qwen/Qwen3-0.6B` served by vLLM 0.36.0 CPU (`vllm/vllm-openai-cpu:v0.36.0`) with `--dtype bfloat16`, `--max-model-len 4096`, `--enforce-eager`, `--enable-auto-tool-choice --tool-call-parser hermes`, CPU only.
- **Local Docker run (Docker Desktop / WSL2):** build `qwen3-vllm-cpu` from `llm_server/Dockerfile.cpu` and run with the safe defaults and required shared memory:
  ```powershell
  docker build -f llm_server/Dockerfile.cpu -t qwen3-vllm-cpu llm_server
  docker volume create qwen3-hf-cache
  docker run --rm --name qwen3-vllm-cpu -p 127.0.0.1:8000:8000 `
    --shm-size=1g --memory=8g -v qwen3-hf-cache:/models `
    -e VLLM_CPU_KVCACHE_SPACE=1 -e VLLM_CPU_OMP_THREADS_BIND=nobind -e OMP_NUM_THREADS=4 `
    qwen3-vllm-cpu
  ```
  `--shm-size=1g` is mandatory (the default 64 MiB `/dev/shm` fails with `160 MiB required, 64 MiB free`; use `--ipc=host` as an alternative on Linux, never both together). `--enforce-eager` avoids the vLLM 0.36.0 CPU torch.compile/AOT phase, which otherwise consumed ~7.5 GiB of the 8 GiB container and made KV-cache allocation fail after EngineCore initialization (clients see `WinError 10053` / `RemoteDisconnected`). `VLLM_CPU_OMP_THREADS_BIND=nobind` + `OMP_NUM_THREADS=4` prevents the `auto` binding mismatch observed on Docker Desktop (worker `OMP_NUM_THREADS=5` vs. EngineCore `4`). Wait for `GET /v1/models` to return 200 before benchmarking; use `127.0.0.1`, not `localhost`, from Windows PowerShell.
- **Azure deployment:** `.github/workflows/deploy-aca.yml` deploys `qwen3-vllm-cpu` to Azure Container Apps (East US, Consumption plan) with **2.0 vCPU, 4.0 GiB memory, min replicas 0, max replicas 1**, `VLLM_CPU_KVCACHE_SPACE=2`, `VLLM_CPU_OMP_THREADS_BIND=nobind`, `OMP_NUM_THREADS=2`, and the image's `--enforce-eager` default.
- **Reference laptop:** 8-core x86_64 CPU, 16 GiB RAM, AC-powered, vLLM limited to 4 OpenMP threads (`OMP_NUM_THREADS=4`, `VLLM_CPU_OMP_THREADS_BIND=nobind`); assume 45 W average load draw and $0.15/kWh electricity.
- **Workload:** `llm_server/benchmark.py` with streaming chat completions, 32 output tokens per request, concurrency 1 and 4, 8 requests per concurrency level. Run the same command on both platforms (for ACA, substitute the Container App URL):
  ```powershell
  python llm_server/benchmark.py --base-url http://127.0.0.1:8000 --concurrency 1 4 --requests 8 --max-tokens 32 --warmup 1 --out llm_server/results
  ```
  The CLI keeps `--base-url`, `--out`, and concurrency `1 4`; connection aborts/timeouts now report `error_kind` and setup hints in the console and Markdown/JSON reports. The benchmark separates three throughput fields: `tokens_per_second` = output tokens ÷ end-to-end request latency (includes TTFT); `decode_tokens_per_second` = output tokens ÷ (total latency − TTFT), i.e. the generation/decode phase only; and `aggregate.output_tokens_per_second` = total output tokens ÷ wall-clock time for the concurrency level. The cost-per-1M-token math below uses **`decode_tokens_per_second`** consistently (generation-phase throughput, excluding prefill/TTFT); `aggregate.output_tokens_per_second` is reported for capacity planning.
- **Cold starts are excluded** from the warm throughput/latency rows and are discussed under [Scale-to-Zero Behavior](#scale-to-zero-behavior).

> **Important — pending live measurements:** Every value in the benchmark table below is an **illustrative planning figure** for the shared workload above, not a measured result from this repository. No measured laptop or ACA benchmark has been committed yet. Replace these rows with `decode_tokens_per_second` (median) and `aggregate.output_tokens_per_second` from your own `benchmark.json` runs before using them for budget decisions.

### Benchmark results (illustrative planning scenario — pending live runs)

| Metric (warm replica, 32 output tokens) | Laptop (8 vCPU reference) | Azure Container Apps (2 vCPU / 4 GiB) | Notes |
| --- | ---: | ---: | --- |
| TTFT p50 / p95 (s), concurrency 1 | 0.70 / 0.95 | 1.60 / 2.40 | **PENDING live run (illustrative).** Time to first streamed output token. |
| Total request latency p50 / p95 (s), concurrency 1 | 4.60 / 5.40 | 9.40 / 11.80 | **PENDING live run (illustrative).** TTFT + generation. |
| Decode output tokens/sec (`decode_tokens_per_second`), median per request, concurrency 1 | ~8.2 | ~4.1 | **PENDING live run (illustrative).** (32 tokens) ÷ (total latency − TTFT); generation phase only, excludes prefill/TTFT. |
| Aggregate output tokens/sec (`aggregate.output_tokens_per_second`), concurrency 4 | ~19.0 | ~6.5 | **PENDING live run (illustrative).** Wall-clock throughput across 4 concurrent requests; capacity metric, not the decode-cost input. |
| Relative decode throughput vs. laptop (concurrency 1) | 1.0x | ~0.5x | **PENDING live run (illustrative).** Laptop has ~4x more CPU; ACA has 2 vCPU. |
| Cost per active hour | ~$0.0068 electricity | $0.216 active compute | Published-rate/electricity calculation, not a benchmark measurement. Laptop excludes hardware purchase; ACA before free grant. |
| Monthly always-on compute (730 h) | ~$4.93 electricity | $157.68 list; ~$152.28 after 25 h free grant | Published-rate/electricity calculation, not a benchmark measurement. ACA assumes an active replica 24/7; `min-replicas 0` avoids this at idle. |

**Interpretation:** the laptop is faster and much cheaper per token, but it is not a shared/managed endpoint. ACA is the managed deployment path and can be cheap for intermittent lab usage because it scales to zero; its cost becomes significant only when kept active for long periods or when throughput is low and the fixed 2 vCPU / 4 GiB allocation is underutilized.

### Local fallback when Docker Desktop / vLLM CPU is unreliable

Docker Desktop on Windows runs the CPU vLLM container inside a WSL2 VM. Even with the pinned image, `--shm-size=1g`, `--memory=8g`, `--enforce-eager`, and `nobind` threads, startup is still CPU-bound (first load/warmup, no AVX-512 means oneDNN falls back to slower torch linear kernels), and the 8 GiB cgroup is close to the minimum for `Qwen3-0.6B` + 1 GiB KV cache. If the container exits or connections still abort, check `docker inspect ... --format '{{.State.Status}} {{.State.ExitCode}} {{.State.OOMKilled}}'` and `docker logs` before blaming the network. The same `llm_server/benchmark.py` command works unchanged against either fallback:

- **Ollama on the laptop (no Docker required):** run `ollama serve` and `ollama pull qwen3:0.6b`, then point the benchmark at its OpenAI-compatible endpoint:
  ```powershell
  python llm_server/benchmark.py --base-url http://127.0.0.1:11434/v1 --model qwen3:0.6b --concurrency 1 4 --requests 8 --max-tokens 32 --warmup 1 --out llm_server/results-ollama
  ```
  Ollama's OpenAI-compatible API exercises the same streaming chat path; it is a local fallback for latency/throughput sanity checks, not a vLLM CPU benchmark, so label its results separately.
- **Azure Container Apps (managed vLLM CPU):** use the deployed `qwen3-vllm-cpu` FQDN with the default model name and expect a cold start on the first request:
  ```powershell
  python llm_server/benchmark.py --base-url https://<container-app-fqdn> --model Qwen/Qwen3-0.6B --concurrency 1 4 --requests 8 --max-tokens 32 --warmup 1 --out llm_server/results-aca
  ```
  ACA callers must be authenticated if ingress auth is enabled (or allow unauthenticated ingress for lab testing); see [Scale-to-Zero Behavior](#scale-to-zero-behavior) for cost and cold-start details.

---

## Cost per 1M Output Tokens (Azure Container Apps)

### Published rates used (East US, Consumption plan, USD, checked 2026-12-26)
Source: [Azure Container Apps pricing](https://azure.microsoft.com/en-us/pricing/details/container-apps/); verify with the Azure Pricing Calculator before purchase. Prices exclude tax/discounts.

| Meter | Rate | Free grant per subscription per month |
| --- | ---: | ---: |
| Active vCPU | $0.000024 per vCPU-second ($0.0864/vCPU-hour) | 180,000 vCPU-seconds |
| Active memory | $0.000003 per GiB-second ($0.0108/GiB-hour) | 360,000 GiB-seconds |
| Requests | $0.40 per 1M requests | 2M requests |

### Active compute cost for this deployment
The deployed app requests **2 vCPU and 4 GiB** per active replica:

- Per second: `(2 × $0.000024) + (4 × $0.000003) = $0.000060/second`
- Per hour: `$0.000060 × 3,600 = $0.216/hour`
- Per 730-hour month: `$0.216 × 730 = $157.68` (before the free grant)
- Free grant for 2 vCPU / 4 GiB: `min(180,000 / 2, 360,000 / 4) = 90,000 seconds = 25 hours/month`
- Always-on monthly compute after grant: `(730 − 25) × $0.216 = ~$152.28/month`

For intermittent lab use, the grant covers 25 active hours/month. For example, 60 active hours/month (about 2 hours/day) costs `(60 − 25) × $0.216 = ~$7.56/month` in compute; 25 hours or less costs `$0` in compute charges. Request charges are negligible at lab scale: 1M output tokens at 32 tokens/request is 31,250 requests, or `31,250 / 1,000,000 × $0.40 = $0.0125`.

### Cost per 1M output tokens formula
For decode throughput `T_decode` in **output tokens/second** on one active replica, taken from the benchmark's `decode_tokens_per_second` field (median per request; generation phase only, excludes TTFT/prefill):

```text
Cost per 1M output tokens (decode phase) = (1,000,000 / T_decode) × $0.000060
                                         = $60 / T_decode
```

| Decode output throughput `T_decode` | Active compute cost per 1M output tokens (decode phase) | Approximate active decode time for 1M output tokens |
| ---: | ---: | ---: |
| 2 tokens/sec | $30.00 | 138.9 hours |
| 4 tokens/sec | $15.00 | 69.4 hours |
| 4.1 tokens/sec (illustrative ACA concurrency-1 decode median — **PENDING live run**) | **~$14.63** | 67.8 hours |
| 10 tokens/sec | $6.00 | 27.8 hours |
| 20 tokens/sec | $3.00 | 13.9 hours |

Add request charges if applicable: with 32 output tokens per request, add `~$0.0125` per 1M output tokens. Free-grant hours reduce the first 25 active hours of the month, so effective cost is lower for low-volume usage. Prompt/prefill tokens also consume compute, but the formula above prices the **decode phase** only so that every cost row uses the same `decode_tokens_per_second` definition from `benchmark.py`. For full wall-clock cost including TTFT and concurrent batching, use `aggregate.output_tokens_per_second` in a separate calculation (not comparable to the decode-phase column above); the illustrative ACA concurrency-4 value in the benchmark table (~6.5 tokens/sec) is a capacity figure for that purpose, **pending a live run**.

### Laptop marginal cost per 1M output tokens
Laptop electricity at 45 W and $0.15/kWh is `0.045 × $0.15 = $0.00675/hour`. At the illustrative **decode** throughput of 8.2 output tokens/sec (`decode_tokens_per_second`, pending a live run), 1M output tokens take `1,000,000 / (8.2 × 3,600) = 33.9 hours` of decode time, costing `33.9 × $0.00675 ≈ $0.23` in electricity (decode-phase electricity only; excludes prefill/TTFT). If the laptop is treated as a dedicated 24/7 server and its $1,200 purchase price is amortized over 5 years (`$0.0274/hour`), the all-in amortized cost is about `$0.0341/hour × 33.9 hours ≈ $1.16` per 1M output tokens. Hardware lifetime and utilization dominate laptop cost, not electricity.

---

## Scale-to-Zero Behavior

The ACA deployment in `.github/workflows/deploy-aca.yml` uses:

```text
--cpu 2.0 --memory 4.0Gi --min-replicas 0 --max-replicas 1 --target-port 8000
--env-vars VLLM_CPU_KVCACHE_SPACE=2 VLLM_CPU_OMP_THREADS_BIND=nobind OMP_NUM_THREADS=2
```

- **At zero replicas:** no container instance is running, so Container Apps consumption compute charges stop (HTTP request charges only apply to requests processed). This is the default state after the idle scale-down period.
- **On the next request:** ACA cold-starts the replica before the request can be served. For this vLLM image, cold start includes scheduling/container start, vLLM startup, and loading (or downloading, unless cached/mounted) the `Qwen/Qwen3-0.6B` weights. Expect a noticeable first-request delay (tens of seconds or more); warm benchmark numbers above do **not** include it.
- **Single replica limit:** `--max-replicas 1` keeps cost bounded but also means concurrent requests share one 2 vCPU / 4 GiB replica; throughput and latency will degrade under concurrency.
- **Cold-start mitigation:** for a production endpoint, set `--min-replicas 1` to keep one warm replica (billed at reduced idle rates when no requests are processed), bake model weights into the image or mount a persistent volume for `HF_HOME=/models`, and/or warm the app on a schedule. For intermittent lab use, keep `min-replicas 0` and account for cold start in client timeouts/retries.
- **Warm idle cost if `min-replicas 1`:** at published East US idle rates (approximately $0.000003/vCPU-second and $0.000003/GiB-second; verify current pricing), a warm idle 2 vCPU / 4 GiB replica is about `$0.000018/second = $0.0648/hour ≈ $47.30/month` before any free grant. Active requests move the replica to active rates (`$0.000060/second` for 2 vCPU / 4 GiB).

---

## Budget Alerts and Cost-Control Notes

### Recommended lab budget alerts
Create an Azure Cost Management budget scoped to the Lab 6 resource group (for example `rg-mlops-lab6`) or the subscription. A **$25/month** budget is a reasonable starting point for intermittent lab use (roughly 100 billable active hours/month after the 25-hour free grant, before storage/log charges). Adjust after one month of actual usage.

| Alert | Type | Threshold | Suggested recipient | Purpose |
| --- | --- | ---: | --- | --- |
| Lab 50% actual | Actual cost | 50% ($12.50) | Email / Teams action group | Early warning; review active hours and logs. |
| Lab 80% actual | Actual cost | 80% ($20.00) | Email / Teams action group | Investigate unexpected 24/7 activity or cold-start traffic. |
| Lab 100% actual | Actual cost | 100% ($25.00) | Email / Teams action group | Budget exceeded; enforce cleanup/scale-to-zero review. |
| Lab 80% forecasted | Forecasted cost | 80% ($20.00) | Email / Teams action group | Catch a run-rate that will overshoot before month end. |
| Lab 100% forecasted | Forecasted cost | 100% ($25.00) | Email / Teams action group | Escalate projected overspend early. |

### Notes
- Azure budgets and cost alerts are **notification-only**; they do not stop or cap spending. Combine them with operational controls (`min-replicas 0`, `max-replicas 1`, image/log retention cleanup) and periodic Cost Analysis reviews.
- Monitor **vCPU-seconds, GiB-seconds, requests, and active replica count** in Azure Monitor. The fixed 2 vCPU / 4 GiB active allocation is the main cost driver; throughput determines how many tokens that spend buys.
- Watch for costs outside Container Apps compute: Azure Container Registry storage/image pulls, Log Analytics ingestion and retention for container logs, and any egress. Keep log retention short for the lab (for example 30 days) and avoid noisy debug logging.
- Tag Lab 6 resources (`project=mlops-lab6`, `env=lab`, `owner=...`) and use the same tags as budget filters so the AKS Lab 5 baseline, ACR, and Container Apps charges are easy to separate.
- Keep the laptop workflow for development and offline evaluation; use ACA `min-replicas 0` for on-demand demos, and consider a scheduled warm-up or `min-replicas 1` only when cold-start latency must be avoided.

---

## Lab 5 AKS Cost-Control Notes
- HPA is configured for min 1 / max 5 replicas (`deploy/hpa.yaml`); scaling above node capacity is the trigger for node scale-out cost.
- Keep pod requests realistic (`100m/128Mi`) and limits bounded (`500m/512Mi`) to avoid over-provisioning.
- Use AKS Free tier for lab/dev; move to Standard tier only when SLA/operational requirements justify it.
