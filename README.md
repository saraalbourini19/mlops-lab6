# ml-app — Lab 5 (Kubernetes, GitOps, Observability, Drift, Cost)

## Repository layout

| Path | Purpose |
| --- | --- |
| `app/` | `rag_agent.py` (FastAPI RAG agent exposing `/ask`, `/health`, `/metrics`), `guardrails.py`, `ml_service/server.py` (FastAPI ML app exposing `/health`, `/predict`, `/metrics`) and `ml_service/Dockerfile` |
| `deploy/` | Deployment, Service, HPA, GatewayClass/Gateway/HTTPRoute (Argo CD source path) |
| `argocd/application.yaml` | Argo CD Application pointing at `deploy/` on `main` |
| `.github/workflows/ci.yml` | CI: builds/pushes image to GHCR and bumps the image tag in `deploy/deployment.yaml` by commit; Argo CD then syncs it |
| `monitoring/` | Prometheus `ServiceMonitor` + setup/verification instructions |
| `grafana-dashboard.json` | Ten-panel dashboard: RPS, p95 latency, 5xx error rate, prediction distribution, prompt tokens, completion tokens, tokens/sec, LLM latency p50/p95, and guardrail blocks |
| `slo-alert.yaml` | PrometheusRule with recording rules + availability (99.9%) and latency (p95 ≤ 0.5s) alerts |
| `loadtest/k6-load-test.js` | k6 load test that drives CPU so the HPA scales out |
| `generate_drift_report.py` | Generates reference/shifted CSVs and the Evidently HTML drift report |
| `evidently-drift-report.html`, `drift-report.md` | Drift report artifacts |
| `llm_server/Dockerfile.cpu` | CPU-only vLLM 0.36.0 OpenAI-compatible server image (`qwen3-vllm-cpu`) |
| `llm_server/benchmark.py` | Streaming TTFT/latency/throughput benchmark CLI (stdlib only; concurrency 1 and 4) |
| `COST.md` | Monthly AKS cost estimate, Lab 6 vLLM vs. ACA cost analysis, and local fallback notes |
| `ROLLBACK.md`, `lab5-evidence.md` | Rollback guide and cluster evidence |

## GitOps flow (CI → Argo CD)

1. A change under `app/` is pushed to `main`.
2. GitHub Actions builds `ghcr.io/<owner>/mlops-lab5:<short-sha>`, pushes it, and commits the new image tag to `deploy/deployment.yaml` (also switching `imagePullPolicy` to `IfNotPresent`).
3. Argo CD auto-syncs `deploy/` and rolls out the new image.
4. To roll back, revert the commit (or `kubectl rollout undo`) — see `ROLLBACK.md`.

> Make the GHCR package public (or add an `imagePullSecret`) so minikube can pull it. For purely local work you can still build into minikube with `minikube image build -t ml-app:v1 app` and keep `ml-app:v1` + `imagePullPolicy: Never`.

## Local build (minikube Docker driver)

```powershell
minikube start --driver=docker --cpus=4 --memory=6144 --addons=metrics-server
minikube image build -t ml-app:v1 app
kubectl apply -f deploy/
```

## Observability and load test

```powershell
kubectl apply -f monitoring/servicemonitor.yaml
kubectl apply -f slo-alert.yaml
# Grafana: import grafana-dashboard.json; see monitoring/README.md

kubectl port-forward svc/ml-app 8000:8000
k6 run loadtest/k6-load-test.js
kubectl get hpa ml-app-hpa -w
```

`/predict` includes a small CPU workload (`PREDICT_WORK_ITERATIONS`, default 40000) so the load test pushes CPU well above the HPA's 70% target and replicas scale from 1 toward 5.

## Lab 5 Verification

- **GitOps Rollback:** Argo CD synced `ml-app` and reverted bad image tags back to `v1` (commits `7538e81` bad rollout, `333b751` revert).
- **HPA Scaling:** `ml-app-hpa` (1 to 5 replicas, 70% CPU target against 100m request); see `loadtest/k6-load-test.js` and `lab5-evidence.md`.
- **Gateway API Routing:** Created `GatewayClass` `envoy` (`gateway.envoyproxy.io/gatewayclass-controller`), ran `minikube tunnel`, confirmed `ml-gateway` `PROGRAMMED: True` at `127.0.0.1` and `ml-app-route` `Accepted: True`, and verified HTTP 200 routing to `ml-app`.

## Lab 6: Local CPU vLLM serving and benchmark (Docker Desktop / WSL2)

`llm_server/Dockerfile.cpu` serves `Qwen/Qwen3-0.6B` with vLLM 0.36.0's CPU image (`vllm/vllm-openai-cpu:v0.36.0`). The image defaults are tuned so EngineCore does not exit after initialization and drop Windows client connections (`WinError 10053` / `RemoteDisconnected`):

- `--enforce-eager`: skips torch.compile/AOT compilation and warmup. Without it, vLLM 0.36.0 took ~4 minutes of extra compile time and pushed the 8 GiB container to ~0.5 GiB free after saving AOT compiled functions, so KV-cache allocation failed and the API process exited.
- `VLLM_CPU_OMP_THREADS_BIND=nobind` + `OMP_NUM_THREADS=4`: avoids `auto` thread binding, which on Docker Desktop selected cores `[1,3,5,7,9]` and left the worker with `OMP_NUM_THREADS=5` while EngineCore kept `4`.
- `VLLM_CPU_KVCACHE_SPACE=1`: 1 GiB KV cache, which fits alongside the model inside `--memory=8g` in eager mode.

### Build and run (exact flags)

```powershell
docker build -f llm_server/Dockerfile.cpu -t qwen3-vllm-cpu llm_server

# Persistent HF cache avoids re-downloading ~1.4 GiB of weights every run.
docker volume create qwen3-hf-cache

docker run --rm --name qwen3-vllm-cpu `
  -p 127.0.0.1:8000:8000 `
  --shm-size=1g --memory=8g `
  -v qwen3-hf-cache:/models `
  -e VLLM_CPU_KVCACHE_SPACE=1 `
  -e VLLM_CPU_OMP_THREADS_BIND=nobind `
  -e OMP_NUM_THREADS=4 `
  qwen3-vllm-cpu
```

- **`--shm-size=1g` is required.** Docker's default `/dev/shm` is 64 MiB, and vLLM fails with `RuntimeError: Insufficient space in /dev/shm for shared-memory allocation: 160 MiB required, 64 MiB free`. Use `--ipc=host` instead on Linux if preferred, but do not combine `--ipc=host` with `--shm-size` (Docker ignores the latter).
- `--memory=8g` is the tested minimum with `--enforce-eager`. If you remove `--enforce-eager`, raise memory (for example `--memory=12g`) and expect several minutes of compile time.
- Add `--cpus=4` if you want Docker to cap CPU quota to match `OMP_NUM_THREADS=4`; the worker otherwise uses four threads on the available cores. Override `OMP_NUM_THREADS` together with `--cpus` if your host differs (for example `2` on 2 vCPU ACA).
- Use `127.0.0.1` rather than `localhost` from Windows PowerShell so the request does not resolve to IPv6 `::1` while the published port listens on IPv4. Also override `VLLM_CPU_OMP_THREADS_BIND` with an explicit list such as `0-3` only after checking those CPU ids exist in the container.

### Wait for readiness, then benchmark

The first startup still downloads/loads weights and warms up the eager model, so wait until `/v1/models` returns 200. Connections attempted before the API server is listening may be accepted by Docker Desktop's port proxy and then closed (`WinError 10053` / `RemoteDisconnected`).

```powershell
# Poll readiness (Ctrl+C to stop if the container exits; then check `docker logs qwen3-vllm-cpu`)
while ($true) {
  try { Invoke-RestMethod http://127.0.0.1:8000/v1/models -TimeoutSec 5; break }
  catch { Start-Sleep -Seconds 5 }
}

python llm_server/benchmark.py `
  --base-url http://127.0.0.1:8000 `
  --concurrency 1 4 --requests 8 --max-tokens 32 --warmup 1 `
  --out llm_server/results
```

`benchmark.py` keeps the existing CLI (`--base-url`, `--out`, `--concurrency` including 1 and 4) and now reports `error_kind` plus actionable hints for timeouts, connection aborts, and refused connections in both the console and the Markdown/JSON reports. It reports `tokens_per_second` (output tokens ÷ end-to-end latency) and `decode_tokens_per_second` (output tokens ÷ (total latency − TTFT)) in JSON, next to the wall-clock `aggregate.output_tokens_per_second`.

### Run the ML prediction service and wire the RAG agent

`app/ml_service/server.py` is a FastAPI service exposing `/health`, `/predict`, and `/metrics` on port 8000 inside its container. `app/rag_agent.py` calls `ML_PREDICT_URL`, which defaults to `http://127.0.0.1:8001/predict` so it does not collide with vLLM on port 8000. Run the predictor on host port 8001 and pass both service URLs explicitly:

```powershell
docker build -t ml-predict app/ml_service
docker run --rm --name ml-predict -p 127.0.0.1:8001:8000 ml-predict

$env:VLLM_BASE_URL = "http://127.0.0.1:8000/v1"
$env:ML_PREDICT_URL = "http://127.0.0.1:8001/predict"
python app/rag_agent.py --serve --host 127.0.0.1 --port 8080
```

For in-cluster or Container Apps deployments, set `VLLM_BASE_URL` and `ML_PREDICT_URL` in the agent's manifest/environment (for example `VLLM_BASE_URL=https://<aca-fqdn>/v1` and `ML_PREDICT_URL=http://ml-app.default.svc.cluster.local:8000/predict`, or the deployed predictor URL). Do not point `ML_PREDICT_URL` at the vLLM origin unless that origin really serves `/predict`. `monitoring/README.md` documents the matching `app: rag-agent` Service labels and port name for Prometheus scraping.

### Known CPU/container behaviour and remaining limitations

- `Failed to create oneDNN linear, fallback to torch linear` is an expected warning on CPUs without AVX-512/AMX; it only means vLLM uses the slower PyTorch linear kernel. Startup and decode remain CPU-bound under WSL2/Docker Desktop, and eager mode trades some steady-state throughput for reliable startup.
- If connections still drop, check `docker ps -a`, `docker logs qwen3-vllm-cpu`, and `docker inspect qwen3-vllm-cpu --format '{{.State.Status}} {{.State.ExitCode}} {{.State.OOMKilled}}'`. `OOMKilled=false` with `ExitCode=1` means the error is in the vLLM logs (KV-cache/memory sizing or a worker crash), not a Windows socket problem; raise `--memory` or lower `VLLM_CPU_KVCACHE_SPACE`/`--max-model-len`.
- Docker Desktop's WSL2 VM hides the host CPU topology, so vLLM `auto` binding and large compile memory budgets are unreliable; the pinned Dockerfile defaults above are the supported path.
- Local fallback options (Ollama on the laptop, or the deployed Azure Container Apps endpoint) are documented in [COST.md](COST.md).
