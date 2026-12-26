# Monitoring setup (Prometheus + Grafana + SLO alert)

These manifests assume the `kube-prometheus-stack` Helm chart installed with
release name `prometheus` in the `monitoring` namespace, which is why the
`PrometheusRule` and `ServiceMonitor` carry the label `release: prometheus`.

## Install

```powershell
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo update
kubectl create namespace monitoring
helm install prometheus prometheus-community/kube-prometheus-stack `
  --namespace monitoring `
  --set grafana.adminPassword=admin
```

## Wire up ml-app and rag-agent metrics and the SLO alerts

`monitoring/servicemonitor.yaml` contains two `ServiceMonitor` resources:
`ml-app` (selects `app: ml-app`) and `rag-agent` (selects `app: rag-agent`).
Both use `jobLabel: app` and scrape port name `http` at `/metrics`.

```powershell
kubectl apply -f monitoring/servicemonitor.yaml
kubectl apply -f monitoring/rag-agent-service.yaml
kubectl apply -f slo-alert.yaml
```

Verify Prometheus is scraping both targets (`job="ml-app"` and `job="rag-agent"`):

```powershell
kubectl get servicemonitor ml-app rag-agent -n default
kubectl port-forward -n monitoring svc/prometheus-kube-prometheus-prometheus 9090:9090
# Open http://127.0.0.1:9090/targets and look for job="ml-app" and job="rag-agent" (UP)
# Check the SLO rules loaded: http://127.0.0.1:9090/rules
```

### RAG agent target (`job="rag-agent"`)

The Grafana `Prompt Tokens`, `Completion Tokens`, `Tokens/sec`, `LLM Latency
p50/p95`, and `Guardrail Blocks` panels query `job="rag-agent"`. The RAG agent
(`app/rag_agent.py --serve`) exposes `/metrics` on port 8080 by default.
`monitoring/rag-agent-service.yaml` provides the matching `rag-agent` Service
(label `app: rag-agent`, port name `http`) in the `default` namespace, but the
ServiceMonitor can only scrape it when agent pods with matching labels are
running. The RAG agent Deployment/Pod template must carry label
`app: rag-agent` and name its container port `http` (containerPort 8080).

Set the agent's `VLLM_BASE_URL` and `ML_PREDICT_URL` explicitly in that
Deployment (for example `VLLM_BASE_URL=https://<aca-fqdn>/v1` and
`ML_PREDICT_URL=http://ml-app.default.svc.cluster.local:8000/predict`; see the
main `README.md` for the local Docker wiring). No RAG-agent Deployment manifest
is included in this repository yet, so the Service has no endpoints and the
`rag-agent` target stays DOWN until that workload is deployed with these labels
and port name.

`slo-alert.yaml` also defines `rag-agent` recording/alert rules using the same
`job="rag-agent"` selector: p95 LLM latency (`> 30s` for 5m) and total token
burn rate (`> 100 tokens/sec` for 10m).

## Grafana dashboard

```powershell
kubectl port-forward -n monitoring svc/prometheus-grafana 3000:80
# Open http://127.0.0.1:3000 (admin / admin)
# Dashboards -> Import -> upload grafana-dashboard.json -> select Prometheus datasource
```

## Check the alert fired

```powershell
# Generate 5xx responses? ml-app only returns 5xx on internal errors, so the
# latency alert is easiest to trigger with the k6 load test:
k6 run loadtest/k6-load-test.js
# Then inspect firing alerts:
kubectl port-forward -n monitoring svc/prometheus-kube-prometheus-alertmanager 9093:9093
# Open http://127.0.0.1:9093
```

## Notes

- The `ml-app` dashboard panels and `ml-app` SLO rules query `job="ml-app"`; the
  `rag_job` dashboard variable and RAG-agent SLO rules query `job="rag-agent"`.
  Both ServiceMonitors set `jobLabel: app` so each Service's `app` label becomes
  the Prometheus `job` label.
- Both ServiceMonitors use port name `http`; `ml-app` matches
  `deploy/service.yaml`, and the RAG agent Service must expose port name `http`
  on `/metrics` (see the RAG agent target section above).
