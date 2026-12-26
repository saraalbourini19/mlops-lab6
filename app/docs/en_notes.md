# MLOps Lab Notes (English)

## What is MLOps?

MLOps combines machine learning, software engineering, and operations so that models can be trained, tested, deployed, monitored, and improved reliably in production. It emphasizes automation, reproducibility, versioning, and continuous delivery.

## Data Drift and Model Monitoring

Data drift is a change in the distribution of production input data compared with the training or reference data. Teams detect drift by comparing statistical summaries or running drift tests such as Evidently, then investigate alerts before model quality degrades.

## Serving a Small LLM on CPU

vLLM exposes an OpenAI-compatible HTTP API on port 8000. In this lab, the Qwen/Qwen3-0.6B model runs on CPU only with bfloat16 weights. Concurrent requests share the KV cache, whose size is controlled by VLLM_CPU_KVCACHE_SPACE. Tool calling is enabled with vLLM's Hermes tool-call parser.

## RAG, TF-IDF Retrieval, and Tools

Retrieval-augmented generation (RAG) retrieves relevant notes with TF-IDF or keyword search before prompting the model. The agent answers from the retrieved context and can call one tool, `predict_ml(payload)`, which sends a JSON payload to the ML prediction service at `/predict` and returns the prediction.

## Tracing and Observability

MLflow tracing records each RAG request as spans. The `retrieval`, `llm_call`, and `tool_predict` spans capture latency and token usage so slow or expensive steps can be diagnosed. Prometheus and Grafana metrics complement traces for monitoring service health.
