from fastapi import FastAPI, Request, Response
from fastapi.responses import PlainTextResponse
import os
import random
import time

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

# Number of arithmetic iterations per /predict call. This gives each prediction
# a small, predictable CPU cost so load testing exercises the HPA (70% of a
# 100m CPU request). Override with PREDICT_WORK_ITERATIONS if needed.
PREDICT_WORK_ITERATIONS = int(os.environ.get("PREDICT_WORK_ITERATIONS", "40000"))


def _cpu_work(iterations: int) -> None:
    acc = 0.0
    for i in range(iterations):
        acc = (acc * 1.000001 + (i % 97)) % 1000003.0


HTTP_REQUESTS_TOTAL = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "path", "status"],
)
HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)
ML_PREDICTIONS_TOTAL = Counter(
    "ml_predictions_total",
    "Total ML predictions by predicted class",
    ["prediction"],
)

app = FastAPI(
    title="MLOps Lab ML prediction service",
    version="1.0.0",
    description="Small CPU-bound prediction service used by the Lab 5 load test and Lab 6 RAG agent tool.",
)


@app.middleware("http")
async def record_http_metrics(request: Request, call_next):
    """Preserve the HTTP metrics and error response behavior of the old server."""
    start = time.perf_counter()
    path = request.url.path
    method = request.method
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    except Exception:
        return PlainTextResponse("internal error", status_code=status_code)
    finally:
        duration = time.perf_counter() - start
        HTTP_REQUESTS_TOTAL.labels(
            method=method, path=path, status=str(status_code)
        ).inc()
        HTTP_REQUEST_DURATION_SECONDS.labels(method=method, path=path).observe(
            duration
        )


@app.get("/health")
def health() -> PlainTextResponse:
    return PlainTextResponse("ok")


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.api_route("/predict", methods=["GET", "POST"])
def predict() -> dict[str, str]:
    _cpu_work(PREDICT_WORK_ITERATIONS)
    prediction = random.choice(["positive", "negative"])
    ML_PREDICTIONS_TOTAL.labels(prediction=prediction).inc()
    return {"prediction": prediction}


@app.api_route("/", methods=["GET", "POST"])
def root() -> PlainTextResponse:
    return PlainTextResponse("ml-app running")


@app.api_route("/{path:path}", methods=["GET", "POST"])
def fallback(path: str) -> PlainTextResponse:
    return PlainTextResponse("ml-app running")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8000")),
    )
