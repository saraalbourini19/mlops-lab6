#!/usr/bin/env python3
"""Benchmark a streaming OpenAI-compatible chat model server on CPU.

The script sends the same chat-completion request at concurrency levels 1 and
4 (configurable via ``--concurrency``), measures time-to-first-token (TTFT),
end-to-end request latency, end-to-end output tokens/sec, and decode-phase
output tokens/sec, then writes:

* ``<out>.json`` (or ``<out>/benchmark.json``) -- configuration, aggregate
  statistics, and every individual request sample.
* ``<out>.md`` (or ``<out>/benchmark.md``) -- a Markdown summary table.

Only the Python standard library is required, so the script can run from the
host or inside any container without installing extra packages.

Examples:
    python llm_server/benchmark.py
    python llm_server/benchmark.py --base-url http://localhost:8000 --out llm_server/results
    python llm_server/benchmark.py --out benchmark_results.json --requests 12 --max-tokens 64
"""

from __future__ import annotations

import argparse
import errno
import http.client
import json
import math
import socket
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_BASE_URL = "http://localhost:8000"
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_CONCURRENCY_LEVELS = (1, 4)
DEFAULT_REQUESTS_PER_LEVEL = 8
DEFAULT_MAX_TOKENS = 32
DEFAULT_PROMPT = "Explain in one sentence what MLOps is."
DEFAULT_TIMEOUT_S = 300.0

SERVER_SETUP_HINT = (
    "Verify the server is running and inspect its logs (`docker ps`, "
    "`docker logs <container>`). For the local CPU vLLM image run it with "
    "`--shm-size=1g --memory=8g -e VLLM_CPU_KVCACHE_SPACE=1 "
    "-e VLLM_CPU_OMP_THREADS_BIND=nobind -e OMP_NUM_THREADS=4` and keep "
    "`--enforce-eager` in the vLLM serve command; missing /dev/shm, "
    "auto thread binding, or torch.compile OOM makes EngineCore exit after "
    "initialization and closes client connections."
)
TIMEOUT_HINT = (
    "The first request can take minutes while weights load or the CPU backend "
    "compiles/warms up. Wait until `GET /v1/models` responds before benchmarking, "
    "add `--enforce-eager` to the server, or raise `--timeout`. If the timeout "
    "happened while connecting, confirm the port is published and the API "
    "server is listening inside the container."
)
CONNECTION_ABORT_WINERRORS = {10053, 10054, 10058}
CONNECTION_REFUSED_WINERRORS = {10061}


def _with_hint(message: str, hint: str) -> str:
    return f"{message} [hint: {hint}]"


def _error_status(value: BaseException) -> Optional[int]:
    """Best-effort numeric error code (Windows WinError, errno, or first arg)."""
    for attribute in ("winerror", "errno"):
        code = getattr(value, attribute, None)
        if isinstance(code, int):
            return code
    args = getattr(value, "args", ())
    if args and isinstance(args[0], int):
        return args[0]
    return None


def _is_connection_abort(value: BaseException) -> bool:
    if isinstance(
        value,
        (
            ConnectionAbortedError,
            ConnectionResetError,
            BrokenPipeError,
            http.client.RemoteDisconnected,
            http.client.IncompleteRead,
        ),
    ):
        return True
    return _error_status(value) in (
        CONNECTION_ABORT_WINERRORS
        | {errno.ECONNRESET, errno.ECONNABORTED, errno.EPIPE}
    )


def _is_connection_refused(value: BaseException) -> bool:
    if isinstance(value, ConnectionRefusedError):
        return True
    return _error_status(value) in (
        CONNECTION_REFUSED_WINERRORS | {errno.ECONNREFUSED}
    )


def _connection_abort_message(
    exc: BaseException,
    elapsed_s: float,
    streamed_chunks: int,
    saw_sse_data: bool,
) -> str:
    label = type(exc).__name__
    status = _error_status(exc)
    if getattr(exc, "winerror", None) is not None:
        label = f"{label}, WinError {status}"
    elif status is not None:
        label = f"{label}, errno {status}"
    detail = str(exc).strip() or "no further details"
    progress = f"{elapsed_s:.2f}s after request start"
    if saw_sse_data:
        progress += f" and {streamed_chunks} streamed text chunk(s)"
    return _with_hint(
        "connection aborted/closed by the server before a complete response "
        f"[{label}] ({progress}): {detail}",
        SERVER_SETUP_HINT,
    )


@dataclass
class RequestResult:
    """Measurements for one chat-completion request."""

    request_id: int
    ok: bool
    ttft_s: Optional[float] = None
    total_latency_s: Optional[float] = None
    prompt_tokens: Optional[int] = None
    output_tokens: int = 0
    tokens_per_second: Optional[float] = None
    decode_tokens_per_second: Optional[float] = None
    error: Optional[str] = None
    error_kind: Optional[str] = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "ok": self.ok,
            "ttft_s": _round_or_none(self.ttft_s),
            "total_latency_s": _round_or_none(self.total_latency_s),
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "tokens_per_second": _round_or_none(self.tokens_per_second),
            "decode_tokens_per_second": _round_or_none(
                self.decode_tokens_per_second
            ),
            "error": self.error,
            "error_kind": self.error_kind,
        }


def _round_or_none(value: Optional[float], digits: int = 6) -> Optional[float]:
    return None if value is None else round(value, digits)


def _as_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {raw!r}") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be greater than 0, got {value}")
    return value


def _non_negative_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {raw!r}") from exc
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be 0 or greater, got {value}")
    return value


def _positive_float(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a number, got {raw!r}") from exc
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"must be a finite number greater than 0, got {raw!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark TTFT, total latency, and output tokens/sec of an "
            "OpenAI-compatible /v1/chat/completions endpoint using streaming requests."
        )
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=(
            "Server base URL (default: %(default)s). The request is sent to "
            "<base-url>/v1/chat/completions."
        ),
    )
    parser.add_argument(
        "--out",
        default="benchmark_results",
        metavar="PATH",
        help=(
            "Output destination (default: %(default)s). A directory (or "
            "extensionless path) receives benchmark.json and benchmark.md; a "
            "path ending in .json or .md writes that file and its sibling."
        ),
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Model name sent in the request body (default: %(default)s).",
    )
    parser.add_argument(
        "--requests",
        type=_positive_int,
        default=DEFAULT_REQUESTS_PER_LEVEL,
        help="Number of measured requests per concurrency level (default: %(default)s).",
    )
    parser.add_argument(
        "--concurrency",
        nargs="+",
        type=_positive_int,
        default=list(DEFAULT_CONCURRENCY_LEVELS),
        metavar="N",
        help=(
            "Concurrency levels to run sequentially (default: 1 4). Each level "
            "uses a thread pool of N workers."
        ),
    )
    parser.add_argument(
        "--max-tokens",
        type=_positive_int,
        default=DEFAULT_MAX_TOKENS,
        help="Maximum output tokens per request (default: %(default)s).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: %(default)s).",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="User prompt sent by every request (default: %(default)s).",
    )
    parser.add_argument(
        "--timeout",
        type=_positive_float,
        default=DEFAULT_TIMEOUT_S,
        metavar="SECONDS",
        help="Per-request socket timeout in seconds (default: %(default)s).",
    )
    parser.add_argument(
        "--warmup",
        type=_non_negative_int,
        default=0,
        metavar="N",
        help=(
            "Unmeasured warm-up requests before each concurrency level "
            "(default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help=(
            "Allow Qwen3 thinking/reasoning output. By default thinking is "
            "disabled so generated tokens are the final answer."
        ),
    )
    return parser


def build_endpoint(base_url: str) -> str:
    """Normalize a base URL into the chat-completions endpoint URL."""
    base = base_url.strip().rstrip("/")
    if not base.lower().startswith(("http://", "https://")):
        raise ValueError("--base-url must start with http:// or https://")
    if base.endswith("/v1/chat/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def build_payload(args: argparse.Namespace) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": args.model,
        "messages": [{"role": "user", "content": args.prompt}],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if not args.enable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


def _usage_counts(usage: Any) -> tuple[Optional[int], Optional[int]]:
    if not isinstance(usage, dict):
        return None, None
    return _as_int(usage.get("prompt_tokens")), _as_int(usage.get("completion_tokens"))


def _error_message(payload: Any) -> Optional[str]:
    if not isinstance(payload, dict) or not payload.get("error"):
        return None
    error = payload["error"]
    if isinstance(error, dict):
        return str(error.get("message") or error)
    return str(error)


def _delta_text(delta: Any) -> str:
    """Return generated text in a streaming delta, including reasoning tokens."""
    if not isinstance(delta, dict):
        return ""
    parts = []
    for key in ("content", "reasoning_content", "reasoning"):
        value = delta.get(key)
        if isinstance(value, str) and value:
            parts.append(value)
    return "".join(parts)


def _message_text(choice: Any) -> str:
    """Return generated text in a non-streaming chat-completion choice."""
    if not isinstance(choice, dict):
        return ""
    message = choice.get("message")
    if isinstance(message, dict):
        text = _delta_text(message)
        if text:
            return text
    text = choice.get("text")
    return text if isinstance(text, str) else ""


def _http_error_message(exc: HTTPError) -> str:
    try:
        raw = exc.read().decode("utf-8", errors="replace").strip()
    except Exception:
        raw = ""
    message = None
    if raw:
        try:
            message = _error_message(json.loads(raw))
        except json.JSONDecodeError:
            message = None
    if not message:
        message = raw[:500] if raw else str(exc.reason or "request failed")
    return f"HTTP {exc.code}: {message}"


def measure_request(
    request_id: int,
    endpoint: str,
    payload: dict[str, Any],
    timeout_s: float,
) -> RequestResult:
    """Send one streaming chat request and measure its latency metrics.

    TTFT is the elapsed time from just before opening the HTTP connection until
    the first non-empty streamed text delta is received. Total latency runs
    until the SSE stream ends (``data: [DONE]`` or EOF). Output token count is
    taken from the server's usage block when available, with streamed text
    chunks used as a fallback.
    """
    body = json.dumps(payload).encode("utf-8")
    request = Request(
        endpoint,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )

    started = time.perf_counter()
    ttft_s: Optional[float] = None
    prompt_tokens: Optional[int] = None
    usage_output_tokens: Optional[int] = None
    streamed_text_chunks = 0
    non_sse_lines: list[str] = []
    saw_sse_data = False

    try:
        with urlopen(request, timeout=timeout_s) as response:
            while True:
                raw_line = response.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue

                if line.startswith("data:"):
                    saw_sse_data = True
                    data = line[len("data:"):].strip()
                    if not data:
                        continue
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError as exc:
                        raise RuntimeError(
                            f"invalid JSON in SSE stream: {data[:200]!r}"
                        ) from exc

                    error = _error_message(chunk)
                    if error:
                        raise RuntimeError(f"server error: {error}")
                    if not isinstance(chunk, dict):
                        continue

                    usage_prompt, usage_completion = _usage_counts(chunk.get("usage"))
                    if usage_prompt is not None:
                        prompt_tokens = usage_prompt
                    if usage_completion is not None:
                        usage_output_tokens = usage_completion

                    choices = chunk.get("choices")
                    if isinstance(choices, list):
                        for choice in choices:
                            if not isinstance(choice, dict):
                                continue
                            delta = choice.get("delta")
                            # Some OpenAI-compatible servers use `message` even
                            # when streaming; accept it as a fallback shape.
                            text = _delta_text(delta) or _delta_text(choice.get("message"))
                            if text:
                                if ttft_s is None:
                                    ttft_s = time.perf_counter() - started
                                streamed_text_chunks += 1
                else:
                    # Collect non-SSE lines so a server that ignores `stream`
                    # and returns one JSON document can still be handled.
                    non_sse_lines.append(line)

            total_latency_s = time.perf_counter() - started

        if not saw_sse_data:
            raw_body = "\n".join(non_sse_lines)
            if not raw_body:
                raise RuntimeError("server returned an empty response")
            try:
                response_payload = json.loads(raw_body)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"invalid JSON response: {raw_body[:200]!r}"
                ) from exc
            error = _error_message(response_payload)
            if error:
                raise RuntimeError(f"server error: {error}")
            if not isinstance(response_payload, dict):
                raise RuntimeError("unexpected JSON response shape")

            usage_prompt, usage_completion = _usage_counts(response_payload.get("usage"))
            if usage_prompt is not None:
                prompt_tokens = usage_prompt
            if usage_completion is not None:
                usage_output_tokens = usage_completion

            choices = response_payload.get("choices")
            if isinstance(choices, list):
                for choice in choices:
                    if _message_text(choice):
                        streamed_text_chunks += 1
            # A non-streaming response arrives as a whole, so its first-token
            # time and end-to-end latency are the same.
            ttft_s = total_latency_s

        if usage_output_tokens is not None and usage_output_tokens > 0:
            output_tokens = usage_output_tokens
        else:
            output_tokens = streamed_text_chunks

        tokens_per_second = (
            output_tokens / total_latency_s if total_latency_s > 0 else None
        )
        decode_time_s = (
            total_latency_s - ttft_s
            if ttft_s is not None and total_latency_s > ttft_s
            else None
        )
        decode_tokens_per_second = (
            output_tokens / decode_time_s
            if decode_time_s is not None and decode_time_s > 0
            else None
        )
        return RequestResult(
            request_id=request_id,
            ok=True,
            ttft_s=ttft_s,
            total_latency_s=total_latency_s,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            tokens_per_second=tokens_per_second,
            decode_tokens_per_second=decode_tokens_per_second,
        )
    except HTTPError as exc:
        return RequestResult(
            request_id=request_id,
            ok=False,
            error=_http_error_message(exc),
            error_kind="http",
        )
    except URLError as exc:
        reason = exc.reason
        elapsed_s = time.perf_counter() - started
        if isinstance(reason, (socket.timeout, TimeoutError)):
            return RequestResult(
                request_id=request_id,
                ok=False,
                error=_with_hint(
                    f"request timed out after {timeout_s:g}s while connecting "
                    f"({elapsed_s:.2f}s elapsed): {reason}",
                    TIMEOUT_HINT,
                ),
                error_kind="timeout",
            )
        if _is_connection_abort(reason):
            return RequestResult(
                request_id=request_id,
                ok=False,
                error=_connection_abort_message(
                    reason, elapsed_s, streamed_text_chunks, saw_sse_data
                ),
                error_kind="connection_aborted",
            )
        if _is_connection_refused(reason):
            return RequestResult(
                request_id=request_id,
                ok=False,
                error=_with_hint(
                    "connection refused: the server is not accepting connections "
                    f"yet ({reason})",
                    SERVER_SETUP_HINT,
                ),
                error_kind="connection_refused",
            )
        return RequestResult(
            request_id=request_id,
            ok=False,
            error=_with_hint(f"connection error: {reason}", SERVER_SETUP_HINT),
            error_kind="connection",
        )
    except (socket.timeout, TimeoutError) as exc:
        elapsed_s = time.perf_counter() - started
        progress = f"{elapsed_s:.2f}s elapsed"
        if saw_sse_data:
            progress += f", {streamed_text_chunks} streamed text chunk(s)"
        return RequestResult(
            request_id=request_id,
            ok=False,
            error=_with_hint(
                f"request timed out after {timeout_s:g}s ({progress}): {exc}",
                TIMEOUT_HINT,
            ),
            error_kind="timeout",
        )
    except (
        ConnectionAbortedError,
        ConnectionResetError,
        BrokenPipeError,
        http.client.RemoteDisconnected,
        http.client.IncompleteRead,
    ) as exc:
        return RequestResult(
            request_id=request_id,
            ok=False,
            error=_connection_abort_message(
                exc,
                time.perf_counter() - started,
                streamed_text_chunks,
                saw_sse_data,
            ),
            error_kind="connection_aborted",
        )
    except OSError as exc:
        elapsed_s = time.perf_counter() - started
        if _is_connection_abort(exc):
            return RequestResult(
                request_id=request_id,
                ok=False,
                error=_connection_abort_message(
                    exc, elapsed_s, streamed_text_chunks, saw_sse_data
                ),
                error_kind="connection_aborted",
            )
        if _is_connection_refused(exc):
            return RequestResult(
                request_id=request_id,
                ok=False,
                error=_with_hint(
                    f"connection refused: the server is not accepting connections "
                    f"yet ({exc})",
                    SERVER_SETUP_HINT,
                ),
                error_kind="connection_refused",
            )
        return RequestResult(
            request_id=request_id,
            ok=False,
            error=_with_hint(
                f"{type(exc).__name__}: {exc}", SERVER_SETUP_HINT
            ),
            error_kind="connection",
        )
    except Exception as exc:
        return RequestResult(
            request_id=request_id,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
            error_kind="other",
        )


def _percentile(sorted_values: Sequence[float], fraction: float) -> float:
    """Linear-interpolated percentile for a non-empty sorted sequence."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (len(sorted_values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def _stats(values: Sequence[Optional[float]]) -> dict[str, Optional[float]]:
    present = sorted(value for value in values if value is not None)
    if not present:
        return {"mean": None, "median": None, "p95": None, "min": None, "max": None}
    return {
        "mean": round(statistics.fmean(present), 6),
        "median": round(_percentile(present, 0.5), 6),
        "p95": round(_percentile(present, 0.95), 6),
        "min": round(present[0], 6),
        "max": round(present[-1], 6),
    }


def summarize_level(
    concurrency: int,
    request_count: int,
    samples: Sequence[RequestResult],
    wall_time_s: float,
) -> dict[str, Any]:
    """Aggregate per-request samples into one concurrency-level summary."""
    successes = [sample for sample in samples if sample.ok]
    prompt_token_counts = [
        sample.prompt_tokens
        for sample in successes
        if sample.prompt_tokens is not None
    ]
    total_output_tokens = sum(sample.output_tokens for sample in successes)

    return {
        "concurrency": concurrency,
        "requests": request_count,
        "succeeded": len(successes),
        "failed": request_count - len(successes),
        "success_rate_pct": (
            round(100.0 * len(successes) / request_count, 2) if request_count else 0.0
        ),
        "wall_time_s": round(wall_time_s, 6),
        "ttft_s": _stats([sample.ttft_s for sample in successes]),
        "total_latency_s": _stats([sample.total_latency_s for sample in successes]),
        "tokens_per_second": _stats(
            [sample.tokens_per_second for sample in successes]
        ),
        "decode_tokens_per_second": _stats(
            [sample.decode_tokens_per_second for sample in successes]
        ),
        "aggregate": {
            "prompt_tokens": (
                sum(prompt_token_counts) if prompt_token_counts else None
            ),
            "output_tokens": total_output_tokens,
            "output_tokens_per_second": (
                round(total_output_tokens / wall_time_s, 6)
                if wall_time_s > 0
                else None
            ),
            "requests_per_second": (
                round(len(successes) / wall_time_s, 6) if wall_time_s > 0 else None
            ),
        },
        "samples": [sample.as_dict() for sample in samples],
    }


def run_level(
    endpoint: str,
    payload: dict[str, Any],
    concurrency: int,
    request_count: int,
    timeout_s: float,
    warmup: int = 0,
) -> dict[str, Any]:
    """Run all measured requests for one concurrency level."""
    for warmup_index in range(warmup):
        warmup_result = measure_request(
            request_id=-(warmup_index + 1),
            endpoint=endpoint,
            payload=payload,
            timeout_s=timeout_s,
        )
        if not warmup_result.ok:
            print(
                f"  warning: warm-up request failed at concurrency {concurrency}: "
                f"{warmup_result.error}",
                file=sys.stderr,
            )

    samples_by_id: dict[int, RequestResult] = {}
    started = time.perf_counter()
    with ThreadPoolExecutor(
        max_workers=concurrency, thread_name_prefix=f"bench-c{concurrency}"
    ) as executor:
        futures = {
            executor.submit(
                measure_request, request_id, endpoint, payload, timeout_s
            ): request_id
            for request_id in range(request_count)
        }
        for future in as_completed(futures):
            request_id = futures[future]
            try:
                samples_by_id[request_id] = future.result()
            except Exception as exc:  # defensive: keep other samples intact
                samples_by_id[request_id] = RequestResult(
                    request_id=request_id,
                    ok=False,
                    error=f"{type(exc).__name__}: {exc}",
                    error_kind="other",
                )
    wall_time_s = time.perf_counter() - started

    samples = [samples_by_id[request_id] for request_id in range(request_count)]
    return summarize_level(concurrency, request_count, samples, wall_time_s)


def _utc_timestamp() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def resolve_output_paths(out: str) -> tuple[Path, Path]:
    """Resolve --out into (json_path, markdown_path).

    * ``results.json`` -> ``results.json`` and ``results.md``
    * ``results.md``   -> ``results.json`` and ``results.md``
    * ``results``      -> ``results/benchmark.json`` and ``results/benchmark.md``
    """
    path = Path(out).expanduser()
    suffix = path.suffix.lower()
    if suffix == ".json":
        return path, path.with_suffix(".md")
    if suffix in {".md", ".markdown"}:
        return path.with_suffix(".json"), path
    return path / "benchmark.json", path / "benchmark.md"


def _fmt_seconds(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _fmt_rate(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _md_escape(text: Any) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def render_markdown(report: dict[str, Any]) -> str:
    """Render the benchmark report as a Markdown summary table."""
    config = report["config"]
    results = report["results"]

    lines = [
        "# vLLM CPU Benchmark Summary",
        "",
        f"- **Endpoint:** `{config['endpoint']}`",
        f"- **Model:** `{config['model']}`",
        f"- **Requests per concurrency level:** {config['requests_per_level']}",
        "- **Concurrency levels:** "
        + ", ".join(str(level) for level in config["concurrency_levels"]),
        f"- **Max output tokens:** {config['max_tokens']}",
    ]
    if config.get("warmup_requests_per_level"):
        lines.append(
            f"- **Warm-up requests per level:** {config['warmup_requests_per_level']}"
        )
    lines.extend(
        [
            f"- **Timestamp (UTC):** {config['timestamp_utc']}",
            "",
            "| Concurrency | Requests | Succeeded | Mean TTFT (s) | P95 TTFT (s) | "
            "Mean Latency (s) | P95 Latency (s) | Mean Tokens/s | Aggregate Tokens/s |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for result in results:
        lines.append(
            "| {concurrency} | {requests} | {succeeded} | {ttft_mean} | {ttft_p95} | "
            "{latency_mean} | {latency_p95} | {tps_mean} | {aggregate_tps} |".format(
                concurrency=result["concurrency"],
                requests=result["requests"],
                succeeded=result["succeeded"],
                ttft_mean=_fmt_seconds(result["ttft_s"]["mean"]),
                ttft_p95=_fmt_seconds(result["ttft_s"]["p95"]),
                latency_mean=_fmt_seconds(result["total_latency_s"]["mean"]),
                latency_p95=_fmt_seconds(result["total_latency_s"]["p95"]),
                tps_mean=_fmt_rate(result["tokens_per_second"]["mean"]),
                aggregate_tps=_fmt_rate(
                    result["aggregate"]["output_tokens_per_second"]
                ),
            )
        )

    failures = [
        (result["concurrency"], sample)
        for result in results
        for sample in result["samples"]
        if not sample["ok"]
    ]
    if failures:
        lines.extend(["", "## Failures", ""])
        for concurrency, sample in failures[:10]:
            kind = sample.get("error_kind")
            kind_prefix = f"[{kind}] " if kind else ""
            lines.append(
                f"- Concurrency {concurrency}, request {sample['request_id']}: "
                f"{kind_prefix}{_md_escape(sample['error'])}"
            )
        if len(failures) > 10:
            lines.append(
                f"- ... and {len(failures) - 10} more failure(s); see the JSON report."
            )

        error_kinds = [
            sample.get("error_kind")
            for _, sample in failures
            if sample.get("error_kind")
        ]
        if any(
            kind in {"timeout", "connection", "connection_aborted", "connection_refused"}
            for kind in error_kinds
        ):
            lines.extend(
                [
                    "",
                    "## Connection / Timeout Diagnostics",
                    "",
                    "- **Timeouts / aborts:** "
                    + _md_escape(TIMEOUT_HINT),
                    "- **Server setup:** " + _md_escape(SERVER_SETUP_HINT),
                ]
            )

    lines.extend(
        [
            "",
            "_Mean Tokens/s = output tokens / end-to-end latency per successful "
            "request. JSON `decode_tokens_per_second` uses output tokens / "
            "(total latency - TTFT), excluding prefill. Aggregate Tokens/s = total "
            "output tokens / wall-clock time for the concurrency level._",
            "",
        ]
    )
    return "\n".join(lines)


def write_outputs(report: dict[str, Any], json_path: Path, markdown_path: Path) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        endpoint = build_endpoint(args.base_url)
    except ValueError as exc:
        parser.error(str(exc))

    # Preserve the user's order while avoiding duplicate levels.
    levels = list(dict.fromkeys(args.concurrency))
    payload = build_payload(args)
    json_path, markdown_path = resolve_output_paths(args.out)

    print(f"Benchmarking {endpoint} (model={args.model})", flush=True)
    results = []
    for level in levels:
        print(
            f"Running concurrency={level}: {args.requests} request(s) per level...",
            flush=True,
        )
        result = run_level(
            endpoint=endpoint,
            payload=payload,
            concurrency=level,
            request_count=args.requests,
            timeout_s=args.timeout,
            warmup=args.warmup,
        )
        results.append(result)
        print(
            f"  done in {result['wall_time_s']:.3f}s: "
            f"{result['succeeded']}/{result['requests']} succeeded, "
            f"mean TTFT {_fmt_seconds(result['ttft_s']['mean'])}s, "
            f"mean latency {_fmt_seconds(result['total_latency_s']['mean'])}s",
            flush=True,
        )
        failed_samples = [
            sample for sample in result["samples"] if not sample["ok"]
        ]
        if failed_samples:
            print(
                f"  warning: {len(failed_samples)} request(s) failed at "
                f"concurrency={level}; first error(s):",
                file=sys.stderr,
                flush=True,
            )
            for sample in failed_samples[:3]:
                kind = sample.get("error_kind") or "error"
                print(
                    f"    request {sample['request_id']} [{kind}]: {sample['error']}",
                    file=sys.stderr,
                    flush=True,
                )
            if len(failed_samples) > 3:
                print(
                    f"    ... and {len(failed_samples) - 3} more failure(s); "
                    "see the Markdown/JSON report.",
                    file=sys.stderr,
                    flush=True,
                )

    report: dict[str, Any] = {
        "config": {
            "base_url": args.base_url,
            "endpoint": endpoint,
            "model": args.model,
            "requests_per_level": args.requests,
            "concurrency_levels": levels,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "prompt": args.prompt,
            "stream": True,
            "enable_thinking": bool(args.enable_thinking),
            "warmup_requests_per_level": args.warmup,
            "request_timeout_s": args.timeout,
            "timestamp_utc": _utc_timestamp(),
        },
        "results": results,
    }

    write_outputs(report, json_path, markdown_path)
    markdown = render_markdown(report)
    print()
    print(markdown)
    print(f"JSON report:      {json_path}")
    print(f"Markdown summary: {markdown_path}")

    failed = sum(result["failed"] for result in results)
    if failed:
        total = sum(result["requests"] for result in results)
        print(
            f"WARNING: {failed} of {total} measured request(s) failed.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
