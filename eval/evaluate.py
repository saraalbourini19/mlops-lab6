#!/usr/bin/env python3
"""Evaluate the MLOps RAG agent against ``eval/golden_set.jsonl``.

For every golden item, the evaluator runs the agent, computes a strict
normalized ``exact_match`` (reference-answer match for RAG items, tool-call
payload match for ``/predict`` items), asks an LLM judge for a 0-1 score, and
writes ``eval/report.json`` plus a readable ``eval/report.md``.

Modes
-----
live (default)
    Calls ``app.rag_agent.ask`` against ``VLLM_BASE_URL`` / ``ML_PREDICT_URL``
    and uses an OpenAI-compatible judge configured with ``JUDGE_BASE_URL``,
    ``JUDGE_MODEL`` and ``JUDGE_API_KEY`` (defaulting to the vLLM settings).

mock
    Starts in-process OpenAI-compatible and ``/predict`` HTTP stubs and runs the
    real ``app.rag_agent.ask`` loop, retrieval, HTTP tool call, judge client,
    and report generation against them. This is the deterministic offline smoke
    gate used by CI; no external services are required.

Usage
-----
    python eval/evaluate.py
    python eval/evaluate.py --mode mock
    python eval/evaluate.py --golden eval/golden_set.jsonl --report-json eval/report.json

Environment variables
---------------------
    EVAL_MODE, EVAL_GOLDEN_SET, EVAL_REPORT_JSON, EVAL_REPORT_MD
    JUDGE_BASE_URL, JUDGE_MODEL, JUDGE_API_KEY, JUDGE_TEMPERATURE,
    JUDGE_MAX_TOKENS, JUDGE_TIMEOUT_SECONDS, JUDGE_ENABLE_THINKING,
    JUDGE_EXTRA_BODY (JSON object sent as OpenAI ``extra_body``)
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence
from urllib.parse import urlsplit

EVAL_DIR = Path(__file__).resolve().parent
ROOT = EVAL_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_GOLDEN_SET = EVAL_DIR / "golden_set.jsonl"
DEFAULT_REPORT_JSON = EVAL_DIR / "report.json"
DEFAULT_REPORT_MD = EVAL_DIR / "report.md"
DEFAULT_JUDGE_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_JUDGE_BASE_URL = "http://localhost:8000/v1"
VALID_CATEGORIES = frozenset({"rag", "predict"})
JUDGE_SYSTEM_MARKER = "strict evaluator"

_ARABIC_NORMALIZATION = str.maketrans(
    {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه"}
)
_NON_WORD_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Golden set
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GoldenItem:
    """One golden evaluation example."""

    id: str
    language: str
    category: str
    question: str
    expected_answer: str
    expected_tool: dict[str, Any] | None = None
    accepted_answers: tuple[str, ...] = ()

    def reference_answers(self) -> tuple[str, ...]:
        return (self.expected_answer, *self.accepted_answers)


def _require_string(data: Mapping[str, Any], key: str, location: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location}: '{key}' must be a non-empty string")
    return value.strip()


def load_golden_set(path: Path | str = DEFAULT_GOLDEN_SET) -> list[GoldenItem]:
    """Load and validate a JSONL golden set."""
    golden_path = Path(path)
    if not golden_path.is_file():
        raise FileNotFoundError(f"Golden set not found: {golden_path}")

    items: list[GoldenItem] = []
    seen_ids: set[str] = set()
    for line_number, raw_line in enumerate(
        golden_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        location = f"{golden_path}:{line_number}"
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{location}: invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"{location}: each JSONL line must be an object")

        item_id = _require_string(data, "id", location)
        if item_id in seen_ids:
            raise ValueError(f"{location}: duplicate id {item_id!r}")
        seen_ids.add(item_id)

        language = _require_string(data, "language", location).lower()
        category = _require_string(data, "category", location).lower()
        if category not in VALID_CATEGORIES:
            raise ValueError(
                f"{location}: category must be one of {sorted(VALID_CATEGORIES)}, got {category!r}"
            )
        question = _require_string(data, "question", location)
        expected_answer = _require_string(data, "expected_answer", location)

        expected_tool = data.get("expected_tool")
        if category == "predict":
            if not isinstance(expected_tool, dict):
                raise ValueError(f"{location}: predict items require an expected_tool object")
            tool_name = expected_tool.get("name")
            if not isinstance(tool_name, str) or not tool_name.strip():
                raise ValueError(f"{location}: expected_tool.name must be a non-empty string")
            if "payload" not in expected_tool:
                raise ValueError(f"{location}: expected_tool.payload is required")
            expected_tool = {
                "name": tool_name.strip(),
                "payload": expected_tool["payload"],
            }
        elif expected_tool is not None:
            raise ValueError(f"{location}: rag items must set expected_tool to null")

        accepted_raw = data.get("accepted_answers") or []
        if not isinstance(accepted_raw, list) or not all(
            isinstance(value, str) and value.strip() for value in accepted_raw
        ):
            raise ValueError(f"{location}: accepted_answers must be a list of non-empty strings")

        items.append(
            GoldenItem(
                id=item_id,
                language=language,
                category=category,
                question=question,
                expected_answer=expected_answer,
                expected_tool=expected_tool,
                accepted_answers=tuple(value.strip() for value in accepted_raw),
            )
        )

    if not items:
        raise ValueError(f"Golden set is empty: {golden_path}")
    return items


# ---------------------------------------------------------------------------
# Exact-match helpers
# ---------------------------------------------------------------------------


def normalize_text(text: str) -> str:
    """Normalize text for strict comparison across English and Arabic.

    Applies NFKC + case folding, removes combining marks (Arabic diacritics
    and Latin accents), normalizes Arabic letter variants, removes punctuation,
    and collapses whitespace. Underscores are kept because they appear in
    environment variable and tool names such as ``VLLM_CPU_KVCACHE_SPACE``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    value = unicodedata.normalize("NFKC", text).casefold()
    value = "".join(char for char in value if unicodedata.category(char) != "Mn")
    value = value.translate(_ARABIC_NORMALIZATION)
    value = _NON_WORD_RE.sub(" ", value)
    return _WHITESPACE_RE.sub(" ", value).strip()


def canonical_json(value: Any) -> str:
    """Serialize JSON deterministically for payload comparison."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def tool_call_payload(call: Mapping[str, Any]) -> Any:
    """Extract the payload from a recorded ``predict_ml`` tool call."""
    arguments = call.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None
    if isinstance(arguments, Mapping):
        if "payload" in arguments:
            return arguments["payload"]
        return dict(arguments)
    return None


def tool_call_succeeded(call: Mapping[str, Any]) -> bool:
    """Return True when a recorded tool call completed without an error."""
    if call.get("error"):
        return False
    result = call.get("result")
    if result is None:
        return False
    if isinstance(result, Mapping) and "error" in result and "prediction" not in result:
        return False
    return True


def tool_call_matches(
    expected_tool: Mapping[str, Any] | None,
    tool_calls: Sequence[Mapping[str, Any]] | None,
) -> bool:
    """Check for a successful tool call with the expected name and payload."""
    if not isinstance(expected_tool, Mapping):
        return False
    expected_name = expected_tool.get("name")
    expected_payload = expected_tool.get("payload")
    expected_canonical = canonical_json(expected_payload)
    for call in tool_calls or []:
        if not isinstance(call, Mapping):
            continue
        if call.get("name") != expected_name:
            continue
        if not tool_call_succeeded(call):
            continue
        if canonical_json(tool_call_payload(call)) == expected_canonical:
            return True
    return False


def exact_match_for_item(
    item: GoldenItem,
    answer: str,
    tool_calls: Sequence[Mapping[str, Any]] | None,
) -> bool:
    """Exact-match rule: answer match for RAG, tool payload match for /predict."""
    if item.category == "predict" or item.expected_tool is not None:
        return tool_call_matches(item.expected_tool, tool_calls)
    normalized_answer = normalize_text(answer or "")
    if not normalized_answer:
        return False
    return any(
        normalized_answer == normalize_text(reference)
        for reference in item.reference_answers()
    )


# ---------------------------------------------------------------------------
# LLM-as-judge
# ---------------------------------------------------------------------------


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if math.isfinite(value) else default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def normalize_openai_base_url(raw: str | None, default: str) -> str:
    """Add ``/v1`` when only an origin was supplied (mirrors rag_agent)."""
    value = (raw or "").strip().rstrip("/")
    if not value:
        value = default.strip().rstrip("/")
    if urlsplit(value).path in {"", "/"}:
        value = f"{value}/v1"
    return value


@dataclass(frozen=True)
class JudgeConfig:
    base_url: str
    api_key: str
    model: str
    temperature: float
    max_tokens: int
    timeout_seconds: float
    extra_body: dict[str, Any] | None


def load_judge_config() -> JudgeConfig:
    """Resolve judge settings from ``JUDGE_*`` with vLLM fallbacks."""
    from app.rag_agent import get_vllm_base_url

    default_base = get_vllm_base_url()
    judge_base_raw = os.getenv("JUDGE_BASE_URL")
    base_url = (
        normalize_openai_base_url(judge_base_raw, default_base)
        if judge_base_raw and judge_base_raw.strip()
        else default_base
    )
    api_key = (
        os.getenv("JUDGE_API_KEY")
        or os.getenv("VLLM_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or "EMPTY"
    )
    model = (
        os.getenv("JUDGE_MODEL")
        or os.getenv("VLLM_MODEL")
        or DEFAULT_JUDGE_MODEL
    ).strip() or DEFAULT_JUDGE_MODEL
    temperature = _env_float("JUDGE_TEMPERATURE", 0.0)
    max_tokens = _env_int("JUDGE_MAX_TOKENS", 512)
    timeout_seconds = _env_float("JUDGE_TIMEOUT_SECONDS", 120.0)
    if timeout_seconds <= 0:
        timeout_seconds = 120.0

    extra_body: dict[str, Any] | None
    raw_extra = os.getenv("JUDGE_EXTRA_BODY")
    if raw_extra is not None and raw_extra.strip():
        try:
            parsed_extra = json.loads(raw_extra)
        except json.JSONDecodeError as exc:
            raise ValueError(f"JUDGE_EXTRA_BODY is not valid JSON: {exc}") from exc
        if not isinstance(parsed_extra, dict):
            raise ValueError("JUDGE_EXTRA_BODY must be a JSON object")
        extra_body = parsed_extra
    elif "api.openai.com" in base_url.casefold():
        extra_body = None
    else:
        # vLLM/Qwen3: disable thinking tokens by default for deterministic JSON.
        extra_body = {
            "chat_template_kwargs": {
                "enable_thinking": _env_bool("JUDGE_ENABLE_THINKING", False)
            }
        }

    return JudgeConfig(
        base_url=base_url,
        api_key=api_key,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
        extra_body=extra_body,
    )


JUDGE_SYSTEM_PROMPT = f"""You are a {JUDGE_SYSTEM_MARKER} for a RAG assistant in an MLOps lab.
Score the assistant's response from 0.0 to 1.0 against the reference answer and expected tool call.

Criteria:
- Correctness: factual claims agree with the reference answer and must not contradict it.
- Completeness: the answer addresses every part of the question.
- Tool use: when an expected tool call is present, the agent must have called that tool with the exact JSON payload and reported the actual returned result instead of inventing one.
- Grounding: do not reward invented facts, fabricated sources, or unsupported claims.
- For RAG items, an answer that exactly matches the reference gets 1.0; semantically equivalent concise answers can still earn high scores.
- Return ONLY a JSON object with keys "score" (number from 0.0 to 1.0) and "reason" (short string)."""


def build_judge_prompt(
    item: GoldenItem,
    answer: str,
    tool_calls: Sequence[Mapping[str, Any]] | None,
    agent_error: str | None = None,
) -> str:
    """Build the judge's user message with clear section markers."""
    expected_tool_json = (
        json.dumps(item.expected_tool, ensure_ascii=False, sort_keys=True)
        if item.expected_tool is not None
        else "null"
    )
    actual_tool_json = json.dumps(
        list(tool_calls or []), ensure_ascii=False, indent=2, default=str
    )
    return (
        f"Question ID: {item.id}\n"
        f"Language: {item.language}\n"
        f"Category: {item.category}\n"
        f"Question: {item.question}\n\n"
        f"Reference answer: {item.expected_answer}\n\n"
        f"Expected tool call (JSON, null when none required): {expected_tool_json}\n\n"
        f"Agent error: {agent_error or 'none'}\n\n"
        f"Agent answer:\n{answer or '(empty)'}\n\n"
        f"Actual tool calls (JSON):\n{actual_tool_json}\n\n"
        'Return ONLY a JSON object like {"score": 0.0, "reason": "..."} now.'
    )


def parse_judge_response(text: str) -> tuple[float, str]:
    """Parse ``{"score": 0-1, "reason": "..."}`` from judge output.

    Tolerates markdown fences and surrounding prose by scanning for the first
    JSON object containing a score field. Raises ``ValueError`` if no valid
    score in [0, 1] can be extracted.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("judge returned an empty response")
    cleaned = text.strip()
    score_value: Any = None
    reason = ""

    decoder = json.JSONDecoder()
    for index, char in enumerate(cleaned):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(cleaned[index:])
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, dict):
            continue
        for key in ("score", "judge_score", "rating"):
            if key in parsed:
                score_value = parsed[key]
                reason = str(
                    parsed.get("reason")
                    or parsed.get("explanation")
                    or parsed.get("rationale")
                    or ""
                )
                break
        if score_value is not None:
            break

    if score_value is None:
        match = re.search(r"\bscore\b\s*[:=]\s*([0-9]*\.?[0-9]+)", cleaned, flags=re.I)
        if match:
            score_value = match.group(1)
        elif re.fullmatch(r"[0-9]*\.?[0-9]+", cleaned):
            score_value = cleaned

    if score_value is None:
        raise ValueError(f"could not parse a judge score from: {cleaned[:200]!r}")
    if isinstance(score_value, bool):
        raise ValueError("judge score must be a number, not a boolean")
    try:
        score = float(score_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"judge score is not numeric: {score_value!r}") from exc
    if not math.isfinite(score):
        raise ValueError(f"judge score is not finite: {score_value!r}")
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"judge score must be between 0 and 1, got {score}")
    return round(score, 4), reason.strip()


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def create_judge_client(config: JudgeConfig) -> Any:
    from openai import OpenAI

    return OpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
        timeout=config.timeout_seconds,
    )


def call_llm_judge(
    client: Any,
    config: JudgeConfig,
    item: GoldenItem,
    answer: str,
    tool_calls: Sequence[Mapping[str, Any]] | None,
    agent_error: str | None = None,
) -> tuple[float, str]:
    """Call the OpenAI-compatible judge and parse its 0-1 score."""
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_judge_prompt(item, answer, tool_calls, agent_error),
        },
    ]
    request: dict[str, Any] = {
        "model": config.model,
        "messages": messages,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
    }
    if config.extra_body:
        request["extra_body"] = config.extra_body
    response = client.chat.completions.create(**request)
    choices = _get_field(response, "choices") or []
    if not choices:
        raise RuntimeError("judge returned no choices")
    message = _get_field(choices[0], "message")
    content = _get_field(message, "content")
    if isinstance(content, list):
        chunks: list[str] = []
        for part in content:
            text = _get_field(part, "text")
            if text:
                chunks.append(str(text))
        content = "\n".join(chunks)
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("judge returned no text content")
    return parse_judge_response(content)


# ---------------------------------------------------------------------------
# Evaluation loop and reports
# ---------------------------------------------------------------------------


def coerce_agent_result(raw: Any) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize an AgentResult-like object or mapping into answer/tools/sources."""
    if hasattr(raw, "answer") and hasattr(raw, "tool_calls"):
        answer = str(getattr(raw, "answer") or "")
        tool_calls = list(getattr(raw, "tool_calls") or [])
        raw_sources = list(getattr(raw, "sources", None) or [])
        sources = [
            source.as_dict() if hasattr(source, "as_dict") else dict(source)
            if isinstance(source, Mapping)
            else source
            for source in raw_sources
        ]
        return answer, tool_calls, sources
    if isinstance(raw, Mapping):
        answer = str(raw.get("answer") or "")
        tool_calls = list(raw.get("tool_calls") or [])
        sources = list(raw.get("sources") or [])
        return answer, tool_calls, sources
    raise TypeError(f"unsupported agent result type: {type(raw).__name__}")


def summarize_sources(sources: Sequence[Any]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for source in sources:
        if isinstance(source, Mapping):
            summaries.append(
                {
                    "source": source.get("source"),
                    "heading": source.get("heading"),
                    "score": source.get("score"),
                }
            )
        elif hasattr(source, "as_dict"):
            data = source.as_dict()
            summaries.append(
                {
                    "source": data.get("source"),
                    "heading": data.get("heading"),
                    "score": data.get("score"),
                }
            )
    return summaries


def _metrics_for_subset(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(results)
    exact_matches = sum(1 for result in results if result.get("exact_match"))
    judge_scores = [float(result.get("judge_score") or 0.0) for result in results]
    return {
        "total": total,
        "exact_matches": exact_matches,
        "exact_match": round(exact_matches / total, 6) if total else 0.0,
        "judge_score": round(sum(judge_scores) / total, 6) if total else 0.0,
    }


def build_report(
    results: list[dict[str, Any]],
    *,
    mode: str,
    golden_set_path: Path | str,
    judge_model: str,
    notes: Sequence[str] = (),
) -> dict[str, Any]:
    """Aggregate per-item results into the report.json structure."""
    overall = _metrics_for_subset(results)
    predict_results = [result for result in results if result.get("category") == "predict"]
    rag_results = [result for result in results if result.get("category") == "rag"]
    tool_metrics = _metrics_for_subset(predict_results)

    by_language: dict[str, dict[str, Any]] = {}
    for language in sorted({str(result.get("language")) for result in results}):
        subset = [result for result in results if str(result.get("language")) == language]
        by_language[language] = _metrics_for_subset(subset)

    by_category: dict[str, dict[str, Any]] = {}
    for category in sorted({str(result.get("category")) for result in results}):
        subset = [result for result in results if str(result.get("category")) == category]
        by_category[category] = _metrics_for_subset(subset)

    agent_errors = sum(1 for result in results if result.get("error"))
    judge_errors = sum(
        1
        for result in results
        if result.get("judge_error")
        and not str(result.get("judge_error")).startswith("skipped:")
    )
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": mode,
        "golden_set": str(golden_set_path),
        "total": overall["total"],
        "exact_matches": overall["exact_matches"],
        "exact_match": overall["exact_match"],
        "judge_score": overall["judge_score"],
        "tool_call_accuracy": tool_metrics["exact_match"],
        "predict_items": len(predict_results),
        "rag_items": len(rag_results),
        "agent_errors": agent_errors,
        "judge_errors": judge_errors,
        "agent_model": os.getenv("VLLM_MODEL", DEFAULT_JUDGE_MODEL),
        "judge_model": judge_model,
        "by_language": by_language,
        "by_category": by_category,
        "notes": list(notes),
        "results": results,
    }


def evaluate_items(
    items: Sequence[GoldenItem],
    ask_fn: Callable[[str], Any],
    judge_fn: Callable[
        [GoldenItem, str, list[dict[str, Any]], str | None],
        tuple[float, str],
    ],
    *,
    mode: str,
    golden_set_path: Path | str,
    judge_model: str,
    notes: Sequence[str] = (),
) -> dict[str, Any]:
    """Run the agent and judge for every golden item and return a report dict."""
    results: list[dict[str, Any]] = []
    total = len(items)
    for index, item in enumerate(items, start=1):
        started = time.perf_counter()
        agent_error: str | None = None
        answer = ""
        tool_calls: list[dict[str, Any]] = []
        sources: list[dict[str, Any]] = []
        try:
            raw_result = ask_fn(item.question)
            answer, tool_calls, sources = coerce_agent_result(raw_result)
        except Exception as exc:  # record per-item failure and keep the report complete
            agent_error = f"{type(exc).__name__}: {exc}"
        agent_latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

        exact = agent_error is None and exact_match_for_item(item, answer, tool_calls)

        judge_started = time.perf_counter()
        judge_score = 0.0
        judge_reason = ""
        judge_error: str | None = None
        if agent_error is not None:
            judge_error = "skipped: agent error"
            judge_reason = "Judge skipped because the agent failed."
        else:
            try:
                raw_score, raw_reason = judge_fn(item, answer, tool_calls, None)
                score = float(raw_score)
                if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                    raise ValueError(f"judge score must be in [0, 1], got {raw_score!r}")
                judge_score = round(score, 4)
                judge_reason = str(raw_reason or "").strip()
            except Exception as exc:
                judge_error = f"{type(exc).__name__}: {exc}"
                judge_reason = "Judge call failed."
        judge_latency_ms = round((time.perf_counter() - judge_started) * 1000.0, 3)

        result = {
            "id": item.id,
            "language": item.language,
            "category": item.category,
            "question": item.question,
            "expected_answer": item.expected_answer,
            "accepted_answers": list(item.accepted_answers),
            "expected_tool": item.expected_tool,
            "answer": answer,
            "tool_calls": tool_calls,
            "sources": summarize_sources(sources),
            "exact_match": bool(exact),
            "judge_score": judge_score,
            "judge_reason": judge_reason,
            "judge_error": judge_error,
            "error": agent_error,
            "agent_latency_ms": agent_latency_ms,
            "judge_latency_ms": judge_latency_ms,
        }
        results.append(result)
        status = f"[{index}/{total}] {item.id}: exact={exact} judge={judge_score:.2f}"
        if agent_error:
            status += f" agent_error={agent_error}"
        elif judge_error:
            status += f" judge_error={judge_error}"
        print(status, file=sys.stderr, flush=True)

    return build_report(
        results,
        mode=mode,
        golden_set_path=golden_set_path,
        judge_model=judge_model,
        notes=notes,
    )


def _evaluate_with_real_clients(
    items: Sequence[GoldenItem],
    *,
    mode: str,
    golden_set_path: Path | str,
    notes: Sequence[str] = (),
) -> dict[str, Any]:
    """Run the real RAG agent and real/ mock judge client; both use HTTP."""
    from app.rag_agent import ask

    judge_config = load_judge_config()
    judge_client = create_judge_client(judge_config)

    def ask_fn(question: str) -> Any:
        return ask(question)

    def judge_fn(
        item: GoldenItem,
        answer: str,
        tool_calls: list[dict[str, Any]],
        agent_error: str | None,
    ) -> tuple[float, str]:
        return call_llm_judge(
            judge_client, judge_config, item, answer, tool_calls, agent_error
        )

    return evaluate_items(
        items,
        ask_fn,
        judge_fn,
        mode=mode,
        golden_set_path=golden_set_path,
        judge_model=judge_config.model,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Offline mock services (CI smoke mode)
# ---------------------------------------------------------------------------


def _extract_section(text: str, start_marker: str, end_marker: str) -> str:
    start = text.find(start_marker)
    if start < 0:
        return ""
    start += len(start_marker)
    end = text.find(end_marker, start) if end_marker else -1
    return (text[start:] if end < 0 else text[start:end]).strip()


def mock_judge_from_prompt(user_text: str) -> tuple[float, str]:
    """Deterministic judge used by the in-process mock OpenAI server."""
    category_match = re.search(r"^Category:\s*(\w+)\s*$", user_text, flags=re.M)
    category = category_match.group(1) if category_match else ""
    expected_text = _extract_section(
        user_text,
        "Expected tool call (JSON, null when none required):",
        "\n\nAgent error:",
    )
    actual_text = _extract_section(
        user_text, "Actual tool calls (JSON):", "\n\nReturn ONLY"
    )
    try:
        expected: Any = json.loads(expected_text) if expected_text else None
    except json.JSONDecodeError:
        expected = None
    try:
        actual: Any = json.loads(actual_text) if actual_text else []
    except json.JSONDecodeError:
        actual = []

    if category == "predict":
        if isinstance(actual, list) and tool_call_matches(expected, actual):
            return (
                1.0,
                "Mock judge: predict_ml was called with the expected payload and returned a prediction.",
            )
        return (
            0.0,
            "Mock judge: the expected predict_ml tool call and payload were not observed.",
        )

    reference = _extract_section(
        user_text, "Reference answer:", "\n\nExpected tool call"
    )
    answer = _extract_section(
        user_text, "Agent answer:\n", "\n\nActual tool calls"
    )
    normalized_reference = normalize_text(reference)
    normalized_answer = normalize_text(answer)
    if not normalized_answer:
        return 0.0, "Mock judge: the agent returned an empty answer."
    if normalized_answer == normalized_reference:
        return 1.0, "Mock judge: the answer exactly matches the reference answer."
    reference_tokens = set(normalized_reference.split())
    answer_tokens = set(normalized_answer.split())
    union = reference_tokens | answer_tokens
    overlap = len(reference_tokens & answer_tokens) / len(union) if union else 0.0
    return (
        round(0.75 * overlap, 4),
        "Mock judge: partial token overlap with the reference answer.",
    )


def _reset_agent_mlflow_flag() -> None:
    module = sys.modules.get("app.rag_agent")
    if module is not None and hasattr(module, "_mlflow_configured"):
        setattr(module, "_mlflow_configured", False)


@contextmanager
def mock_environment(items: Sequence[GoldenItem]) -> Iterator[None]:
    """Run in-process fake vLLM/MLflow-judge and /predict services.

    The real ``app.rag_agent`` client code talks HTTP to these stubs, so mock
    mode still exercises retrieval, native tool calling, the /predict POST,
    MLflow tracing, and judge response parsing without external services.
    """
    items_by_question = {item.question.strip(): item for item in items}
    call_counter = itertools.count(1)
    temp_dir = Path(tempfile.mkdtemp(prefix="mlops_eval_mock_"))

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
            if urlsplit(self.path).path == "/health":
                self._send_json({"status": "ok"})
            else:
                self._send_json({"error": "not found"}, status=404)

        def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
            length = int(self.headers.get("Content-Length") or 0)
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                request = json.loads(raw_body.decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json({"error": "invalid JSON"}, status=400)
                return

            path = urlsplit(self.path).path
            if path == "/predict":
                self._send_json({"prediction": "positive"})
                return
            if path != "/v1/chat/completions":
                self._send_json({"error": "not found"}, status=404)
                return

            messages = request.get("messages") or []
            system_text = " ".join(
                str(message.get("content") or "")
                for message in messages
                if isinstance(message, Mapping) and message.get("role") == "system"
            ).casefold()

            if JUDGE_SYSTEM_MARKER in system_text:
                user_text = next(
                    (
                        str(message.get("content") or "")
                        for message in reversed(messages)
                        if isinstance(message, Mapping) and message.get("role") == "user"
                    ),
                    "",
                )
                score, reason = mock_judge_from_prompt(user_text)
                message = {
                    "role": "assistant",
                    "content": json.dumps(
                        {"score": score, "reason": reason}, ensure_ascii=False
                    ),
                }
                finish_reason = "stop"
            else:
                last_message = messages[-1] if messages else {}
                if isinstance(last_message, Mapping) and last_message.get("role") == "tool":
                    tool_content = last_message.get("content") or "{}"
                    try:
                        tool_result = json.loads(str(tool_content))
                    except json.JSONDecodeError:
                        tool_result = {}
                    prediction = (
                        tool_result.get("prediction")
                        if isinstance(tool_result, Mapping)
                        else None
                    )
                    if prediction is not None:
                        content = (
                            f"The ML service returned the prediction: {prediction}."
                        )
                    else:
                        content = "The prediction service returned an error."
                    message = {"role": "assistant", "content": content}
                    finish_reason = "stop"
                else:
                    user_text = next(
                        (
                            str(message.get("content") or "")
                            for message in reversed(messages)
                            if isinstance(message, Mapping)
                            and message.get("role") == "user"
                        ),
                        "",
                    )
                    item = items_by_question.get(user_text.strip())
                    if item is None:
                        message = {
                            "role": "assistant",
                            "content": "I could not find that question in the golden set.",
                        }
                        finish_reason = "stop"
                    elif item.category == "predict" and item.expected_tool is not None:
                        arguments = json.dumps(
                            {"payload": item.expected_tool["payload"]},
                            ensure_ascii=False,
                        )
                        message = {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"call_mock_{next(call_counter)}",
                                    "type": "function",
                                    "function": {
                                        "name": item.expected_tool["name"],
                                        "arguments": arguments,
                                    },
                                }
                            ],
                        }
                        finish_reason = "tool_calls"
                    else:
                        message = {
                            "role": "assistant",
                            "content": item.expected_answer,
                        }
                        finish_reason = "stop"

            prompt_text = json.dumps(messages, ensure_ascii=False, default=str)
            completion_text = json.dumps(message, ensure_ascii=False, default=str)
            prompt_tokens = max(1, len(prompt_text) // 4)
            completion_tokens = max(1, len(completion_text) // 4)
            self._send_json(
                {
                    "id": f"chatcmpl-mock-{next(call_counter)}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": str(request.get("model") or "mock-model"),
                    "choices": [
                        {
                            "index": 0,
                            "message": message,
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                }
            )

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=server.serve_forever, daemon=True, name="eval-mock-http"
    )
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    env_updates = {
        "VLLM_BASE_URL": base_url,
        "VLLM_MODEL": "mock-rag-model",
        "VLLM_API_KEY": "test-key",
        "VLLM_ENABLE_THINKING": "0",
        "VLLM_TEMPERATURE": "0",
        "VLLM_MAX_TOKENS": "256",
        "ML_PREDICT_URL": f"{base_url}/predict",
        "JUDGE_BASE_URL": base_url,
        "JUDGE_MODEL": "mock-judge-model",
        "JUDGE_API_KEY": "test-key",
        "JUDGE_TEMPERATURE": "0",
        "JUDGE_MAX_TOKENS": "256",
        "JUDGE_ENABLE_THINKING": "0",
        "MAX_AGENT_STEPS": "5",
        "RAG_TOP_K": "3",
        "MLFLOW_TRACKING_URI": "sqlite:///" + (temp_dir / "mlflow.db").as_posix(),
        "MLFLOW_EXPERIMENT_NAME": "mlops-lab6-eval-mock",
        "MLFLOW_DISABLE_AGENT_HINT": "1",
        "MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING": "false",
        # Keep CI deterministic: export every trace synchronously into the
        # temporary tracking store instead of an async thread that could
        # outlive this context manager and fall back to ./mlruns.
        "MLFLOW_ENABLE_ASYNC_TRACE_LOGGING": "false",
        "MLFLOW_USE_BATCH_SPAN_PROCESSOR": "false",
    }
    previous_env = {key: os.environ.get(key) for key in env_updates}
    try:
        os.environ.update(env_updates)
        _reset_agent_mlflow_flag()

        # Give the temporary experiment an artifact location inside temp_dir,
        # otherwise SQLite-backed MLflow writes trace artifacts to ./mlruns.
        import mlflow
        from mlflow.tracking import MlflowClient

        artifact_dir = temp_dir / "mlflow-artifacts"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        mlflow_client = MlflowClient(tracking_uri=env_updates["MLFLOW_TRACKING_URI"])
        experiment_name = env_updates["MLFLOW_EXPERIMENT_NAME"]
        if mlflow_client.get_experiment_by_name(experiment_name) is None:
            mlflow_client.create_experiment(
                experiment_name, artifact_location=artifact_dir.as_uri()
            )
        yield
    finally:
        # Flush traces while the temporary tracking URI is still active.
        mlflow_module = sys.modules.get("mlflow")
        if mlflow_module is not None:
            flush = getattr(mlflow_module, "flush_trace_async_logging", None)
            if callable(flush):
                try:
                    flush()
                except Exception:
                    pass
        for key, previous in previous_env.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous
        _reset_agent_mlflow_flag()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        shutil.rmtree(temp_dir, ignore_errors=True)


def run_evaluation(
    items: Sequence[GoldenItem],
    *,
    mode: str = "live",
    golden_set_path: Path | str = DEFAULT_GOLDEN_SET,
    limit: int | None = None,
) -> dict[str, Any]:
    """Evaluate golden items in live or mock mode and return the report."""
    if mode not in {"live", "mock"}:
        raise ValueError(f"mode must be 'live' or 'mock', got {mode!r}")
    selected = list(items)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be a positive integer")
        selected = selected[:limit]
    if not selected:
        raise ValueError("no golden items selected for evaluation")

    notes: list[str] = []
    if limit is not None:
        notes.append(f"Evaluation limited to the first {len(selected)} golden items.")
    if mode == "mock":
        notes.append(
            "Mock mode uses in-process OpenAI-compatible and /predict stubs so CI "
            "exercises the real RAG agent loop, retrieval, HTTP tool call, judge "
            "response parsing, and reporting without external services."
        )
        with mock_environment(selected):
            report = _evaluate_with_real_clients(
                selected,
                mode="mock",
                golden_set_path=golden_set_path,
                notes=notes,
            )
    else:
        report = _evaluate_with_real_clients(
            selected,
            mode="live",
            golden_set_path=golden_set_path,
            notes=notes,
        )
    if limit is not None:
        report["limit"] = limit
    return report


# ---------------------------------------------------------------------------
# Report writers
# ---------------------------------------------------------------------------


def write_report_json(path: Path | str, report: Mapping[str, Any]) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return output


def _md_cell(value: Any, max_len: int = 160) -> str:
    text = " ".join(str(value if value is not None else "").split())
    text = text.replace("|", "\\|")
    if len(text) > max_len:
        text = text[: max_len - 3].rstrip() + "..."
    return text


def _metric_table(rows: Mapping[str, Mapping[str, Any]], label: str) -> list[str]:
    lines = [
        f"| {label} | Items | Exact match | Judge score |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key in sorted(rows):
        row = rows[key]
        lines.append(
            f"| {_md_cell(key, 40)} | {int(row.get('total', 0))} | "
            f"{float(row.get('exact_match', 0.0)):.4f} | "
            f"{float(row.get('judge_score', 0.0)):.4f} |"
        )
    return lines


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render report.json as a human-readable Markdown report."""
    total = int(report.get("total", 0) or 0)
    lines: list[str] = [
        "# RAG Evaluation Report",
        "",
        f"- **Generated:** {report.get('generated_at', '')}",
        f"- **Mode:** `{report.get('mode', '')}`",
        f"- **Golden set:** `{report.get('golden_set', '')}`",
        f"- **Agent model:** `{report.get('agent_model', '')}`",
        f"- **Judge model:** `{report.get('judge_model', '')}`",
        "",
        "## Summary",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Total items | {total} |",
        f"| Exact match | {float(report.get('exact_match', 0.0)):.4f} "
        f"({int(report.get('exact_matches', 0) or 0)}/{total}) |",
        f"| LLM-as-judge score | {float(report.get('judge_score', 0.0)):.4f} |",
        f"| `/predict` tool-call accuracy | {float(report.get('tool_call_accuracy', 0.0)):.4f} |",
        f"| Agent errors | {int(report.get('agent_errors', 0) or 0)} |",
        f"| Judge errors | {int(report.get('judge_errors', 0) or 0)} |",
        "",
    ]

    notes = report.get("notes") or []
    if notes:
        lines.extend(["## Notes", ""])
        lines.extend(f"- {_md_cell(note, max_len=500)}" for note in notes)
        lines.append("")

    by_language = report.get("by_language") or {}
    if by_language:
        lines.extend(["## By Language", ""])
        lines.extend(_metric_table(by_language, "Language"))
        lines.append("")

    by_category = report.get("by_category") or {}
    if by_category:
        lines.extend(["## By Category", ""])
        lines.extend(_metric_table(by_category, "Category"))
        lines.append("")

    results = report.get("results") or []
    lines.extend(
        [
            "## Per-Item Results",
            "",
            "| ID | Lang | Category | Exact | Judge | Question | Agent answer | Judge reason |",
            "| --- | --- | --- | :---: | ---: | --- | --- | --- |",
        ]
    )
    for result in results:
        exact_label = "yes" if result.get("exact_match") else "no"
        judge_score = float(result.get("judge_score", 0.0) or 0.0)
        reason = result.get("judge_reason") or result.get("judge_error") or ""
        if result.get("error"):
            reason = f"Agent error: {result['error']}"
        lines.append(
            f"| {_md_cell(result.get('id'), 60)} | "
            f"{_md_cell(result.get('language'), 10)} | "
            f"{_md_cell(result.get('category'), 20)} | "
            f"{exact_label} | {judge_score:.2f} | "
            f"{_md_cell(result.get('question'), 120)} | "
            f"{_md_cell(result.get('answer'), 160)} | "
            f"{_md_cell(reason, 160)} |"
        )
    lines.append("")

    errored = [
        result
        for result in results
        if result.get("error") or result.get("judge_error")
    ]
    if errored:
        lines.extend(["## Errors", ""])
        for result in errored:
            parts = []
            if result.get("error"):
                parts.append(f"agent error: {result['error']}")
            if result.get("judge_error"):
                parts.append(f"judge error: {result['judge_error']}")
            lines.append(f"- `{result.get('id')}`: {'; '.join(parts)}")
        lines.append("")

    return "\n".join(lines)


def write_report_markdown(path: Path | str, report: Mapping[str, Any]) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_markdown_report(report), encoding="utf-8")
    return output


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate the RAG agent on the golden set and write JSON/Markdown reports."
    )
    parser.add_argument(
        "--golden",
        default=os.getenv("EVAL_GOLDEN_SET") or str(DEFAULT_GOLDEN_SET),
        help="Path to the JSONL golden set (default: eval/golden_set.jsonl)",
    )
    parser.add_argument(
        "--report-json",
        default=os.getenv("EVAL_REPORT_JSON") or str(DEFAULT_REPORT_JSON),
        help="Output path for the JSON report (default: eval/report.json)",
    )
    parser.add_argument(
        "--report-md",
        default=os.getenv("EVAL_REPORT_MD") or str(DEFAULT_REPORT_MD),
        help="Output path for the Markdown report (default: eval/report.md)",
    )
    parser.add_argument(
        "--mode",
        choices=("live", "mock"),
        default=None,
        help="Evaluation mode: live (real endpoints) or mock (offline CI smoke)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of golden items to evaluate (useful for debugging)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    mode = (args.mode or os.getenv("EVAL_MODE") or "live").strip().lower()
    if mode not in {"live", "mock"}:
        parser.error("mode must be 'live' or 'mock'")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")

    try:
        items = load_golden_set(args.golden)
        report = run_evaluation(
            items,
            mode=mode,
            golden_set_path=args.golden,
            limit=args.limit,
        )
        json_path = write_report_json(args.report_json, report)
        md_path = write_report_markdown(args.report_md, report)
    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1

    print(
        f"Evaluation complete ({mode} mode): "
        f"exact_match={report['exact_match']:.4f}, "
        f"judge_score={report['judge_score']:.4f}"
    )
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



