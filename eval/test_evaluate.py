#!/usr/bin/env python3
"""Tests for the golden set, evaluator, report writers, and CI gate.

Run directly without pytest:
    python eval/test_evaluate.py
Or through pytest:
    python -m pytest -q eval/test_evaluate.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = Path(__file__).resolve().parent
for path in (str(ROOT), str(EVAL_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from eval.evaluate import (  # noqa: E402
    GoldenItem,
    canonical_json,
    evaluate_items,
    exact_match_for_item,
    load_golden_set,
    normalize_text,
    parse_judge_response,
    render_markdown_report,
    tool_call_matches,
    write_report_json,
    write_report_markdown,
)

GOLDEN_PATH = EVAL_DIR / "golden_set.jsonl"


def _golden_by_id() -> dict[str, GoldenItem]:
    return {item.id: item for item in load_golden_set(GOLDEN_PATH)}


def test_golden_set_requirements() -> None:
    items = load_golden_set(GOLDEN_PATH)
    assert len(items) == 20, f"expected 20 golden items, got {len(items)}"
    assert len({item.id for item in items}) == 20, "golden ids must be unique"

    arabic = [item for item in items if item.language == "ar"]
    english = [item for item in items if item.language == "en"]
    rag = [item for item in items if item.category == "rag"]
    predict = [item for item in items if item.category == "predict"]
    assert len(arabic) >= 5, f"need at least 5 Arabic items, got {len(arabic)}"
    assert arabic and english
    assert rag and predict, "golden set must cover RAG answers and /predict tool calls"
    assert len(predict) >= 4
    assert all(item.question.strip() for item in items)
    assert all(item.expected_answer.strip() for item in items)
    assert all(item.expected_tool is None for item in rag)

    for item in predict:
        assert item.expected_tool is not None
        assert item.expected_tool["name"] == "predict_ml"
        assert "payload" in item.expected_tool
    assert any("/predict" in item.question for item in predict)


def test_text_normalization() -> None:
    assert normalize_text("  Hello, WORLD! ") == "hello world"
    assert normalize_text("Qwen/Qwen3-0.6B") == "qwen qwen3 0 6b"
    assert normalize_text("VLLM_CPU_KVCACHE_SPACE") == "vllm_cpu_kvcache_space"
    assert normalize_text("إِنْحِرَافُ البَيَانَاتِ") == normalize_text("انحراف البيانات")
    assert normalize_text("تَجَاهَلْ") == normalize_text("تجاهل")


def test_exact_match_rules() -> None:
    items = _golden_by_id()

    port = items["en_rag_port"]
    assert exact_match_for_item(port, "8000.", [])
    assert exact_match_for_item(port, "Port 8000", [])
    assert not exact_match_for_item(port, "9000", [])

    hermes = items["ar_rag_hermes"]
    assert exact_match_for_item(hermes, "Hermes", [])
    assert exact_match_for_item(hermes, "محلل Hermes", [])

    predict_item = items["en_predict_sample"]
    payload = {"x": 1, "name": "sample"}
    good_call = {
        "name": "predict_ml",
        "arguments": {"payload": {"name": "sample", "x": 1}},
        "result": {"prediction": "positive"},
        "error": None,
    }
    assert exact_match_for_item(predict_item, "", [good_call])
    assert not exact_match_for_item(predict_item, "positive", [])

    wrong_payload_call = {
        **good_call,
        "arguments": {"payload": {"x": 2, "name": "sample"}},
    }
    assert not exact_match_for_item(predict_item, "", [wrong_payload_call])

    failed_call = {**good_call, "error": "HTTP 500"}
    assert not exact_match_for_item(predict_item, "", [failed_call])

    string_arguments_call = {
        "name": "predict_ml",
        "arguments": json.dumps({"payload": payload}),
        "result": {"prediction": "negative"},
        "error": None,
    }
    assert tool_call_matches(predict_item.expected_tool, [string_arguments_call])
    assert canonical_json({"b": 1, "a": 2}) == '{"a":2,"b":1}'


def test_parse_judge_response() -> None:
    assert parse_judge_response('{"score": 0.75, "reason": "mostly correct"}') == (
        0.75,
        "mostly correct",
    )
    assert parse_judge_response('```json\n{"score": 1, "reason": "exact"}\n```') == (
        1.0,
        "exact",
    )
    assert parse_judge_response(
        'Evaluation: {"score": 0.5, "reason": "partial"} done'
    ) == (0.5, "partial")
    assert parse_judge_response("0.8") == (0.8, "")
    assert parse_judge_response('{"score": "0.25", "explanation": "weak"}') == (
        0.25,
        "weak",
    )

    for bad in (
        "",
        "not a score",
        '{"score": 1.5, "reason": "out of range"}',
        '{"score": true, "reason": "boolean"}',
        '{"foo": 1}',
    ):
        try:
            parse_judge_response(bad)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for judge output {bad!r}")


def test_evaluate_items_metrics_and_errors() -> None:
    port = GoldenItem(
        id="rag_port",
        language="en",
        category="rag",
        question="Which port?",
        expected_answer="8000",
        accepted_answers=("port 8000",),
    )
    drift = GoldenItem(
        id="rag_drift",
        language="ar",
        category="rag",
        question="ما هو انحراف البيانات؟",
        expected_answer="تغير في توزيع البيانات",
    )
    predict_item = GoldenItem(
        id="predict_sample",
        language="en",
        category="predict",
        question="Score {'x': 1}",
        expected_answer="The prediction is returned.",
        expected_tool={"name": "predict_ml", "payload": {"x": 1}},
    )
    failing = GoldenItem(
        id="rag_error",
        language="en",
        category="rag",
        question="Trigger an agent error",
        expected_answer="something",
    )

    def ask_fn(question: str) -> dict[str, object]:
        if question == "Which port?":
            return {"answer": "8000", "tool_calls": [], "sources": []}
        if question == "ما هو انحراف البيانات؟":
            return {"answer": "إجابة خاطئة", "tool_calls": [], "sources": []}
        if question.startswith("Score"):
            return {
                "answer": "The ML service returned: positive.",
                "tool_calls": [
                    {
                        "name": "predict_ml",
                        "arguments": {"payload": {"x": 1}},
                        "result": {"prediction": "positive"},
                        "error": None,
                    }
                ],
                "sources": [],
            }
        raise RuntimeError("agent service down")

    def judge_fn(
        item: GoldenItem,
        answer: str,
        tool_calls: list[dict[str, object]],
        agent_error: str | None,
    ) -> tuple[float, str]:
        assert agent_error is None
        if item.id == "rag_port":
            return 1.0, "exact"
        if item.id == "rag_drift":
            return 0.2, "wrong answer"
        if item.id == "predict_sample":
            return 1.0, "correct tool call"
        raise AssertionError(f"judge should not be called for {item.id}")

    report = evaluate_items(
        [port, drift, predict_item, failing],
        ask_fn,
        judge_fn,
        mode="test",
        golden_set_path="golden.jsonl",
        judge_model="fake-judge",
    )

    assert report["total"] == 4
    assert report["exact_matches"] == 2
    assert report["exact_match"] == 0.5
    assert report["judge_score"] == 0.55
    assert report["tool_call_accuracy"] == 1.0
    assert report["agent_errors"] == 1
    assert report["judge_errors"] == 0
    assert report["by_category"]["rag"]["total"] == 3
    assert report["by_category"]["rag"]["exact_match"] == 0.333333
    assert report["by_category"]["predict"]["exact_match"] == 1.0
    assert report["by_language"]["en"]["total"] == 3
    assert report["by_language"]["ar"]["total"] == 1

    results = {result["id"]: result for result in report["results"]}
    assert results["rag_port"]["exact_match"] is True
    assert results["rag_drift"]["exact_match"] is False
    assert results["rag_drift"]["judge_score"] == 0.2
    assert results["predict_sample"]["exact_match"] is True
    assert results["rag_error"]["exact_match"] is False
    assert results["rag_error"]["judge_score"] == 0.0
    assert "service down" in results["rag_error"]["error"]
    assert results["rag_error"]["judge_error"].startswith("skipped:")


def test_report_writers() -> None:
    report = {
        "generated_at": "2026-01-01T00:00:00+00:00",
        "mode": "test",
        "golden_set": "golden.jsonl",
        "total": 2,
        "exact_matches": 1,
        "exact_match": 0.5,
        "judge_score": 0.75,
        "tool_call_accuracy": 1.0,
        "agent_errors": 0,
        "judge_errors": 0,
        "agent_model": "fake-agent",
        "judge_model": "fake-judge",
        "by_language": {
            "en": {"total": 2, "exact_matches": 1, "exact_match": 0.5, "judge_score": 0.75}
        },
        "by_category": {
            "rag": {"total": 1, "exact_matches": 1, "exact_match": 1.0, "judge_score": 0.5},
            "predict": {"total": 1, "exact_matches": 0, "exact_match": 0.0, "judge_score": 1.0},
        },
        "notes": ["unit test report"],
        "results": [
            {
                "id": "r1",
                "language": "en",
                "category": "rag",
                "question": "Question with | pipe",
                "answer": "Answer",
                "exact_match": True,
                "judge_score": 0.5,
                "judge_reason": "partial | reason",
                "judge_error": None,
                "error": None,
            }
        ],
    }
    markdown = render_markdown_report(report)
    assert "# RAG Evaluation Report" in markdown
    assert "Exact match" in markdown
    assert "r1" in markdown
    assert "\\|" in markdown

    with tempfile.TemporaryDirectory() as tmp:
        json_path = write_report_json(Path(tmp) / "report.json", report)
        md_path = write_report_markdown(Path(tmp) / "report.md", report)
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        assert loaded["exact_match"] == 0.5
        assert loaded["results"][0]["id"] == "r1"
        assert "LLM-as-judge score" in md_path.read_text(encoding="utf-8")


def _run_gate(
    report_path: Path,
    *extra_args: str,
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.pop("MIN_EXACT_MATCH", None)
    env.pop("MIN_JUDGE_SCORE", None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [
            sys.executable,
            str(EVAL_DIR / "ci_gate.py"),
            "--report",
            str(report_path),
            *extra_args,
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )


def test_ci_gate_cli() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        def write_metrics(name: str, exact: object, judge: object) -> Path:
            path = tmp_path / name
            path.write_text(
                json.dumps(
                    {
                        "mode": "test",
                        "total": 20,
                        "golden_set": "golden.jsonl",
                        "exact_match": exact,
                        "judge_score": judge,
                    }
                ),
                encoding="utf-8",
            )
            return path

        passing = write_metrics("passing.json", 0.8, 0.8)
        result = _run_gate(passing)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "Eval gate PASSED." in result.stdout

        boundary = write_metrics("boundary.json", 0.5, 0.7)
        result = _run_gate(boundary)
        assert result.returncode == 0, result.stdout + result.stderr

        low_exact = write_metrics("low_exact.json", 0.4, 0.8)
        result = _run_gate(low_exact)
        assert result.returncode == 1
        assert "exact_match" in result.stdout and "FAIL" in result.stdout

        low_judge = write_metrics("low_judge.json", 0.8, 0.6)
        result = _run_gate(low_judge)
        assert result.returncode == 1
        assert "judge_score" in result.stdout and "FAIL" in result.stdout

        # CLI flags and environment variables both configure thresholds; CLI wins.
        result = _run_gate(passing, "--min-exact-match", "0.9")
        assert result.returncode == 1
        assert "exact_match" in result.stdout

        result = _run_gate(passing, env_extra={"MIN_EXACT_MATCH": "0.9"})
        assert result.returncode == 1
        assert "exact_match" in result.stdout

        result = _run_gate(
            passing,
            "--min-exact-match",
            "0.8",
            env_extra={"MIN_EXACT_MATCH": "0.9"},
        )
        assert result.returncode == 0, result.stdout + result.stderr

        result = _run_gate(passing, env_extra={"MIN_JUDGE_SCORE": "0.85"})
        assert result.returncode == 1
        assert "judge_score" in result.stdout

        missing = _run_gate(tmp_path / "missing.json")
        assert missing.returncode == 1
        assert "not found" in missing.stderr

        invalid_threshold = _run_gate(passing, "--min-judge-score", "1.5")
        assert invalid_threshold.returncode == 1
        assert "between 0 and 1" in invalid_threshold.stderr

        bad_metric = write_metrics("bad_metric.json", "oops", 0.8)
        result = _run_gate(bad_metric)
        assert result.returncode == 1
        assert "must be numeric" in result.stderr


def main() -> int:
    tests = [
        test_golden_set_requirements,
        test_text_normalization,
        test_exact_match_rules,
        test_parse_judge_response,
        test_evaluate_items_metrics_and_errors,
        test_report_writers,
        test_ci_gate_cli,
    ]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"All {len(tests)} evaluation test groups passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
