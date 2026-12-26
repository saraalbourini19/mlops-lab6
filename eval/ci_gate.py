#!/usr/bin/env python3
"""CI gate for the RAG evaluation report.

Reads ``eval/report.json`` (or ``--report``) and exits 1 when ``exact_match``
or ``judge_score`` is below its configured threshold. Thresholds can be set
with CLI flags or environment variables and default to 0.5 / 0.7.

Usage:
    python eval/ci_gate.py
    python eval/ci_gate.py --report eval/report.json \
        --min-exact-match 0.6 --min-judge-score 0.8
    MIN_EXACT_MATCH=0.6 MIN_JUDGE_SCORE=0.8 python eval/ci_gate.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_REPORT = EVAL_DIR / "report.json"
DEFAULT_MIN_EXACT_MATCH = 0.5
DEFAULT_MIN_JUDGE_SCORE = 0.7
ENV_MIN_EXACT_MATCH = "MIN_EXACT_MATCH"
ENV_MIN_JUDGE_SCORE = "MIN_JUDGE_SCORE"


@dataclass(frozen=True)
class GateResult:
    """Outcome of comparing report metrics against thresholds."""

    passed: bool
    exact_match: float
    judge_score: float
    min_exact_match: float
    min_judge_score: float
    failures: tuple[str, ...]


def _resolve_threshold(
    cli_value: float | None,
    env_name: str,
    default: float,
) -> float:
    if cli_value is not None:
        value = float(cli_value)
    else:
        raw = os.getenv(env_name)
        if raw is None or not raw.strip():
            return default
        try:
            value = float(raw)
        except ValueError as exc:
            raise ValueError(f"{env_name} must be a number, got {raw!r}") from exc
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{env_name} must be between 0 and 1, got {value!r}")
    return value


def load_report(path: Path | str) -> dict[str, Any]:
    report_path = Path(path)
    if not report_path.is_file():
        raise FileNotFoundError(f"Evaluation report not found: {report_path}")
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Evaluation report is not valid JSON: {report_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Evaluation report must be a JSON object: {report_path}")
    return data


def extract_metric(report: Mapping[str, Any], key: str) -> float:
    """Read a 0-1 metric from the top level (or legacy ``summary`` block)."""
    if key in report:
        value: Any = report[key]
    elif isinstance(report.get("summary"), Mapping) and key in report["summary"]:
        value = report["summary"][key]
    else:
        raise KeyError(f"report is missing required metric '{key}'")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"report metric '{key}' must be numeric, got {value!r}")
    metric = float(value)
    if not math.isfinite(metric) or not 0.0 <= metric <= 1.0:
        raise ValueError(f"report metric '{key}' must be between 0 and 1, got {metric!r}")
    return metric


def check_gate(
    report: Mapping[str, Any],
    *,
    min_exact_match: float,
    min_judge_score: float,
) -> GateResult:
    exact_match = extract_metric(report, "exact_match")
    judge_score = extract_metric(report, "judge_score")
    failures: list[str] = []
    if exact_match < min_exact_match:
        failures.append(
            f"exact_match {exact_match:.4f} is below threshold {min_exact_match:.4f}"
        )
    if judge_score < min_judge_score:
        failures.append(
            f"judge_score {judge_score:.4f} is below threshold {min_judge_score:.4f}"
        )
    return GateResult(
        passed=not failures,
        exact_match=exact_match,
        judge_score=judge_score,
        min_exact_match=min_exact_match,
        min_judge_score=min_judge_score,
        failures=tuple(failures),
    )


def _status(value: float, threshold: float) -> str:
    return "PASS" if value >= threshold else "FAIL"


def _write_step_summary(markdown: str) -> None:
    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    try:
        with open(summary_path, "a", encoding="utf-8") as handle:
            handle.write(markdown)
    except OSError:
        pass


def _render_step_summary(
    result: GateResult,
    report: Mapping[str, Any] | None,
    error: str | None = None,
) -> str:
    if error is not None:
        return f"## Evaluation Gate\n\nGate could not run: {error}\n"
    lines = [
        "## Evaluation Gate",
        "",
    ]
    if report is not None:
        mode = report.get("mode", "unknown")
        total = report.get("total", "?")
        lines.append(f"Report: `{report.get('golden_set', 'eval/report.json')}` "
                     f"(mode: `{mode}`, items: {total})")
        lines.append("")
    lines.extend(
        [
            "| Metric | Score | Threshold | Status |",
            "| --- | ---: | ---: | :---: |",
            f"| exact_match | {result.exact_match:.4f} | "
            f"{result.min_exact_match:.4f} | {_status(result.exact_match, result.min_exact_match)} |",
            f"| judge_score | {result.judge_score:.4f} | "
            f"{result.min_judge_score:.4f} | {_status(result.judge_score, result.min_judge_score)} |",
            "",
        ]
    )
    if result.passed:
        lines.append("**Result: PASS**")
    else:
        lines.append("**Result: FAIL**")
        lines.extend(f"- {failure}" for failure in result.failures)
    lines.append("")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fail CI when eval/report.json metrics are below thresholds."
    )
    parser.add_argument(
        "--report",
        default=os.getenv("EVAL_REPORT_JSON") or str(DEFAULT_REPORT),
        help=f"Path to report.json (default: {DEFAULT_REPORT})",
    )
    parser.add_argument(
        "--min-exact-match",
        type=float,
        default=None,
        help=(
            "Minimum exact_match in [0, 1] "
            f"(default: ${ENV_MIN_EXACT_MATCH} or {DEFAULT_MIN_EXACT_MATCH})"
        ),
    )
    parser.add_argument(
        "--min-judge-score",
        type=float,
        default=None,
        help=(
            "Minimum judge_score in [0, 1] "
            f"(default: ${ENV_MIN_JUDGE_SCORE} or {DEFAULT_MIN_JUDGE_SCORE})"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        min_exact_match = _resolve_threshold(
            args.min_exact_match, ENV_MIN_EXACT_MATCH, DEFAULT_MIN_EXACT_MATCH
        )
        min_judge_score = _resolve_threshold(
            args.min_judge_score, ENV_MIN_JUDGE_SCORE, DEFAULT_MIN_JUDGE_SCORE
        )
        report = load_report(args.report)
        result = check_gate(
            report,
            min_exact_match=min_exact_match,
            min_judge_score=min_judge_score,
        )
    except Exception as exc:
        message = str(exc)
        print(f"ci_gate error: {message}", file=sys.stderr)
        _write_step_summary(_render_step_summary(
            GateResult(False, 0.0, 0.0, 0.0, 0.0, (message,)),
            None,
            error=message,
        ))
        return 1

    print(f"Report: {args.report} (mode={report.get('mode', 'unknown')}, items={report.get('total', '?')})")
    print(
        f"exact_match : {result.exact_match:.4f} "
        f"(threshold >= {result.min_exact_match:.4f}) -> "
        f"{_status(result.exact_match, result.min_exact_match)}"
    )
    print(
        f"judge_score : {result.judge_score:.4f} "
        f"(threshold >= {result.min_judge_score:.4f}) -> "
        f"{_status(result.judge_score, result.min_judge_score)}"
    )
    _write_step_summary(_render_step_summary(result, report))

    if not result.passed:
        for failure in result.failures:
            print(f"::error::{failure}" if os.getenv("GITHUB_ACTIONS") == "true" else f"FAIL: {failure}")
        print("Eval gate FAILED.", file=sys.stderr)
        return 1

    print("Eval gate PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
