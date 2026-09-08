"""Structured validation reports for source inspection and conversion."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class ValidationIssue:
    severity: str
    code: str
    message: str
    context: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ValidationReport:
    dataset: str
    counts: dict[str, int] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    issues: list[ValidationIssue] = field(default_factory=list)

    def set_count(self, name: str, value: int) -> None:
        self.counts[name] = int(value)

    def set_metric(self, name: str, value: Any) -> None:
        self.metrics[name] = value

    def issue(self, severity: str, code: str, message: str, **context: Any) -> None:
        if severity not in {"warning", "error", "fatal"}:
            raise ValueError(f"unsupported issue severity: {severity}")
        self.issues.append(ValidationIssue(severity, code, message, context))

    def warning(self, code: str, message: str, **context: Any) -> None:
        self.issue("warning", code, message, **context)

    def error(self, code: str, message: str, **context: Any) -> None:
        self.issue("error", code, message, **context)

    def fatal(self, code: str, message: str, **context: Any) -> None:
        self.issue("fatal", code, message, **context)

    @property
    def severity_counts(self) -> dict[str, int]:
        return {
            severity: sum(issue.severity == severity for issue in self.issues)
            for severity in ("fatal", "error", "warning")
        }

    @property
    def status(self) -> str:
        counts = self.severity_counts
        if counts["fatal"]:
            return "fatal"
        if counts["error"]:
            return "error"
        if counts["warning"]:
            return "warnings"
        return "passed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "status": self.status,
            "counts": self.counts,
            "metrics": self.metrics,
            "severity_counts": self.severity_counts,
            "issues": [asdict(issue) for issue in self.issues],
        }

    def write(self, directory: Path | str) -> tuple[Path, Path]:
        output = Path(directory)
        output.mkdir(parents=True, exist_ok=True)
        json_path = output / "validation_report.json"
        markdown_path = output / "validation_report.md"
        json_path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

        lines = [f"# Validation report: {self.dataset}", "", f"Status: **{self.status}**", ""]
        if self.counts:
            lines.extend(["## Counts", ""])
            lines.extend(f"- {name}: {value}" for name, value in sorted(self.counts.items()))
            lines.append("")
        if self.metrics:
            lines.extend(["## Metrics", ""])
            lines.extend(f"- {name}: {value}" for name, value in sorted(self.metrics.items()))
            lines.append("")
        if self.issues:
            lines.extend(["## Issues", ""])
            for item in self.issues:
                context = (
                    f" ({json.dumps(item.context, ensure_ascii=False)})" if item.context else ""
                )
                lines.append(f"- **{item.severity} / {item.code}**: {item.message}{context}")
        else:
            lines.append("No issues found.")
        markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return json_path, markdown_path
