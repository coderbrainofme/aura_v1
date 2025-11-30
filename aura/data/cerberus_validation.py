"""Dataclasses describing Cerberus validation output."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional


@dataclass
class ValidationIssue:
    """Represents a single data quality issue."""

    issue_type: str
    severity: str
    message: str
    index: Optional[int] = None
    timestamp: Optional[datetime] = None
    extra: Dict[str, object] = field(default_factory=dict)


@dataclass
class ValidationResult:
    """Aggregate report for a validation run."""

    symbol: str
    timeframe: str
    issues: List[ValidationIssue] = field(default_factory=list)
    error_count: int = 0
    warning_count: int = 0
    quarantined: bool = False

    def add_issue(self, issue: ValidationIssue) -> None:
        self.issues.append(issue)
        if issue.severity.lower() == "error":
            self.error_count += 1
            self.quarantined = True
        else:
            self.warning_count += 1

    def has_errors(self) -> bool:
        return self.error_count > 0

    def summary(self) -> Dict[str, object]:
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "issues": [
                {
                    "issue_type": i.issue_type,
                    "severity": i.severity,
                    "message": i.message,
                    "index": i.index,
                    "timestamp": i.timestamp.isoformat() if i.timestamp else None,
                    "extra": i.extra,
                }
                for i in self.issues
            ],
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "quarantined": self.quarantined,
        }


__all__ = ["ValidationIssue", "ValidationResult"]
