"""Dataset isolation test ensuring eval sources/claims never reuse judge few-shot scenarios."""

from __future__ import annotations

import json
from pathlib import Path

FORBIDDEN_FEW_SHOT_MARKERS = (
    "library books",
    "renewed twice online",
    "trains on line b",
    "line b",
    "heavy snow",
    "museum opens at",
    "espresso and cold brew",
    "free wi-fi",
)

EVAL_DATA_DIR = Path(__file__).resolve().parents[1] / "eval" / "data"


def _scan_text(text: str, location: str) -> list[str]:
    lowered = text.lower()
    hits = []
    for marker in FORBIDDEN_FEW_SHOT_MARKERS:
        if marker in lowered:
            hits.append(f"{location}: contains forbidden few-shot marker '{marker}'")
    return hits


def test_eval_data_does_not_reuse_judge_few_shot_scenarios() -> None:
    violations: list[str] = []

    sources_dir = EVAL_DATA_DIR / "sources"
    if sources_dir.exists():
        for path in sorted(sources_dir.iterdir()):
            if path.is_file() and path.suffix in {".txt", ".md", ".json"}:
                violations.extend(_scan_text(path.read_text(encoding="utf-8"), str(path)))

    for jsonl_name in ("dataset_dev.jsonl", "dataset_test.jsonl"):
        jsonl_path = EVAL_DATA_DIR / jsonl_name
        if jsonl_path.exists():
            for line_no, line in enumerate(jsonl_path.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                for field in ("claim", "claim_text", "source_text", "passage", "answer"):
                    val = row.get(field)
                    if isinstance(val, str):
                        violations.extend(_scan_text(val, f"{jsonl_path}:{line_no}:{field}"))

    assert not violations, "Few-shot leakage detected:\n" + "\n".join(violations)
