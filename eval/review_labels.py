"""CSV export/import, JSONL persistence, and summary helpers for human label review."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
DEV_PATH = DATA_DIR / "dataset_dev.jsonl"
TEST_PATH = DATA_DIR / "dataset_test.jsonl"
DEFAULT_CSV_PATH = DATA_DIR / "review_export.csv"
VALID_LABELS = {"SUPPORTED", "UNSUPPORTED", "CONTRADICTED"}
CSV_COLUMNS = [
    "claim_id",
    "split",
    "source_id",
    "answer_id",
    "claim",
    "label",
    "machine_label",
    "perturbation_type",
    "evidence_hint",
    "human_reviewed",
    "discarded",
    "discard_reason",
    "review_note",
]


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            row.setdefault("discarded", False)
            row.setdefault("discard_reason", "")
            row.setdefault("review_note", "")
            row.setdefault("human_reviewed", False)
            rows.append(row)
    return rows


def _write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".tmp.jsonl")
    content = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows)
    if content:
        content += "\n"
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def load_dataset_rows(split: str = "all", *, exclude_discarded: bool = False) -> list[dict]:
    """Load dataset rows for 'dev', 'test', or 'all'."""
    if split == "dev":
        rows = _read_jsonl(DEV_PATH)
    elif split == "test":
        rows = _read_jsonl(TEST_PATH)
    else:
        rows = _read_jsonl(DEV_PATH) + _read_jsonl(TEST_PATH)
    if exclude_discarded:
        return [r for r in rows if not r.get("discarded", False)]
    return rows


def save_dataset_rows(rows: list[dict]) -> None:
    """Persist rows back to dataset_dev.jsonl and dataset_test.jsonl atomically."""
    dev_rows = [r for r in rows if r.get("split") == "dev"]
    test_rows = [r for r in rows if r.get("split") == "test"]
    if DEV_PATH.exists() or dev_rows:
        _write_jsonl_atomic(DEV_PATH, dev_rows)
    if TEST_PATH.exists() or test_rows:
        _write_jsonl_atomic(TEST_PATH, test_rows)


def export_csv(csv_path: Path = DEFAULT_CSV_PATH, split: str = "all") -> int:
    """Export dataset rows to CSV for spreadsheet review."""
    rows = load_dataset_rows(split)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in CSV_COLUMNS})
    return len(rows)


def _parse_bool(raw: str | bool) -> bool:
    if isinstance(raw, bool):
        return raw
    return str(raw).strip().lower() in {"true", "1", "yes", "y"}


def import_csv_text(csv_text: str) -> dict[str, int]:
    """Import reviewed CSV text and update matching claim_ids in JSONL files."""
    all_rows = load_dataset_rows("all")
    by_id = {r["claim_id"]: r for r in all_rows}

    reader = csv.DictReader(csv_text.splitlines())
    updated = 0
    flipped = 0
    discarded_count = 0
    for rec in reader:
        cid = rec.get("claim_id", "").strip()
        if cid not in by_id:
            continue
        new_label = rec.get("label", "").strip().upper()
        if new_label not in VALID_LABELS:
            raise ValueError(f"Invalid label '{new_label}' for claim_id '{cid}'.")
        row = by_id[cid]
        is_discarded = _parse_bool(rec.get("discarded", ""))
        reviewed = _parse_bool(rec.get("human_reviewed", "")) or is_discarded or (new_label != row["label"])
        if not is_discarded and new_label != row.get("machine_label"):
            flipped += 1
        if is_discarded:
            discarded_count += 1
        row["label"] = new_label
        row["human_reviewed"] = reviewed
        row["discarded"] = is_discarded
        row["discard_reason"] = rec.get("discard_reason", "")
        row["review_note"] = rec.get("review_note", "")
        updated += 1

    save_dataset_rows(all_rows)
    reviewed_total = sum(1 for r in all_rows if r.get("human_reviewed"))
    return {
        "updated_rows": updated,
        "reviewed_total": reviewed_total,
        "total_rows": len(all_rows),
        "flipped_from_machine": flipped,
        "discarded": discarded_count,
    }


def import_csv(csv_path: Path = DEFAULT_CSV_PATH) -> dict[str, int]:
    """Import a reviewed CSV file back into dataset_dev.jsonl / dataset_test.jsonl."""
    return import_csv_text(csv_path.read_text(encoding="utf-8"))


def review_summary() -> dict[str, dict[str, int]]:
    """Compute README-ready review summary per split and overall."""
    summary: dict[str, dict[str, int]] = {}
    for split in ("dev", "test"):
        rows = load_dataset_rows(split)
        reviewed = sum(1 for r in rows if r.get("human_reviewed"))
        discarded = sum(1 for r in rows if r.get("discarded"))
        flipped = sum(
            1
            for r in rows
            if r.get("human_reviewed") and not r.get("discarded") and r.get("label") != r.get("machine_label")
        )
        summary[split] = {
            "total": len(rows),
            "reviewed": reviewed,
            "flipped": flipped,
            "discarded": discarded,
            "active": len(rows) - discarded,
        }

    summary["total"] = {
        key: summary["dev"][key] + summary["test"][key]
        for key in ("total", "reviewed", "flipped", "discarded", "active")
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export/import human label reviews for GroundCheck.")
    sub = parser.add_subparsers(dest="command", required=True)

    exp = sub.add_parser("export", help="Export claims to CSV.")
    exp.add_argument("--split", default="all", choices=["all", "dev", "test"])
    exp.add_argument("--out", default=str(DEFAULT_CSV_PATH))

    imp = sub.add_parser("import", help="Import reviewed CSV back to JSONL.")
    imp.add_argument("--csv", default=str(DEFAULT_CSV_PATH))

    sub.add_parser("stats", help="Print review completion counts.")
    sub.add_parser("summary", help="Print README-ready review summary per split.")

    args = parser.parse_args(argv)
    if args.command == "export":
        count = export_csv(Path(args.out), split=args.split)
        print(f"Exported {count} claims to {args.out}")
        return 0
    if args.command == "import":
        res = import_csv(Path(args.csv))
        print(json.dumps(res, indent=2))
        return 0
    if args.command in {"stats", "summary"}:
        print(json.dumps(review_summary(), indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
