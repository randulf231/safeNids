"""Audit a labeled CSV dataset before preprocessing or model training."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class DatasetAudit:
    file: str
    rows: int
    columns: list[str]
    label_column: str
    label_counts: list[dict[str, int | str]]
    rows_with_missing_labels: int
    feature_missing_values: dict[str, int]
    duplicate_rows: int


def audit_csv(csv_path: str | Path, label_column: str) -> DatasetAudit:
    """Read a CSV and summarize its schema and data quality without modifying it."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file does not exist: {path}")
    if path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a CSV file, got: {path.suffix or '(no extension)'}")

    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"Dataset has no data rows: {path}")
    if label_column not in frame.columns:
        available = ", ".join(str(column) for column in frame.columns)
        raise ValueError(
            f"Label column {label_column!r} was not found. Available columns: {available}"
        )

    counts = frame[label_column].dropna().astype("string").value_counts().sort_index()
    feature_columns = [column for column in frame.columns if column != label_column]
    missing_values = {
        str(column): int(frame[column].isna().sum())
        for column in feature_columns
        if frame[column].isna().any()
    }

    return DatasetAudit(
        file=str(path.resolve()),
        rows=len(frame),
        columns=[str(column) for column in frame.columns],
        label_column=label_column,
        label_counts=[
            {"label": str(label), "count": int(count)}
            for label, count in counts.items()
        ],
        rows_with_missing_labels=int(frame[label_column].isna().sum()),
        feature_missing_values=missing_values,
        duplicate_rows=int(frame.duplicated().sum()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize a labeled CSV dataset without changing it."
    )
    parser.add_argument("csv_path", type=Path, help="Path to the dataset CSV")
    parser.add_argument(
        "--label-column",
        required=True,
        help="Column containing the target label",
    )
    args = parser.parse_args()

    try:
        report = audit_csv(args.csv_path, args.label_column)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        parser.error(str(exc))

    print(json.dumps(asdict(report), indent=2))


if __name__ == "__main__":
    main()
