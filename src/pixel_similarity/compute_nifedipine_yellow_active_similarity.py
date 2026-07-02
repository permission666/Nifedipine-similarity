#!/usr/bin/env python3
"""Compute nifedipine yellow-active-duration similarity by replicate.

Final rule used in the current analysis:
- The reference sample is 01.
- The reference value is the mean yellow_active_duration of all valid 01 replicates.
- Each test replicate is compared with that reference mean.
- A replicate is similar when f2 >= 50.
- A sample is similar when at least 2 of 3 replicates are similar.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd


DEFAULT_INPUT = Path(
    r"E:\2-对比成片\result"
    r"\nifedipine_3repeat_side_reddiff_01_16_height30_s55_area550_checked_20260602"
    r"\side_event_times.csv"
)
DEFAULT_OUTPUT_DIR = Path(r"E:\data 2\result\xbdp")
DEFAULT_DETAIL_NAME = "nifedipine_f2_yellow_active_duration_only_vs_01mean_by_replicate.csv"
DEFAULT_SUMMARY_NAME = "nifedipine_f2_yellow_active_duration_only_vs_01mean_vote_summary.csv"


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, dtype={"sample_id": str}, encoding="utf-8-sig")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path, dtype={"sample_id": str})
    raise ValueError(f"Unsupported file type: {suffix}. Use CSV, XLSX, or XLS.")


def validate_columns(df: pd.DataFrame, metric: str) -> None:
    required = {"sample_id", "replicate", metric}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def f2_from_relative_difference(d_percent: float) -> float:
    """Single-metric f2: 50*log10((1+d^2)^-0.5*100)."""
    return 50.0 * math.log10((1.0 + d_percent**2) ** -0.5 * 100.0)


def compute_similarity(
    df: pd.DataFrame,
    *,
    metric: str,
    reference_id: str,
    threshold: float,
    min_similar_replicates: int,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    validate_columns(df, metric)

    work = df.copy()
    work["sample_id"] = work["sample_id"].astype(str).str.zfill(2)
    work["replicate"] = pd.to_numeric(work["replicate"], errors="coerce").astype("Int64")
    work[metric] = pd.to_numeric(work[metric], errors="coerce")

    invalid = work[work["replicate"].isna() | work[metric].isna()]
    if not invalid.empty:
        bad_rows = ", ".join(str(i) for i in invalid.index.tolist()[:10])
        raise ValueError(f"Missing or non-numeric replicate/{metric} at row index: {bad_rows}")

    ref_values = work.loc[work["sample_id"] == reference_id, metric].dropna()
    if ref_values.empty:
        raise ValueError(f"No valid reference rows found for sample_id={reference_id}")

    reference_mean = float(ref_values.mean())
    if not math.isfinite(reference_mean) or reference_mean == 0:
        raise ValueError(f"Invalid reference mean for {metric}: {reference_mean}")

    test = work.loc[work["sample_id"] != reference_id].copy()
    test["reference_sample_id"] = reference_id
    test["reference_metric_mean_s"] = reference_mean
    test["test_metric_s"] = test[metric].astype(float)
    test["relative_difference_percent"] = (
        100.0 * (test["test_metric_s"] - reference_mean) / reference_mean
    )
    test["weighted_square_contribution"] = test["relative_difference_percent"] ** 2
    test["f2"] = test["relative_difference_percent"].map(f2_from_relative_difference)
    test["replicate_judgment"] = test["f2"].ge(threshold).map({True: "Similar", False: "Dissimilar"})
    test["threshold"] = threshold

    detail_columns = [
        "sample_id",
        "sample_name",
        "replicate",
        "reference_sample_id",
        "reference_metric_mean_s",
        "test_metric_s",
        "relative_difference_percent",
        "weighted_square_contribution",
        "f2",
        "replicate_judgment",
        "threshold",
    ]
    detail_columns = [column for column in detail_columns if column in test.columns]
    detail = test[detail_columns].sort_values(["sample_id", "replicate"])

    rows: list[dict[str, object]] = []
    for sample_id, group in detail.groupby("sample_id", sort=True):
        group = group.sort_values("replicate")
        row: dict[str, object] = {"sample_id": sample_id}
        if "sample_name" in group.columns:
            row["sample_name"] = group["sample_name"].iloc[0]
        similar_count = int((group["f2"] >= threshold).sum())
        row["similarity_grade"] = similar_count
        row["final_judgment"] = "Similar" if similar_count >= min_similar_replicates else "Dissimilar"
        row["mean_f2"] = float(group["f2"].mean())
        row["mean_test_metric_s"] = float(group["test_metric_s"].mean())
        row["reference_metric_mean_s"] = reference_mean
        row["threshold"] = threshold
        row["min_similar_replicates"] = min_similar_replicates
        for rep in (1, 2, 3):
            match = group.loc[group["replicate"].astype(int) == rep]
            if match.empty:
                row[f"rep{rep}_metric_s"] = math.nan
                row[f"rep{rep}_d_percent"] = math.nan
                row[f"rep{rep}_f2"] = math.nan
                row[f"rep{rep}_judgment"] = "Missing"
            else:
                current = match.iloc[0]
                row[f"rep{rep}_metric_s"] = float(current["test_metric_s"])
                row[f"rep{rep}_d_percent"] = float(current["relative_difference_percent"])
                row[f"rep{rep}_f2"] = float(current["f2"])
                row[f"rep{rep}_judgment"] = current["replicate_judgment"]
        rows.append(row)

    summary = pd.DataFrame(rows).sort_values("sample_id")
    return detail, summary, reference_mean


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input CSV/XLSX event table.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory.")
    parser.add_argument("--metric", default="yellow_active_duration", help="Metric column to compare.")
    parser.add_argument("--reference-id", default="01", help="Reference sample id.")
    parser.add_argument("--threshold", type=float, default=50.0, help="Replicate f2 threshold.")
    parser.add_argument(
        "--min-similar-replicates",
        type=int,
        default=2,
        help="Minimum similar replicate count for final sample similarity.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    df = read_table(args.input)
    reference_id = str(args.reference_id).zfill(2)
    detail, summary, reference_mean = compute_similarity(
        df,
        metric=args.metric,
        reference_id=reference_id,
        threshold=args.threshold,
        min_similar_replicates=args.min_similar_replicates,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = args.output_dir / DEFAULT_DETAIL_NAME
    summary_path = args.output_dir / DEFAULT_SUMMARY_NAME
    detail.to_csv(detail_path, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print(f"Reference {reference_id} {args.metric} mean: {reference_mean:.6f} s")
    print(f"Detail: {detail_path}")
    print(f"Summary: {summary_path}")
    print(summary[["sample_id", "similarity_grade", "final_judgment", "mean_f2"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
