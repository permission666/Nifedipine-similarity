#!/usr/bin/env python3
"""Compute the PCDS duration similarity score (S) by replicate.

Parameter names follow the manuscript nomenclature:

- D_y: yellow active-release duration (yellow end minus yellow onset).
- mean_D_y_R: mean D_y of the three valid sample-01 reference replicates.
- delta_D_y_j: absolute relative duration difference from mean_D_y_R (%).
- S: duration similarity score,
  50*log10(100/sqrt(1 + delta_D_y_j**2)).

A replicate is similar when S >= 50. A product is similar when at least two
of its three replicates are similar.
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
DEFAULT_DETAIL_NAME = "nifedipine_pcds_duration_similarity_score_by_replicate.csv"
DEFAULT_SUMMARY_NAME = "nifedipine_pcds_duration_similarity_vote_summary.csv"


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


def duration_similarity_score(absolute_relative_difference_percent: float) -> float:
    """Return manuscript score S from the absolute relative difference."""
    delta_d_y_j = absolute_relative_difference_percent
    return 50.0 * math.log10(100.0 / math.sqrt(1.0 + delta_d_y_j**2))


def compute_similarity(
    df: pd.DataFrame,
    *,
    metric: str,
    reference_id: str,
    score_threshold: float,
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

    mean_d_y_r = float(ref_values.mean())
    if not math.isfinite(mean_d_y_r) or mean_d_y_r == 0:
        raise ValueError(f"Invalid reference mean for {metric}: {mean_d_y_r}")

    test = work.loc[work["sample_id"] != reference_id].copy()
    test["reference_sample_id"] = reference_id
    test["reference_mean_yellow_active_release_duration_s"] = mean_d_y_r
    test["test_yellow_active_release_duration_s"] = test[metric].astype(float)
    test["absolute_relative_duration_difference_percent"] = (
        100.0
        * (test["test_yellow_active_release_duration_s"] - mean_d_y_r).abs()
        / mean_d_y_r
    )
    test["duration_similarity_score_S"] = test[
        "absolute_relative_duration_difference_percent"
    ].map(duration_similarity_score)
    test["replicate_similarity_judgment"] = test["duration_similarity_score_S"].ge(
        score_threshold
    ).map({True: "Similar", False: "Different"})
    test["duration_similarity_threshold_S"] = score_threshold

    detail_columns = [
        "sample_id",
        "sample_name",
        "replicate",
        "reference_sample_id",
        "reference_mean_yellow_active_release_duration_s",
        "test_yellow_active_release_duration_s",
        "absolute_relative_duration_difference_percent",
        "duration_similarity_score_S",
        "replicate_similarity_judgment",
        "duration_similarity_threshold_S",
    ]
    detail_columns = [column for column in detail_columns if column in test.columns]
    detail = test[detail_columns].sort_values(["sample_id", "replicate"])

    rows: list[dict[str, object]] = []
    for sample_id, group in detail.groupby("sample_id", sort=True):
        group = group.sort_values("replicate")
        row: dict[str, object] = {"sample_id": sample_id}
        if "sample_name" in group.columns:
            row["sample_name"] = group["sample_name"].iloc[0]
        similar_count = int((group["duration_similarity_score_S"] >= score_threshold).sum())
        row["similar_replicate_count"] = similar_count
        row["product_similarity_classification"] = (
            "Similar" if similar_count >= min_similar_replicates else "Different"
        )
        row["mean_duration_similarity_score_S"] = float(
            group["duration_similarity_score_S"].mean()
        )
        row["mean_test_yellow_active_release_duration_s"] = float(
            group["test_yellow_active_release_duration_s"].mean()
        )
        row["reference_mean_yellow_active_release_duration_s"] = mean_d_y_r
        row["duration_similarity_threshold_S"] = score_threshold
        row["min_similar_replicates"] = min_similar_replicates
        for rep in (1, 2, 3):
            match = group.loc[group["replicate"].astype(int) == rep]
            if match.empty:
                row[f"rep{rep}_yellow_active_release_duration_s"] = math.nan
                row[f"rep{rep}_absolute_relative_duration_difference_percent"] = math.nan
                row[f"rep{rep}_duration_similarity_score_S"] = math.nan
                row[f"rep{rep}_similarity_judgment"] = "Missing"
            else:
                current = match.iloc[0]
                row[f"rep{rep}_yellow_active_release_duration_s"] = float(
                    current["test_yellow_active_release_duration_s"]
                )
                row[f"rep{rep}_absolute_relative_duration_difference_percent"] = float(
                    current["absolute_relative_duration_difference_percent"]
                )
                row[f"rep{rep}_duration_similarity_score_S"] = float(
                    current["duration_similarity_score_S"]
                )
                row[f"rep{rep}_similarity_judgment"] = current[
                    "replicate_similarity_judgment"
                ]
        rows.append(row)

    summary = pd.DataFrame(rows).sort_values("sample_id")
    return detail, summary, mean_d_y_r


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input CSV/XLSX event table.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory.")
    parser.add_argument(
        "--metric",
        default="yellow_active_duration",
        help=(
            "Input column containing D_y, the yellow active-release duration. "
            "The analyzer stores this field as yellow_active_duration."
        ),
    )
    parser.add_argument("--reference-id", default="01", help="Reference sample id.")
    parser.add_argument(
        "--score-threshold",
        "--threshold",
        dest="score_threshold",
        type=float,
        default=50.0,
        help="Replicate-level duration similarity score (S) threshold.",
    )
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
    detail, summary, mean_d_y_r = compute_similarity(
        df,
        metric=args.metric,
        reference_id=reference_id,
        score_threshold=args.score_threshold,
        min_similar_replicates=args.min_similar_replicates,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = args.output_dir / DEFAULT_DETAIL_NAME
    summary_path = args.output_dir / DEFAULT_SUMMARY_NAME
    detail.to_csv(detail_path, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print(f"Reference {reference_id} mean D_y: {mean_d_y_r:.6f} s")
    print(f"Detail: {detail_path}")
    print(f"Summary: {summary_path}")
    print(
        summary[
            [
                "sample_id",
                "similar_replicate_count",
                "product_similarity_classification",
                "mean_duration_similarity_score_S",
            ]
        ].to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
