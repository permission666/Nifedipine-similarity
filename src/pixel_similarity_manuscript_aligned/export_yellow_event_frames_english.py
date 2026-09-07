#!/usr/bin/env python3
"""Export English yellow-event screenshots from stored PCDS event frames.

This utility does not run color detection or recalculate event times. It reads
the previously stored source-frame number and ROI for each replicate, retrieves
that exact frame from the original video, and exports only:

- yellow release onset
- yellow release end
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from analyze_3repeat_side import (
    chinese_font,
    crop,
    format_seconds,
    load_event_frame,
    number_or_none,
    resize_for_analysis,
    result_roi,
)


EVENTS = (
    (
        "yellow_release_onset",
        "yellow_release_start_time",
        "yellow_release_start_frame",
        "Yellow release onset",
    ),
    (
        "yellow_release_end",
        "yellow_release_end_time",
        "yellow_release_end_frame",
        "Yellow release end",
    ),
)


def time_slug(value: Any) -> str:
    number = number_or_none(value)
    if number is None:
        return ""
    if abs(number - round(number)) < 1e-6:
        return f"{int(round(number)):03d}"
    return format_seconds(number).replace(".", "p")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_jpeg(path: Path, image: Any, quality: int) -> None:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"Could not encode JPEG: {path}")
    encoded.tofile(str(path))


def add_english_title_bar(image_bgr: Any, label: str) -> Any:
    """Add a title outside the ROI so the scientific image is unobscured."""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    source = Image.fromarray(image_rgb)
    font = chinese_font(max(28, int(round(source.width * 0.025))))
    probe = ImageDraw.Draw(source)
    left, top, right, bottom = probe.textbbox((0, 0), label, font=font)
    text_width = right - left
    text_height = bottom - top
    padding_x = 20
    padding_y = 12
    bar_height = text_height + padding_y * 2
    if text_width + padding_x * 2 > source.width:
        raise ValueError(f"English title is wider than the output image: {label}")
    canvas = Image.new("RGB", (source.width, source.height + bar_height), (0, 0, 0))
    canvas.paste(source, (0, bar_height))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (padding_x - left, padding_y - top),
        label,
        font=font,
        fill=(255, 255, 255),
    )
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def export_frames(
    results_json: Path,
    output_dir: Path,
    *,
    max_width: int,
    jpeg_quality: int,
    overwrite: bool,
) -> list[dict[str, object]]:
    results = json.loads(results_json.read_text(encoding="utf-8"))
    if not isinstance(results, list):
        raise ValueError("The results JSON must contain a list of replicate records.")

    output_dir.mkdir(parents=True, exist_ok=True)
    existing = list(output_dir.glob("*.jpg"))
    if existing and not overwrite:
        raise FileExistsError(
            f"Output directory already contains {len(existing)} JPG files: {output_dir}. "
            "Use --overwrite to replace matching files."
        )

    rows: list[dict[str, object]] = []
    ordered_results = sorted(
        results,
        key=lambda row: (str(row.get("sample_id") or "").zfill(2), int(row.get("replicate") or 0)),
    )
    for result in ordered_results:
        sample_id = str(result.get("sample_id") or "").zfill(2)
        replicate = int(result.get("replicate") or 0)
        video_path = Path(str(result.get("input_path") or ""))
        roi = result_roi(result)
        if not video_path.is_file():
            raise FileNotFoundError(f"Source video not found for sample {sample_id}: {video_path}")
        if roi is None:
            raise ValueError(f"Missing or invalid ROI for sample {sample_id}, replicate {replicate}")

        for event_name, time_field, frame_field, display_name in EVENTS:
            event_time = number_or_none(result.get(time_field))
            source_frame = number_or_none(result.get(frame_field))
            if event_time is None or source_frame is None:
                raise ValueError(
                    f"Missing {event_name} time/frame for sample {sample_id}, replicate {replicate}"
                )

            frame = load_event_frame(video_path, result, frame_field, time_field)
            if frame is None:
                raise RuntimeError(
                    f"Could not retrieve source frame {source_frame:g} from {video_path}"
                )
            image = resize_for_analysis(crop(frame, roi), max_width)
            frame_number = int(round(source_frame))
            label = (
                f"Sample {sample_id} | Replicate {replicate} | {display_name} | "
                f"t = {format_seconds(event_time)} s | frame = {frame_number}"
            )
            marked = add_english_title_bar(image, label)
            output_name = (
                f"sample_{sample_id}_rep_{replicate:02d}_{event_name}_"
                f"t{time_slug(event_time)}s_frame{frame_number:06d}.jpg"
            )
            output_path = output_dir / output_name
            write_jpeg(output_path, marked, jpeg_quality)

            x, y, width, height = roi
            rows.append(
                {
                    "sample_id": sample_id,
                    "replicate": replicate,
                    "event": event_name,
                    "event_time_s": event_time,
                    "source_frame": frame_number,
                    "source_video_name": video_path.name,
                    "roi_x": x,
                    "roi_y": y,
                    "roi_width": width,
                    "roi_height": height,
                    "output_file": output_name,
                    "sha256": sha256(output_path),
                }
            )

    expected = len(results) * len(EVENTS)
    if len(rows) != expected:
        raise RuntimeError(f"Expected {expected} screenshots, exported {len(rows)}")

    manifest_path = output_dir / "yellow_event_frames_manifest.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--max-width",
        type=int,
        default=0,
        help="Maximum ROI width; use 0 (default) to retain the full 1280-pixel ROI.",
    )
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    rows = export_frames(
        args.results_json,
        args.output_dir,
        max_width=args.max_width,
        jpeg_quality=args.jpeg_quality,
        overwrite=args.overwrite,
    )
    print(f"Exported {len(rows)} stored yellow-event frames to: {args.output_dir}")
    print("No event detection or similarity analysis was rerun.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
