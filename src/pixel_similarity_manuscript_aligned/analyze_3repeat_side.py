#!/usr/bin/env python3
"""Analyze 16 nifedipine 3-repeat videos using Side view only.

Each source video is one sample. The frame layout is:

- three replicate columns
- Side camera in the top half
- Top camera in the bottom half, ignored here

The script writes two primary tables:

- side_event_times.csv: event times by sample and replicate
- side_average_delta_vs_01.csv: per-sample averages and deltas vs sample 01
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

try:
    import cv2
    import numpy as np
except ImportError as exc:
    raise SystemExit("This analyzer requires opencv-python and numpy.") from exc

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = None
    ImageDraw = None
    ImageFont = None


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v", ".mpg", ".mpeg"}

EVENT_FIELDS = [
    "yellow_release_start_time",
    "red_first_time",
    "yellow_release_end_time",
    "yellow_release_duration",
    "yellow_active_duration",
]
EVENT_SCREENSHOTS = [
    ("yellow_release_start", "yellow_release_start_time", "yellow_release_start_frame", "黄色喷出"),
    ("yellow_release_end", "yellow_release_end_time", "yellow_release_end_frame", "黄色结束"),
    ("red_first", "red_first_time", "red_first_frame", "红色喷出"),
]


@dataclass(frozen=True)
class RegionSpec:
    sample_id: str
    sample_name: str
    replicate: int
    region_id: str
    roi: tuple[int, int, int, int]


@dataclass(frozen=True)
class FrameRecord:
    index: int
    source_frame: int
    time: float
    yellow_fraction: float
    red_fraction: float


@dataclass
class RegionData:
    region: RegionSpec
    records: list[FrameRecord]


@dataclass(frozen=True)
class RedDiffDetection:
    record_index: int | None
    background_start_time: float | None
    background_end_time: float | None
    background_frame_count: int
    new_fraction: float | None
    component_area: int | None
    component_bbox: tuple[int, int, int, int] | None


def natural_key(value: str) -> list[Any]:
    parts = re.split(r"(\d+(?:\.\d+)?)", value)
    key: list[Any] = []
    for part in parts:
        if not part:
            continue
        try:
            key.append((0, float(part)))
        except ValueError:
            key.append((1, part.casefold()))
    return key


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^\w.-]+", "_", value, flags=re.UNICODE)
    return cleaned.strip("_")[:120] or "video"


def sample_id_from_path(path: Path) -> str | None:
    match = re.match(r"^\s*(\d{1,2})(?:[-_\s]|$)", path.stem)
    if not match:
        return None
    return f"{int(match.group(1)):02d}"


def parse_sample_ids(value: str) -> set[str]:
    sample_ids: set[str] = set()
    for chunk in value.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            start_text, end_text = chunk.split("-", 1)
            start = int(start_text)
            end = int(end_text)
            if start > end:
                start, end = end, start
            sample_ids.update(f"{item:02d}" for item in range(start, end + 1))
        else:
            sample_ids.add(f"{int(chunk):02d}")
    return sample_ids


def discover_videos(input_path: Path, include_non_video: bool = False, sample_ids: set[str] | None = None) -> list[Path]:
    if input_path.is_file():
        video_sample_id = sample_id_from_path(input_path)
        if sample_ids and video_sample_id not in sample_ids:
            return []
        return [input_path]
    videos = []
    for path in input_path.iterdir():
        if not path.is_file():
            continue
        if path.suffix.lower() not in VIDEO_EXTS and not include_non_video:
            continue
        video_sample_id = sample_id_from_path(path)
        if video_sample_id is None:
            continue
        if sample_ids and video_sample_id not in sample_ids:
            continue
        videos.append(path)
    return sorted(videos, key=lambda path: natural_key(path.name))


def parse_possible_number(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return value
        if number.is_integer():
            return int(number)
        return number
    return value


def load_existing_side_results(path: Path, sample_ids: set[str] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for raw_row in reader:
            if str(raw_row.get("camera") or "").casefold() != "side":
                continue
            sample_id = str(raw_row.get("sample_id") or "").zfill(2)
            if sample_ids and sample_id not in sample_ids:
                continue
            row = {key: parse_possible_number(value) for key, value in raw_row.items()}
            row["sample_id"] = sample_id
            row["camera"] = "side"
            rows.append(row)
    return sorted(rows, key=lambda row: (natural_key(str(row.get("sample_id", ""))), int(row.get("replicate") or 0)))


def parse_hue_ranges(value: str) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for chunk in value.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if ":" in chunk:
            start_text, end_text = chunk.split(":", 1)
        elif "-" in chunk:
            start_text, end_text = chunk.split("-", 1)
        else:
            start_text = end_text = chunk
        start = max(0, min(179, int(float(start_text))))
        end = max(0, min(179, int(float(end_text))))
        ranges.append((start, end))
    if not ranges:
        raise ValueError("At least one hue range is required.")
    return ranges


def validate_fraction_range(start: float, end: float, label: str) -> None:
    if not math.isfinite(start) or not math.isfinite(end):
        raise ValueError(f"{label} must be finite.")
    if start < 0.0 or end > 1.0 or start >= end:
        raise ValueError(f"{label} must satisfy 0 <= start < end <= 1.")


def clamp_roi(x: int, y: int, w: int, h: int, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    x = max(0, min(frame_w - 1, x))
    y = max(0, min(frame_h - 1, y))
    right = max(x + 1, min(frame_w, x + w))
    bottom = max(y + 1, min(frame_h, y + h))
    return (x, y, right - x, bottom - y)


def build_side_regions(video_path: Path, width: int, height: int, args: argparse.Namespace) -> list[RegionSpec]:
    sample_id = sample_id_from_path(video_path) or "00"
    sample_name = video_path.stem
    side_top = int(round(height * args.side_y_start))
    side_bottom = int(round(height * args.side_y_end))
    side_height = max(1, side_bottom - side_top)
    column_width = width / float(args.replicates)
    regions: list[RegionSpec] = []
    for idx in range(args.replicates):
        left = int(round(idx * column_width))
        right = int(round((idx + 1) * column_width))
        col_width = max(1, right - left)
        margin_x = int(round(col_width * args.replicate_margin_x))
        margin_top = int(round(side_height * args.side_margin_top))
        margin_bottom = int(round(side_height * args.side_margin_bottom))
        roi = clamp_roi(
            left + margin_x,
            side_top + margin_top,
            col_width - 2 * margin_x,
            side_height - margin_top - margin_bottom,
            width,
            height,
        )
        replicate = idx + 1
        regions.append(
            RegionSpec(
                sample_id=sample_id,
                sample_name=sample_name,
                replicate=replicate,
                region_id=f"side_r{replicate}",
                roi=roi,
            )
        )
    return regions


def crop(frame: np.ndarray, roi: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = roi
    return frame[y : y + h, x : x + w]


def resize_for_analysis(frame: np.ndarray, max_width: int) -> np.ndarray:
    if max_width <= 0:
        return frame
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    scale = max_width / float(width)
    return cv2.resize(frame, (max_width, max(1, int(round(height * scale)))), interpolation=cv2.INTER_AREA)


def hue_mask(hsv: np.ndarray, ranges: list[tuple[int, int]], min_s: int, min_v: int) -> np.ndarray:
    h, s, v = cv2.split(hsv)
    combined = np.zeros(h.shape, dtype=np.uint8)
    for start, end in ranges:
        if start <= end:
            current = (h >= start) & (h <= end)
        else:
            current = (h >= start) | (h <= end)
        combined = np.maximum(combined, current.astype(np.uint8) * 255)
    sv = ((s >= min_s) & (v >= min_v)).astype(np.uint8) * 255
    return cv2.bitwise_and(combined, sv)


def clean_mask(mask: np.ndarray, min_area: int, open_size: int) -> np.ndarray:
    if open_size > 1:
        if open_size % 2 == 0:
            open_size += 1
        kernel = np.ones((open_size, open_size), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    if min_area <= 1:
        return mask
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)
    for label in range(1, count):
        if int(stats[label, cv2.CC_STAT_AREA]) >= min_area:
            cleaned[labels == label] = 255
    return cleaned


def color_fractions(frame: np.ndarray, args: argparse.Namespace) -> tuple[float, float, np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    yellow = hue_mask(hsv, args.yellow_ranges, args.yellow_min_s, args.yellow_min_v)
    red = hue_mask(hsv, args.red_ranges, args.red_min_s, args.red_min_v)
    yellow = clean_mask(yellow, args.min_component_area, args.mask_open)
    red = clean_mask(red, args.min_component_area, args.mask_open)
    denominator = max(1, frame.shape[0] * frame.shape[1])
    return (
        float(np.count_nonzero(yellow)) / denominator,
        float(np.count_nonzero(red)) / denominator,
        yellow,
        red,
    )


def iter_sampled_frames(video_path: Path, args: argparse.Namespace) -> Iterable[tuple[int, int, float, np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    stride = max(1, int(round(fps * args.sample_every_seconds)))
    analyzed_index = 0
    source_frame = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if source_frame % stride == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            msec = cap.get(cv2.CAP_PROP_POS_MSEC)
            time = msec / 1000.0 if msec and math.isfinite(msec) else source_frame / fps
            yield analyzed_index, source_frame, time, frame
            analyzed_index += 1
            if args.max_frames and analyzed_index >= args.max_frames:
                break
        source_frame += 1
    cap.release()


def collect_video_data(video_path: Path, args: argparse.Namespace) -> tuple[list[RegionData], dict[str, Any]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    regions = build_side_regions(video_path, width, height, args)
    data_by_region = {region.region_id: RegionData(region=region, records=[]) for region in regions}
    for index, source_frame, time, frame in iter_sampled_frames(video_path, args):
        for region in regions:
            analysis_frame = resize_for_analysis(crop(frame, region.roi), args.max_analysis_width)
            yellow_fraction, red_fraction, _yellow, _red = color_fractions(analysis_frame, args)
            data_by_region[region.region_id].records.append(
                FrameRecord(
                    index=index,
                    source_frame=source_frame,
                    time=time,
                    yellow_fraction=yellow_fraction,
                    red_fraction=red_fraction,
                )
            )
    metadata = {
        "video_width": width,
        "video_height": height,
        "video_fps": fps,
        "video_frame_count": frame_count,
        "video_duration": frame_count / fps if fps else None,
    }
    return [data_by_region[region.region_id] for region in regions], metadata


def median(values: list[float]) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    mid = len(values) // 2
    if len(values) % 2:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2.0


def threshold_from_baseline(baseline: float, min_delta: float, relative_increase: float) -> float:
    return max(baseline + min_delta, baseline * (1.0 + relative_increase))


def find_start(
    records: list[FrameRecord],
    attr: str,
    threshold: float,
    consecutive: int,
    min_time: float = 0.0,
) -> int | None:
    run = 0
    for idx, record in enumerate(records):
        if record.time < min_time:
            run = 0
            continue
        if getattr(record, attr) >= threshold:
            run += 1
            if run >= consecutive:
                return idx - consecutive + 1
        else:
            run = 0
    return None


def find_end(records: list[FrameRecord], attr: str, threshold: float, start_idx: int, consecutive_below: int) -> int | None:
    last_active: int | None = None
    below_run = 0
    for idx in range(start_idx, len(records)):
        active = getattr(records[idx], attr) >= threshold
        if active:
            last_active = idx
            below_run = 0
        else:
            below_run += 1
            if below_run >= consecutive_below and last_active is not None:
                return last_active
    return last_active


def object_mask(frame: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mask = (gray >= args.red_diff_object_min_v).astype(np.uint8) * 255
    return clean_mask(mask, args.red_diff_min_component_area, args.mask_open)


def dilate_mask(mask: np.ndarray, pixels: int) -> np.ndarray:
    if pixels <= 0:
        return mask
    size = max(3, pixels * 2 + 1)
    kernel = np.ones((size, size), dtype=np.uint8)
    return cv2.dilate(mask, kernel, iterations=1)


def mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    points = cv2.findNonZero(mask)
    if points is None:
        return None
    x, y, w, h = cv2.boundingRect(points)
    return (x, y, w, h)


def component_passes_red_diff_shape(
    bbox: tuple[int, int, int, int],
    area: int,
    object_bbox: tuple[int, int, int, int] | None,
    args: argparse.Namespace,
) -> bool:
    if area < args.red_diff_min_component_area:
        return False
    x, y, w, h = bbox
    tall_enough = h >= args.red_diff_min_component_height
    if args.red_diff_shape_check == "height":
        return tall_enough
    if object_bbox is None:
        return tall_enough
    obj_x, obj_y, obj_w, obj_h = object_bbox
    margin = args.red_diff_protrusion_margin_pixels
    top_out = y <= obj_y + margin
    left_out = x <= obj_x - margin
    right_out = x + w >= obj_x + obj_w + margin
    return tall_enough and (top_out or left_out or right_out)


def red_diff_hit(
    frame: np.ndarray,
    background_red: np.ndarray,
    background_object: np.ndarray,
    shape_reference_bbox: tuple[int, int, int, int] | None,
    args: argparse.Namespace,
) -> tuple[bool, float, int | None, tuple[int, int, int, int] | None]:
    _yellow_fraction, _red_fraction, _yellow_mask, red_mask = color_fractions(frame, args)
    protected_red = dilate_mask(background_red, args.red_diff_background_red_dilate_pixels)
    new_red = cv2.bitwise_and(red_mask, cv2.bitwise_not(protected_red))
    if args.red_diff_require_outside_object:
        protected_object = dilate_mask(background_object, args.red_diff_background_object_dilate_pixels)
        new_red = cv2.bitwise_and(new_red, cv2.bitwise_not(protected_object))
    new_red = clean_mask(new_red, args.red_diff_min_component_area, args.mask_open)
    denominator = max(1, frame.shape[0] * frame.shape[1])
    new_fraction = float(np.count_nonzero(new_red)) / denominator
    if new_fraction < args.red_diff_min_new_fraction:
        return False, new_fraction, None, None

    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(new_red, connectivity=8)
    best_area: int | None = None
    best_bbox: tuple[int, int, int, int] | None = None
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        bbox = (
            int(stats[label, cv2.CC_STAT_LEFT]),
            int(stats[label, cv2.CC_STAT_TOP]),
            int(stats[label, cv2.CC_STAT_WIDTH]),
            int(stats[label, cv2.CC_STAT_HEIGHT]),
        )
        if not component_passes_red_diff_shape(bbox, area, shape_reference_bbox, args):
            continue
        if best_area is None or area > best_area:
            best_area = area
            best_bbox = bbox
    return best_area is not None, new_fraction, best_area, best_bbox


def find_red_diff_start(
    video_path: Path,
    region: RegionSpec,
    records: list[FrameRecord],
    yellow_start_idx: int | None,
    args: argparse.Namespace,
) -> RedDiffDetection:
    if yellow_start_idx is None:
        return RedDiffDetection(None, None, None, 0, None, None, None)

    yellow_start_time = records[yellow_start_idx].time
    background_start = yellow_start_time + args.red_diff_background_delay_seconds
    background_end = background_start + args.red_diff_background_window_seconds
    detection_start = max(
        args.red_detection_start_seconds,
        yellow_start_time + args.red_after_yellow_delay_seconds,
        background_end,
    )

    background_red: np.ndarray | None = None
    background_object: np.ndarray | None = None
    background_frame_count = 0
    record_by_frame = {record.source_frame: idx for idx, record in enumerate(records)}
    run = 0
    run_start: tuple[int, float, int | None, tuple[int, int, int, int] | None] | None = None

    for _index, source_frame, time, frame in iter_sampled_frames(video_path, args):
        record_idx = record_by_frame.get(source_frame)
        if record_idx is None:
            continue
        analysis_frame = resize_for_analysis(crop(frame, region.roi), args.max_analysis_width)
        if background_start <= time <= background_end:
            _yellow_fraction, _red_fraction, _yellow_mask, red_mask = color_fractions(analysis_frame, args)
            current_object = object_mask(analysis_frame, args)
            background_red = red_mask if background_red is None else cv2.bitwise_or(background_red, red_mask)
            background_object = (
                current_object
                if background_object is None
                else cv2.bitwise_or(background_object, current_object)
            )
            background_frame_count += 1
            continue
        if time < detection_start:
            continue
        if background_red is None or background_object is None:
            _yellow_fraction, _red_fraction, _yellow_mask, red_mask = color_fractions(analysis_frame, args)
            background_red = red_mask.copy()
            background_object = object_mask(analysis_frame, args)
            background_frame_count = 1
            continue

        shape_reference_bbox = mask_bbox(background_red)
        hit, new_fraction, component_area, component_bbox = red_diff_hit(
            analysis_frame,
            background_red,
            background_object,
            shape_reference_bbox,
            args,
        )
        if hit:
            run += 1
            if run == 1:
                run_start = (record_idx, new_fraction, component_area, component_bbox)
            if run >= args.consecutive and run_start is not None:
                return RedDiffDetection(
                    run_start[0],
                    background_start,
                    background_end,
                    background_frame_count,
                    run_start[1],
                    run_start[2],
                    run_start[3],
                )
        else:
            run = 0
            run_start = None

    return RedDiffDetection(None, background_start, background_end, background_frame_count, None, None, None)


def analyze_region(video_path: Path, data: RegionData, metadata: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    records = data.records
    region = data.region
    warnings: list[str] = []
    base = {
        "sample_id": region.sample_id,
        "sample_name": region.sample_name,
        "input_path": str(video_path),
        "media_type": "video",
        "region_id": region.region_id,
        "camera": "side",
        "replicate": region.replicate,
        "roi_x": region.roi[0],
        "roi_y": region.roi[1],
        "roi_w": region.roi[2],
        "roi_h": region.roi[3],
        **metadata,
        "time_unit": "source_time",
    }
    if not records:
        return {
            **base,
            "frame_count_analyzed": 0,
            "first_time": None,
            "last_time": None,
            "yellow_baseline_fraction": None,
            "yellow_threshold_fraction": None,
            "red_baseline_fraction": None,
            "red_threshold_fraction": None,
            "red_detection_mode": args.red_detection_mode,
            "red_diff_background_start_time": None,
            "red_diff_background_end_time": None,
            "red_diff_background_frame_count": 0,
            "red_diff_new_fraction_at_detection": None,
            "red_diff_component_area_at_detection": None,
            "red_diff_component_bbox_at_detection": None,
            "yellow_release_start_time": None,
            "yellow_release_start_frame": None,
            "red_first_time": None,
            "red_first_frame": None,
            "yellow_release_end_time": None,
            "yellow_release_end_frame": None,
            "yellow_active_duration": None,
            "yellow_release_duration": None,
            "yellow_release_duration_basis": "",
            "status": "error",
            "warnings": "No frames were analyzed.",
        }

    first_time = records[0].time
    baseline_records = [record for record in records if record.time <= first_time + args.baseline_seconds]
    if len(baseline_records) < max(1, args.baseline_min_frames):
        baseline_records = records[: max(1, min(args.baseline_min_frames, len(records)))]
    baseline_yellow = median([record.yellow_fraction for record in baseline_records])
    baseline_red = median([record.red_fraction for record in baseline_records])
    yellow_threshold = threshold_from_baseline(baseline_yellow, args.yellow_min_delta_fraction, args.relative_increase)
    red_threshold = threshold_from_baseline(baseline_red, args.red_min_delta_fraction, args.relative_increase)

    yellow_start_idx = find_start(
        records,
        "yellow_fraction",
        yellow_threshold,
        args.consecutive,
        min_time=args.yellow_detection_start_seconds,
    )
    red_diff_detection = RedDiffDetection(None, None, None, 0, None, None, None)
    if args.red_detection_mode == "diff":
        red_diff_detection = find_red_diff_start(video_path, region, records, yellow_start_idx, args)
        red_start_idx = red_diff_detection.record_index
    else:
        red_min_time = args.red_detection_start_seconds
        if args.red_after_yellow and yellow_start_idx is not None:
            red_min_time = max(red_min_time, records[yellow_start_idx].time + args.red_after_yellow_delay_seconds)
        red_start_idx = find_start(
            records,
            "red_fraction",
            red_threshold,
            args.consecutive,
            min_time=red_min_time,
        )
    yellow_end_idx = (
        find_end(records, "yellow_fraction", yellow_threshold, yellow_start_idx, args.consecutive_below)
        if yellow_start_idx is not None
        else None
    )

    status = "ok"
    if yellow_start_idx is None:
        warnings.append("Yellow release start not detected.")
        status = "warning"
    if red_start_idx is None:
        warnings.append("Red first appearance not detected.")
        status = "warning"

    yellow_start_time = records[yellow_start_idx].time if yellow_start_idx is not None else None
    red_start_time = records[red_start_idx].time if red_start_idx is not None else None
    yellow_end_time = records[yellow_end_idx].time if yellow_end_idx is not None else None
    yellow_active_duration = (
        yellow_end_time - yellow_start_time
        if yellow_start_time is not None and yellow_end_time is not None and yellow_end_time >= yellow_start_time
        else None
    )
    if yellow_start_time is not None and red_start_time is not None and red_start_time >= yellow_start_time:
        yellow_release_duration = red_start_time - yellow_start_time
        duration_basis = "yellow_start_to_red_first"
    elif yellow_active_duration is not None:
        yellow_release_duration = yellow_active_duration
        duration_basis = "yellow_active_window_red_missing"
    else:
        yellow_release_duration = None
        duration_basis = ""

    return {
        **base,
        "frame_count_analyzed": len(records),
        "first_time": records[0].time,
        "last_time": records[-1].time,
        "yellow_baseline_fraction": baseline_yellow,
        "yellow_threshold_fraction": yellow_threshold,
        "red_baseline_fraction": baseline_red,
        "red_threshold_fraction": red_threshold,
        "red_detection_mode": args.red_detection_mode,
        "red_diff_background_start_time": red_diff_detection.background_start_time,
        "red_diff_background_end_time": red_diff_detection.background_end_time,
        "red_diff_background_frame_count": red_diff_detection.background_frame_count,
        "red_diff_new_fraction_at_detection": red_diff_detection.new_fraction,
        "red_diff_component_area_at_detection": red_diff_detection.component_area,
        "red_diff_component_bbox_at_detection": (
            ",".join(str(value) for value in red_diff_detection.component_bbox)
            if red_diff_detection.component_bbox is not None
            else None
        ),
        "yellow_release_start_time": yellow_start_time,
        "yellow_release_start_frame": records[yellow_start_idx].source_frame if yellow_start_idx is not None else None,
        "red_first_time": red_start_time,
        "red_first_frame": records[red_start_idx].source_frame if red_start_idx is not None else None,
        "yellow_release_end_time": yellow_end_time,
        "yellow_release_end_frame": records[yellow_end_idx].source_frame if yellow_end_idx is not None else None,
        "yellow_active_duration": yellow_active_duration,
        "yellow_release_duration": yellow_release_duration,
        "yellow_release_duration_basis": duration_basis,
        "status": status,
        "warnings": "; ".join(warnings),
    }


def number_or_none(value: Any) -> float | None:
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
        if math.isfinite(number):
            return number
    return None


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / float(len(values))


def sample_sd(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    value_mean = sum(values) / float(len(values))
    variance = sum((value - value_mean) ** 2 for value in values) / float(len(values) - 1)
    return math.sqrt(variance)


def blank_none(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return f"{value:.6g}"
    return value


def detailed_fields() -> list[str]:
    return [
        "sample_id",
        "sample_name",
        "input_path",
        "media_type",
        "region_id",
        "camera",
        "replicate",
        "roi_x",
        "roi_y",
        "roi_w",
        "roi_h",
        "video_width",
        "video_height",
        "video_fps",
        "video_frame_count",
        "video_duration",
        "frame_count_analyzed",
        "first_time",
        "last_time",
        "time_unit",
        "yellow_baseline_fraction",
        "yellow_threshold_fraction",
        "red_baseline_fraction",
        "red_threshold_fraction",
        "red_detection_mode",
        "red_diff_background_start_time",
        "red_diff_background_end_time",
        "red_diff_background_frame_count",
        "red_diff_new_fraction_at_detection",
        "red_diff_component_area_at_detection",
        "red_diff_component_bbox_at_detection",
        "yellow_release_start_time",
        "yellow_release_start_frame",
        "red_first_time",
        "red_first_frame",
        "yellow_release_end_time",
        "yellow_release_end_frame",
        "yellow_active_duration",
        "yellow_release_duration",
        "yellow_release_duration_basis",
        "status",
        "warnings",
    ]


def event_time_fields() -> list[str]:
    return [
        "sample_id",
        "sample_name",
        "replicate",
        "region_id",
        "yellow_release_start_time",
        "red_first_time",
        "yellow_release_end_time",
        "yellow_release_duration",
        "yellow_active_duration",
        "status",
        "warnings",
    ]


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: blank_none(row.get(field)) for field in fields})


def build_event_times(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for result in sorted(results, key=lambda row: (natural_key(str(row.get("sample_id", ""))), int(row.get("replicate", 0)))):
        rows.append({field: result.get(field) for field in event_time_fields()})
    return rows


def build_average_delta_table(results: list[dict[str, Any]], reference_sample_id: str = "01") -> list[dict[str, Any]]:
    by_sample: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        by_sample.setdefault(str(result.get("sample_id")), []).append(result)

    reference_rows = by_sample.get(reference_sample_id, [])
    reference_means: dict[str, float | None] = {}
    for field in EVENT_FIELDS:
        reference_values = [value for row in reference_rows if (value := number_or_none(row.get(field))) is not None]
        reference_means[field] = mean(reference_values)

    rows: list[dict[str, Any]] = []
    for sample_id, sample_rows in sorted(by_sample.items(), key=lambda item: natural_key(item[0])):
        sample_name = str(sample_rows[0].get("sample_name") or "")
        warnings = sorted(
            {
                warning.strip()
                for item in sample_rows
                for warning in str(item.get("warnings") or "").split(";")
                if warning.strip()
            }
        )
        row: dict[str, Any] = {
            "sample_id": sample_id,
            "sample_name": sample_name,
            "reference_sample_id": reference_sample_id,
            "is_reference": sample_id == reference_sample_id,
            "replicate_count": len(sample_rows),
            "status": "ok" if all(item.get("status") == "ok" for item in sample_rows) else "warning",
            "warnings": "; ".join(warnings),
        }
        for field in EVENT_FIELDS:
            values = [value for item in sample_rows if (value := number_or_none(item.get(field))) is not None]
            field_mean = mean(values)
            ref_mean = reference_means.get(field)
            row[f"{field}_n"] = len(values)
            row[f"{field}_mean"] = field_mean
            row[f"{field}_sd"] = sample_sd(values)
            row[f"{field}_sample_01_mean"] = ref_mean
            row[f"{field}_delta_vs_01_mean"] = (
                field_mean - ref_mean if field_mean is not None and ref_mean is not None else None
            )
            row[f"{field}_ratio_vs_01_mean"] = (
                field_mean / ref_mean
                if field_mean is not None and ref_mean not in (None, 0)
                else None
            )
        rows.append(row)
    return rows


def average_delta_fields() -> list[str]:
    fields = [
        "sample_id",
        "sample_name",
        "reference_sample_id",
        "is_reference",
        "replicate_count",
        "status",
        "warnings",
    ]
    for field in EVENT_FIELDS:
        fields.extend(
            [
                f"{field}_n",
                f"{field}_mean",
                f"{field}_sd",
                f"{field}_sample_01_mean",
                f"{field}_delta_vs_01_mean",
                f"{field}_ratio_vs_01_mean",
            ]
        )
    return fields


def write_markdown_summary(output_dir: Path, event_rows: list[dict[str, Any]], delta_rows: list[dict[str, Any]]) -> None:
    event_fields = event_time_fields()
    compact_delta_fields = [
        "sample_id",
        "sample_name",
        "yellow_release_start_time_mean",
        "yellow_release_start_time_delta_vs_01_mean",
        "red_first_time_mean",
        "red_first_time_delta_vs_01_mean",
        "yellow_release_duration_mean",
        "yellow_release_duration_delta_vs_01_mean",
        "yellow_active_duration_mean",
        "yellow_active_duration_delta_vs_01_mean",
        "status",
    ]
    lines = ["# Side-Only 3-Repeat Analysis", "", "All times are source video seconds.", "", "## Event Times", ""]
    append_markdown_table(lines, event_fields, event_rows)
    lines.extend(["", "## Average Delta Vs Sample 01", ""])
    append_markdown_table(lines, compact_delta_fields, delta_rows)
    (output_dir / "side_summary_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def markdown_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return f"{value:.2f}"
    return str(value).replace("|", "\\|")


def append_markdown_table(lines: list[str], fields: list[str], rows: list[dict[str, Any]]) -> None:
    lines.append("| " + " | ".join(fields) + " |")
    lines.append("| " + " | ".join("---" for _field in fields) + " |")
    for row in rows:
        lines.append("| " + " | ".join(markdown_value(row.get(field)) for field in fields) + " |")


def write_timeseries(output_dir: Path, video_path: Path, all_data: list[RegionData]) -> None:
    trace_dir = output_dir / "timeseries"
    trace_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "sample_id",
        "sample_name",
        "video_name",
        "region_id",
        "camera",
        "replicate",
        "index",
        "source_frame",
        "time",
        "yellow_fraction",
        "red_fraction",
    ]
    path = trace_dir / f"{safe_name(video_path.stem)}_side_timeseries.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for data in all_data:
            for record in data.records:
                writer.writerow(
                    {
                        "sample_id": data.region.sample_id,
                        "sample_name": data.region.sample_name,
                        "video_name": video_path.name,
                        "region_id": data.region.region_id,
                        "camera": "side",
                        "replicate": data.region.replicate,
                        **record.__dict__,
                    }
                )


def load_frame(video_path: Path, source_frame: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, source_frame)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def load_event_frame(video_path: Path, result: dict[str, Any], frame_field: str, time_field: str) -> np.ndarray | None:
    frame_value = number_or_none(result.get(frame_field))
    if frame_value is not None:
        return load_frame(video_path, int(round(frame_value)))
    time_value = number_or_none(result.get(time_field))
    if time_value is None:
        return None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, float(time_value) * 1000.0)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def result_roi(result: dict[str, Any]) -> tuple[int, int, int, int] | None:
    values = [number_or_none(result.get(field)) for field in ("roi_x", "roi_y", "roi_w", "roi_h")]
    if any(value is None for value in values):
        return None
    x, y, w, h = (int(round(value or 0)) for value in values)
    if w <= 0 or h <= 0:
        return None
    return (x, y, w, h)


def format_seconds(value: Any) -> str:
    number = number_or_none(value)
    if number is None:
        return ""
    if abs(number - round(number)) < 1e-6:
        return str(int(round(number)))
    return f"{number:.2f}".rstrip("0").rstrip(".")


def chinese_font(size: int = 30) -> Any:
    if ImageFont is None:
        return None
    for font_path in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if Path(font_path).exists():
            try:
                return ImageFont.truetype(font_path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def annotate_event_image(image_bgr: np.ndarray, label: str) -> np.ndarray:
    if Image is None or ImageDraw is None:
        marked = image_bgr.copy()
        cv2.putText(marked, label.encode("ascii", "ignore").decode("ascii")[:90], (20, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(marked, label.encode("ascii", "ignore").decode("ascii")[:90], (20, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 1, cv2.LINE_AA)
        return marked

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)
    draw = ImageDraw.Draw(pil_image)
    font = chinese_font(max(24, int(round(min(image_bgr.shape[:2]) * 0.055))))
    padding = 12
    try:
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        text_w = right - left
        text_h = bottom - top
    except Exception:
        text_w = max(1, len(label) * 18)
        text_h = 32
    box = (12, 12, 12 + text_w + padding * 2, 12 + text_h + padding * 2)
    draw.rectangle(box, fill=(0, 0, 0))
    draw.text((12 + padding, 12 + padding), label, font=font, fill=(255, 255, 255))
    return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def video_path_for_result(result: dict[str, Any], args: argparse.Namespace) -> Path | None:
    input_path = result.get("input_path")
    if input_path:
        path = Path(str(input_path))
        if path.exists():
            return path
    sample_id = str(result.get("sample_id") or "").zfill(2)
    if args.input.is_dir():
        matches = sorted(args.input.glob(f"{sample_id}-*.m4v"), key=lambda path: natural_key(path.name))
        if matches:
            return matches[0]
    return None


def save_event_screenshot(
    output_dir: Path,
    video_path: Path,
    result: dict[str, Any],
    roi: tuple[int, int, int, int],
    event_name: str,
    time_field: str,
    frame_field: str,
    display_name: str,
    args: argparse.Namespace,
) -> None:
    event_time = number_or_none(result.get(time_field))
    if event_time is None:
        return
    frame = load_event_frame(video_path, result, frame_field, time_field)
    if frame is None:
        return
    cropped = resize_for_analysis(crop(frame, roi), args.screenshot_max_width)
    sample_id = str(result.get("sample_id") or "")
    replicate = str(result.get("replicate") or "")
    label = f"{sample_id}-{replicate} {display_name} t={format_seconds(event_time)}秒"
    marked = annotate_event_image(cropped, label)
    shot_dir = output_dir / "event_screenshots"
    shot_dir.mkdir(parents=True, exist_ok=True)
    out_path = shot_dir / (
        f"{sample_id}_{str(result.get('region_id') or f'side_r{replicate}')}_"
        f"{event_name}_{format_seconds(event_time)}s.jpg"
    )
    ok, encoded = cv2.imencode(".jpg", marked)
    if ok:
        encoded.tofile(str(out_path))


def save_event_screenshots(
    output_dir: Path,
    video_path: Path,
    all_data: list[RegionData],
    results: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    data_by_region = {data.region.region_id: data for data in all_data}
    for result in results:
        data = data_by_region.get(str(result.get("region_id")))
        if data is None:
            continue
        for event_name, time_field, frame_field, display_name in EVENT_SCREENSHOTS:
            save_event_screenshot(output_dir, video_path, result, data.region.roi, event_name, time_field, frame_field, display_name, args)


def save_existing_event_screenshots(output_dir: Path, results: list[dict[str, Any]], args: argparse.Namespace) -> None:
    for result in results:
        video_path = video_path_for_result(result, args)
        roi = result_roi(result)
        if video_path is None or roi is None:
            continue
        for event_name, time_field, frame_field, display_name in EVENT_SCREENSHOTS:
            save_event_screenshot(output_dir, video_path, result, roi, event_name, time_field, frame_field, display_name, args)


def overlay_mask(base: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.45) -> np.ndarray:
    overlay = base.copy()
    selected = mask > 0
    if np.any(selected):
        color_array = np.array(color, dtype=np.float32)
        blended = base[selected].astype(np.float32) * (1.0 - alpha) + color_array * alpha
        overlay[selected] = np.clip(blended, 0, 255).astype(base.dtype)
    return overlay


def save_diagnostic_image(
    output_dir: Path,
    video_path: Path,
    data: RegionData,
    result: dict[str, Any],
    event_name: str,
    frame_field: str,
    args: argparse.Namespace,
) -> None:
    frame_value = result.get(frame_field)
    if not isinstance(frame_value, (int, float)):
        return
    frame = load_frame(video_path, int(frame_value))
    if frame is None:
        return
    cropped = resize_for_analysis(crop(frame, data.region.roi), args.max_analysis_width)
    _yellow_fraction, _red_fraction, yellow_mask, red_mask = color_fractions(cropped, args)
    marked = cropped.copy()
    marked = overlay_mask(marked, yellow_mask, (0, 255, 255), alpha=0.5)
    marked = overlay_mask(marked, red_mask, (0, 0, 255), alpha=0.5)
    label = f"{data.region.sample_id}-{data.region.replicate} {event_name} t={result.get(event_name + '_time') or ''}"
    cv2.putText(marked, label[:90], (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    diag_dir = output_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    out_path = diag_dir / f"{safe_name(video_path.stem)}_{data.region.region_id}_{event_name}.jpg"
    ok, encoded = cv2.imencode(".jpg", marked)
    if ok:
        encoded.tofile(str(out_path))


def save_diagnostics(
    output_dir: Path,
    video_path: Path,
    all_data: list[RegionData],
    results: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    data_by_region = {data.region.region_id: data for data in all_data}
    for result in results:
        data = data_by_region.get(str(result.get("region_id")))
        if data is None:
            continue
        save_diagnostic_image(output_dir, video_path, data, result, "yellow_release_start", "yellow_release_start_frame", args)
        save_diagnostic_image(output_dir, video_path, data, result, "yellow_release_end", "yellow_release_end_frame", args)
        save_diagnostic_image(output_dir, video_path, data, result, "red_first", "red_first_frame", args)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze Side-only events in 16 nifedipine 3-repeat videos.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(r"E:\2-对比成片\相同厂家重复3次对比"),
        help="Input video file or folder containing sample 01-16 videos.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(r"E:\2-对比成片\result\nifedipine_3repeat_side_only"),
        help="Output directory.",
    )
    parser.add_argument(
        "--existing-results",
        type=Path,
        default=None,
        help="Optional previous all-camera results.csv. When set, filter camera=side and write the two side-only tables without re-decoding videos.",
    )
    parser.add_argument("--sample-ids", default="", help="Optional comma/range filter, for example 01,02 or 01-04.")
    parser.add_argument("--replicates", type=int, default=3, help="Number of replicate columns per video.")
    parser.add_argument("--side-y-start", type=float, default=210 / 2160, help="Full-frame fraction where Side content starts.")
    parser.add_argument("--side-y-end", type=float, default=0.5, help="Full-frame fraction where Side content ends.")
    parser.add_argument("--replicate-margin-x", type=float, default=0.0, help="Horizontal margin fraction inside each replicate column.")
    parser.add_argument("--side-margin-top", type=float, default=0.0, help="Vertical margin fraction inside the Side ROI.")
    parser.add_argument("--side-margin-bottom", type=float, default=0.0, help="Bottom margin fraction inside the Side ROI.")
    parser.add_argument("--sample-every-seconds", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--max-analysis-width", type=int, default=640)
    parser.add_argument("--baseline-seconds", type=float, default=3.0)
    parser.add_argument("--baseline-min-frames", type=int, default=4)
    parser.add_argument("--consecutive", type=int, default=2)
    parser.add_argument("--consecutive-below", type=int, default=2)
    parser.add_argument(
        "--yellow-detection-start-seconds",
        type=float,
        default=8.0,
        help="Ignore earlier yellow pixels so the initial tablet surface is not counted as release.",
    )
    parser.add_argument(
        "--red-detection-start-seconds",
        type=float,
        default=0.0,
        help="Ignore earlier red pixels before detecting first red appearance.",
    )
    parser.add_argument(
        "--allow-red-before-yellow",
        action="store_true",
        help="Allow red first appearance to be detected before yellow release start.",
    )
    parser.add_argument(
        "--red-after-yellow-delay-seconds",
        type=float,
        default=1.0,
        help="When red-before-yellow is not allowed, start red detection this many seconds after yellow release start.",
    )
    parser.add_argument("--relative-increase", type=float, default=0.35)
    parser.add_argument("--yellow-min-delta-fraction", type=float, default=0.00025)
    parser.add_argument("--red-min-delta-fraction", type=float, default=0.00025)
    parser.add_argument("--yellow-hue-ranges", default="23:55")
    parser.add_argument("--red-hue-ranges", default="0:14,165:179")
    parser.add_argument("--yellow-min-s", type=int, default=35)
    parser.add_argument("--yellow-min-v", type=int, default=55)
    parser.add_argument("--red-min-s", type=int, default=55)
    parser.add_argument("--red-min-v", type=int, default=45)
    parser.add_argument(
        "--red-detection-mode",
        choices=("fraction", "diff"),
        default="fraction",
        help="fraction uses total red area; diff uses post-yellow background subtraction and new red components.",
    )
    parser.add_argument(
        "--red-diff-background-delay-seconds",
        type=float,
        default=5.0,
        help="For diff mode, start the pre-red background this many seconds after yellow release.",
    )
    parser.add_argument(
        "--red-diff-background-window-seconds",
        type=float,
        default=3.0,
        help="For diff mode, build the background from this many seconds of sampled frames.",
    )
    parser.add_argument("--red-diff-object-min-v", type=int, default=70)
    parser.add_argument("--red-diff-background-red-dilate-pixels", type=int, default=8)
    parser.add_argument("--red-diff-background-object-dilate-pixels", type=int, default=3)
    parser.add_argument("--red-diff-min-new-fraction", type=float, default=0.00035)
    parser.add_argument("--red-diff-min-component-area", type=int, default=550)
    parser.add_argument("--red-diff-min-component-height", type=int, default=30)
    parser.add_argument(
        "--red-diff-shape-check",
        choices=("height", "protrusion"),
        default="height",
        help="height only requires a tall new red component; protrusion also requires it to extend beyond the background red reference box.",
    )
    parser.add_argument("--red-diff-protrusion-margin-pixels", type=int, default=4)
    parser.add_argument(
        "--red-diff-allow-inside-object",
        action="store_true",
        help="For diff mode, also count newly exposed red inside the background object silhouette.",
    )
    parser.add_argument("--min-component-area", type=int, default=8)
    parser.add_argument("--mask-open", type=int, default=3)
    parser.add_argument("--write-timeseries", action="store_true")
    parser.add_argument("--save-diagnostics", action="store_true")
    parser.add_argument("--save-event-screenshots", action="store_true", help="Save plain annotated screenshots for yellow start, yellow end, and red first events.")
    parser.add_argument("--screenshot-max-width", type=int, default=960, help="Resize event screenshots to this max width; use 0 to keep ROI size.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    validate_fraction_range(args.side_y_start, args.side_y_end, "side y range")
    args.yellow_ranges = parse_hue_ranges(args.yellow_hue_ranges)
    args.red_ranges = parse_hue_ranges(args.red_hue_ranges)
    args.red_after_yellow = not args.allow_red_before_yellow
    args.red_diff_require_outside_object = not args.red_diff_allow_inside_object
    selected_sample_ids = parse_sample_ids(args.sample_ids) if args.sample_ids.strip() else None

    if args.existing_results is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        all_results = load_existing_side_results(args.existing_results, selected_sample_ids)
        if not all_results:
            print("No side rows found in existing results.", file=sys.stderr)
            return 1
        event_rows = build_event_times(all_results)
        delta_rows = build_average_delta_table(all_results)
        write_csv(args.output / "side_detailed_results.csv", detailed_fields(), all_results)
        write_csv(args.output / "side_event_times.csv", event_time_fields(), event_rows)
        write_csv(args.output / "side_average_delta_vs_01.csv", average_delta_fields(), delta_rows)
        with (args.output / "side_results.json").open("w", encoding="utf-8") as handle:
            json.dump(all_results, handle, ensure_ascii=False, indent=2)
        write_markdown_summary(args.output, event_rows, delta_rows)
        if args.save_event_screenshots:
            save_existing_event_screenshots(args.output, all_results, args)
        print(f"Wrote {args.output / 'side_event_times.csv'}", file=sys.stderr)
        print(f"Wrote {args.output / 'side_average_delta_vs_01.csv'}", file=sys.stderr)
        return 0

    videos = discover_videos(args.input, sample_ids=selected_sample_ids)
    if not videos:
        print("No sample videos found.", file=sys.stderr)
        return 1

    args.output.mkdir(parents=True, exist_ok=True)
    all_results: list[dict[str, Any]] = []
    for video_path in videos:
        sample_id = sample_id_from_path(video_path) or "??"
        print(f"Analyzing sample {sample_id}: {video_path}", file=sys.stderr)
        try:
            all_data, metadata = collect_video_data(video_path, args)
        except Exception as exc:
            print(f"Error analyzing {video_path}: {exc}", file=sys.stderr)
            continue
        video_results = [analyze_region(video_path, data, metadata, args) for data in all_data]
        all_results.extend(video_results)
        if args.write_timeseries:
            write_timeseries(args.output, video_path, all_data)
        if args.save_diagnostics:
            save_diagnostics(args.output, video_path, all_data, video_results, args)
        if args.save_event_screenshots:
            save_event_screenshots(args.output, video_path, all_data, video_results, args)

    event_rows = build_event_times(all_results)
    delta_rows = build_average_delta_table(all_results)
    write_csv(args.output / "side_detailed_results.csv", detailed_fields(), all_results)
    write_csv(args.output / "side_event_times.csv", event_time_fields(), event_rows)
    write_csv(args.output / "side_average_delta_vs_01.csv", average_delta_fields(), delta_rows)
    with (args.output / "side_results.json").open("w", encoding="utf-8") as handle:
        json.dump(all_results, handle, ensure_ascii=False, indent=2)
    write_markdown_summary(args.output, event_rows, delta_rows)
    print(f"Wrote {args.output / 'side_event_times.csv'}", file=sys.stderr)
    print(f"Wrote {args.output / 'side_average_delta_vs_01.csv'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
