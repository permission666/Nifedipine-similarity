# Pixel-Based Similarity Scripts

This folder contains the public Python scripts for the color-pixel event analysis and yellow-active-duration similarity calculation.

## Scripts

```text
src/pixel_similarity/analyze_3repeat_side.py
src/pixel_similarity/compute_nifedipine_yellow_active_similarity.py
```

`analyze_3repeat_side.py` analyzes nifedipine 3-repeat side-view videos. It uses HSV color masks, connected-component cleanup, and event thresholds to detect yellow and red pixel events. It writes event tables such as `side_event_times.csv`.

`compute_nifedipine_yellow_active_similarity.py` reads the event table and calculates replicate-level f2 similarity for the yellow active duration metric. The final sample-level result uses a 2-of-3 replicate voting rule by default.

## Example

```bash
python src/pixel_similarity/analyze_3repeat_side.py --input path/to/videos --output path/to/output --red-detection-mode diff
python src/pixel_similarity/compute_nifedipine_yellow_active_similarity.py --input path/to/output/side_event_times.csv --output-dir path/to/similarity_output
```

The scripts include local default paths from the original analysis environment. For public reuse, pass `--input` and `--output` or `--output-dir` explicitly.
