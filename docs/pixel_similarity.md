# Pixel color-based drug similarity (PCDS)

The publication-ready implementation is in:

```text
src/pixel_similarity_manuscript_aligned/analyze_3repeat_side.py
src/pixel_similarity_manuscript_aligned/compute_nifedipine_yellow_active_similarity.py
src/pixel_similarity_manuscript_aligned/export_yellow_event_frames_english.py
```

The older scripts in `src/pixel_similarity/` are retained for backward compatibility. For manuscript reproduction and reporting, use the `manuscript_aligned` directory.

## Event analysis

`analyze_3repeat_side.py` analyzes three side-view replicates for each nifedipine product. It uses HSV color masks, connected-component cleanup, and fixed event thresholds to detect:

- yellow release onset;
- yellow release end; and
- first appearance of the red push layer.

The yellow active-release duration is `D_y = T_yellow,end - T_yellow,start`. The red event is an independent reported parameter; it is not used in `D_y` or in the final PCDS similarity decision. A red event that is not detected remains `ND`.

Use `--red-detection-mode diff` to match the manuscript analysis.

## Duration similarity score

Product 01 is the reference. Its three valid yellow active-release durations are averaged to obtain `mean_D_y_R`. For test replicate `j`:

```text
delta_D_y_j = abs(D_y,T,j - mean_D_y_R) / mean_D_y_R * 100
S = 50 * log10(100 / sqrt(1 + delta_D_y_j^2))
```

A replicate is `Similar` when `S >= 50`. A product is `Similar` when at least two of three replicates are similar; otherwise it is `Different`.

## Example commands

```bash
python src/pixel_similarity_manuscript_aligned/analyze_3repeat_side.py --input path/to/videos --output path/to/output --red-detection-mode diff
python src/pixel_similarity_manuscript_aligned/compute_nifedipine_yellow_active_similarity.py --input path/to/output/side_event_times.csv --output-dir path/to/similarity_output
```

The scripts contain local default paths from the original analysis environment. For reuse, pass `--input`, `--output`, and `--output-dir` explicitly.

The compact manuscript-aligned workbook in `examples/nifedipine_pcds_event_times_and_duration_similarity.xlsx` contains the event times, replicate-level scores, and product-level classifications used for cross-checking.
