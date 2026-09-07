# PCDS code with manuscript-aligned parameter names

This directory is a separate, publication-ready copy of the pixel color-based
drug similarity (PCDS) code. The source files in `../pixel_similarity/` are
unchanged.

## Manuscript definition

For replicate `j`, the yellow active-release duration is

```text
D_y = T_yellow,end - T_yellow,start
```

The reference value is the mean of the three valid sample-01 replicates:

```text
mean_D_y_R = (D_y,R,1 + D_y,R,2 + D_y,R,3) / 3
```

The absolute relative duration difference and duration similarity score are

```text
delta_D_y_j = abs(D_y,T,j - mean_D_y_R) / mean_D_y_R * 100
S = 50 * log10(100 / sqrt(1 + delta_D_y_j^2))
```

A replicate is classified as `Similar` when `S >= 50`. A product is classified
as `Similar` when at least two of its three replicates are similar; otherwise it
is classified as `Different`.

The first appearance of the red push layer is an independent event parameter.
It is not used to define `D_y`, and a non-detected red event remains `ND`.

## Renamed parameters

The similarity calculation in
`compute_nifedipine_yellow_active_similarity.py` uses the following manuscript
nomenclature:

| Previous code name | Manuscript-aligned name |
| --- | --- |
| `f2_from_relative_difference()` | `duration_similarity_score()` |
| `reference_metric_mean_s` | `reference_mean_yellow_active_release_duration_s` (`mean_D_y_R`) |
| `test_metric_s` | `test_yellow_active_release_duration_s` (`D_y,T,j`) |
| `relative_difference_percent` | `absolute_relative_duration_difference_percent` (`delta_D_y_j`) |
| `weighted_square_contribution` | removed as a redundant intermediate output |
| `f2` | `duration_similarity_score_S` (`S`) |
| `threshold` | `duration_similarity_threshold_S` |
| `replicate_judgment` | `replicate_similarity_judgment` |
| `similarity_grade` | `similar_replicate_count` |
| `final_judgment` | `product_similarity_classification` |
| `mean_f2` | `mean_duration_similarity_score_S` |
| `rep1_f2` to `rep3_f2` | `rep1_duration_similarity_score_S` to `rep3_duration_similarity_score_S` |

The result filenames were also changed from `nifedipine_f2_*.csv` to
`nifedipine_pcds_duration_similarity_*.csv`.

The analyzer's existing input column `yellow_active_duration` is retained for
compatibility. It already equals yellow end time minus yellow onset time and is
therefore the input value corresponding to manuscript parameter `D_y`.

## English yellow-event screenshots

`export_yellow_event_frames_english.py` exports only the stored yellow release
onset and yellow release end frames. It retrieves the recorded zero-based frame
number from each original video and uses the stored replicate ROI; it does not
rerun event detection or similarity analysis. The English title is placed in a
separate strip above the ROI, and the accompanying CSV manifest records source
frame, event time, ROI, output filename, and SHA-256 checksum.

## Notes

- This is a code-only nomenclature and reporting revision. No video analysis or
  similarity analysis was rerun.
- The reported relative difference now explicitly uses `abs(...)`, as written
  in the manuscript. This does not change score `S`, because the difference is
  squared in the score equation.
- When extracting event times in a future run, use the analyzer with
  `--red-detection-mode diff` to match the manuscript method. The red event is
  retained as an independent reported parameter and does not enter the PCDS
  duration score.
