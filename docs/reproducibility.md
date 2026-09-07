# Reproducibility notes

## Experimental acquisition

- Products: 16 marketed nifedipine controlled-release tablet products, including reference product 01
- Replicates: three per product
- Observation period: 36 h
- Medium sequence: pH 1.0 for 2 h, followed by pH 6.8 for 34 h
- Temperature: 37 ± 0.5 °C
- Image interval: 30 s
- Time-lapse video acceleration: 750×
- Views recorded: side and top; the published PCDS event-time analysis uses side-view videos

## PCDS

Use the scripts in `src/pixel_similarity_manuscript_aligned/`.

1. Analyze the side-view replicate videos with `--red-detection-mode diff`.
2. Use `yellow_active_duration` as `D_y`.
3. Use the mean `D_y` of the three valid product-01 replicates as `mean_D_y_R`.
4. Calculate `delta_D_y_j` and duration similarity score `S`.
5. Classify each replicate at `S >= 50`.
6. Apply the two-of-three replicate voting rule for the product classification.
7. Report first red push-layer appearance independently; do not substitute it into `D_y` or `S`.

A compact cross-check workbook is provided at `examples/nifedipine_pcds_event_times_and_duration_similarity.xlsx`.

## Dis-GPT

The example repeatability summary contains 16 product rows and three runs per row. Product 16 has the sequence Similar, Different, Similar and is Similar by majority vote. The other 15 rows are unanimous; this includes the reference row and product 08, which is unanimously Different.

## DIS Chatflow

For each group:

1. sort the candidate images chronologically;
2. use 20 candidate side-view images with filename suffixes 000, 009, ..., 171;
3. divide them into four windows of five images;
4. select three approximately evenly spaced images from each window;
5. send 12 images per group across four messages;
6. keep Group A and Group B window labels aligned; and
7. repeat each reference-test comparison three times.

The full message sequence and exact prompts are in `docs/dis_chatflow_manuscript_prompts.md`.

## Environment and provenance

Record the following when reproducing the analysis:

- Python version and package versions from `requirements.txt`;
- Git commit identifier;
- Dify workflow export version;
- model/provider settings;
- knowledge-base versions;
- local input folder mapping;
- output directory structure; and
- any deviations from the manuscript settings.

The repository excludes full raw image datasets, private credentials, local caches, and large generated report archives.
