# DisGPT: Tablet Disintegration Image Analysis Workflow

This repository contains the public release materials for DisGPT, a workflow for batch, multi-turn analysis of tablet disintegration images.

## Contents

- `src/disgpt_batch_chatflow.py`: Python script for batch image conversation automation through the Dify API.
- `src/pixel_similarity/analyze_3repeat_side.py`: color-pixel event detector for nifedipine 3-repeat side-view videos.
- `src/pixel_similarity/compute_nifedipine_yellow_active_similarity.py`: f2 similarity calculation for yellow-active-duration events.
- `workflows/dify_disgpt_workflow.yml`: exported Dify workflow file.
- `docs/chatflow_api_nifedipine_refactor_prompts.docx`: prompt and chatflow notes.
- `examples/nifedipine_similarity_summary.csv`: example similarity summary table.
- `examples/nifedipine_similarity_summary.xlsx`: spreadsheet version of the example summary.
- `assets/integrated_groups.svg`: overview figure for display in the repository.

## Links

- Custom GPT: https://chatgpt.com/g/g-6932768f77888191b30fafe50f6f30ca-disgpt
- Dify DIS Chatflow template: https://marketplace.dify.ai/template/permission/DIS%20Chatflow?templateId=7a64c0a4-df78-4079-8255-e87087888cda&creationType=templates
- Demo videos:
  - [Part 1: 0:00-0:45](assets/nifedipine_side_demo_part01.mp4)
  - [Part 2: 0:45-1:30](assets/nifedipine_side_demo_part02.mp4)
  - [Part 3: 1:30-2:15](assets/nifedipine_side_demo_part03.mp4)
  - [Part 4: 2:15-end](assets/nifedipine_side_demo_part04.mp4)

## Demo Videos

The side-view comparison video was split into four 1080p H.264 MP4 segments for GitHub-friendly viewing. The original 4K source video is not included in this repository because of file size limits.

- [Part 1: 0:00-0:45](assets/nifedipine_side_demo_part01.mp4)
- [Part 2: 0:45-1:30](assets/nifedipine_side_demo_part02.mp4)
- [Part 3: 1:30-2:15](assets/nifedipine_side_demo_part03.mp4)
- [Part 4: 2:15-end](assets/nifedipine_side_demo_part04.mp4)

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Set your Dify API key outside the source code:

```bash
set DIFY_API_KEY=your_dify_api_key
```

Run a dry run first:

```bash
python src/disgpt_batch_chatflow.py --dry-run
```

Before running on your own data, edit `APP_CONFIG` in `src/disgpt_batch_chatflow.py` to point to your local input folders and output directory.

## Pixel-Based Similarity Scripts

The pixel workflow has two main steps:

```bash
python src/pixel_similarity/analyze_3repeat_side.py --input path/to/videos --output path/to/output --red-detection-mode diff
python src/pixel_similarity/compute_nifedipine_yellow_active_similarity.py --input path/to/output/side_event_times.csv --output-dir path/to/similarity_output
```

`analyze_3repeat_side.py` detects yellow/red color events from video pixels using HSV masks and event thresholds. `compute_nifedipine_yellow_active_similarity.py` calculates the replicate-level f2 similarity result using the yellow active duration metric.

## Privacy And Security

Do not commit API keys, `.env` files, logs, cache files, private images, or large raw datasets. The source code should read credentials from environment variables or local files that are excluded from Git.

## Citation

If you use this software or workflow, please cite:

Yang YX. DisGPT: Pixel- and AI-assisted similarity assessment of nifedipine controlled-release tablet release behavior. 2026.

See `CITATION.cff` for machine-readable citation metadata.
