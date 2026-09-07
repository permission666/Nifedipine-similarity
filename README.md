# DisGPT and PCDS: Nifedipine Release-Behavior Similarity

This repository contains the public code, workflow export, prompts, and compact example outputs supporting image-based similarity assessment of nifedipine controlled-release tablet release behavior.

## Repository contents

- `src/disgpt_batch_chatflow.py`: batch multi-turn driver for DIS Chatflow through the Dify API.
- `src/pixel_similarity_manuscript_aligned/`: publication-ready PCDS scripts using the notation and decision rule reported in the manuscript.
- `src/pixel_similarity/`: legacy pixel-similarity scripts retained for backward compatibility.
- `workflows/dify_disgpt_workflow.yml`: exported reusable DIS Chatflow workflow.
- `docs/dis_chatflow_manuscript_prompts.md`: exact manuscript-specific DIS Chatflow messages and image-input procedure.
- `docs/chatflow_api_nifedipine_refactor_prompts.docx`: Word version of the same prompt and input notes.
- `examples/nifedipine_disgpt_repeatability_summary.*`: three-run Dis-GPT judgment summary.
- `examples/nifedipine_pcds_event_times_and_duration_similarity.xlsx`: side-view event times, replicate-level duration similarity scores, and final PCDS classifications.
- `assets/integrated_groups.svg`: overview figure for repository display.

## Experimental context used in the manuscript

Sixteen marketed nifedipine controlled-release tablet products were imaged in triplicate for 36 h in a flow-through system. Tablets were exposed to pH 1.0 medium for 2 h and then to pH 6.8 medium for 34 h. The temperature was maintained at 37 ± 0.5 °C, and time-lapse images were acquired every 30 s.

## DIS Chatflow image submission

For each product group, the API driver uses 20 candidate side-view images divided into four chronological windows of five images. It sends three approximately evenly spaced images from each window, for a total of 12 model-input images per group. Each reference-test comparison is repeated three times.

The corresponding defaults in `APP_CONFIG` are:

```text
repeats_per_b = 3
rounds = 4
images_per_round = 5
preferred_images_to_send_per_round = 3
```

The workflow YAML is a reusable Dify template. The manuscript-specific experimental background, message sequence, and exact prompts are documented separately in `docs/dis_chatflow_manuscript_prompts.md`.

## PCDS method

For replicate `j`, the yellow active-release duration is:

```text
D_y = T_yellow,end - T_yellow,start
```

Using the mean duration of the three valid product-01 reference replicates, the absolute relative duration difference and duration similarity score are:

```text
delta_D_y_j = abs(D_y,T,j - mean_D_y_R) / mean_D_y_R * 100
S = 50 * log10(100 / sqrt(1 + delta_D_y_j^2))
```

A replicate is classified as `Similar` when `S >= 50`. A product is classified as `Similar` when at least two of its three replicates are similar. The first appearance of the red push layer is reported independently and does not enter the score.

## Setup and use

Install dependencies:

```bash
pip install -r requirements.txt
```

Set the Dify API key outside the source code:

```bat
set DIFY_API_KEY=your_dify_api_key
```

Review `APP_CONFIG` in `src/disgpt_batch_chatflow.py`, point its paths to local data, and run a dry run before calling the API:

```bash
python src/disgpt_batch_chatflow.py --dry-run
```

Run the manuscript-aligned pixel workflow with explicit paths:

```bash
python src/pixel_similarity_manuscript_aligned/analyze_3repeat_side.py --input path/to/videos --output path/to/output --red-detection-mode diff
python src/pixel_similarity_manuscript_aligned/compute_nifedipine_yellow_active_similarity.py --input path/to/output/side_event_times.csv --output-dir path/to/similarity_output
```

See `docs/reproducibility.md` for the complete checklist.

## Links

- Custom GPT: https://chatgpt.com/g/g-6932768f77888191b30fafe50f6f30ca-disgpt
- Dify DIS Chatflow template: https://marketplace.dify.ai/template/permission/DIS%20Chatflow?templateId=7a64c0a4-df78-4079-8255-e87087888cda&creationType=templates
- Demo video:
  - [Part 1: 0:00-0:45](assets/nifedipine_side_demo_part01.mp4)
  - [Part 2: 0:45-1:30](assets/nifedipine_side_demo_part02.mp4)
  - [Part 3: 1:30-2:15](assets/nifedipine_side_demo_part03.mp4)
  - [Part 4: 2:15-end](assets/nifedipine_side_demo_part04.mp4)

The original 4K video and full image datasets are not stored in GitHub because of file-size constraints.

## Privacy and security

Do not commit API keys, `.env` files, logs, caches, private images, or large raw datasets. Credentials should be provided through environment variables or excluded local files.

## Citation

If you use this software or workflow, please cite:

Yang YX. DisGPT: Pixel- and AI-assisted similarity assessment of nifedipine controlled-release tablet release behavior. 2026.

See `CITATION.cff` for machine-readable citation metadata.
