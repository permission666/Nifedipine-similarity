# Manuscript-specific DIS Chatflow prompts

These messages reproduce the DIS Chatflow input procedure described in Supplementary 3.

## Experimental and input configuration

- Reference group: product 01 (Group A)
- Test group: one comparison product (Group B)
- Observation period: 36 h
- Media: pH 1.0 for 2 h, then pH 6.8 for 34 h
- Temperature: 37 ± 0.5 °C
- Time-lapse acceleration used for filename-to-time conversion: 750×
- Candidate images per group: 20 (filename suffixes 000, 009, ..., 171)
- Chronological windows per group: 4
- Candidate images per window: 5
- Images sent per window: 3, selected approximately evenly
- Model-input images per group: 12
- Repeats per reference-test comparison: 3

## Message sequence

### 1. Background message

> We are analyzing time-lapse release images of two nifedipine controlled-release tablets. All images were captured under the same flow-through imaging conditions. The tablets were exposed to pH 1.0 medium for 2 h and then to pH 6.8 medium for the remaining observation period. The temperature was maintained at 37 ± 0.5 °C, and the total observation period was 36 h. Each message may contain multiple images representing a time window rather than a single exact time point. Please use this background consistently when describing the eight dimensions of release behavior.

### 2. Group A image-input messages

Send four messages, one for each chronological window, with three images attached to each message:

> These are pictures in group A during {label}.

### 3. Group B image-input messages

Send four messages, one for each matching chronological window, with three images attached to each message:

> These are pictures in group B during {label}.

Group A is the reference product and Group B is the test product. The placeholder `{label}` denotes the experimental time window covered by the submitted image set. Under the 750× time-lapse setting, an image filename suffix `x` corresponds to `x * 750 / 3600` experimental hours. The label spans the first to the last image included in that window.

### 4. Mechanistic-interpretation message

> Provide a mechanistic interpretation of the observed release behavior. Extract key observable phenomena as evidence statements. Propose 2–3 mechanistic hypotheses and tie each to the evidence. State which formulation or condition factors could drive the differences, only if supported by the session data. List alternative explanations and a minimal set of follow-up tests. Use only information from this session.

### 5. Final-comparison message

> Please compare Groups A and B based on their release characteristics across the eight dimensions. Decide whether the release behavior of Group B is visually similar to that of Group A, and explain the reasoning.

The final response from the comparison step is used as the DIS Chatflow similarity judgment for the reference-test pair.
