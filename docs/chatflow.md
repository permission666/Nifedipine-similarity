# Dify DIS Chatflow

The repository includes an exported reusable Dify workflow:

```text
workflows/dify_disgpt_workflow.yml
```

Public template:

```text
https://marketplace.dify.ai/template/permission/DIS%20Chatflow?templateId=7a64c0a4-df78-4079-8255-e87087888cda&creationType=templates
```

## Import

1. Open Dify and import `workflows/dify_disgpt_workflow.yml`.
2. Configure the required model providers, knowledge bases, plugins, and credentials in your own workspace.
3. Test the workflow with representative images.
4. Publish the app after confirming that all model and retrieval nodes work.

The workflow YAML is a reusable general workflow. For the nifedipine experiment reported in the manuscript, use the experimental background, input sequence, and exact messages in `dis_chatflow_manuscript_prompts.md`.

## Manuscript-specific API sequence

For each reference-test comparison, the batch driver sends 11 messages within one conversation:

1. one background message without images;
2. four Group A image messages;
3. four Group B image messages;
4. one mechanistic-interpretation message without images; and
5. one final-comparison message without images.

For each group, 20 candidate side-view images (filename suffixes 000, 009, ..., 171) are divided into four chronological windows of five. Three approximately evenly spaced images are sent from each window, so the model receives 12 images per group. The comparison is repeated three times.

The `{label}` placeholder is the experimental time window spanned by the images in that message. Under the 750× time-lapse setting, an image filename suffix `x` corresponds to `x * 750 / 3600` experimental hours.

Do not commit provider API keys, private Dify credentials, knowledge-base exports containing restricted material, or private image data.
