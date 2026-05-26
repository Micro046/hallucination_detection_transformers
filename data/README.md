# Dataset Files

This folder is used for the unzipped RAGTruth-style dataset files.

The same dataset is also provided as `../ragtruth.zip`.

Expected files:

- `ragtruth/toolace_clean_ragtruth.jsonl`
- `ragtruth/toolace_contradiction_ragtruth.jsonl`
- `ragtruth/toolace_overgeneration_ragtruth.jsonl`
- `ragtruth/toolace_missing_tool_ragtruth.jsonl`

Upload command for Hugging Face dataset repo:

```powershell
hf upload HASSANI8046/hallucination_detection_transformers . --repo-type=dataset
```

