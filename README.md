# Hallucination Detection in Tool Calling

This repository contains our final work for the group assignment **Hallucination Detection in Tool Calling**.

## Final Submission Files

Use these files for grading:

- `final_notebook_hallucination_detection_submission.ipynb` - final report with executed code and outputs.
- `ragtruth.zip` - generated ToolACE hallucination dataset in RAGTruth-style format.
- `lettuce_baseline.py` - LettuceDetect baseline helper.
- `lookback_baseline.py` - LookBackLens-style baseline helper.
- `toolaware_deberta_baseline.py` - tool-aware DeBERTa helper.

## Dataset

The dataset was created from ToolACE tool-calling dialogues. We extracted clean tool-use episodes and injected three span-labeled hallucination types:

| Type | Rows |
|---|---:|
| Contradiction | 1291 |
| Overgeneration | 1345 |
| Missing tool | 1178 |
| Clean | 1347 |

Each row follows the RAGTruth-style format:

- `query`: user question
- `context`: tool output
- `output`: assistant final answer
- `hallucination_labels`: character-level hallucination spans

## Main Results

The final evaluation uses micro character-level precision, recall, and F1.

| Method | Precision | Recall | F1 |
|---|---:|---:|---:|
| LettuceDetect | 0.239 | 0.373 | 0.291 |
| LookBackLens-style | 0.294 | 0.901 | 0.443 |
| Tool-aware DeBERTa-v3-base | 0.961 | 0.929 | 0.945 |

The improved DeBERTa model outperformed both required baselines. Contradiction remains the hardest hallucination type because the wrong span is often very short.

## Extra Work

Extra experiments that were not included inside the final submission notebook are summarized in `EXTRA_EXPERIMENTS.md`.

