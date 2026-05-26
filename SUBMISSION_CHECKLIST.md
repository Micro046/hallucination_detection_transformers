# Assignment Checklist

Checked against `Hallucination Detection in Tool Calling.pdf`.

| Requirement | Status | Where |
|---|---|---|
| Inject hallucinations into ToolACE | Done | `final_notebook_hallucination_detection_submission.ipynb`, `ragtruth.zip` |
| Three hallucination types | Done | contradiction, overgeneration, missing tool |
| Span-based labels | Done | `hallucination_labels` character spans |
| RAGTruth-style format | Done | `query`, `context`, `output`, `hallucination_labels` |
| Evaluate LettuceDetect | Done | final notebook + `lettuce_baseline.py` |
| Evaluate LookBackLens | Done | final notebook + `lookback_baseline.py` |
| Use query/context/output mapping | Done | described in report and code |
| Improve baselines | Done | tool-aware DeBERTa token classifier |
| Results per method and type | Done | final notebook result tables |
| Reproducible code | Mostly done | notebook + helper scripts |
| Dataset on Hugging Face | Ready to upload | use `hf upload ... --repo-type=dataset` |
| Model on Hugging Face | Not included here | model checkpoint/upload link should be added if available |

Main thing still missing from the assignment PDF is a Hugging Face model link, if the final trained model is expected to be published. The code and reported checkpoint path are included, but the actual trained checkpoint is not inside this folder.

