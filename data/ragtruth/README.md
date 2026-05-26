# ToolACE Hallucination Dataset

This dataset was generated for the assignment **Hallucination Detection in Tool Calling**.

It is based on ToolACE tool-calling dialogues and uses a RAGTruth-style schema:

- `query`: user question
- `context`: tool output / grounding evidence
- `output`: assistant final answer
- `hallucination_labels`: character-level hallucination spans

Files:

| File | Rows | Description |
|---|---:|---|
| `toolace_clean_ragtruth.jsonl` | 1347 | clean ToolACE tool-use answers |
| `toolace_contradiction_ragtruth.jsonl` | 1291 | answers with tool-output contradictions |
| `toolace_overgeneration_ragtruth.jsonl` | 1345 | answers with unsupported extra information |
| `toolace_missing_tool_ragtruth.jsonl` | 1178 | answers with unavailable-tool action claims |

