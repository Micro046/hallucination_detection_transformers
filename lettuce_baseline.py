from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lettucedetect.models.inference import HallucinationDetector

MODEL_PATH = "KRLabsOrg/lettucedect-base-modernbert-en-v1"
RAGTRUTH_DIR = Path("data/ragtruth_style")
CHECKPOINTS_DIR = Path("data/checkpoints")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def parse_gold_spans(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Gold spans for evaluator only — never passed to the detector."""
    labels = row.get("hallucination_labels", "[]")
    if isinstance(labels, str):
        labels = json.loads(labels)
    return [{"start": l["start"], "end": l["end"], "text": l["text"]} for l in labels]


def merge_char_positions_to_spans(output: str, positions: list[int]) -> list[dict[str, Any]]:
    if not positions:
        return []
    positions = sorted(set(positions))
    spans: list[dict[str, Any]] = []
    start = positions[0]
    prev = positions[0]
    for pos in positions[1:]:
        if pos == prev + 1:
            prev = pos
        else:
            spans.append({"start": start, "end": prev + 1, "text": output[start : prev + 1]})
            start = pos
            prev = pos
    spans.append({"start": start, "end": prev + 1, "text": output[start : prev + 1]})
    return spans


def tokens_to_char_positions(answer: str, tokens: list[dict[str, Any]], threshold: float) -> list[int]:
    """Align subword tokens to character indices (BPE-style, sequential search)."""
    positions: list[int] = []
    cursor = 0
    for tok in tokens:
        piece = tok["token"]
        if piece in ("[SEP]", "[CLS]", ""):
            break
        if tok.get("prob", 0.0) < threshold:
            idx = answer.find(piece, cursor)
            if idx == -1:
                idx = answer.find(piece.lstrip(), cursor)
            if idx != -1:
                cursor = idx + len(piece.lstrip() if piece.startswith(" ") else piece)
            continue
        idx = answer.find(piece, cursor)
        if idx == -1:
            idx = answer.find(piece.lstrip(), cursor)
        if idx == -1:
            continue
        length = len(piece) if piece in answer[idx : idx + len(piece)] else len(piece.lstrip())
        for i in range(idx, idx + length):
            positions.append(i)
        cursor = idx + length
    return positions


class LettuceDetectWrapper:
    """row -> predicted hallucination spans inside row['output']."""

    def __init__(
        self,
        model_path: str = MODEL_PATH,
        threshold: float = 0.5,
        output_mode: str = "spans",
    ):
        self.threshold = threshold
        self.output_mode = output_mode
        self.detector = HallucinationDetector(method="transformer", model_path=model_path)

    def predict(self, row: dict[str, Any]) -> list[dict[str, Any]]:
        question = row["query"]
        context = [row["context"]]
        answer = row["output"]

        if self.output_mode == "spans":
            raw = self.detector.predict(
                context=context,
                question=question,
                answer=answer,
                output_format="spans",
            )
            return [{"start": s["start"], "end": s["end"], "text": s["text"]} for s in raw]

        tokens = self.detector.predict(
            context=context,
            question=question,
            answer=answer,
            output_format="tokens",
        )
        positions = tokens_to_char_positions(answer, tokens, self.threshold)
        return merge_char_positions_to_spans(answer, positions)

def trim_span_whitespace(output: str, span: dict[str, Any]) -> dict[str, Any]:
    """Remove leading/trailing whitespace from one span while keeping offsets valid."""
    start = span["start"]
    end = span["end"]

    while start < end and output[start].isspace():
        start += 1

    while end > start and output[end - 1].isspace():
        end -= 1

    return {
        **span,
        "start": start,
        "end": end,
        "text": output[start:end],
    }

def trim_spans_whitespace(output: str, spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Trim whitespace around all spans."""
    return [trim_span_whitespace(output, span) for span in spans]

def char_level_prf(
    pred_spans: list[dict[str, Any]],
    gold_spans: list[dict[str, Any]],
    text_len: int,
) -> dict[str, float]:
    def mask(spans: list[dict[str, Any]]) -> list[int]:
        m = [0] * text_len
        for s in spans:
            for i in range(max(0, s["start"]), min(text_len, s["end"])):
                m[i] = 1
        return m

    pred_m = mask(pred_spans)
    gold_m = mask(gold_spans)
    tp = sum(p & g for p, g in zip(pred_m, gold_m))
    fp = sum(p & (1 - g) for p, g in zip(pred_m, gold_m))
    fn = sum((1 - p) & g for p, g in zip(pred_m, gold_m))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def evaluate_lettucedetect(
    rows: list[dict[str, Any]],
    detector: LettuceDetectWrapper,
    max_rows: int | None = None,
) -> dict[str, float]:
    subset = rows if max_rows is None else rows[:max_rows]
    totals = {"tp": 0, "fp": 0, "fn": 0}
    for row in subset:

        pred_spans = detector.predict(row)
        gold_spans = parse_gold_spans(row)

        pred_spans = trim_spans_whitespace(row["output"], pred_spans)
        gold_spans = trim_spans_whitespace(row["output"], gold_spans)

        m = char_level_prf(pred_spans, gold_spans, len(row["output"]))
        totals["tp"] += m["tp"]
        totals["fp"] += m["fp"]
        totals["fn"] += m["fn"]
    p = totals["tp"] / (totals["tp"] + totals["fp"]) if (totals["tp"] + totals["fp"]) else 0.0
    r = totals["tp"] / (totals["tp"] + totals["fn"]) if (totals["tp"] + totals["fn"]) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f1, "n": len(subset)}


def predict_all(rows: list[dict[str, Any]], detector: Any) -> dict[str, list[dict[str, Any]]]:
    """Run a detector over rows and return id -> predicted spans."""
    predictions: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        predictions[str(row["id"])] = trim_spans_whitespace(row["output"], detector.predict(row))
    return predictions


def save_predictions(
    predictions: dict[str, list[dict[str, Any]]],
    path: Path,
    meta: dict[str, Any] | None = None,
) -> None:
    """Save predictions as JSONL. Meta is stored in the first comment-like record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        if meta is not None:
            f.write(json.dumps({"_meta": meta}, ensure_ascii=False) + "\n")
        for row_id, spans in predictions.items():
            f.write(json.dumps({"id": row_id, "pred_spans": spans}, ensure_ascii=False) + "\n")


def load_predictions(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load predictions saved by save_predictions."""
    predictions: dict[str, list[dict[str, Any]]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if "_meta" in row:
                continue
            predictions[str(row["id"])] = row.get("pred_spans", [])
    return predictions


def evaluate_predictions(
    rows: list[dict[str, Any]],
    predictions: dict[str, list[dict[str, Any]]],
) -> dict[str, float]:
    """Micro character-level precision/recall/F1."""
    totals = {"tp": 0, "fp": 0, "fn": 0}
    for row in rows:
        pred_spans = trim_spans_whitespace(row["output"], predictions.get(str(row["id"]), []))
        gold_spans = trim_spans_whitespace(row["output"], parse_gold_spans(row))
        metrics = char_level_prf(pred_spans, gold_spans, len(row["output"]))
        totals["tp"] += metrics["tp"]
        totals["fp"] += metrics["fp"]
        totals["fn"] += metrics["fn"]
    p = totals["tp"] / (totals["tp"] + totals["fp"]) if (totals["tp"] + totals["fp"]) else 0.0
    r = totals["tp"] / (totals["tp"] + totals["fn"]) if (totals["tp"] + totals["fn"]) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f1, **totals}


def row_type(row: dict[str, Any]) -> str:
    return str(row.get("hallucination_type") or row.get("corruption_type") or "clean")


def summarize_mixed_test(rows: list[dict[str, Any]]) -> dict[str, Any]:
    clean = [r for r in rows if row_type(r) == "clean"]
    corrupted = [r for r in rows if row_type(r) != "clean"]
    by_type: dict[str, int] = {}
    for row in corrupted:
        by_type[row_type(row)] = by_type.get(row_type(row), 0) + 1
    return {
        "n_total": len(rows),
        "n_clean": len(clean),
        "n_corrupted": len(corrupted),
        "by_type": by_type,
    }


def evaluate_corruption_type_mix(
    rows: list[dict[str, Any]],
    predictions: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Evaluate each corruption type together with all clean rows."""
    clean = [r for r in rows if row_type(r) == "clean"]
    types = sorted({row_type(r) for r in rows if row_type(r) != "clean"})
    out: list[dict[str, Any]] = []
    for typ in types:
        corrupted = [r for r in rows if row_type(r) == typ]
        chosen = corrupted + clean
        metrics = evaluate_predictions(chosen, predictions)
        out.append({
            "hallucination_type": typ,
            "n": len(chosen),
            "n_corrupted": len(corrupted),
            "n_clean": len(clean),
            **metrics,
        })
    return out
