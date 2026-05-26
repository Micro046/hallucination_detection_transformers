from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

from lettuce_baseline import (
    CHECKPOINTS_DIR,
    char_level_prf,
    merge_char_positions_to_spans,
    parse_gold_spans,
    trim_spans_whitespace,
)


@dataclass
class ToolAwareDeBERTaConfig:
    model_name: str = "microsoft/deberta-v3-base"
    max_length: int = 512
    num_epochs: int = 8
    batch_size: int = 4
    grad_accum_steps: int = 2
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    threshold: float = 0.5
    contradiction_oversample: int = 1
    seed: int = 42


def default_model_dir(run_name: str) -> Path:
    return CHECKPOINTS_DIR / f"{run_name}_model"


def default_preds_path(run_name: str) -> Path:
    return CHECKPOINTS_DIR / f"{run_name}_test_predictions.jsonl"


def row_type(row: dict[str, Any]) -> str:
    return str(row.get("hallucination_type") or row.get("corruption_type") or "clean")


def build_text(row: dict[str, Any]) -> tuple[str, str]:
    tools = row.get("available_tools") or row.get("tool_names") or ""
    if not isinstance(tools, str):
        tools = json.dumps(tools, ensure_ascii=False)
    prefix = (
        "[QUERY]\n"
        f"{row.get('query', '')}\n\n"
        "[AVAILABLE_TOOLS]\n"
        f"{tools}\n\n"
        "[TOOL_CALL]\n"
        f"{row.get('tool_call', '')}\n\n"
        "[TOOL_OUTPUT]\n"
        f"{row.get('context', '')}\n\n"
        "[ANSWER]\n"
    )
    answer = str(row.get("output", ""))
    return prefix, prefix + answer


def char_mask(answer: str, spans: list[dict[str, Any]]) -> list[int]:
    mask = [0] * len(answer)
    for span in spans:
        for i in range(max(0, int(span["start"])), min(len(answer), int(span["end"]))):
            mask[i] = 1
    return mask


def encode_row(
    row: dict[str, Any],
    tokenizer: Any,
    max_length: int,
    with_labels: bool,
) -> dict[str, Any]:
    prefix, text = build_text(row)
    answer = str(row.get("output", ""))
    answer_start = len(prefix)
    enc = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
        add_special_tokens=True,
    )
    offsets = [tuple(x) for x in enc.pop("offset_mapping")]
    labels: list[int] = []
    if with_labels:
        gold = parse_gold_spans(row)
        mask = char_mask(answer, gold)
        for start, end in offsets:
            if start == end == 0 or end <= answer_start:
                labels.append(-100)
                continue
            a_start = max(0, start - answer_start)
            a_end = min(len(answer), end - answer_start)
            if a_start >= a_end:
                labels.append(-100)
            else:
                labels.append(1 if any(mask[a_start:a_end]) else 0)
        enc["labels"] = labels
    enc["offsets"] = offsets
    enc["answer_start"] = answer_start
    return enc


def pad_batch(batch: list[dict[str, Any]], tokenizer: Any) -> dict[str, torch.Tensor]:
    labels = [x.pop("labels", None) for x in batch]
    for x in batch:
        x.pop("offsets", None)
        x.pop("answer_start", None)
    padded = tokenizer.pad(batch, padding=True, return_tensors="pt")
    if labels[0] is not None:
        max_len = padded["input_ids"].shape[1]
        padded_labels = []
        for lab in labels:
            padded_labels.append(lab + [-100] * (max_len - len(lab)))
        padded["labels"] = torch.tensor(padded_labels, dtype=torch.long)
    return padded


class ToolAwareDeBERTaDetector:
    def __init__(self, config: ToolAwareDeBERTaConfig | None = None, model_dir: Path | None = None):
        self.config = config or ToolAwareDeBERTaConfig()
        self.threshold = self.config.threshold
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        source = str(model_dir) if model_dir else self.config.model_name
        self.tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True)
        self.model = AutoModelForTokenClassification.from_pretrained(source, num_labels=2)
        self.model.to(self.device)
        self.model.eval()

    @classmethod
    def load(cls, model_dir: str | Path) -> "ToolAwareDeBERTaDetector":
        model_dir = Path(model_dir)
        cfg_path = model_dir / "toolaware_config.json"
        config = ToolAwareDeBERTaConfig(**json.loads(cfg_path.read_text())) if cfg_path.exists() else ToolAwareDeBERTaConfig()
        meta_path = model_dir / "train_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            config.threshold = float(meta.get("best_threshold", config.threshold))
        return cls(config=config, model_dir=model_dir)

    def _train_rows(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = list(rows)
        factor = max(1, int(self.config.contradiction_oversample))
        if factor > 1:
            extra = [r for r in rows if row_type(r) == "contradiction"] * (factor - 1)
            rows = rows + extra
        random.Random(self.config.seed).shuffle(rows)
        return rows

    def train(
        self,
        train_rows: list[dict[str, Any]],
        val_rows: list[dict[str, Any]],
        model_dir: str | Path,
        max_train_rows: int | None = None,
        max_val_rows: int | None = None,
    ) -> dict[str, Any]:
        start_time = time.time()
        random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)

        base_train_rows = train_rows if max_train_rows is None else train_rows[:max_train_rows]
        train_rows_os = self._train_rows(base_train_rows)
        val_rows = val_rows if max_val_rows is None else val_rows[:max_val_rows]

        train_features = [
            encode_row(r, self.tokenizer, self.config.max_length, with_labels=True)
            for r in train_rows_os
        ]
        loader = DataLoader(
            train_features,
            batch_size=self.config.batch_size,
            shuffle=True,
            collate_fn=lambda b: pad_batch(b, self.tokenizer),
        )

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        total_steps = max(1, len(loader) * self.config.num_epochs // self.config.grad_accum_steps)
        scheduler = get_linear_schedule_with_warmup(optimizer, 0, total_steps)

        best = {"best_val_f1": -1.0, "best_threshold": self.threshold, "best_epoch": 0, "best_val_loss": 0.0}
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, self.config.num_epochs + 1):
            self.model.train()
            optimizer.zero_grad(set_to_none=True)
            train_loss = 0.0
            for step, batch in enumerate(loader, start=1):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                loss = self.model(**batch).loss / self.config.grad_accum_steps
                loss.backward()
                train_loss += float(loss.detach().cpu())
                if step % self.config.grad_accum_steps == 0:
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            val_loss, val_f1, val_threshold = self.evaluate_val(val_rows)
            if val_f1 > best["best_val_f1"]:
                best = {
                    "best_epoch": epoch,
                    "best_val_loss": val_loss,
                    "best_val_f1": val_f1,
                    "best_threshold": val_threshold,
                }
                self.threshold = val_threshold
                self.model.save_pretrained(model_dir)
                self.tokenizer.save_pretrained(model_dir)
                (model_dir / "toolaware_config.json").write_text(json.dumps(asdict(self.config), indent=2))

            print(
                f"Epoch {epoch}: train_loss={train_loss / max(1, len(loader)):.6f}, "
                f"val_loss={val_loss:.6f}, val_f1={val_f1:.4f}, threshold={val_threshold:.2f}"
            )

        meta = {
            **best,
            "n_train": len(base_train_rows),
            "n_train_after_oversample": len(train_rows_os),
            "n_val": len(val_rows),
            "training_seconds": time.time() - start_time,
        }
        (model_dir / "train_meta.json").write_text(json.dumps(meta, indent=2))
        return meta

    def evaluate_val(self, rows: list[dict[str, Any]]) -> tuple[float, float, float]:
        thresholds = [x / 100 for x in range(5, 100, 5)]
        preds_by_threshold = {t: {} for t in thresholds}
        loss_sum = 0.0
        n_loss = 0
        self.model.eval()
        for row in rows:
            encoded = encode_row(row, self.tokenizer, self.config.max_length, with_labels=True)
            labels = torch.tensor([encoded["labels"]], dtype=torch.long, device=self.device)
            model_inputs = {
                "input_ids": torch.tensor([encoded["input_ids"]], dtype=torch.long, device=self.device),
                "attention_mask": torch.tensor([encoded["attention_mask"]], dtype=torch.long, device=self.device),
                "labels": labels,
            }
            if "token_type_ids" in encoded:
                model_inputs["token_type_ids"] = torch.tensor([encoded["token_type_ids"]], dtype=torch.long, device=self.device)
            with torch.inference_mode():
                out = self.model(**model_inputs)
            loss_sum += float(out.loss.detach().cpu())
            n_loss += 1
            probs = torch.softmax(out.logits[0], dim=-1)[:, 1].detach().cpu().tolist()
            for threshold in thresholds:
                preds_by_threshold[threshold][str(row["id"])] = self._spans_from_probs(row, encoded, probs, threshold)

        best_f1 = -1.0
        best_threshold = self.threshold
        for threshold, preds in preds_by_threshold.items():
            totals = {"tp": 0, "fp": 0, "fn": 0}
            for row in rows:
                pred = preds.get(str(row["id"]), [])
                gold = trim_spans_whitespace(row["output"], parse_gold_spans(row))
                m = char_level_prf(pred, gold, len(row["output"]))
                totals["tp"] += m["tp"]
                totals["fp"] += m["fp"]
                totals["fn"] += m["fn"]
            p = totals["tp"] / (totals["tp"] + totals["fp"]) if totals["tp"] + totals["fp"] else 0.0
            r = totals["tp"] / (totals["tp"] + totals["fn"]) if totals["tp"] + totals["fn"] else 0.0
            f1 = 2 * p * r / (p + r) if p + r else 0.0
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        return loss_sum / max(1, n_loss), best_f1, best_threshold

    def _spans_from_probs(
        self,
        row: dict[str, Any],
        encoded: dict[str, Any],
        probs: list[float],
        threshold: float,
    ) -> list[dict[str, Any]]:
        answer = str(row.get("output", ""))
        answer_start = int(encoded["answer_start"])
        positions: list[int] = []
        for prob, (start, end) in zip(probs, encoded["offsets"]):
            if prob < threshold or start == end == 0 or end <= answer_start:
                continue
            a_start = max(0, start - answer_start)
            a_end = min(len(answer), end - answer_start)
            positions.extend(range(a_start, a_end))
        return trim_spans_whitespace(answer, merge_char_positions_to_spans(answer, positions))

    def predict(self, row: dict[str, Any]) -> list[dict[str, Any]]:
        encoded = encode_row(row, self.tokenizer, self.config.max_length, with_labels=False)
        model_inputs = {
            "input_ids": torch.tensor([encoded["input_ids"]], dtype=torch.long, device=self.device),
            "attention_mask": torch.tensor([encoded["attention_mask"]], dtype=torch.long, device=self.device),
        }
        if "token_type_ids" in encoded:
            model_inputs["token_type_ids"] = torch.tensor([encoded["token_type_ids"]], dtype=torch.long, device=self.device)
        self.model.eval()
        with torch.inference_mode():
            logits = self.model(**model_inputs).logits[0]
        probs = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().tolist()
        return self._spans_from_probs(row, encoded, probs, self.threshold)


def predict_all(rows: list[dict[str, Any]], detector: ToolAwareDeBERTaDetector) -> dict[str, list[dict[str, Any]]]:
    predictions: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        predictions[str(row["id"])] = detector.predict(row)
    return predictions
