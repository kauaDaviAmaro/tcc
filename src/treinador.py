"""Treinamento NER com BERTimbau para anonimização LGPD."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import evaluate
from datasets import Dataset, DatasetDict
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

MODEL_NAME = "neuralmind/bert-base-portuguese-cased"
OUTPUT_DIR = Path("models/bert_ner_lgpd")
DEFAULT_EXPORT_PATH = Path("data/03_annotated/export.json")


def setup_logging() -> None:
    """Configura logs para facilitar o acompanhamento do treinamento."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def extract_spans_from_task(task: dict[str, Any]) -> list[dict[str, Any]]:
    """Extrai spans de uma task exportada pelo Label Studio.

    Suporta datasets exportados com `annotations` (manual) e `predictions`.
    """
    span_list: list[dict[str, Any]] = []
    sources = []
    if isinstance(task.get("annotations"), list):
        sources.extend(task["annotations"])
    if isinstance(task.get("predictions"), list):
        sources.extend(task["predictions"])

    for source in sources:
        for item in source.get("result", []):
            if item.get("type") != "labels":
                continue
            value = item.get("value", {})
            labels = value.get("labels", [])
            if not labels:
                continue
            span_list.append(
                {
                    "start": int(value["start"]),
                    "end": int(value["end"]),
                    "label": str(labels[0]),
                }
            )

    span_list.sort(key=lambda span: (span["start"], span["end"]))
    return span_list


def assign_bio_tags(text: str, spans: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """Converte texto + spans em lista de tokens e tags BIO por token."""
    token_matches = list(re.finditer(r"\S+", text))
    tokens = [match.group(0) for match in token_matches]
    tags = ["O"] * len(tokens)

    for span in spans:
        start, end = int(span["start"]), int(span["end"])
        label = str(span["label"]).upper()

        overlapping_indices: list[int] = []
        for idx, match in enumerate(token_matches):
            token_start, token_end = match.start(), match.end()
            overlap = max(token_start, start) < min(token_end, end)
            if overlap:
                overlapping_indices.append(idx)

        for position, token_idx in enumerate(overlapping_indices):
            prefix = "B" if position == 0 else "I"
            tags[token_idx] = f"{prefix}-{label}"

    return tokens, tags


def parse_label_studio_export(export_path: Path) -> list[dict[str, list[str]]]:
    """Lê export do Label Studio e converte para tokens + ner_tags."""
    logging.info("Carregando dados anotados de %s", export_path)
    with export_path.open("r", encoding="utf-8") as reader:
        payload = json.load(reader)

    if not isinstance(payload, list):
        raise ValueError("O arquivo exportado precisa ser uma lista de tarefas.")

    examples: list[dict[str, list[str]]] = []
    for task in payload:
        data = task.get("data", {})
        text = str(data.get("text", "")).strip()
        if not text:
            continue
        spans = extract_spans_from_task(task)
        tokens, ner_tags = assign_bio_tags(text, spans)
        if not tokens:
            continue
        examples.append({"tokens": tokens, "ner_tags": ner_tags})

    if not examples:
        raise ValueError("Nenhum exemplo válido encontrado no export do Label Studio.")

    logging.info("Exemplos carregados: %d", len(examples))
    return examples


def build_label_maps(examples: list[dict[str, list[str]]]) -> tuple[dict[str, int], dict[int, str]]:
    """Cria mapeamento label->id e id->label."""
    labels = {"O"}
    for example in examples:
        labels.update(example["ner_tags"])

    sorted_labels = ["O"] + sorted(label for label in labels if label != "O")
    label2id = {label: idx for idx, label in enumerate(sorted_labels)}
    id2label = {idx: label for label, idx in label2id.items()}
    logging.info("Total de labels: %d", len(sorted_labels))
    return label2id, id2label


def build_dataset(examples: list[dict[str, list[str]]]) -> DatasetDict:
    """Cria dataset Hugging Face e split treino/validação."""
    logging.info("Construindo Dataset e split treino/validação...")
    dataset = Dataset.from_list(examples)
    split_data = dataset.train_test_split(test_size=0.2, seed=42)
    return DatasetDict(
        {
            "train": split_data["train"],
            "validation": split_data["test"],
        }
    )


def tokenize_and_align_labels(
    examples: dict[str, list[list[str]]],
    tokenizer: AutoTokenizer,
    label2id: dict[str, int],
) -> dict[str, Any]:
    """Tokeniza e alinha labels para subtokens.

    - Tokens especiais recebem -100.
    - Subtokens de continuação também recebem -100.
    """
    tokenized = tokenizer(
        examples["tokens"],
        truncation=True,
        max_length=512,
        is_split_into_words=True,
    )

    all_labels: list[list[int]] = []
    for idx, ner_tags in enumerate(examples["ner_tags"]):
        word_ids = tokenized.word_ids(batch_index=idx)
        previous_word_id: int | None = None
        aligned: list[int] = []

        for word_id in word_ids:
            if word_id is None:
                aligned.append(-100)
            elif word_id != previous_word_id:
                aligned.append(label2id[ner_tags[word_id]])
            else:
                aligned.append(-100)
            previous_word_id = word_id

        all_labels.append(aligned)

    tokenized["labels"] = all_labels
    return tokenized


def build_metrics_fn(id2label: dict[int, str]) -> Any:
    """Retorna função compute_metrics para uso no Trainer."""
    metric = evaluate.load("seqeval")

    def compute_metrics(eval_pred: Any) -> dict[str, float]:
        predictions, labels = eval_pred
        prediction_ids = predictions.argmax(axis=2)

        true_predictions: list[list[str]] = []
        true_labels: list[list[str]] = []
        for pred_row, label_row in zip(prediction_ids, labels):
            row_preds: list[str] = []
            row_labels: list[str] = []
            for pred_id, label_id in zip(pred_row, label_row):
                if label_id == -100:
                    continue
                row_preds.append(id2label[int(pred_id)])
                row_labels.append(id2label[int(label_id)])
            true_predictions.append(row_preds)
            true_labels.append(row_labels)

        scores = metric.compute(predictions=true_predictions, references=true_labels)
        return {
            "precision": float(scores["overall_precision"]),
            "recall": float(scores["overall_recall"]),
            "f1": float(scores["overall_f1"]),
        }

    return compute_metrics


def run_training(export_path: Path = DEFAULT_EXPORT_PATH) -> None:
    """Executa pipeline completo de preparação e fine-tuning."""
    setup_logging()
    logging.info("Iniciando treinamento NER com BERTimbau...")

    examples = parse_label_studio_export(export_path)
    label2id, id2label = build_label_maps(examples)
    dataset = build_dataset(examples)

    logging.info("Carregando tokenizador: %s", MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    logging.info("Tokenizando e alinhando labels...")
    tokenized_dataset = dataset.map(
        lambda batch: tokenize_and_align_labels(batch, tokenizer=tokenizer, label2id=label2id),
        batched=True,
    )

    logging.info("Inicializando modelo de classificação de tokens...")
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
    )

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=2e-5,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=20,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=build_metrics_fn(id2label=id2label),
    )

    logging.info("Iniciando treinamento...")
    trainer.train()
    logging.info("Treinamento finalizado.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))
    logging.info("Modelo e tokenizador salvos em: %s", OUTPUT_DIR)


def main() -> None:
    """Ponto de entrada."""
    run_training()


if __name__ == "__main__":
    main()
