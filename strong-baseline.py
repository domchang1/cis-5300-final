"""Fine-tune and run a RoBERTa sentence-pair classifier on PAWS-Wiki."""

import argparse
import csv
import random
from pathlib import Path


def read_pairs(path: Path, require_labels: bool = True) -> tuple[str, list[dict[str, str]]]:
    """Return the ID column name ("id" or "pair_id") and the rows of a pair TSV."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        fields = reader.fieldnames or []
        id_column = "id" if "id" in fields else "pair_id"
        required = {id_column, "sentence1", "sentence2"}
        if require_labels:
            required.add("label")
        if not required.issubset(fields):
            raise ValueError(
                f"{path} needs columns: id or pair_id, sentence1, sentence2"
                + (", label" if require_labels else "")
            )
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path} has no pairs")
    if require_labels and any(row["label"] not in {"0", "1"} for row in rows):
        raise ValueError(f"{path} has a label other than 0 or 1")
    return id_column, rows


def device_for(torch):
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def batches(rows, batch_size):
    for start in range(0, len(rows), batch_size):
        yield rows[start : start + batch_size]


def encoded_batch(tokenizer, rows, max_length, device, torch, with_labels):
    encoding = tokenizer(
        [row["sentence1"] for row in rows],
        [row["sentence2"] for row in rows],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    encoding = {name: tensor.to(device) for name, tensor in encoding.items()}
    if with_labels:
        encoding["labels"] = torch.tensor(
            [int(row["label"]) for row in rows], dtype=torch.long, device=device
        )
    return encoding


def evaluate(model, tokenizer, rows, args, device, torch):
    """Return (accuracy, paraphrase-class F1) on labeled rows."""
    model.eval()
    correct = tp = fp = fn = 0
    with torch.no_grad():
        for batch in batches(rows, args.batch_size):
            inputs = encoded_batch(tokenizer, batch, args.max_length, device, torch, True)
            with autocast(torch, device, args.fp16):
                predictions = model(**inputs).logits.argmax(dim=-1)
            labels = inputs["labels"]
            correct += (predictions == labels).sum().item()
            tp += ((predictions == 1) & (labels == 1)).sum().item()
            fp += ((predictions == 1) & (labels == 0)).sum().item()
            fn += ((predictions == 0) & (labels == 1)).sum().item()
    f1 = 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)
    return correct / len(rows), f1


def autocast(torch, device, enabled):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled and device.type == "cuda")


def train(args):
    import torch
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    _, train_rows = read_pairs(args.train)
    _, dev_rows = read_pairs(args.dev)
    device = device_for(torch)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=2
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    total_steps = args.epochs * ((len(train_rows) + args.batch_size - 1) // args.batch_size)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(args.warmup_ratio * total_steps), total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16 and device.type == "cuda")
    best_accuracy = -1.0
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        random.shuffle(train_rows)
        model.train()
        for batch in batches(train_rows, args.batch_size):
            optimizer.zero_grad()
            inputs = encoded_batch(tokenizer, batch, args.max_length, device, torch, True)
            with autocast(torch, device, args.fp16):
                loss = model(**inputs).loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
        dev_accuracy, dev_f1 = evaluate(model, tokenizer, dev_rows, args, device, torch)
        print(f"epoch={epoch} dev_accuracy={dev_accuracy:.4f} dev_f1={dev_f1:.4f}", flush=True)
        if dev_accuracy > best_accuracy:
            best_accuracy = dev_accuracy
            model.save_pretrained(args.output_dir)
            tokenizer.save_pretrained(args.output_dir)
    print(f"best_dev_accuracy={best_accuracy:.4f} checkpoint={args.output_dir}")


def predict(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    id_column, rows = read_pairs(args.input, require_labels=False)
    device = device_for(torch)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device)
    model.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow([id_column, "label"])
        with torch.no_grad():
            for batch in batches(rows, args.batch_size):
                inputs = encoded_batch(tokenizer, batch, args.max_length, device, torch, False)
                with autocast(torch, device, args.fp16):
                    labels = model(**inputs).logits.argmax(dim=-1).tolist()
                writer.writerows((row[id_column], label) for row, label in zip(batch, labels))
    print(f"Wrote {len(rows)} predictions to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train")
    train_parser.add_argument("--train", type=Path, required=True)
    train_parser.add_argument("--dev", type=Path, required=True)
    train_parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/roberta-base"))
    train_parser.add_argument("--model-name", default="FacebookAI/roberta-base")
    train_parser.add_argument("--epochs", type=int, default=3)
    train_parser.add_argument("--learning-rate", type=float, default=2e-5)
    train_parser.add_argument("--batch-size", type=int, default=16)
    train_parser.add_argument("--max-length", type=int, default=128)
    train_parser.add_argument("--warmup-ratio", type=float, default=0.06)
    train_parser.add_argument("--weight-decay", type=float, default=0.01)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--fp16", action="store_true", help="mixed precision on CUDA")

    predict_parser = commands.add_parser("predict")
    predict_parser.add_argument("--model-dir", type=Path, default=Path("checkpoints/roberta-base"))
    predict_parser.add_argument("--input", type=Path, required=True)
    predict_parser.add_argument("--output", type=Path, required=True)
    predict_parser.add_argument("--batch-size", type=int, default=16)
    predict_parser.add_argument("--max-length", type=int, default=128)
    predict_parser.add_argument("--fp16", action="store_true", help="mixed precision on CUDA")

    args = parser.parse_args()
    if args.command == "train":
        train(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
