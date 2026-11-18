"""Fine-tune and run a RoBERTa sentence-pair classifier on PAWS-Wiki."""

import argparse
import csv
import random
from pathlib import Path


def read_pairs(path: Path, require_labels: bool = True) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        required = {"id", "sentence1", "sentence2"}
        if require_labels:
            required.add("label")
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} needs columns: {', '.join(sorted(required))}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path} has no pairs")
    if require_labels and any(row["label"] not in {"0", "1"} for row in rows):
        raise ValueError(f"{path} has a label other than 0 or 1")
    return rows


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
    model.eval()
    correct = 0
    with torch.no_grad():
        for batch in batches(rows, args.batch_size):
            inputs = encoded_batch(tokenizer, batch, args.max_length, device, torch, True)
            predictions = model(**inputs).logits.argmax(dim=-1)
            correct += (predictions == inputs["labels"]).sum().item()
    return correct / len(rows)


def train(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_rows = read_pairs(args.train)
    dev_rows = read_pairs(args.dev)
    device = device_for(torch)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=2
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_accuracy = -1.0
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        random.shuffle(train_rows)
        model.train()
        for batch in batches(train_rows, args.batch_size):
            optimizer.zero_grad()
            inputs = encoded_batch(tokenizer, batch, args.max_length, device, torch, True)
            loss = model(**inputs).loss
            loss.backward()
            optimizer.step()
        dev_accuracy = evaluate(model, tokenizer, dev_rows, args, device, torch)
        print(f"epoch={epoch} dev_accuracy={dev_accuracy:.4f}")
        if dev_accuracy > best_accuracy:
            best_accuracy = dev_accuracy
            model.save_pretrained(args.output_dir)
            tokenizer.save_pretrained(args.output_dir)
    print(f"best_dev_accuracy={best_accuracy:.4f} checkpoint={args.output_dir}")


def predict(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    rows = read_pairs(args.input, require_labels=False)
    device = device_for(torch)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device)
    model.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["id", "label"])
        with torch.no_grad():
            for batch in batches(rows, args.batch_size):
                inputs = encoded_batch(tokenizer, batch, args.max_length, device, torch, False)
                labels = model(**inputs).logits.argmax(dim=-1).tolist()
                writer.writerows((row["id"], label) for row, label in zip(batch, labels))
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
    train_parser.add_argument("--seed", type=int, default=42)

    predict_parser = commands.add_parser("predict")
    predict_parser.add_argument("--model-dir", type=Path, default=Path("checkpoints/roberta-base"))
    predict_parser.add_argument("--input", type=Path, required=True)
    predict_parser.add_argument("--output", type=Path, required=True)
    predict_parser.add_argument("--batch-size", type=int, default=16)
    predict_parser.add_argument("--max-length", type=int, default=128)

    args = parser.parse_args()
    if args.command == "train":
        train(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
