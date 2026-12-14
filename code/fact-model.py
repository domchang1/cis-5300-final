"""Fine-tune and run RoBERTa with explicit fact-comparison features (Extension 3).

Same recipe and command line as code/strong-baseline.py. The difference is the
classification head: the sentence-pair vector is joined with a small vector of
comparison features before the final layers.

Feature families, chosen with --features:

- typed, agnostic: fact-slot mismatch flags from code/scripts/fact_features.py
  (numbers, years, negation, modality, names), computed from the two sentences.
- align: token-alignment statistics computed from the encoder's own token
  vectors, after Peng, Weir and Weeds (2022). Each token is matched to its most
  similar token in the other sentence; a poorly matched token suggests that
  something in one sentence has no counterpart in the other.

    python code/fact-model.py train --train predictions/ext2/paws-plus-heldout.tsv \
        --dev data/paws_wiki/dev.tsv --output-dir checkpoints/roberta-ext3-heldout --fp16
    python code/fact-model.py predict --model-dir checkpoints/roberta-ext3-heldout \
        --input data/paws_wiki/test.tsv --output predictions/ext3-paws-test.tsv --fp16

The checkpoint folder holds the encoder (config.json, model.safetensors), the
tokenizer, the new head (fact_head.safetensors) and fact_config.json.
"""

import argparse
import csv
import importlib.util
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from fact_features import SYMBOLIC_FAMILIES, feature_names, pair_features

_spec = importlib.util.spec_from_file_location("strong_baseline", ROOT / "strong-baseline.py")
baseline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(baseline)

FAMILIES = ["typed", "agnostic", "align"]
ALIGN_NAMES = [f"{direction}_{stat}" for direction in ("s1_to_s2", "s2_to_s1")
               for stat in ("mean_gap", "max_gap", "top3_gap")]
ALIGN_SCALE = 5.0  # gaps (1 - cosine) are small; scale them to the range of the 0/1 flags
PROJECTION_SIZE = 64


def parse_families(text):
    families = [name.strip() for name in text.split(",") if name.strip()]
    if not families or set(families) - set(FAMILIES) or len(set(families)) != len(families):
        raise ValueError(f"--features must be a non-empty, non-repeating subset of {FAMILIES}")
    return [name for name in FAMILIES if name in families]  # fixed order


def alignment_features(torch, hidden, input_ids, attention_mask, bos_id, eos_id):
    """Six alignment statistics per pair from final-layer token vectors.

    RoBERTa encodes a pair as <s> A </s></s> B </s>. For every token of A, take
    its highest cosine similarity to any token of B, and turn it into a gap
    (1 - similarity). Report the mean gap, the largest gap, and the mean of the
    three largest gaps; then the same from B to A.
    """
    is_eos = input_ids == eos_id
    seen_eos = is_eos.cumsum(dim=1)
    content = (attention_mask == 1) & ~is_eos & (input_ids != bos_id)
    masks = (content & (seen_eos == 0), content & (seen_eos == 2))
    vectors = torch.nn.functional.normalize(hidden.float(), dim=-1)
    similarity = vectors @ vectors.transpose(1, 2)  # batch x tokens x tokens
    features = []
    for source, target in (masks, masks[::-1]):
        best = similarity.masked_fill(~target.unsqueeze(1), -1.0).max(dim=2).values
        gap = (1.0 - best).masked_fill(~source, 0.0)  # non-source positions count as perfectly matched
        count = source.sum(dim=1).clamp(min=1)
        top = gap.topk(min(3, gap.shape[1]), dim=1).values
        features += [gap.sum(dim=1) / count, top[:, 0], top.sum(dim=1) / count.clamp(max=top.shape[1])]
    return torch.stack(features, dim=1) * ALIGN_SCALE


def build_model(torch, encoder, families, bos_id, eos_id):
    class FactPairClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.families = families
            self.use_align = "align" in families
            size = len(feature_names([f for f in families if f != "align"]))
            size += len(ALIGN_NAMES) if self.use_align else 0
            hidden = encoder.config.hidden_size
            dropout = encoder.config.hidden_dropout_prob
            self.head = torch.nn.ModuleDict({
                "features": torch.nn.Linear(size, PROJECTION_SIZE),
                "dense": torch.nn.Linear(hidden + PROJECTION_SIZE, hidden),
                "output": torch.nn.Linear(hidden, 2),
            })
            self.dropout = torch.nn.Dropout(dropout)
            for layer in self.head.values():
                layer.weight.data.normal_(mean=0.0, std=encoder.config.initializer_range)
                layer.bias.data.zero_()

        def forward(self, input_ids, attention_mask, symbolic=None, labels=None):
            hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            parts = [] if symbolic is None else [symbolic.float()]
            if self.use_align:
                parts.append(alignment_features(torch, hidden, input_ids, attention_mask, bos_id, eos_id))
            features = torch.tanh(self.head["features"](torch.cat(parts, dim=1)))
            pooled = torch.cat([self.dropout(hidden[:, 0].float()), features], dim=1)
            logits = self.head["output"](self.dropout(torch.tanh(self.head["dense"](pooled))))
            loss = None if labels is None else torch.nn.functional.cross_entropy(logits, labels)
            return loss, logits

    return FactPairClassifier()


def add_symbolic(rows, families):
    """Compute the symbolic feature vector of every pair once, from the sentences only."""
    symbolic = [f for f in families if f != "align"]
    for row in rows:
        row["_facts"] = pair_features(row["sentence1"], row["sentence2"], symbolic) if symbolic else None


def model_inputs(tokenizer, rows, max_length, device, torch, with_labels):
    inputs = baseline.encoded_batch(tokenizer, rows, max_length, device, torch, with_labels)
    if rows[0]["_facts"] is not None:
        inputs["symbolic"] = torch.tensor([row["_facts"] for row in rows], dtype=torch.float, device=device)
    return inputs


def save(model, tokenizer, families, output_dir, base_model):
    from safetensors.torch import save_file

    model.encoder.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    save_file({name: tensor.detach().cpu().contiguous() for name, tensor in model.head.state_dict().items()},
              str(output_dir / "fact_head.safetensors"))
    names = feature_names([f for f in families if f != "align"]) + (ALIGN_NAMES if "align" in families else [])
    (output_dir / "fact_config.json").write_text(json.dumps(
        {"base_model": base_model, "families": families, "feature_names": names,
         "projection_size": PROJECTION_SIZE, "align_scale": ALIGN_SCALE}, indent=2) + "\n")


def load(model_dir, device, torch):
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer

    config = json.loads((model_dir / "fact_config.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    encoder = AutoModel.from_pretrained(model_dir, add_pooling_layer=False)
    model = build_model(torch, encoder, config["families"], tokenizer.bos_token_id, tokenizer.eos_token_id)
    model.head.load_state_dict(load_file(str(model_dir / "fact_head.safetensors")))
    return model.to(device), tokenizer, config["families"]


def predict_labels(model, tokenizer, rows, args, device, torch):
    model.eval()
    labels = []
    with torch.no_grad():
        for batch in baseline.batches(rows, args.batch_size):
            inputs = model_inputs(tokenizer, batch, args.max_length, device, torch, False)
            with baseline.autocast(torch, device, args.fp16):
                _, logits = model(**inputs)
            labels += logits.argmax(dim=-1).tolist()
    return labels


def evaluate(model, tokenizer, rows, args, device, torch):
    """Return (accuracy, paraphrase-class F1) on labeled rows."""
    predictions = predict_labels(model, tokenizer, rows, args, device, torch)
    gold = [int(row["label"]) for row in rows]
    tp = sum(p == 1 and g == 1 for p, g in zip(predictions, gold))
    fp = sum(p == 1 and g == 0 for p, g in zip(predictions, gold))
    fn = sum(p == 0 and g == 1 for p, g in zip(predictions, gold))
    f1 = 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)
    return sum(p == g for p, g in zip(predictions, gold)) / len(rows), f1


def train(args):
    import torch
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    families = parse_families(args.features)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    _, train_rows = baseline.read_pairs(args.train)
    _, dev_rows = baseline.read_pairs(args.dev)
    if args.max_train_rows:
        train_rows = random.Random(args.seed).sample(train_rows, min(args.max_train_rows, len(train_rows)))
    add_symbolic(train_rows, families)
    add_symbolic(dev_rows, families)
    device = baseline.device_for(torch)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    encoder = AutoModel.from_pretrained(args.model_name, add_pooling_layer=False)
    model = build_model(torch, encoder, families, tokenizer.bos_token_id, tokenizer.eos_token_id).to(device)
    head_rate = args.head_learning_rate or args.learning_rate
    optimizer = torch.optim.AdamW(
        [{"params": model.encoder.parameters(), "lr": args.learning_rate},
         {"params": model.head.parameters(), "lr": head_rate}],
        weight_decay=args.weight_decay,
    )
    total_steps = args.epochs * ((len(train_rows) + args.batch_size - 1) // args.batch_size)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(args.warmup_ratio * total_steps), total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16 and device.type == "cuda")
    best_accuracy = -1.0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"features={','.join(families)} train_pairs={len(train_rows)} device={device.type} "
          f"learning_rate={args.learning_rate} head_learning_rate={head_rate}", flush=True)

    for epoch in range(1, args.epochs + 1):
        random.shuffle(train_rows)
        model.train()
        for batch in baseline.batches(train_rows, args.batch_size):
            optimizer.zero_grad()
            inputs = model_inputs(tokenizer, batch, args.max_length, device, torch, True)
            with baseline.autocast(torch, device, args.fp16):
                loss, _ = model(**inputs)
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
            save(model, tokenizer, families, args.output_dir, args.model_name)
    print(f"best_dev_accuracy={best_accuracy:.4f} checkpoint={args.output_dir}")


def predict(args):
    import torch

    id_column, rows = baseline.read_pairs(args.input, require_labels=False)
    device = baseline.device_for(torch)
    model, tokenizer, families = load(args.model_dir, device, torch)
    add_symbolic(rows, families)
    labels = predict_labels(model, tokenizer, rows, args, device, torch)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow([id_column, "label"])
        writer.writerows((row[id_column], label) for row, label in zip(rows, labels))
    print(f"Wrote {len(rows)} predictions to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train")
    train_parser.add_argument("--train", type=Path, required=True)
    train_parser.add_argument("--dev", type=Path, required=True)
    train_parser.add_argument("--output-dir", type=Path, required=True)
    train_parser.add_argument("--features", default="typed,agnostic,align",
                              help=f"comma-separated feature families from: {', '.join(FAMILIES)}")
    train_parser.add_argument("--model-name", default="FacebookAI/roberta-base")
    train_parser.add_argument("--epochs", type=int, default=3)
    train_parser.add_argument("--learning-rate", type=float, default=2e-5)
    train_parser.add_argument("--head-learning-rate", type=float,
                              help="learning rate for the new head; default is --learning-rate")
    train_parser.add_argument("--batch-size", type=int, default=16)
    train_parser.add_argument("--max-length", type=int, default=128)
    train_parser.add_argument("--warmup-ratio", type=float, default=0.06)
    train_parser.add_argument("--weight-decay", type=float, default=0.01)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--max-train-rows", type=int, help="train on a random sample (smoke tests only)")
    train_parser.add_argument("--fp16", action="store_true", help="mixed precision on CUDA")

    predict_parser = commands.add_parser("predict")
    predict_parser.add_argument("--model-dir", type=Path, required=True)
    predict_parser.add_argument("--input", type=Path, required=True)
    predict_parser.add_argument("--output", type=Path, required=True)
    predict_parser.add_argument("--batch-size", type=int, default=16)
    predict_parser.add_argument("--max-length", type=int, default=128)
    predict_parser.add_argument("--fp16", action="store_true", help="mixed precision on CUDA")

    args = parser.parse_args()
    try:
        train(args) if args.command == "train" else predict(args)
    except ValueError as error:
        parser.exit(2, f"code/fact-model.py: {error}\n")


if __name__ == "__main__":
    main()
