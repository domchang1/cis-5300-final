"""Evaluate local M2/M3 checkpoints on identical inputs and write comparison tables."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from score import accuracy, f1, read_labels


def datasets(data_dir, split):
    if split == "dev":
        return {"paws-dev": data_dir / "paws_wiki/dev.tsv",
                "facts-dev": data_dir / "fact_sensitive/dev.tsv"}
    return {"paws-test": data_dir / "paws_wiki/test.tsv",
            "facts-test": data_dir / "fact_sensitive/test.tsv",
            "facts-challenge": data_dir / "fact_sensitive/challenge.tsv",
            "sentence-smith-chatgpt": data_dir / "sentence_smith/chatgpt_source.tsv"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def score_predictions(gold_path, prediction_path):
    gold, predictions = read_labels(gold_path), read_labels(prediction_path)
    result = {"n": len(gold), "accuracy": accuracy(gold, predictions),
              "f1": f1(gold, predictions), "by_edit_type": {}}
    with gold_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        if "edit_type" in reader.fieldnames:
            grouped_gold, groups = read_labels(gold_path, "edit_type")
            counts = defaultdict(list)
            for pair_id, group in groups.items():
                counts[group].append(pair_id)
            for group, ids in sorted(counts.items()):
                result["by_edit_type"][group] = {
                    "n": len(ids),
                    "accuracy": sum(grouped_gold[i] == predictions[i] for i in ids) / len(ids),
                }
    return result


def checkpoint_info(path):
    config = path / "config.json"
    weights = sorted({*path.glob("*.safetensors"), *path.glob("pytorch_model*.bin")})
    if not path.is_dir() or not config.is_file() or not weights:
        raise ValueError(f"{path}: expected a local save_pretrained checkpoint with config.json and model weights")
    if not (path / "tokenizer.json").is_file() and not (
        (path / "vocab.json").is_file() and (path / "merges.txt").is_file()
    ):
        raise ValueError(f"{path}: missing RoBERTa tokenizer files; restore the full M2/M3 checkpoint folder")
    return {"path": str(path), "config_sha256": sha256(config),
            "weights_sha256": {p.name: sha256(p) for p in weights}}


def prediction_command(model_path, gold_path, prediction_path, args):
    command = [sys.executable, str(ROOT / "code/strong-baseline.py"), "predict",
               "--model-dir", str(model_path), "--input", str(gold_path),
               "--output", str(prediction_path), "--batch-size", str(args.batch_size),
               "--max-length", str(args.max_length)]
    if args.fp16:
        command.append("--fp16")
    return command


def render_markdown(results, split):
    lines = [f"# M3 comparison ({split})", "",
             "Scores are recomputed from prediction TSVs with the project's code/score.py functions.",
             "Accuracy/F1 are fractions. Deltas are M3 minus M2 in percentage points.", ""]
    models = list(next(iter(results.values())))
    if models == ["m2", "m3"]:
        lines += ["| Dataset | N | M2 accuracy | M3 accuracy | Delta (pp) | M2 F1 | M3 F1 | Delta F1 (pp) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for dataset, scores in results.items():
            a, b = scores["m2"], scores["m3"]
            lines.append(f"| {dataset} | {a['n']} | {a['accuracy']:.4f} | {b['accuracy']:.4f} | {(b['accuracy']-a['accuracy'])*100:+.2f} | {a['f1']:.4f} | {b['f1']:.4f} | {(b['f1']-a['f1'])*100:+.2f} |")
    else:
        lines += ["| Dataset | Model | N | Accuracy | F1 |", "|---|---|---:|---:|---:|"]
        for dataset, scores in results.items():
            for model, score in scores.items():
                lines.append(f"| {dataset} | {model} | {score['n']} | {score['accuracy']:.4f} | {score['f1']:.4f} |")
    for dataset, scores in results.items():
        if not scores[models[0]]["by_edit_type"]:
            continue
        lines += ["", f"## {dataset}: edit types", "",
                  "Read factual-edit rejection together with acceptance of `paraphrase` rows.", ""]
        if models == ["m2", "m3"]:
            lines += ["| Edit type | N | M2 accuracy | M3 accuracy | Delta (pp) |", "|---|---:|---:|---:|---:|"]
            for group, a in scores["m2"]["by_edit_type"].items():
                b = scores["m3"]["by_edit_type"][group]
                lines.append(f"| {group} | {a['n']} | {a['accuracy']:.4f} | {b['accuracy']:.4f} | {(b['accuracy']-a['accuracy'])*100:+.2f} |")
        else:
            lines += ["| Edit type | N | M2 accuracy |", "|---|---:|---:|"]
            for group, a in scores["m2"]["by_edit_type"].items():
                lines.append(f"| {group} | {a['n']} | {a['accuracy']:.4f} |")
    return "\n".join(lines) + "\n"


def run(args):
    selected = datasets(args.data_dir.resolve(), args.split)
    models = {"m2": args.baseline_model.resolve()}
    if args.extension_model:
        models["m3"] = args.extension_model.resolve()
        if models["m2"] == models["m3"]:
            raise ValueError("M2 and M3 must be different checkpoint directories")
    output = args.output_dir.resolve() if args.output_dir else ROOT / "predictions/m3-evaluation" / args.split
    commands = []
    for dataset, gold_path in selected.items():
        read_labels(gold_path)  # fail before model inference if gold IDs/labels are invalid
        for model, model_path in models.items():
            prediction_path = output / f"{model}-{dataset}.tsv"
            commands.append((dataset, model, gold_path, prediction_path,
                             prediction_command(model_path, gold_path, prediction_path, args)))
    if args.dry_run:
        print(json.dumps({"mode": "dry-run", "split": args.split,
                          "output_dir": str(output), "commands": [c[-1] for c in commands]}, indent=2))
        return
    if not args.score_only and output.exists() and any(output.iterdir()) and not args.overwrite:
        raise ValueError(f"{output} is not empty; choose another --output-dir or explicitly use --overwrite")
    if args.score_only:
        for _, _, _, path, _ in commands:
            if not path.is_file():
                raise ValueError(f"Missing predictions: {path}")
        # Scoring saved predictions does not prove which checkpoint generated them.
        checkpoints = {name: {"path": str(path), "identity_verified": False} for name, path in models.items()}
    else:
        checkpoints = {name: checkpoint_info(path) for name, path in models.items()}
    output.mkdir(parents=True, exist_ok=True)
    results, provenance = {}, []
    for dataset, model, gold_path, prediction_path, command in commands:
        if not args.score_only:
            print(f"Predicting {model}: {dataset}", flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
        score = score_predictions(gold_path, prediction_path)
        results.setdefault(dataset, {})[model] = score
        provenance.append({"dataset": dataset, "model": model,
                           "gold_path": str(gold_path), "gold_sha256": sha256(gold_path),
                           "predictions_path": str(prediction_path), "predictions_sha256": sha256(prediction_path),
                           "command": command if not args.score_only else None})
    versions = {"python": sys.version}
    for package in ("torch", "transformers"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unavailable"
    (output / "scores.json").write_text(json.dumps(results, indent=2) + "\n")
    (output / "comparison.md").write_text(render_markdown(results, args.split))
    record_path = output / ("rescoring.json" if args.score_only else "run.json")
    record_path.write_text(json.dumps({
        "utc_time": datetime.now(timezone.utc).isoformat(), "git_commit": commit,
        "mode": "score-only" if args.score_only else "predict-and-score",
        "split": args.split, "batch_size": args.batch_size, "max_length": args.max_length,
        "fp16_requested": args.fp16, "versions": versions,
        "checkpoints": checkpoints, "artifacts": provenance,
    }, indent=2) + "\n")
    with (output / "scores.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["dataset", "model", "n", "accuracy", "f1"])
        for dataset, scores in results.items():
            for model, score in scores.items():
                writer.writerow([dataset, model, score["n"], f"{score['accuracy']:.6f}", f"{score['f1']:.6f}"])
    print(f"Saved comparison, scores, predictions and run record in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-model", type=Path, required=True, help="local M2 save_pretrained folder")
    parser.add_argument("--extension-model", type=Path, help="local M3 folder; omit for baseline-only evaluation")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--fp16", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true", help="print planned commands without loading a model or writing files")
    modes.add_argument("--score-only", action="store_true", help="score existing prediction TSVs; no checkpoint or PyTorch required")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing evaluation run")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_length < 1:
        parser.error("batch size and maximum length must be positive")
    try:
        run(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"evaluate_m3.py: {error}\n")


if __name__ == "__main__":
    main()
