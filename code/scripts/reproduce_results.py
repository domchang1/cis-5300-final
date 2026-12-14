"""Re-score every submitted run and verify saved labels, hashes, and rule outputs.

Run from the submission root: python code/scripts/reproduce_results.py
Uses only Python's standard library. Does not train or load model checkpoints.
Original archived JSON records retain their historical pre-reorganization paths.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_m3 import ROOT, datasets, score_predictions, sha256
from score import read_labels
from rule_veto import DEFAULT_FLAGS, veto


RUN_NAMES = ["majority", "baseline", "ext1", "ext2-all", "ext2-all-matched", "ext2-heldout",
             "ext3-all", "ext3-heldout", "ext3-heldout-agnostic", "ext3-heldout-typed",
             "ext3-paws", "baseline-rule", "ext2-heldout-rule", "ext2-all-rule"]


def prefix(name, split):
    if name == "majority":
        return ROOT / f"output/simple/{split}/majority"
    if name in {"baseline", "ext1"}:
        return ROOT / f"output/m3/predictions/m3-{split}/{'m2' if name == 'baseline' else 'm3'}"
    family = "ext3" if name.startswith("ext3-") or name.endswith("-rule") else "ext2"
    return ROOT / f"output/{family}/predictions/{split}/{name}"


def check_equal(actual, expected, location):
    if actual.keys() != expected.keys():
        raise ValueError(f"{location}: metric/category fields differ")
    for k, value in actual.items():
        other = expected[k]
        if isinstance(value, dict):
            check_equal(value, other, f"{location}/{k}")
        elif isinstance(value, float):
            if abs(value - other) > 1e-12:
                raise ValueError(f"{location}/{k}: {value} != archived {other}")
        elif value != other:
            raise ValueError(f"{location}/{k}: {value} != archived {other}")


def load_expected(split):
    combined = {}
    for family in ("ext2", "ext3"):
        saved = json.loads((ROOT / f"output/{family}/{split}/scores.json").read_text())
        for dataset, values in saved["results"].items():
            for name, metrics in values.items():
                if name in combined.setdefault(dataset, {}):
                    check_equal(metrics, combined[dataset][name], f"duplicate archive/{split}/{dataset}/{name}")
                combined[dataset][name] = metrics
    return combined


def record(name, split):
    p = prefix(name, split)
    return json.loads((p.parent / ("run.json" if name in {"baseline", "ext1"} else f"{name}-run.json")).read_text())


def verify(output):
    result, files = {}, []
    train_counts = Counter(read_labels(ROOT / "data/paws_wiki/train.tsv").values())
    majority = min(train_counts, key=lambda label: (-train_counts[label], label))
    for split in ("dev", "test"):
        expected, result[split] = load_expected(split), {}
        records = {name: record(name, split) for name in RUN_NAMES if name != "majority"}
        for dataset, gold in datasets(ROOT / "data", split).items():
            labels = read_labels(gold)
            copied_gold = ROOT / f"output/gold/{dataset}.tsv"
            if read_labels(copied_gold) != labels:
                raise ValueError(f"{dataset}: submitted gold differs from original data")
            result[split][dataset] = {}
            gold_hash = sha256(gold)
            for name in RUN_NAMES:
                source = prefix(name, split)
                predictions = source.parent / f"{source.name}-{dataset}.tsv"
                values = read_labels(predictions)
                metrics = score_predictions(gold, predictions)  # strict ID/coverage and category validation
                if name == "majority":
                    if any(v != majority for v in values.values()):
                        raise ValueError(f"{predictions}: does not predict the training-majority class")
                else:
                    check_equal(metrics, expected[dataset][name], f"{split}/{dataset}/{name}")
                    model = "m2" if name == "baseline" else "m3" if name == "ext1" else None
                    matches = [a for a in records[name]["artifacts"]
                               if a["dataset"] == dataset and (model is None or a.get("model") == model)]
                    if len(matches) != 1:
                        raise ValueError(f"{name}/{dataset}: ambiguous provenance artifact")
                    artifact = matches[0]
                    if sha256(predictions) != artifact["predictions_sha256"]:
                        raise ValueError(f"{predictions}: archived prediction hash differs")
                    if "gold_sha256" in artifact and gold_hash != artifact["gold_sha256"]:
                        raise ValueError(f"{gold}: archived gold hash differs")
                    if name.endswith("-rule"):
                        base = name.removesuffix("-rule")
                        base_prefix = prefix(base, split)
                        original = base_prefix.parent / f"{base_prefix.name}-{dataset}.tsv"
                        if sha256(original) != artifact["source_sha256"]:
                            raise ValueError(f"{original}: rule source hash differs")
                        _, replayed, changed = veto(gold, read_labels(original), DEFAULT_FLAGS)
                        if replayed != values or changed != artifact["changed_to_0"]:
                            raise ValueError(f"{name}/{dataset}: replayed veto differs")
                result[split][dataset][name] = metrics
                files.append({"run": name, "dataset": dataset, "n": metrics["n"],
                              "path": str(predictions.relative_to(ROOT)), "sha256": sha256(predictions)})
    if output:
        output.mkdir(parents=True, exist_ok=True)
        (output / "scores.json").write_text(json.dumps(result, indent=2) + "\n")
        for split, sets in result.items():
            lines = [f"# Reproduced {split} scores", "", "Accuracy in percent / positive-class F1 as a fraction.",
                     "Scores re-evaluate archived labels; they do not rerun inference or training.", "",
                     "| Run | " + " | ".join(sets) + " |",
                     "|---|" + "---:|" * len(sets)]
            for name in RUN_NAMES:
                cells = [f"{sets[d][name]['accuracy']*100:.2f} / {sets[d][name]['f1']:.4f}" for d in sets]
                lines.append(f"| {name} | " + " | ".join(cells) + " |")
            (output / f"{split}.md").write_text("\n".join(lines) + "\n")
        (output / "verification.json").write_text(json.dumps({
            "status": "passed", "prediction_files": len(files), "rows": sum(f["n"] for f in files),
            "checks": ["ID and label coverage", "original/copied gold equality", "accuracy and F1",
                       "per-edit accuracy", "archived prediction and gold hashes", "all rule outputs replayed"],
            "scope": "Archived outputs only; no checkpoint inference, retraining, or independent semantic annotation.",
            "files": files}, indent=2) + "\n")
    print(f"Verified {len(files)} prediction files / {sum(f['n'] for f in files):,} rows; "
          "all archived scores and veto outputs match.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "predictions/reproduced")
    parser.add_argument("--verify-only", action="store_true", help="verify without writing regenerated tables")
    args = parser.parse_args()
    try:
        destination = None if args.verify_only else args.output_dir.resolve()
        if destination and destination.is_relative_to(ROOT / "output"):
            raise ValueError("choose a scratch --output-dir outside output/ to preserve the submitted archive")
        verify(destination)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"reproduce_results.py: {exc}\n")


if __name__ == "__main__":
    main()
