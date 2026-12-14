"""Apply a training-free fact-check rule to saved predictions.

Whenever a chosen fact-mismatch flag fires for a pair, the prediction becomes
label 0 (not a paraphrase); otherwise the model's prediction is kept. This is
the no-training counterpart to the feature-augmented model, in the spirit of
Peng et al. (2022), whose alignment score also needs no training.

    python code/scripts/rule_veto.py --split dev --source output/m3/predictions/m3-dev/m2 \
        --name baseline-veto --output-dir predictions/ext3/dev

Reads ``SOURCE-<dataset>.tsv`` and writes ``<output-dir>/<name>-<dataset>.tsv``
for every dataset of the split, ready for code/scripts/compare_runs.py.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_m3 import ROOT, datasets, sha256
from fact_features import SLOTS, mismatches
from score import read_labels

DEFAULT_FLAGS = ["number", "year", "negation", "modality"]


def veto(gold_path, predictions, flags):
    """Return ({id: label}, number of predictions changed from 1 to 0)."""
    with Path(gold_path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))
    id_column = "id" if "id" in rows[0] else "pair_id"
    result, changed = {}, 0
    for row in rows:
        pair_id = row[id_column]
        label = predictions[pair_id]
        if label == 1:
            fired = mismatches(row["sentence1"], row["sentence2"])
            if any(fired[flag] for flag in flags):
                label, changed = 0, changed + 1
        result[pair_id] = label
    return id_column, result, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="prediction prefix, e.g. output/m3/predictions/m3-dev/m2")
    parser.add_argument("--name", required=True, help="run name for the output files")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--flags", default=",".join(DEFAULT_FLAGS),
                        help=f"comma-separated flags that trigger the rule; choices: {', '.join(SLOTS)}")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    flags = [flag.strip() for flag in args.flags.split(",") if flag.strip()]
    if not flags or set(flags) - set(SLOTS):
        parser.error(f"--flags must be a non-empty subset of {SLOTS}")
    try:
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=True)
        records = []
        for dataset, gold in datasets(args.data_dir.resolve(), args.split).items():
            source = args.source.parent / f"{args.source.name}-{dataset}.tsv"
            id_column, labels, changed = veto(gold, read_labels(source), flags)
            target = output / f"{args.name}-{dataset}.tsv"
            with target.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle, delimiter="\t")
                writer.writerow([id_column, "label"])
                writer.writerows(labels.items())
            records.append({"dataset": dataset, "source": source.name, "source_sha256": sha256(source),
                            "predictions": target.name, "predictions_sha256": sha256(target),
                            "changed_to_0": changed})
            print(f"{args.name}: {dataset}: {changed} predictions changed to 0")
        (output / f"{args.name}-run.json").write_text(json.dumps(
            {"name": args.name, "split": args.split, "rule": "label 0 when any listed flag fires",
             "flags": flags, "artifacts": records}, indent=2) + "\n")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"rule_veto.py: {error}\n")


if __name__ == "__main__":
    main()
