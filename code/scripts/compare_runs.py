"""Score saved predictions from several runs on the same evaluation sets and compare them.

Each ``--run NAME=PREFIX`` points at prediction files ``PREFIX-<dataset>.tsv``.
The first run is the reference; every other run gets a change column against it.
No model or GPU is needed. Example (test split, archived baseline and Extension 1
plus a new Extension 2 run):

    python code/scripts/compare_runs.py --split test --output-dir output/ext2/test \
        --run baseline=output/m3/predictions/m3-test/m2 \
        --run ext1=output/m3/predictions/m3-test/m3 \
        --run ext2-all=predictions/ext2/test/ext2-all

Writes comparison.md (overall and per-edit-type tables), scores.json, and
changed_pairs.tsv: every pair where a run's correctness differs from the
reference, with sentences and edit type, for the report's error analysis.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_m3 import ROOT, datasets, score_predictions
from score import read_labels


def parse_runs(values):
    runs = {}
    for value in values:
        name, sep, prefix = value.partition("=")
        if not sep or not name or not prefix:
            raise ValueError(f"--run must look like NAME=PREFIX, got {value!r}")
        if name in runs:
            raise ValueError(f"duplicate run name {name!r}")
        runs[name] = Path(prefix)
    if len(runs) < 2:
        raise ValueError("give at least two --run values (the first is the reference)")
    return runs


def prediction_path(prefix, dataset):
    return prefix.parent / f"{prefix.name}-{dataset}.tsv"


def pct(value):
    return f"{value * 100:.2f}"


def change(value, reference):
    return f"{(value - reference) * 100:+.2f}"


def render(results, runs, split, changed_counts):
    names = list(runs)
    ref = names[0]
    lines = [f"# Run comparison ({split})", "",
             f"Accuracy and F1 (paraphrase class) in percent. Changes are percentage points against `{ref}`.",
             "For edit types, accuracy on a meaning change is the share rejected; on `paraphrase` it is the share accepted.", ""]
    for metric in ("accuracy", "f1"):
        header = ["Dataset", "N"] + [f"{n}" if n == ref else f"{n} (change)" for n in names]
        lines += [f"## {'Accuracy' if metric == 'accuracy' else 'F1'}", "",
                  "| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
        for dataset, scores in results.items():
            base = scores[ref][metric]
            cells = [pct(base)] + [f"{pct(scores[n][metric])} ({change(scores[n][metric], base)})" for n in names[1:]]
            lines.append(f"| {dataset} | {scores[ref]['n']} | " + " | ".join(cells) + " |")
        lines.append("")
    for dataset, scores in results.items():
        groups = scores[ref]["by_edit_type"]
        if not groups:
            continue
        header = ["Edit type", "N"] + [f"{n}" if n == ref else f"{n} (change)" for n in names]
        lines += [f"## {dataset}: by edit type", "",
                  "| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
        for group, base in groups.items():
            cells = [pct(base["accuracy"])] + [
                f"{pct(scores[n]['by_edit_type'][group]['accuracy'])} "
                f"({change(scores[n]['by_edit_type'][group]['accuracy'], base['accuracy'])})" for n in names[1:]]
            lines.append(f"| {group} | {base['n']} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Pairs whose correctness changed", "",
              f"Counts of pairs the reference (`{ref}`) got wrong and the run got right (fixed), and the reverse (broken). "
              "Details are in `changed_pairs.tsv`.", "",
              "| Dataset | Run | Fixed | Broken |", "|---|---|---:|---:|"]
    for (dataset, name), counts in changed_counts.items():
        lines.append(f"| {dataset} | {name} | {counts['fixed']} | {counts['broken']} |")
    return "\n".join(lines) + "\n"


def run(args):
    runs = parse_runs(args.run)
    names = list(runs)
    selected = datasets(args.data_dir.resolve(), args.split)
    missing = [str(prediction_path(p, d)) for p in runs.values() for d in selected if not prediction_path(p, d).is_file()]
    if missing:
        raise ValueError("missing prediction files:\n  " + "\n  ".join(missing))
    results, changed, changed_counts = {}, [], {}
    for dataset, gold_path in selected.items():
        results[dataset] = {name: score_predictions(gold_path, prediction_path(prefix, dataset))
                            for name, prefix in runs.items()}
        gold = read_labels(gold_path)
        predictions = {name: read_labels(prediction_path(prefix, dataset)) for name, prefix in runs.items()}
        with gold_path.open(encoding="utf-8", newline="") as handle:
            rows = {r.get("pair_id") or r.get("id"): r
                    for r in csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)}
        for name in names[1:]:
            counts = Counter()
            for pair_id, label in gold.items():
                ref_ok = predictions[names[0]][pair_id] == label
                run_ok = predictions[name][pair_id] == label
                if ref_ok == run_ok:
                    continue
                kind = "fixed" if run_ok else "broken"
                counts[kind] += 1
                row = rows[pair_id]
                changed.append({"dataset": dataset, "run": name, "change": kind, "pair_id": pair_id,
                                "edit_type": row.get("edit_type", ""), "gold": label,
                                "reference_prediction": predictions[names[0]][pair_id],
                                "run_prediction": predictions[name][pair_id],
                                "sentence1": row["sentence1"], "sentence2": row["sentence2"]})
            changed_counts[(dataset, name)] = {"fixed": counts["fixed"], "broken": counts["broken"]}
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.md").write_text(render(results, runs, args.split, changed_counts))
    (output / "scores.json").write_text(json.dumps(
        {"split": args.split, "reference": names[0],
         "runs": {n: str(p) for n, p in runs.items()}, "results": results}, indent=2) + "\n")
    with (output / "changed_pairs.tsv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["dataset", "run", "change", "pair_id", "edit_type", "gold",
                  "reference_prediction", "run_prediction", "sentence1", "sentence2"]
        writer = csv.DictWriter(handle, fields, delimiter="\t", quoting=csv.QUOTE_NONE,
                                quotechar=None, escapechar="\\", lineterminator="\n")
        writer.writeheader()
        writer.writerows(changed)
    print(f"Compared {len(runs)} runs on {len(selected)} datasets; wrote {output / 'comparison.md'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, metavar="NAME=PREFIX")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"compare_runs.py: {error}\n")


if __name__ == "__main__":
    main()
