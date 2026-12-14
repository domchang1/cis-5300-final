"""Report how often each fact-mismatch flag fires, by dataset and edit type.

A flag is useful if it fires on meaning-changing pairs and stays quiet on valid
rewrites. No model or GPU is needed.

    python code/scripts/feature_report.py --split dev --output output/ext3/dev/feature_report.md
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_m3 import ROOT, datasets
from fact_features import SLOTS, mismatches

SURFACE = ["number", "year", "negation", "modality"]  # the veto rule's default flags


def read_pairs(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))


def firing_rates(rows):
    """{group: Counter} where group is the edit type, or 'label 0/1' without one."""
    groups = defaultdict(Counter)
    for row in rows:
        flags = mismatches(row["sentence1"], row["sentence2"])
        group = row.get("edit_type") or f"label {row['label']}"
        counts = groups[group]
        counts["n"] += 1
        for slot in SLOTS:
            counts[slot] += flags[slot]
        counts["surface"] += any(flags[slot] for slot in SURFACE)
        counts["any"] += any(flags.values())
    return dict(sorted(groups.items()))


def render(tables, split):
    columns = SLOTS + ["surface", "any"]
    lines = [f"# Fact-mismatch flags ({split})", "",
             "Percent of pairs on which each flag fires. `surface` is number, year, negation or",
             "modality; `any` also includes names. `paraphrase` and `label 1` rows are valid",
             "rewrites, where a flag firing is a false alarm.", ""]
    for dataset, groups in tables.items():
        lines += [f"## {dataset}", "", "| Group | N | " + " | ".join(columns) + " |",
                  "|---|---:|" + "---:|" * len(columns)]
        for group, counts in groups.items():
            cells = [f"{100 * counts[c] / counts['n']:.1f}" for c in columns]
            lines.append(f"| {group} | {counts['n']} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, help="write the Markdown table here instead of printing it")
    args = parser.parse_args()
    tables = {name: firing_rates(read_pairs(path))
              for name, path in datasets(args.data_dir.resolve(), args.split).items()}
    text = render(tables, args.split)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
        print(f"Wrote {args.output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
