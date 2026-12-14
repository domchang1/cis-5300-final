"""Predict the majority training label for every input pair."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from score import read_labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    counts = Counter(read_labels(args.train).values())
    majority = 0 if counts[0] >= counts[1] else 1
    with args.input.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t", quoting=csv.QUOTE_NONE)
        if reader.fieldnames is None:
            parser.error("input has no header")
        id_column = "id" if "id" in reader.fieldnames else "pair_id"
        if id_column not in reader.fieldnames:
            parser.error("input needs id or pair_id column")
        with args.output.open("w", encoding="utf-8", newline="") as destination:
            writer = csv.writer(destination, delimiter="\t")
            writer.writerow([id_column, "label"])
            for row in reader:
                writer.writerow([row[id_column], majority])
    print(f"Predicted label {majority} for {args.output}")


if __name__ == "__main__":
    main()
