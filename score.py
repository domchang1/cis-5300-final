"""Score binary paraphrase predictions against gold labels."""

import argparse
import csv
from pathlib import Path


def read_labels(path: Path) -> dict[str, int]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        if reader.fieldnames is None or "label" not in reader.fieldnames:
            raise ValueError(f"{path}: expected a header with a label column")
        id_column = "id" if "id" in reader.fieldnames else "pair_id"
        if id_column not in reader.fieldnames:
            raise ValueError(f"{path}: expected an id or pair_id column")
        labels = {}
        for line_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"{path}:{line_number}: too many columns")
            pair_id = row[id_column]
            label = row["label"]
            if not pair_id or pair_id in labels:
                raise ValueError(f"{path}:{line_number}: missing or duplicate ID {pair_id!r}")
            if label not in {"0", "1"}:
                raise ValueError(f"{path}:{line_number}: label must be 0 or 1")
            labels[pair_id] = int(label)
    if not labels:
        raise ValueError(f"{path}: no labeled rows")
    return labels


def accuracy(gold: dict[str, int], predictions: dict[str, int]) -> float:
    missing = set(gold) - set(predictions)
    unexpected = set(predictions) - set(gold)
    if missing or unexpected:
        raise ValueError(
            f"IDs do not match: {len(missing)} missing predictions, "
            f"{len(unexpected)} unexpected predictions"
        )
    return sum(predictions[pair_id] == label for pair_id, label in gold.items()) / len(gold)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold", type=Path, help="gold TSV with id/pair_id and label")
    parser.add_argument("predictions", type=Path, help="prediction TSV with id/pair_id and label")
    args = parser.parse_args()
    try:
        gold = read_labels(args.gold)
        predictions = read_labels(args.predictions)
        print(f"{accuracy(gold, predictions):.4f}")
    except (OSError, ValueError) as error:
        parser.exit(2, f"score.py: {error}\n")


if __name__ == "__main__":
    main()
