"""Score binary paraphrase predictions against gold labels."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def read_rows(path: Path) -> tuple[str, list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        if reader.fieldnames is None or "label" not in reader.fieldnames:
            raise ValueError(f"{path}: expected a header with a label column")
        id_column = "id" if "id" in reader.fieldnames else "pair_id"
        if id_column not in reader.fieldnames:
            raise ValueError(f"{path}: expected an id or pair_id column")
        rows = []
        for line_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"{path}:{line_number}: too many columns")
            row["_line"] = str(line_number)
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no labeled rows")
    return id_column, rows


def read_labels(path: Path, group_by: str | None = None):
    id_column, rows = read_rows(path)
    if group_by is not None and group_by not in rows[0]:
        raise ValueError(f"{path}: no column named {group_by!r}")
    labels, groups = {}, {}
    for row in rows:
        pair_id, label = row[id_column], row["label"]
        if not pair_id or pair_id in labels:
            raise ValueError(f"{path}:{row['_line']}: missing or duplicate ID {pair_id!r}")
        if label not in {"0", "1"}:
            raise ValueError(f"{path}:{row['_line']}: label must be 0 or 1")
        labels[pair_id] = int(label)
        if group_by is not None:
            groups[pair_id] = row[group_by] or "(none)"
    if group_by is not None:
        return labels, groups
    return labels


def check_ids(gold: dict[str, int], predictions: dict[str, int]) -> None:
    missing = set(gold) - set(predictions)
    unexpected = set(predictions) - set(gold)
    if missing or unexpected:
        raise ValueError(
            f"IDs do not match: {len(missing)} missing predictions, "
            f"{len(unexpected)} unexpected predictions"
        )


def accuracy(gold: dict[str, int], predictions: dict[str, int]) -> float:
    check_ids(gold, predictions)
    return sum(predictions[pair_id] == label for pair_id, label in gold.items()) / len(gold)


def f1(gold: dict[str, int], predictions: dict[str, int]) -> float:
    """F1 of the paraphrase class (label 1). Defined as 0 when there are no true positives."""
    check_ids(gold, predictions)
    tp = sum(1 for i, y in gold.items() if y == 1 and predictions[i] == 1)
    fp = sum(1 for i, y in gold.items() if y == 0 and predictions[i] == 1)
    fn = sum(1 for i, y in gold.items() if y == 1 and predictions[i] == 0)
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gold", type=Path, help="gold TSV with id/pair_id and label")
    parser.add_argument("predictions", type=Path, help="prediction TSV with id/pair_id and label")
    parser.add_argument(
        "--metric",
        choices=["accuracy", "f1", "both"],
        default="accuracy",
        help="accuracy (default) prints one number; f1 prints paraphrase-class F1; both prints both, labeled",
    )
    parser.add_argument(
        "--group-by",
        help="also report accuracy for each value of this gold column (e.g. edit_type)",
    )
    args = parser.parse_args()
    try:
        if args.group_by:
            gold, groups = read_labels(args.gold, args.group_by)
        else:
            gold = read_labels(args.gold)
        predictions = read_labels(args.predictions)
        if args.metric == "accuracy":
            print(f"{accuracy(gold, predictions):.4f}")
        elif args.metric == "f1":
            print(f"{f1(gold, predictions):.4f}")
        else:
            print(f"accuracy\t{accuracy(gold, predictions):.4f}")
            print(f"f1\t{f1(gold, predictions):.4f}")
        if args.group_by:
            by_group = defaultdict(list)
            for pair_id, group in groups.items():
                by_group[group].append(pair_id)
            print(f"{args.group_by}\tn\taccuracy")
            for group in sorted(by_group):
                ids = by_group[group]
                correct = sum(predictions[i] == gold[i] for i in ids)
                print(f"{group}\t{len(ids)}\t{correct / len(ids):.4f}")
    except (OSError, ValueError) as error:
        parser.exit(2, f"code/score.py: {error}\n")


if __name__ == "__main__":
    main()
