"""Make a blind human-review sheet from data/fact_sensitive/review_queue.tsv.

Writes two files into data/fact_sensitive/human_review/ (the dataset builder
never writes there, so regeneration cannot overwrite completed annotations):

- review_sheet.csv: shuffled pairs with blank answer columns. No labels,
  edit types or pair IDs, so the reviewer cannot see the intended answer.
- review_key.tsv: maps each review_id back to pair_id, label and edit_type.
  The reviewer should not open it.

Score the filled sheet with code/scripts/score_review.py.
"""

import argparse
import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHEET_FIELDS = ["review_id", "sentence1", "sentence2",
                "same_meaning", "fluent", "single_fact_edit", "notes", "reviewer"]
KEY_FIELDS = ["review_id", "pair_id", "label", "edit_type"]


def read_tsv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def sheet_has_answers(path):
    if not path.exists():
        return False
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return any(row.get(field, "").strip()
                   for row in csv.DictReader(handle)
                   for field in SHEET_FIELDS[3:])


def make(queue_path, output_dir, seed=5300, force=False):
    rows = read_tsv(queue_path)
    if len({r["pair_id"] for r in rows}) != len(rows):
        raise ValueError(f"{queue_path}: duplicate pair_id")
    sheet_path = output_dir / "review_sheet.csv"
    if sheet_has_answers(sheet_path) and not force:
        raise ValueError(f"{sheet_path} already has answers; pass --force to overwrite it")
    random.Random(seed).shuffle(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    with sheet_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, SHEET_FIELDS)
        writer.writeheader()
        for number, row in enumerate(rows, 1):
            writer.writerow({"review_id": f"R{number:02d}",
                             "sentence1": row["sentence1"], "sentence2": row["sentence2"]})
    with (output_dir / "review_key.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, KEY_FIELDS, delimiter="\t")
        writer.writeheader()
        for number, row in enumerate(rows, 1):
            writer.writerow({"review_id": f"R{number:02d}", "pair_id": row["pair_id"],
                             "label": row["label"], "edit_type": row["edit_type"]})
    print(f"Wrote {len(rows)} pairs to {sheet_path} (key: {output_dir / 'review_key.tsv'})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queue", type=Path, default=ROOT / "data/fact_sensitive/review_queue.tsv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/fact_sensitive/human_review")
    parser.add_argument("--seed", type=int, default=5300)
    parser.add_argument("--force", action="store_true", help="overwrite a sheet that already has answers")
    args = parser.parse_args()
    try:
        make(args.queue, args.output_dir, args.seed, args.force)
    except (OSError, ValueError) as error:
        parser.exit(2, f"make_review_sheet.py: {error}\n")
