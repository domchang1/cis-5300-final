"""Combine PAWS train and synthetic training-only augmentation without duplicating data in Git."""

import argparse
import csv
from pathlib import Path

from validate_fact_sensitive import load


def mix(paws_path, augmentation_path, output_path):
    if output_path.resolve() in {paws_path.resolve(), augmentation_path.resolve()}:
        raise ValueError("Output must differ from both input files")
    paws, additions = load(paws_path), load(augmentation_path)
    if paws_path.name != "train.tsv" or paws_path.parent.name != "paws_wiki":
        raise ValueError("--paws-train must be the official data/paws_wiki/train.tsv file")
    if not additions or any(r.get("split") != "train" for r in additions):
        raise ValueError("Only synthetic training rows may enter the mixture")
    rows = []
    for source, collection in [("paws", paws), ("synthetic", additions)]:
        for r in collection:
            if r["label"] not in {"0", "1"} or not r["sentence1"] or not r["sentence2"]:
                raise ValueError("Invalid labeled pair")
            identifier = r.get("id", r.get("pair_id"))
            rows.append({"id": f"{source}-{identifier}", "sentence1": r["sentence1"], "sentence2": r["sentence2"], "label": r["label"]})
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate pair IDs")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "sentence1", "sentence2", "label"], delimiter="\t", quoting=csv.QUOTE_NONE, quotechar=None, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(paws)} PAWS + {len(additions)} synthetic training pairs = {len(rows)} to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paws-train", type=Path, default=Path("data/paws_wiki/train.tsv"))
    parser.add_argument("--augmentation", type=Path, default=Path("data/fact_sensitive/train_targeted.tsv"))
    parser.add_argument("--output", type=Path, default=Path("predictions/paws-plus-targeted.tsv"))
    args = parser.parse_args()
    mix(args.paws_train, args.augmentation, args.output)
