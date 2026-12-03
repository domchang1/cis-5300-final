"""Prepare or verify the committed PAWS + targeted augmentation training file."""

import argparse
import hashlib
import json
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from mix_fact_sensitive import mix
from validate_fact_sensitive import load, validate

ROOT = Path(__file__).resolve().parents[1]
INPUTS = {"paws_train": "data/paws_wiki/train.tsv",
          "augmentation_train": "data/fact_sensitive/train_targeted.tsv"}
FILENAME = "paws_plus_targeted.tsv"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root, output, verify_only=False):
    paths = {name: root / relative for name, relative in INPUTS.items()}
    target = output / FILENAME
    manifest_path = output / "manifest.json"
    if not verify_only:
        validate(root / "data/fact_sensitive", root / "data")
        with redirect_stdout(StringIO()):
            mix(paths["paws_train"], paths["augmentation_train"], target)
        rows = load(target)
        manifest = {
            "description": "PAWS-Wiki train + synthetic negation/antonym training pairs",
            "review_status": "independent_human_review_pending_for_synthetic_examples",
            "inputs": {name: {"path": INPUTS[name], "sha256": sha256(path), "rows": len(load(path))}
                       for name, path in paths.items()},
            "output": {"file": FILENAME, "sha256": sha256(target), "rows": len(rows),
                       "labels": dict(Counter(r["label"] for r in rows))},
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    manifest = json.loads(manifest_path.read_text())
    for name, path in paths.items():
        if sha256(path) != manifest["inputs"][name]["sha256"]:
            raise ValueError(f"{path} changed: review it and regenerate the mixture")
    if sha256(target) != manifest["output"]["sha256"]:
        raise ValueError(f"{target}: hash mismatch")
    # Check row identity against sources, not just the manifest hash/count.
    actual = load(target)
    expected = []
    for source, path in [("paws", paths["paws_train"]), ("synthetic", paths["augmentation_train"])]:
        for row in load(path):
            expected.append({"id": f"{source}-{row.get('id', row.get('pair_id'))}",
                             "sentence1": row["sentence1"], "sentence2": row["sentence2"], "label": row["label"]})
    if actual != expected:
        raise ValueError("Prepared data is not exactly the intended PAWS + training-only augmentation mixture")
    if len(actual) != manifest["output"]["rows"]:
        raise ValueError("Row count differs from manifest")
    print(f"Verified {len(actual):,} training rows: {target}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/training")
    parser.add_argument("--verify-only", action="store_true", help="check the committed file without rewriting it")
    args = parser.parse_args()
    try:
        prepare(ROOT, args.output_dir, args.verify_only)
    except (OSError, ValueError, AssertionError) as error:
        parser.exit(2, f"prepare_m3_data.py: {error}\n")
