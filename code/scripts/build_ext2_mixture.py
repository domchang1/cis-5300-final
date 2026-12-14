"""Build Extension 2 training mixtures: PAWS train plus a chosen set of synthetic edit types.

Extension 1 added only negation and antonym pairs. Extension 2 varies which edit
types (and how many seed events) enter training, so we can measure:

- coverage: does adding all seven edit types fix the types Extension 1 left at ~0%?
- transfer: does training on some types help with types the model never saw?
- data size: how much synthetic data is needed?

Every meaning-changing pair keeps its matched valid rewrite (same seed event,
``control_for`` = that edit type), so each included type adds equal numbers of
label 0 and label 1 pairs. Only rows from the synthetic *train* split are used.

Examples (from the repository root):

    python code/scripts/build_ext2_mixture.py --preset all --output predictions/ext2/paws-plus-all.tsv
    python code/scripts/build_ext2_mixture.py --preset heldout --output predictions/ext2/paws-plus-heldout.tsv
    python code/scripts/build_ext2_mixture.py --preset all-matched --output predictions/ext2/paws-plus-all-matched.tsv
    python code/scripts/build_ext2_mixture.py --preset all --max-seeds 120 --output predictions/ext2/paws-plus-all-120.tsv

The output TSV is the trainer's format (id, sentence1, sentence2, label). A JSON
summary with counts and SHA-256 hashes is written next to it.
"""

import argparse
import hashlib
import json
import random
import sys
import tempfile
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mix_fact_sensitive import mix
from validate_fact_sensitive import load

ROOT = Path(__file__).resolve().parents[2]
EDIT_TYPES = ["negation", "antonym", "role_swap", "number", "date", "entity", "modality"]
# Extension 1 trained on these two only; Extension 2 presets are defined relative to it.
PRESETS = {
    "targeted": ["negation", "antonym"],
    "all": EDIT_TYPES,
    # Train on relational/lexical edits, hold out the value and modality edits
    # that both earlier models reject ~0% of the time.
    "heldout": ["negation", "antonym", "role_swap", "entity"],
    # All seven types, but only as many synthetic pairs as Extension 1 added
    # (137 events x 14 pairs = 1,918 vs 1,920), separating "more types" from "more data".
    "all-matched": EDIT_TYPES,
}
PRESET_SEEDS = {"all-matched": 137}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def shown(path):
    """Repository-relative path when possible, so summaries are portable."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def select_rows(rows, types, max_seeds=None, sample_seed=5300):
    """Keep negatives of the given types and their matched positives.

    A positive belongs to the type named in ``control_for``. With ``max_seeds``,
    keep only that many seed events (chosen once, reproducibly), so every type
    shrinks by the same events and matched pairs stay together.
    """
    unknown = set(types) - set(EDIT_TYPES)
    if unknown or not types:
        raise ValueError(f"Edit types must be a non-empty subset of {EDIT_TYPES}; got {sorted(types)}")
    if any(r.get("split") != "train" for r in rows):
        raise ValueError("Only synthetic training rows may enter a training mixture")
    chosen = [r for r in rows if r["control_for"] in types]
    if max_seeds is not None:
        seeds = sorted({r["seed_id"] for r in chosen})
        if not 0 < max_seeds <= len(seeds):
            raise ValueError(f"--max-seeds must be between 1 and {len(seeds)}")
        keep = set(random.Random(sample_seed).sample(seeds, max_seeds))
        chosen = [r for r in chosen if r["seed_id"] in keep]
    return chosen


def build(output, types, max_seeds=None, sample_seed=5300,
          paws=ROOT / "data/paws_wiki/train.tsv", synthetic=ROOT / "data/fact_sensitive/train.tsv"):
    output = Path(output)
    chosen = select_rows(load(Path(synthetic)), types, max_seeds, sample_seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        subset = Path(scratch) / "augmentation.tsv"
        fields = list(chosen[0])
        with subset.open("w", encoding="utf-8", newline="") as handle:
            handle.write("\t".join(fields) + "\n")
            for row in chosen:
                handle.write("\t".join(row[f] for f in fields) + "\n")
        with redirect_stdout(StringIO()):
            mix(Path(paws), subset, output)
    mixed = load(output)
    summary = {
        "types": sorted(types, key=EDIT_TYPES.index),
        "held_out_types": [t for t in EDIT_TYPES if t not in types],
        "max_seeds": max_seeds,
        "sample_seed": sample_seed if max_seeds is not None else None,
        "inputs": {"paws_train": {"path": shown(paws), "sha256": sha256(paws)},
                   "synthetic_train": {"path": shown(synthetic), "sha256": sha256(synthetic)}},
        "synthetic_pairs": len(chosen),
        "synthetic_seed_events": len({r["seed_id"] for r in chosen}),
        "synthetic_by_type_and_label": {f"{t}/{l}": n for (t, l), n in sorted(
            Counter((r["control_for"], r["label"]) for r in chosen).items())},
        "output": {"path": shown(output), "rows": len(mixed), "sha256": sha256(output),
                   "labels": dict(sorted(Counter(r["label"] for r in mixed).items()))},
    }
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--preset", choices=sorted(PRESETS))
    choice.add_argument("--types", help="comma-separated edit types, e.g. negation,antonym,date")
    parser.add_argument("--max-seeds", type=int, help="keep only this many seed events (data-size sweep)")
    parser.add_argument("--sample-seed", type=int, default=5300)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expect-sha256", help="fail unless the mixture has this hash (reproducibility check)")
    args = parser.parse_args()
    types = PRESETS[args.preset] if args.preset else [t.strip() for t in args.types.split(",") if t.strip()]
    if args.max_seeds is None:
        args.max_seeds = PRESET_SEEDS.get(args.preset)
    try:
        summary = build(args.output, types, args.max_seeds, args.sample_seed)
    except (OSError, ValueError) as error:
        parser.exit(2, f"build_ext2_mixture.py: {error}\n")
    if args.expect_sha256 and summary["output"]["sha256"] != args.expect_sha256:
        parser.exit(2, f"build_ext2_mixture.py: hash {summary['output']['sha256']} != expected {args.expect_sha256}\n")
    print(f"Wrote {summary['output']['rows']:,} rows ({summary['synthetic_pairs']:,} synthetic, "
          f"types: {', '.join(summary['types'])}) to {args.output}")


if __name__ == "__main__":
    main()
