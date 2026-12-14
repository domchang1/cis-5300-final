"""Score a filled blind review sheet against the generator labels.

Reads data/fact_sensitive/human_review/review_sheet.csv (filled by a person)
and review_key.tsv, then prints agreement (overall, Cohen's kappa, and by edit
type) and lists every pair to look at: label disagreements, pairs marked not
fluent, and meaning-changing pairs not marked as a single fact edit. Writes the
merged answers to review_results.tsv next to the sheet.

Answers accept yes/no (also y/n, 1/0, true/false), case-insensitive.
"""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
YES = {"yes", "y", "1", "true"}
NO = {"no", "n", "0", "false"}


def answer(value, field, review_id, allow_blank=False):
    text = (value or "").strip().lower()
    if text in YES:
        return "yes"
    if text in NO:
        return "no"
    if allow_blank and not text:
        return ""
    raise ValueError(f"{review_id}: {field} must be yes or no, got {value!r}")


def kappa(pairs):
    n = len(pairs)
    observed = sum(a == b for a, b in pairs) / n
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(left[k] * right[k] for k in set(left) | set(right)) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def load(sheet_path, key_path):
    with key_path.open(encoding="utf-8", newline="") as handle:
        key = {row["review_id"]: row for row in csv.DictReader(handle, delimiter="\t")}
    with sheet_path.open(encoding="utf-8-sig", newline="") as handle:
        sheet = list(csv.DictReader(handle))
    ids = [row.get("review_id", "").strip() for row in sheet]
    unknown = [i for i in ids if i not in key]
    missing = sorted(set(key) - set(ids))
    duplicate = sorted(i for i, c in Counter(ids).items() if c > 1)
    if unknown or missing or duplicate:
        raise ValueError(f"sheet does not match key: unknown={unknown} missing={missing} duplicate={duplicate}")
    merged, errors = [], []
    for row in sheet:
        review_id = row["review_id"].strip()
        try:
            same = answer(row.get("same_meaning"), "same_meaning", review_id)
            fluent = answer(row.get("fluent"), "fluent", review_id)
            single = answer(row.get("single_fact_edit"), "single_fact_edit", review_id, allow_blank=True)
        except ValueError as error:
            errors.append(str(error))
            continue
        merged.append({**key[review_id], "human_label": "1" if same == "yes" else "0",
                       "fluent": fluent, "single_fact_edit": single,
                       "notes": (row.get("notes") or "").strip(),
                       "reviewer": (row.get("reviewer") or "").strip()})
    if errors:
        raise ValueError("unanswered or invalid cells:\n  " + "\n  ".join(errors))
    return sorted(merged, key=lambda r: r["review_id"])


def report(rows):
    agree = [r for r in rows if r["human_label"] == r["label"]]
    print(f"Reviewed pairs: {len(rows)}")
    print(f"Label agreement: {len(agree)}/{len(rows)} = {len(agree) / len(rows):.3f}")
    print(f"Cohen's kappa (human vs generator): {kappa([(r['human_label'], r['label']) for r in rows]):.3f}")
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["edit_type"]].append(r["human_label"] == r["label"])
    print("\n| Edit type | Pairs | Agreement |\n|---|---:|---:|")
    for edit_type, hits in sorted(by_type.items()):
        print(f"| {edit_type} | {len(hits)} | {sum(hits) / len(hits):.3f} |")
    checks = [
        ("Label disagreements", [r for r in rows if r["human_label"] != r["label"]]),
        ("Marked not fluent", [r for r in rows if r["fluent"] == "no"]),
        ("Meaning-changing pairs not marked as a single fact edit",
         [r for r in rows if r["label"] == "0" and r["human_label"] == "0" and r["single_fact_edit"] != "yes"]),
    ]
    for title, flagged in checks:
        print(f"\n{title}: {len(flagged)}")
        for r in flagged:
            note = f" - {r['notes']}" if r["notes"] else ""
            print(f"  {r['review_id']} {r['pair_id']} {r['edit_type']} label={r['label']} human={r['human_label']}{note}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    folder = ROOT / "data/fact_sensitive/human_review"
    parser.add_argument("--sheet", type=Path, default=folder / "review_sheet.csv")
    parser.add_argument("--key", type=Path, default=folder / "review_key.tsv")
    parser.add_argument("--output", type=Path, default=folder / "review_results.tsv")
    args = parser.parse_args()
    try:
        rows = load(args.sheet, args.key)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"score_review.py: {error}\n")
    report(rows)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote merged answers to {args.output}")
