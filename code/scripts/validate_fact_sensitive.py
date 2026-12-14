"""Check generation integrity, label rules, split separation, and existing-data overlap."""

import argparse
import csv
import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from build_fact_sensitive import CATEGORIES, Event, PREDICATES, render

EXPECTED_DELTA = {
    "negation": {"negated"}, "antonym": {"direction"},
    "role_swap": {"actor", "patient"}, "number": {"minutes"},
    "date": {"date"}, "entity": {"actor"}, "modality": {"possible"},
}


def load(path):
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        rows = list(reader)
    if any(None in r or any(v is None for v in r.values()) for r in rows):
        raise ValueError(f"Malformed TSV: {path}")
    return rows


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def validate_row(row):
    a, b = json.loads(row["semantic1"]), json.loads(row["semantic2"])
    delta = {k for k in a if a[k] != b[k]}
    assert row["label"] in {"0", "1"}, "nonbinary label"
    assert a["actor"] != a["patient"] and b["actor"] != b["patient"], "self-role relation"
    assert render(Event(**a), json.loads(row["template1"])) == row["sentence1"], "anchor rendering mismatch"
    assert render(Event(**b), json.loads(row["template2"])) == row["sentence2"], "variant rendering mismatch"
    assert row["sentence1"] != row["sentence2"], "identity positive"
    assert set(json.loads(row["changed_fields"])) == delta, "incorrect change metadata"
    if row["label"] == "1":
        assert not delta and row["edit_type"] == "paraphrase", "positive changes meaning"
    else:
        assert row["control_for"] == row["edit_type"], "incorrect control category"
        assert delta == EXPECTED_DELTA[row["edit_type"]], "negative changes the wrong facts"
        if row["edit_type"] == "role_swap":
            assert a["actor"] == b["patient"] and a["patient"] == b["actor"], "not an exact role swap"


def validate(directory, existing_data=None):
    manifest = json.loads((directory / "manifest.json").read_text())
    split_rows = {s: load(directory / f"{s}.tsv") for s in ("train", "dev", "test", "challenge")}
    seed_sets, text_sets, name_sets, frame_sets, predicate_sets = {}, {}, {}, {}, {}
    all_ids, all_pairs = set(), {}
    all_new_text = set()
    summary = {}
    for split, rows in split_rows.items():
        seeds, text, names, frames, predicates = set(), set(), set(), set(), set()
        groups, seed_counts = defaultdict(list), Counter()
        for row in rows:
            validate_row(row)
            assert row["split"] == split, "wrong split metadata"
            assert row["pair_id"] not in all_ids, "duplicate pair ID"
            all_ids.add(row["pair_id"])
            key = tuple(sorted([normalize(row["sentence1"]), normalize(row["sentence2"])]))
            assert key not in all_pairs, "duplicate or reversed duplicate pair"
            all_pairs[key] = row["label"]
            a, b = json.loads(row["semantic1"]), json.loads(row["semantic2"])
            seeds.add(row["seed_id"])
            seed_counts[row["seed_id"]] += 1
            text.update([normalize(row["sentence1"]), normalize(row["sentence2"])])
            names.update([a["actor"], a["patient"], b["actor"], b["patient"]])
            frames.update([json.loads(row["template1"])[0], json.loads(row["template2"])[0]])
            predicates.add(a["predicate"])
            groups[row["pair_group_id"]].append(row)
        assert set(seed_counts.values()) == {14}, "seed missing a category/control"
        for group in groups.values():
            assert len(group) == 2 and {r["label"] for r in group} == {"0", "1"}, "unmatched control"
            assert len({r["template2"] for r in group}) == 1, "label-specific target templates"
            assert len({r["sentence1"] for r in group}) == 1, "mismatched anchor"
        labels = Counter(r["label"] for r in rows)
        assert labels["0"] == labels["1"], "label imbalance"
        counts = Counter(r["edit_type"] for r in rows if r["label"] == "0")
        assert set(counts) == set(CATEGORIES) and set(counts.values()) == {len(seeds)}, "category imbalance"
        for category in CATEGORIES:
            subset = [r for r in rows if r["control_for"] == category]
            for polarity, certainty in itertools.product([False, True], repeat=2):
                assert any(json.loads(r["semantic1"])["negated"] == polarity
                           and json.loads(r["semantic1"])["possible"] == certainty for r in subset), "missing polarity/modality coverage"
        digest = hashlib.sha256((directory / f"{split}.tsv").read_bytes()).hexdigest()
        assert digest == manifest["splits"][split]["sha256"], "manifest hash mismatch"
        seed_sets[split], text_sets[split], name_sets[split] = seeds, text, names
        frame_sets[split], predicate_sets[split] = frames, predicates
        all_new_text.update(text)
        summary[split] = {"pairs": len(rows), "seeds": len(seeds), "labels": dict(labels), "negative_types": dict(counts)}
    for a, b in itertools.combinations(split_rows, 2):
        assert not seed_sets[a] & seed_sets[b], "seed leaks between splits"
        assert not text_sets[a] & text_sets[b], "sentence leaks between splits"
        assert not name_sets[a] & name_sets[b], "entity leaks between splits"
    for s in ("train", "dev", "test"):
        assert not frame_sets[s] & frame_sets["challenge"], "challenge template leakage"
        assert not predicate_sets[s] & predicate_sets["challenge"], "challenge predicate leakage"
    targeted = load(directory / "train_targeted.tsv")
    expected_targeted = [r for r in split_rows["train"] if r["control_for"] in {"negation", "antonym"}]
    assert targeted == expected_targeted, "targeted view is not the intended training subset"
    assert hashlib.sha256((directory / "train_targeted.tsv").read_bytes()).hexdigest() == manifest["splits"]["train_targeted"]["sha256"]
    review = load(directory / "review_queue.tsv")
    train_ids = {r["pair_id"] for r in split_rows["train"]}
    assert all(r["pair_id"] in train_ids for r in review), "review queue contains evaluation data"
    assert len({r["pair_id"] for r in review}) == len(review), "repeated review examples"
    overlaps = {}
    if existing_data:
        for source in ("paws_wiki", "sentence_smith", "paraphrasus"):
            hits, checked = set(), 0
            for path in (existing_data / source).rglob("*.tsv"):
                for row in load(path):
                    checked += 1
                    for field in ("sentence1", "sentence2"):
                        normalized = normalize(row[field])
                        if normalized in all_new_text:
                            hits.add(normalized)
            assert not hits, f"exact normalized sentence overlap with {source}"
            overlaps[source] = {"existing_pairs_checked": checked, "normalized_sentence_matches": len(hits)}
    result = {"status": "passed", "splits": summary, "targeted_train_pairs": len(targeted),
              "training_review_queue_pairs": len(review), "existing_data_overlap": overlaps,
              "scope": "Structural and semantic-record checks; not independent human or NLI validation."}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/fact_sensitive"))
    parser.add_argument("--existing-data", type=Path, default=Path("data"))
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = validate(args.data_dir, args.existing_data)
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
