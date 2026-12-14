"""Extension 2 mixture selection and multi-run comparison, without model downloads."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/scripts"))
from build_ext2_mixture import EDIT_TYPES, PRESETS, build, select_rows
from validate_fact_sensitive import load


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))


class MixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = load(ROOT / "data/fact_sensitive/train.tsv")

    def test_each_type_brings_its_matched_rewrites(self):
        rows = select_rows(self.train, ["date", "modality"])
        counts = Counter((r["control_for"], r["label"]) for r in rows)
        self.assertEqual(counts, {("date", "0"): 480, ("date", "1"): 480,
                                  ("modality", "0"): 480, ("modality", "1"): 480})
        for row in rows:
            if row["label"] == "1":
                self.assertEqual(row["edit_type"], "paraphrase")

    def test_max_seeds_keeps_the_same_events_for_every_type(self):
        rows = select_rows(self.train, EDIT_TYPES, max_seeds=50)
        self.assertEqual(len({r["seed_id"] for r in rows}), 50)
        self.assertEqual(len(rows), 50 * 14)
        again = select_rows(self.train, EDIT_TYPES, max_seeds=50)
        self.assertEqual([r["pair_id"] for r in rows], [r["pair_id"] for r in again])

    def test_rejects_unknown_types_and_non_train_rows(self):
        with self.assertRaises(ValueError):
            select_rows(self.train, ["sarcasm"])
        with self.assertRaises(ValueError):
            select_rows(self.train, [])
        leaked = [dict(self.train[0], split="test")]
        with self.assertRaises(ValueError):
            select_rows(leaked, ["negation"])

    def test_heldout_preset_excludes_value_and_modality_edits(self):
        rows = select_rows(self.train, PRESETS["heldout"])
        self.assertFalse({"date", "number", "modality"} & {r["control_for"] for r in rows})

    def test_targeted_preset_reproduces_the_extension1_mixture(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "targeted.tsv"
            summary = build(output, PRESETS["targeted"])
            built = {tuple(r.values()) for r in read_rows(output)}
            committed = {tuple(r.values()) for r in read_rows(ROOT / "data/training/paws_plus_targeted.tsv")}
            self.assertEqual(built, committed)
            self.assertEqual(json.loads(output.with_suffix(".json").read_text()), summary)


class CompareRunsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.data, self.preds, self.output = root / "data", root / "preds", root / "out"
        self.preds.mkdir()
        for relative in ["paws_wiki/dev.tsv", "fact_sensitive/dev.tsv"]:
            path = self.data / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("pair_id\tsentence1\tsentence2\tlabel\tedit_type\n"
                            "a\tA\tA again\t1\tparaphrase\nb\tB\tNot B\t0\tnegation\n")
        for name, labels in {"base": ("1", "1"), "one": ("1", "0"), "two": ("0", "0")}.items():
            for dataset in ["paws-dev", "facts-dev"]:
                (self.preds / f"{name}-{dataset}.tsv").write_text(
                    f"pair_id\tlabel\na\t{labels[0]}\nb\t{labels[1]}\n")

    def tearDown(self):
        self.temp.cleanup()

    def compare(self, *runs):
        return subprocess.run([sys.executable, str(ROOT / "code/scripts/compare_runs.py"), "--split", "dev",
                               "--data-dir", str(self.data), "--output-dir", str(self.output),
                               *[a for r in runs for a in ("--run", f"{r}={self.preds / r}")]],
                              capture_output=True, text=True)

    def test_three_runs_scored_against_the_first(self):
        result = self.compare("base", "one", "two")
        self.assertEqual(result.returncode, 0, result.stderr)
        scores = json.loads((self.output / "scores.json").read_text())["results"]
        self.assertEqual(scores["facts-dev"]["base"]["accuracy"], 0.5)
        self.assertEqual(scores["facts-dev"]["one"]["accuracy"], 1.0)
        self.assertEqual(scores["facts-dev"]["two"]["by_edit_type"]["paraphrase"]["accuracy"], 0.0)
        table = (self.output / "comparison.md").read_text()
        self.assertIn("| facts-dev | 2 | 50.00 | 100.00 (+50.00) | 50.00 (+0.00) |", table)
        changed = read_rows(self.output / "changed_pairs.tsv")
        facts = [(r["run"], r["pair_id"], r["change"]) for r in changed if r["dataset"] == "facts-dev"]
        self.assertEqual(sorted(facts), [("one", "b", "fixed"), ("two", "a", "broken"), ("two", "b", "fixed")])

    def test_missing_predictions_and_single_run_fail(self):
        (self.preds / "two-facts-dev.tsv").unlink()
        self.assertNotEqual(self.compare("base", "two").returncode, 0)
        self.assertNotEqual(self.compare("base").returncode, 0)


if __name__ == "__main__":
    unittest.main()
