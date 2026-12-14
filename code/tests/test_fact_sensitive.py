"""Integrity regressions for the generated corpus and training mixture."""

import copy
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_fact_sensitive import Event, build, render
from mix_fact_sensitive import mix
from validate_fact_sensitive import load, validate, validate_row


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.directory = Path(cls.temp.name) / "corpus"
        with redirect_stdout(StringIO()):
            build(cls.directory)
        cls.rows = load(cls.directory / "train.tsv")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_full_integrity(self):
        report = validate(self.directory)
        self.assertEqual(report["splits"]["train"]["pairs"], 6720)
        self.assertEqual(report["targeted_train_pairs"], 1920)

    def test_build_is_reproducible(self):
        other = Path(self.temp.name) / "second"
        with redirect_stdout(StringIO()):
            build(other)
        for filename in ["train.tsv", "dev.tsv", "test.tsv", "challenge.tsv", "train_targeted.tsv", "review_queue.tsv", "manifest.json"]:
            self.assertEqual((self.directory / filename).read_bytes(), (other / filename).read_bytes())

    def test_positive_cannot_change_a_fact(self):
        row = copy.deepcopy(next(r for r in self.rows if r["label"] == "0"))
        row["label"] = "1"
        row["edit_type"] = "paraphrase"
        with self.assertRaisesRegex(AssertionError, "positive changes meaning"):
            validate_row(row)

    def test_negative_cannot_change_two_facts(self):
        row = copy.deepcopy(next(r for r in self.rows if r["edit_type"] == "number"))
        event = json.loads(row["semantic2"])
        event["negated"] = not event["negated"]
        row["semantic2"] = json.dumps(event)
        row["sentence2"] = render(Event(**event), json.loads(row["template2"]))
        row["changed_fields"] = json.dumps(["minutes", "negated"])
        with self.assertRaisesRegex(AssertionError, "wrong facts"):
            validate_row(row)

    def test_mixture_rejects_evaluation_rows(self):
        paws = Path(self.temp.name) / "paws_wiki" / "train.tsv"
        paws.parent.mkdir(exist_ok=True)
        paws.write_text("id\tsentence1\tsentence2\tlabel\n1\tA.\tB.\t0\n")
        with self.assertRaisesRegex(ValueError, "Only synthetic training"):
            mix(paws, self.directory / "test.tsv", Path(self.temp.name) / "mixed.tsv")

    def test_overlap_detector_rejects_copied_sentence(self):
        data = Path(self.temp.name) / "existing" / "paws_wiki"
        data.mkdir(parents=True)
        (data / "train.tsv").write_text("sentence1\tsentence2\n" + self.rows[0]["sentence1"] + "\tOther text.\n")
        with self.assertRaisesRegex(AssertionError, "sentence overlap"):
            validate(self.directory, data.parent)


if __name__ == "__main__":
    unittest.main()
