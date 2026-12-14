"""Extension 3: fact extraction, the no-training rule, and the feature model, without model downloads."""

import csv
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/scripts"))
from fact_features import SLOTS, extract, feature_names, mismatches, numbers, pair_features, tokens
from rule_veto import veto

try:
    import torch
    from transformers import RobertaConfig, RobertaModel
except ImportError:  # the extractor and rule tests still run without PyTorch
    torch = None


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))


class ExtractionTests(unittest.TestCase):
    def test_number_words_equal_digits(self):
        self.assertEqual(numbers(tokens("for exactly thirty-eight minutes")), Counter({"38": 1}))
        self.assertEqual(numbers(tokens("for exactly 38 minutes")), Counter({"38": 1}))
        self.assertEqual(numbers(tokens("two hundred five, 50,000 and 50000")), Counter({"205": 1, "50000": 2}))
        self.assertEqual(numbers(tokens("5 million and 3.50")), Counter({"5000000": 1, "3.5": 1}))

    def test_lone_one_is_not_a_number(self):
        self.assertEqual(numbers(tokens("one of them left")), Counter())
        self.assertEqual(numbers(tokens("one hundred left")), Counter({"100": 1}))

    def test_years_are_separate_from_other_numbers(self):
        facts = extract("On 7 December 2016 it lasted 38 minutes.")
        self.assertEqual(facts["year"], Counter({"2016": 1}))
        self.assertEqual(facts["number"], Counter({"7": 1, "38": 1}))

    def test_date_notation_and_voice_do_not_count_as_changes(self):
        flags = mismatches(
            "It is not the case that on December 7, 2016, Priya Ford was defended by Rafi Hill for exactly thirty-eight minutes.",
            "It is not the case that on 7 December 2016, Rafi Hill defended Priya Ford for exactly 38 minutes.")
        self.assertFalse(any(flags.values()))

    def test_each_slot_fires_on_its_own_change(self):
        base = "On 7 December 2016, Rafi Hill helped Priya Ford for exactly 38 minutes."
        changed = {
            "number": "On 7 December 2016, Rafi Hill helped Priya Ford for exactly 55 minutes.",
            "year": "On 7 December 2017, Rafi Hill helped Priya Ford for exactly 38 minutes.",
            "negation": "It is not the case that on 7 December 2016, Rafi Hill helped Priya Ford for exactly 38 minutes.",
            "modality": "It is possible that on 7 December 2016, Rafi Hill helped Priya Ford for exactly 38 minutes.",
            "name": "On 7 December 2016, Rafi Sage helped Priya Ford for exactly 38 minutes.",
        }
        for slot, sentence in changed.items():
            flags = mismatches(base, sentence)
            self.assertEqual([s for s in SLOTS if flags[s]], [slot])

    def test_contractions_and_double_negation(self):
        self.assertTrue(mismatches("He is an editor.", "He isn't an editor.")["negation"])
        self.assertFalse(mismatches("He did not leave.", "He didn't leave.")["negation"])
        self.assertFalse(mismatches("He left.", "It is not true that he did not leave.")["negation"])

    def test_feature_vector_layout(self):
        names = feature_names(["typed", "agnostic"])
        vector = pair_features("He left in 2019.", "He left in 2020.", ["typed", "agnostic"])
        self.assertEqual(len(names), len(vector))
        values = dict(zip(names, vector))
        self.assertEqual(values["year_mismatch"], 1.0)
        self.assertEqual(values["any_mismatch"], 1.0)
        self.assertAlmostEqual(values["mismatch_share"], 1 / len(SLOTS))
        self.assertEqual(pair_features("He left.", "He left.", ["agnostic"]), [0.0, 0.0])
        with self.assertRaises(ValueError):
            pair_features("a", "b", ["align"])

    def test_flags_on_synthetic_dev_match_the_edit_types(self):
        """Flags use only the two sentences, yet separate the generated edit types exactly."""
        expected = {"date": "year", "number": "number", "negation": "negation",
                    "modality": "modality", "entity": "name"}
        for row in read_rows(ROOT / "data/fact_sensitive/dev.tsv"):
            fired = [s for s, on in mismatches(row["sentence1"], row["sentence2"]).items() if on]
            if row["edit_type"] in expected:
                self.assertEqual(fired, [expected[row["edit_type"]]], row["pair_id"])
            else:  # valid rewrites, antonym and role swap leave every slot equal
                self.assertEqual(fired, [], row["pair_id"])


class RuleTests(unittest.TestCase):
    def test_rule_only_turns_accepted_pairs_into_rejections(self):
        with tempfile.TemporaryDirectory() as temp:
            gold = Path(temp) / "gold.tsv"
            gold.write_text("pair_id\tsentence1\tsentence2\tlabel\n"
                            "a\tHe left in 2019.\tHe left in 2020.\t0\n"
                            "b\tHe left in 2019.\tIn 2019 he left.\t1\n"
                            "c\tShe sings.\tShe does not sing.\t0\n"
                            "d\tAnn met Bo.\tAnn met Cy.\t0\n")
            predictions = {"a": 1, "b": 1, "c": 0, "d": 1}
            _, labels, changed = veto(gold, predictions, ["number", "year", "negation", "modality"])
            self.assertEqual(labels, {"a": 0, "b": 1, "c": 0, "d": 1})
            self.assertEqual(changed, 1)
            _, labels, changed = veto(gold, predictions, ["name"])
            self.assertEqual(labels, {"a": 1, "b": 1, "c": 0, "d": 0})

    def test_rule_script_writes_scoreable_predictions(self):
        with tempfile.TemporaryDirectory() as temp:
            result = subprocess.run(
                [sys.executable, str(ROOT / "code/scripts/rule_veto.py"), "--split", "dev", "--name", "check",
                 "--source", str(ROOT / "output/m3/predictions/m3-dev/m2"), "--output-dir", temp],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            record = json.loads((Path(temp) / "check-run.json").read_text())
            self.assertEqual([a["dataset"] for a in record["artifacts"]], ["paws-dev", "facts-dev"])
            rows = read_rows(Path(temp) / "check-facts-dev.tsv")
            self.assertEqual(len(rows), 840)


@unittest.skipIf(torch is None, "PyTorch and Transformers are not installed")
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("fact_model", ROOT / "code/fact-model.py")
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)
        cls.bos, cls.eos, cls.pad = 0, 2, 1

    def pair(self, first, second, length):
        ids = [self.bos, *first, self.eos, self.eos, *second, self.eos]
        mask = [1] * len(ids) + [0] * (length - len(ids))
        return ids + [self.pad] * (length - len(ids)), mask

    def test_alignment_gaps(self):
        rows = [self.pair([5, 6, 7], [7, 6, 5], 12), self.pair([5, 6, 7], [5, 6, 9, 10], 12)]
        ids = torch.tensor([r[0] for r in rows])
        mask = torch.tensor([r[1] for r in rows])
        hidden = torch.nn.functional.one_hot(ids, 16).float()  # equal tokens match exactly, others not at all
        features = self.module.alignment_features(torch, hidden, ids, mask, self.bos, self.eos)
        scale = self.module.ALIGN_SCALE
        self.assertEqual(features.shape, (2, len(self.module.ALIGN_NAMES)))
        self.assertTrue(torch.allclose(features[0], torch.zeros(6)))  # reordering leaves no gap
        expected = torch.tensor([1 / 3, 1.0, 1 / 3, 2 / 4, 1.0, 2 / 3]) * scale
        self.assertTrue(torch.allclose(features[1], expected), features[1])

    def test_families_are_validated_and_ordered(self):
        self.assertEqual(self.module.parse_families("align, typed"), ["typed", "align"])
        for bad in ["", "typed,typed", "magic"]:
            with self.assertRaises(ValueError):
                self.module.parse_families(bad)

    def test_head_round_trip_and_feature_use(self):
        from safetensors.torch import load_file, save_file

        config = RobertaConfig(vocab_size=32, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                               intermediate_size=32, max_position_embeddings=40, pad_token_id=self.pad)
        torch.manual_seed(0)
        encoder = RobertaModel(config, add_pooling_layer=False)
        families = ["typed", "agnostic", "align"]
        model = self.module.build_model(torch, encoder, families, self.bos, self.eos).eval()
        row = self.pair([5, 6, 7], [5, 6, 9], 10)
        ids, mask = torch.tensor([row[0]]), torch.tensor([row[1]])
        quiet = torch.zeros(1, 7)
        fired = torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0, 0.2, 1.0]])
        with torch.no_grad():
            loss, logits = model(ids, mask, symbolic=quiet, labels=torch.tensor([0]))
            _, other = model(ids, mask, symbolic=fired)
        self.assertEqual(logits.shape, (1, 2))
        self.assertTrue(torch.isfinite(loss))
        self.assertFalse(torch.allclose(logits, other))  # the flags reach the output
        with tempfile.TemporaryDirectory() as temp:
            path = str(Path(temp) / "fact_head.safetensors")
            save_file(dict(model.head.state_dict()), path)
            clone = self.module.build_model(torch, encoder, families, self.bos, self.eos).eval()
            clone.head.load_state_dict(load_file(path))
            with torch.no_grad():
                _, again = clone(ids, mask, symbolic=quiet)
        self.assertTrue(torch.allclose(logits, again))


if __name__ == "__main__":
    unittest.main()
