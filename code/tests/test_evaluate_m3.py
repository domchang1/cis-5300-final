"""Exercise the evaluation CLI and comparison metrics without model downloads."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("evaluate_m3", ROOT / "code/scripts/evaluate_m3.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.output = self.root / "output"
        self.output.mkdir()
        for relative in ["paws_wiki/dev.tsv", "fact_sensitive/dev.tsv"]:
            path = self.data / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("pair_id\tsentence1\tsentence2\tlabel\tedit_type\na\tA\tA again\t1\tparaphrase\nb\tB\tNot B\t0\tnegation\n")
        for name in ["paws-dev", "facts-dev"]:
            (self.output / f"m2-{name}.tsv").write_text("pair_id\tlabel\nb\t0\na\t0\n")
            (self.output / f"m3-{name}.tsv").write_text("pair_id\tlabel\na\t1\nb\t0\n")

    def tearDown(self):
        self.temp.cleanup()

    def command(self, *extra):
        return [sys.executable, str(ROOT / "code/scripts/evaluate_m3.py"),
                "--baseline-model", str(self.root / "m2"),
                "--extension-model", str(self.root / "m3"),
                "--data-dir", str(self.data), "--output-dir", str(self.output), *extra]

    def test_score_only_and_delta(self):
        (self.output / "run.json").write_text('{"original_inference": true}\n')
        result = subprocess.run(self.command("--score-only"), capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        scores = json.loads((self.output / "scores.json").read_text())
        self.assertEqual(scores["facts-dev"]["m2"]["accuracy"], .5)
        self.assertEqual(scores["facts-dev"]["m3"]["f1"], 1.)
        self.assertEqual(scores["facts-dev"]["m2"]["by_edit_type"]["paraphrase"]["accuracy"], 0.)
        self.assertIn("+50.00", (self.output / "comparison.md").read_text())
        record = json.loads((self.output / "rescoring.json").read_text())
        self.assertEqual(record["mode"], "score-only")
        self.assertFalse(record["checkpoints"]["m2"]["identity_verified"])
        self.assertTrue(json.loads((self.output / "run.json").read_text())["original_inference"])

    def test_missing_prediction_ids_fail(self):
        (self.output / "m3-facts-dev.tsv").write_text("pair_id\tlabel\na\t1\n")
        result = subprocess.run(self.command("--score-only"), capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("missing predictions", result.stderr)
        self.assertFalse((self.output / "scores.json").exists())

    def test_dry_run_without_checkpoints_or_torch(self):
        result = subprocess.run(self.command("--dry-run"), capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["split"], "dev")
        self.assertEqual(len(plan["commands"]), 4)
        self.assertFalse((self.output / "run.json").exists())

    def test_existing_run_not_overwritten(self):
        result = subprocess.run(self.command(), capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("not empty", result.stderr)

    def test_test_matrix_has_four_datasets(self):
        self.assertEqual(len(module.datasets(self.data, "test")), 4)
        self.assertNotIn("facts-challenge", module.datasets(self.data, "dev"))

    def test_checkpoint_requires_tokenizer(self):
        checkpoint = self.root / "incomplete-model"
        checkpoint.mkdir()
        (checkpoint / "config.json").write_text('{}')
        (checkpoint / "model.safetensors").write_bytes(b'not-a-real-model')
        with self.assertRaisesRegex(ValueError, "tokenizer files"):
            module.checkpoint_info(checkpoint)


if __name__ == "__main__":
    unittest.main()
