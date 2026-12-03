# M3 handoff: teammate with the M2 checkpoint

1. Pull `main`, accept/correct the synthetic-data review, and run
   `python scripts/prepare_m3_data.py --verify-only`. The prepared training file
   is already committed; no checkpoint is needed to prepare it.
2. Restore the **full M2 model/tokenizer folder** as `checkpoints/roberta-base`
   (or use its actual path in the evaluation command).
3. Train the augmented model on a GPU:

   ```sh
   python strong-baseline.py train --train data/training/paws_plus_targeted.tsv --dev data/paws_wiki/dev.tsv --output-dir checkpoints/roberta-targeted --epochs 3 --seed 42 --fp16
   ```

4. Compare development results, then run the fixed tests after settings are final:

   ```sh
   python scripts/evaluate_m3.py --baseline-model checkpoints/roberta-base --extension-model checkpoints/roberta-targeted --split dev --output-dir predictions/m3-dev --fp16
   python scripts/evaluate_m3.py --baseline-model checkpoints/roberta-base --extension-model checkpoints/roberta-targeted --split test --output-dir predictions/m3-test --fp16
   ```

5. Share `comparison.md`, `scores.json`, `run.json`, training output and saved
   predictions from the run. Use the measured improvement/regression in the
   one-page M3 report and draft slides. Check PAWS performance, negation/antonym
   rejection, and valid-paraphrase acceptance together.

Install `requirements.txt` in the GPU environment first. Full instructions and
output descriptions: [docs/m3_workflow.md](docs/m3_workflow.md).
