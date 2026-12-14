"""Predict every evaluation set for ONE checkpoint and save the predictions under a run name.

evaluate_m3.py compares exactly two checkpoints. Extension 2 compares several
(baseline, Extension 1, and each Extension 2 variant), and the baseline and
Extension 1 predictions are already archived in output/m3/. So this script
only predicts the new model; code/scripts/compare_runs.py then scores all runs.

    python code/scripts/predict_run.py --model-dir checkpoints/roberta-all --name ext2-all \
        --split test --output-dir predictions/ext2/test --fp16

Writes ``<output-dir>/<name>-<dataset>.tsv`` for each dataset of the split and
``<output-dir>/<name>-run.json`` with checkpoint and data hashes and the commands.
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_m3 import ROOT, checkpoint_info, datasets, prediction_command, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--name", required=True, help="run name used as the prediction file prefix")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--predict-script", type=Path, default=ROOT / "code/strong-baseline.py",
                        help="script whose 'predict' command loads the checkpoint (code/fact-model.py for Extension 3)")
    args = parser.parse_args()
    if not args.name.replace("-", "").replace("_", "").isalnum():
        parser.error("--name may contain only letters, digits, '-' and '_'")
    try:
        checkpoint = checkpoint_info(args.model_dir.resolve())
        output = args.output_dir.resolve()
        output.mkdir(parents=True, exist_ok=True)
        records = []
        for dataset, gold in datasets(args.data_dir.resolve(), args.split).items():
            prediction = output / f"{args.name}-{dataset}.tsv"
            if prediction.exists() and not args.overwrite:
                raise ValueError(f"{prediction} exists; use --overwrite to replace it")
            command = prediction_command(args.model_dir.resolve(), gold, prediction, args)
            command[1] = str(args.predict_script.resolve())
            print(f"Predicting {args.name}: {dataset}", flush=True)
            subprocess.run(command, cwd=ROOT, check=True)
            records.append({"dataset": dataset, "gold_sha256": sha256(gold),
                            "predictions": prediction.name, "predictions_sha256": sha256(prediction),
                            "command": command})
        (output / f"{args.name}-run.json").write_text(json.dumps({
            "utc_time": datetime.now(timezone.utc).isoformat(), "name": args.name, "split": args.split,
            "predict_script": args.predict_script.name,
            "checkpoint": checkpoint, "batch_size": args.batch_size, "max_length": args.max_length,
            "fp16_requested": args.fp16, "artifacts": records}, indent=2) + "\n")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"predict_run.py: {error}\n")
    print(f"Saved {args.name} predictions in {output}")


if __name__ == "__main__":
    main()
