#!/usr/bin/env bash
# Train and evaluate one Extension 2 variant on a GPU (Colab), then refresh the comparison tables.
#
# Usage, from anywhere inside the repository:
#   bash code/scripts/run_ext2.sh all                       # all seven edit types (main run)
#   bash code/scripts/run_ext2.sh all-matched               # all types at Extension 1's data size
#   bash code/scripts/run_ext2.sh heldout                   # train on 4 types, test on 3 unseen ones
#   bash code/scripts/run_ext2.sh all /content/drive/MyDrive/cis5300-m3/checkpoints   # save checkpoints on Drive
#
# Steps: build the training mixture (and check its hash), train RoBERTa-base with
# the same settings as the baseline and Extension 1, predict dev and test, and
# compare every Extension 2 run found so far with the archived baseline and Extension 1.
set -euo pipefail

PRESET="${1:?usage: run_ext2.sh all|all-matched|heldout [checkpoint_root]}"
CKPT_ROOT="${2:-checkpoints}"
NAME="ext2-${PRESET}"
PY="${PYTHON:-python3}"
cd "$(dirname "$0")/../.."   # works in an extracted archive without Git

# Hashes of the mixtures built from the committed data (see docs/extension2.md).
case "$PRESET" in
  all)         EXPECT=241343cf6745a965e420780083c2e1e286a567f0fca34c7db1ea35eb8acfa701 ;;
  all-matched) EXPECT=ddcd81d32a096f36cc7b473b404e04fde0f7adfaddddbcdbcbe0270d94967379 ;;
  heldout)     EXPECT=94f7d262f3e4dfac55e149a46d07358db99a0954fe3996e4aa7d0af218028da6 ;;
  *) echo "unknown preset: $PRESET" >&2; exit 2 ;;
esac

mkdir -p predictions/ext2
MIXTURE="predictions/ext2/paws-plus-${PRESET}.tsv"
"$PY" code/scripts/build_ext2_mixture.py --preset "$PRESET" --output "$MIXTURE" --expect-sha256 "$EXPECT"

CKPT="${CKPT_ROOT}/roberta-${NAME}"
"$PY" -u code/strong-baseline.py train --train "$MIXTURE" --dev data/paws_wiki/dev.tsv \
  --output-dir "$CKPT" --epochs 3 --seed 42 --fp16 2>&1 | tee "predictions/ext2/train-${NAME}.log"

for SPLIT in dev test; do
  "$PY" code/scripts/predict_run.py --model-dir "$CKPT" --name "$NAME" --split "$SPLIT" \
    --output-dir "predictions/ext2/${SPLIT}" --fp16 --overwrite
done

# Compare the archived baseline and Extension 1 with every Extension 2 run that has predictions.
for SPLIT in dev test; do
  RUNS=(--run "baseline=output/m3/predictions/m3-${SPLIT}/m2" --run "ext1=output/m3/predictions/m3-${SPLIT}/m3")
  for RECORD in predictions/ext2/"${SPLIT}"/ext2-*-run.json; do
    [ -e "$RECORD" ] || continue
    RUN_NAME="$(basename "$RECORD" -run.json)"
    RUNS+=(--run "${RUN_NAME}=predictions/ext2/${SPLIT}/${RUN_NAME}")
  done
  "$PY" code/scripts/compare_runs.py --split "$SPLIT" --output-dir "output/ext2/${SPLIT}" "${RUNS[@]}"
done

echo "Done. Dev tables: output/ext2/dev/comparison.md  Test tables: output/ext2/test/comparison.md"
