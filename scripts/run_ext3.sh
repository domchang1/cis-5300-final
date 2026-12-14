#!/usr/bin/env bash
# Extension 3: explicit fact-comparison features. See docs/extension3.md.
#
# Usage, from anywhere inside the repository:
#   bash scripts/run_ext3.sh rules                 # CPU only: flag report and the no-training rule
#   bash scripts/run_ext3.sh heldout               # main run: 4 edit types in training, all features
#   bash scripts/run_ext3.sh all                   # all seven edit types, all features
#   bash scripts/run_ext3.sh heldout-agnostic      # ablation: no per-type flags
#   bash scripts/run_ext3.sh heldout-typed         # ablation: per-type flags only
#   bash scripts/run_ext3.sh paws                  # PAWS only, all features
#   bash scripts/run_ext3.sh compare               # rebuild the comparison tables only
#   bash scripts/run_ext3.sh heldout /content/drive/MyDrive/cis5300-m3/checkpoints   # checkpoints on Drive
#
# A training preset builds the same mixture as its Extension 2 control (hash-checked),
# trains with the baseline's settings, predicts dev and test, and refreshes the tables.
set -euo pipefail

PRESET="${1:?usage: run_ext3.sh rules|compare|heldout|all|heldout-agnostic|heldout-typed|paws [checkpoint_root]}"
CKPT_ROOT="${2:-checkpoints}"
PY="${PYTHON:-python3}"
cd "$(dirname "$0")/.."   # repository root; works without Git (e.g. in a container)
OUT="${EXT3_PREDICTIONS:-predictions/ext3}"   # set EXT3_PREDICTIONS=results/ext3/predictions to re-score the archive
mkdir -p "$OUT"

compare() {
  for SPLIT in dev test; do
    RUNS=(--run "baseline=results/m3/predictions/m3-${SPLIT}/m2"
          --run "ext1=results/m3/predictions/m3-${SPLIT}/m3"
          --run "ext2-heldout=results/ext2/predictions/${SPLIT}/ext2-heldout"
          --run "ext2-all=results/ext2/predictions/${SPLIT}/ext2-all")
    for RECORD in "$OUT/${SPLIT}"/*-run.json; do
      [ -e "$RECORD" ] || continue
      RUN_NAME="$(basename "$RECORD" -run.json)"
      RUNS+=(--run "${RUN_NAME}=${OUT}/${SPLIT}/${RUN_NAME}")
    done
    "$PY" scripts/compare_runs.py --split "$SPLIT" --output-dir "results/ext3/${SPLIT}" "${RUNS[@]}"
  done
  echo "Dev tables: results/ext3/dev/comparison.md  Test tables: results/ext3/test/comparison.md"
}

if [ "$PRESET" = compare ]; then compare; exit; fi

if [ "$PRESET" = rules ]; then
  for SPLIT in dev test; do
    "$PY" scripts/feature_report.py --split "$SPLIT" --output "results/ext3/${SPLIT}/feature_report.md"
    "$PY" scripts/rule_veto.py --split "$SPLIT" --name baseline-rule --output-dir "$OUT/${SPLIT}" \
      --source "results/m3/predictions/m3-${SPLIT}/m2"
    "$PY" scripts/rule_veto.py --split "$SPLIT" --name ext2-heldout-rule --output-dir "$OUT/${SPLIT}" \
      --source "results/ext2/predictions/${SPLIT}/ext2-heldout"
    "$PY" scripts/rule_veto.py --split "$SPLIT" --name ext2-all-rule --output-dir "$OUT/${SPLIT}" \
      --source "results/ext2/predictions/${SPLIT}/ext2-all"
  done
  compare; exit
fi

# Training data (an Extension 2 mixture and its hash, or PAWS alone) and feature families.
case "$PRESET" in
  heldout)          MIX=heldout; FEATURES=typed,agnostic,align ;;
  all)              MIX=all;     FEATURES=typed,agnostic,align ;;
  heldout-agnostic) MIX=heldout; FEATURES=agnostic,align ;;
  heldout-typed)    MIX=heldout; FEATURES=typed ;;
  paws)             MIX=paws;    FEATURES=typed,agnostic,align ;;
  *) echo "unknown preset: $PRESET" >&2; exit 2 ;;
esac
case "$MIX" in
  all)     EXPECT=241343cf6745a965e420780083c2e1e286a567f0fca34c7db1ea35eb8acfa701 ;;
  heldout) EXPECT=94f7d262f3e4dfac55e149a46d07358db99a0954fe3996e4aa7d0af218028da6 ;;
esac
if [ "$MIX" = paws ]; then
  TRAIN=data/paws_wiki/train.tsv
else
  TRAIN="$OUT/paws-plus-${MIX}.tsv"
  "$PY" scripts/build_ext2_mixture.py --preset "$MIX" --output "$TRAIN" --expect-sha256 "$EXPECT"
fi

NAME="ext3-${PRESET}"
CKPT="${CKPT_ROOT}/roberta-${NAME}"
"$PY" -u fact-model.py train --train "$TRAIN" --dev data/paws_wiki/dev.tsv --features "$FEATURES" \
  --output-dir "$CKPT" --epochs 3 --seed 42 --fp16 2>&1 | tee "$OUT/train-${NAME}.log"

for SPLIT in dev test; do
  "$PY" scripts/predict_run.py --model-dir "$CKPT" --name "$NAME" --split "$SPLIT" \
    --predict-script fact-model.py --output-dir "$OUT/${SPLIT}" --fp16 --overwrite
done
compare
