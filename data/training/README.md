# Prepared M3 training mixture

`paws_plus_targeted.tsv` is committed so the teammate with the M2 checkpoint can
pull and train immediately after the synthetic-data review is accepted.

- 49,401 PAWS-Wiki training pairs, unchanged except namespaced IDs.
- 1,920 synthetic training pairs: negation and antonym edits plus matched positives.
- Total: **51,321 pairs** (28,532 label 0; 22,789 label 1).

The synthetic rows are a subset of `data/fact_sensitive/train.tsv`. No synthetic
dev/test/challenge rows and no Sentence Smith/PARAPHRASUS rows are included.
Independent human review of the synthetic examples is still pending; preparation
does not certify their labels. See the synthetic data card and review queue.

`manifest.json` records the exact source hashes and output hash. To verify without
changing files:

```sh
python code/scripts/prepare_m3_data.py --verify-only
```

If the reviewed source rows change, rebuild and commit the updated source,
mixture, and manifest together:

```sh
python code/scripts/prepare_m3_data.py
```

The file is a deterministic combination of data already in this repository and
is committed deliberately for this handoff. Its size does not represent new
unique data. Follow the original dataset terms in `data/README.md`.
