# Fact-sensitive controlled pairs, version 1.0

This is a newly generated **synthetic augmentation and diagnostic corpus** for
Milestone 3. It contains 9,800 unique pairs from 700 fictional seed events.
It does not copy sentences from PAWS, Sentence Smith, or PARAPHRASUS.
It is suitable for a first controlled training experiment; its difficulty for
the project model and its label quality under independent human annotation are
not established yet.

## Files

| File | Seeds | Pairs | Label 1 | Label 0 | Purpose |
|---|---:|---:|---:|---:|---|
| `train.tsv` | 480 | 6,720 | 3,360 | 3,360 | All seven augmentation types |
| `dev.tsv` | 60 | 840 | 420 | 420 | Select settings; inspect errors |
| `test.tsv` | 60 | 840 | 420 | 420 | Fixed evaluation on new seeds/names |
| `challenge.tsv` | 100 | 1,400 | 700 | 700 | New seeds, names, predicate pairs and outer sentence patterns |
| `train_targeted.tsv` | 480 | 1,920 | 960 | 960 | **Subset of train**, negation/antonym controls only |
| `review_queue.tsv` | — | 56 | 28 | 28 | **Subset of train**, blank fields for independent human review |

The primary train/dev/test split is 80/10/10 by seed. Challenge is an additional
split. The targeted and review views do not add unique examples to the total.
All variants of a seed stay in one split. Entity name pools are also disjoint.
Challenge shares semantic edit categories with train but holds out three entire
predicate contrasts and two sentence frames. It is not a guarantee of generalization
to arbitrary syntax, natural text, or categories never seen in pretraining.

## What is generated

Each event records an actor, patient, predicate/direction, exact calendar date,
exact duration in minutes, proposition negation, and possibility. Names and
events are fictional. Assertions describe semantic content, not checked facts
about real people.

Every seed has seven meaning-preserving rewrites and seven negatives. Each
negative has a matched positive with the same anchor and target rendering style.
Positives use voice alternation, reordered date/duration phrases, equivalent
date notation, and written-versus-digit numbers. They do not use broad lexical
synonyms whose equivalence would need context.

| Negative type | Change |
|---|---|
| `negation` | Negate or un-negate the entire event proposition |
| `antonym` | Substitute an opposing predicate, in both directions |
| `role_swap` | Exchange actor and patient; keep everything else |
| `number` | Change the exact duration |
| `date` | Change only the year |
| `entity` | Substitute a distinct actor name |
| `modality` | Assert the proposition versus assert that it is possible |

Ten predicate contrasts occur in primary splits (e.g. praise/criticize,
support/oppose, encourage/discourage); three others occur only in challenge.
The complete catalogue and generation rules are in `code/scripts/build_fact_sensitive.py`.
Each type has 480/60/60/100 negatives in train/dev/test/challenge, respectively.
Both negated and affirmative anchors and both actual and possible anchors occur.
Changed predicates need not be logical complements: a negative means failure of
mutual entailment, not necessarily a contradiction. In particular, a role swap
changes one relational fact while changing two semantic fields.

Negation uses explicit scope: "It is not the case that ...". Possibility uses
"It is possible that ...", outside any negation. This avoids treating "did not
help for exactly five minutes" as an unambiguous assertion about how long
non-help lasted. There is no permission/deontic interpretation of "may".
This choice is controlled English and makes the corpus less natural than news.

## Schema and loading

Files are UTF-8 TSV with literal quotes (use `csv.QUOTE_NONE` or
`pandas.read_csv(path, sep="\t", quoting=3)`). `pair_id`, `sentence1`, `sentence2`,
and `label` work directly with the existing baseline/scoring code.

Metadata: `seed_id`, `pair_group_id` (the positive/negative control pair),
`edit_type`, `control_for`, `split`, `source`, `changed_fields`, `template1`,
`template2`, `semantic1`, `semantic2`, and `review_status`.
`semantic1/2` are the source records used to derive the label. **Only sentence1
and sentence2 are model inputs.** Metadata, especially the semantic records,
would disclose the construction and must not be included as text features.

For positives `edit_type=paraphrase`; `control_for` identifies the matched
negative category. Score by `edit_type` to read rejection of each factual edit
alongside acceptance of valid rewrites. Constant-label baselines get 50% overall
accuracy; always-negative predictions get F1=0. No neural score is claimed.

## Validation and human review

`manifest.json` records version, sizes and SHA-256 hashes. `validation.json`
records checks for unique IDs and unordered pairs, label/record consistency,
the intended changed fields, matched controls, split isolation, entity isolation,
challenge isolation, and normalized exact sentence overlap against all three
attached resources. This is generation-integrity validation, not an independent
semantic annotation or an NLI check. It cannot prove paraphrase equivalence.

`tokenizer_check.json` records an exact length check with the pinned RoBERTa-base
tokenizer. All pairs fit within 128 tokens including special tokens; the maximum
is 78 tokens. No generated factual change is lost to the current truncation limit.
The optional check script requires `tokenizers` and `huggingface_hub`:

```sh
python code/scripts/check_fact_sensitive_lengths.py --report /tmp/fact-token-lengths.json
```

Independent human review remains pending for **all** rows. The training-only
review queue covers each category, label, anchor polarity, and possibility state.
Have a teammate fill `human_label`, `fluent`, `single_fact_edit`, `reviewer`,
and `notes`; measure agreement and inspect scope/fluency issues before training.
Reject or correct ambiguous examples and version any change. Record the review
in a separate file so regeneration does not overwrite completed annotations.

The 9,800 pairs are correlated: there are only 700 independent seed groups and
a small family of templates. Randomly splitting rows would leak near copies.
For uncertainty estimates, resample seeds rather than individual rows. Exact
overlap checks do not establish absence of semantic overlap or pretraining exposure.

## Reproduce and use

From the repository root, using Python 3.10+ and the standard library:

```sh
# Regenerate elsewhere first; the builder overwrites generated TSVs and the blank review sheet.
python code/scripts/build_fact_sensitive.py --output-dir /tmp/fact-sensitive-regenerated
python code/scripts/validate_fact_sensitive.py --data-dir data/fact_sensitive --existing-data data
python -m unittest discover -s tests -v

# Keep existing PAWS/Sentence Smith/PARAPHRASUS files unchanged; build a training mixture.
python code/scripts/mix_fact_sensitive.py --output predictions/paws-plus-targeted.tsv

# Use your supported PyTorch/Transformers environment as for the baseline.
python code/strong-baseline.py train --train predictions/paws-plus-targeted.tsv --dev data/paws_wiki/dev.tsv --output-dir checkpoints/roberta-targeted --fp16
python code/strong-baseline.py predict --model-dir checkpoints/roberta-targeted --input data/fact_sensitive/test.tsv --output predictions/targeted-facts-test.tsv --fp16
python code/score.py data/fact_sensitive/test.tsv predictions/targeted-facts-test.tsv --metric both --group-by edit_type
```

For the M3 comparison, evaluate the original M2 checkpoint and the augmented
model on the same synthetic test/challenge, PAWS test, and Sentence Smith files.
Select settings on dev, then evaluate once on the fixed test/challenge sets.
Keep Sentence Smith and PARAPHRASUS evaluation-only. The mixture utility rejects
synthetic dev/test/challenge rows. Its default adds 1,920 targeted pairs to 49,401
PAWS pairs (51,321 total). `--augmentation data/fact_sensitive/train.tsv` instead
uses all seven types; that is a distinct experiment.

This corpus uses independently authored templates and the project's proposed
edit taxonomy; it is not the Sentence Smith AMR/NLI generation pipeline. It adds
controlled dates, durations, entities and modality but does not establish novelty
or a complete benchmark of factual equivalence. Any claimed improvement needs
an actual model run, retained predictions, and human review evidence.
