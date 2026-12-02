# Paraphrase detection data

Three external sources are kept separate. Of these, only `paws_wiki` has
train/dev/test splits. `sentence_smith` and `paraphrasus` are evaluation-only.

The new synthetic [fact_sensitive](fact_sensitive/README.md) corpus has its own
seed-disjoint splits and a targeted training subset for the Milestone 3 extension.
Independent human review is pending; read its data card before use.

All data files are UTF-8 TSV with a header row. Sentences contain literal quotes, so
load with `pandas.read_csv(path, sep="\t", quoting=3)`. Label 1 = paraphrase, 0 = not.

| Folder | Role | Status |
|---|---|---|
| `paws_wiki/` | Train the classifier, choose settings, final test | Human-labeled release |
| `sentence_smith/` | Extra test data, examples of controlled edits | Machine-generated edits, detector-filtered |
| `paraphrasus/` | Evaluation by dataset or challenge | Benchmark release |

## paws_wiki/
PAWS-Wiki Labeled (Final), Zhang et al., 2019: train 49,401, dev 8,000, test 8,000.
See `paws_wiki/README.md`.

## sentence_smith/
Li et al., 2025. From `filtered_data/` at github.com/impresso/sentence-smith, commit b497c3a.
Each source row (original, modified, paraphrase) became up to two pairs:
(original, paraphrase, 1) and (original, modified, 0). Exact repeats were dropped.

| File | Source rows | Pairs | Label 1 | Label 0 | PAWS overlap |
|---|---|---|---|---|---|
| `chatgpt_source.tsv` | 11,456 | 17,944 | 6,488 | 11,456 | none found |
| `paws_source.tsv` | 1,737 | 2,750 | 1,062 | 1,688 | all from PAWS dev |

Columns: `pair_id` (unique, `<group_id>-<n>`, added so the files can be scored), `group_id` (shared by all pairs with the same original), `sentence1`, `sentence2`,
`label`, `edit_type`, `proposal_category`, `source_file`, `paws_overlap`.

`edit_type` is RS (role swap), RD, antonym, hypernym, polarity_negation or paraphrase.
`proposal_category` marks the two that match our categories: RS = role_swap,
polarity_negation = negation.

Do not treat `paws_source.tsv` as new data: its originals and paraphrases come from PAWS dev.
Edits are machine-generated and can change more than one fact, so inspect them before use.

## paraphrasus/
Michail et al., 2025. From `datasets_no_results/` at github.com/impresso/paraphrasus,
commit 226437f. Labels and score filters follow `DEFAULT_PROFILE` in the repo's `labels.py`.
Report each file or challenge separately, never one combined score.

| Challenge | File | Pairs | Labels | Language |
|---|---|---|---|---|
| classify | `pawsx.tsv` | 14,000 | 6,285 pos / 7,715 neg | de, en, es, fr, ja, ko, zh |
| classify | `sts_h.tsv` | 338 | 109 pos / 229 neg | en |
| classify | `mrpc.tsv` | 1,725 | 1,147 pos / 578 neg | en |
| minimize | `snli_pre_hyp.tsv`, `snli_hyp_pre.tsv` | 6,632 each | all 0 | en |
| minimize | `anli_pre_hyp.tsv`, `anli_hyp_pre.tsv` | 798 each | all 0 | en |
| minimize | `xnli_pre_hyp.tsv`, `xnli_hyp_pre.tsv` | 16,700 each | all 0 | de, en, es, fr, zh |
| minimize | `sts.tsv` (score from 0 up to 3) | 706 | all 0 | en |
| minimize | `sick.tsv` (score from 1 up to 3) | 2,305 | all 0 | en |
| maximize | `true.tsv` | 167 | all 1 | en |
| maximize | `simp.tsv` | 600 | all 1 | en |

Columns: `pair_id`, `sentence1`, `sentence2`, `label`, `score`, `language`, `paws_overlap`.
`language` is filled only where the source records it. The language shown as en above for
other files comes from the source datasets and is not a stored field.

In minimize and maximize, the label is the benchmark's expected answer for the whole
dataset, not a per-pair human paraphrase judgment.

PAWS-derived: `pawsx.tsv` is built from PAWS. `paws_overlap` shows exact-sentence matches
against our PAWS splits. Translated rows will not match by text even when derived from PAWS.

## Overlap checks
Sentences were compared to PAWS after lowercasing and removing punctuation. This finds exact
matches only, not near-duplicates or translations.

## Licenses
`sentence_smith/LICENSE` and `paraphrasus/LICENSE` are each repo's AGPL-3.0 license. The
datasets inside PARAPHRASUS come from third parties and may carry their own terms. Check
those terms before sharing this archive publicly.
