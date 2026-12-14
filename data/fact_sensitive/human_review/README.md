# Blind human review

Independent check of the 56 training pairs in `../review_queue.tsv`. The dataset
builder never writes to this folder, so regenerating the data cannot overwrite
completed answers.

| File | Who uses it |
|---|---|
| `review_sheet.csv` | The reviewer fills it in. Pairs are shuffled; it shows no labels or edit types. |
| `review_key.tsv` | The scoring script. **Reviewers: do not open it.** (`../review_queue.tsv` also shows the labels.) |
| `review_results.tsv` | Written by `code/scripts/score_review.py` after review. |

## Instructions for the reviewer

Open `review_sheet.csv` in Excel, Numbers or Google Sheets and fill one row per
pair. Judge each pair on its own; don't try to guess how the data was generated.
Answer with `yes` or `no`.

- **same_meaning**: `yes` if the two sentences describe exactly the same fact:
  same people in the same roles, same action, date, duration, negation and
  possibility. `no` if any of those differs.
- **fluent**: `yes` if both sentences read as natural, grammatical English
  (formal phrasing is fine).
- **single_fact_edit**: only when `same_meaning` is `no`: `yes` if exactly one
  fact differs, `no` if more than one does or the difference is unclear. Leave
  it blank when `same_meaning` is `yes`.
- **notes**: anything ambiguous or odd. Required for any pair you were unsure about.
- **reviewer**: your name or initials on every row.

Keep the file as CSV when you save it.

## Score the review

```sh
python code/scripts/score_review.py
```

It prints label agreement (overall, Cohen's kappa, by edit type) and lists every
disagreement, non-fluent pair, and meaning-changing pair that isn't a single
fact edit. Fix systematic problems in `code/scripts/build_fact_sensitive.py`, rebuild
and re-verify the mixture; don't edit generated TSVs by hand.

To rebuild the blank sheet (it refuses to overwrite a sheet with answers unless
given `--force`):

```sh
python code/scripts/make_review_sheet.py
```
