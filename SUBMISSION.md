# Final submission checklist

Based on the [official CIS 5300 Fall 2026 requirements](https://www.cis.upenn.edu/~myatskar/teaching/cis5300_fa26/term-project.html), reviewed December 13, 2026. Final due date: December 17, 2026; verify the exact cutoff on Gradescope.

## Code/data/output package

- [x] `data/`: supplied training/dev/test splits, synthetic data, provenance, licenses, and mixture manifest.
- [x] `code/`: simple/strong baselines, E1–E3, scoring, tests, and step-by-step reproduction commands.
- [x] `output/`: all archived dev/test predictions, separate gold copies, logs, provenance, scoring commands and expected scores.
- [x] Combined CPU rescoring and archive builder; ZIP can run without Git metadata or checkpoints.
- [ ] Team verifies access to external checkpoints and any historical environment details needed for inference/retraining. Saved metrics can be reproduced without them.

Build the code/data/output ZIP with `python3 code/scripts/build_submission.py`. It excludes report drafts, slides, video, model weights, scratch predictions, and Git metadata. Those exclusions do not remove any of the committed branch experiments or their saved predictions.

## Separate final deliverables

- [ ] Final report PDF. The repository's December 13 report is an author-review draft; resolve names/credits, final operating criterion, and remaining TBDs before export.
- [ ] Final presentation slides PDF.
- [ ] Seven-minute recorded presentation.
- [ ] Confirm mentor agreement on the implemented extensions and applicable meeting obligations.
- [ ] Review whether the separate ranking study is part of the final experiment record. Its uncommitted local work has not been folded into E2/E3.
- [ ] Shared Drive folder with report, slides, video, and the code/data/output ZIP; verify staff access.
- [ ] Submit the Drive folder link on Gradescope.

The report should describe both successful and unsuccessful extensions, measured dev/test results, ablations, comparability limits, and best-system error analysis. E1/E2 augmentation and E3 model changes provide two distinct intervention families; the rubric asks for attempts at improvement, not two guaranteed successes.

Independent semantic annotation, repeated seeds, and additional external evaluation would strengthen the research but are not explicit extra minimum requirements on the linked page. Keep uncompleted work labeled as such.
