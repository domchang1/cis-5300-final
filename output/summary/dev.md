# Reproduced dev scores

Accuracy in percent / positive-class F1 as a fraction.
Scores re-evaluate archived labels; they do not rerun inference or training.

| Run | paws-dev | facts-dev |
|---|---:|---:|
| majority | 55.76 / 0.0000 | 50.00 / 0.0000 |
| baseline | 94.41 / 0.9383 | 62.62 / 0.7279 |
| ext1 | 94.36 / 0.9379 | 72.02 / 0.7814 |
| ext2-all | 94.60 / 0.9394 | 99.88 / 0.9988 |
| ext2-all-matched | 94.88 / 0.9431 | 99.76 / 0.9976 |
| ext2-heldout | 94.45 / 0.9386 | 79.88 / 0.8325 |
| ext3-all | 94.66 / 0.9408 | 99.88 / 0.9988 |
| ext3-heldout | 94.55 / 0.9395 | 82.50 / 0.8511 |
| ext3-heldout-agnostic | 94.69 / 0.9411 | 85.95 / 0.8768 |
| ext3-heldout-typed | 94.67 / 0.9408 | 80.00 / 0.8333 |
| ext3-paws | 94.39 / 0.9380 | 59.64 / 0.7065 |
| baseline-rule | 93.99 / 0.9332 | 87.38 / 0.8879 |
| ext2-heldout-rule | 94.03 / 0.9334 | 100.00 / 1.0000 |
| ext2-all-rule | 94.14 / 0.9338 | 100.00 / 1.0000 |
