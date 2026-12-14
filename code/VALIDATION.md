# Submission validation — December 14, 2026

- Both remote extension heads were fetched and compared with the previously reviewed results: E2 `e03978aa93a5ba0c970b62e59b1297603052b9ab`, E3 `52d8e186911cc6e3e56022bedeb017d78933deec`.
- E3 contains E2 in its history. Integration merge `181cc35` preserves both histories and the original prediction bytes. The submission-layout commit is separate.
- The original branch tests pass before reorganization: 32 discovered, 29 passed, 3 neural-model tests skipped because the local Torch/Transformers stack cannot load.
- The same suite passes after restructuring and after extraction into a directory without Git metadata: 29 passed, 3 skipped.
- `reproduce_results.py` verifies 84 submitted prediction files and 518,336 rows, including the majority baseline. All archived model/rule scores, gold labels, prediction hashes, per-edit scores, and rule replays match.
- The generated ZIP passes CRC checks; every file matches its SHA-256 manifest. The extracted ZIP independently passes the full scoring verifier without Git or model weights.
- All Python source files parse, both shell runners pass Bash syntax checks, the feature-model command-line loader opens, and the committed 51,321-row targeted training mixture verifies.
- Local Markdown links in current instructions resolve. Historical report sources and original JSON paths remain clearly identified as earlier snapshots.

These checks do not rerun neural training or checkpoint inference, validate unavailable external checkpoints, or constitute independent semantic annotation. The optional Modal launcher was not executed, and no paid training was started. Final report approval, final slides/video, mentor agreement, and Drive/Gradescope delivery remain team tasks.
