"""Optional exact RoBERTa length check; requires tokenizers and huggingface_hub."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

REVISION = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"


def check(directory):
    import tokenizers
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("FacebookAI/roberta-base", "tokenizer.json", revision=REVISION, token=False,
                            cache_dir="/tmp/cis5300-tokenizer-cache")
    tokenizer = tokenizers.Tokenizer.from_file(path)
    tokenizer.no_truncation()
    tokenizer.no_padding()
    result = {"tokenizer": "FacebookAI/roberta-base", "revision": REVISION,
              "tokenizers_version": tokenizers.__version__,
              "tokenizer_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
              "truncation_enabled": False, "includes_special_tokens": True, "splits": {}}
    for name in ("train", "dev", "test", "challenge", "train_targeted"):
        file_path = directory / f"{name}.tsv"
        with file_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))
        lengths = [len(tokenizer.encode(r["sentence1"], r["sentence2"]).ids) for r in rows]
        result["splits"][name] = {"pairs": len(rows), "maximum_pair_tokens": max(lengths),
                                  "pairs_over_128": sum(n > 128 for n in lengths),
                                  "data_sha256": hashlib.sha256(file_path.read_bytes()).hexdigest()}
        if max(lengths) > 128:
            raise ValueError(f"{name} contains pairs longer than the current 128-token model limit")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/fact_sensitive"))
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = check(args.data_dir)
    if args.report:
        args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
