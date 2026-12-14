"""Run Extension 3 training presets on Modal GPUs, in parallel, and copy the outputs back.

Each preset runs code/scripts/run_ext3.sh on one NVIDIA L4 with mixed precision, the
same GPU type and precision as the Colab runs of Extensions 1 and 2.

    modal run code/scripts/modal_ext3.py                                  # all five presets
    modal run code/scripts/modal_ext3.py --presets heldout,all            # a subset

Predictions, run records and training logs are written to predictions/ext3/
locally. Checkpoints stay on the Modal volume "cis5300-ext3" under checkpoints/
(download one with: modal volume get cis5300-ext3 checkpoints/roberta-ext3-heldout <dir>).
Afterwards rebuild the tables with: bash code/scripts/run_ext3.sh compare
"""

import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
PRESETS = ["heldout", "all", "heldout-agnostic", "heldout-typed", "paws"]

app = modal.App("cis5300-ext3")
volume = modal.Volume.from_name("cis5300-ext3", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch>=2.3", "transformers>=4.40,<6", "safetensors")
    .add_local_dir(ROOT, "/repo", ignore=[".venv", ".git", "checkpoints", "predictions", "**/__pycache__", "report"])
)


@app.function(image=image, gpu="L4", volumes={"/vol": volume}, timeout=3 * 60 * 60)
def train(preset: str) -> dict[str, bytes]:
    """Train and predict one preset; return its small output files by relative path."""
    import importlib.metadata
    import shutil

    work = Path("/work")
    shutil.copytree("/repo", work)  # the mounted repository is read-only
    versions = {name: importlib.metadata.version(name) for name in ("torch", "transformers")}
    print(f"preset={preset} versions={versions}", flush=True)
    subprocess.run(["bash", "code/scripts/run_ext3.sh", preset, "/vol/checkpoints"], cwd=work, check=True)
    name = f"ext3-{preset}"
    outputs = work / "predictions/ext3"
    files = {}
    for path in [outputs / f"train-{name}.log", *outputs.glob(f"dev/{name}-*"), *outputs.glob(f"test/{name}-*")]:
        relative = str(path.relative_to(outputs))
        files[relative] = path.read_bytes()
        saved = Path("/vol/outputs") / relative  # a second copy, in case the local client disconnects
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_bytes(files[relative])
    volume.commit()
    return files


@app.local_entrypoint()
def main(presets: str = ",".join(PRESETS)):
    chosen = [p.strip() for p in presets.split(",") if p.strip()]
    unknown = set(chosen) - set(PRESETS)
    if unknown:
        raise SystemExit(f"unknown presets: {sorted(unknown)}; choose from {PRESETS}")
    target = ROOT / "predictions/ext3"
    for preset, result in zip(chosen, train.map(chosen, return_exceptions=True)):
        if isinstance(result, Exception):
            print(f"{preset}: FAILED: {result}")
            continue
        for relative, content in result.items():
            path = target / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        print(f"{preset}: saved {len(result)} files under {target}")
