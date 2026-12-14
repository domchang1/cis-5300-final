"""Build the rubric's portable code/data/output ZIP without Git or model weights."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[2]
IGNORED = {"__pycache__", ".venv", ".git", ".DS_Store"}


def build(destination):
    destination = destination.resolve()
    for folder in ("data", "code", "output"):
        if destination.is_relative_to(ROOT / folder):
            raise ValueError("write the ZIP outside data/, code/, and output/")
    selected = [ROOT / "README.md", ROOT / "SUBMISSION.md"]
    for folder in ("data", "code", "output"):
        selected += [p for p in (ROOT / folder).rglob("*") if p.is_file()
                     and not any(part in IGNORED for part in p.relative_to(ROOT).parts)
                     and p.suffix not in {".pyc", ".pyo"}]
    destination.parent.mkdir(parents=True, exist_ok=True)
    hashes = []
    with ZipFile(destination, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(selected):
            name = path.relative_to(ROOT).as_posix()
            contents = path.read_bytes()
            info = ZipInfo(name, date_time=(2026, 12, 14, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, contents)
            hashes.append(f"{hashlib.sha256(contents).hexdigest()}  {name}")
        manifest = ZipInfo("MANIFEST.sha256", date_time=(2026, 12, 14, 0, 0, 0))
        manifest.compress_type = ZIP_DEFLATED
        manifest.external_attr = 0o100644 << 16
        archive.writestr(manifest, "\n".join(hashes) + "\n")
    print(f"Built {destination}: {len(selected)} files, {destination.stat().st_size:,} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist/cis5300-code-data-output.zip")
    args = parser.parse_args()
    try:
        build(args.output)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"build_submission.py: {exc}\n")


if __name__ == "__main__":
    main()
