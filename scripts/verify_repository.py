#!/usr/bin/env python3
"""Check required files, archived-data hashes, local links, and source syntax."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Also write the check report as JSON")
    args = parser.parse_args()
    errors = []
    required = [
        "README.md", "LICENSE", "NOTICE.md", "CITATION.cff", "CITATION.bib", "requirements.txt",
        "docs/REPRODUCIBILITY.md", "docs/RESULTS_MAP.md", "docs/PROVENANCE.md",
        "docs/VALIDATION.md",
        "docs/reference_manifest.json", "paper/main.tex", "paper/supplement.tex",
        "paper/main.pdf", "paper/supplement.pdf", "examples/gaussian_costs.py",
        "examples/calibration_demo.py", ".github/workflows/checks.yml",
    ]
    for name in required:
        if not (ROOT / name).is_file():
            errors.append(f"Missing required file: {name}")
    ignored_dirs = {"work", "runs", ".git", ".venv", "venv", "__pycache__", ".cache", "cache"}
    files = [p for p in ROOT.rglob("*") if p.is_file()
             and not any(x in ignored_dirs for x in p.relative_to(ROOT).parts)]
    python_count = 0
    json_count = 0
    for path in files:
        rel = path.relative_to(ROOT).as_posix()
        if path.suffix == ".py":
            python_count += 1
            try:
                ast.parse(path.read_text(encoding="utf-8"), filename=rel)
            except (SyntaxError, UnicodeError) as exc:
                errors.append(f"Python syntax: {rel}: {exc}")
        if path.suffix == ".json":
            json_count += 1
            try:
                json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, UnicodeError) as exc:
                errors.append(f"JSON parse: {rel}: {exc}")
        if path.suffix == ".md":
            text = path.read_text(encoding="utf-8")
            for target in re.findall(r"!?\[[^\]\n]*\]\(([^)\s]+)(?:\s+[^)]*)?\)", text):
                if "://" in target or target.startswith(("#", "mailto:")):
                    continue
                location = unquote(target.split("#", 1)[0])
                if location and not (path.parent / location).exists():
                    errors.append(f"Broken local link in {rel}: {target}")
        if path.stat().st_size >= 25 * 1024 * 1024:
            errors.append(f"File exceeds the intended 25 MiB upload size: {rel}")

    manifest_path = ROOT / "docs/reference_manifest.json"
    hash_count = 0
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for row in manifest["files"]:
            path = ROOT / row["path"]
            if not path.is_file():
                errors.append(f"Missing archived file: {row['path']}")
                continue
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != row["sha256"]:
                errors.append(f"Archived file changed: {row['path']}")
            hash_count += 1

    # All manuscript inputs and supplied figures must be present locally.
    paper = ROOT / "paper"
    for path in paper.rglob("*.tex"):
        text = re.sub(r"(?<!\\)%[^\n]*", "", path.read_text(encoding="utf-8"))
        for target in re.findall(r"\\(?:input|include)\{([^}]+)\}", text):
            candidate = paper / target
            if not candidate.suffix:
                candidate = candidate.with_suffix(".tex")
            if not candidate.is_file():
                errors.append(f"Missing TeX input in {path.relative_to(ROOT)}: {target}")
        for target in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", text):
            if "#" in target:
                continue
            candidate = paper / target
            choices = [candidate] if candidate.suffix else [candidate.with_suffix(x) for x in (".pdf", ".png", ".jpg")]
            if not any(x.is_file() for x in choices):
                errors.append(f"Missing graphic in {path.relative_to(ROOT)}: {target}")

    summary = {
        "passed": not errors,
        "tracked_candidate_files": len(files),
        "python_sources_parsed": python_count,
        "json_files_parsed": json_count,
        "archived_file_hashes_checked": hash_count,
        "largest_file_bytes": max((p.stat().st_size for p in files), default=0),
        "errors": errors,
    }
    text = json.dumps(summary, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
