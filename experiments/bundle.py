"""Create a source distribution with reproducible provenance and no Git history."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path

from .common import canonical_hash, capture_source

MANIFEST = "SOURCE.json"
ROOT_FILES = {".gitignore", "README.md", "RUNNING.md", "requirements-experiments.txt", "requirements-a100.txt", "Dockerfile", ".dockerignore", "DOCKER.md"}
SOURCE_DIRS = {"w4a16", "benchmarks", "experiments", "configs", "notebooks", "tests", "llama_int4_reference"}


def _allowed_source_file(name: str) -> bool:
    path = Path(name)
    parts = path.parts
    return name in ROOT_FILES or (
        len(parts) > 1 and parts[0] in SOURCE_DIRS and (
            path.suffix == ".py"
            or (parts[0] == "configs" and path.suffix == ".json")
            or (parts[0] == "notebooks" and path.suffix == ".ipynb")
            or name == "llama_int4_reference/README.md"
        )
    ) or name in {"results/a100-matmul.json", "results/a100-energy.json"}


def build_bundle(root: Path, output: Path) -> Path:
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.is_relative_to(root) or output.exists():
        raise ValueError("Source archive must be a new file outside the repository")
    source = capture_source(root)
    files = {}
    for name, info in source["files"].items():
        path = root / name
        if not _allowed_source_file(name):
            raise ValueError(f"Unexpected source entry in distribution: {name}")
        if info is None or path.is_symlink() or not path.is_file():
            raise ValueError(f"Source distribution requires regular materialized files: {name}")
        files[name] = path.read_bytes()
    proof = {
        "schema_version": 1, "source": source,
        "archive_files_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }
    proof["bundle_sha256"] = canonical_hash(proof)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(f"{root.name}/{name}", data)
        archive.writestr(f"{root.name}/{MANIFEST}", json.dumps(proof, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(output)
    return output

def write_image_manifest(root: Path, *, commit: str | None = None) -> Path:
    """Record the exact image source when Docker context excludes Git history."""
    from .common import atomic_json, source_file_hash, source_fingerprint

    root = Path(root).resolve()
    if commit and not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Source commit must be a full lowercase Git SHA or omitted")
    if (root / MANIFEST).exists():
        source = capture_source(root)
        if commit and source["commit"] != commit:
            raise ValueError("Build commit differs from the included source distribution")
    else:
        files = {}
        for path in sorted(root.rglob("*")):
            if not path.is_file() and not path.is_symlink():
                continue
            name = path.relative_to(root).as_posix()
            if not _allowed_source_file(name) or path.is_symlink():
                raise ValueError(f"Unexpected image source entry: {name}")
            files[name] = {"sha256": source_file_hash(path, path.read_bytes()), "git_blob": None}
        source = {
            "commit": commit or None, "branch": None, "dirty": True,
            "staged_paths": [], "modified_paths": [], "untracked_paths": sorted(files),
            "files": files, "source_sha256": source_fingerprint(commit or None, files),
            "distribution": "docker_build",
        }
    proof = {
        "schema_version": 1, "source": source,
        "archive_files_sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in source["files"]
        },
    }
    proof["bundle_sha256"] = canonical_hash(proof)
    path = root / MANIFEST
    atomic_json(path, proof)
    return path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-manifest", type=Path, required=True)
    parser.add_argument("--commit")
    args = parser.parse_args()
    print(write_image_manifest(args.image_manifest, commit=args.commit or None))
