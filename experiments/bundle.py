"""Create a source distribution with reproducible provenance and no Git history."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

from .common import canonical_hash, capture_source

MANIFEST = "SOURCE.json"
ROOT_FILES = {".gitignore", "README.md", "RUNNING.md", "requirements-experiments.txt", "requirements-a100.txt"}
SOURCE_DIRS = {"w4a16", "benchmarks", "experiments", "configs", "notebooks", "tests", "llama_int4_reference"}


def build_bundle(root: Path, output: Path) -> Path:
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.is_relative_to(root) or output.exists():
        raise ValueError("Source archive must be a new file outside the repository")
    source = capture_source(root)
    files = {}
    for name, info in source["files"].items():
        path = root / name
        parts = Path(name).parts
        allowed = name in ROOT_FILES or (
            len(parts) > 1 and parts[0] in SOURCE_DIRS and (
                path.suffix == ".py"
                or (parts[0] == "configs" and path.suffix == ".json")
                or (parts[0] == "notebooks" and path.suffix == ".ipynb")
                or name == "llama_int4_reference/README.md"
            )
        ) or name in {"results/a100-matmul.json", "results/a100-energy.json"}
        if not allowed:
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
