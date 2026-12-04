"""Configuration, source provenance, and experiment manifests."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1
PACKAGE_NAMES = (
    "torch", "triton", "transformers", "datasets",
    "accelerate", "safetensors", "numpy", "huggingface_hub", "tokenizers", "matplotlib",
)


def canonical_hash(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _keys(value: object, expected: str, label: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    required = set(expected.split())
    missing, extra = required - value.keys(), value.keys() - required
    if missing or extra:
        raise ValueError(f"{label}: missing keys {sorted(missing)}, unknown keys {sorted(extra)}")
    return value


def _integer(value: object, label: str, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")


def _one_of(value: object, allowed: tuple, label: str) -> None:
    if value not in allowed:
        raise ValueError(f"{label} must be one of {allowed}")


def validate_config(config: dict) -> None:
    _keys(
        config,
        "schema_version profile seed device batch_size variants model dataset matmul model_speed ppl energy",
        "config",
    )
    if type(config["schema_version"]) is not int or config["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION}")
    _one_of(config["profile"], ("smoke", "full"), "profile")
    _integer(config["seed"], "seed", 0)
    if not isinstance(config["device"], str) or not re.fullmatch(r"cuda:\d+", config["device"]):
        raise ValueError("device must name a CUDA device, e.g. cuda:0")
    if type(config["batch_size"]) is not int or config["batch_size"] != 1:
        raise ValueError("batch_size must be 1")
    variants = config["variants"]
    if (
        not isinstance(variants, list) or not variants
        or any(v not in ("bf16", "int4") for v in variants)
        or len(variants) != len(set(variants))
    ):
        raise ValueError("variants must contain unique entries from bf16, int4")

    model = _keys(config["model"], "id revision dtype attention_backend use_cache", "model")
    dataset = _keys(
        config["dataset"],
        "id revision config split join_separator add_special_tokens prepend_bos",
        "dataset",
    )
    for label, item in (("model", model), ("dataset", dataset)):
        if not isinstance(item["id"], str) or not item["id"].strip():
            raise ValueError(f"{label}.id must be a nonempty string")
        if not isinstance(item["revision"], str) or not re.fullmatch(r"[0-9a-f]{40}", item["revision"]):
            raise ValueError(f"{label}.revision must be a pinned 40-character commit SHA")
    _one_of(model["dtype"], ("bfloat16",), "model.dtype")
    _one_of(model["attention_backend"], ("sdpa", "eager"), "model.attention_backend")
    if model["use_cache"] is not False:
        raise ValueError("model.use_cache must be false")
    _one_of(dataset["config"], ("wikitext-2-raw-v1",), "dataset.config")
    _one_of(dataset["split"], ("test",), "dataset.split")
    if dataset["join_separator"] != "\n\n":
        raise ValueError("dataset.join_separator must be two newlines")
    if dataset["add_special_tokens"] is not False or dataset["prepend_bos"] is not True:
        raise ValueError("dataset must disable automatic special tokens and prepend BOS if available")

    matmul = _keys(config["matmul"], "smoke rep_ms", "matmul")
    if type(matmul["smoke"]) is not bool:
        raise ValueError("matmul.smoke must be a boolean")
    if matmul["smoke"] != (config["profile"] == "smoke"):
        raise ValueError("matmul.smoke must match the selected profile")
    _integer(matmul["rep_ms"], "matmul.rep_ms")

    speed = _keys(
        config["model_speed"], "sequence_lengths windows_per_length warmup repeats", "model_speed"
    )
    lengths = speed["sequence_lengths"]
    if not isinstance(lengths, list) or not lengths:
        raise ValueError("model_speed.sequence_lengths must be a nonempty list")
    for length in lengths:
        _integer(length, "model_speed.sequence_lengths[]", 2)
    if lengths != sorted(set(lengths)):
        raise ValueError("model_speed.sequence_lengths must be increasing and unique")
    for field in ("windows_per_length", "repeats"):
        _integer(speed[field], f"model_speed.{field}")
    _integer(speed["warmup"], "model_speed.warmup", 1)

    ppl = _keys(config["ppl"], "context stride max_tokens loss_chunk_size", "ppl")
    _integer(ppl["context"], "ppl.context", 2)
    _integer(ppl["stride"], "ppl.stride")
    if ppl["stride"] >= ppl["context"]:
        raise ValueError("ppl.stride must be smaller than ppl.context")
    _integer(ppl["loss_chunk_size"], "ppl.loss_chunk_size")
    if ppl["max_tokens"] is not None:
        _integer(ppl["max_tokens"], "ppl.max_tokens", 2)
    if config["profile"] == "full" and ppl["max_tokens"] is not None:
        raise ValueError("full profile must evaluate the complete test split")
    if config["profile"] == "smoke" and ppl["max_tokens"] is None:
        raise ValueError("smoke profile must limit PPL tokens")

    energy = _keys(config["energy"], "enabled seconds repeats", "energy")
    if type(energy["enabled"]) is not bool:
        raise ValueError("energy.enabled must be a boolean")
    if (
        type(energy["seconds"]) not in (int, float)
        or not math.isfinite(energy["seconds"]) or energy["seconds"] <= 0
    ):
        raise ValueError("energy.seconds must be finite and positive")
    _integer(energy["repeats"], "energy.repeats")


def _unique_keys(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    validate_config(config)
    return config


def _git(root: Path, *args: str, data: bytes | None = None) -> bytes:
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(root), *args],
        input=data, capture_output=True, timeout=30, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace").strip())
    return result.stdout


def source_file_hash(path: Path, content: bytes) -> str:
    if path.suffix == ".ipynb":
        notebook = json.loads(content.decode("utf-8"))
        cells = [
            {"cell_type": cell["cell_type"], "source": (
                 "<launch parameters recorded separately>"
                 if "parameters" in cell.get("metadata", {}).get("tags", [])
                 else "".join(cell.get("source", []))
             ),
             "tags": cell.get("metadata", {}).get("tags", [])}
            for cell in notebook["cells"]
        ]
        return canonical_hash({"nbformat": notebook["nbformat"], "cells": cells})
    return hashlib.sha256(content).hexdigest()


def source_fingerprint(commit: str | None, files: dict) -> str:
    normalized = {
        name: (
            {key: value for key, value in info.items() if key != "git_blob"}
            if name.endswith(".ipynb") and info is not None else info
        )
        for name, info in files.items()
    }
    return canonical_hash({"commit": commit, "files": normalized})



def _bundle_generated(name: str) -> bool:
    path = Path(name)
    return (
        any(part in {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".venv", "venv"} for part in path.parts)
        or path.suffix in {".pyc", ".pyo", ".pyd"}
        or (path.parts[0] == "results" and (len(path.parts) > 2 or name.endswith((".zip", ".zip.tmp"))))
    )


def _capture_bundle(root: Path) -> dict:
    proof = json.loads((root / "SOURCE.json").read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
    digest = proof.pop("bundle_sha256")
    if proof.get("schema_version") != 1 or digest != canonical_hash(proof):
        raise ValueError("Source distribution manifest is inconsistent")
    saved = proof["source"]
    if (
        saved["source_sha256"] != source_fingerprint(saved["commit"], saved["files"])
        or set(saved["files"]) != set(proof["archive_files_sha256"])
    ):
        raise ValueError("Source distribution provenance is inconsistent")
    names = set(saved["files"])
    for name in names:
        path = root / name
        if (
            Path(name).is_absolute() or "\\" in name or not path.resolve().is_relative_to(root)
            or any(part.is_symlink() for part in (path, *path.parents) if part.is_relative_to(root))
        ):
            raise ValueError("Invalid source distribution path")
    names.update(
        path.relative_to(root).as_posix() for path in root.rglob("*")
        if (path.is_file() or path.is_symlink())
        and path.relative_to(root).as_posix() != "SOURCE.json"
        and not _bundle_generated(path.relative_to(root).as_posix())
    )
    files, changed, added = {}, [], []
    for name in sorted(names):
        path = root / name
        if not path.exists():
            files[name] = None
        else:
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Invalid source distribution entry: {name}")
            digest = source_file_hash(path, path.read_bytes())
            previous = saved["files"].get(name)
            files[name] = {
                "sha256": digest,
                "git_blob": previous["git_blob"] if previous and previous["sha256"] == digest else None,
            }
        if files[name] != saved["files"].get(name):
            changed.append(name)
        if name not in saved["files"]:
            added.append(name)
    return {
        **saved, "files": files, "distribution": "source_bundle",
        "dirty": bool(saved["dirty"] or changed),
        "modified_paths": sorted(set(saved["modified_paths"]) | set(changed)),
        "untracked_paths": sorted(set(saved["untracked_paths"]) | set(added)),
        "source_sha256": source_fingerprint(saved["commit"], files),
    }


def capture_source(root: Path) -> dict:
    """Hash tracked and nonignored untracked files without writing to Git."""
    root = Path(root).resolve()
    if not (root / ".git").exists() and (root / "SOURCE.json").is_file():
        return _capture_bundle(root)
    head = _git(root, "rev-parse", "HEAD").decode().strip()
    branch = _git(root, "branch", "--show-current").decode().strip() or None
    committed = {}
    for record in _git(root, "ls-tree", "-r", "-z", "HEAD").split(b"\0"):
        if record:
            info, name = record.split(b"\t", 1)
            mode, _, oid = info.decode().split()
            committed[name.decode("utf-8")] = (mode, oid)
    indexed = {}
    for record in _git(root, "ls-files", "--stage", "-z").split(b"\0"):
        if record:
            info, name = record.split(b"\t", 1)
            mode, oid, stage = info.decode().split()
            if stage != "0":
                raise ValueError("Cannot prepare an experiment with unresolved merge conflicts")
            indexed[name.decode("utf-8")] = (mode, oid)
    untracked = [
        name.decode("utf-8")
        for name in _git(root, "ls-files", "--others", "--exclude-standard", "-z").split(b"\0")
        if name
    ]
    staged = sorted(
        name for name in committed.keys() | indexed.keys()
        if committed.get(name) != indexed.get(name)
    )
    files, unstaged = {}, []
    for name in sorted(indexed.keys() | set(untracked)):
        path = root / name
        if not path.exists() and not path.is_symlink():
            files[name] = None
            if name in indexed:
                unstaged.append(name)
            continue
        if path.is_symlink():
            content = str(path.readlink()).encode("utf-8")
            blob = _git(root, "hash-object", "--stdin", data=content).decode().strip()
        elif path.is_file():
            content = path.read_bytes()
            blob = _git(root, "hash-object", "--path", name, "--stdin", data=content).decode().strip()
        else:
            raise ValueError(f"Unsupported source entry: {name}")
        files[name] = {"sha256": source_file_hash(path, content), "git_blob": blob}
        if name in indexed and blob != indexed[name][1]:
            unstaged.append(name)
    return {
        "commit": head, "branch": branch,
        "dirty": bool(staged or unstaged or untracked),
        "staged_paths": staged, "modified_paths": unstaged, "untracked_paths": sorted(untracked),
        "source_sha256": source_fingerprint(head, files),
        "files": files,
    }


def capture_environment() -> dict:
    packages = {}
    for name in PACKAGE_NAMES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    gpu_info = {"available": False, "devices": []}
    try:
        process = subprocess.run(
            [
                "nvidia-smi", "--query-gpu=index,name,uuid,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if process.returncode == 0:
            devices = []
            for row in csv.reader(io.StringIO(process.stdout), skipinitialspace=True):
                if len(row) != 5:
                    raise ValueError("Unexpected nvidia-smi output")
                index, name, uuid, memory, driver = (cell.strip() for cell in row)
                devices.append({
                    "index": int(index), "name": name, "uuid": uuid,
                    "total_memory_mib": int(memory), "driver": driver,
                })
            gpu_info = {"available": bool(devices), "devices": devices}
        else:
            gpu_info["error"] = "nvidia-smi failed"
    except (OSError, subprocess.TimeoutExpired, ValueError) as error:
        gpu_info["error"] = type(error).__name__
    tuning_path = os.environ.get("W4A16_TUNING_FILE")
    tuning = None
    if tuning_path:
        path = Path(tuning_path).resolve(strict=True)
        tuning = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return {
        "w4a16_tuning": tuning,
        "python": platform.python_version(), "platform": platform.platform(),
        "python_implementation": sys.implementation.name,
        "packages": packages, "nvidia_smi": gpu_info,
        "installed_packages": {item.metadata["Name"]: item.version for item in importlib.metadata.distributions() if item.metadata["Name"]},
        "cuda_environment": {key: os.environ.get(key) for key in (
            "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUBLAS_WORKSPACE_CONFIG", "PYTORCH_CUDA_ALLOC_CONF",
            "CUDA_LAUNCH_BLOCKING", "NVIDIA_TF32_OVERRIDE",
        )},
    }


def prepare_run(config_path: Path, output_root: Path, run_id: str, source_root: Path) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", run_id):
        raise ValueError("run_id must start with a letter or digit and use at most 80 safe characters")
    config = load_config(config_path)
    output = output_root.resolve() / run_id
    if output.exists():
        raise FileExistsError(f"Run directory already exists: {output}")
    source_root = source_root.resolve()
    if output.is_relative_to(source_root) and (source_root / "SOURCE.json").is_file() and not (source_root / ".git").exists():
        relative = output.relative_to(source_root)
        if len(relative.parts) < 2 or relative.parts[0] != "results":
            raise ValueError("Run directories in source distributions must be under results/")
    elif output.is_relative_to(source_root):
        try:
            _git(source_root, "check-ignore", "--", (output / "manifest.json").relative_to(source_root).as_posix())
        except RuntimeError as error:
            raise ValueError("Run directories inside the repository must be ignored by Git") from error
    source = capture_source(source_root)
    environment = capture_environment()
    identity = {
        "schema_version": SCHEMA_VERSION,
        "config_sha256": canonical_hash(config),
        "source_sha256": source["source_sha256"],
        "environment_sha256": canonical_hash(environment),
    }
    manifest = {
        **identity, "run_id": run_id, "run_fingerprint": canonical_hash(identity),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "state": "prepared", "experiments_executed": False, "source": source,
    }
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "config.json", config)
    atomic_json(output / "environment.json", environment)
    atomic_json(output / "manifest.json", manifest)
    return output
