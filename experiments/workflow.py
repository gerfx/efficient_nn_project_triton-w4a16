"""Run validation, isolated stage processes, and resumable execution state."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .common import (
    SCHEMA_VERSION, atomic_json, canonical_hash, capture_environment, capture_source, load_config, source_fingerprint,
)

ROOT = Path(__file__).resolve().parents[1]
STAGE_NAMES = ("data", "matrices", "bf16", "int4", "energy")
RESULT_STATES = ("complete", "partial", "failed", "unavailable")


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_path(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError("Artifact paths must be relative")
    root = root.resolve()
    original = root / relative
    if any(part.is_symlink() for part in (original, *original.parents) if part.is_relative_to(root)):
        raise ValueError("Artifact paths cannot include symlinks")
    target = original.resolve()
    if not target.is_relative_to(root):
        raise ValueError("Artifact path leaves the run directory")
    return target


def read_run(directory: Path, *, check_current: bool = False) -> tuple[dict, dict, dict]:
    directory = Path(directory).resolve()
    config = load_config(directory / "config.json")
    manifest = read_json(directory / "manifest.json")
    environment = read_json(directory / "environment.json")
    identity = {
        "schema_version": SCHEMA_VERSION, "config_sha256": canonical_hash(config),
        "source_sha256": source_fingerprint(manifest["source"]["commit"], manifest["source"]["files"]),
        "environment_sha256": canonical_hash(environment),
    }
    if (
        any(manifest.get(key) != value for key, value in identity.items())
        or manifest["source"].get("source_sha256") != identity["source_sha256"]
        or manifest.get("run_fingerprint") != canonical_hash(identity)
    ):
        raise ValueError("Run manifest, configuration, source or environment metadata are inconsistent")
    if check_current:
        if capture_source(ROOT)["source_sha256"] != identity["source_sha256"]:
            raise ValueError("Source differs from the prepared run; prepare a new run")
        if canonical_hash(capture_environment()) != identity["environment_sha256"]:
            raise ValueError("Environment differs from the prepared run; prepare a new run")
    return config, manifest, environment


def planned_stages(config: dict) -> list[str]:
    return ["data", "matrices", *config["variants"], *(["energy"] if config["energy"]["enabled"] else [])]


def result_identity(manifest: dict) -> dict:
    return {key: manifest[key] for key in (
        "run_fingerprint", "config_sha256", "source_sha256", "environment_sha256",
    )}


def validate_result(directory: Path, stage: str, attempt: dict, manifest: dict) -> dict:
    artifact = safe_path(directory, attempt["artifact_dir"])
    result = read_json(artifact / "result.json")
    if (
        result.get("schema_version") != 1 or result.get("stage") != stage
        or result.get("attempt") != attempt["number"] or result.get("status") not in RESULT_STATES
        or any(result.get(key) != value for key, value in result_identity(manifest).items())
    ):
        raise ValueError(f"Stage result does not match the run: {stage}")
    files = result.get("files")
    if not isinstance(files, dict):
        raise ValueError("Stage file hashes are missing")
    for relative, expected in files.items():
        path = safe_path(artifact, relative)
        if path.is_symlink() or not path.is_file() or file_hash(path) != expected:
            raise ValueError(f"Stage artifact hash mismatch: {stage}/{relative}")
    artifacts = result.get("artifacts", {})
    if not isinstance(artifacts, dict):
        raise ValueError("Invalid artifact map")
    required = {
        "data": {"corpus"}, "matrices": {"matrices", "tuning"},
        "bf16": {"model", "ppl", "checkpoint"}, "int4": {"model", "ppl", "checkpoint", "backend_check", "conversion"},
        "energy": {"energy"},
    }
    if result["status"] == "complete" and not required[stage].issubset(artifacts):
        raise ValueError("Completed stage is missing required artifacts")
    for relative in artifacts.values():
        target = safe_path(artifact, relative)
        if target.is_file() and relative not in files:
            raise ValueError("Artifact has no recorded hash")
        if target.is_dir() and not any(name.startswith(relative.rstrip("/") + "/") for name in files):
            raise ValueError("Artifact directory has no recorded files")
        if not target.exists():
            raise ValueError("Artifact is missing")
    if stage == "int4" and result["status"] == "complete":
        conversion = read_json(safe_path(artifact, artifacts["conversion"]))
        check = read_json(safe_path(artifact, artifacts["backend_check"]))
        if (
            conversion.get("status") != "complete" or conversion.get("backend") != "triton"
            or conversion.get("converted_count", 0) <= 0
            or conversion.get("converted_count") != conversion.get("linear_count_before")
            or conversion.get("linear_count_after") != 0
            or conversion.get("excluded_linear_layers") != []
            or conversion.get("quantize_lm_head") is not True
            or check.get("status") != "complete"
            or check.get("run_fingerprint") != manifest["run_fingerprint"]
        ):
            raise ValueError("INT4 backend acceptance or layer coverage is incomplete")
        for name in ("model", "ppl"):
            report = read_json(safe_path(artifact, artifacts[name]))
            protocol = report["protocol"] if name == "model" else report["protocol"]["run"]
            if protocol.get("backend") != "triton" or protocol.get("int4_conversion_sha256") != canonical_hash(conversion):
                raise ValueError("INT4 measurement does not match the accepted conversion")
    return result


def read_status(directory: Path, config: dict, manifest: dict) -> dict:
    path = directory / "status.json"
    if not path.exists():
        return {
            "schema_version": 1, "run_fingerprint": manifest["run_fingerprint"], "status": "partial",
            "stages": {stage: {"status": "pending", "attempts": []} for stage in planned_stages(config)},
        }
    state = read_json(path)
    if (
        state.get("schema_version") != 1 or state.get("run_fingerprint") != manifest["run_fingerprint"]
        or set(state.get("stages", {})) != set(planned_stages(config))
    ):
        raise ValueError("Execution status does not match the prepared protocol")
    expected_status = (
        "complete" if all(item["status"] == "complete" for item in state["stages"].values())
        else ("failed" if any(item["status"] == "failed" for item in state["stages"].values()) else "partial")
    )
    if state.get("status") != expected_status:
        raise ValueError("Overall execution status is inconsistent with its stages")
    return state


@contextmanager
def execution_lock(directory: Path):
    stream = (directory / "execution.lock").open("a+b")
    if stream.tell() == 0:
        stream.write(b"0")
        stream.flush()
    stream.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        stream.close()
        raise RuntimeError("Another execution is using this run directory") from error
    try:
        yield
    finally:
        stream.seek(0)
        if os.name == "nt":
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()


def _run_child(command: list[str], log_path: Path) -> int:
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1, creationflags=flags,
        )
        try:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            return process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
        finally:
            process.stdout.close()


def execute_run(
    directory: Path, *, stages: list[str] | None = None, resume: bool = False,
    local_files_only: bool = False, max_new_ppl_windows: int | None = None,
) -> tuple[dict, int]:
    directory = Path(directory).resolve()
    config, manifest, _ = read_run(directory, check_current=True)
    if max_new_ppl_windows is not None and (
        type(max_new_ppl_windows) is not int or max_new_ppl_windows < 1
    ):
        raise ValueError("max_new_ppl_windows must be a positive integer")
    selected = planned_stages(config) if stages is None else list(stages)
    if not selected or len(selected) != len(set(selected)) or any(stage not in planned_stages(config) for stage in selected):
        raise ValueError("Select unique stages configured for this run")
    if any(stage in selected for stage in ("bf16", "int4")) and "data" not in selected:
        selected.insert(0, "data")
    if "energy" in selected and "matrices" not in selected:
        selected.insert(0, "matrices")
    selected = [stage for stage in STAGE_NAMES if stage in selected]
    with execution_lock(directory):
        if (directory / "status.json").exists() and not resume:
            raise FileExistsError("Execution state exists; use --resume to continue this run")
        state = read_status(directory, config, manifest)
        (directory / "logs").mkdir(exist_ok=True)
        for stage in selected:
            entry = state["stages"][stage]
            previous = entry["attempts"][-1] if entry["attempts"] else None
            if previous and (safe_path(directory, previous["artifact_dir"]) / "result.json").exists():
                result = validate_result(directory, stage, previous, manifest)
                if result["status"] == "complete":
                    entry["status"] = "complete"
                    continue
            dependency = "data" if stage in ("bf16", "int4") else ("matrices" if stage == "energy" else None)
            if dependency and state["stages"][dependency]["status"] != "complete":
                entry.update(status="failed", error=f"Stage {dependency} must complete before {stage}")
                state["status"] = "failed"
                atomic_json(directory / "status.json", state)
                continue
            number = len(entry["attempts"]) + 1
            attempt = {
                "number": number, "artifact_dir": f"artifacts/{stage}/attempt-{number:04d}",
                "log": f"logs/{stage}-{number:04d}.log", "status": "running",
                "options": {"local_files_only": local_files_only, "max_new_ppl_windows": max_new_ppl_windows},
            }
            entry["attempts"].append(attempt)
            entry.pop("error", None)
            entry["status"] = "running"
            state["status"] = "failed" if any(item["status"] == "failed" for item in state["stages"].values()) else "partial"
            state["updated_utc"] = datetime.now(timezone.utc).isoformat()
            atomic_json(directory / "status.json", state)
            command = [
                sys.executable, "-B", "-u", "-X", "utf8", "-m", "experiments.worker",
                "--run-dir", str(directory), "--stage", stage, "--attempt", str(number),
            ]
            if previous:
                command += ["--previous", previous["artifact_dir"]]
            if local_files_only:
                command.append("--local-files-only")
            if max_new_ppl_windows is not None:
                command += ["--max-new-ppl-windows", str(max_new_ppl_windows)]
            print(f"Starting {stage}, attempt {number}", flush=True)
            started = time.perf_counter()
            try:
                code = _run_child(command, safe_path(directory, attempt["log"]))
                attempt["return_code"] = code
                artifact = safe_path(directory, attempt["artifact_dir"])
                if (artifact / "result.json").exists():
                    result = validate_result(directory, stage, attempt, manifest)
                    expected_code = {"complete": 0, "partial": 2, "unavailable": 2, "failed": 1}[result["status"]]
                    if code != expected_code:
                        raise ValueError(f"Worker return code and result disagree: {stage}")
                    attempt["status"] = result["status"]
                else:
                    attempt.update(status="failed", error="Worker ended without a result; inspect its log")
            except KeyboardInterrupt:
                attempt.update(status="partial", error="Execution interrupted")
                raise
            except Exception as error:
                attempt.update(status="failed", error=str(error))
            finally:
                attempt["elapsed_seconds"] = time.perf_counter() - started
                entry["status"] = attempt["status"]
                state["status"] = (
                    "complete" if all(item["status"] == "complete" for item in state["stages"].values())
                    else ("failed" if any(item["status"] == "failed" for item in state["stages"].values()) else "partial")
                )
                state["updated_utc"] = datetime.now(timezone.utc).isoformat()
                atomic_json(directory / "status.json", state)
            print(f"{stage}: {entry['status']}", flush=True)
        codes = [state["stages"][stage]["status"] for stage in selected]
        exit_code = 1 if "failed" in codes else (0 if all(value == "complete" for value in codes) else 2)
        return state, exit_code
