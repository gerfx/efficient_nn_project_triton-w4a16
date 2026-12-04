"""One experiment stage per process, with immutable attempt directories."""

from __future__ import annotations

import argparse
import gc
import os
import random
import shutil
import traceback
from datetime import datetime, timezone
from pathlib import Path

from .common import atomic_json, canonical_hash
from .workflow import (
    STAGE_NAMES, file_hash, read_json, read_run, read_status, result_identity,
    safe_path, validate_result,
)


def _save_result(directory: Path, result: dict) -> None:
    result["files"] = {
        path.relative_to(directory).as_posix(): file_hash(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name != "result.json" and path.suffix != ".tmp"
    }
    result["updated_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_json(directory / "result.json", result)


def _data_artifact(run_dir: Path, config: dict, manifest: dict) -> Path:
    state = read_status(run_dir, config, manifest)["stages"]["data"]
    if state["status"] != "complete" or not state["attempts"]:
        raise ValueError("A completed data stage is required")
    attempt = state["attempts"][-1]
    result = validate_result(run_dir, "data", attempt, manifest)
    if result["status"] != "complete":
        raise ValueError("Data result is incomplete")
    return safe_path(safe_path(run_dir, attempt["artifact_dir"]), result["artifacts"]["corpus"])


def _model_stage(
    run_dir: Path, artifact: Path, config: dict, manifest: dict, result: dict,
    previous: Path | None, local_files_only: bool, max_new_ppl_windows: int | None,
) -> None:
    import torch

    from .data import load_corpus
    from .model import _validate_wikitext, a100_environment, benchmark_model, inference_math, load_bf16_baseline
    from .ppl import evaluate_ppl
    from .summarize import validate_speed_report

    corpus = load_corpus(_data_artifact(run_dir, config, manifest))
    _validate_wikitext(corpus, config)
    conversion = None
    if result["stage"] == "int4":
        from .int4 import check_backend, convert_model

        result["artifacts"]["backend_check"] = "backend_check.json"
        check_backend(
            config, run_fingerprint=manifest["run_fingerprint"],
            output_path=artifact / "backend_check.json",
        )
    model = load_bf16_baseline(config, local_files_only=local_files_only)
    if result["stage"] == "int4":
        conversion = convert_model(model, config)
        atomic_json(artifact / "conversion.json", conversion)
        result["artifacts"]["conversion"] = "conversion.json"
    result["backend"] = "triton" if conversion is not None else "torch"
    protocol = {
        "run_fingerprint": manifest["run_fingerprint"],
        "variant": result["stage"], "backend": result["backend"],
    }
    if conversion is not None:
        protocol["int4_conversion_sha256"] = canonical_hash(conversion)
    gc.collect()
    torch.cuda.empty_cache()
    _save_result(artifact, result)
    speed_path = artifact / "model.json"
    previous_speed = previous / "model.json" if previous else None
    if previous_speed and previous_speed.exists() and read_json(previous_speed).get("status") == "complete":
        validate_speed_report(read_json(previous_speed), config, manifest, corpus.metadata, result["stage"])
        if read_json(previous_speed)["protocol"] != protocol:
            raise ValueError("Current backend conversion differs from the saved model speed measurement")
        current_gpu = a100_environment(config["device"])
        saved_gpu = read_json(previous_speed)["environment"]
        if any(saved_gpu.get(key) != current_gpu.get(key) for key in ("gpu", "cuda_uuid", "device", "torch", "cuda_build")):
            raise ValueError("Current GPU differs from the saved model speed measurement")
        shutil.copy2(previous_speed, speed_path)
    else:
        benchmark_model(model, corpus, config, protocol=protocol, output_path=speed_path)
    result["artifacts"]["model"] = "model.json"
    _save_result(artifact, result)
    previous_checkpoint = previous / "ppl_checkpoint.json" if previous else None
    if previous_checkpoint and previous_checkpoint.exists():
        shutil.copy2(previous_checkpoint, artifact / "ppl_checkpoint.json")
    with inference_math(), torch.autocast(device_type="cuda", enabled=False):
        ppl = evaluate_ppl(
            model, corpus, **config["ppl"], protocol=protocol,
            checkpoint_path=artifact / "ppl_checkpoint.json",
            max_new_windows=max_new_ppl_windows,
        )
    atomic_json(artifact / "ppl_result.json", ppl)
    result["artifacts"].update(ppl="ppl_result.json", checkpoint="ppl_checkpoint.json")
    result["status"] = "complete" if ppl["completed_selected_corpus"] else "partial"


def run_stage(
    run_dir: Path, stage: str, attempt: int, *, previous: str | None = None,
    local_files_only: bool = False, max_new_ppl_windows: int | None = None,
) -> int:
    run_dir = Path(run_dir).resolve()
    config, manifest, _ = read_run(run_dir, check_current=True)
    state = read_status(run_dir, config, manifest)
    if stage not in state["stages"] or attempt < 1:
        raise ValueError("Stage is not configured for this run")
    entry = state["stages"][stage]
    if not entry["attempts"] or entry["attempts"][-1]["number"] != attempt:
        raise ValueError("Worker attempt was not registered by the runner")
    current = entry["attempts"][-1]
    artifact = safe_path(run_dir, current["artifact_dir"])
    artifact.mkdir(parents=True, exist_ok=False)
    previous_path = None
    if previous:
        if len(entry["attempts"]) < 2 or previous != entry["attempts"][-2]["artifact_dir"]:
            raise ValueError("Previous attempt does not match the execution history")
        previous_path = safe_path(run_dir, previous)
        if (previous_path / "result.json").exists():
            validate_result(run_dir, stage, entry["attempts"][-2], manifest)
    result = {
        "schema_version": 1, **result_identity(manifest), "stage": stage, "attempt": attempt,
        "status": "partial", "backend": None, "artifacts": {}, "files": {},
        "process_id": os.getpid(), "parent_process_id": os.getppid(),
    }
    _save_result(artifact, result)
    try:
        if stage == "energy":
            from .energy import benchmark_energy

            entry = read_status(run_dir, config, manifest)["stages"]["matrices"]
            if entry["status"] != "complete" or not entry["attempts"]:
                raise ValueError("A completed matrix stage is required for energy")
            attempt_record = entry["attempts"][-1]
            matrix_result = validate_result(run_dir, "matrices", attempt_record, manifest)
            if matrix_result["status"] != "complete":
                raise ValueError("Matrix result is incomplete")
            matrix_directory = safe_path(run_dir, attempt_record["artifact_dir"])
            benchmark_energy(
                config, run_fingerprint=manifest["run_fingerprint"],
                matrix_report_path=safe_path(matrix_directory, matrix_result["artifacts"]["matrices"]),
                tuning_path=safe_path(matrix_directory, matrix_result["artifacts"]["tuning"]),
                output_path=artifact / "energy.json",
            )
            result["artifacts"]["energy"] = "energy.json"
            result.update(status="complete", backend="benchmarks.energy_nvml_cuda_graph")
        else:
            import numpy as np
            import torch

            random.seed(config["seed"])
            np.random.seed(config["seed"] % 2**32)
            torch.manual_seed(config["seed"])
            if stage == "data":
                from .data import load_wikitext, save_corpus

                corpus = load_wikitext(config, local_files_only=local_files_only)
                save_corpus(corpus, artifact / "corpus")
                result["artifacts"]["corpus"] = "corpus"
                result["status"] = "complete"
            elif stage == "matrices":
                from .matrices import benchmark_matrices

                benchmark_matrices(
                    config, run_fingerprint=manifest["run_fingerprint"],
                    output_directory=artifact / "matrices", local_files_only=local_files_only,
                )
                result["artifacts"].update(
                    matrices="matrices/matrix_run.json", tuning="matrices/matmul.json",
                )
                result["backend"] = "w4a16._triton.launch_matmul"
                result["status"] = "complete"
            else:
                _model_stage(
                    run_dir, artifact, config, manifest, result, previous_path,
                    local_files_only, max_new_ppl_windows,
                )
    except Exception as error:
        result.update(status="failed", error={"type": type(error).__name__, "message": str(error)})
        traceback.print_exc()
    candidates = {
        "energy": {"energy": "energy.json"},
        "matrices": {"matrices": "matrices/matrix_run.json"},
        "bf16": {"model": "model.json", "ppl": "ppl_result.json"},
        "int4": {
            "model": "model.json", "ppl": "ppl_result.json",
            "backend_check": "backend_check.json", "conversion": "conversion.json",
        },
    }.get(stage, {})
    for name, relative in candidates.items():
        if (artifact / relative).is_file():
            result["artifacts"][name] = relative
        else:
            result["artifacts"].pop(name, None)
    _save_result(artifact, result)
    print(f"{stage}: {result['status']}", flush=True)
    return {"complete": 0, "partial": 2, "unavailable": 2, "failed": 1}[result["status"]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=STAGE_NAMES, required=True)
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--previous")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--max-new-ppl-windows", type=int)
    args = parser.parse_args()
    return run_stage(
        args.run_dir, args.stage, args.attempt, previous=args.previous,
        local_files_only=args.local_files_only, max_new_ppl_windows=args.max_new_ppl_windows,
    )


if __name__ == "__main__":
    raise SystemExit(main())
