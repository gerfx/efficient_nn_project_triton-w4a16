"""Run preflight, experiments and result archiving as one recoverable invocation."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .common import atomic_json, canonical_hash, load_config, prepare_run
from .preflight import check_environment
from .summarize import archive_diagnostics, archive_run
from .workflow import ROOT, execute_run, planned_stages, read_run, read_status, validate_result


def launch_run(
    config_path: Path, output_root: Path, run_id: str, *, stages: list[str] | None = None,
    resume: bool = False, local_files_only: bool = False,
    max_new_ppl_windows: int | None = None, plots: bool = True,
    smoke_run: Path | None = None,
) -> dict:
    config = load_config(config_path)
    selected = planned_stages(config) if stages is None else list(stages)
    if not selected or len(selected) != len(set(selected)) or any(stage not in planned_stages(config) for stage in selected):
        raise ValueError("Select unique configured stages")
    if "energy" in selected and "matrices" not in selected:
        selected.insert(0, "matrices")
    if any(stage in selected for stage in ("bf16", "int4")) and "data" not in selected:
        selected.insert(0, "data")
    if not resume:
        directory = prepare_run(config_path, output_root, run_id, ROOT)
    else:
        import re
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", run_id):
            raise ValueError("Invalid run ID")
        directory = Path(output_root).resolve() / run_id
        saved, _, _ = read_run(directory)
        if canonical_hash(saved) != canonical_hash(config):
            raise ValueError("Resume configuration differs from the prepared run")
    logs = directory / "logs"
    logs.mkdir(exist_ok=True)
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    record_path = logs / f"launch-{tag}.json"
    record = {
        "schema_version": 1, "run_id": run_id, "stages": selected,
        "resume": resume, "status": "preflight", "exit_code": 1, "archive": None,
        "options": {
            "local_files_only": local_files_only, "max_new_ppl_windows": max_new_ppl_windows,
            "plots": plots, "smoke_run": str(smoke_run) if smoke_run is not None else None,
        },
        "preflight_report": f"logs/preflight-{tag}.json",
    }
    atomic_json(record_path, record)
    try:
        report = check_environment(config, stages=selected, gpu=any(stage != "data" for stage in selected), plots=plots)
        atomic_json(directory / record["preflight_report"], report)
        if config["profile"] == "full" and any(stage != "data" for stage in selected):
            try:
                if smoke_run is None:
                    raise ValueError("Full GPU launch requires --smoke-run with a completed smoke run")
                smoke_config, smoke_manifest, _ = read_run(smoke_run, check_current=True)
                if smoke_config["profile"] != "smoke" or any(
                    smoke_config[key] != config[key] for key in ("seed", "device", "variants", "model", "dataset", "energy")
                ):
                    raise ValueError("Smoke protocol differs from the full model/data/energy protocol")
                smoke_state = read_status(smoke_run, smoke_config, smoke_manifest)
                if smoke_state["status"] != "complete":
                    raise ValueError("Every configured smoke stage must complete before full launch")
                for stage, entry in smoke_state["stages"].items():
                    result = validate_result(smoke_run, stage, entry["attempts"][-1], smoke_manifest)
                    if result["status"] != "complete":
                        raise ValueError(f"Smoke stage is incomplete: {stage}")
                report["checks"].append({"name": "smoke_prerequisite", "status": "passed"})
            except Exception as error:
                report["checks"].append({"name": "smoke_prerequisite", "status": "failed",
                                         "error": {"type": type(error).__name__, "message": str(error)}})
                report["status"] = "failed"
            atomic_json(directory / record["preflight_report"], report)
        if report["status"] != "passed":
            record["status"] = "preflight_failed"
            record["error"] = "Preflight checks failed; inspect the saved report"
        else:
            state, code = execute_run(
                directory, stages=selected, resume=resume, local_files_only=local_files_only,
                max_new_ppl_windows=max_new_ppl_windows,
            )
            record.update(status=state["status"], exit_code=code)
    except KeyboardInterrupt:
        record.update(status="interrupted", exit_code=130)
    except Exception as error:
        record.update(status="failed", exit_code=1, error={"type": type(error).__name__, "message": str(error)})
    finally:
        output = Path(output_root).resolve() / f"{run_id}-{tag}.zip"
        record.update(archive=str(output), archive_kind="validated_results")
        atomic_json(record_path, record)
        try:
            archive_run(directory, output, plots=plots)
        except Exception as error:
            record["export_error"] = {"type": type(error).__name__, "message": str(error)}
            record["exit_code"] = 1 if record["exit_code"] == 0 else record["exit_code"]
            output = output.with_stem(output.stem + "-diagnostic")
            record.update(archive=str(output), archive_kind="diagnostic_only")
            atomic_json(record_path, record)
            try:
                archive_diagnostics(directory, output, reason=str(error))
            except Exception as diagnostic_error:
                record["archive"] = None
                record["archive_error"] = {"type": type(diagnostic_error).__name__, "message": str(diagnostic_error)}
        atomic_json(record_path, record)
    return record
