"""Validate saved experiments, export tables and plots, and archive a run."""

from __future__ import annotations

import csv
import math
import statistics
import zipfile
from pathlib import Path

from .common import atomic_json, canonical_hash
from .workflow import execution_lock, file_hash, read_json, read_run, read_status, safe_path, validate_result


def _positive(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _samples(stats: dict) -> float:
    values = stats.get("samples_ms")
    if not isinstance(values, list) or not values or not all(_positive(value) for value in values):
        raise ValueError("Missing or invalid latency samples")
    median = statistics.median(values)
    if not _positive(stats.get("median_ms")) or not math.isclose(stats["median_ms"], median, rel_tol=1e-12):
        raise ValueError("Latency median does not match the saved samples")
    return median


def _gpu_key(environment: dict) -> tuple:
    if (
        "A100" not in environment.get("gpu", "")
        or environment.get("compute_capability", [0])[0] < 8
    ):
        raise ValueError("Saved performance result is not an A100 measurement")
    return (
        environment["gpu"], environment.get("cuda_uuid"),
        environment.get("device"), environment.get("torch"),
        environment.get("cuda_build", environment.get("cuda")),
    )


def validate_speed_report(
    report: dict, config: dict, manifest: dict, corpus: dict, variant: str,
) -> None:
    if (
        report.get("status") != "complete"
        or report.get("config_sha256") != manifest["config_sha256"]
        or report.get("profile") != config["profile"]
        or report.get("protocol", {}).get("run_fingerprint") != manifest["run_fingerprint"]
        or report.get("protocol", {}).get("variant") != variant
        or canonical_hash(report.get("corpus")) != canonical_hash(corpus)
    ):
        raise ValueError("Model speed report does not match this run")
    _gpu_key(report["environment"])
    runtime_torch = report["environment"].get("torch", "")
    if runtime_torch.endswith("+cpu") or report["environment"].get("cuda_build") is None:
        raise ValueError("GPU speed report has no CUDA runtime")
    if (
        report["environment"]["device"] != config["device"]
        or report["protocol"].get("backend") in (None, "", "reference", "pytorch_reference")
        or (variant == "bf16" and report["protocol"].get("backend") != "torch")
        or (variant == "int4" and report["protocol"].get("backend") != "triton")
        or not _positive(report["storage"]["unique_storage_bytes"])
    ):
        raise ValueError("Model backend, storage or device does not match the protocol")
    workload = report["workload"]
    expected = {
        **config["model_speed"], "batch_size": 1, "use_cache": False,
        "attention_backend": config["model"]["attention_backend"],
        "name": "forward_full_logits_without_loss", "dtype": "torch.bfloat16", "autocast": False,
        "allow_tf32": False, "allow_bf16_reduced_precision_reduction": False,
    }
    if any(workload.get(key) != value for key, value in expected.items()):
        raise ValueError("Model speed workload differs from the protocol")
    expected_cases = [
        (length, window, length * window, length * (window + 1))
        for length in config["model_speed"]["sequence_lengths"]
        for window in range(config["model_speed"]["windows_per_length"])
    ]
    cases = report["cases"]
    actual = [
        (case["sequence_length"], case["window"], case["begin_token"], case["end_token"])
        for case in cases
    ]
    if actual != expected_cases or report["expected_cases"] != len(expected_cases):
        raise ValueError("Model speed case coverage is incomplete")
    for case in cases:
        median = _samples(case)
        throughput = case["sequence_length"] * 1000 / median
        if not math.isclose(case["input_tokens_per_second"], throughput, rel_tol=1e-12):
            raise ValueError("Throughput does not match forward latency")
        memory = case["memory"]
        if any(type(value) is not int or value < 0 for value in memory.values()):
            raise ValueError("Invalid memory counters")
        if (
            memory["peak_allocated_bytes"] < memory["allocated_before_bytes"]
            or memory["peak_reserved_bytes"] < memory["peak_allocated_bytes"]
            or memory["peak_incremental_allocated_bytes"]
            != memory["peak_allocated_bytes"] - memory["allocated_before_bytes"]
        ):
            raise ValueError("Inconsistent peak memory counters")


def validate_ppl_report(
    report: dict, config: dict, manifest: dict, corpus: dict, variant: str,
) -> None:
    signature = report["protocol"]
    expected_tokens = min(corpus["token_count"], config["ppl"]["max_tokens"] or corpus["token_count"])
    if (
        signature.get("run", {}).get("run_fingerprint") != manifest["run_fingerprint"]
        or signature.get("run", {}).get("variant") != variant
        or canonical_hash(signature.get("corpus")) != canonical_hash(corpus)
        or any(signature.get(key) != value for key, value in config["ppl"].items())
        or report.get("selected_token_count") != expected_tokens
        or signature.get("token_count") != expected_tokens
    ):
        raise ValueError("PPL report does not match this run")
    if (
        signature.get("device") != config["device"]
        or signature.get("parameter_dtypes") != ["torch.bfloat16"]
        or signature.get("use_cache") is not False or signature.get("batch_size") != 1
        or signature.get("run", {}).get("backend") in (None, "", "reference", "pytorch_reference")
        or (variant == "bf16" and signature["run"].get("backend") != "torch")
        or (variant == "int4" and signature["run"].get("backend") != "triton")
    ):
        raise ValueError("PPL compute path differs from the BF16 protocol")
    context, stride = config["ppl"]["context"], config["ppl"]["stride"]
    windows = 1 + max(0, math.ceil((expected_tokens - context) / stride))
    cursor = report["next_window"]
    if type(cursor) is not int or not 1 <= cursor <= windows or len(report["windows"]) != cursor:
        raise ValueError("Invalid PPL progress")
    next_target = 1
    for index, row in enumerate(report["windows"]):
        begin = index * stride
        end = min(begin + context, expected_tokens)
        if (
            row["begin"] != begin or row["end"] != end or row["first_target"] != next_target
            or row["num_scored_tokens"] != end - next_target
        ):
            raise ValueError("PPL window targets are inconsistent")
        next_target = end
    count = min(expected_tokens, context + (cursor - 1) * stride) - 1
    if report["num_scored_tokens"] != count or report["total_windows"] != windows:
        raise ValueError("PPL target coverage differs from the protocol")
    nll = report["sum_nll"]
    if type(nll) not in (int, float) or not math.isfinite(nll) or nll < 0:
        raise ValueError("Invalid NLL")
    if not math.isclose(nll, math.fsum(row["sum_nll"] for row in report["windows"]), rel_tol=1e-12):
        raise ValueError("PPL NLL aggregate differs from window records")
    if not math.isclose(report["mean_nll"], nll / count, rel_tol=1e-12):
        raise ValueError("PPL mean NLL differs from its token aggregate")
    if not _positive(report.get("ppl")) or not math.isclose(report["ppl"], math.exp(nll / count), rel_tol=1e-12):
        raise ValueError("Perplexity differs from the NLL aggregate")
    complete = cursor == windows
    full = complete and expected_tokens == corpus["token_count"]
    if (
        report["completed_selected_corpus"] is not complete
        or report["is_full_wikitext2_test"] is not full
        or report["status"] != ("complete" if complete else "partial")
    ):
        raise ValueError("PPL completion flags are inconsistent")


def _matrix_rows(report: dict, config: dict, manifest: dict) -> list[dict]:
    if report["run_fingerprint"] != manifest["run_fingerprint"] or report["config_sha256"] != manifest["config_sha256"]:
        raise ValueError("Matrix report belongs to a different run")
    native = report["benchmark_report"]
    _gpu_key(native["environment"])
    if (
        native["parameters"]["seed"] != config["seed"]
        or native["parameters"]["rep_ms"] != config["matmul"]["rep_ms"]
        or native["parameters"]["smoke"] != config["matmul"]["smoke"]
    ):
        raise ValueError("Matrix measurement settings differ")
    keys = lambda row: (row["m"], row["n"], row["k"])
    expected = [keys(row) for row in report["expected_cases"]]
    measured = [keys(row) for row in report["measurements"]]
    if len(set(expected)) != len(expected) or len(set(measured)) != len(measured) or not set(measured).issubset(expected):
        raise ValueError("Invalid matrix case coverage")
    if report["status"] == "complete" and measured != expected:
        raise ValueError("Completed matrix report is missing cases")
    native_cases = {keys(row): row for row in native["cases"]}
    rows = []
    for case in report["measurements"]:
        original = native_cases[keys(case)]
        if original["status"] != "ok" or original["selected_config"] != case["selected_config"]:
            raise ValueError("Matrix measurements do not use the verified selected configuration")
        bf16, int4 = _samples(case["timings"]["bf16"]), _samples(case["timings"]["int4"])
        if not math.isclose(case["speedup_vs_bf16"], bf16 / int4, rel_tol=1e-12):
            raise ValueError("Matrix speedup differs from its saved latencies")
        storage = case["storage"]
        if (
            storage["total_bytes"] != storage["payload_bytes"] + storage["scales_bytes"]
            or original["int4_weight_bytes"] != storage["total_bytes"]
        ):
            raise ValueError("Inconsistent matrix storage")
        rows.append({
            "m": case["m"], "n": case["n"], "k": case["k"],
            "bf16_ms": bf16, "int4_ms": int4, "speedup": bf16 / int4,
            "payload_bytes": storage["payload_bytes"], "scales_bytes": storage["scales_bytes"],
            "total_bytes": storage["total_bytes"], "total_compression": storage["total_compression"],
            "kernel_max_abs": case["kernel_vs_dequantized_error"]["max_abs"],
            "quantization_max_abs": case["dequantized_vs_bf16_baseline_error"]["max_abs"],
        })
    return rows



def _energy_rows(report: dict, config: dict, manifest: dict, matrix_report: dict) -> list[dict]:
    if (
        not config["energy"]["enabled"]
        or report.get("status") not in ("complete", "partial", "failed")
        or report.get("run_fingerprint") != manifest["run_fingerprint"]
        or report.get("config_sha256") != manifest["config_sha256"]
        or report.get("profile") != config["profile"]
        or matrix_report.get("status") != "complete"
        or report.get("matrix_report_sha256") != canonical_hash(matrix_report)
        or report.get("tuning_report_sha256") != canonical_hash(matrix_report["benchmark_report"])
        or report.get("expected_cases") != matrix_report["expected_cases"]
    ):
        raise ValueError("Energy report does not match the configured matrix experiment")
    native = report["benchmark_report"]
    matrix_native = matrix_report["benchmark_report"]
    if (
        not _gpu_key(native["environment"])[1]
        or _gpu_key(native["environment"]) != _gpu_key(matrix_native["environment"])
        or native["environment"].get("triton") != matrix_native["environment"].get("triton")
        or ((native["cases"] or report["status"] == "complete")
            and native["environment"].get("cuda_uuid_verified") is not True)
    ):
        raise ValueError("Energy and matrices must use the same identified GPU and runtime")
    expected_parameters = {
        "seed": config["seed"], "smoke": config["matmul"]["smoke"],
        "seconds_per_window": config["energy"]["seconds"], "paired_repeats": config["energy"]["repeats"],
        "weight_source": "synthetic_fp16", "quantizer_implementation": "pytorch_reference",
        "allow_tf32": False, "allow_bf16_reduced_precision_reduction": False,
    }
    if any(native["parameters"].get(key) != value for key, value in expected_parameters.items()):
        raise ValueError("Energy measurement settings differ from the protocol")
    method = native["method"]
    if (
        method.get("counter") != "nvmlDeviceGetTotalEnergyConsumption"
        or method.get("scope") != "gross_gpu_board_energy"
        or method.get("idle_subtracted") is not False
        or method.get("workload") != "paired_cuda_graph_matmul_with_preallocated_output"
    ):
        raise ValueError("Energy scope or measurement method differs from the protocol")

    def close(actual, expected):
        if not _positive(actual) or not math.isclose(actual, expected, rel_tol=1e-10):
            raise ValueError("Energy aggregate differs from raw counter measurements")

    def window(stats, operations=None):
        start, end = stats["energy_start_mj"], stats["energy_end_mj"]
        if type(start) is not int or type(end) is not int or start < 0 or end <= start:
            raise ValueError("NVML energy counter did not advance monotonically")
        if not _positive(stats["elapsed_seconds"]):
            raise ValueError("Invalid energy window duration")
        joules = (end - start) / 1000
        close(stats["board_joules"], joules)
        close(stats["board_watts"], joules / stats["elapsed_seconds"])
        if operations is not None:
            count = stats["gemms"]
            if type(count) is not int or count < 1 or count % operations:
                raise ValueError("GEMM count differs from the captured graph")
            close(stats["board_joules_per_gemm"], joules / count)
            close(stats["wall_ms_per_gemm"], stats["elapsed_seconds"] * 1000 / count)

    if "idle_before" in native:
        window(native["idle_before"])
    if "idle_after" in native:
        window(native["idle_after"])
    if report["status"] == "complete" and not {"idle_before", "idle_after"}.issubset(native):
        raise ValueError("Completed energy report is missing idle telemetry")
    cases = native["cases"]
    expected = report["expected_cases"]
    key = lambda row: (row["m"], row["n"], row["k"])
    if [key(row) for row in cases] != [key(row) for row in expected[:len(cases)]] or len(cases) > len(expected):
        raise ValueError("Energy cases differ from the matrix plan")
    if report["status"] == "complete" and len(cases) != len(expected):
        raise ValueError("Completed energy report is missing matrix cases")
    selected = {key(row): row["selected_config"] for row in matrix_native["cases"]}
    rows = []
    for index, case in enumerate(cases):
        if case["int4_config"] != selected[key(case)]:
            raise ValueError("Energy used a different INT4 launch configuration")
        operations = case["gemms_per_graph"]
        if set(operations) != {"bf16", "int4"} or any(type(value) is not int or value < 1 for value in operations.values()):
            raise ValueError("Invalid captured graph operation counts")
        pairs = case["pairs"]
        if len(pairs) != config["energy"]["repeats"]:
            raise ValueError("Energy paired repeat coverage is incomplete")
        previous_end = None
        for repeat, pair in enumerate(pairs):
            order = ["int4", "bf16"] if (index + repeat) % 2 else ["bf16", "int4"]
            if list(pair["order"]) != order:
                raise ValueError("Energy measurement order is not balanced")
            for variant in order:
                stats = pair[variant]
                window(stats, operations[variant])
                if previous_end is not None and stats["energy_start_mj"] < previous_end:
                    raise ValueError("Energy windows have overlapping counter ranges")
                previous_end = stats["energy_end_mj"]
        summary = case["median"]
        metrics = ("board_joules_per_gemm", "board_watts", "wall_ms_per_gemm")
        for variant in ("bf16", "int4"):
            for metric in metrics:
                close(summary[variant][metric], statistics.median(pair[variant][metric] for pair in pairs))
        ratio = statistics.median(pair["int4"]["board_joules_per_gemm"] / pair["bf16"]["board_joules_per_gemm"] for pair in pairs)
        close(summary["int4_over_bf16_joules_per_gemm"], ratio)
        rows.append({
            **{name: case[name] for name in ("m", "n", "k")},
            "bf16_board_joules_per_gemm": summary["bf16"]["board_joules_per_gemm"],
            "int4_board_joules_per_gemm": summary["int4"]["board_joules_per_gemm"],
            "int4_over_bf16_joules_per_gemm": ratio,
            "bf16_board_watts": summary["bf16"]["board_watts"],
            "int4_board_watts": summary["int4"]["board_watts"],
            "bf16_wall_ms_per_gemm": summary["bf16"]["wall_ms_per_gemm"],
            "int4_wall_ms_per_gemm": summary["int4"]["wall_ms_per_gemm"],
            "scope": "gross_gpu_board_energy", "idle_subtracted": False,
        })
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot(directory: Path, matrices: list[dict], speeds: list[dict], quality: list[dict], energy: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if matrices:
        fig, ax = plt.subplots(figsize=(11, 5))
        positions = list(range(len(matrices)))
        ax.bar([x - .2 for x in positions], [row["bf16_ms"] for row in matrices], .4, label="BF16")
        ax.bar([x + .2 for x in positions], [row["int4_ms"] for row in matrices], .4, label="INT4")
        ax.set_xticks(positions, [f"{row['m']} / {row['n']}x{row['k']}" for row in matrices], rotation=70)
        ax.set(ylabel="Median milliseconds per GEMM", yscale="log", xlabel="M / N x K")
        ax.legend()
        fig.tight_layout()
        fig.savefig(directory / "matrix_latency.png", dpi=150)
        plt.close(fig)
    if speeds:
        fig, ax = plt.subplots(figsize=(8, 4))
        for variant in sorted({row["variant"] for row in speeds}):
            lengths = sorted({row["sequence_length"] for row in speeds if row["variant"] == variant})
            medians = [
                statistics.median(row["median_ms"] for row in speeds if row["variant"] == variant and row["sequence_length"] == length)
                for length in lengths
            ]
            ax.plot(lengths, medians, "o-", label=variant.upper())
        ax.set(xlabel="WikiText-2 input tokens", ylabel="Median forward milliseconds")
        ax.legend()
        fig.tight_layout()
        fig.savefig(directory / "model_latency.png", dpi=150)
        plt.close(fig)
    if speeds:
        variants = sorted({row["variant"] for row in speeds})
        storage = [next(row["storage_bytes"] for row in speeds if row["variant"] == variant) / 1024**2 for variant in variants]
        peak = [max(row["peak_allocated_bytes"] for row in speeds if row["variant"] == variant) / 1024**2 for variant in variants]
        positions = list(range(len(variants)))
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar([x - .2 for x in positions], storage, .4, label="Model storage")
        ax.bar([x + .2 for x in positions], peak, .4, label="Max forward peak allocated")
        ax.set_xticks(positions, [value.upper() for value in variants])
        ax.set_ylabel("MiB")
        ax.set_title("Maximum over configured WikiText-2 windows")
        ax.legend()
        fig.tight_layout()
        fig.savefig(directory / "model_memory.png", dpi=150)
        plt.close(fig)
    if energy:
        fig, ax = plt.subplots(figsize=(11, 5))
        positions = list(range(len(energy)))
        ax.bar([x - .2 for x in positions], [row["bf16_board_joules_per_gemm"] * 1000 for row in energy], .4, label="BF16")
        ax.bar([x + .2 for x in positions], [row["int4_board_joules_per_gemm"] * 1000 for row in energy], .4, label="INT4")
        ax.set_xticks(positions, [f"{row['m']} / {row['n']}x{row['k']}" for row in energy], rotation=70)
        ax.set(ylabel="Median board mJ per GEMM", yscale="log", xlabel="M / N x K")
        ax.set_title("Gross GPU board energy; idle draw included")
        ax.legend()
        fig.tight_layout()
        fig.savefig(directory / "matrix_energy.png", dpi=150)
        plt.close(fig)
    complete_quality = [row for row in quality if row["completed_selected_corpus"]]
    if complete_quality:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar([row["variant"].upper() for row in complete_quality], [row["ppl"] for row in complete_quality])
        ax.set_ylabel("Perplexity")
        ax.set_title("Full WikiText-2 test" if all(row["is_full_wikitext2_test"] for row in complete_quality) else "Selected corpus; not full test")
        fig.tight_layout()
        fig.savefig(directory / "perplexity.png", dpi=150)
        plt.close(fig)


def _summarize_run(directory: Path, *, plots: bool = True) -> dict:
    directory = Path(directory).resolve()
    config, manifest, _ = read_run(directory)
    state = read_status(directory, config, manifest)
    if any(item["status"] == "running" for item in state["stages"].values()):
        raise ValueError("Wait for active stages to stop before summarizing")
    results, locations = {}, {}
    for stage, entry in state["stages"].items():
        if entry["attempts"]:
            attempt = entry["attempts"][-1]
            if (safe_path(directory, attempt["artifact_dir"]) / "result.json").exists():
                result = validate_result(directory, stage, attempt, manifest)
                results[stage] = result
                locations[stage] = safe_path(directory, attempt["artifact_dir"])
                if entry["status"] == "complete" and result["status"] != "complete":
                    raise ValueError("Execution status claims completion without a complete result")
    corpus = None
    if "data" in results and results["data"]["status"] == "complete":
        corpus_dir = safe_path(locations["data"], results["data"]["artifacts"]["corpus"])
        corpus = read_json(corpus_dir / "corpus.json")
        source = corpus["source"]
        if source.get("kind") != "wikitext" or any(source.get(key) != config["dataset"][key] for key in ("id", "revision", "config", "split")):
            raise ValueError("Saved corpus does not match the dataset protocol")
    matrix_rows, speed_rows, quality_rows, model_reports, ppl_reports = [], [], [], {}, {}
    energy_rows, energy_windows, matrix_report = [], [], None
    if "matrices" in results and "matrices" in results["matrices"]["artifacts"]:
        path = safe_path(locations["matrices"], results["matrices"]["artifacts"]["matrices"])
        matrix_report = read_json(path)
        matrix_rows = _matrix_rows(matrix_report, config, manifest)
    if "energy" in results and "energy" in results["energy"]["artifacts"]:
        if matrix_report is None:
            raise ValueError("Energy results have no matching saved matrix experiment")
        report = read_json(safe_path(locations["energy"], results["energy"]["artifacts"]["energy"]))
        if results["energy"]["status"] == "complete" and report.get("status") != "complete":
            raise ValueError("Completed energy stage has incomplete measurements")
        energy_rows = _energy_rows(report, config, manifest, matrix_report)
        for case in report["benchmark_report"]["cases"]:
            for repeat, pair in enumerate(case["pairs"]):
                for position, variant in enumerate(pair["order"]):
                    energy_windows.append({
                        **{key: case[key] for key in ("m", "n", "k")},
                        "repeat": repeat, "position": position, "variant": variant, **pair[variant],
                    })
    for variant in config["variants"]:
        if variant not in results:
            continue
        artifacts = results[variant]["artifacts"]
        if ("model" in artifacts or "ppl" in artifacts) and corpus is None:
            raise ValueError("Model results have no matching saved corpus")
        if "model" in artifacts:
            report = read_json(safe_path(locations[variant], artifacts["model"]))
            if report["status"] == "complete":
                validate_speed_report(report, config, manifest, corpus, variant)
                model_reports[variant] = report
                for case in report["cases"]:
                    speed_rows.append({
                        "variant": variant, "sequence_length": case["sequence_length"],
                        "window": case["window"], "median_ms": case["median_ms"],
                        "input_tokens_per_second": case["input_tokens_per_second"],
                        "storage_bytes": report["storage"]["unique_storage_bytes"],
                        "peak_allocated_bytes": case["memory"]["peak_allocated_bytes"],
                        "peak_reserved_bytes": case["memory"]["peak_reserved_bytes"],
                    })
        if "ppl" in artifacts:
            ppl = read_json(safe_path(locations[variant], artifacts["ppl"]))
            validate_ppl_report(ppl, config, manifest, corpus, variant)
            if variant not in model_reports or ppl["protocol"]["torch"] != model_reports[variant]["environment"]["torch"]:
                raise ValueError("PPL and speed were not computed with the same model runtime")
            if results[variant]["status"] == "complete" and not ppl["completed_selected_corpus"]:
                raise ValueError("Completed model stage has incomplete PPL")
            ppl_reports[variant] = ppl
            quality_rows.append({
                "variant": variant, "ppl": ppl["ppl"], "sum_nll": ppl["sum_nll"],
                "num_scored_tokens": ppl["num_scored_tokens"],
                "context": config["ppl"]["context"], "stride": config["ppl"]["stride"],
                "completed_selected_corpus": ppl["completed_selected_corpus"],
                "is_full_wikitext2_test": ppl["is_full_wikitext2_test"],
            })
    comparison, quality_comparison = [], None
    if {"bf16", "int4"}.issubset(model_reports):
        first, second = model_reports["bf16"], model_reports["int4"]
        if not _gpu_key(first["environment"])[1] or _gpu_key(first["environment"]) != _gpu_key(second["environment"]):
            raise ValueError("Model variants were not measured on the same identified GPU and runtime")
        if first["workload"] != second["workload"]:
            raise ValueError("Model variant workloads differ")
        for baseline, quantized in zip(first["cases"], second["cases"], strict=True):
            if baseline["input_token_sha256"] != quantized["input_token_sha256"]:
                raise ValueError("Model variants used different input windows")
            comparison.append({
                "sequence_length": baseline["sequence_length"], "window": baseline["window"],
                "speedup": baseline["median_ms"] / quantized["median_ms"],
                "peak_allocated_ratio": baseline["memory"]["peak_allocated_bytes"] / quantized["memory"]["peak_allocated_bytes"],
            })
    if {"bf16", "int4"}.issubset(ppl_reports):
        first, second = ppl_reports["bf16"], ppl_reports["int4"]
        if first["completed_selected_corpus"] and second["completed_selected_corpus"]:
            if (
                first["num_scored_tokens"] != second["num_scored_tokens"]
                or first["protocol"]["token_sha256"] != second["protocol"]["token_sha256"]
            ):
                raise ValueError("Model perplexities use different tokens")
            quality_comparison = {
                "baseline_ppl": first["ppl"], "int4_ppl": second["ppl"],
                "ppl_delta": second["ppl"] - first["ppl"],
                "num_scored_tokens": first["num_scored_tokens"],
                "is_full_wikitext2_test": first["is_full_wikitext2_test"],
            }
    summary = {
        "schema_version": 1, "run_fingerprint": manifest["run_fingerprint"],
        "run_id": manifest["run_id"], "profile": config["profile"], "status": state["status"],
        "stages": {name: item["status"] for name, item in state["stages"].items()},
        "matrix_cases": len(matrix_rows), "model_speed_cases": len(speed_rows),
        "energy_cases": len(energy_rows), "energy_scope": "gross_gpu_board_energy" if energy_rows else None,
        "speed_comparison_available": bool(comparison),
        "quality_comparison_available": quality_comparison is not None,
        "quality_comparison": quality_comparison,
    }
    output = directory / "summary"
    if output.is_symlink():
        raise ValueError("Summary directory cannot be a symlink")
    output.mkdir(exist_ok=True)
    for name in ("matrices.csv", "model_speed.csv", "perplexity.csv", "model_comparison.csv", "matrix_latency.png", "model_latency.png", "perplexity.png", "model_memory.png", "matrix_energy.csv", "energy_windows.csv", "matrix_energy.png"):
        (output / name).unlink(missing_ok=True)
    _write_csv(output / "matrices.csv", matrix_rows)
    _write_csv(output / "model_speed.csv", speed_rows)
    _write_csv(output / "perplexity.csv", quality_rows)
    _write_csv(output / "model_comparison.csv", comparison)
    _write_csv(output / "matrix_energy.csv", energy_rows)
    _write_csv(output / "energy_windows.csv", energy_windows)
    if plots and (matrix_rows or speed_rows or quality_rows or energy_rows):
        _plot(output, matrix_rows, speed_rows, quality_rows, energy_rows)
    atomic_json(output / "summary.json", summary)
    (output / "README.md").write_text(
        f"# Run {manifest['run_id']}\n\nProfile: {config['profile']}. Status: {state['status']}.\n\n"
        + "\n".join(f"- {name}: {item['status']}" for name, item in state["stages"].items())
        + "\n\nStage completion describes the configured protocol. Model comparison requires both variants.\n"
        + ("\nEnergy is gross GPU board energy per matrix GEMM, including idle draw and other board activity. It is not process, system or full-model energy.\n" if energy_rows else ""),
        encoding="utf-8",
    )
    return summary


def _archive_run(directory: Path, output: Path | None = None, *, plots: bool = True) -> Path:
    directory = Path(directory).resolve()
    _summarize_run(directory, plots=plots)
    return _write_archive(directory, output)


def _write_archive(directory: Path, output: Path | None, *, reason: str | None = None) -> Path:
    output = Path(output).resolve() if output is not None else directory.parent / f"{directory.name}.zip"
    if output.is_relative_to(directory) or output.exists():
        raise ValueError("Archive must be a new file outside the run directory")
    files = [
        path for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name not in ("execution.lock", "archive_manifest.json") and path.suffix != ".tmp"
    ]
    if any(path.is_symlink() for path in files):
        raise ValueError("Run archives cannot include symlinks")
    hashes = {path.relative_to(directory).as_posix(): file_hash(path) for path in files}
    metadata = {"schema_version": 1, "files": hashes}
    if reason is not None:
        metadata.update(validation="diagnostic_only", validation_error=reason)
    atomic_json(directory / "archive_manifest.json", metadata)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in [*files, directory / "archive_manifest.json"]:
            archive.write(path, f"{directory.name}/{path.relative_to(directory).as_posix()}")
    temporary.replace(output)
    return output


def summarize_run(directory: Path, *, plots: bool = True) -> dict:
    directory = Path(directory).resolve()
    with execution_lock(directory):
        return _summarize_run(directory, plots=plots)


def archive_run(directory: Path, output: Path | None = None, *, plots: bool = True) -> Path:
    directory = Path(directory).resolve()
    with execution_lock(directory):
        return _archive_run(directory, output, plots=plots)


def archive_diagnostics(directory: Path, output: Path, *, reason: str) -> Path:
    """Archive raw files after validation/export failed; mark metrics as unvalidated."""
    directory = Path(directory).resolve()
    with execution_lock(directory):
        return _write_archive(directory, output, reason=reason)
