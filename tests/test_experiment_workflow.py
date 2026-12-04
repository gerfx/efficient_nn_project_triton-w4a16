"""Checks for run identity, isolated stage dispatch, resume and result export."""

import copy
import json
import math
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.common import (
    atomic_json, canonical_hash, prepare_run, source_file_hash, source_fingerprint,
)
from experiments.data import Corpus, hash_tokens, save_corpus
from experiments.summarize import archive_run, summarize_run, validate_ppl_report, validate_speed_report
from experiments.worker import _save_result
from experiments.workflow import (
    execute_run, execution_lock, read_json, read_run, read_status, result_identity, safe_path,
)

ROOT = Path(__file__).resolve().parents[1]


def fixture_source():
    files = {"module.py": {"sha256": "a" * 64, "git_blob": "b" * 40}}
    return {
        "commit": "c" * 40, "branch": "experiments", "dirty": False,
        "files": files, "source_sha256": source_fingerprint("c" * 40, files),
    }


ENVIRONMENT = {
    "packages": {"torch": "2.8.0+cu126", "triton": "3.4.0"},
    "nvidia_smi": {"available": True, "devices": []},
}
GPU = {
    "gpu": "NVIDIA A100-SXM4-80GB", "cuda_uuid": "GPU-00000000-0000-0000-0000-000000000001",
    "device": "cuda:0", "compute_capability": [8, 0],
    "torch": "2.8.0+cu126", "cuda_build": "12.6",
}


def fixture_corpus(config):
    tokens = torch.arange(300, dtype=torch.long) % 32
    return Corpus(tokens, {
        "schema_version": 1, "token_count": 300, "token_sha256": hash_tokens(tokens),
        "source": {"kind": "wikitext", **{key: config["dataset"][key] for key in ("id", "revision", "config", "split")}},
        "tokenizer": {key: config["model"][key] for key in ("id", "revision")},
        "preprocessing": {
            "join_separator": "\n\n", "add_special_tokens": False, "prepend_bos_if_available": True,
            "token_encoding": "int64_little_endian",
        },
        "fixture": True,
    })


def fixture_conversion():
    return {
        "status": "complete", "backend": "triton", "converted_count": 1,
        "linear_count_before": 1, "linear_count_after": 0,
        "excluded_linear_layers": [], "quantize_lm_head": True,
    }


def fixture_speed(config, manifest, corpus, variant):
    latency = 2.0 if variant == "bf16" else 1.0
    cases = []
    for length in config["model_speed"]["sequence_lengths"]:
        for window in range(config["model_speed"]["windows_per_length"]):
            begin, end = window * length, (window + 1) * length
            cases.append({
                "sequence_length": length, "window": window, "begin_token": begin, "end_token": end,
                "input_token_sha256": hash_tokens(corpus.tokens[begin:end]),
                "samples_ms": [latency] * config["model_speed"]["repeats"], "median_ms": latency,
                "input_tokens_per_second": length * 1000 / latency,
                "memory": {
                    "allocated_before_bytes": 1536, "reserved_before_bytes": 3072,
                    "allocated_after_bytes": 1536, "reserved_after_bytes": 3072,
                    "peak_allocated_bytes": 2048, "peak_reserved_bytes": 3072,
                    "peak_incremental_allocated_bytes": 512,
                },
            })
    return {
        "status": "complete", "profile": config["profile"], "config_sha256": manifest["config_sha256"],
        "protocol": {"run_fingerprint": manifest["run_fingerprint"], "variant": variant,
                     "backend": "torch" if variant == "bf16" else "triton"},
        "environment": dict(GPU), "corpus": corpus.metadata, "cases": cases,
        "expected_cases": len(cases), "storage": {"unique_storage_bytes": 1024},
        "workload": {
            **config["model_speed"], "batch_size": 1, "use_cache": False,
            "attention_backend": config["model"]["attention_backend"], "dtype": "torch.bfloat16",
            "name": "forward_full_logits_without_loss", "autocast": False,
            "allow_tf32": False, "allow_bf16_reduced_precision_reduction": False,
        },
    }


def fixture_ppl(config, manifest, corpus, variant):
    selected = corpus.tokens[:config["ppl"]["max_tokens"]]
    records, next_target, begin = [], 1, 0
    while next_target < selected.numel():
        end = min(begin + config["ppl"]["context"], selected.numel())
        count = end - next_target
        records.append({
            "sum_nll": math.log(10) * count, "num_scored_tokens": count,
            "begin": begin, "end": end, "first_target": next_target,
        })
        next_target, begin = end, begin + config["ppl"]["stride"]
    nll, count = math.fsum(row["sum_nll"] for row in records), selected.numel() - 1
    return {
        "protocol": {
            "run": {"run_fingerprint": manifest["run_fingerprint"], "variant": variant,
                    "backend": "torch" if variant == "bf16" else "triton"},
            "corpus": corpus.metadata, **config["ppl"],
            "token_sha256": hash_tokens(selected), "token_count": selected.numel(),
            "device": config["device"], "parameter_dtypes": ["torch.bfloat16"],
            "use_cache": False, "batch_size": 1, "torch": GPU["torch"],
        },
        "status": "complete", "sum_nll": nll, "num_scored_tokens": count,
        "mean_nll": nll / count, "ppl": math.exp(nll / count),
        "next_window": len(records), "windows": records, "total_windows": len(records),
        "selected_token_count": selected.numel(), "completed_selected_corpus": True,
        "is_full_wikitext2_test": False,
    }


def write_attempt(run, config, manifest, stage, attempt, status="complete"):
    artifact = run / attempt["artifact_dir"]
    artifact.mkdir(parents=True)
    result = {
        "schema_version": 1, **result_identity(manifest), "stage": stage,
        "attempt": attempt["number"], "status": status, "artifacts": {}, "files": {},
    }
    corpus = fixture_corpus(config)
    if stage == "data" and status == "complete":
        save_corpus(corpus, artifact / "corpus")
        result["artifacts"]["corpus"] = "corpus"
    if stage in ("bf16", "int4") and status == "complete":
        speed = fixture_speed(config, manifest, corpus, stage)
        ppl = fixture_ppl(config, manifest, corpus, stage)
        if stage == "int4":
            conversion = fixture_conversion()
            speed["protocol"]["int4_conversion_sha256"] = canonical_hash(conversion)
            ppl["protocol"]["run"]["int4_conversion_sha256"] = canonical_hash(conversion)
            atomic_json(artifact / "conversion.json", conversion)
            atomic_json(artifact / "backend_check.json", {
                "status": "complete", "run_fingerprint": manifest["run_fingerprint"],
            })
            result["artifacts"].update(conversion="conversion.json", backend_check="backend_check.json")
        atomic_json(artifact / "model.json", speed)
        atomic_json(artifact / "ppl_result.json", ppl)
        atomic_json(artifact / "ppl_checkpoint.json", {})
        result["artifacts"].update(model="model.json", ppl="ppl_result.json", checkpoint="ppl_checkpoint.json")
    _save_result(artifact, result)
    return result


class RunFixture(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = fixture_source()
        with (
            patch("experiments.common.capture_source", return_value=self.source),
            patch("experiments.common.capture_environment", return_value=ENVIRONMENT),
        ):
            self.run = prepare_run(ROOT / "configs/smoke.json", self.root, "fixture-run", ROOT)
        self.config, self.manifest, _ = read_run(self.run)

    def fake_child(self, command, log):
        stage = command[command.index("--stage") + 1]
        state = read_json(self.run / "status.json")
        attempt = state["stages"][stage]["attempts"][-1]
        log.write_text("fixture worker\n", encoding="utf-8")
        status = "unavailable" if stage == "int4" else "complete"
        write_attempt(self.run, self.config, self.manifest, stage, attempt, status)
        return 2 if status == "unavailable" else 0

    def execute(self, stages=None, resume=False):
        with (
            patch("experiments.workflow.capture_source", return_value=self.source),
            patch("experiments.workflow.capture_environment", return_value=ENVIRONMENT),
            patch("experiments.workflow._run_child", side_effect=self.fake_child) as child,
        ):
            state, code = execute_run(self.run, stages=stages or ["data", "bf16", "int4"], resume=resume)
        return state, code, child


class IdentityTests(RunFixture):
    def test_current_source_and_environment_are_required(self):
        with (
            patch("experiments.workflow.capture_source", return_value=dict(self.source, source_sha256="changed")),
            self.assertRaisesRegex(ValueError, "Source"),
        ):
            read_run(self.run, check_current=True)
        with (
            patch("experiments.workflow.capture_source", return_value=self.source),
            patch("experiments.workflow.capture_environment", return_value={}),
            self.assertRaisesRegex(ValueError, "Environment"),
        ):
            read_run(self.run, check_current=True)

    def test_manifest_and_config_tampering_are_rejected(self):
        config = read_json(self.run / "config.json")
        config["seed"] += 1
        atomic_json(self.run / "config.json", config)
        with self.assertRaises(ValueError):
            read_run(self.run)

    def test_notebook_outputs_do_not_change_source_identity_but_code_does(self):
        notebook = {"nbformat": 4, "cells": [{"cell_type": "code", "source": ["print(1)"], "outputs": []}]}
        first = source_file_hash(Path("run.ipynb"), json.dumps(notebook).encode())
        notebook["cells"][0].update(outputs=[{"text": "1"}], execution_count=1)
        second = source_file_hash(Path("run.ipynb"), json.dumps(notebook).encode())
        self.assertEqual(first, second)
        self.assertEqual(
            source_fingerprint("commit", {"run.ipynb": {"sha256": first, "git_blob": "first"}}),
            source_fingerprint("commit", {"run.ipynb": {"sha256": second, "git_blob": "second"}}),
        )
        notebook["cells"][0]["source"] = ["print(2)"]
        self.assertNotEqual(first, source_file_hash(Path("run.ipynb"), json.dumps(notebook).encode()))

    def test_paths_cannot_escape_and_execution_is_locked(self):
        for relative in ("../outside", str(self.root.resolve())):
            with self.subTest(relative=relative), self.assertRaises(ValueError):
                safe_path(self.run, relative)
        with execution_lock(self.run), self.assertRaises(RuntimeError):
            with execution_lock(self.run):
                pass


class ExecutionTests(RunFixture):
    def test_separate_process_commands_preserve_unavailable_worker_status(self):
        state, code, child = self.execute()
        self.assertEqual(code, 2)
        self.assertEqual(state["stages"]["bf16"]["status"], "complete")
        self.assertEqual(state["stages"]["int4"]["status"], "unavailable")
        self.assertEqual(state["status"], "partial")
        commands = [call.args[0] for call in child.call_args_list]
        self.assertEqual([cmd[cmd.index("--stage") + 1] for cmd in commands], ["data", "bf16", "int4"])
        self.assertTrue(all("experiments.worker" in cmd and "-B" in cmd for cmd in commands))

    def test_resume_skips_complete_stages_and_retains_attempt_history(self):
        self.execute()
        state, code, child = self.execute(resume=True)
        self.assertEqual(code, 2)
        self.assertEqual(child.call_count, 1)
        self.assertEqual(len(state["stages"]["bf16"]["attempts"]), 1)
        self.assertEqual(len(state["stages"]["int4"]["attempts"]), 2)

    def test_resume_is_required_and_changed_artifacts_are_rejected(self):
        state, _, _ = self.execute()
        with self.assertRaises(FileExistsError):
            self.execute()
        attempt = state["stages"]["bf16"]["attempts"][-1]
        (self.run / attempt["artifact_dir"] / "model.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.execute(resume=True)

    def test_failed_attempt_without_result_can_be_retried(self):
        with (
            patch("experiments.workflow.capture_source", return_value=self.source),
            patch("experiments.workflow.capture_environment", return_value=ENVIRONMENT),
            patch("experiments.workflow._run_child", return_value=1),
        ):
            state, code = execute_run(self.run, stages=["data"])
        self.assertEqual(code, 1)
        state, code, _ = self.execute(stages=["data"], resume=True)
        self.assertEqual(code, 0)
        self.assertEqual(len(state["stages"]["data"]["attempts"]), 2)

    def test_int4_selection_automatically_prepares_data(self):
        state, code, child = self.execute(stages=["int4"])
        self.assertEqual(code, 2)
        self.assertEqual(child.call_count, 2)
        self.assertEqual(state["stages"]["data"]["status"], "complete")
        self.assertEqual(state["stages"]["int4"]["status"], "unavailable")

    def test_failed_data_blocks_both_model_workers(self):
        def fail_data(command, log):
            state = read_json(self.run / "status.json")
            attempt = state["stages"]["data"]["attempts"][-1]
            write_attempt(self.run, self.config, self.manifest, "data", attempt, "failed")
            return 1
        with (
            patch("experiments.workflow.capture_source", return_value=self.source),
            patch("experiments.workflow.capture_environment", return_value=ENVIRONMENT),
            patch("experiments.workflow._run_child", side_effect=fail_data) as child,
        ):
            state, code = execute_run(self.run, stages=["bf16", "int4"])
        self.assertEqual(code, 1)
        self.assertEqual(child.call_count, 1)
        self.assertEqual(state["stages"]["int4"]["attempts"], [])
        self.assertEqual(state["stages"]["bf16"]["attempts"], [])

    def test_failed_matrices_do_not_block_independent_baseline(self):
        def child(command, log):
            stage = command[command.index("--stage") + 1]
            if stage != "matrices":
                return self.fake_child(command, log)
            state = read_json(self.run / "status.json")
            attempt = state["stages"][stage]["attempts"][-1]
            log.write_text("fixture failure")
            write_attempt(self.run, self.config, self.manifest, stage, attempt, "failed")
            return 1

        with (
            patch("experiments.workflow.capture_source", return_value=self.source),
            patch("experiments.workflow.capture_environment", return_value=ENVIRONMENT),
            patch("experiments.workflow._run_child", side_effect=child),
        ):
            state, code = execute_run(self.run, stages=["data", "matrices", "bf16"])
        self.assertEqual(code, 1)
        self.assertEqual(state["stages"]["matrices"]["status"], "failed")
        self.assertEqual(state["stages"]["bf16"]["status"], "complete")

    def test_complete_status_cannot_hide_pending_stages(self):
        self.execute()
        state = read_json(self.run / "status.json")
        state["status"] = "complete"
        atomic_json(self.run / "status.json", state)
        with self.assertRaises(ValueError):
            read_status(self.run, self.config, self.manifest)


class ExportTests(RunFixture):
    def test_baseline_summary_has_no_fabricated_int4_comparison(self):
        self.execute()
        summary = summarize_run(self.run, plots=False)
        self.assertFalse(summary["speed_comparison_available"])
        self.assertFalse(summary["quality_comparison_available"])
        self.assertEqual(summary["model_speed_cases"], 1)
        self.assertEqual(summary["status"], "partial")
        self.assertTrue((self.run / "summary/model_speed.csv").is_file())
        self.assertFalse((self.run / "summary/model_comparison.csv").exists())

    def test_matching_variants_can_be_compared(self):
        self.execute()
        state = read_json(self.run / "status.json")
        attempt = state["stages"]["int4"]["attempts"][-1]
        artifact = self.run / attempt["artifact_dir"]
        for file in artifact.iterdir():
            file.unlink()
        artifact.rmdir()
        write_attempt(self.run, self.config, self.manifest, "int4", attempt)
        attempt["status"] = state["stages"]["int4"]["status"] = "complete"
        atomic_json(self.run / "status.json", state)
        summary = summarize_run(self.run, plots=False)
        self.assertTrue(summary["speed_comparison_available"])
        self.assertTrue(summary["quality_comparison_available"])

    def test_different_gpu_prevents_model_comparison(self):
        report = fixture_speed(self.config, self.manifest, fixture_corpus(self.config), "bf16")
        report["cases"][0]["median_ms"] = 10
        with self.assertRaises(ValueError):
            validate_speed_report(report, self.config, self.manifest, report["corpus"], "bf16")
        self.execute()
        state = read_json(self.run / "status.json")
        attempt = state["stages"]["int4"]["attempts"][-1]
        artifact = self.run / attempt["artifact_dir"]
        for file in artifact.iterdir():
            file.unlink()
        artifact.rmdir()
        write_attempt(self.run, self.config, self.manifest, "int4", attempt)
        report = read_json(artifact / "model.json")
        report["environment"]["cuda_uuid"] = "GPU-00000000-0000-0000-0000-000000000002"
        atomic_json(artifact / "model.json", report)
        result = read_json(artifact / "result.json")
        _save_result(artifact, result)
        attempt["status"] = state["stages"]["int4"]["status"] = "complete"
        atomic_json(self.run / "status.json", state)
        with self.assertRaisesRegex(ValueError, "same identified GPU"):
            summarize_run(self.run, plots=False)

    def test_wrong_ppl_count_and_cpu_compute_path_are_rejected(self):
        corpus = fixture_corpus(self.config)
        report = fixture_ppl(self.config, self.manifest, corpus, "bf16")
        for field, value in (("num_scored_tokens", 1), ("ppl", 2)):
            altered = copy.deepcopy(report)
            altered[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_ppl_report(altered, self.config, self.manifest, corpus.metadata, "bf16")
        report["protocol"]["device"] = "cpu"
        with self.assertRaises(ValueError):
            validate_ppl_report(report, self.config, self.manifest, corpus.metadata, "bf16")

    def test_plots_are_written_only_for_available_metrics(self):
        from PIL import Image

        self.execute()
        summarize_run(self.run, plots=True)
        for name in ("model_latency.png", "model_memory.png", "perplexity.png"):
            path = self.run / "summary" / name
            with Image.open(path) as figure:
                self.assertGreaterEqual(figure.width, 600)
                self.assertGreaterEqual(figure.height, 400)
                figure.verify()
        self.assertFalse((self.run / "summary/matrix_latency.png").exists())

    def test_archive_contains_raw_files_and_valid_hash_manifest(self):
        self.execute()
        archive = archive_run(self.run, plots=False)
        with zipfile.ZipFile(archive) as zipped:
            prefix = self.run.name + "/"
            manifest = json.loads(zipped.read(prefix + "archive_manifest.json"))
            for name, digest in manifest["files"].items():
                import hashlib
                self.assertEqual(hashlib.sha256(zipped.read(prefix + name)).hexdigest(), digest)
            self.assertIn(prefix + "logs/bf16-0001.log", zipped.namelist())
            self.assertFalse(any(name.endswith("execution.lock") for name in zipped.namelist()))
        with self.assertRaises(ValueError):
            archive_run(self.run, plots=False)


class WorkerResumeTests(RunFixture):
    def test_ppl_resume_copies_valid_speed_without_retiming(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        from experiments.worker import run_stage

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        self.execute(stages=["data"])

        def model_loader(*args, **kwargs):
            config = LlamaConfig(
                vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                num_attention_heads=2, num_key_value_heads=1, use_cache=False,
            )
            return LlamaForCausalLM(config).eval()

        def benchmark(model, corpus, config, protocol, output_path):
            report = fixture_speed(config, self.manifest, corpus, "bf16")
            atomic_json(output_path, report)
            return report

        def register(number):
            state = read_json(self.run / "status.json")
            entry = state["stages"]["bf16"]
            entry["attempts"].append({
                "number": number, "artifact_dir": f"artifacts/bf16/attempt-{number:04d}",
                "log": f"logs/bf16-{number:04d}.log", "status": "running",
            })
            entry["status"] = "running"
            atomic_json(self.run / "status.json", state)

        register(1)
        with (
            patch("experiments.workflow.capture_source", return_value=self.source),
            patch("experiments.workflow.capture_environment", return_value=ENVIRONMENT),
            patch("experiments.model.load_bf16_baseline", side_effect=model_loader),
            patch("experiments.model.a100_environment", return_value=GPU),
            patch("experiments.model.benchmark_model", side_effect=benchmark) as speed,
        ):
            self.assertEqual(run_stage(self.run, "bf16", 1, max_new_ppl_windows=1), 2)
            state = read_json(self.run / "status.json")
            state["stages"]["bf16"]["status"] = "partial"
            state["stages"]["bf16"]["attempts"][-1]["status"] = "partial"
            atomic_json(self.run / "status.json", state)
            register(2)
            self.assertEqual(
                run_stage(self.run, "bf16", 2, previous="artifacts/bf16/attempt-0001"), 0,
            )
            self.assertEqual(speed.call_count, 1)
        first = read_json(self.run / "artifacts/bf16/attempt-0001/ppl_result.json")
        resumed = read_json(self.run / "artifacts/bf16/attempt-0002/ppl_result.json")
        self.assertEqual(first["next_window"], 1)
        self.assertEqual(resumed["num_scored_tokens"], 255)
        self.assertTrue(resumed["completed_selected_corpus"])
        self.assertEqual(resumed["protocol"]["device"], "cpu")
        with self.assertRaisesRegex(ValueError, "compute path"):
            validate_ppl_report(resumed, self.config, self.manifest, fixture_corpus(self.config).metadata, "bf16")


    def test_int4_worker_acceptance_conversion_and_ppl_resume(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        from experiments.worker import run_stage

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        self.execute(stages=["data"])
        events = []

        def accept(config, *, run_fingerprint, output_path):
            events.append("accept")
            atomic_json(output_path, {"status": "complete", "run_fingerprint": run_fingerprint})

        def model_loader(*args, **kwargs):
            events.append("load")
            config = LlamaConfig(
                vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                num_attention_heads=2, num_key_value_heads=1, use_cache=False,
            )
            return LlamaForCausalLM(config).eval()

        def convert(model, config):
            events.append("convert")
            return fixture_conversion()

        def benchmark(model, corpus, config, protocol, output_path):
            events.append("speed")
            report = fixture_speed(config, self.manifest, corpus, "int4")
            report["protocol"] = protocol
            atomic_json(output_path, report)
            return report

        def register(number):
            state = read_json(self.run / "status.json")
            entry = state["stages"]["int4"]
            entry["attempts"].append({
                "number": number, "artifact_dir": f"artifacts/int4/attempt-{number:04d}",
                "log": f"logs/int4-{number:04d}.log", "status": "running",
            })
            entry["status"] = "running"
            atomic_json(self.run / "status.json", state)

        register(1)
        with (
            patch("experiments.workflow.capture_source", return_value=self.source),
            patch("experiments.workflow.capture_environment", return_value=ENVIRONMENT),
            patch("experiments.int4.check_backend", side_effect=accept),
            patch("experiments.int4.convert_model", side_effect=convert),
            patch("experiments.model.load_bf16_baseline", side_effect=model_loader),
            patch("experiments.model.a100_environment", return_value=GPU),
            patch("experiments.model.benchmark_model", side_effect=benchmark) as speed,
        ):
            self.assertEqual(run_stage(self.run, "int4", 1, max_new_ppl_windows=1), 2)
            state = read_json(self.run / "status.json")
            state["stages"]["int4"]["status"] = "partial"
            state["stages"]["int4"]["attempts"][-1]["status"] = "partial"
            atomic_json(self.run / "status.json", state)
            register(2)
            self.assertEqual(run_stage(self.run, "int4", 2, previous="artifacts/int4/attempt-0001"), 0)
            self.assertEqual(speed.call_count, 1)
        self.assertEqual(events, ["accept", "load", "convert", "speed", "accept", "load", "convert"])
        artifact = self.run / "artifacts/int4/attempt-0002"
        result = read_json(artifact / "result.json")
        self.assertEqual(result["backend"], "triton")
        self.assertEqual(set(result["artifacts"]), {"backend_check", "conversion", "model", "ppl", "checkpoint"})
        ppl = read_json(artifact / "ppl_result.json")
        self.assertTrue(ppl["completed_selected_corpus"])
        self.assertEqual(ppl["num_scored_tokens"], 255)
        protocol = read_json(artifact / "model.json")["protocol"]
        self.assertEqual(protocol, ppl["protocol"]["run"])
        self.assertEqual(protocol["int4_conversion_sha256"], canonical_hash(read_json(artifact / "conversion.json")))
        from experiments.workflow import validate_result
        validate_result(self.run, "int4", {"number": 2, "artifact_dir": "artifacts/int4/attempt-0002"}, self.manifest)

    def test_int4_acceptance_failure_stops_before_model_loading(self):
        from experiments.worker import run_stage

        self.execute(stages=["data"])
        state = read_json(self.run / "status.json")
        entry = state["stages"]["int4"]
        entry["status"] = "running"
        entry["attempts"].append({
            "number": 1, "artifact_dir": "artifacts/int4/attempt-0001",
            "log": "logs/int4-0001.log", "status": "running",
        })
        atomic_json(self.run / "status.json", state)
        with (
            patch("experiments.workflow.capture_source", return_value=self.source),
            patch("experiments.workflow.capture_environment", return_value=ENVIRONMENT),
            patch("experiments.int4.check_backend", side_effect=RuntimeError("kernel check failed")),
            patch("experiments.model.load_bf16_baseline") as load,
        ):
            self.assertEqual(run_stage(self.run, "int4", 1), 1)
            load.assert_not_called()
        result = read_json(self.run / "artifacts/int4/attempt-0001/result.json")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["artifacts"], {})


if __name__ == "__main__":
    unittest.main()
