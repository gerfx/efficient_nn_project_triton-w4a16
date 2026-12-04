"""Checks for source distributions, preflight failures and recoverable launches."""

import copy
import hashlib
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.bundle import build_bundle, write_image_manifest
from experiments.common import atomic_json, canonical_hash, capture_source, load_config, prepare_run, source_file_hash, source_fingerprint
from experiments.launch import launch_run
from experiments.preflight import check_environment
from experiments.worker import _save_result
from experiments.workflow import read_json, read_run, result_identity
import test_experiment_energy as energy_fixtures
from test_experiment_workflow import (
    ENVIRONMENT, RunFixture, fixture_corpus, fixture_conversion, fixture_ppl, fixture_speed,
)
from experiments.data import Corpus, hash_tokens, save_corpus

ROOT = Path(__file__).resolve().parents[1]


def verify_archive(path):
    with zipfile.ZipFile(path) as archive:
        manifest_name = next(name for name in archive.namelist() if name.endswith("/archive_manifest.json"))
        prefix = manifest_name.removesuffix("archive_manifest.json")
        manifest = json.loads(archive.read(manifest_name))
        for name, digest in manifest["files"].items():
            if hashlib.sha256(archive.read(prefix + name)).hexdigest() != digest:
                raise AssertionError(name)
        return manifest


class DistributionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "source"
        self.root.mkdir()
        entries = {
            ".gitignore": "results/*/\n", "experiments/__init__.py": "",
            "configs/smoke.json": (ROOT / "configs/smoke.json").read_text(),
            "notebooks/run.ipynb": json.dumps({"nbformat": 4, "cells": [
                {"cell_type": "code", "metadata": {"tags": ["parameters"]}, "source": "RESUME=False", "outputs": []},
                {"cell_type": "code", "metadata": {}, "source": "print(1)", "outputs": []},
            ]}),
        }
        files = {}
        for name, content in entries.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            files[name] = {"sha256": source_file_hash(path, path.read_bytes()), "git_blob": "b" * 40}
        self.source = {
            "commit": "a" * 40, "branch": "experiments", "dirty": True,
            "staged_paths": [], "modified_paths": [], "untracked_paths": sorted(entries),
            "files": files, "source_sha256": source_fingerprint("a" * 40, files),
        }

    def unpack(self):
        archive = self.root.parent / "source.zip"
        with patch("experiments.bundle.capture_source", return_value=self.source):
            build_bundle(self.root, archive)
        extracted = self.root.parent / "extracted"
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(extracted)
            proof = json.loads(zipped.read("source/SOURCE.json"))
            for name, digest in proof["archive_files_sha256"].items():
                self.assertEqual(hashlib.sha256(zipped.read("source/" + name)).hexdigest(), digest)
            self.assertFalse(any("/.git/" in name for name in zipped.namelist()))
        return extracted / "source", archive

    def test_gitless_distribution_preserves_source_and_prepares_results(self):
        root, _ = self.unpack()
        with patch("experiments.common._git", side_effect=AssertionError("Git must not be used")):
            captured = capture_source(root)
            self.assertEqual(captured["source_sha256"], self.source["source_sha256"])
            with patch("experiments.common.capture_environment", return_value={}):
                prepare_run(root / "configs/smoke.json", root / "results", "smoke-01", root)
            self.assertEqual(capture_source(root)["source_sha256"], captured["source_sha256"])

    def test_parameter_edits_and_outputs_do_not_change_code_but_execution_edits_do(self):
        root, _ = self.unpack()
        notebook_path = root / "notebooks/run.ipynb"
        notebook = read_json(notebook_path)
        notebook["cells"][0]["source"] = "RESUME=True"
        notebook["cells"][1]["outputs"] = [{"text": "1"}]
        atomic_json(notebook_path, notebook)
        self.assertEqual(capture_source(root)["source_sha256"], self.source["source_sha256"])
        notebook["cells"][1]["source"] = "print(2)"
        atomic_json(notebook_path, notebook)
        self.assertNotEqual(capture_source(root)["source_sha256"], self.source["source_sha256"])

    def test_changed_deleted_and_added_source_are_detected(self):
        root, _ = self.unpack()
        path = root / "experiments/new.py"
        path.write_text("x=1", encoding="utf-8")
        first = capture_source(root)
        self.assertNotEqual(first["source_sha256"], self.source["source_sha256"])
        (root / "experiments/__init__.py").unlink()
        self.assertIsNone(capture_source(root)["files"]["experiments/__init__.py"])

    def test_manifest_tampering_and_unexpected_distribution_files_are_rejected(self):
        root, archive = self.unpack()
        proof = read_json(root / "SOURCE.json")
        proof["source"]["commit"] = "c" * 40
        atomic_json(root / "SOURCE.json", proof)
        with self.assertRaises(ValueError):
            capture_source(root)
        with patch("experiments.bundle.capture_source", return_value=self.source), self.assertRaises(ValueError):
            build_bundle(self.root, archive)
        source = copy.deepcopy(self.source)
        source["files"]["private.env"] = {"sha256": "a" * 64, "git_blob": "b" * 40}
        with patch("experiments.bundle.capture_source", return_value=source), self.assertRaises(ValueError):
            build_bundle(self.root, self.root.parent / "bad.zip")


    def test_image_manifest_records_exact_source_without_git(self):
        manifest = write_image_manifest(self.root, commit="c" * 40)
        self.assertTrue(manifest.is_file())
        with patch("experiments.common._git", side_effect=AssertionError("Git must not be used")):
            captured = capture_source(self.root)
        self.assertEqual(captured["commit"], "c" * 40)
        self.assertEqual(captured["distribution"], "source_bundle")
        self.assertEqual(captured["source_sha256"], read_json(manifest)["source"]["source_sha256"])
        self.assertTrue(all(info["git_blob"] is None for info in captured["files"].values()))

    def test_image_manifest_preserves_bundle_and_rejects_wrong_commit(self):
        root, _ = self.unpack()
        write_image_manifest(root, commit="a" * 40)
        self.assertEqual(capture_source(root)["source_sha256"], self.source["source_sha256"])
        with self.assertRaises(ValueError):
            write_image_manifest(root, commit="c" * 40)
        with self.assertRaises(ValueError):
            write_image_manifest(root, commit="main")

    def test_image_manifest_rejects_unexpected_files(self):
        (self.root / "private.env").write_text("EXAMPLE=value", encoding="utf-8")
        with self.assertRaises(ValueError):
            write_image_manifest(self.root)


class PreflightTests(unittest.TestCase):
    def test_local_data_preflight_checks_real_imports_without_cuda(self):
        config = load_config(ROOT / "configs/smoke.json")
        report = check_environment(config, stages=["data"], gpu=False, plots=False)
        self.assertEqual(report["status"], "passed")
        self.assertFalse(report["gpu_requested"])
        self.assertFalse(any(row["name"] == "version:triton" for row in report["checks"]))

    def test_wrong_versions_and_import_failures_are_reported(self):
        import importlib
        original = importlib.metadata.version
        config = load_config(ROOT / "configs/smoke.json")
        with patch("experiments.preflight.importlib.metadata.version",
                   side_effect=lambda name: "0.0.0" if name == "numpy" else original(name)):
            report = check_environment(config, stages=["data"], gpu=False, plots=False)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(next(row for row in report["checks"] if row["name"] == "version:numpy")["status"], "failed")
        original_import = importlib.import_module
        def broken(name):
            if name == "datasets":
                raise ImportError("broken dependency")
            return original_import(name)
        with patch("experiments.preflight.importlib.import_module", side_effect=broken):
            report = check_environment(config, stages=["data"], gpu=False, plots=False)
        self.assertEqual(next(row for row in report["checks"] if row["name"] == "import:datasets")["status"], "failed")

    def test_energy_preflight_adds_matrices_and_requires_gpu(self):
        config = load_config(ROOT / "configs/smoke.json")
        report = check_environment(config, stages=["energy"], gpu=False, plots=False)
        self.assertEqual(report["status"], "failed")
        self.assertTrue(report["gpu_requested"])
        self.assertIn("matrices", report["stages"])


class LauncherTests(RunFixture):
    def worker(self, command, log):
        directory = Path(command[command.index("--run-dir") + 1])
        stage = command[command.index("--stage") + 1]
        config, manifest, _ = read_run(directory)
        entry = read_json(directory / "status.json")["stages"][stage]
        attempt = entry["attempts"][-1]
        artifact = directory / attempt["artifact_dir"]
        artifact.mkdir(parents=True)
        result = {
            "schema_version": 1, **result_identity(manifest), "stage": stage,
            "attempt": attempt["number"], "status": "complete", "artifacts": {},
        }
        original = fixture_corpus(config)
        tokens = torch.arange(9000, dtype=torch.long) % 32
        corpus = Corpus(tokens, {**original.metadata, "token_count": 9000, "token_sha256": hash_tokens(tokens)})
        if stage == "data":
            save_corpus(corpus, artifact / "corpus")
            result["artifacts"]["corpus"] = "corpus"
        elif stage in ("bf16", "int4"):
            speed, ppl = fixture_speed(config, manifest, corpus, stage), fixture_ppl(config, manifest, corpus, stage)
            ppl["is_full_wikitext2_test"] = config["profile"] == "full"
            if stage == "int4":
                conversion = fixture_conversion()
                speed["protocol"]["int4_conversion_sha256"] = canonical_hash(conversion)
                ppl["protocol"]["run"]["int4_conversion_sha256"] = canonical_hash(conversion)
                atomic_json(artifact / "conversion.json", conversion)
                atomic_json(artifact / "backend_check.json", {"status": "complete", "run_fingerprint": manifest["run_fingerprint"]})
                result["artifacts"].update(conversion="conversion.json", backend_check="backend_check.json")
            atomic_json(artifact / "model.json", speed)
            atomic_json(artifact / "ppl.json", ppl)
            atomic_json(artifact / "checkpoint.json", {})
            result["artifacts"].update(model="model.json", ppl="ppl.json", checkpoint="checkpoint.json")
        else:
            matrix = energy_fixtures.matrix_fixture(config, manifest["run_fingerprint"])
            if stage == "matrices":
                atomic_json(artifact / "matrix.json", matrix)
                atomic_json(artifact / "tuning.json", matrix["benchmark_report"])
                result["artifacts"].update(matrices="matrix.json", tuning="tuning.json")
            else:
                atomic_json(artifact / "energy.json", energy_fixtures.energy_fixture(config, matrix))
                result["artifacts"]["energy"] = "energy.json"
        _save_result(artifact, result)
        log.write_text("fixture worker", encoding="utf-8")
        return 0

    def invoke(self, *, status="passed", stages=None, full=False, smoke_run=None):
        config = ROOT / ("configs/full.json" if full else "configs/smoke.json")
        identifier = "full-run" if full else self.run.name
        with (
            patch("experiments.common.capture_source", return_value=self.source),
            patch("experiments.common.capture_environment", return_value=ENVIRONMENT),
            patch("experiments.workflow.capture_source", return_value=self.source),
            patch("experiments.workflow.capture_environment", return_value=ENVIRONMENT),
            patch("experiments.launch.check_environment", return_value={"status": status, "checks": []}),
            patch("experiments.workflow._run_child", side_effect=self.worker) as child,
        ):
            result = launch_run(config, self.root, identifier, stages=stages,
                                resume=not full, plots=False, smoke_run=smoke_run)
        return result, child

    def test_smoke_then_full_and_resume_share_one_source_and_complete_all_stages(self):
        smoke, child = self.invoke()
        self.assertEqual(smoke["exit_code"], 0)
        self.assertEqual(child.call_count, 5)
        self.assertEqual(smoke["status"], "complete")
        verify_archive(smoke["archive"])
        full, child = self.invoke(full=True, smoke_run=self.run)
        self.assertEqual(full["exit_code"], 0)
        self.assertEqual(full["status"], "complete")
        self.assertEqual(child.call_count, 5)
        verify_archive(full["archive"])
        resumed, child = self.invoke()
        self.assertEqual(resumed["exit_code"], 0)
        child.assert_not_called()
        self.assertNotEqual(smoke["archive"], resumed["archive"])

    def test_preflight_failure_and_missing_smoke_archive_without_starting_workers(self):
        result, child = self.invoke(status="failed")
        self.assertEqual(result["status"], "preflight_failed")
        self.assertEqual(result["exit_code"], 1)
        child.assert_not_called()
        verify_archive(result["archive"])
        result, child = self.invoke(full=True)
        self.assertEqual(result["status"], "preflight_failed")
        child.assert_not_called()
        verify_archive(result["archive"])

    def test_failed_or_changed_smoke_blocks_full(self):
        self.invoke()
        state = read_json(self.run / "status.json")
        state["stages"]["int4"]["status"] = "failed"
        state["status"] = "failed"
        atomic_json(self.run / "status.json", state)
        result, child = self.invoke(full=True, smoke_run=self.run)
        self.assertEqual(result["exit_code"], 1)
        child.assert_not_called()

    def test_plot_failure_falls_back_to_labelled_raw_archive(self):
        with patch("experiments.launch.archive_run", side_effect=RuntimeError("plot failed")):
            result, _ = self.invoke(stages=["data"])
        self.assertEqual(result["exit_code"], 1)
        self.assertEqual(result["archive_kind"], "diagnostic_only")
        manifest = verify_archive(result["archive"])
        self.assertEqual(manifest["validation"], "diagnostic_only")

    def test_interruption_still_produces_an_archive(self):
        with patch("experiments.launch.execute_run", side_effect=KeyboardInterrupt):
            result, child = self.invoke(stages=["data"])
        self.assertEqual(result["exit_code"], 130)
        self.assertEqual(result["status"], "interrupted")
        child.assert_not_called()
        verify_archive(result["archive"])

    def test_corrupted_artifacts_are_retained_only_as_unvalidated_diagnostics(self):
        self.invoke(stages=["data"])
        state = read_json(self.run / "status.json")
        artifact = self.run / state["stages"]["data"]["attempts"][-1]["artifact_dir"]
        (artifact / "corpus/corpus.json").write_text("{}", encoding="utf-8")
        result, child = self.invoke(stages=["data"])
        self.assertEqual(result["exit_code"], 1)
        child.assert_not_called()
        self.assertEqual(verify_archive(result["archive"])["validation"], "diagnostic_only")


if __name__ == "__main__":
    unittest.main()

