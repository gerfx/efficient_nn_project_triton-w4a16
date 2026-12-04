"""CPU-only checks for experiment configuration and run provenance."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.common import canonical_hash, load_config, prepare_run, validate_config

ROOT = Path(__file__).resolve().parents[1]


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(ROOT / "configs" / "smoke.json")

    def test_profiles_are_valid(self):
        full = load_config(ROOT / "configs" / "full.json")
        self.assertIsNone(full["ppl"]["max_tokens"])
        self.assertEqual(full["model_speed"]["sequence_lengths"], [128, 512, 2048])

    def test_unknown_and_missing_fields_are_rejected(self):
        for config in (dict(self.config, typo=True), {k: v for k, v in self.config.items() if k != "seed"}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                validate_config(config)

    def test_invalid_protocol_values_are_rejected(self):
        changes = (
            ("model", "revision", "main"), ("model", "use_cache", True),
            ("dataset", "add_special_tokens", True),
            ("ppl", "stride", 128), ("ppl", "max_tokens", None),
            ("model_speed", "repeats", True),
            ("model_speed", "sequence_lengths", [512, 128]),
            ("matmul", "smoke", False), ("energy", "seconds", float("nan")),
        )
        for group, key, value in changes:
            config = copy.deepcopy(self.config)
            config[group][key] = value
            with self.subTest(group=group, key=key), self.assertRaises(ValueError):
                validate_config(config)

    def test_batch_size_is_fixed_for_paired_model_measurements(self):
        for value in (0, 2, True):
            config = copy.deepcopy(self.config)
            config["batch_size"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_config(config)

    def test_full_profile_rejects_partial_ppl(self):
        config = load_config(ROOT / "configs" / "full.json")
        config["ppl"]["max_tokens"] = 8192
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_duplicate_json_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text('{"seed": 1, "seed": 2}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_config(path)

    def test_hash_ignores_key_order_and_detects_protocol_changes(self):
        reordered = dict(reversed(list(self.config.items())))
        self.assertEqual(canonical_hash(self.config), canonical_hash(reordered))
        changed = copy.deepcopy(self.config)
        changed["ppl"]["stride"] = 32
        self.assertNotEqual(canonical_hash(self.config), canonical_hash(changed))


class RunPreparationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.output_root = Path(self.directory.name)
        self.config_path = ROOT / "configs" / "smoke.json"

    def prepare(self, run_id="smoke-01", source_hash="source-a"):
        source = {"commit": "abc", "branch": "experiments", "dirty": True, "source_sha256": source_hash}
        with (
            patch("experiments.common.capture_source", return_value=source),
            patch("experiments.common.capture_environment", return_value={"python": "test", "packages": {}}),
        ):
            return prepare_run(self.config_path, self.output_root, run_id, ROOT)

    def test_manifest_identifies_protocol_and_uncommitted_source(self):
        output = self.prepare()
        manifest = json.loads((output / "manifest.json").read_text())
        config = json.loads((output / "config.json").read_text())
        environment = json.loads((output / "environment.json").read_text())
        self.assertEqual(manifest["config_sha256"], canonical_hash(config))
        self.assertEqual(manifest["environment_sha256"], canonical_hash(environment))
        self.assertTrue(manifest["source"]["dirty"])
        self.assertFalse(manifest["experiments_executed"])
        self.assertEqual(manifest["state"], "prepared")

    def test_existing_run_is_not_overwritten(self):
        output = self.prepare()
        manifest = (output / "manifest.json").read_bytes()
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(manifest, (output / "manifest.json").read_bytes())

    def test_source_changes_change_fingerprint(self):
        first = json.loads((self.prepare("first") / "manifest.json").read_text())
        second = json.loads((self.prepare("second", "source-b") / "manifest.json").read_text())
        self.assertNotEqual(first["run_fingerprint"], second["run_fingerprint"])

    def test_run_id_cannot_escape_output_root(self):
        for run_id in ("../outside", "..", "/absolute", "a/b", r"a\b"):
            with self.subTest(run_id=run_id), self.assertRaises(ValueError):
                self.prepare(run_id)


    def test_tuning_file_contents_are_part_of_environment_identity(self):
        import os
        from experiments.common import capture_environment

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tuning.json"
            path.write_text('{"cases": []}', encoding="utf-8")
            with patch.dict(os.environ, {"W4A16_TUNING_FILE": str(path)}):
                first = capture_environment()["w4a16_tuning"]
                path.write_text('{"cases": [1]}', encoding="utf-8")
                second = capture_environment()["w4a16_tuning"]
                self.assertEqual(first["path"], second["path"])
                self.assertNotEqual(first["sha256"], second["sha256"])
                path.unlink()
                with self.assertRaises(FileNotFoundError):
                    capture_environment()


if __name__ == "__main__":
    unittest.main()
