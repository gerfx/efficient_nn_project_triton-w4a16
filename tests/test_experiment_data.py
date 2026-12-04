"""Checks for stable preprocessing and corpus serialization."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from experiments.common import load_config
from experiments.data import Corpus, hash_tokens, load_corpus, load_wikitext, save_corpus, tokenize_rows

ROOT = Path(__file__).resolve().parents[1]


class CharacterTokenizer:
    bos_token_id = 1

    def __init__(self):
        self.last_call = None

    def __call__(self, text, **kwargs):
        self.last_call = (text, kwargs)
        return {"input_ids": [ord(char) + 2 for char in text]}


class CorpusTests(unittest.TestCase):
    def test_preprocessing_preserves_empty_rows_and_prepends_one_bos(self):
        tokenizer = CharacterTokenizer()
        corpus = tokenize_rows(["ab", "", "cd"], tokenizer)
        text, kwargs = tokenizer.last_call
        self.assertEqual(text, "ab\n\n\n\ncd")
        self.assertEqual(kwargs, {"add_special_tokens": False, "truncation": False, "verbose": False})
        self.assertEqual(corpus.tokens.tolist(), [1] + [ord(char) + 2 for char in text])
        self.assertEqual(corpus.metadata["text_sha256"], hashlib.sha256(text.encode()).hexdigest())
        self.assertEqual(corpus.metadata["row_count"], 3)
        self.assertEqual(corpus.metadata["source"]["kind"], "unspecified")
        corpus.validate()

    def test_missing_bos_does_not_add_a_token(self):
        tokenizer = CharacterTokenizer()
        tokenizer.bos_token_id = None
        corpus = tokenize_rows(["ab"], tokenizer)
        self.assertEqual(corpus.tokens.tolist(), [99, 100])
        self.assertFalse(corpus.metadata["preprocessing"]["bos_prepended"])

    def test_storage_round_trip_and_overwrite_protection(self):
        corpus = tokenize_rows(["abc"], CharacterTokenizer())
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "data"
            save_corpus(corpus, output)
            restored = load_corpus(output)
            self.assertTrue(torch.equal(corpus.tokens, restored.tokens))
            self.assertEqual(corpus.metadata, restored.metadata)
            with self.assertRaises(FileExistsError):
                save_corpus(corpus, output)

    def test_tampered_tokens_and_metadata_are_rejected(self):
        corpus = tokenize_rows(["abc"], CharacterTokenizer())
        altered = corpus.tokens.clone()
        altered[1] += 1
        with self.assertRaisesRegex(ValueError, "hash"):
            Corpus(altered, corpus.metadata).validate()
        with self.assertRaisesRegex(ValueError, "count"):
            Corpus(corpus.tokens, dict(corpus.metadata, token_count=999)).validate()

    def test_corrupted_saved_tokens_are_rejected(self):
        corpus = tokenize_rows(["abc"], CharacterTokenizer())
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "data"
            save_corpus(corpus, output)
            torch.save(corpus.tokens + 1, output / "tokens.pt")
            with self.assertRaisesRegex(ValueError, "hash"):
                load_corpus(output)

    def test_invalid_token_shapes_and_ids_are_rejected(self):
        for tokens in (
            torch.tensor([1]), torch.tensor([1.0, 2.0]),
            torch.tensor([[1, 2]]), torch.tensor([-1, 2]),
        ):
            with self.subTest(tokens=tokens), self.assertRaises(ValueError):
                hash_tokens(tokens)

    def test_cache_from_different_revision_is_rejected(self):
        class TextDataset(dict):
            _fingerprint = "other-dataset"
            cache_files = [{"filename": str(ROOT / "cache" / ("0" * 40) / "test.arrow")}]

        config = load_config(ROOT / "configs" / "smoke.json")
        with (
            patch("transformers.AutoTokenizer.from_pretrained", return_value=CharacterTokenizer()),
            patch("datasets.load_dataset", return_value=TextDataset(text=["abc"])),
            self.assertRaisesRegex(ValueError, "revision"),
        ):
            load_wikitext(config, local_files_only=True)

    def test_loader_passes_pinned_revisions_and_local_only(self):
        class TextDataset(dict):
            _fingerprint = "test-dataset"

        config = load_config(ROOT / "configs" / "smoke.json")
        data = TextDataset(text=["abc", "def"])
        data.cache_files = [{"filename": str(ROOT / "cache" / config["dataset"]["revision"] / "test.arrow")}]
        with (
            patch("transformers.AutoTokenizer.from_pretrained", return_value=CharacterTokenizer()) as tokenizer,
            patch("datasets.load_dataset", return_value=data) as dataset,
        ):
            corpus = load_wikitext(config, local_files_only=True)
        self.assertEqual(tokenizer.call_args.kwargs["revision"], config["model"]["revision"])
        self.assertIs(tokenizer.call_args.kwargs["local_files_only"], True)
        self.assertEqual(dataset.call_args.kwargs["revision"], config["dataset"]["revision"])
        self.assertEqual(dataset.call_args.kwargs["split"], "test")
        self.assertIs(dataset.call_args.kwargs["download_config"].local_files_only, True)
        self.assertEqual(corpus.metadata["source"]["dataset_fingerprint"], "test-dataset")


if __name__ == "__main__":
    unittest.main()
