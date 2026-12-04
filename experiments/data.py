"""Pinned WikiText-2 preprocessing and reusable CPU token storage."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch

from .common import atomic_json, canonical_hash, validate_config

CORPUS_VERSION = 1


def hash_tokens(tokens: torch.Tensor) -> str:
    if (
        not isinstance(tokens, torch.Tensor) or tokens.ndim != 1
        or tokens.dtype != torch.long or tokens.device.type != "cpu"
        or tokens.layout != torch.strided or tokens.numel() < 2
    ):
        raise ValueError("tokens must be a one-dimensional CPU int64 tensor with at least two tokens")
    if torch.any(tokens < 0).item():
        raise ValueError("token IDs must be nonnegative")
    payload = tokens.contiguous().numpy().astype("<i8", copy=False).tobytes()
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class Corpus:
    tokens: torch.Tensor
    metadata: dict

    def validate(self) -> None:
        if not isinstance(self.metadata, dict) or not isinstance(self.tokens, torch.Tensor):
            raise ValueError("Corpus requires a token tensor and metadata object")
        if type(self.metadata.get("schema_version")) is not int or self.metadata["schema_version"] != CORPUS_VERSION:
            raise ValueError("Unsupported corpus schema")
        if type(self.metadata.get("token_count")) is not int or self.metadata["token_count"] != self.tokens.numel():
            raise ValueError("Corpus token count does not match its metadata")
        if self.metadata.get("token_sha256") != hash_tokens(self.tokens):
            raise ValueError("Corpus token hash does not match its metadata")
        for field in ("source", "tokenizer", "preprocessing"):
            if not isinstance(self.metadata.get(field), dict):
                raise ValueError(f"Corpus {field} metadata is missing")
        canonical_hash(self.metadata)


def tokenize_rows(
    rows: Iterable[str], tokenizer, *, source: dict | None = None,
    tokenizer_info: dict | None = None,
) -> Corpus:
    rows = list(rows)
    if not rows or any(not isinstance(row, str) for row in rows):
        raise ValueError("Corpus rows must be a nonempty collection of strings")
    text = "\n\n".join(rows)
    ids = tokenizer(
        text, add_special_tokens=False, truncation=False, verbose=False
    )["input_ids"]
    bos = tokenizer.bos_token_id
    if bos is not None:
        ids = [bos] + ids
    if any(type(token) is not int or token < 0 for token in ids):
        raise ValueError("Tokenizer must return nonnegative integer token IDs")
    tokens = torch.tensor(ids, dtype=torch.long)
    metadata = {
        "schema_version": CORPUS_VERSION,
        "source": source if source is not None else {"kind": "unspecified"},
        "tokenizer": {
            **(tokenizer_info or {}), "class": type(tokenizer).__name__,
            "bos_token_id": bos,
        },
        "preprocessing": {
            "join_separator": "\n\n", "add_special_tokens": False,
            "prepend_bos_if_available": True, "bos_prepended": bos is not None,
            "token_encoding": "int64_little_endian",
        },
        "row_count": len(rows),
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "token_count": tokens.numel(),
        "token_sha256": hash_tokens(tokens),
    }
    return Corpus(tokens, metadata)


def load_wikitext(config: dict, *, local_files_only: bool = False) -> Corpus:
    """Load tokenizer and test text; no model weights are loaded."""
    validate_config(config)
    from datasets import DownloadConfig, load_dataset
    from transformers import AutoTokenizer

    model, dataset = config["model"], config["dataset"]
    tokenizer = AutoTokenizer.from_pretrained(
        model["id"], revision=model["revision"], trust_remote_code=False,
        local_files_only=local_files_only,
    )
    data = load_dataset(
        dataset["id"], dataset["config"], split=dataset["split"],
        revision=dataset["revision"],
        download_config=DownloadConfig(local_files_only=local_files_only),
    )
    if not data.cache_files or any(
        dataset["revision"] not in Path(entry["filename"]).parts for entry in data.cache_files
    ):
        raise ValueError("Dataset cache does not match the pinned revision")
    return tokenize_rows(
        data["text"], tokenizer,
        source={
            "kind": "wikitext", "id": dataset["id"], "revision": dataset["revision"],
            "config": dataset["config"], "split": dataset["split"],
            "dataset_fingerprint": data._fingerprint,
        },
        tokenizer_info={"id": model["id"], "revision": model["revision"]},
    )


def save_corpus(corpus: Corpus, directory: Path) -> None:
    corpus.validate()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    temporary = directory / "tokens.pt.tmp"
    torch.save(corpus.tokens, temporary)
    temporary.replace(directory / "tokens.pt")
    atomic_json(directory / "corpus.json", corpus.metadata)


def load_corpus(directory: Path) -> Corpus:
    directory = Path(directory)
    tokens = torch.load(directory / "tokens.pt", map_location="cpu", weights_only=True)
    metadata = json.loads((directory / "corpus.json").read_text(encoding="utf-8"))
    corpus = Corpus(tokens, metadata)
    corpus.validate()
    return corpus
