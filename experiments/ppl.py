"""Sliding-window perplexity with exact target coverage and resumable NLL."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .common import atomic_json, canonical_hash
from .data import Corpus, hash_tokens

EVALUATOR_VERSION = 1


@dataclass(frozen=True)
class ScoreWindow:
    begin: int
    end: int
    first_target: int

    @property
    def target_count(self) -> int:
        return self.end - self.first_target


def _positive_integer(value: int, name: str, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def score_windows(token_count: int, context: int, stride: int) -> list[ScoreWindow]:
    _positive_integer(token_count, "token_count", 2)
    _positive_integer(context, "context", 2)
    _positive_integer(stride, "stride")
    if stride >= context:
        raise ValueError("stride must be smaller than context")
    windows, next_target, begin = [], 1, 0
    while next_target < token_count:
        end = min(begin + context, token_count)
        first_target = max(next_target, begin + 1)
        if first_target >= end:
            raise ValueError("Window contains no new targets")
        windows.append(ScoreWindow(begin, end, first_target))
        next_target, begin = end, begin + stride
    return windows


@torch.inference_mode()
def window_nll(
    model, input_ids: torch.Tensor, first_local_target: int, loss_chunk_size: int = 64,
) -> tuple[float, int]:
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.dtype != torch.long:
        raise ValueError("input_ids must be an int64 tensor of shape [1, length]")
    _positive_integer(first_local_target, "first_local_target")
    _positive_integer(loss_chunk_size, "loss_chunk_size")
    if first_local_target >= input_ids.shape[1]:
        raise ValueError("Window contains no new targets")
    outputs = model(input_ids=input_ids, use_cache=False, return_dict=True)
    logits = outputs.logits
    if logits.ndim != 3 or logits.shape[:2] != input_ids.shape or logits.shape[-1] < 1:
        raise ValueError("Model must return full logits with shape [1, length, vocabulary]")
    # Target at position j is predicted by logits at position j - 1.
    targets = input_ids[0, first_local_target:]
    predictions = logits[0, first_local_target - 1:-1]
    parts = []
    for offset in range(0, targets.numel(), loss_chunk_size):
        loss = F.cross_entropy(
            predictions[offset:offset + loss_chunk_size].float(),
            targets[offset:offset + loss_chunk_size], reduction="none",
        )
        parts.append(float(loss.sum(dtype=torch.float64).item()))
    total = math.fsum(parts)
    if not math.isfinite(total) or total < 0:
        raise ValueError("Model produced a nonfinite or negative NLL")
    return total, targets.numel()


def _nonnegative_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _load_checkpoint(path: Path, signature: dict, windows: list[ScoreWindow]) -> dict:
    state = {
        "schema_version": EVALUATOR_VERSION, "fingerprint": canonical_hash(signature),
        "protocol": signature, "next_window": 0, "sum_nll": 0.0,
        "num_scored_tokens": 0, "compute_and_loss_seconds": 0.0, "windows": [],
    }
    if not path.exists():
        return state
    saved = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(saved, dict) or saved.keys() != state.keys():
        raise ValueError("Invalid PPL checkpoint fields")
    if (
        type(saved["schema_version"]) is not int or saved["schema_version"] != EVALUATOR_VERSION
        or saved["fingerprint"] != state["fingerprint"] or saved["protocol"] != signature
    ):
        raise ValueError("PPL checkpoint belongs to a different protocol, source, backend, or corpus")
    cursor, records = saved["next_window"], saved["windows"]
    if (
        type(cursor) is not int or not 0 <= cursor <= len(windows)
        or not isinstance(records, list) or len(records) != cursor
    ):
        raise ValueError("Invalid PPL checkpoint cursor")
    for index, record in enumerate(records):
        window = windows[index]
        expected = {
            "index": index, "begin": window.begin, "end": window.end,
            "first_target": window.first_target, "num_scored_tokens": window.target_count,
        }
        if (
            not isinstance(record, dict)
            or record.keys() != expected.keys() | {"sum_nll", "compute_and_loss_seconds"}
            or any(type(record[key]) is not int or record[key] != value for key, value in expected.items())
            or not _nonnegative_number(record["sum_nll"])
            or not _nonnegative_number(record["compute_and_loss_seconds"])
        ):
            raise ValueError("Invalid PPL checkpoint window record")
    expected_count = sum(window.target_count for window in windows[:cursor])
    if (
        type(saved["num_scored_tokens"]) is not int or saved["num_scored_tokens"] != expected_count
        or not _nonnegative_number(saved["sum_nll"])
        or saved["sum_nll"] != math.fsum(record["sum_nll"] for record in records)
        or not _nonnegative_number(saved["compute_and_loss_seconds"])
        or saved["compute_and_loss_seconds"] != math.fsum(record["compute_and_loss_seconds"] for record in records)
    ):
        raise ValueError("Invalid PPL checkpoint aggregates")
    return saved


def _model_device(model) -> torch.device:
    tensor = next(model.parameters(), None)
    if tensor is None:
        tensor = next(model.buffers(), None)
    return tensor.device if tensor is not None else torch.device("cpu")


@torch.inference_mode()
def evaluate_ppl(
    model, corpus: Corpus, *, context: int, stride: int,
    checkpoint_path: Path, protocol: dict, max_tokens: int | None = None,
    loss_chunk_size: int = 64, max_new_windows: int | None = None, progress: bool = True,
) -> dict:
    """The run fingerprint must identify the current code, configuration and environment.

    Backend names must describe the actual compute path. The caller loads and
    converts the model before evaluation; this function never selects a fallback.
    """
    corpus.validate()
    if max_tokens is not None:
        _positive_integer(max_tokens, "max_tokens", 2)
    if max_new_windows is not None:
        _positive_integer(max_new_windows, "max_new_windows")
    _positive_integer(loss_chunk_size, "loss_chunk_size")
    if (
        not isinstance(protocol, dict)
        or not isinstance(protocol.get("run_fingerprint"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", protocol["run_fingerprint"])
        or protocol.get("variant") not in ("bf16", "int4", "reference")
        or not isinstance(protocol.get("backend"), str) or not protocol["backend"].strip()
    ):
        raise ValueError("protocol requires run_fingerprint, variant and an explicit backend")
    tokens = corpus.tokens if max_tokens is None else corpus.tokens[:max_tokens]
    windows = score_windows(tokens.numel(), context, stride)
    device = _model_device(model)
    dtypes = sorted({str(tensor.dtype) for tensor in model.parameters()})
    signature = {
        "evaluator_version": EVALUATOR_VERSION,
        "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "run": protocol, "corpus": corpus.metadata,
        "token_sha256": hash_tokens(tokens), "token_count": tokens.numel(),
        "context": context, "stride": stride, "max_tokens": max_tokens,
        "loss_chunk_size": loss_chunk_size,
        "model_class": f"{type(model).__module__}.{type(model).__qualname__}",
        "parameter_dtypes": dtypes, "device": str(device), "torch": str(torch.__version__),
        "use_cache": False, "batch_size": 1,
    }
    path = Path(checkpoint_path)
    state = _load_checkpoint(path, signature, windows)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    initial_cursor = state["next_window"]
    for index in range(initial_cursor, len(windows)):
        if max_new_windows is not None and index - initial_cursor >= max_new_windows:
            break
        window = windows[index]
        ids = tokens[window.begin:window.end].unsqueeze(0).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        nll, count = window_nll(
            model, ids, window.first_target - window.begin, loss_chunk_size,
        )
        elapsed = time.perf_counter() - started
        del ids
        if count != window.target_count:
            raise ValueError("Scored token count does not match the window")
        state["windows"].append({
            "index": index, "begin": window.begin, "end": window.end,
            "first_target": window.first_target, "sum_nll": nll,
            "num_scored_tokens": count, "compute_and_loss_seconds": elapsed,
        })
        state["next_window"] = index + 1
        state["sum_nll"] = math.fsum(record["sum_nll"] for record in state["windows"])
        state["num_scored_tokens"] += count
        state["compute_and_loss_seconds"] = math.fsum(
            record["compute_and_loss_seconds"] for record in state["windows"]
        )
        atomic_json(path, state)
        if progress and ((index + 1) % 10 == 0 or index + 1 == len(windows)):
            print(f"PPL: {index + 1}/{len(windows)}, targets={state['num_scored_tokens']}", flush=True)

    complete = state["next_window"] == len(windows)
    if complete and state["num_scored_tokens"] != tokens.numel() - 1:
        raise ValueError("Completed PPL must score every target exactly once")
    mean_nll = state["sum_nll"] / state["num_scored_tokens"] if state["num_scored_tokens"] else None
    overflow = False
    try:
        ppl = math.exp(mean_nll) if mean_nll is not None else None
    except OverflowError:
        ppl, overflow = None, True
    source = corpus.metadata["source"]
    is_wikitext = (
        source.get("kind") == "wikitext" and source.get("config") == "wikitext-2-raw-v1"
        and source.get("split") == "test"
    )
    return {
        **state, "status": "complete" if complete else "partial",
        "mean_nll": mean_nll, "ppl": ppl, "ppl_overflow": overflow,
        "completed_selected_corpus": complete,
        "is_full_wikitext2_test": complete and is_wikitext and tokens.numel() == corpus.tokens.numel(),
        "selected_token_count": tokens.numel(), "full_corpus_token_count": corpus.tokens.numel(),
        "expected_num_scored_tokens": tokens.numel() - 1, "total_windows": len(windows),
    }
