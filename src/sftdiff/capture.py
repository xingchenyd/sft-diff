"""Capture an unpacked causal-LM collator's actual labels on a finite, single-process pass."""

import json
import os
import tempfile
import threading
from pathlib import Path

from .import_labels import _row_id


def _list(value):
    return value.tolist() if hasattr(value, "tolist") else value


def _integers(value, name, *, binary=False):
    value = _list(value)
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be one sequence")
    if binary:
        if any(type(v) not in (int, bool) or v not in (0, 1) for v in value):
            raise ValueError(f"{name} must be a binary attention mask")
    elif any(type(v) is not int for v in value):
        raise ValueError(f"{name} must contain integer token values")
    return list(value)


def _unpacked(item):
    if any(key in ("seq_lengths", "sequence_ids") or key.startswith("cu_seq") for key in item):
        raise ValueError("Packed examples require a separate sequence-boundary contract")


def _record(rid, expected, columns, index):
    ids = _integers(columns["input_ids"][index], "input_ids")
    labels = _integers(columns["labels"][index], "labels")
    mask = _integers(columns["attention_mask"][index], "attention_mask", binary=True)
    if len(labels) != len(ids) or len(mask) != len(ids) or 1 not in mask:
        raise ValueError(f"{rid}: inconsistent batch columns or entirely padded example")
    start = mask.index(1)
    stop = start + sum(mask)
    if (start and stop != len(mask)) or mask[start:stop] != [1] * (stop - start):
        raise ValueError(f"{rid}: expected contiguous tokens and padding on at most one side")
    if ids[start:stop] != expected:
        raise ValueError(f"{rid}: collator changed token IDs or row order")
    if any(label != -100 for flag, label in zip(mask, labels) if not flag):
        raise ValueError(f"{rid}: collator supervises padding; cannot export an unpadded row")
    if start and labels[start] != -100:
        raise ValueError(f"{rid}: first real label after left padding has a padded predecessor")
    if any(label not in (-100, token) for token, label in zip(ids[start:stop], labels[start:stop])):
        raise ValueError(f"{rid}: expected ordinary unshifted causal labels")
    if "position_ids" in columns:
        positions = _integers(columns["position_ids"][index], "position_ids")
        if len(positions) != len(ids) or positions[start:stop] != list(range(len(expected))):
            raise ValueError(f"{rid}: position_ids must describe one sequence starting at zero")
    if "shift_labels" in columns:
        targets = _integers(columns["shift_labels"][index], "shift_labels")
        if targets != labels[1:] + [-100]:
            raise ValueError(f"{rid}: shift_labels disagree with ordinary causal alignment")
    return {"id": rid, "input_ids": expected, "labels": labels[start:stop]}


class CollatorCapture:
    """Pass original features to a collator and export verified, unpadded JSONL labels.

    Use as a context manager in one process and thread, over a finite dataset of
    unpadded, unpacked features and stable IDs. Supply IDs alongside the normal
    features. The caller must establish that each feature is one conversation:
    concatenation without boundary metadata cannot be detected from IDs alone.
    On a successful pass the new destination is published in one operation.
    Existing destinations are never replaced. Use a fresh destination for each
    pass, or discard a failed capture and retry from the beginning.
    """

    def __init__(self, path):
        self.path = Path(path)
        self._stream = None
        self._owner = None
        self._seen = set()
        self._failed = False

    def __enter__(self):
        if self._owner is not None:
            raise RuntimeError("Use a new CollatorCapture for each pass")
        if self.path.exists():
            raise FileExistsError(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", prefix=".sft-labels-",
            dir=self.path.parent, delete=False,
        )
        self._owner = (os.getpid(), threading.get_ident())
        return self

    def _check_owner(self):
        if self._stream is None or self._owner != (os.getpid(), threading.get_ident()):
            raise RuntimeError("Capture needs its owning context, thread and process; use num_workers=0")

    def __call__(self, collator, features, *, row_ids):
        """Return the original batch object after checking its token/label evidence."""
        self._check_owner()
        if self._failed:
            raise RuntimeError("This capture failed; retry the entire pass with a new context")
        try:
            if isinstance(row_ids, (str, bytes)):
                raise ValueError("row_ids must be a sequence of stable example IDs")
            ids = [_row_id(value) for value in row_ids]
            if not ids or len(ids) != len(features):
                raise ValueError("Supply one stable row ID per feature")
            if len(set(ids)) != len(ids) or self._seen.intersection(ids):
                raise ValueError("Repeated row ID; capture a single pass over the dataset")
            inputs = []
            for rid, feature in zip(ids, features):
                _unpacked(feature)
                tokens = _integers(feature.get("input_ids"), "feature input_ids")
                if not tokens or any(t < 0 for t in tokens):
                    raise ValueError(f"{rid}: expected nonempty unpadded input_ids")
                if "attention_mask" in feature:
                    if _integers(feature["attention_mask"], "feature attention_mask", binary=True) != [1] * len(tokens):
                        raise ValueError(f"{rid}: supply the unpadded features before collation")
                if "position_ids" in feature and _integers(feature["position_ids"], "feature position_ids") != list(range(len(tokens))):
                    raise ValueError(f"{rid}: feature contains nonstandard or packed position_ids")
                inputs.append(tokens)
            if len({tuple(v) for v in inputs}) != len(inputs):
                raise ValueError("Identical token sequences in this batch make row identity ambiguous")

            batch = collator(features)
            _unpacked(batch)
            columns = {}
            for name in ("input_ids", "labels", "attention_mask", "position_ids", "shift_labels"):
                if name in batch:
                    column = _list(batch[name])
                    if not isinstance(column, (list, tuple)) or len(column) != len(ids):
                        raise ValueError(f"{name}: expected one unpacked batch row per feature")
                    columns[name] = column
            if not {"input_ids", "labels", "attention_mask"} <= columns.keys():
                raise ValueError("Collator must return input_ids, labels and a physical 2-D attention_mask")
            records = [_record(rid, tokens, columns, i) for i, (rid, tokens) in enumerate(zip(ids, inputs))]
            self._stream.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
            self._seen.update(ids)
            return batch
        except BaseException:
            self._failed = True
            raise

    def __exit__(self, exc_type, exc, traceback):
        self._check_owner()
        temporary = Path(self._stream.name)
        try:
            self._stream.close()
            if exc_type is None:
                if self._failed or not self._seen:
                    raise ValueError("No complete capture to publish")
                # A same-filesystem hard link publishes without replacing another writer.
                os.link(temporary, self.path)
        finally:
            self._stream = None
            temporary.unlink(missing_ok=True)
