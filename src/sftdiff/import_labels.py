"""Import unshifted causal-LM labels captured from a user's data collator."""

import hashlib
import json
from pathlib import Path


def _row_id(value):
    if type(value) not in (str, int):
        raise ValueError("each external label row requires a string or integer id")
    return str(value)


def apply_labels(encoded, filepath):
    """Validate the complete JSONL export before changing any encoded conversation.

    Each record contains id, input_ids and labels. The recorded input must exactly
    match the retained, unpadded token IDs. Labels are the input ID at that
    position or -100, including position zero before the causal shift.
    """
    path = Path(filepath)
    wanted = {}
    for row in encoded:
        rid = _row_id(row["id"])
        if rid in wanted:
            raise ValueError(f"duplicate encoded row id {rid!r}")
        wanted[rid] = row
    if not wanted:
        raise ValueError("no encoded rows to match against external labels")

    pending = {}
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            digest.update(raw)
            try:
                line = raw.decode("utf-8-sig" if line_number == 1 else "utf-8")
                if not line.strip():
                    continue
                record = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid UTF-8 JSONL on line {line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"expected an object on external label line {line_number}")
            rid = _row_id(record.get("id"))
            if rid not in wanted:
                raise ValueError(f"unknown external label row id {rid!r} on line {line_number}")
            if rid in pending:
                raise ValueError(f"duplicate external label row id {rid!r} on line {line_number}")
            ids, labels = record.get("input_ids"), record.get("labels")
            expected = wanted[rid]["input_ids"]
            if not isinstance(ids, list) or any(type(t) is not int for t in ids):
                raise ValueError(f"{rid}: input_ids must be an array of integers")
            if len(ids) != len(expected):
                raise ValueError(f"{rid}: input_ids length {len(ids)} does not match retained length {len(expected)}")
            for pos, (actual, original) in enumerate(zip(ids, expected)):
                if actual != original:
                    raise ValueError(f"{rid}: input_ids differ at position {pos} ({actual} vs {original})")
            if not isinstance(labels, list) or len(labels) != len(ids):
                raise ValueError(f"{rid}: labels must have exactly one entry per input_id")
            for pos, (target, original) in enumerate(zip(labels, ids)):
                if type(target) is not int or target not in (-100, original):
                    raise ValueError(f"{rid}: label at position {pos} must be -100 or its original input_id {original}")
            if "shift_labels" in record:
                shifted = record["shift_labels"]
                if (not isinstance(shifted, list) or any(type(v) is not int for v in shifted)
                        or shifted != labels[1:] + [-100]):
                    raise ValueError(f"{rid}: shift_labels contradict ordinary one-token causal alignment")
            if "position_ids" in record:
                positions = record["position_ids"]
                if (not isinstance(positions, list) or any(type(v) is not int for v in positions)
                        or positions != list(range(len(ids)))):
                    raise ValueError(f"{rid}: position_ids must describe one unpacked sequence starting at zero")
            if "attention_mask" in record:
                mask = record["attention_mask"]
                if not isinstance(mask, list) or len(mask) != len(ids) or any(type(v) is not int or v != 1 for v in mask):
                    raise ValueError(f"{rid}: an exported attention_mask must be unpadded and contain only ones")
            pending[rid] = labels

    missing = wanted.keys() - pending.keys()
    if missing:
        raise ValueError(f"missing external label rows: {', '.join(sorted(missing)[:10])}")

    # Truncation preserves original keys and can remove tokens at either end.
    # The two token arrays may contain independent dictionaries after serialization.
    for rid, row in wanted.items():
        labels = pending[rid]
        row["labels"] = labels
        active = {token["key"]: label != -100 for token, label in zip(row["tokens"], labels)}
        for token in row["tokens"]:
            token["supervised"] = active[token["key"]]
        for token in row["all_tokens"]:
            if token["key"] in active:
                token["supervised"] = active[token["key"]]
    return {
        "source": "external_collator_labels", "file": path.name, "sha256": digest.hexdigest(),
        "rows": len(pending), "retained_tokens": sum(map(len, pending.values())),
        "unmasked_labels": sum(v != -100 for ys in pending.values() for v in ys),
        "causal_targets": sum(v != -100 for ys in pending.values() for v in ys[1:]),
    }
