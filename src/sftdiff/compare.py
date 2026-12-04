"""Join observed gradients by source span and classify the earliest visible difference."""
from collections import Counter
import math

from .encoding import encode
from .measure import measure


def run_side(rows, tokenizer, model, config, labels_file=None):
    encoded = [encode(row, tokenizer, config) for row in rows]
    imported = None
    if labels_file is not None:
        from .import_labels import apply_labels
        imported = apply_labels(encoded, labels_file)
    side = measure(encoded, model, config)
    side["imported_labels"] = imported
    for original, result in zip(encoded, side["rows"]):
        observed = {t["key"]: t for t in result["tokens"]}
        result["tokens"] = [
            {**token, "status": observed[token["key"]]["status"],
             "measured_weight": observed[token["key"]]["measured_weight"]}
            if token["key"] in observed else
            {**token, "status": "truncated", "measured_weight": None}
            for token in original["all_tokens"]
        ]
    return side


def difference(before, after, atol, rtol=1e-5):
    if before is None or after is None:
        return "render/tokenize"
    if before["retained"] != after["retained"]:
        return "truncate"
    if not before["retained"]:
        return "unchanged"
    # The first retained label is dropped by the causal shift, including
    # after left truncation (where its original position can be nonzero).
    if before["status"] == after["status"] == "no_predecessor":
        return "label_only" if before["supervised"] != after["supervised"] else "unchanged"
    if before["supervised"] != after["supervised"]:
        return "supervision"
    if (before["status"] == "no_predecessor") != (after["status"] == "no_predecessor"):
        return "causal_shift"
    if not before["supervised"] and before["status"] in {"masked", "no_targets"} and after["status"] in {"masked", "no_targets"}:
        return "unchanged"
    a, b = before["measured_weight"], after["measured_weight"]
    if a is None or b is None:
        return "unresolved"
    return "unchanged" if math.isclose(a, b, abs_tol=atol, rel_tol=rtol) else "weight"


def compare_sides(rows, a, b, atol=0.0, rtol=1e-5):
    if any(not math.isfinite(v) or v < 0 for v in (atol, rtol)):
        raise ValueError("Comparison tolerances must be finite and nonnegative")
    if len(rows) != len(a["rows"]) or len(rows) != len(b["rows"]):
        raise ValueError("Side lengths do not match source rows")
    summary = Counter()
    diffs, changed_rows, unresolved_rows, max_delta = [], 0, 0, 0.0
    for row, left, right in zip(rows, a["rows"], b["rows"]):
        if row["id"] != left["id"] or row["id"] != right["id"]:
            raise ValueError("Side row IDs do not match")
        aa = {t["key"]: t for t in left["tokens"]}
        bb = {t["key"]: t for t in right["tokens"]}
        changes = []
        label_only = []
        row_changed = row_unresolved = False
        for key in dict.fromkeys([*aa, *bb]):
            old, new = aa.get(key), bb.get(key)
            kind = difference(old, new, atol, rtol)
            summary[kind] += 1
            if old and new and old["measured_weight"] is not None and new["measured_weight"] is not None:
                max_delta = max(max_delta, abs(old["measured_weight"] - new["measured_weight"]))
            if kind == "label_only":
                label_only.append(dict(key=key, supervised_a=old["supervised"], supervised_b=new["supervised"]))
            elif kind != "unchanged":
                row_changed |= kind != "unresolved"
                row_unresolved |= kind == "unresolved"
                changes.append(dict(key=key, stage=kind))
        changed_rows += row_changed
        unresolved_rows += row_unresolved
        row_diff = dict(id=row["id"], changes=changes)
        if label_only:
            row_diff["label_only"] = label_only
        diffs.append(row_diff)
    return dict(row_count=len(rows), changed_rows=changed_rows, unresolved_rows=unresolved_rows,
                changed_tokens=sum(v for k, v in summary.items() if k not in {"unchanged", "unresolved", "label_only"}),
                label_only_tokens=summary["label_only"],
                max_abs_delta=max_delta, tolerance={"absolute":atol,"relative":rtol}, stages=dict(summary), rows=diffs)
