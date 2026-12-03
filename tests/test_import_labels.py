import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from sftdiff.import_labels import apply_labels


def row(rid, ids):
    removed = {"key": f"{rid}/0", "token_id": 99, "retained": False, "supervised": True}
    kept = [{"key": f"{rid}/{i+1}", "token_id": tid, "retained": True, "supervised": True}
            for i, tid in enumerate(ids)]
    return {"id": rid, "input_ids": ids, "labels": list(ids), "tokens": kept,
            "all_tokens": [removed, *copy.deepcopy(kept)]}


class ExternalLabelsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "labels.jsonl"
        self.encoded = [row("1", [4, 8, 8]), row("b", [2, 5])]
        self.rows = [
            {"id": 1, "input_ids": [4, 8, 8], "labels": [4, -100, 8]},
            {"id": "b", "input_ids": [2, 5], "labels": [-100, 5]},
        ]

    def write(self, rows):
        data = ("\n" + "\r\n".join(json.dumps(x) for x in rows) + "\r\n").encode("utf-8-sig")
        self.path.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    def test_updates_both_token_views_by_id_and_preserves_truncation(self):
        self.rows[0].update(shift_labels=[-100, 8, -100], position_ids=[0, 1, 2], attention_mask=[1, 1, 1])
        sha = self.write(reversed(self.rows))
        info = apply_labels(self.encoded, str(self.path))
        self.assertEqual(info["sha256"], sha)
        self.assertEqual((info["rows"], info["retained_tokens"], info["unmasked_labels"], info["causal_targets"]),
                         (2, 5, 3, 2))
        first = self.encoded[0]
        self.assertEqual(first["labels"], [4, -100, 8])
        self.assertEqual([t["supervised"] for t in first["tokens"]], [True, False, True])
        self.assertEqual([t["supervised"] for t in first["all_tokens"]], [True, True, False, True])

    def test_rejects_row_and_token_mismatches_without_partial_mutation(self):
        a, b = self.rows
        invalid = [
            ([a], "missing"), ([a, a, b], "duplicate"), ([a, {**b, "id": "other"}], "unknown"),
            ([a, {**b, "labels": [5, -100]}], "position 0"),
            ([a, {**b, "input_ids": [2, 4]}], "position 1"),
            ([a, {**b, "input_ids": [2, 5, 0]}], "length"),
            ([a, {**b, "input_ids": [True, 5]}], "integers"),
            ([a, {**b, "labels": [False, 5]}], "position 0"),
            ([a, {**b, "labels": [5]}], "one entry"),
            ([a, {**b, "attention_mask": [1, 0]}], "unpadded"),
            ([a, {**b, "shift_labels": [-100, -100]}], "causal alignment"),
            ([a, {**b, "position_ids": [0, 0]}], "unpacked sequence"),
            ([a, {"id": "b"}], "array"),
        ]
        previous = copy.deepcopy(self.encoded)
        for bad, reason in invalid:
            with self.subTest(reason=reason):
                self.write(bad)
                with self.assertRaisesRegex(ValueError, reason):
                    apply_labels(self.encoded, self.path)
                self.assertEqual(self.encoded, previous)

    def test_invalid_json_in_later_line_is_non_mutating(self):
        self.write(self.rows)
        with self.path.open("ab") as stream:
            stream.write(b"{bad json}\n")
        previous = copy.deepcopy(self.encoded)
        with self.assertRaisesRegex(ValueError, "line 4"):
            apply_labels(self.encoded, self.path)
        self.assertEqual(self.encoded, previous)
