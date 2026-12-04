import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from sftdiff.cli import main
from sftdiff.encoding import encode, load_config, load_tokenizer


class EffectiveTargetTests(unittest.TestCase):
    def run_case(self, max_length, change_predictable_label=False):
        source = {"id": "short", "messages": [
            {"role": "user", "content": "confirm"},
            {"role": "assistant", "content": "yes"},
        ]}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / "data.jsonl"
            config = root / "config.json"
            data.write_text(json.dumps(source) + "\n", encoding="utf-8")
            config.write_text(json.dumps({"truncation_side": "left", "max_length": max_length}), encoding="utf-8")
            encoded = encode(source, load_tokenizer("tiny"), load_config(config))
            ids = encoded["input_ids"]
            labels = list(encoded["labels"])
            labels[0] = -100
            modified = list(labels)
            modified[0] = ids[0]
            if change_predictable_label:
                first_target = next(i for i in range(1, len(labels)) if labels[i] != -100)
                modified[first_target] = -100
            for filename, values in (("a.jsonl", labels), ("b.jsonl", modified)):
                row = {"id": source["id"], "input_ids": ids, "labels": values}
                (root / filename).write_text(json.dumps(row) + "\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                status = main(["compare", "--model", "tiny", "--data", str(data), "--threads", "1",
                               "--a", str(config), "--b", str(config), "--labels-a", str(root / "a.jsonl"),
                               "--labels-b", str(root / "b.jsonl"), "--out", str(root), "--fail-on-change"])
            report = json.loads((root / "report.json").read_text(encoding="utf-8"))
            html = (root / "report.html").read_text(encoding="utf-8")
        return status, report, html, encoded["tokens"][0]

    def test_unpredictable_label_only_passes_ci_and_remains_visible(self):
        for limit in (256, 5):
            with self.subTest(max_length=limit):
                status, report, html, first = self.run_case(limit)
                self.assertEqual(first["position"] > 0, limit == 5)
                self.assertEqual(status, 0)
                diff = report["diff"]
                self.assertEqual((diff["changed_rows"], diff["changed_tokens"], diff["unresolved_rows"]), (0, 0, 0))
                self.assertEqual(diff["label_only_tokens"], 1)
                self.assertEqual(diff["rows"][0]["changes"], [])
                self.assertEqual(diff["rows"][0]["label_only"], [
                    {"key": first["key"], "supervised_a": False, "supervised_b": True}])
                self.assertEqual(report["a"]["steps"][0]["loss"], report["b"]["steps"][0]["loss"])
                self.assertEqual(diff["max_abs_delta"], 0)
                self.assertIn("raw label -100", html)
                self.assertIn(f"raw label {first['token_id']}", html)
                self.assertIn("data-stage='label_only'", html)

    def test_predictable_label_in_same_conversation_still_fails_ci(self):
        status, report, _, _ = self.run_case(5, change_predictable_label=True)
        diff = report["diff"]
        self.assertEqual(status, 1)
        self.assertEqual(diff["stages"]["supervision"], 1)
        self.assertEqual(diff["stages"]["label_only"], 1)
        self.assertEqual(diff["changed_rows"], 1)
        self.assertEqual(diff["changed_tokens"], len(diff["rows"][0]["changes"]))
        self.assertEqual(diff["changed_tokens"], 2)  # Removed target and the reweighted remaining target.
