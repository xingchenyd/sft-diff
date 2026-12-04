import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sftdiff.cli import main
from sftdiff.encoding import DEFAULTS, encode, load_tokenizer
from sftdiff.preflight import _html, preflight


class PreflightTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = load_tokenizer("tiny")
        cls.row = {"id": "clip", "messages": [
            {"role": "user", "content": "when"},
            {"role": "assistant", "content": "yes we can send the order"},
        ]}

    def inspect(self, config, labels=None):
        return preflight([self.row], self.tokenizer, {**DEFAULTS, **config}, labels)

    def test_right_truncation_and_clipped_text_location(self):
        report = self.inspect({"max_length": 2})
        row = report["rows"][0]
        self.assertEqual((row["valid_targets"], report["summary"]["zero_target_rows"]), (0, 1))
        self.assertEqual(row["assistant_targets_lost"], 7)
        self.assertEqual(row["assistant_eos"][0]["status"], "truncated")
        spans = next(x["spans"] for x in row["findings"] if x["kind"] == "truncated_assistant_content")
        self.assertEqual((spans[0]["message"], spans[0]["start"], spans[0]["snippet"]), (1, 0, "yes we can send the order"))

    def test_left_truncation_keeps_unpredictable_first_token(self):
        report = self.inspect({"max_length": 2, "truncation_side": "left"})
        row = report["rows"][0]
        self.assertEqual(row["valid_targets"], 1)
        self.assertEqual(row["assistant_targets_lost"], 6)
        self.assertEqual(row["truncated_assistant_content_tokens"], 5)
        eos_only = self.inspect({"max_length": 1, "truncation_side": "left"})["rows"][0]
        self.assertEqual(eos_only["assistant_eos"][0]["status"], "no_predecessor")
        self.assertEqual(eos_only["valid_targets"], 0)

    def test_external_clipped_labels_have_no_pretruncation_evidence(self):
        cfg = {**DEFAULTS, "max_length": 2, "truncation_side": "left"}
        sequence = encode(self.row, self.tokenizer, cfg)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture.jsonl"
            path.write_text(json.dumps({"id": "clip", "input_ids": sequence["input_ids"],
                                      "labels": [sequence["input_ids"][0], -100]}), encoding="utf-8")
            report = self.inspect(cfg, path)
        self.assertEqual(report["rows"][0]["valid_targets"], 0)
        self.assertEqual(report["rows"][0]["assistant_eos"][0]["status"], "masked")
        self.assertIsNone(report["rows"][0]["assistant_targets_lost"])
        self.assertIsNone(report["summary"]["assistant_targets_lost"])
        self.assertEqual(report["summary"]["unknown_pretruncation_label_rows"], 1)

    def test_prompt_targets_and_unobservable_termination_are_distinct(self):
        self.assertEqual(self.inspect({"mask": "all"})["summary"]["supervised_prompt_targets"], 1)
        observed = self.inspect({"mask": "assistant_content"})
        self.assertEqual(observed["summary"]["masked_assistant_eos"], 1)
        template = "{% for m in messages %}{{ m.role + ' ' + m.content + ' [stop]' }}{% endfor %}"
        unobserved = self.inspect({"template": template})
        self.assertEqual(unobserved["rows"][0]["assistant_eos"][0]["status"], "unobserved")
        self.assertEqual(unobserved["summary"]["masked_assistant_eos"], 0)

    def test_mixed_target_keeps_position_and_uncertain_role(self):
        row = {"id": "mixed", "messages": [{"role": "user", "content": "when"}]}
        cfg = {**DEFAULTS, "mask": "all", "template": "BOS P{{messages[0].content}} END"}
        report = preflight([row], self.tokenizer, cfg)
        self.assertEqual(report["summary"]["supervised_prompt_targets"], 0)
        self.assertEqual(report["summary"]["unattributed_mixed_targets"], 1)
        issue = next(x for x in report["rows"][0]["findings"] if x["kind"] == "mixed_target")
        span, = issue["spans"]
        self.assertEqual((span["first_position"], span["snippet"], span["message"]), (1, "Pwhen", None))
        self.assertIn("Counts for individual roles exclude these tokens", _html(report))
        clipped = preflight([row], self.tokenizer, {**cfg, "max_length": 1})
        self.assertEqual((clipped["summary"]["truncated_mixed_tokens"],
                          clipped["summary"]["unattributed_mixed_targets"]), (1, 0))

    def test_one_shot_iterator_preserves_rows_and_label_identity(self):
        rows = [dict(self.row, id=f"row{i}") for i in range(4)]
        encoded = [encode(row, self.tokenizer, DEFAULTS) for row in rows]
        with tempfile.TemporaryDirectory() as tmp:
            export = Path(tmp) / "labels.jsonl"
            export.write_text("".join(json.dumps({"id": seq["id"], "input_ids": seq["input_ids"],
                                                   "labels": seq["labels"]}) + "\n" for seq in encoded), encoding="utf-8")
            for labels in (None, export):
                with self.subTest(external=labels is not None):
                    report = preflight(iter(rows), self.tokenizer, DEFAULTS, labels)
                    self.assertEqual([r["id"] for r in report["rows"]], [r["id"] for r in rows])
                    self.assertEqual(report["rows"], preflight(rows, self.tokenizer, DEFAULTS, labels)["rows"])

    def test_cli_writes_offline_outputs_without_constructing_a_model(self):
        with tempfile.TemporaryDirectory() as tmp, patch("sftdiff.cli.load_model", side_effect=AssertionError):
            folder = Path(tmp)
            cfg = folder / "config.json"
            cfg.write_text('{"mask":"all"}', encoding="utf-8")
            data = folder / "data.jsonl"
            data.write_text(json.dumps({"id": "<unsafe>", "messages": [{"role": "user", "content": "<script>"}]}), encoding="utf-8")
            self.assertEqual(main(["preflight", "--data", str(data), "--model", "tiny", "--config", str(cfg), "--out", tmp]), 0)
            report = json.loads((folder / "preflight.json").read_text(encoding="utf-8"))
            page = (folder / "preflight.html").read_text(encoding="utf-8")
            self.assertEqual(report["evidence"], "tokenizer_labels")
            self.assertEqual(report["summary"]["supervised_prompt_targets"], 1)
            self.assertIn("&lt;script&gt;", page)
            self.assertNotIn("<unsafe>", page)
