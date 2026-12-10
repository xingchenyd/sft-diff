"""Multi-turn regression tests use only the in-memory tokenizer."""
import json
from pathlib import Path
import tempfile
import unittest

from sftdiff.encoding import DEFAULTS, encode, load_tokenizer, read_rows
from sftdiff.preflight import FINDINGS, _html, preflight


class ToolTurnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = load_tokenizer("tiny")
        cls.row = {"id": "dialog", "messages": [
            {"role": "user", "content": "when"},
            {"role": "assistant", "content": "<tool_call> confirm </tool_call>"},
            {"role": "tool", "content": "after lunch"},
            {"role": "assistant", "content": "yes we can"},
        ]}

    def check_mask(self, mask):
        seq = encode(self.row, self.tok, DEFAULTS)
        values = [label if mask(t) else -100 for t, label in zip(seq["tokens"], seq["labels"])]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "actual.jsonl"
            path.write_text(json.dumps({"id": seq["id"], "input_ids": seq["input_ids"],
                                        "labels": values}) + "\n", encoding="utf-8")
            return preflight([self.row], self.tok, DEFAULTS, path)["rows"][0]

    def test_correctly_masked_tool_is_clean_and_call_is_attributed(self):
        report = preflight([self.row], self.tok, DEFAULTS)
        self.assertEqual(report["rows"][0]["findings"], [])
        trace = encode(self.row, self.tok, DEFAULTS)
        marked = [(t.get("tool_kind"), t["supervised"]) for t in trace["tokens"] if t.get("tool_kind")]
        self.assertEqual(marked, [("call", True)] * 3 + [("response", False)] * 2)

    def test_tool_targets_are_distinct_from_prompt_and_assistant(self):
        report = preflight([self.row], self.tok, dict(DEFAULTS, mask="all"))
        self.assertEqual(report["summary"]["supervised_prompt_targets"], 1)
        self.assertEqual(report["summary"]["supervised_tool_response_targets"], 2)
        findings = {item["kind"]: item for item in report["rows"][0]["findings"]}
        self.assertEqual(findings["supervised_tool_response"]["spans"][0]["snippet"], "after lunch")
        self.assertIn(FINDINGS["supervised_tool_response"], _html(report))

    def test_inline_tool_response_does_not_absorb_surrounding_text(self):
        row = {"id": "blocks", "messages": [
            {"role": "user", "content": "when <tool_response> yes </tool_response> confirm"},
            {"role": "assistant", "content": "<tool_response> yes </tool_response>"}]}
        result = preflight([row], self.tok, dict(DEFAULTS, mask="all"))
        self.assertEqual(result["summary"]["supervised_tool_response_targets"], 3)

    def test_first_retained_tool_token_is_not_a_target(self):
        trace = encode(self.row, self.tok, DEFAULTS)
        start = next(t["position"] for t in trace["tokens"] if t["role"] == "tool")
        cfg = dict(DEFAULTS, mask="all", max_length=len(trace["tokens"]) - start, truncation_side="left")
        self.assertEqual(preflight([self.row], self.tok, cfg)["summary"]["supervised_tool_response_targets"], 1)

    def test_partial_turn_respects_export_correctly(self):
        row = self.check_mask(lambda t: t["message"] != 1)
        issues = {x["kind"]: x for x in row["findings"]}
        self.assertEqual(issues["partial_turn_loss"]["messages"], [1])
        self.assertEqual(issues["missing_turn_eos"]["messages"], [1])
        self.assertEqual(row["assistant_eos"][1]["status"], "target")

    def test_all_masked_is_not_partial(self):
        row = self.check_mask(lambda t: False)
        self.assertEqual(row["partial_turn_loss"], 0)
        self.assertEqual(row["valid_targets"], 0)
        self.assertEqual(row["missing_turn_eos"], 2)

    def test_masked_eos_with_body_is_not_partial(self):
        row = self.check_mask(lambda t: t["message"] != 3 or t["part"] != "eos")
        self.assertEqual(row["missing_turn_eos"], 1)
        self.assertEqual(row["partial_turn_loss"], 0)
        self.assertEqual(row["masked_assistant_eos"], 1)

    def test_truncation_does_not_invent_a_masked_turn(self):
        trace = encode(self.row, self.tok, DEFAULTS)
        end = next(t["position"] for t in trace["tokens"] if t["message"] == 3)
        for length, missing in ((end, 0), (end + 1, 1)):
            with self.subTest(length=length):
                row = preflight([self.row], self.tok, dict(DEFAULTS, max_length=length))["rows"][0]
                self.assertEqual((row["partial_turn_loss"], row["missing_turn_eos"]), (0, missing))

    def test_single_turn_uses_original_eos_warning(self):
        single = dict(self.row, messages=self.row["messages"][:2])
        row = preflight([single], self.tok, dict(DEFAULTS, mask="assistant_content"))["rows"][0]
        self.assertEqual([i["kind"] for i in row["findings"]], ["masked_assistant_eos"])

    def test_no_immediate_eos_is_recorded_as_unobserved(self):
        cfg = dict(DEFAULTS, template="{% for m in messages %}{{ m.role + ' ' + m.content + ' ' }}{% endfor %}")
        row = preflight([self.row], self.tok, cfg)["rows"][0]
        self.assertEqual(row["missing_turn_eos"], 2)
        self.assertEqual(row["unobserved_assistant_eos"], 2)
        self.assertEqual(row["masked_assistant_eos"], 0)

    def test_ignored_structured_call_cannot_silently_pass(self):
        source = {"id": "native", "messages": [{"role": "assistant", "content": None,
                  "tool_calls": [{"function": {"name": "schedule", "arguments": {}}}]}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calls.jsonl"
            path.write_text(json.dumps(source) + "\n", encoding="utf-8")
            row, = read_rows(path)
        with self.assertRaisesRegex(ValueError, "structured tool-call offsets"):
            encode(row, self.tok, DEFAULTS)

    def test_native_call_and_text_have_identical_targets(self):
        template = (
            "{% for m in messages %}{{ m.role + ' ' + m.content }}"
            "{% for call in m.tool_calls %}"
            "<tool_call>\n{\"name\": \"{{ call.function.name }}\", \"arguments\": "
            "{{ call.function.arguments|tojson }}}\n</tool_call>{% endfor %}<|im_end|>\n{% endfor %}"
        )
        native = {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "schedule", "arguments": {"day": "Monday"}}}]}
        text = {"role": "assistant", "content":
                '<tool_call>\n{"name": "schedule", "arguments": {"day": "Monday"}}\n</tool_call>'}
        traces = [encode({"id": "x", "messages": [msg]}, self.tok, dict(DEFAULTS, template=template))
                  for msg in (native, text)]
        self.assertEqual(traces[0]["labels"], traces[1]["labels"])
        self.assertTrue(any(t.get("tool_kind") == "call" and t["supervised"]
                            for t in traces[0]["tokens"]))
        self.assertEqual(traces[0]["tokens"][-1]["part"], "eos")
