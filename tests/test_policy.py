from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sftdiff.cli import main
from sftdiff.encoding import DEFAULTS, encode, load_tokenizer, read_rows
from sftdiff.policy import evaluate_policy, load_policy
from sftdiff.preflight import preflight


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
STRICT = EXAMPLES / "policy-assistant-only.json"
FINAL = EXAMPLES / "policy-last-turn.json"
DEMO = EXAMPLES / "preflight-demo.jsonl"
CLIPPED = EXAMPLES / "preflight-demo.json"
BASELINE = EXAMPLES / "baseline.json"


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = load_tokenizer("tiny")

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.output = self.folder / "out"
        self.policy = self.folder / "policy.json"

    def run_cli(self, *options, data=DEMO, config=CLIPPED):
        args = ["preflight", "--model", "tiny", "--data", str(data),
                "--config", str(config), "--out", str(self.output), *map(str, options)]
        with redirect_stdout(io.StringIO()), patch("sftdiff.cli.load_model", side_effect=AssertionError):
            code = main(args)
        return (code, json.loads((self.output / "preflight.json").read_text(encoding="utf-8")),
                (self.output / "preflight.html").read_text(encoding="utf-8"))

    def test_failed_policy_writes_both_reports_with_examples_and_digest(self):
        code, report, page = self.run_cli("--policy", STRICT, "--lengths", 32, 8, 12, 8)
        self.assertEqual(code, 1)
        gate = report["policy"]
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["sha256"], hashlib.sha256(STRICT.read_bytes()).hexdigest())
        failed = [item for item in gate["checks"] if not item["passed"]]
        self.assertEqual(failed, [dict(rule="max_zero_target_ratio", limit=0, actual=0.5,
                                     passed=False, example_ids=["long-request"])])
        self.assertEqual([(x["max_length"], x["valid_targets"], x["zero_target_ratio"])
                          for x in report["length_sweep"]], [(8, 2, .5), (12, 3, .5), (32, 11, 0)])
        for text in ("Policy failed", "max_zero_target_ratio", "long-request", "Length preview", "50.00%"):
            self.assertIn(text, page)

    def test_preview_does_not_gate_the_selected_config(self):
        code, report, page = self.run_cli("--policy", STRICT, "--lengths", 1, config=BASELINE)
        self.assertEqual((code, report["policy"]["passed"]), (0, True))
        self.assertEqual(report["length_sweep"][0]["zero_target_ratio"], 1)
        self.assertIn("Policy passed", page)
        self.assertIn("Configured length: 256", page)
        _, plain, _ = self.run_cli()
        self.assertNotIn("policy", plain)
        self.assertNotIn("length_sweep", plain)

    def test_inclusive_ratio_and_stricter_legacy_gate(self):
        self.policy.write_text('{"max_zero_target_ratio":0.5}', encoding="utf-8-sig")
        self.assertEqual(self.run_cli("--policy", self.policy)[0], 0)
        code, report, _ = self.run_cli("--policy", self.policy, "--fail-on-zero-targets")
        self.assertEqual(code, 1)
        self.assertTrue(report["policy"]["fail_on_zero_targets"])
        self.assertEqual(report["policy"]["checks"][0]["limit"], 0)

    def test_invalid_policy_cannot_silently_disable_a_rule(self):
        for raw in ["[]", "null", "{}", "{", '{"max_zero_targets_ratio":0}',
                    '{"max_zero_target_ratio":1,"max_zero_target_ratio":0}',
                    *('{"max_zero_target_ratio":' + value + '}' for value in
                      ["-0.01", "1.01", "true", "null", '"0"', "NaN", "Infinity", "1e2000"]),
                    *('{"max_partial_turn_loss":' + value + '}' for value in
                      ["-1", "0.5", "1.0", "true", "null", '"0"', "[]", "{}"])]:
            with self.subTest(json=raw), self.assertRaises(ValueError):
                self.policy.write_text(raw, encoding="utf-8")
                load_policy(self.policy)

    def test_usage_errors_fail_before_loading_a_tokenizer_or_writing_reports(self):
        self.policy.write_text('{"max_partial_turn_loss":false}', encoding="utf-8")
        for args in [("--policy", self.policy), ("--policy", self.folder / "absent"),
                     ("--lengths", 0), ("--lengths", -1), ("--lengths", 5, "--labels", "capture.jsonl")]:
            stderr = io.StringIO()
            with self.subTest(options=args), redirect_stderr(stderr), patch(
                    "sftdiff.preflight.load_tokenizer", side_effect=AssertionError):
                with self.assertRaises(SystemExit) as exc:
                    self.run_cli(*args)
                self.assertEqual(exc.exception.code, 2)
                self.assertIn("preflight:", stderr.getvalue())
                self.assertFalse(self.output.exists())

    def test_external_labels_follow_intended_scope_and_report_all_violations(self):
        row = {"id": "<case>", "messages": [
            {"role": "user", "content": "when"},
            {"role": "assistant", "content": "<tool_call> confirm </tool_call>"},
            {"role": "tool", "content": "after lunch"},
            {"role": "assistant", "content": "yes"}]}
        data, labels = self.folder / "row.jsonl", self.folder / "labels.jsonl"
        data.write_text(json.dumps(row), encoding="utf-8")
        sequence = encode(row, self.tokenizer, DEFAULTS)

        def export(roles):
            active = [t["token_id"] if t["message"] in roles else -100 for t in sequence["tokens"]]
            labels.write_text(json.dumps(dict(id=row["id"], input_ids=sequence["input_ids"],
                                              labels=active)), encoding="utf-8")

        export([3])
        args = ["--labels", labels, "--policy"]
        code, report, page = self.run_cli(*args, STRICT, data=data, config=BASELINE)
        self.assertEqual((code, report["label_source"]), (1, "external"))
        self.assertEqual({c["rule"] for c in report["policy"]["checks"] if not c["passed"]},
                         {"max_partial_turn_loss", "max_missing_turn_eos", "max_masked_assistant_eos"})
        self.assertIn("Examples: <code>&lt;case&gt;</code>", page)
        self.assertNotIn("<case>", page)
        self.assertEqual(self.run_cli(*args, FINAL, data=data, config=BASELINE)[0], 0)
        export([0, 1, 2, 3])
        code, report, _ = self.run_cli(*args, FINAL, data=data, config=BASELINE)
        self.assertEqual(code, 1)
        self.assertEqual({c["rule"]: c["actual"] for c in report["policy"]["checks"] if not c["passed"]},
                         {"max_supervised_prompt_targets": 1, "max_supervised_tool_response_targets": 2})

    def test_count_limits_are_inclusive_and_example_ids_are_bounded(self):
        rows = [dict(read_rows(DEMO)[1], id=str(i)) for i in range(7)]
        report = preflight(rows, self.tokenizer, dict(DEFAULTS, max_length=12))
        key = "max_truncated_assistant_content_tokens"
        self.assertTrue(evaluate_policy(report, {key: 49})["passed"])
        check, = evaluate_policy(report, {key: 48})["checks"]
        self.assertEqual(check["example_ids"], list("01234"))
        self.assertFalse(check["passed"])

    def test_sweep_matches_independent_runs_with_one_encoding_per_row(self):
        rows = read_rows(DEMO)
        lengths = [1, 2, 4, 7, 8, 9, 12, 26, 30, 31, 32, 257]
        for side in ("left", "right"):
            for mask in ("assistant_content_eos", "all"):
                cfg = dict(DEFAULTS, max_length=2, truncation_side=side, mask=mask)
                with patch("sftdiff.preflight.encode", wraps=encode) as traced:
                    sweep = preflight(iter(rows), self.tokenizer, cfg, lengths=lengths)["length_sweep"]
                    self.assertEqual(traced.call_count, len(rows))
                for item in sweep:
                    n = item["max_length"]
                    expected = preflight(rows, self.tokenizer, dict(cfg, max_length=n))["summary"]
                    with self.subTest(side=side, mask=mask, length=n):
                        for key in ("rows", "truncated_rows", "valid_targets", "zero_target_rows"):
                            self.assertEqual(item[key], expected[key])

    def test_external_labels_are_never_extrapolated(self):
        with self.assertRaisesRegex(ValueError, "--labels"):
            preflight([], self.tokenizer, DEFAULTS, "labels.jsonl", lengths=[32])
