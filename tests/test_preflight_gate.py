import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from sftdiff.cli import main


class PreflightGateTest(unittest.TestCase):
    def test_zero_targets_gate_preserves_report_and_ignores_other_findings(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        with TemporaryDirectory() as tmp:
            args = ["preflight", "--model", "tiny", "--data", str(examples / "preflight-demo.jsonl"),
                    "--out", tmp, "--config"]
            clipped = args + [str(examples / "preflight-demo.json")]
            self.assertEqual(main(clipped), 0)
            self.assertEqual(main(clipped + ["--fail-on-zero-targets"]), 1)
            report = json.loads((Path(tmp) / "preflight.json").read_text(encoding="utf-8"))
            self.assertEqual(report["summary"]["zero_target_rows"], 1)
            self.assertEqual(main(args + [str(examples / "baseline.json"), "--fail-on-zero-targets"]), 0)
