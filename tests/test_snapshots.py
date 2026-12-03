import copy
import json
from pathlib import Path
import tempfile
import unittest

from sftdiff.cli import combine


class SnapshotTests(unittest.TestCase):
    def snapshot(self, coefficient):
        token = dict(key="answer", text="<script> & bye", message=1, start=0, end=14,
                     origin="content", measured_weight=coefficient, retained=True,
                     supervised=True, status="unidentifiable" if coefficient is None else "measured")
        source = dict(id="same", messages=[dict(role="assistant",content=token["text"])])
        row = dict(id="same",tokens=[token])
        return dict(format="sft-diff-snapshot",schema_version=1,sources=[source],
                    side=dict(rows=[row],summary=dict(unresolved_count=int(coefficient is None))))

    def test_command_status_and_safe_html(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            a = self.snapshot(0.125)
            self.assertEqual(combine(a, a, path, True), 0)
            self.assertEqual(combine(a, self.snapshot(0.25), path, True), 1)
            output = json.loads((path/"report.json").read_text(encoding="utf-8"))
            self.assertEqual(output["diff"]["stages"], {"weight":1})
            rendered=(path/"report.html").read_text(encoding="utf-8")
            self.assertIn("&lt;script&gt;",rendered)
            self.assertNotIn("<script>",rendered)
            self.assertEqual(combine(a,self.snapshot(None),path,True),2)

    def test_changing_sources_fails(self):
        a = self.snapshot(1)
        b = copy.deepcopy(a)
        b["sources"][0]["messages"][0]["content"]="different"
        with self.assertRaisesRegex(ValueError,"identical source"):
            combine(a,b,Path("."),False)

    def test_small_weights_can_still_double(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(combine(self.snapshot(1e-8),self.snapshot(2e-8),Path(d),True),1)

    def test_different_checkpoints_are_rejected(self):
        a=self.snapshot(1)
        a["runtime"]={"checkpoint":{"kind":"hub","resolved_revision":"0123"}, "tokenizer_sha256":"abc"}
        b=copy.deepcopy(a)
        b["runtime"]["checkpoint"]["resolved_revision"]="4567"
        with self.assertRaisesRegex(ValueError,"checkpoint"):
            combine(a,b,Path("."),False)
