import json
from pathlib import Path
import tempfile
import unittest

from sftdiff.compare import compare_sides, difference, run_side
from sftdiff.encoding import DEFAULTS, encode, load_tokenizer, read_rows
from sftdiff.measure import load_model


class TraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)
        cls.tok = load_tokenizer("tiny")
        cls.cfg = dict(DEFAULTS, assistant_prefix="<|im_start|>assistant\n")
        cls.row = {"id":"repeat", "messages":[{"role":"user","content":"yes"},
                   {"role":"assistant","content":"yes"}, {"role":"user","content":"yes"},
                   {"role":"assistant","content":"yes"}]}

    def test_repeated_messages_source_alignment(self):
        trace = encode(self.row, self.tok, self.cfg)
        answers = [t for t in trace["tokens"] if t["text"] == "yes"]
        self.assertEqual([t["message"] for t in answers], [0,1,2,3])
        self.assertEqual([t["supervised"] for t in answers], [False,True,False,True])
        self.assertEqual(len({t["key"] for t in answers}), 4)

    def test_native_generation_mask_and_invalid_template(self):
        cfg = dict(self.cfg, mask="template_assistant", template=
                   "{% for m in messages %}{{ m.role + ' ' }}{% if m.role == 'assistant' %}{% generation %}{{ m.content }}{% endgeneration %}{% else %}{{ m.content }}{% endif %}{{ ' ' }}{% endfor %}")
        row = encode(self.row, self.tok, cfg)
        self.assertEqual(sum(y >= 0 for y in row["labels"]), 2)
        with self.assertRaisesRegex(ValueError, "source offsets"):
            encode(self.row, self.tok, dict(self.cfg, template="{% for m in messages %}{{m.content|upper}}{% endfor %}"))

    def test_truncation_and_shift_are_separate(self):
        full = encode(self.row, self.tok, self.cfg)
        cut = encode(self.row, self.tok, dict(self.cfg, max_length=4, truncation_side="left"))
        self.assertEqual(len(cut["tokens"]), 4)
        self.assertEqual([t["key"] for t in cut["tokens"]], [t["key"] for t in full["tokens"][-4:]])
        model = load_model("tiny", vocab_size=len(self.tok))
        left = run_side([self.row], self.tok, model, self.cfg)
        right = run_side([self.row], self.tok, model, dict(self.cfg,max_length=4,truncation_side="left"))
        diff = compare_sides([self.row], left, right)
        self.assertGreater(diff["stages"]["truncate"], 0)
        self.assertEqual(diff["stages"]["causal_shift"], 1)

    def test_zero_and_unobservable_are_distinct(self):
        t=dict(retained=True, supervised=True, status="measured", measured_weight=0.0)
        unknown={**t, "status":"unidentifiable","measured_weight":None}
        self.assertEqual(difference(t, unknown, 1e-7), "unresolved")

    def test_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as f:
            path=Path(f)/"data.jsonl"
            path.write_text((json.dumps(self.row)+"\n")*2, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                read_rows(path)
