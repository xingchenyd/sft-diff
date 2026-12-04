import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from sftdiff.capture import CollatorCapture
from sftdiff.import_labels import apply_labels


class CaptureTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "labels.jsonl"
        self.features = [{"input_ids": [4, 7]}, {"input_ids": [4, 6, 7]}]
        self.ids = ["short", "long"]

    def read(self):
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]

    def capture(self, batch, features=None):
        with CollatorCapture(self.path) as capture:
            result = capture(lambda _: batch, self.features if features is None else features, row_ids=self.ids)
            self.assertIs(result, batch)

    def test_left_padding_preserves_real_eos_and_masked_example(self):
        batch = {"input_ids": [[7, 4, 7], [4, 6, 7]], "attention_mask": [[0, 1, 1], [1, 1, 1]],
                 "labels": [[-100, -100, 7], [-100, -100, -100]]}
        self.capture(batch)
        expected = [{"id": "short", "input_ids": [4, 7], "labels": [-100, 7]},
                    {"id": "long", "input_ids": [4, 6, 7], "labels": [-100, -100, -100]}]
        self.assertEqual(self.read(), expected)
        encoded = []
        for row in expected:
            tokens = [{"key": str(i)} for i in range(len(row["input_ids"]))]
            encoded.append({**row, "tokens": tokens, "all_tokens": tokens})
        self.assertEqual(apply_labels(encoded, self.path)["causal_targets"], 1)

    def test_rejects_collator_changes_that_cannot_be_replayed(self):
        original = {"input_ids": [[4, 7, 7], [4, 6, 7]], "labels": [[-100, 7, -100], [-100, 6, 7]],
                    "attention_mask": [[1, 1, 0], [1, 1, 1]]}
        for changed in [
            {"attention_mask": [[1, 0, 1], [1, 1, 1]]},
            {"labels": [[-100, 7, 7], [-100, 6, 7]]},
            {"input_ids": [[7, 4, 7], [4, 6, 7]], "attention_mask": [[0, 1, 1], [1, 1, 1]],
             "labels": [[-100, 4, 7], [-100, 6, 7]]},
            {"position_ids": [[0, 0, 0], [0, 1, 2]]},
            {"shift_labels": [[-100, -100, -100], [6, 7, -100]]},
            {key: list(reversed(column)) for key, column in original.items()},
            {"input_ids": [[4, 7, 4, 6, 7]], "seq_lengths": [2, 3]},
            {"labels": [[-100, 1, -100], [-100, 6, 7]]},
        ]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                self.capture({**original, **changed})
            self.assertFalse(self.path.exists())
        with self.assertRaisesRegex(ValueError, "attention_mask"):
            self.capture({key: val for key, val in original.items() if key != "attention_mask"})
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.capture(original, features=[self.features[0], self.features[0]])

    def test_failed_batch_cannot_publish_partial_capture_even_if_exception_is_caught(self):
        batch = {"input_ids": [[4, 7]], "labels": [[-100, 7]], "attention_mask": [[1, 1]]}
        with self.assertRaisesRegex(ValueError, "No complete capture"):
            with CollatorCapture(self.path) as capture:
                capture(lambda _: batch, self.features[:1], row_ids=["one"])
                self.assertFalse(self.path.exists())
                with self.assertRaisesRegex(ValueError, "Repeated row ID"):
                    capture(lambda _: batch, self.features[:1], row_ids=["one"])
        self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_competing_publishers_do_not_overwrite(self):
        batch = {"input_ids": [[4, 7]], "labels": [[-100, 7]], "attention_mask": [[1, 1]]}
        with self.assertRaises(FileExistsError):
            with CollatorCapture(self.path) as first:
                first(lambda _: batch, self.features[:1], row_ids=["other"])
                with CollatorCapture(self.path) as second:
                    second(lambda _: batch, self.features[:1], row_ids=["winner"])
        self.assertEqual([r["id"] for r in self.read()], ["winner"])
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_transformers_left_padder_with_causal_labels(self):
        from transformers import DataCollatorForSeq2Seq
        from sftdiff.encoding import load_tokenizer

        tokenizer = load_tokenizer("tiny")
        tokenizer.padding_side = "left"
        tokenizer.pad_token = tokenizer.eos_token
        eos = tokenizer.eos_token_id
        features = [{"input_ids": [4, eos], "labels": [-100, eos]},
                    {"input_ids": [4, 6, eos], "labels": [-100, -100, -100]}]
        collator = DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=4)
        with CollatorCapture(self.path) as capture:
            batch = capture(collator, features, row_ids=self.ids)
        self.assertEqual(batch["attention_mask"][0].tolist(), [0, 0, 1, 1])
        self.assertEqual([r["labels"] for r in self.read()], [[-100, eos], [-100, -100, -100]])

    @unittest.skipUnless(importlib.util.find_spec("trl"), "optional TRL integration")
    def test_trl_collator_preserves_batch_and_masks(self):
        from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

        features = [{"input_ids": [4, 7], "completion_mask": [0, 1]},
                    {"input_ids": [4, 6, 7], "completion_mask": [0, 0, 0]}]
        collator = DataCollatorForLanguageModeling(pad_token_id=7, pad_to_multiple_of=4)
        control = collator(features)
        with CollatorCapture(self.path) as capture:
            actual = capture(collator, features, row_ids=self.ids)
        self.assertTrue(all(control[k].equal(actual[k]) for k in control))
        self.assertEqual([r["labels"] for r in self.read()], [[-100, 7], [-100, -100, -100]])
        self.assertEqual([r["input_ids"] for r in self.read()], [[4, 7], [4, 6, 7]])


if __name__ == "__main__":
    unittest.main()
