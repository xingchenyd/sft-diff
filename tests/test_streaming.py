import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, LlamaConfig, Qwen3Config

from sftdiff.measure import load_model, measure
from sftdiff.streaming import load_streamed_model


class StreamTest(unittest.TestCase):
    inputs = [{"id": "example", "input_ids": [1, 4, 9, 3], "labels": [-100, 4, -100, 3],
               "tokens": [{"piece": str(i)} for i in [1, 4, 9, 3]]}]

    def checkpoint(self, directory, config_class, tied):
        cfg = config_class(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                           num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                           tie_word_embeddings=tied, use_cache=False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(37)
            model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager")
            model.bfloat16().save_pretrained(directory, max_shard_size="18KB")

    def test_sharded_fp32_replay_matches_resident_and_releases(self):
        for family, tied in [(Qwen3Config, True), (LlamaConfig, False)]:
            with self.subTest(family=family), tempfile.TemporaryDirectory() as tmp:
                self.checkpoint(tmp, family, tied)
                resident = load_model(tmp, local_files_only=True)
                streamed = load_streamed_model(tmp)
                for weight in (1.0, 0.75):
                    cfg = {"measure_parameter_gradients": False, "loss_scale": weight}
                    self.assertEqual(measure(self.inputs, resident, cfg), measure(self.inputs, streamed, cfg))
                    self.assertTrue(all(p.is_meta for p in streamed.parameters()))
                with self.assertRaisesRegex(ValueError, "logits gradients only"):
                    measure(self.inputs, streamed, {"measure_parameter_gradients": True})

    @patch("sftdiff.streaming._VOCAB_ROWS", 7)
    def test_chunked_vocab_includes_tail_and_repeated_indices(self):
        for family, tied in [(Qwen3Config, False), (LlamaConfig, True)]:
            with self.subTest(family=family), tempfile.TemporaryDirectory() as tmp:
                self.checkpoint(tmp, family, tied)
                model = load_streamed_model(tmp)
                resident = load_model(tmp, local_files_only=True)
                ids = torch.tensor([[31, 0, 31, 6], [7, 8, 9, 11]])
                with torch.no_grad():
                    actual = model(input_ids=ids).logits
                    reference = resident(input_ids=ids).logits
                    torch.testing.assert_close(actual, reference, rtol=2e-5, atol=1e-6)
                    self.assertFalse(actual.requires_grad)
                streamed = model(input_ids=ids, labels=ids)
                expected = resident(input_ids=ids, labels=ids)
                torch.testing.assert_close(streamed.loss, expected.loss)
                grad, = torch.autograd.grad(streamed.loss, streamed.logits)
                target, = torch.autograd.grad(expected.loss, expected.logits)
                torch.testing.assert_close(grad, target, rtol=2e-5, atol=1e-7)
                self.assertTrue(all(p.is_meta for p in model.parameters()))

    def test_partial_checkpoint_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.checkpoint(tmp, Qwen3Config, True)
            next(Path(tmp).glob("*.safetensors")).unlink()
            with self.assertRaisesRegex(ValueError, "Missing checkpoint"):
                load_streamed_model(tmp)
