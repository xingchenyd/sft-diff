"""Exercise the scale experiment's file plan without downloading or loading a model."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from experiments import audit_scale


class ScalePlanTests(unittest.TestCase):
    def test_optional_weights_only_add_8b_and_retain_4b(self):
        for include, expected in ((False, {"Qwen3-4B": 3}), (True, {"Qwen3-4B": 3, "Qwen3-8B": 5})):
            plan = audit_scale.weight_plan(include)
            self.assertEqual({key: len(value) for key, value in plan.items()}, expected)
            hub = Mock()
            with patch.dict("sys.modules", {"huggingface_hub": hub}):
                audit_scale.fetch(Path("models"), plan)
            calls = hub.snapshot_download.call_args_list
            self.assertEqual(len(calls), len(audit_scale.REVISIONS))
            for call in calls:
                name = call.args[0].split("/")[-1]
                files = set(call.kwargs["allow_patterns"])
                self.assertEqual(call.kwargs["revision"], audit_scale.REVISIONS[name])
                self.assertIn("tokenizer.json", files)
                self.assertEqual("model.safetensors.index.json" in files, name in expected)
                self.assertEqual({f for f in files if f.endswith(".safetensors")}, set(plan.get(name, ())))
        self.assertEqual(audit_scale.weight_plan(), {"Qwen3-4B": audit_scale.SHARDS})

    def test_shard_check_rejects_missing_extra_and_corrupt_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            shard = folder / "model-00001-of-00001.safetensors"
            expected = {shard.name: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}
            with self.assertRaisesRegex(ValueError, "missing shards"):
                audit_scale.verified_shards(folder, expected)
            shard.write_bytes(b"abc")
            self.assertEqual(audit_scale.verified_shards(folder, expected), expected)
            shard.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                audit_scale.verified_shards(folder, expected)
            (folder / "model-other.safetensors").touch()
            with self.assertRaisesRegex(ValueError, "unexpected shards"):
                audit_scale.verified_shards(folder, expected)
