"""Replay a pinned 4B checkpoint and audit larger tokenizers on exactly the same input."""
import argparse
import json
import math
import platform
from pathlib import Path

import torch
import transformers

from fetch_public_inputs import digest, QWEN_FILES
from sftdiff import __version__
from sftdiff.compare import run_side
from sftdiff.encoding import encode, load_config, load_tokenizer, read_rows
from sftdiff.preflight import preflight
from sftdiff.streaming import load_streamed_model

REVISIONS = {
    "Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
    "Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "Qwen3-32B": "9216db5781bf21249d130ec9da846c4624c16137",
}
SHARDS = {
    "model-00001-of-00003.safetensors": "328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223",
    "model-00002-of-00003.safetensors": "6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5",
    "model-00003-of-00003.safetensors": "e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1",
}
DATA = Path(__file__).resolve().parent / "v03_results"


def fetch(root):
    from huggingface_hub import snapshot_download
    for name, revision in REVISIONS.items():
        files = ["config.json", "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json"]
        if name == "Qwen3-4B":
            files += [*SHARDS, "model.safetensors.index.json"]
        snapshot_download("Qwen/" + name, revision=revision, allow_patterns=files, local_dir=root / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Download pinned inputs, about 8.1 GB")
    parser.add_argument("--out", type=Path, default=Path("out/scale-audit.json"))
    args = parser.parse_args()
    if args.download:
        fetch(args.models)
    torch.set_num_threads(2)
    cfg = load_config(DATA / "config.json")
    rows = read_rows(DATA / "a_input.jsonl")
    sources = {"assistant_only": None, "include_observation": DATA / "a_tool_supervised.jsonl"}
    evidence = dict(sft_diff=__version__, python=platform.python_version(), torch=torch.__version__,
                    transformers=transformers.__version__, threads=2, dtype="CPU FP32",
                    fixture="experiments/v03_results/a_input.jsonl", checkpoints={})
    for name, revision in REVISIONS.items():
        path = args.models / name
        print("Preflight", name, flush=True)
        hashes = {key: digest(path / key) for key in ("tokenizer.json", "tokenizer_config.json")}
        if any(value != QWEN_FILES[key] for key, value in hashes.items()):
            raise ValueError("Unexpected tokenizer or chat template")
        tok = load_tokenizer(path)
        item = evidence["checkpoints"][name] = {
            "repository": "Qwen/" + name, "revision": revision, "tokenizer_sha256": hashes,
            "config_sha256": digest(path / "config.json"), "evidence": "tokenizer_only",
            "input_tokens": len(encode(rows[0], tok, cfg)["input_ids"]), "preflight": {},
        }
        for key, labels in sources.items():
            report = preflight(rows, tok, cfg, labels)
            item["preflight"][key] = {k: report["summary"][k] for k in
                                      ("valid_targets", "supervised_tool_response_targets")}
        if name != "Qwen3-4B":
            continue
        actual = {file.name: digest(file) for file in path.glob("model*.safetensors")}
        if actual != SHARDS:
            raise ValueError("Incomplete or incorrect Qwen3-4B checkpoint")
        item.update(weights_sha256=actual, evidence="streamed_logits_backward", measurements={})
        model = load_streamed_model(path)
        item["layer_count"] = model.config.num_hidden_layers
        for key, labels in sources.items():
            print("Full model forward and native loss backward to logits", key, flush=True)
            side = run_side(rows, tok, model, cfg, labels)
            total = side["summary"]["valid_targets"]
            if side["summary"]["unresolved_count"] or total != item["preflight"][key]["valid_targets"]:
                raise ValueError("Missing or inconsistent training targets")
            measured = [t for t in side["rows"][0]["tokens"] if t["status"] == "measured"]
            err = max(abs(t["measured_weight"] - 1 / total) for t in measured)
            if err > 1e-6 or len(measured) != total:
                raise ValueError("Token weights failed independent normalization check")
            by_group = {}
            for t in measured:
                group = t.get("tool_kind") or (
                    "answer" if t["message"] == 5 and t["origin"] == "content" else "other")
                by_group.setdefault(group, []).append(t["measured_weight"])
            item["measurements"][key] = dict(
                valid_targets=total, unresolved=0, loss=side["steps"][0]["loss"],
                max_abs_error=err, sections={g: dict(tokens=len(ws), weight=math.fsum(ws))
                                            for g, ws in by_group.items()},
                coefficients_by_position={t["position"]: t["measured_weight"] for t in measured})
        del model
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
