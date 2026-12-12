"""Replay Qwen3-4B and optionally 8B on the same input, with tokenizer checks through 32B."""
import argparse
import gc
import json
import math
import platform
from pathlib import Path

if __package__:
    from .fetch_public_inputs import digest, QWEN_FILES
else:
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
# LFS SHA-256 values from the pinned Hub API revision (with ?blobs=true).
SHARDS_8B = {
    "model-00001-of-00005.safetensors": "31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f",
    "model-00002-of-00005.safetensors": "5991236cea6fe21f3d43cab0f0e84448734fbbe0789816202989f2ddc9d18282",
    "model-00003-of-00005.safetensors": "c5185c4794be2d8a9784d5753c9922db38df478ce11f9ed0b415b7304d896836",
    "model-00004-of-00005.safetensors": "b5ee7de71fbf17db3d5704e0c8f2bc7d005ca9e1d7ca2aeb19827b0cfcaa917a",
    "model-00005-of-00005.safetensors": "20c2d6366ab85c90786ccdd829cd2b9e7d30ef3b2ebbb998280e7e4014b542ff",
}
DATA = Path(__file__).resolve().parent / "v03_results"


def weight_plan(include_8b=False):
    plan = {"Qwen3-4B": SHARDS}
    if include_8b:
        plan["Qwen3-8B"] = SHARDS_8B
    return plan


def fetch(root, plan):
    from huggingface_hub import snapshot_download
    for name, revision in REVISIONS.items():
        files = ["config.json", "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json"]
        if name in plan:
            files += [*plan[name], "model.safetensors.index.json"]
        snapshot_download("Qwen/" + name, revision=revision, allow_patterns=files, local_dir=root / name)


def verified_shards(path, expected):
    names = {file.name for file in path.glob("model*.safetensors")}
    if names != set(expected):
        raise ValueError(f"{path.name}: missing shards {sorted(set(expected) - names)}, "
                         f"unexpected shards {sorted(names - set(expected))}")
    actual = {}
    for name, checksum in expected.items():
        actual[name] = digest(path / name)
        if actual[name] != checksum:
            raise ValueError(f"{path.name}: SHA-256 mismatch for {name}")
    return actual


def record_surprisal(module, args, kwargs, output):
    """Record nats for the actual input, independent of the supervision mask."""
    import torch
    scores = output.logits.detach()[0]
    tokens = kwargs["input_ids"][0]
    values = [None]  # No preceding logit for the first position.
    with torch.no_grad():
        for pos in range(1, tokens.numel(), 8):
            target = tokens[pos:pos + 8]
            logits = scores[pos - 1:pos - 1 + target.numel()]
            values.extend(torch.nn.functional.cross_entropy(logits, target, reduction="none").tolist())
    module.token_nll = values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Download pinned inputs, about 8.1 GB by default")
    parser.add_argument("--include-8b", action="store_true",
                        help="Also replay the full Qwen3-8B checkpoint (+16.38 GB with --download)")
    parser.add_argument("--out", type=Path, default=Path("out/scale-audit.json"))
    args = parser.parse_args()
    plan = weight_plan(args.include_8b)
    if args.download:
        fetch(args.models, plan)
    import torch
    import transformers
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
        if name not in plan:
            del tok
            continue
        print("Checking pinned shard hashes", name, flush=True)
        actual = verified_shards(path, plan[name])
        item.update(weights_sha256=actual, evidence="streamed_logits_backward", measurements={})
        model = load_streamed_model(path)
        model.register_forward_hook(record_surprisal, with_kwargs=True)
        item["layer_count"] = model.config.num_hidden_layers
        for key, labels in sources.items():
            print("Full model forward and native loss backward to logits", name, key, flush=True)
            side = run_side(rows, tok, model, cfg, labels)
            total = side["summary"]["valid_targets"]
            if side["summary"]["unresolved_count"] or total != item["preflight"][key]["valid_targets"]:
                raise ValueError("Missing or inconsistent training targets")
            measured = [t for t in side["rows"][0]["tokens"] if t["status"] == "measured"]
            if item.setdefault("next_token_nll", model.token_nll) != model.token_nll:
                raise ValueError("Changing the supervision mask changed next-token scores")
            if len(model.token_nll) != item["input_tokens"]:
                raise ValueError("Scores must align to the complete input")
            replay_loss = math.fsum(model.token_nll[t["position"]] for t in measured) / total
            if not math.isclose(side["steps"][0]["loss"], replay_loss, rel_tol=1e-5, abs_tol=1e-6):
                raise ValueError("Masked per-token scores do not reproduce model loss")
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
        del model, tok
        gc.collect()  # Drop hooks and any cycles before materializing the next checkpoint.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
