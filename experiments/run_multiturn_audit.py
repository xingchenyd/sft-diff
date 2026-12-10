"""Pinned CPU FP32 supervision experiments. Requires pip install -e ".[trl]"."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import torch
import transformers

from fetch_public_inputs import (MODEL_FILES, MODEL_REPO, MODEL_REV, QWEN_FILES,
                                 QWEN_REPO, QWEN_REV, digest, model as fetch_model)
from sftdiff import __version__
from sftdiff.capture import CollatorCapture
from sftdiff.compare import run_side
from sftdiff.encoding import DEFAULTS, encode, load_tokenizer
from sftdiff.measure import load_model
from sftdiff.preflight import preflight

OUT = Path(__file__).resolve().parent / "v03_results"
CFG = dict(DEFAULTS, batch_size=2, microbatch_size=1, max_length=512)


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def jsonl(path, entries):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in entries),
                    encoding="utf-8")


def checkpoint(cache, folder, repo, revision, hashes):
    fetch_model(cache, folder, repo, revision, hashes)
    path = cache / folder
    actual = {name: digest(path / name) for name in hashes}
    if actual != hashes:
        raise ValueError(f"Checkpoint checksum mismatch for {repo}")
    return path, dict(repo=repo, revision=revision, sha256=actual)


def tool_example():
    # Deterministic synthetic fixture; the observed gradients come from actual weights.
    records = [{"slot": h, "open": h in (9, 11, 14), "zone": "UTC"} for h in range(8, 17)]
    return {"id": "booking", "messages": [
        {"role": "user", "content": "I need to book a room."},
        {"role": "assistant", "content": "Which day?"},
        {"role": "user", "content": "Find the first free hour on Monday in UTC."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "free_hours", "arguments": {"day": "Monday"}}}]},
        {"role": "tool", "content": json.dumps(records, separators=(",", ":"))},
        {"role": "assistant", "content": "The first available hour is 09:00 UTC on Monday."},
    ]}


def measured(rows, tok, model, config, labels=None):
    side = run_side(rows, tok, model, config, labels)
    assert side["summary"]["unresolved_count"] == 0
    assert all(t["retained"] for row in side["rows"] for t in row["tokens"])
    assert all(mb["status"] == "observed" for step in side["steps"] for mb in step["microbatches"])
    return side


def experiment_a(path):
    tok = load_tokenizer(path, QWEN_REV)
    row = tool_example()
    encoded = encode(row, tok, CFG)
    assert sum(t["part"] == "eos" and t["supervised"] for t in encoded["tokens"]) == 3
    assert any(t.get("tool_kind") == "call" for t in encoded["tokens"])
    # Qwen joins the final JSON bracket with its template newline. Neither side
    # may assign that mixed token solely to the tool or the assistant.
    boundary = [t for t in encoded["tokens"] if t["origin"] == "mixed"]
    assert [t["text"] for t in boundary] == ["]\n"] and not boundary[0]["supervised"]
    body = "".join(t["text"] for t in encoded["tokens"] if t.get("tool_kind") == "response")
    assert body + boundary[0]["text"][:-1] == row["messages"][4]["content"]
    jsonl(OUT / "a_input.jsonl", [row])
    labels = [t["token_id"] if t.get("tool_kind") == "response" else label
              for t, label in zip(encoded["tokens"], encoded["labels"])]
    bad = OUT / "a_tool_supervised.jsonl"
    jsonl(bad, [dict(id=row["id"], input_ids=encoded["input_ids"], labels=labels)])
    model = load_model(path, revision=QWEN_REV, local_files_only=True)
    results = {}
    for name, export in (("assistant_only", None), ("tool_supervised", bad)):
        audit = preflight([row], tok, CFG, export)
        side = measured([row], tok, model, CFG, export)
        save(OUT / f"a_{name}.json", dict(preflight=audit, measurement=side))
        tokens = side["rows"][0]["tokens"]
        sections = {"tool_call": [t for t in tokens if t.get("tool_kind") == "call"],
                    "final_answer": [t for t in tokens if t["message"] == 5 and t["origin"] == "content"]}
        results[name] = dict(valid_targets=side["summary"]["valid_targets"],
                             tool_targets=audit["summary"]["supervised_tool_response_targets"],
                             sections={key: dict(tokens=len(group), measured_weight=math.fsum(
                                 t["measured_weight"] for t in group)) for key, group in sections.items()})
    clean, bad = results.values()
    results["excluded_mixed_tokens"] = boundary
    assert clean["tool_targets"] == 0 < bad["tool_targets"]
    assert bad["valid_targets"] - clean["valid_targets"] == bad["tool_targets"]
    results["dilution_fraction"] = {
        key: 1 - bad["sections"][key]["measured_weight"] / clean["sections"][key]["measured_weight"]
        for key in clean["sections"]}
    for ratio in results["dilution_fraction"].values():
        assert abs(ratio - (1 - clean["valid_targets"] / bad["valid_targets"])) < 1e-4
    return results


def experiment_b(path):
    tok = load_tokenizer(path, MODEL_REV)
    model = load_model(path, revision=MODEL_REV, local_files_only=True)
    reasoning = " ".join(
        f"After {i} deliveries of three boxes each, the total is {3 * i} boxes."
        for i in range(1, 10))
    rows = [{"id": rid, "messages": [{"role": "user", "content": question},
                                     {"role": "assistant", "content": answer}]}
            for rid, question, answer in (("short", "Ready?", "Yes."),
                                          ("long", "Count by threes through nine deliveries.", reasoning))]
    jsonl(OUT / "b_input.jsonl", rows)
    encoded = [encode(r, tok, CFG) for r in rows]
    counts = [sum(y != -100 for y in seq["labels"][1:]) for seq in encoded]
    bodies = [sum(t["role"] == "assistant" and t["origin"] == "content"
                  for t in seq["tokens"][1:]) for seq in encoded]
    assert 0 < bodies[0] <= counts[0] <= 10 and bodies[1] >= 120
    result = dict(body_tokens=bodies, targets=counts)
    for mode in ("token_mean", "microbatch_mean"):
        cfg = dict(CFG, normalization=mode)
        side = measured(rows, tok, model, cfg)
        save(OUT / f"b_{mode}.json", dict(config=cfg, measurement=side))
        weights = [[t["measured_weight"] for t in r["tokens"] if t["status"] == "measured"]
                   for r in side["rows"]]
        assert list(map(len, weights)) == counts
        oracle = [1 / sum(counts) if mode == "token_mean" else 1 / (2 * n) for n in counts]
        error = max(abs(w - expected) for group, expected in zip(weights, oracle) for w in group)
        assert error < 1e-4, error
        result[mode] = dict(first_measured=[group[0] for group in weights], theoretical=oracle,
                            max_abs_error=error)
    result["short_token_amplification"] = (result["microbatch_mean"]["first_measured"][0]
                                           / result["token_mean"]["first_measured"][0])
    result["theoretical_amplification"] = sum(counts) / (2 * counts[0])
    return result


def experiment_c(path):
    import trl
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    tok = load_tokenizer(path, MODEL_REV)
    sample = tool_example()
    # SmolLM2's template serializes text, not the tool_calls field.
    call = sample["messages"][3].pop("tool_calls")[0]["function"]
    sample["messages"][3]["content"] = "<tool_call>\n" + json.dumps(call) + "\n</tool_call>"
    rows = [sample, {"id": "short", "messages": [{"role": "user", "content": "Ready?"},
                                                 {"role": "assistant", "content": "Yes."}]}]
    data = OUT / "c_input.jsonl"
    jsonl(data, rows)
    cfg = OUT / "config.json"
    save(cfg, CFG)
    features = []
    for row in rows:
        seq = encode(row, tok, CFG)
        assert len(seq["tokens"]) == len(seq["all_tokens"])
        features.append(dict(input_ids=seq["input_ids"],
                             completion_mask=[int(y != -100) for y in seq["labels"]]))
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        for name, restricted in (("full", False), ("completion", True)):
            collate = DataCollatorForLanguageModeling(pad_token_id=tok.eos_token_id,
                                                     completion_only_loss=restricted)
            fresh = Path(tmp) / f"c_{name}.jsonl"
            with CollatorCapture(fresh) as capture:
                capture(collate, features, row_ids=[r["id"] for r in rows])
            fresh.replace(OUT / fresh.name)
    cli = Path(sys.executable).with_name("sft-diff.exe" if os.name == "nt" else "sft-diff")
    args = [str(cli), "compare", "--model", str(path), "--revision", MODEL_REV,
            "--data", data.name, "--a", cfg.name, "--b", cfg.name, "--labels-a", "c_full.jsonl",
            "--labels-b", "c_completion.jsonl", "--threads", str(torch.get_num_threads()), "--out", "c_compare"]
    print(subprocess.list2cmdline(args), flush=True)
    proc = subprocess.run(args, cwd=OUT, check=True)
    report = json.loads((OUT / "c_compare/report.json").read_text(encoding="utf-8"))
    assert (OUT / "c_compare/report.html").stat().st_size > 0
    assert report["diff"]["changed_tokens"] > 0 and report["diff"]["unresolved_rows"] == 0
    for key in ("a", "b"):
        side = report[key]
        assert side["summary"]["unresolved_count"] == 0
        assert side["summary"]["valid_targets"] == side["imported_labels"]["causal_targets"]
    return dict(trl=trl.__version__, collator=DataCollatorForLanguageModeling.__module__,
                cli=args, exit_code=proc.returncode, full=report["a"]["summary"]["valid_targets"],
                completion=report["b"]["summary"]["valid_targets"],
                diff={k: v for k, v in report["diff"].items() if k != "rows"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path,
                        default=Path(os.getenv("LOCALAPPDATA", Path.home() / ".cache")) / "sft-diff-cache")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    qwen, qmeta = checkpoint(args.cache.resolve(), "qwen3-0.6b", QWEN_REPO, QWEN_REV, QWEN_FILES)
    smol, smeta = checkpoint(args.cache.resolve(), "smollm2-135m-instruct", MODEL_REPO, MODEL_REV, MODEL_FILES)
    result = dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
                  sft_diff=__version__, device="cpu", dtype="float32", threads=args.threads, config=CFG,
                  checkpoints={"A": qmeta, "B_C": smeta})
    for name, fn, path in (("A", experiment_a, qwen), ("B", experiment_b, smol), ("C", experiment_c, smol)):
        print(f"Running {name}", flush=True)
        result[name] = fn(path)
        print(json.dumps(result[name], ensure_ascii=False, indent=2, allow_nan=False), flush=True)
        gc.collect()
    save(OUT / "summary.json", result)
    print(OUT / "summary.json", flush=True)


if __name__ == "__main__":
    main()
