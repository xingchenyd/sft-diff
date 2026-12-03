"""Reproduce the public held-out diagnostic and the local upstream-case replay."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from statistics import mean

import torch
import transformers

from sftdiff.compare import compare_sides, run_side
from sftdiff.encoding import load_config, load_tokenizer, read_rows
from sftdiff.measure import load_model


ROOT = Path(__file__).resolve().parents[1]
DATA_REV = "e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b"
MODEL_REV = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
CHECKPOINT = "HuggingFaceTB/SmolLM2-135M-Instruct"
ISSUE = "https://github.com/PrimeIntellect-ai/prime-rl/issues/2492"


def save(name, value):
    name.parent.mkdir(parents=True, exist_ok=True)
    name.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def observed(side):
    tokens = [t for row in side["rows"] for t in row["tokens"]]
    targets = [t for t in tokens if t["status"] == "measured"]
    content = sum(t["measured_weight"] for t in targets if t["origin"] == "content" and t["role"] == "assistant")
    eligible = [t for row in side["rows"] for t in [x for x in row["tokens"] if x["retained"]][1:] if t["supervised"]]
    unknown = side["summary"]["unresolved_count"]
    return dict(supervised=len(eligible), template_tokens=sum(t["origin"] == "template" for t in eligible),
                unresolved_targets=unknown, answer_weight=content / sum(t["measured_weight"] for t in targets) if not unknown else None,
                loss=mean(step["loss"] for step in side["steps"] if step["loss"] is not None))


def weight_oracle(side, cfg):
    """Compare each observed vector with independent counts, without reading its gradient."""
    checked, max_error, failures, unknown = 0, 0.0, 0, 0
    rows = side["rows"]
    for start in range(0, len(rows), cfg["batch_size"]):
        logical = rows[start:start + cfg["batch_size"]]
        micro = [logical[i:i + cfg["microbatch_size"]] for i in range(0, len(logical), cfg["microbatch_size"])]
        def targets(group):
            return sum(t["supervised"] for r in group for t in [x for x in r["tokens"] if x["retained"]][1:])
        counts = [targets(group) for group in micro]
        for group, count in zip(micro, counts):
            if not count:
                continue
            denominator = sum(counts) if cfg["normalization"] == "token_mean" else count * sum(n > 0 for n in counts)
            for row in group:
                for t in [x for x in row["tokens"] if x["retained"]][1:]:
                    expected = cfg["loss_scale"] / denominator if t["supervised"] else 0.0
                    actual = t["measured_weight"]
                    checked += 1
                    if actual is None:
                        unknown += 1
                    else:
                        error = abs(expected - actual)
                        failures += error > 1e-6
                        max_error = max(error, max_error)
    return dict(checked=checked, failures=failures, unmeasurable=unknown, max_abs_error=max_error)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--model", default=CHECKPOINT)
    p.add_argument("--limit", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output", type=Path, default=ROOT / "out" / "benchmark")
    a = p.parse_args()
    if not 1 <= a.limit <= 64:
        p.error("use 1 to 64 rows of the pinned test slice")
    torch.set_num_threads(a.threads)
    digest = hashlib.sha256(a.data.read_bytes()).hexdigest()
    if digest != "912479b7f1d0d2b30bea5cf87c4cb51026e39564afaac83e43a7870782bfee2b":
        p.error("unexpected dataset checksum; generate the original JSONL with fetch_public_inputs.py")
    if a.model != CHECKPOINT:
        from fetch_public_inputs import MODEL_FILES, digest as file_hash
        weights_path = Path(a.model) / "model.safetensors"
        if not weights_path.is_file() or file_hash(weights_path) != MODEL_FILES["model.safetensors"]:
            p.error("benchmark requires the pinned SmolLM2 checkpoint; use the CLI for your own model")
    model = load_model(a.model, revision=MODEL_REV)
    tok = load_tokenizer(a.model, MODEL_REV)
    fixed = {**load_config(ROOT / "examples/baseline.json"), "measure_parameter_gradients":False}
    affected = {**load_config(ROOT / "examples/header.json"), "measure_parameter_gradients":False}
    case_rows = read_rows(ROOT / "experiments/prime_2492.jsonl")
    case_sides = [run_side(case_rows, tok, model, c) for c in (affected, fixed, affected, fixed)]
    names = ["Role header included", "Role header excluded"]
    case_runs = [dict(name=name, **observed(side)) for name, side in zip(names, case_sides)]
    check = compare_sides(case_rows, case_sides[1], case_sides[3])
    assert check["changed_tokens"] == 0 and check["unresolved_rows"] == 0
    assert compare_sides(case_rows, case_sides[0], case_sides[2])["changed_tokens"] == 0
    before, after = case_sides[:2]
    events = [dict(text=t["text"], role=t["role"] or "template", origin=t["part"],
                   before=t["measured_weight"], after=u["measured_weight"])
              for t, u in zip(before["rows"][0]["tokens"], after["rows"][0]["tokens"])
              if t["role"] == "assistant" or u["role"] == "assistant"]
    assert any(t["origin"] == "header" and t["before"] > 0 and t["after"] == 0 for t in events)
    assert case_runs[0]["supervised"] > case_runs[1]["supervised"]
    case = dict(title="Assistant role header · Prime-RL #2492",
                description="Local loss-path replay of the reported mask change with SmolLM2 and the upstream Hi / Hello world! regression fixture.",
                source_url=ISSUE, runs=case_runs, tokens=events, restored=True,
                notes="Restored means the corrected configuration matched its first run after toggling the old mask back on and fixing it again. Local tokenizer and checkpoint differ from the upstream issue.")
    save(a.output / "case.json", case)
    rows = read_rows(a.data)[:a.limit]
    configs = [("Fixed reference", fixed),
               ("Equivalent microbatch split", {**fixed, "microbatch_size":1}),
               ("Assistant header supervised", affected),
               ("Mean of microbatch means", {**fixed, "microbatch_size":1, "normalization":"microbatch_mean"})]
    base, runs, oracles = None, [], []
    for name, cfg in configs:
        print(f"Running {name} ({len(rows)} conversations)", flush=True)
        side = run_side(rows, tok, model, cfg)
        if base is None:
            base = side
        diff = compare_sides(rows, base, side, atol=1e-7, rtol=1e-5)
        oracle = weight_oracle(side, cfg)
        oracles.append(dict(name=name, **oracle))
        assert oracle["failures"] == 0, (name, oracle, side["summary"])
        runs.append(dict(name=name, changed_rows=diff["changed_rows"], changed_tokens=diff["changed_tokens"],
                         max_delta=diff["max_abs_delta"], stages=diff["stages"],
                         valid_targets=side["summary"]["valid_targets"], unresolved_rows=diff["unresolved_rows"],
                         unresolved_targets=side["summary"]["unresolved_count"]))
        print(runs[-1], flush=True)
    assert runs[1]["changed_tokens"] == 0 and runs[2]["changed_tokens"] > 0
    if len(rows) >= 4:
        assert runs[3]["changed_tokens"] > 0
    bench = dict(dataset="HuggingFaceH4/no_robots · test", source_url="https://huggingface.co/datasets/HuggingFaceH4/no_robots",
                 model=CHECKPOINT, rows=len(rows), valid_tokens=base["summary"]["valid_targets"], runs=runs,
                 notes="First rows in original test order. CPU FP32, 256-token right truncation, logical batch 4. Weight differences use absolute tolerance 1e-7 and relative tolerance 1e-5. This is a supervision regression benchmark.",
                 weight_oracle=oracles, data_revision=DATA_REV, model_revision=MODEL_REV, data_sha256=digest,
                 threads=a.threads, torch=torch.__version__, transformers=transformers.__version__, python=platform.python_version())
    showcase=dict(project="SFT Diff",repo="https://github.com/xingchenyd/sft-diff",case=case,benchmark=bench,
                  reproduce="sft-diff compare --model HuggingFaceTB/SmolLM2-135M-Instruct --revision "+MODEL_REV+" --data experiments/prime_2492.jsonl --a examples/header.json --b examples/baseline.json --out out/prime")
    save(a.output / "showcase.json", showcase)
    print(f"Evidence written to {a.output}")


if __name__ == "__main__":
    main()
