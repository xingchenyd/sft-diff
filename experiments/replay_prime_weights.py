"""Replay the genuine, imported renderer masks on the pretrained Qwen3-0.6B."""

import argparse
import json
import math
import platform
from pathlib import Path

import torch
import transformers

from fetch_public_inputs import QWEN_FILES, QWEN_REPO, QWEN_REV, digest
from sftdiff.compare import compare_sides, run_side
from sftdiff.encoding import load_config, load_tokenizer, read_rows
from sftdiff.measure import load_model


HERE = Path(__file__).resolve().parent


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def check_side(side, upstream):
    tokens = side["rows"][0]["tokens"]
    assert [t["token_id"] for t in tokens] == upstream["token_ids"]
    labels = upstream["loss_mask"]
    assert [t["supervised"] for t in tokens] == labels
    n = sum(labels[1:])
    assert n in (8, 12) and tokens[0]["status"] == "no_predecessor"
    expected = [1.0 / n if allowed else 0.0 for allowed in labels]
    unknown, diffs = [], []
    for token, weight in zip(tokens[1:], expected[1:]):
        if token["measured_weight"] is None:
            unknown.append({"position": token["position"], "status": token["status"]})
        else:
            error = abs(token["measured_weight"] - weight)
            assert error <= 1e-6, (token["position"], token["measured_weight"], weight)
            diffs.append(error)
    assert side["summary"]["valid_targets"] == n
    assert sum(labels[item["position"]] for item in unknown) == side["summary"]["unresolved_count"]
    targets = [t for t in tokens[1:] if t["supervised"]]
    weight_sum = math.fsum(t["measured_weight"] for t in targets if t["measured_weight"] is not None)
    answer_sum = math.fsum(t["measured_weight"] for t in targets if t["measured_weight"] is not None
                           and t["origin"] == "content" and t["role"] == "assistant")
    # Report no share if even one target lacks an identifiable coefficient.
    summary = dict(supervised=n, template_tokens=sum(t["origin"] == "template" for t in targets),
                   answer_weight=None if side["summary"]["unresolved_count"] or not weight_sum else answer_sum / weight_sum,
                   unresolved_targets=side["summary"]["unresolved_count"], loss=side["steps"][0]["loss"])
    audit = dict(causal_positions=len(tokens)-1, measured_or_zero=len(diffs), unknown=unknown,
                 max_abs_error=max(diffs, default=None), reference_target_coefficient=1.0/n)
    return summary, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="Local Qwen3-0.6B checkpoint from fetch_public_inputs.py --only qwen")
    p.add_argument("--out", type=Path, default=HERE.parent / "out" / "prime-weights")
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    for name, expected in QWEN_FILES.items():
        if digest(args.model / name) != expected:
            raise ValueError(f"{name} does not match {QWEN_REPO}@{QWEN_REV}")
    torch.set_num_threads(args.threads)
    evidence = json.loads((HERE / "prime_2492_evidence.json").read_text(encoding="utf-8"))
    rows = read_rows(HERE / "prime_2492.jsonl")
    cfg = load_config(HERE / "prime_replay.json")
    model = load_model(args.model, local_files_only=True)
    tokenizer = load_tokenizer(str(args.model))
    sides, runs, checks = [], [], []
    names = {"before": {"en": "Before the renderer fix", "zh": "修复前"},
             "after": {"en": "After the renderer fix", "zh": "修复后"}}
    for label in ("before", "after", "before", "after"):
        side = run_side(rows, tokenizer, model, cfg, labels_file=HERE / f"prime_labels_{label}.jsonl")
        summary, audit = check_side(side, evidence[label])
        print(f"{label}: {summary} oracle={audit}", flush=True)
        sides.append(side)
        runs.append({"name": names[label], **summary})
        checks.append(audit)
    restored = sides[0] == sides[2] and sides[1] == sides[3]
    assert restored, "A/B/A/B did not restore identical records, statuses and native losses"
    left, right = sides[0]["rows"][0]["tokens"], sides[1]["rows"][0]["tokens"]
    event_tokens = []
    for i, (old, new) in enumerate(zip(left, right)):
        if evidence["after"]["message_indices"][i] != 1:
            continue
        event_tokens.append(dict(position=i, text=old["text"], role="assistant", origin=old["origin"],
                                 before=old["measured_weight"], after=new["measured_weight"],
                                 before_status=old["status"], after_status=new["status"]))
    case = dict(
        title={"en": "Which tokens did the Qwen renderer train on?", "zh": "Qwen 渲染器把哪些词元算进了训练损失？"},
        description={"en": "Original masks from the two revisions behind Prime-RL #2492, replayed on Qwen3-0.6B with the upstream test dialogue.",
                     "zh": "用 Prime-RL #2492 修复前后的原版渲染器生成标签，在 Qwen3-0.6B 上对同一条上游测试对话反传。"},
        source_url=evidence["issue"], model=QWEN_REPO, model_revision=QWEN_REV,
        runs=runs[:2], tokens=event_tokens, restored=restored,
        notes={"en": "The inspector shows positions attributed to the assistant. The answer share covers the three tokens in “Hello world!”. Both masks retain the empty think block and turn-end token. Four CPU FP32 loss backward passes stopped at logits, with frozen weights across runs. No optimizer update.",
               "zh": "对照显示归属于助手消息的词元。正文占比只统计 Hello world! 的三个词元。两个版本都保留了空的思考标记和回合结束符。CPU 上四次 FP32 反传在 logits 处截止，全程使用相同权重，无优化器更新。"})
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "case.json", case)
    write(args.out / "measurement.json", dict(sequence=["before", "after", "before", "after"], runs=runs, oracle=checks,
          before=sides[0], after=sides[1], diff=compare_sides(rows, sides[0], sides[1]), restored=restored,
          model=QWEN_REPO, model_revision=QWEN_REV, weight_sha256=QWEN_FILES["model.safetensors"],
          inputs_sha256={name: digest(HERE / name) for name in
                         ("prime_2492.jsonl", "prime_labels_before.jsonl", "prime_labels_after.jsonl",
                          "prime_2492_evidence.json", "prime_replay.json")},
          python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
          threads=args.threads, num_parameters=model.num_parameters(), device="cpu", dtype="float32"))


if __name__ == "__main__":
    main()
