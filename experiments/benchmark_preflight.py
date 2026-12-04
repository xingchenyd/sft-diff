"""Check tokenizer-only counts against the pinned SmolLM2 ChatML format at three cutoffs."""

import argparse
import json
from pathlib import Path

from fetch_public_inputs import DATA_REPO, DATA_REV, MODEL_FILES, MODEL_REPO, MODEL_REV, digest
from sftdiff.cli import main as cli
from sftdiff.encoding import load_tokenizer, read_rows


ROOT = Path(__file__).resolve().parents[1]
DATA_HASH = "912479b7f1d0d2b30bea5cf87c4cb51026e39564afaac83e43a7870782bfee2b"


def reference_targets(row, tokenizer):
    # An independent reference for this exact ChatML revision. Construct its
    # message boundaries directly, without using SFT Diff's source alignment.
    messages = row["messages"]
    if messages[0]["role"] != "system":
        messages = [{"role": "system", "content": "You are a helpful AI assistant named SmolLM, trained by Hugging Face"}, *messages]
    text = ""
    spans = []
    for message in messages:
        text += "<|im_start|>" + message["role"] + "\n"
        start = len(text)
        text += message["content"]
        end = len(text)
        text += "<|im_end|>"
        if message["role"] == "assistant":
            spans.extend([(start, end), (end, len(text))])
        text += "\n"
    tokens = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if tokens.input_ids != tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=False):
        raise ValueError(f"Reference renderer disagrees with the pinned tokenizer for {row['id']}")
    return [i for i, (start, end) in enumerate(tokens.offset_mapping)
            if i > 0 and any(lo <= start < end <= hi for lo, hi in spans)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Local directory for reports and shareable aggregate")
    args = parser.parse_args()
    if digest(args.data) != DATA_HASH:
        parser.error("Expected the pinned no_robots test slice")
    for filename in ("tokenizer_config.json", "tokenizer.json", "special_tokens_map.json", "config.json"):
        if digest(args.tokenizer / filename) != MODEL_FILES[filename]:
            parser.error(f"Expected the pinned SmolLM2 tokenizer: {filename}")
    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(str(args.tokenizer))
    rows = read_rows(args.data)
    expected = {row["id"]: reference_targets(row, tokenizer) for row in rows}
    base_config = json.loads((ROOT / "examples/baseline.json").read_text(encoding="utf-8"))
    runs = []
    for limit in (128, 256, 512):
        cfg = args.out / f"config-{limit}.json"
        cfg.write_text(json.dumps({**base_config, "max_length": limit}), encoding="utf-8")
        dest = args.out / str(limit)
        cli(["preflight", "--model", str(args.tokenizer), "--data", str(args.data),
             "--config", str(cfg), "--out", str(dest)])
        report = json.loads((dest / "preflight.json").read_text(encoding="utf-8"))
        oracle_counts = {rid: sum(i < limit for i in positions) for rid, positions in expected.items()}
        observed = {row["id"]: row["valid_targets"] for row in report["rows"]}
        if len(report["rows"]) != len(rows) or observed != oracle_counts:
            raise ValueError(f"Per-conversation target counts disagree at max_length={limit}")
        summary = report["summary"]
        runs.append({"max_length": limit, "rows": len(rows), "zero_target_rows": summary["zero_target_rows"],
                     "valid_targets": summary["valid_targets"], "truncated_rows": summary["truncated_rows"],
                     "oracle_rows_matched": len(observed)})
    aggregate = {"dataset": DATA_REPO, "data_revision": DATA_REV, "data_sha256": DATA_HASH,
                 "tokenizer": MODEL_REPO, "tokenizer_revision": MODEL_REV, "mask": base_config["mask"],
                 "truncation_side": "right", "evidence": "tokenizer_labels", "runs": runs}
    (args.out / "aggregate.json").write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
