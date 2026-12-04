"""Capture actual TRL labels for examples/conversations.jsonl using its tiny tokenizer.

Install the optional integration with `python -m pip install 'trl==0.24.0'`.
Run twice with distinct output files, adding --include-prompt to one run, then
pass those paths to `sft-diff compare --labels-a ... --labels-b ...`.
"""

import argparse
from pathlib import Path

from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

from sftdiff.capture import CollatorCapture
from sftdiff.encoding import load_tokenizer, read_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Fresh JSONL output path.")
    parser.add_argument("--include-prompt", action="store_true", help="Supervise input prompt tokens as well.")
    args = parser.parse_args()
    rows = read_rows(Path(__file__).with_name("conversations.jsonl"))
    tok = load_tokenizer("tiny")
    features = []
    for row in rows:
        conversation = row["messages"]
        prompt = tok.apply_chat_template(conversation[:-1], tokenize=True, add_generation_prompt=False)
        full = tok.apply_chat_template(conversation, tokenize=True, add_generation_prompt=False)
        if full[:len(prompt)] != prompt or conversation[-1]["role"] != "assistant":
            raise ValueError("This example requires a token-prefix prompt and a final assistant turn")
        # The completion here is the entire serialized final turn, including its role header.
        features.append({"input_ids": full, "completion_mask": [0] * len(prompt) + [1] * (len(full) - len(prompt))})
    collator = DataCollatorForLanguageModeling(pad_token_id=tok.eos_token_id, completion_only_loss=not args.include_prompt)
    with CollatorCapture(args.out) as capture:
        batch = capture(collator, features, row_ids=[row["id"] for row in rows])
    targets = int((batch["labels"][:, 1:] != -100).sum())
    print(f"{len(rows)} conversations, {targets} effective targets, labels saved to {args.out}")


if __name__ == "__main__":
    main()
