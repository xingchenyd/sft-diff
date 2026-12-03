"""Execute the untouched Qwen3 renderer before and after upstream PR 33."""

import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

from fetch_public_inputs import fetch


BEFORE = "562db77effecca3410f3674cb2a29db7155059b6"
AFTER = "01aeb004b8308e57f24c9ee5f9b81f6cff86fc10"
TOKENIZER_REV = "b968826d9c46dd6066d109eabc6255188de91218"
TOKENIZER_FILES = {
    "config.json": "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}
UPSTREAM = "https://github.com/PrimeIntellect-ai/renderers.git"
FIXTURE = Path(__file__).with_name("prime_2492.jsonl")


def checkout(path, rev):
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=path.parent) as staging:
            fresh = Path(staging) / "checkout"
            subprocess.run(["git", "init", "--quiet", str(fresh)], check=True)
            subprocess.run(["git", "-C", str(fresh), "fetch", "--quiet", "--depth=1", UPSTREAM, rev], check=True)
            subprocess.run(["git", "-C", str(fresh), "checkout", "--quiet", "--detach", rev], check=True)
            if not path.exists():
                fresh.replace(path)
    checked_out = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if checked_out != rev:
        raise ValueError(f"{path} has {checked_out} rather than pinned revision {rev}")
    subprocess.run(["git", "-C", str(path), "diff", "--exit-code", "HEAD", "--", "renderers", "tests"], check=True)


def measure(path, tokenizer_dir, rev):
    sys.path.insert(0, str(path.resolve()))
    import renderers
    import transformers
    from transformers import AutoTokenizer

    assert Path(renderers.__file__).resolve().parent == (path / "renderers").resolve()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True, trust_remote_code=False)
    renderer = renderers.Qwen3Renderer(tokenizer)
    messages = json.loads(FIXTURE.read_text(encoding="utf-8"))["messages"]
    rendered = renderer.render(messages)
    ids, mask = renderers.build_training_sample(renderer, messages, role_to_mask=lambda message: message["role"] == "assistant")
    assert ids == rendered.token_ids and len(ids) == len(mask)
    template_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    assert list(template_ids) == ids, "Official HF chat template and renderer disagree on this fixture"
    tests_run = []
    if rev == AFTER:
        tests = runpy.run_path(str(path / "tests" / "test_sampled_mask.py"))
        for name, fn in tests.items():
            if name.startswith("test_sampled_mask_"):
                fn("Qwen/Qwen3-8B", renderer)
                tests_run.append(name)
    print(json.dumps({
        "renderer_commit": rev, "token_ids": ids, "token_pieces": tokenizer.convert_ids_to_tokens(ids),
        "message_indices": rendered.message_indices, "loss_mask": mask, "n_trainable": sum(mask),
        "tokenizer_class": type(tokenizer).__name__, "transformers": transformers.__version__,
        "equals_official_chat_template_ids": True, "upstream_tests_passed": tests_run
    }))


def execute(cache, out):
    tokenizer_dir = cache / "qwen3-8b-tokenizer"
    for name, expected in TOKENIZER_FILES.items():
        fetch(f"https://huggingface.co/Qwen/Qwen3-8B/resolve/{TOKENIZER_REV}/{name}", tokenizer_dir / name, expected)
    measured = []
    for label, rev in (("before", BEFORE), ("after", AFTER)):
        path = cache / f"renderers-{label}"
        checkout(path, rev)
        proc = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(path),
                               str(tokenizer_dir), rev], text=True, encoding="utf-8", capture_output=True)
        if proc.returncode:
            raise RuntimeError(proc.stderr or proc.stdout)
        measured.append(json.loads(proc.stdout))
    before, after = measured
    assert before["token_ids"] == after["token_ids"], "tokenization changed: inspect and align before comparing"
    changes = [i for i, (left, right) in enumerate(zip(before["loss_mask"], after["loss_mask"])) if left != right]
    assert changes and all(before["loss_mask"][i] and not after["loss_mask"][i] for i in changes)
    assert all(after["message_indices"][i] == 1 for i in changes)
    assert after["n_trainable"] > 0
    report = {
        "issue": "https://github.com/PrimeIntellect-ai/prime-rl/issues/2492",
        "upstream_fix": "https://github.com/PrimeIntellect-ai/renderers/pull/33",
        "downstream_closure": "https://github.com/PrimeIntellect-ai/prime-rl/pull/2518",
        "fixture": FIXTURE.name, "tokenizer_id": "Qwen/Qwen3-8B", "tokenizer_revision": TOKENIZER_REV,
        "renderer": "Qwen3Renderer (default constructor options)", "before": before, "after": after,
        "flipped_positions_zero_based": changes, "flipped_token_pieces": [after["token_pieces"][i] for i in changes]
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    row_id = json.loads(FIXTURE.read_text(encoding="utf-8"))["id"]
    for side, result in (("before", before), ("after", after)):
        ids = result["token_ids"]
        labels = [t if supervised else -100 for t, supervised in zip(ids, result["loss_mask"])]
        record = {"id": row_id, "input_ids": ids, "labels": labels}
        path = out.with_name(f"prime_labels_{side}.jsonl")
        path.write_text(json.dumps(record, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"Trainable positions {before['n_trainable']} -> {after['n_trainable']}; mask flips {changes}; report {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(os.getenv("LOCALAPPDATA", Path.home() / ".cache")) / "sft-diff-cache")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "prime_2492_evidence.json")
    parser.add_argument("--worker", nargs=3, metavar=("CHECKOUT", "TOKENIZER", "REV"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        measure(Path(args.worker[0]), Path(args.worker[1]), args.worker[2])
    else:
        execute(args.cache, args.out)
