"""Replay, record and compare SFT supervision evidence."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

from . import __version__
from .compare import compare_sides, run_side
from .encoding import load_config, load_tokenizer, read_rows
from .measure import load_model
from .report import write_report


def checkpoint_provenance(identifier, model):
    if identifier == "tiny":
        return {"kind":"random-demo", "seed":17, "architecture":model.config.model_type,
                "context":model.config.max_position_embeddings}
    directory = Path(identifier)
    if directory.is_dir():
        files = sorted(directory.glob("model*.safetensors")) or sorted(directory.glob("pytorch_model*.bin"))
        hashes = {}
        for file in files:
            digest = hashlib.sha256()
            with file.open("rb") as fh:
                for data in iter(lambda: fh.read(4 << 20), b""):
                    digest.update(data)
            hashes[file.name] = digest.hexdigest()
        if not hashes:
            raise ValueError("Cannot identify the local checkpoint weights for comparison")
        return {"kind":"local", "weight_files_sha256":hashes, "architecture":model.config.model_type,
                "config_sha256":hashlib.sha256((directory/"config.json").read_bytes()).hexdigest()}
    return {"kind":"hub", "repository":identifier, "resolved_revision":getattr(model.config, "_commit_hash", None),
            "architecture":model.config.model_type}


def arguments():
    parser = argparse.ArgumentParser(prog="sft-diff", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="action", required=True)
    compare = sub.add_parser("compare", help="Replay two configurations on a shared checkpoint")
    record = sub.add_parser("record", help="Record a single configuration in this environment")
    diff = sub.add_parser("diff", help="Compare two recorded snapshots without loading model weights")
    preflight = sub.add_parser("preflight", help="Inspect training labels using only a tokenizer")
    for command in (compare, record, preflight):
        command.add_argument("--data", required=True, type=Path, help="JSONL conversations")
        command.add_argument("--model", required=True, help="Hub model, local directory or tiny")
        command.add_argument("--revision", help="Hub repository revision")
    for command in (compare, record):
        command.add_argument("--threads", type=int, default=4)
        command.add_argument("--stream-weights", action="store_true",
                             help="Load local Qwen3/Llama safetensors by module for CPU FP32 logits replay")
    for command in (record, preflight):
        command.add_argument("--config", required=True, type=Path)
        command.add_argument("--labels", type=Path, help="External collator labels in JSONL")
    record.add_argument("--out", required=True, type=Path, help="Snapshot JSON file")
    preflight.add_argument("--out", required=True, type=Path, help="Local preflight report directory")
    preflight.add_argument("--policy", type=Path, help="JSON file of inclusive limits for label checks")
    preflight.add_argument("--lengths", nargs="+", type=int, metavar="N",
                           help="Preview coverage at these lengths using the same tokenizer (without --labels)")
    preflight.add_argument("--fail-on-zero-targets", action="store_true",
                           help="Exit 1 after writing the report if any conversation has no effective target")
    for command in (compare, diff):
        command.add_argument("--a", required=True, type=Path)
        command.add_argument("--b", required=True, type=Path)
        command.add_argument("--out", required=True, type=Path, help="Report directory")
        command.add_argument("--fail-on-change", action="store_true",
                             help="Exit 1 on a change, 2 on unresolvable evidence")
        command.add_argument("--atol", type=float, default=0.0, help="Absolute coefficient tolerance (default zero)")
        command.add_argument("--rtol", type=float, default=1e-5, help="Relative coefficient tolerance")
    for label in ("a", "b"):
        compare.add_argument(f"--labels-{label}", type=Path, help=f"External collator labels for {label.upper()}")
    return parser


def snapshot(args, rows, tok, model, config, labels, runtime):
    return dict(format="sft-diff-snapshot", schema_version=1, tool_version=__version__,
                model=args.model, revision=args.revision, runtime=runtime,
                sources=[{"id":r["id"], "messages":r["messages"]} for r in rows],
                data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(), config=config,
                template_sha256=hashlib.sha256(tok.get_chat_template(config.get("template")).encode()).hexdigest(),
                side=run_side(rows, tok, model, config, labels))


def combine(left, right, out, fail_on_change, atol=0.0, rtol=1e-5):
    if any(s.get("format") != "sft-diff-snapshot" or s.get("schema_version") != 1 for s in (left, right)):
        raise ValueError("Expected two schema version 1 sft-diff snapshots")
    if left["sources"] != right["sources"]:
        raise ValueError("Both snapshots must have identical source IDs, messages and order")
    if left.get("runtime") or right.get("runtime"):
        lhs, rhs = left.get("runtime", {}), right.get("runtime", {})
        if not lhs.get("tokenizer_sha256") or lhs.get("tokenizer_sha256") != rhs.get("tokenizer_sha256"):
            raise ValueError("Snapshots must use the same tokenizer backend and token IDs")
        if not lhs.get("checkpoint") or lhs.get("checkpoint") != rhs.get("checkpoint"):
            raise ValueError("Snapshots must identify the same checkpoint; use the same pinned Hub model or identical local weight files")
    a, b = left["side"], right["side"]
    sources = left["sources"]
    diff = compare_sides(sources, a, b, atol, rtol)
    sides = [{k:v for k,v in snap.items() if k not in {"sources","side"}} for snap in (left, right)]
    report = dict(schema_version=1, tool_version=__version__, metadata=sides,
                  sources=sources, a=a, b=b, diff=diff)
    write_report(out, report)
    print(json.dumps({k:v for k,v in diff.items() if k != "rows"}, indent=2))
    print(f"Reports: {out / 'report.html'} and {out / 'report.json'}")
    if fail_on_change and (diff["unresolved_rows"] or a["summary"]["unresolved_count"] or b["summary"]["unresolved_count"]):
        return 2
    return int(fail_on_change and diff["changed_tokens"] > 0)


def main(argv=None):
    parser = arguments()
    args = parser.parse_args(argv)
    if args.action == "diff":
        return combine(*(json.loads(p.read_text(encoding="utf-8")) for p in (args.a, args.b)),
                       args.out, args.fail_on_change, args.atol, args.rtol)
    if args.action == "preflight":
        from .preflight import run_preflight
        try:
            return run_preflight(args)
        except (OSError, ValueError) as exc:
            parser.error(f"preflight: {exc}")
    import torch
    import transformers
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    rows = read_rows(args.data)
    paths = [args.config] if args.action == "record" else [args.a, args.b]
    labels = [args.labels] if args.action == "record" else [args.labels_a, args.labels_b]
    configs = [load_config(path) for path in paths]
    tok = load_tokenizer(args.model, args.revision)
    max_length = max(c["max_length"] for c in configs)
    if args.stream_weights:
        from .streaming import load_streamed_model
        if any(c["measure_parameter_gradients"] for c in configs):
            parser.error("--stream-weights only supports logits gradients")
        try:
            model = load_streamed_model(args.model)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    else:
        model = load_model(args.model, revision=args.revision, vocab_size=len(tok), max_positions=max(512, max_length))
    limit = getattr(model.config, "max_position_embeddings", None)
    if limit and max_length > limit:
        parser.error(f"max_length {max_length} exceeds checkpoint context limit {limit}")
    backend = json.loads(tok.backend_tokenizer.to_str())
    for key in ("padding", "truncation"):
        backend.pop(key, None)
    tokenizer_hash = hashlib.sha256(json.dumps(backend, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    runtime = dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
                   device="cpu", dtype="float32", threads=args.threads, checkpoint=checkpoint_provenance(args.model, model),
                   tokenizer_sha256=tokenizer_hash, weight_loading="streamed" if args.stream_weights else "resident")
    snapshots = [snapshot(args, rows, tok, model, conf, file, runtime) for conf, file in zip(configs, labels)]
    if args.action == "record":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(snapshots[0], ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Snapshot: {args.out}")
        return 0
    return combine(*snapshots, args.out, args.fail_on_change, args.atol, args.rtol)


if __name__ == "__main__":
    raise SystemExit(main())
