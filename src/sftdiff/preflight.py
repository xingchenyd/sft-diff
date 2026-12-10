"""Inspect the effective causal labels of one unpacked text configuration."""
import hashlib
import html
import json
from pathlib import Path

from . import __version__
from .encoding import encode, load_config, load_tokenizer, read_rows
from .import_labels import apply_labels


FINDINGS = {
    "zero_targets": "No effective next-token target remains",
    "truncated_assistant_content": "Assistant text removed by truncation",
    "assistant_targets_lost": "Assistant targets lost across the truncation boundary",
    "supervised_prompt": "Effective targets fully attributed to user or system text",
    "mixed_target": "Effective targets crossing a message and template boundary",
    "truncated_mixed": "Boundary-crossing tokens removed by truncation",
    "masked_assistant_eos": "Retained assistant end token masked",
    "first_assistant_eos": "Retained assistant end token has no predecessor",
    "supervised_tool_response": "External tool observations used as causal targets",
    "partial_turn_loss": "Some retained assistant turns have no effective targets",
    "missing_turn_eos": "Retained assistant turn lacks an identifiable effective EOS",
}


def _spans(tokens, messages):
    """Group neighboring findings within a source field; retain original positions."""
    groups = []
    for t in tokens:
        previous = groups[-1][-1] if groups else None
        if (previous and t["origin"] != "mixed" and previous["position"] + 1 == t["position"]
                and (previous["message"], previous["part"]) == (t["message"], t["part"])):
            groups[-1].append(t)
        else:
            groups.append([t])
    result = []
    for group in groups:
        first, last = group[0], group[-1]
        msg, start, end = first["message"], first["start"], last["end"]
        if first["origin"] == "content" and not messages[msg].get("tool_calls"):
            snippet = messages[msg]["content"][start:end]
        else:
            snippet = "".join(t["text"] for t in group)
        result.append({
            "message": msg, "role": first["role"], "origin": first["origin"],
            "part": first["part"], "start": start, "end": end,
            "first_position": first["position"], "last_position": last["position"],
            "snippet": snippet if len(snippet) <= 100 else snippet[:99] + "…",
        })
    return result


def inspect_row(source, encoded, tokenizer, imported):
    all_tokens, kept = encoded["all_tokens"], encoded["tokens"]
    messages = source["messages"]
    first_position = kept[0]["position"]
    targets = [t for t in kept[1:] if t["supervised"]]
    removed = [t for t in all_tokens if not t["retained"]]
    truncated_body = [t for t in removed if t["role"] == "assistant" and t["origin"] == "content"]
    prompt = [t for t in targets if t["role"] in {"user", "system"} and t["origin"] == "content"]
    tool_targets = [t for t in targets if t.get("tool_kind") == "response"]
    mixed_targets = [t for t in targets if t["origin"] == "mixed"]
    truncated_mixed = [t for t in removed if t["origin"] == "mixed"]

    # Native labels exist for the whole rendered sequence. Imported labels only
    # describe the retained span, so extrapolating a pre-truncation mask is unsafe.
    lost = None if imported and removed else [
        t for t in all_tokens
        if t["role"] == "assistant" and t["supervised"] and t["position"] > 0
        and (not t["retained"] or t["position"] == first_position)
    ]
    eos_by_message = {
        t["message"]: t for t in all_tokens if t["part"] == "eos"
        and t["token_id"] == tokenizer.eos_token_id and t["text"] == tokenizer.eos_token
    }
    eos, masked_eos, first_eos = [], [], []
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        token = eos_by_message.get(index)
        if token is None:
            status = "unobserved"
        elif not token["retained"]:
            status = "truncated"
        elif token["position"] == first_position:
            status = "no_predecessor"
            first_eos.append(token)
        elif not token["supervised"]:
            status = "masked"
            masked_eos.append(token)
        else:
            status = "target"
        eos.append({"message": index, "status": status, "position": token["position"] if token else None})

    findings = []
    if not targets:
        findings.append({"kind": "zero_targets", "count": 0, "spans": []})
    for kind, tokens in (
        ("truncated_assistant_content", truncated_body), ("assistant_targets_lost", lost),
        ("supervised_prompt", prompt), ("mixed_target", mixed_targets), ("truncated_mixed", truncated_mixed),
        ("masked_assistant_eos", masked_eos), ("first_assistant_eos", first_eos),
        ("supervised_tool_response", tool_targets),
    ):
        if tokens:
            findings.append({"kind": kind, "count": len(tokens), "spans": _spans(tokens, messages)})
    # A fully clipped or omitted turn is not evidence of an all-masked answer.
    body, counts = {}, {}
    for token in kept:
        if token["role"] == "assistant" and token["origin"] == "content":
            body.setdefault(token["message"], []).append(token)
    for token in targets:
        if token["role"] == "assistant":
            index = token["message"]
            counts[index] = counts.get(index, 0) + 1
    partial = [i for i in body if not counts.get(i)] if any(counts.get(i) for i in body) else []
    missing = [turn["message"] for turn in eos if len(eos) >= 2
               and turn["message"] in body and turn["status"] != "target"]
    for kind, indexes in (("partial_turn_loss", partial), ("missing_turn_eos", missing)):
        if indexes:
            findings.append({"kind": kind, "count": len(indexes), "messages": indexes,
                             "spans": _spans([t for i in indexes for t in body[i]], messages)})
    return {
        "id": source["id"], "rendered_tokens": len(all_tokens), "retained_tokens": len(kept),
        "retained_range": [first_position, kept[-1]["position"] + 1],
        "valid_targets": len(targets), "supervised_prompt_targets": len(prompt),
        "unattributed_mixed_targets": len(mixed_targets), "truncated_mixed_tokens": len(truncated_mixed),
        "truncated_assistant_content_tokens": len(truncated_body),
        "assistant_targets_lost": None if lost is None else len(lost),
        "masked_assistant_eos": len(masked_eos),
        "supervised_tool_response_targets": len(tool_targets),
        "partial_turn_loss": len(partial), "missing_turn_eos": len(missing),
        "unobserved_assistant_eos": sum(turn["status"] == "unobserved" for turn in eos),
        "assistant_eos": eos, "findings": findings,
    }


def preflight(rows, tokenizer, config, labels=None):
    export = None
    if labels is None:
        checked = [inspect_row(row, encode(row, tokenizer, config), tokenizer, imported=False) for row in rows]
    else:
        rows = list(rows)
        encoded = [encode(row, tokenizer, config) for row in rows]
        export = apply_labels(encoded, labels)
        checked = [inspect_row(row, sequence, tokenizer, imported=True) for row, sequence in zip(rows, encoded)]
    unknown = sum(row["assistant_targets_lost"] is None for row in checked)
    summary = {
        "rows": len(checked),
        "zero_target_rows": sum(row["valid_targets"] == 0 for row in checked),
        "truncated_rows": sum(row["retained_tokens"] < row["rendered_tokens"] for row in checked),
        "assistant_targets_lost": None if unknown else sum(row["assistant_targets_lost"] for row in checked),
        "unknown_pretruncation_label_rows": unknown,
    }
    for key in ("valid_targets", "supervised_prompt_targets", "unattributed_mixed_targets", "truncated_mixed_tokens", "truncated_assistant_content_tokens",
                "masked_assistant_eos", "unobserved_assistant_eos", "supervised_tool_response_targets",
                "partial_turn_loss", "missing_turn_eos"):
        summary[key] = sum(row[key] for row in checked)
    return {"format": "sft-diff-preflight", "schema_version": 1, "tool_version": __version__,
            "evidence": "tokenizer_labels", "label_source": "external" if labels is not None else "config",
            "imported_labels": export, "summary": summary, "rows": checked}


def _html(report):
    esc = html.escape
    summary = report["summary"]
    blocks = ['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SFT Diff | Label preflight</title><style>
html{background:#070c19;color:#edf3ff;font:16px/1.6 system-ui}body{max-width:58rem;margin:3rem auto;padding:0 1rem}
h1{line-height:1.15}h2{font-size:1.2rem}h2,summary{color:#4af2e3}details{border-top:1px solid #53647b;padding:.65rem 0}
summary{cursor:pointer}small{color:#bdcce1}code{white-space:pre-wrap}p,li,summary{overflow-wrap:anywhere}
</style><main><h1>SFT Diff · Label preflight</h1><p>This report inspects tokenization, truncation and causal labels.
Model weights were not loaded. Gradient weights and answer quality are unmeasured.</p>''',
              f"<p><b>{summary['rows']:,}</b> conversations · <b>{summary['valid_targets']:,}</b> effective targets · "
              f"<b>{summary['zero_target_rows']:,}</b> conversations without an effective target.</p>",
              f"<p>Effective targets fully attributed to user or system text: {summary['supervised_prompt_targets']:,}. "
              f"Identified assistant end tokens left masked: {summary['masked_assistant_eos']:,}. "
              f"Assistant turns with no identifiable immediate end token: {summary['unobserved_assistant_eos']:,}.</p>",
              f"<p>Supervised tool observation tokens: {summary['supervised_tool_response_targets']:,}. "
              f"Retained turns with selective supervision loss: {summary['partial_turn_loss']:,}. "
              f"Multi-turn responses missing effective EOS: {summary['missing_turn_eos']:,}.</p>",
              "<p>These observations depend on the intended objective. Positions count from zero and ranges exclude their right endpoint. "
              "Content character ranges refer to original messages. Template ranges are relative to the gap between messages.</p>"]
    if summary["unattributed_mixed_targets"] or summary["truncated_mixed_tokens"]:
        blocks.append(f"<p>{summary['unattributed_mixed_targets']:,} effective targets and "
                      f"{summary['truncated_mixed_tokens']:,} clipped tokens cross a message and template boundary. "
                      "Their snippets contain source characters. Counts for individual roles exclude these tokens.</p>")
    if summary["unknown_pretruncation_label_rows"]:
        blocks.append("<p>Exported labels cover retained tokens only. Pre-truncation supervision is unknown for clipped exports.</p>")
    # Lead with the conversations a reader will most often want to investigate.
    for row in sorted(report["rows"], key=lambda r: (r["valid_targets"] > 0, not r["findings"])):
        blocks.append(f"<details><summary>{esc(str(row['id']))} · {row['valid_targets']} effective targets</summary>"
                      f"<p>Retained input positions [{row['retained_range'][0]}, {row['retained_range'][1]}) "
                      f"of {row['rendered_tokens']}.</p>")
        for issue in row["findings"]:
            blocks.append(f"<h2>{FINDINGS[issue['kind']]}</h2>")
            if issue["spans"]:
                blocks.append("<ul>")
                for span in issue["spans"]:
                    blocks.append(f"<li><code>{esc(span['snippet'])}</code> <small>tokens {span['first_position']}–{span['last_position']}, "
                                  f"message {span['message']}, {span['origin']} [{span['start']}, {span['end']})</small></li>")
                blocks.append("</ul>")
        for turn in row["assistant_eos"]:
            blocks.append(f"<p>Assistant turn at message {turn['message']} · end token: {turn['status']}.</p>")
        blocks.append("</details>")
    return "".join(blocks) + "</main></html>"


def run_preflight(args):
    config = load_config(args.config)
    tokenizer = load_tokenizer(args.model, args.revision)
    report = preflight(read_rows(args.data), tokenizer, config, args.labels)
    report["metadata"] = {
        "tokenizer": args.model, "requested_revision": args.revision,
        "template_sha256": hashlib.sha256(tokenizer.get_chat_template(config.get("template")).encode()).hexdigest(),
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(), "config": config,
    }
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    (output / "preflight.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    (output / "preflight.html").write_text(_html(report), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(f"Preflight: {output / 'preflight.html'} and {output / 'preflight.json'}")
    return int(args.fail_on_zero_targets and report["summary"]["zero_target_rows"] > 0)
