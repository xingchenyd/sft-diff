"""Inspect the effective causal labels of one unpacked text configuration."""
from bisect import bisect_left, bisect_right
import hashlib
import html
import json
from pathlib import Path

from . import __version__
from .encoding import encode, load_config, load_tokenizer, read_rows
from .import_labels import apply_labels
from .policy import RULES, evaluate_policy, load_policy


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


def _coverage(sweep, sequence, side):
    """Count targets at each length from one full tokenization, before any external masks."""
    tokens = sequence["all_tokens"]
    size = len(tokens)
    positions = [t["position"] for t in tokens if t["supervised"] and t["position"] > 0]
    for run in sweep:
        limit = run["max_length"]
        if side == "right":
            count = bisect_left(positions, limit)
        else:
            # The first retained position has no causal predecessor, even when labelled.
            count = len(positions) - bisect_right(positions, size - limit)
        run["rows"] += 1
        run["truncated_rows"] += int(size > limit)
        run["zero_target_rows"] += int(count == 0)
        run["valid_targets"] += count


def _preview_lengths(lengths, labels):
    if lengths is None:
        return []
    if labels is not None:
        raise ValueError("--lengths cannot be combined with --labels: exported labels cover one retained span")
    values = list(lengths)
    if not values or any(type(n) is not int or n < 1 for n in values):
        raise ValueError("--lengths requires positive integers")
    return sorted(set(values))


def preflight(rows, tokenizer, config, labels=None, *, lengths=None):
    sweep = [dict(max_length=n, rows=0, truncated_rows=0, zero_target_rows=0, valid_targets=0)
             for n in _preview_lengths(lengths, labels)]
    export = None
    if labels is None:
        checked = []
        for row in rows:
            sequence = encode(row, tokenizer, config)
            if sweep:
                _coverage(sweep, sequence, config["truncation_side"])
            checked.append(inspect_row(row, sequence, tokenizer, imported=False))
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
    report = {"format": "sft-diff-preflight", "schema_version": 1, "tool_version": __version__,
              "evidence": "tokenizer_labels", "label_source": "external" if labels is not None else "config",
              "imported_labels": export, "summary": summary, "rows": checked}
    if sweep:
        if not checked:
            raise ValueError("cannot preview lengths without conversations")
        for run in sweep:
            run["zero_target_ratio"] = run["zero_target_rows"] / run["rows"]
        report["length_sweep"] = sweep
    return report


def _checks_html(report):
    """Keep the decision visible before the conversation details, even on small screens."""
    blocks = []
    config = report.get("metadata", {}).get("config")
    if config and ("policy" in report or "length_sweep" in report):
        blocks.append(f'<p>Configured length: {config["max_length"]:,} · '
                      f'truncation side: {html.escape(config["truncation_side"])} · '
                      f'labels: {html.escape(report["label_source"])}.</p>')
    if "policy" in report:
        gate = report["policy"]
        status = "passed" if gate["passed"] else "failed"
        blocks.append(f'<section class="{status}"><h2>Policy {status}</h2><ul>')
        for item in gate["checks"]:
            result = "PASS" if item["passed"] else "FAIL"
            rule = item["rule"]
            blocks.append(f'<li><b>{result}</b> · {RULES[rule]} · observed {item["actual"]}, '
                          f'maximum {item["limit"]} <small>({rule})</small>')
            if item["example_ids"]:
                ids = ", ".join(f"<code>{html.escape(str(rid))}</code>" for rid in item["example_ids"])
                blocks.append(f"<br>Examples: {ids}")
            blocks.append("</li>")
        blocks.append("</ul></section>")
    if "length_sweep" in report:
        blocks.append("<h2>Length preview</h2><p>Only the configured length is used for policy checks.</p>"
                      "<table><thead><tr><th>Length</th><th>Clipped</th><th>Zero targets</th>"
                      "<th>Targets</th></tr></thead><tbody>")
        for run in report["length_sweep"]:
            blocks.append(f'<tr><td>{run["max_length"]:,}</td><td>{run["truncated_rows"]:,}</td>'
                          f'<td>{run["zero_target_rows"]:,} / {run["rows"]:,} ({run["zero_target_ratio"]:.2%})</td>'
                          f'<td>{run["valid_targets"]:,}</td></tr>')
        blocks.append("</tbody></table>")
    return "".join(blocks)


def _html(report):
    esc = html.escape
    summary = report["summary"]
    blocks = ['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SFT Diff | Label preflight</title><style>
html{background:#070c19;color:#edf3ff;font:16px/1.6 system-ui}body{max-width:58rem;margin:3rem auto;padding:0 1rem}
h1{line-height:1.15}h2{font-size:1.2rem}h2,summary{color:#4af2e3}details{border-top:1px solid #53647b;padding:.65rem 0}
summary{cursor:pointer}small{color:#bdcce1}code{white-space:pre-wrap}p,li,summary{overflow-wrap:anywhere}
.failed h2{color:#ffb59f}table{width:100%;border-collapse:collapse;font-size:.9rem;overflow-wrap:anywhere}
td,th{text-align:right;border-bottom:1px solid #53647b;padding:.35rem .2rem}
</style><main><h1>SFT Diff · Label preflight</h1><p>This report inspects tokenization, truncation and causal labels.
Model weights were not loaded. Gradient weights and answer quality are unmeasured.</p>''',
              f"<p><b>{summary['rows']:,}</b> conversations · <b>{summary['valid_targets']:,}</b> effective targets · "
              f"<b>{summary['zero_target_rows']:,}</b> conversations without an effective target.</p>",
              _checks_html(report),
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
    limits, policy_hash = load_policy(args.policy) if args.policy is not None else ({}, None)
    if args.fail_on_zero_targets:
        limits["max_zero_target_ratio"] = 0
    _preview_lengths(args.lengths, args.labels)  # Reject bad combinations before loading a tokenizer.
    config = load_config(args.config)
    tokenizer = load_tokenizer(args.model, args.revision)
    report = preflight(read_rows(args.data), tokenizer, config, args.labels, lengths=args.lengths)
    if limits:
        report["policy"] = dict(evaluate_policy(report, limits), sha256=policy_hash,
                                fail_on_zero_targets=args.fail_on_zero_targets)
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
    for run in report.get("length_sweep", []):
        print(f'Length {run["max_length"]}: {run["zero_target_rows"]}/{run["rows"]} zero-target rows, '
              f'{run["valid_targets"]} effective targets, {run["truncated_rows"]} clipped rows')
    if limits:
        for check in report["policy"]["checks"]:
            status = "PASS" if check["passed"] else "FAIL"
            print(f'{status} {check["rule"]}: observed {check["actual"]}, maximum {check["limit"]}')
    print(f"Preflight: {output / 'preflight.html'} and {output / 'preflight.json'}")
    return int("policy" in report and not report["policy"]["passed"])
