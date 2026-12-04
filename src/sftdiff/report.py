"""Write portable comparison evidence, including a local text-safe HTML view."""
import html
import json
from pathlib import Path


def write_report(path, report):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False)
    (path / "report.json").write_text(payload + "\n", encoding="utf-8")
    esc = lambda x: html.escape(str(x))
    def value(token, stage):
        if not token:
            return "absent"
        if stage == "label_only":
            raw = token.get("token_id", "included") if token["supervised"] else -100
            return f"raw label {raw} · no_predecessor"
        number = token["measured_weight"]
        return f"{number:.8g}" if number is not None else token["status"]
    head = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>SFT Diff | Local report</title>
<style>body{max-width:1050px;margin:3rem auto;padding:0 1rem;font:16px/1.5 system-ui;color:#152534;background:#fafbfc}h1{font-size:2.2rem}details{background:white;padding:1rem;margin:.75rem 0;border:1px solid #c8d4d6;border-radius:.6rem}summary{cursor:pointer;font-weight:650;overflow-wrap:anywhere}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;margin:.7rem 0}th,td{text-align:left;border-bottom:1px solid #dde4e6;padding:.4rem}code{white-space:pre-wrap;overflow-wrap:anywhere}p{overflow-wrap:anywhere}.weight,.supervision{color:#854400}ol{padding-left:1.6rem}</style><h1>SFT Diff</h1>"""
    diff = report["diff"]
    head += """<style>.filter{display:inline-flex;align-items:center;gap:.4rem;margin:1rem 0}body:has(#only-changes:checked) tr[data-stage='unchanged']{display:none}kbd{font:inherit;font-weight:600}</style>"""
    blocks = [head, f"<p>{diff['changed_rows']} / {diff['row_count']} conversations changed · "
              f"{diff['changed_tokens']} token differences · {diff['unresolved_rows']} rows with unresolved comparisons.</p>",
              "<p>Weights are observed pre-optimizer cross-entropy coefficients. Character offsets are zero-based, end-exclusive.</p>"]
    if diff.get("label_only_tokens"):
        blocks.append(f"<p>Raw label audit: {diff['label_only_tokens']} first-position label difference(s). "
                      "Neither run has a preceding logit at these positions. "
                      "The audit preserves both labels and excludes them from the training-change count.</p>")
    if "valid_targets" in report["a"]["summary"] and "valid_targets" in report["b"]["summary"]:
        targets_a, targets_b = (report[side]["summary"]["valid_targets"] for side in ("a", "b"))
        blocks.append(f"<p>Effective training targets: A <b>{targets_a}</b> · B <b>{targets_b}</b>.</p>")
        if targets_a == 0 or targets_b == 0:
            blocks.append("<p><b>A configuration has no effective targets. Check its template, labels and truncation.</b></p>")
    if len(report.get("metadata", [])) == 2 and "config" in report["metadata"][0]:
        left, right = report["metadata"]
        blocks.append("<details><summary>Run settings and evidence</summary><div class='scroll'><table><tr><th>Setting</th><th>A</th><th>B</th></tr>")
        for key in ("model", "revision", "template_sha256", "data_sha256"):
            blocks.append(f"<tr><td>{esc(key)}</td><td>{esc(left.get(key))}</td><td>{esc(right.get(key))}</td></tr>")
        for key in sorted((left["config"].keys() | right["config"].keys()) - {"template"}):
            blocks.append(f"<tr><td>{esc(key)}</td><td>{esc(left['config'].get(key))}</td><td>{esc(right['config'].get(key))}</td></tr>")
        blocks.append("<tr><td>Imported labels SHA-256</td>")
        for side in (report["a"], report["b"]):
            proof = side.get("imported_labels") or {}
            blocks.append(f"<td>{esc(proof.get('sha256','Built-in mask'))}</td>")
        blocks.append("</tr></table></div></details>")
    blocks.append("<label class='filter'><input id='only-changes' type='checkbox' checked>Show only changes and unresolved positions</label>")
    for idx, row in enumerate(diff["rows"]):
        before = {x["key"]: x for x in report["a"]["rows"][idx]["tokens"]}
        after = {x["key"]: x for x in report["b"]["rows"][idx]["tokens"]}
        messages = report["sources"][idx]["messages"]
        audit = row.get("label_only", [])
        audit_note = f" · {len(audit)} raw label difference(s)" if audit else ""
        blocks.append(f"<details><summary>{esc(row['id'])} · {len(row['changes'])} differences or unresolved positions{audit_note}</summary><ol>")
        for msg in messages:
            blocks.append(f"<li><b>{esc(msg['role'])}</b> <code>{esc(msg['content'])}</code></li>")
        blocks.append("</ol><div class='scroll'><table><thead><tr><th>Source / span</th><th>Text</th><th>Stage</th><th>A</th><th>B</th></tr></thead><tbody>")
        kinds = {c["key"]: c["stage"] for c in row["changes"]}
        kinds.update((item["key"], "label_only") for item in audit)
        for key in dict.fromkeys([*before, *after]):
            old, new = before.get(key), after.get(key)
            t = old or new
            stage = kinds.get(key, "unchanged")
            message = f"message {t['message']}" if t['message'] is not None else "gap"
            location = f"{t['origin']} · {message} [{t['start']},{t['end']})"
            blocks.append(f"<tr data-stage='{esc(stage)}'><td>{esc(location)}</td><td><code>{esc(t['text'])}</code></td>"
                          f"<td class='{esc(stage)}'>{esc(stage)}</td><td>{esc(value(old, stage))}</td><td>{esc(value(new, stage))}</td></tr>")
        blocks.append("</tbody></table></div></details>")
    (path / "report.html").write_text("".join(blocks) + "</html>", encoding="utf-8")
