"""Assemble Pages data and the README chart from verified benchmark and case runs."""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
QWEN = "c1899de289a04d12100db370d81485cdf75e47ca"


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def chart(case, bench):
    """Draw directly from the measured runs and the three benchmark contrasts."""
    comparisons = bench["runs"][1:]
    labels = {
        "Equivalent microbatch split": "等价地拆分小批次",
        "Assistant header supervised": "把助手角色头纳入监督",
        "Mean of microbatch means": "让各小批次损失等权",
    }
    case_rows = case["runs"][:2]
    answer = "".join(token["text"] for token in case["tokens"] if token["origin"] == "content")

    def value(run):
        share = run["answer_weight"]
        return "未测得" if share is None else f"{share:.1%}"

    descriptions = [
        f'{run["name"]["zh"]}，{run["supervised"]} 个监督词元，正文占 {value(run)}。'
        for run in case_rows
    ]
    for run in comparisons:
        stages = run["stages"]
        descriptions.append(
            f'{labels[run["name"]]}，{bench["rows"]} 条中 {run["changed_rows"]} 条有变化，'
            f'{stages.get("supervision", 0)} 个词元监督状态改变，'
            f'{stages.get("weight", 0)} 个词元仅权重改变。'
        )

    def label(x, y, content, style, anchor="start"):
        return (f'<text x="{x}" y="{y}" class="{style}" text-anchor="{anchor}">'
                f'{escape(str(content))}</text>')

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="820" height="520" viewBox="0 0 820 520"'
        ' xml:lang="zh-CN" role="img" aria-labelledby="title desc">',
        '<title id="title">正文的训练权重与三组配置对照</title>',
        '<desc id="desc">' + escape(" ".join(descriptions)) + '</desc>',
        '''<style>
text {font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif;fill:#edf5ff}
.heading {font-size:27px;font-weight:700}
.caption,.column {font-size:15px;fill:#b6c7de}
.row {font-size:18px}
.value,.count,.scale {font-family:"SFMono-Regular",Consolas,"Liberation Mono",monospace;font-weight:600}
.value {font-size:30px}
.count {font-size:19px}
.source,.scale {font-size:15px;fill:#b6c7de}
.reference {fill:#90a5c7}
.key {fill:#4af2e3}
.added {fill:#ff795c}
.track {fill:#283955}
</style>''',
        '<rect width="820" height="520" fill="#070c19"/>',
        '<rect x="16" y="226" width="788" height="289" fill="#101b31" stroke="#283955"/>',
        '<path d="M32 15H788" stroke="#283955" stroke-width="1.5"/>',
        '<path d="M32 15h72" stroke="#4af2e3" stroke-width="2"/>',
        label(32, 56, "正文占了多少损失权重？", "heading"),
        label(788, 54, case["model"].split("/")[-1], "source", "end"),
        label(32, 91, f'同一句回复 “{answer}”，对照上游渲染器修复前后的监督标签。', "caption"),
    ]
    # Common 0–100% scale for the two measurements, with quarter ticks.
    for i in range(5):
        x = 264 + i * 354 / 4
        parts.append(f'<path d="M{x} 117V192" stroke="#283955" stroke-dasharray="2 4"/>')
        if i % 2 == 0:
            anchor = {0: "start", 2: "middle", 4: "end"}[i]
            parts.append(label(x, 212, f"{25 * i}%", "scale", anchor))
    for i, run in enumerate(case_rows):
        y = 141 + i * 48
        color = "reference" if i == 0 else "key"
        parts.extend([
            label(32, y, run["name"]["zh"], "row"),
            label(242, y + 1, value(run), f"value {color}", "end"),
            label(788, y, f'{run["supervised"]} 个监督词元', "row", "end"),
        ])
        share = run["answer_weight"]
        if share is not None:
            parts.extend([
                f'<rect x="264" y="{y-13}" width="354" height="10" class="track"/>',
                f'<rect x="264" y="{y-13}" width="{354 * share:.3f}" height="10" class="{color}"/>',
            ])

    parts.extend([
        label(32, 269, "哪些配置改动会改变监督？", "heading"),
        label(788, 268, bench["model"].split("/")[-1], "source", "end"),
        label(32, 303, f'{bench["dataset"]}  ·  按测试集顺序取前 {bench["rows"]} 条对话', "caption"),
        label(32, 342, "相对于基准的改动", "column"),
        label(455, 342, "改变的对话", "column", "end"),
        label(614, 342, "监督状态改变", "column", "end"),
        label(788, 342, "仅权重改变", "column", "end"),
        '<path d="M32 354H788" stroke="#475b7b"/>',
    ])
    for i, run in enumerate(comparisons):
        y = 382 + i * 42
        changed = run["changed_rows"]
        stages = run["stages"]
        supervision = stages.get("supervision", 0)
        weight = stages.get("weight", 0)
        parts.extend([
            label(32, y, labels[run["name"]], "row"),
            f'<rect x="280" y="{y-10}" width="92" height="6" class="track"/>',
            f'<rect x="280" y="{y-10}" width="{92 * changed / bench["rows"]:.3f}" height="6" class="reference"/>',
            label(455, y, f'{changed}/{bench["rows"]}', "count", "end"),
            label(614, y, f'{supervision:,}', "count added" if supervision else "count", "end"),
            label(788, y, f'{weight:,}', "count key" if weight else "count", "end"),
            f'<path d="M32 {y+12}H788" stroke="#283955"/>',
        ])
    parts.append(label(32, 505, "右侧两列按词元位置计数。仅权重改变的词元，在两份配置中都参与训练。", "caption"))
    return "\n".join([*parts, "</svg>", ""])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", type=Path, required=True)
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--dest", type=Path, default=ROOT / "docs/data")
    args = p.parse_args()
    data=json.loads(args.benchmark.read_text(encoding="utf-8"))
    case=json.loads(args.case.read_text(encoding="utf-8"))
    assert case["restored"] and len(data["benchmark"]["runs"]) == 4
    assert data["benchmark"]["rows"] == 64 and data["benchmark"]["runs"][1]["changed_rows"] == 0
    args.dest.mkdir(parents=True,exist_ok=True)
    full = json.loads(args.case.with_name("measurement.json").read_text(encoding="utf-8"))
    assert full["restored"] and full["sequence"] == ["before","after","before","after"]
    save_json(args.dest / "prime-measurement.json", full)
    save_json(args.dest / "smollm-case.json", data["case"])
    data["case"]=case
    data["reproduce"]=("sft-diff compare --model Qwen/Qwen3-0.6B --revision "+QWEN+
                       " --data experiments/prime_2492.jsonl --a experiments/prime_replay.json"+
                       " --b experiments/prime_replay.json --labels-a experiments/prime_labels_before.jsonl"+
                       f" --labels-b experiments/prime_labels_after.jsonl --threads {full['threads']} --out out/prime")
    save_json(args.dest / "showcase.json", data)
    (args.dest / "results.svg").write_text(chart(case,data["benchmark"]),encoding="utf-8")


if __name__ == "__main__":
    main()
