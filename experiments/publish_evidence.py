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
    old, new = case["runs"][:2]
    w_before, w_after = old["answer_weight"], new["answer_weight"]
    text = lambda x,y,s,size=16,color="#162439": f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{escape(str(s))}</text>'
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 282" role="img" aria-labelledby="title desc">',
             '<title id="title">SFT Diff measured results</title>',
             '<desc id="desc">Upstream mask replay on Qwen3 and changed conversations on the No Robots held-out split.</desc>',
             '<rect width="920" height="282" rx="18" fill="#f6f6f3"/>',
             '<g font-family="system-ui, sans-serif">', text(26,39,"Upstream mask replay",21),
             text(466,39,"Changed conversations",21), text(26,68,"Qwen3-0.6B · same 18 input IDs",14),
             text(466,68,f'SmolLM2-135M · {bench["rows"]} held-out conversations',14),
             '<path d="M441 22V260" stroke="#c9cbd0"/>']
    for i, (label, run, frac) in enumerate((("Before fix",old,w_before),("After fix",new,w_after))):
        y=107+i*82
        parts.extend([text(26,y,label,16),text(160,y,f'{run["supervised"]} supervised tokens',16),
                      f'<rect x="26" y="{y+12}" width="375" height="14" rx="7" fill="#dddfe5"/>'])
        if frac is not None:
            parts.extend([f'<rect x="26" y="{y+12}" width="{375*frac:.3f}" height="14" rx="7" fill="#7056be"/>',
                          text(26,y+48,f"{100*frac:.1f}% of loss weight on answer text",14)])
    for i, run in enumerate(bench["runs"][1:]):
        y=106+i*60
        parts.extend([text(466,y,run["name"],15), text(842,y,f'{run["changed_rows"]}/{bench["rows"]}',15),
                      f'<rect x="466" y="{y+10}" width="395" height="10" rx="5" fill="#dddfe5"/>'])
        ratio=run["changed_rows"]/bench["rows"]
        if ratio:
            parts.append(f'<rect x="466" y="{y+10}" width="{395*ratio:.3f}" height="10" rx="5" fill="#008267"/>')
    return "".join(parts) + "</g></svg>\n"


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
                       " --labels-b experiments/prime_labels_after.jsonl --out out/prime")
    save_json(args.dest / "showcase.json", data)
    (args.dest / "results.svg").write_text(chart(case,data["benchmark"]),encoding="utf-8")


if __name__ == "__main__":
    main()
