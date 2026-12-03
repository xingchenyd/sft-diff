"""Draw the README replay from the published Qwen measurements (requires Pillow)."""

import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "docs" / "media"
WIDTH, HEIGHT = 1100, 530
BACKGROUND, SURFACE, GRID = "#070c19", "#101b31", "#283955"
TEXT, SECONDARY, REFERENCE = "#edf5ff", "#b6c7de", "#90a5c7"
CORAL, CYAN = "#ff795c", "#4af2e3"


def load_face(candidates, size):
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    raise RuntimeError(f"Install a font from {candidates} to render the replay.")


def render():
    case = json.loads((ROOT / "docs/data/showcase.json").read_text(encoding="utf-8"))["case"]
    tokens = case["tokens"]
    before, after = case["runs"]
    removed = [i for i, token in enumerate(tokens) if token["before"] > 0 and token["after"] == 0]
    answer = [i for i, token in enumerate(tokens) if token["origin"] == "content"]
    retained = next(i for i, token in enumerate(tokens) if token["text"] == "<|im_end|>")
    body = "".join(tokens[i]["text"] for i in answer)
    model = case["model"].split("/")[-1]
    windows_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    chinese = [
        str(windows_fonts / "msyh.ttc"), "NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    mono = [str(windows_fonts / "consola.ttf"), "DejaVuSansMono.ttf", "Menlo.ttc"]
    cn = {n: load_face(chinese, n) for n in (18, 20, 23, 25)}
    code = {n: load_face(mono, n) for n in (18, 20, 23)}
    title = load_face(mono, 77)
    measure = load_face(mono, 52)
    base = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(base)
    draw.line((40, 59, 1060, 59), fill=GRID, width=2)
    draw.line((40, 59, 139, 59), fill=CYAN, width=2)
    draw.text((39, 20), "SFT Diff", font=code[23], fill=TEXT)
    draw.text((164, 20), "逐词回放", font=cn[20], fill=SECONDARY)
    draw.text((1060, 33), f"{model}   /   Prime-RL #2492", font=code[20], fill=SECONDARY, anchor="rm")
    draw.text((40, 82), "助手原文", font=cn[20], fill=SECONDARY)
    draw.text((38, 170), body, font=title, fill=TEXT, anchor="ls")
    draw.line((596, 86, 596, 179), fill=GRID)
    draw.text((630, 82), "正文占这一条样本的训练权重", font=cn[20], fill=SECONDARY)
    draw.text((630, 168), f"{before['answer_weight']:.1%}", font=measure, fill=REFERENCE, anchor="ls")
    draw.line((803, 150, 837, 150), fill=SECONDARY, width=2)
    draw.line([(828, 144), (837, 150), (828, 156)], fill=SECONDARY, width=2)
    draw.text((858, 168), f"{after['answer_weight']:.1%}", font=measure, fill=CYAN, anchor="ls")
    draw.rectangle((20, 206, 1080, 420), fill=SURFACE, outline=GRID)

    grid_x, grid_end = 201, 1060
    unit = (grid_end - grid_x) / len(tokens)
    boxes = [(round(grid_x + i * unit), round(grid_x + (i + 1) * unit) - 5) for i in range(len(tokens))]
    draw.text((40, 225), "词元位置", font=cn[18], fill=SECONDARY)
    for token, (left, right) in zip(tokens, boxes):
        mid = (left + right) / 2
        draw.text((mid, 238), str(token["position"]), font=code[18], fill=SECONDARY, anchor="mm")
        draw.line((mid, 250, mid, 254), fill=REFERENCE)

    # Both tracks use the same full-scale weight, so column height is comparable.
    peak = max(token[key] for token in tokens for key in ("before", "after"))
    for row, (key, name, run) in enumerate((("before", "修复前", before), ("after", "修复后", after))):
        top = 258 + row * 54
        bottom = top + 40
        draw.text((40, top + 20), name, font=cn[20], fill=TEXT, anchor="lm")
        draw.text((170, top + 20), str(run["supervised"]), font=code[23], fill=TEXT, anchor="rm")
        for i, (token, (left, right)) in enumerate(zip(tokens, boxes)):
            draw.rectangle((left, top, right, bottom), fill=BACKGROUND, outline=GRID)
            if token[key] > 0:
                bar_top = bottom - round((bottom - top) * token[key] / peak)
                color = CYAN if i in answer else REFERENCE
                draw.rectangle((left, bar_top, right, bottom), fill=color)
                if i in answer:
                    draw.text(((left + right) / 2, (bar_top + bottom) / 2), token["text"], font=code[18], fill=BACKGROUND, anchor="mm")
            else:
                mid = (left + right) // 2
                draw.line((mid - 5, top + 15, mid + 5, top + 25), fill=CORAL, width=2)
                draw.line((mid - 5, top + 25, mid + 5, top + 15), fill=CORAL, width=2)
                draw.line((left, bottom, right, bottom), fill=CORAL, width=2)
    legend = [(40, "受监督的模板词元", REFERENCE), (268, "回答正文", CYAN), (450, "移出监督", CORAL)]
    for x, label, color in legend:
        if color == CORAL:
            draw.line((x + 3, 384, x + 15, 396), fill=color, width=2)
            draw.line((x + 3, 396, x + 15, 384), fill=color, width=2)
        else:
            draw.rectangle((x, 383, x + 18, 397), fill=color)
        draw.text((x + 28, 390), label, font=cn[18], fill=SECONDARY, anchor="lm")
    draw.text((1060, 390), f"柱高为词元权重  ·  满格 {peak:.1%}", font=cn[18], fill=SECONDARY, anchor="rm")

    def frame(indices, caption, detail, color, reveal=1.0):
        canvas = base.copy()
        pen = ImageDraw.Draw(canvas)
        for i in indices:
            left, right = boxes[i]
            pen.line((left, 357, left + round((right - left) * reveal), 357), fill=color, width=4)
        pen.rectangle((40, 450, 44, 500), fill=color)
        pen.text((63, 443), caption, font=cn[25], fill=TEXT)
        pen.text((65, 484), detail, font=code[20], fill=color)
        return canvas

    details = [
        (removed, f"{len(removed)} 个模板词元退出了训练目标", ", ".join(f"#{tokens[i]['position']:02d}" for i in removed), CORAL),
        ([retained], "助手回合的结束符仍然参与训练", f"#{tokens[retained]['position']:02d}   {tokens[retained]['text']}", REFERENCE),
        (answer, "同一句正文，每个词元分到的权重提高了", f"{tokens[answer[0]]['before']:.2%}  ->  {tokens[answer[0]]['after']:.2%}     /     {body}", CYAN),
    ]
    frames, delays = [], []
    for indices, caption, detail, color in details:
        for reveal in (0.25, 0.55, 0.85, 1.0):
            frames.append(frame(indices, caption, detail, color, reveal))
            delays.append(80 if reveal < 1 else 2100)
    MEDIA.mkdir(parents=True, exist_ok=True)
    # One pass ends on the measured answer. Readers can open the interactive replay.
    frames[0].save(MEDIA / "supervision-replay.gif", save_all=True,
                   append_images=frames[1:], duration=delays, optimize=True)
    frames[-1].save(MEDIA / "supervision-still.png", optimize=True)


if __name__ == "__main__":
    render()
