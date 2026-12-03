"""Draw the README replay from the published Qwen measurements (requires Pillow)."""

import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "docs" / "media"
WIDTH, HEIGHT = 1100, 530
PAPER, INK, RULE = "#f5f2e9", "#22231f", "#c8c4b9"
VERMILION, TEAL, MUTED = "#ad3828", "#175952", "#54564e"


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
    serif = [str(windows_fonts / "georgiai.ttf"), "DejaVuSerif-Italic.ttf", "Times New Roman Italic.ttf"]
    cn = {n: load_face(chinese, n) for n in (18, 20, 23, 25)}
    code = {n: load_face(mono, n) for n in (18, 20, 23)}
    title = load_face(serif, 78)
    measure = load_face(serif, 51)
    base = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    draw = ImageDraw.Draw(base)
    draw.text((39, 20), "SFT Diff", font=code[23], fill=INK)
    draw.text((164, 20), "逐词回放", font=cn[20], fill=MUTED)
    draw.text((1060, 33), f"{model}   /   Prime-RL #2492", font=code[20], fill=INK, anchor="rm")
    draw.line((40, 59, 1060, 59), fill=INK, width=2)
    draw.text((40, 82), "助手原文", font=cn[20], fill=MUTED)
    draw.text((38, 170), body, font=title, fill=INK, anchor="ls")
    draw.line((596, 86, 596, 179), fill=RULE)
    draw.text((630, 82), "正文占这一条样本的训练权重", font=cn[20], fill=TEAL)
    draw.text((630, 168), f"{before['answer_weight']:.1%}", font=measure, fill=INK, anchor="ls")
    draw.line((803, 150, 837, 150), fill=MUTED, width=2)
    draw.line([(828, 144), (837, 150), (828, 156)], fill=MUTED, width=2)
    draw.text((858, 168), f"{after['answer_weight']:.1%}", font=measure, fill=TEAL, anchor="ls")
    draw.line((40, 206, 1060, 206), fill=RULE)

    grid_x, grid_end = 201, 1060
    unit = (grid_end - grid_x) / len(tokens)
    boxes = [(round(grid_x + i * unit), round(grid_x + (i + 1) * unit) - 5) for i in range(len(tokens))]
    draw.text((40, 225), "词元位置", font=cn[18], fill=MUTED)
    for token, (left, right) in zip(tokens, boxes):
        draw.text(((left + right) / 2, 240), str(token["position"]), font=code[18], fill=MUTED, anchor="mm")

    # Cell area denotes supervision status; equal-size cells identify token positions.
    # The fraction above is the directly measured aggregate weight for answer text.
    for row, (key, name, run) in enumerate((("before", "修复前", before), ("after", "修复后", after))):
        top = 264 + row * 54
        draw.text((40, top + 16), name, font=cn[20], fill=INK, anchor="lm")
        draw.text((170, top + 16), str(run["supervised"]), font=code[23], fill=INK, anchor="rm")
        for i, (token, (left, right)) in enumerate(zip(tokens, boxes)):
            if token[key] > 0:
                draw.rectangle((left, top, right, top + 32), fill=TEAL if i in answer else "#777a70")
                if i in answer:
                    draw.text(((left + right) / 2, top + 16), token["text"], font=code[18], fill="white", anchor="mm")
            else:
                draw.rectangle((left, top, right, top + 32), outline=VERMILION, width=2)
                draw.line((left + 5, top + 27, right - 5, top + 5), fill=VERMILION, width=2)
    legend = [(40, "受监督的模板词元", "#777a70"), (268, "回答正文", TEAL), (450, "移出监督", VERMILION)]
    for x, label, color in legend:
        draw.rectangle((x, 383, x + 18, 397), fill=color if color != VERMILION else PAPER, outline=color, width=2)
        if color == VERMILION:
            draw.line((x + 2, 395, x + 16, 385), fill=color, width=2)
        draw.text((x + 28, 390), label, font=cn[18], fill=MUTED, anchor="lm")
    draw.line((40, 422, 1060, 422), fill=INK, width=2)

    def frame(indices, caption, detail, color, reveal=1.0):
        canvas = base.copy()
        pen = ImageDraw.Draw(canvas)
        for i in indices:
            left, right = boxes[i]
            pen.line((left, 357, left + round((right - left) * reveal), 357), fill=color, width=4)
        pen.rectangle((40, 450, 44, 500), fill=color)
        pen.text((63, 443), caption, font=cn[25], fill=INK)
        pen.text((65, 484), detail, font=code[20], fill=color)
        return canvas

    details = [
        (removed, f"{len(removed)} 个模板词元退出了训练目标", ", ".join(f"#{tokens[i]['position']:02d}" for i in removed), VERMILION),
        ([retained], "助手回合的结束符仍然参与训练", f"#{tokens[retained]['position']:02d}   {tokens[retained]['text']}", INK),
        (answer, "同一句正文，每个词元分到的权重提高了", f"{tokens[answer[0]]['before']:.2%}  ->  {tokens[answer[0]]['after']:.2%}     /     {body}", TEAL),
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
