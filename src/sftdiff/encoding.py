"""Trace a fast tokenizer's actual chat template back to source messages."""
import hashlib
import json
import math
import re
from pathlib import Path


DEFAULTS = dict(mask="assistant_content_eos", assistant_prefix=None, max_length=512,
                truncation_side="right", batch_size=4, microbatch_size=2,
                normalization="token_mean", loss_scale=1.0, template_file=None,
                measure_parameter_gradients=False)
MASKS = {"assistant_content", "assistant_content_eos", "assistant_header_eos",
         "all", "template_assistant"}


def load_config(path):
    path = Path(path)
    custom = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(custom, dict) or set(custom) - DEFAULTS.keys():
        raise ValueError(f"Unsupported configuration keys in {path}")
    cfg = {**DEFAULTS, **custom}
    for key in ("batch_size", "microbatch_size", "max_length"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if cfg["mask"] not in MASKS or cfg["truncation_side"] not in {"left", "right"}:
        raise ValueError("Unsupported mask or truncation_side")
    if type(cfg["measure_parameter_gradients"]) is not bool:
        raise ValueError("measure_parameter_gradients must be true or false")
    if cfg["normalization"] not in {"token_mean", "microbatch_mean", "unshifted_label_mean"}:
        raise ValueError("Unsupported normalization")
    if cfg["mask"] == "assistant_header_eos" and not cfg["assistant_prefix"]:
        raise ValueError("assistant_header_eos requires an exact assistant_prefix")
    if not isinstance(cfg["loss_scale"], (float, int)) or not math.isfinite(cfg["loss_scale"]) or cfg["loss_scale"] <= 0:
        raise ValueError("loss_scale must be positive and finite")
    if cfg["template_file"]:
        cfg["template"] = (path.parent / cfg["template_file"]).read_text(encoding="utf-8")
    return cfg


def read_rows(path):
    seen = set()
    rows = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for n, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or type(row.get("id", n)) not in (str, int):
                raise ValueError(f"line {n}: expected an object with a string or integer id")
            rid = str(row.get("id", n))
            if rid in seen:
                raise ValueError(f"Duplicate row id: {rid}")
            seen.add(rid)
            messages = row.get("messages")
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"{rid}: expected a nonempty messages list")
            for msg in messages:
                if (isinstance(msg, dict) and msg.get("role") == "assistant"
                        and msg.get("tool_calls") and msg.get("content") is None):
                    msg["content"] = ""
                if not isinstance(msg, dict) or not isinstance(msg.get("role"), str) or not isinstance(msg.get("content"), str):
                    raise ValueError(f"{rid}: require text role/content messages")
            rows.append({**row, "id": rid})
    if not rows:
        raise ValueError("Input contains no conversations")
    return rows


def load_tokenizer(model, revision=None):
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    if model != "tiny":
        tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, use_fast=True,
                                                  trust_remote_code=False)
        if not tokenizer.is_fast:
            raise ValueError("A fast tokenizer with original-text offsets is required")
        return tokenizer
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    words = ("[PAD] [UNK] <|im_start|> <|im_end|> user assistant system "
             "confirm yes when we can send the order after lunch on Monday").split()
    tok = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    tok.pre_tokenizer = WhitespaceSplit()
    wrapper = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]",
                                      pad_token="[PAD]", eos_token="<|im_end|>",
                                      additional_special_tokens=["<|im_start|>"])
    wrapper.chat_template = "{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{% endfor %}"
    return wrapper


def _spans(messages, render, rendered):
    # The marked render is used only to map offsets. Neither model nor tokenizer
    # ever consumes markers. Fail closed if inserting markers changes rendering.
    digest = hashlib.sha256(rendered.encode()).hexdigest()[:16]
    for preserve_outer_space in (False, True):
        trace, marks = [], []
        for i, msg in enumerate(messages):
            value = msg["content"]
            start_tag, end_tag = (f"SFTDIFF{digest}M{i}{c}END" for c in "AZ")
            if start_tag in rendered or end_tag in rendered:
                raise ValueError("Source-marker collision")
            lo = len(value) - len(value.lstrip()) if preserve_outer_space else 0
            hi = max(lo, len(value.rstrip())) if preserve_outer_space else len(value)
            marked = value[:lo] + start_tag + value[lo:hi] + end_tag + value[hi:]
            trace.append({**msg, "content": marked})
            marks.append((start_tag, end_tag, lo, hi))
        tagged = render(trace)
        plain, spans, cursor, size = [], [], 0, 0
        valid = True
        for i, (left, right, offset, stop) in enumerate(marks):
            a = tagged.find(left, cursor)
            b = tagged.find(right, a + len(left)) if a >= 0 else -1
            if a < 0 and right not in tagged:
                continue  # Template deliberately omitted this message.
            if a < cursor or b < 0 or tagged.count(left) != 1 or tagged.count(right) != 1:
                valid = False
                break
            prefix, body = tagged[cursor:a], tagged[a + len(left):b]
            if body != messages[i]["content"][offset:stop]:
                valid = False
                break
            plain.extend([prefix, body])
            size += len(prefix)
            spans.append((size, size + len(body), i, offset))
            size += len(body)
            cursor = b + len(right)
        if valid and "".join(plain) + tagged[cursor:] == rendered:
            return spans
    raise ValueError("Cannot prove source offsets for this template (content rewritten, duplicated or reordered)")


def _traceable_calls(messages, render, rendered):
    """Map structured ChatML calls only if the native template proves the exact bytes."""
    traced = list(messages)
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant" or not msg.get("tool_calls"):
            continue
        parts = [msg["content"]] if msg.get("content") else []
        for item in msg["tool_calls"]:
            call = item.get("function", item)
            args = call["arguments"]
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            parts.append('<tool_call>\n{"name": ' + json.dumps(call["name"], ensure_ascii=False)
                         + ', "arguments": ' + args + '}\n</tool_call>')
        traced[i] = {**msg, "content": "\n".join(parts), "tool_calls": []}
    if traced != messages and render(traced) != rendered:
        raise ValueError("Cannot prove structured tool-call offsets for this template")
    return traced


def _tool_ranges(message):
    text, role = message["content"], message["role"]
    if role == "tool":
        return [(0, len(text), "response")]
    kind = "call" if role == "assistant" else "response"
    return [(match.start(), match.end(), kind) for match in
            re.finditer(fr"<tool_{kind}>.*?</tool_{kind}>", text, re.DOTALL)]


def encode(row, tokenizer, cfg):
    msgs = row["messages"]
    kw = dict(add_generation_prompt=False, chat_template=cfg.get("template"))
    def render(messages):
        return tokenizer.apply_chat_template(messages, tokenize=False, **kw)
    rendered = render(msgs)
    try:
        traced = _traceable_calls(msgs, render, rendered)
        spans = _spans(traced, render, rendered)
    except ValueError as error:
        raise ValueError(f"{row['id']}: {error}") from error
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    native = tokenizer.apply_chat_template(msgs, tokenize=True, **kw)
    if not ids or ids != native:
        raise ValueError(f"{row['id']}: token IDs disagree with native chat template or are empty")
    mode = cfg["mask"]
    native_mask = None
    if mode == "template_assistant":
        if not re.search(r"{%-?\s*generation\b", tokenizer.get_chat_template(kw["chat_template"])):
            raise ValueError("template_assistant requires Jinja generation blocks")
        result = tokenizer.apply_chat_template(msgs, tokenize=True, return_dict=True,
                                              return_assistant_tokens_mask=True, **kw)
        native_mask = result["assistant_masks"]
        if len(native_mask) != len(ids):
            raise ValueError("Invalid native assistant mask length")
    extras = []
    for a, b, i, _ in spans:
        if msgs[i]["role"] != "assistant":
            continue
        prefix = cfg.get("assistant_prefix")
        if prefix and rendered[:a].endswith(prefix):
            extras.append((a - len(prefix), a, i, "header"))
        elif mode == "assistant_header_eos":
            raise ValueError(f"{row['id']}: assistant_prefix does not match message {i}")
        eos = tokenizer.eos_token
        if eos and rendered[b:].startswith(eos):
            extras.append((b, b + len(eos), i, "eos"))
    tool_ranges = [_tool_ranges(msg) for msg in traced]
    tokens, occurrences = [], {}
    for pos, ((a, b), tid) in enumerate(zip(encoded["offset_mapping"], ids)):
        if b <= a:
            raise ValueError(f"{row['id']}: untraceable tokenizer offsets at {pos}")
        source = next((s for s in spans if s[0] <= a and b <= s[1]), None)
        extra = next((e for e in extras if e[0] <= a and b <= e[1]), None)
        text = rendered[a:b]
        if source:
            lo, _, msg, off = source
            role, origin, part = msgs[msg]["role"], "content", "content"
            start, end = a - lo + off, b - lo + off
            key = ["content", msg, start, end, tid]
        else:
            previous = next((s for s in reversed(spans) if s[1] <= a), None)
            following = next((s for s in spans if s[0] >= b), None)
            gap = [previous[2] if previous else -1, following[2] if following else len(msgs)]
            base = previous[1] if previous else 0
            crosses = any(lo < b and hi > a for lo, hi, _, _ in spans)
            origin = "mixed" if crosses else "template"
            msg = extra[2] if extra else None
            role, part = ("assistant", extra[3]) if extra else (None, origin)
            start, end = a - base, b - base
            key = [origin, *gap, start, end, tid, text]
        supervised = bool(native_mask[pos]) if native_mask is not None else (
            mode == "all" or (origin == "content" and role == "assistant") or
            (part == "header" and mode == "assistant_header_eos") or
            (part == "eos" and mode in {"assistant_content_eos", "assistant_header_eos"}))
        packed_key = json.dumps(key, ensure_ascii=False, separators=(",", ":"))
        rank = occurrences.get(packed_key, 0)
        occurrences[packed_key] = rank + 1
        tokens.append(dict(key=f"{packed_key}#{rank}", position=pos, token_id=tid, text=text,
                           origin=origin, part=part, role=role, message=msg, start=start, end=end,
                           supervised=supervised))
        if source:
            for left, right, kind in tool_ranges[msg]:
                if left <= start and end <= right:
                    tokens[-1]["tool_kind"] = kind
                    break
    limit = cfg["max_length"]
    kept = tokens[:limit] if cfg["truncation_side"] == "right" else tokens[-limit:]
    kept_positions = {t["position"] for t in kept}
    for t in tokens:
        t["retained"] = t["position"] in kept_positions
    return dict(id=row["id"], input_ids=[t["token_id"] for t in kept],
                labels=[t["token_id"] if t["supervised"] else -100 for t in kept],
                tokens=kept, all_tokens=tokens)
