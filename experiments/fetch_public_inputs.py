"""Fetch immutable inputs for the diagnostic benchmark. Only the parquet reader needs pyarrow."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


MODEL_REV = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
DATA_REV = "e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b"
MODEL_REPO = "HuggingFaceTB/SmolLM2-135M-Instruct"
DATA_REPO = "HuggingFaceH4/no_robots"
DATA_HASH = "60707b2636a46e37bb0c1e9ca263a18553f430317b7a53c691676d6a492fc0f2"
MODEL_FILES = {
    "config.json": "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
    "generation_config.json": "87b916edaaab66b3899b9d0dd0752727dff6666686da0504d89ae0a6e055a013",
    "special_tokens_map.json": "2b7379f3ae813529281a5c602bc5a11c1d4e0a99107aaa597fe936c1e813ca52",
    "tokenizer_config.json": "4ec77d44f62efeb38d7e044a1db318f6a939438425312dfa333b8382dbad98df",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "merges.txt": "0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510",
    "vocab.json": "82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79",
    "model.safetensors": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
}
QWEN_REPO = "Qwen/Qwen3-0.6B"
QWEN_REV = "c1899de289a04d12100db370d81485cdf75e47ca"
QWEN_FILES = {
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
}


def digest(path):
    with path.open("rb") as stream:
        tracker = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            tracker.update(block)
        return tracker.hexdigest()


def fetch(url, path, expected=None):
    if path.is_file() and (expected is None or digest(path) == expected):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            request = Request(url + "?download=true", headers={"User-Agent": "sft-diff-experiments"})
            with urlopen(request, timeout=120) as response:
                shutil.copyfileobj(response, output)
        if expected is not None and digest(temporary) != expected:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
        temporary.replace(path)
    finally:
        if temporary and temporary.exists():
            temporary.unlink()


def fetch_large_weights(url, path, expected, size):
    """Transfer the Qwen checkpoint in bounded ranges on connections that time out on a single GET."""
    if path.is_file() and digest(path) == expected:
        return
    chunk_size = 16 * 1024 * 1024
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        work = Path(staging)

        def part(start):
            end = min(start + chunk_size, size) - 1
            dest = work / str(start)
            for attempt in range(4):
                try:
                    req = Request(f"{url}?range_start={start}&attempt={attempt}",
                                  headers={"Range": f"bytes={start}-{end}", "User-Agent": "sft-diff-experiments"})
                    with urlopen(req, timeout=90) as response, dest.open("wb") as output:
                        if response.getheader("Content-Range") != f"bytes {start}-{end}/{size}":
                            raise OSError(f"Unexpected server response to range {start}-{end}")
                        shutil.copyfileobj(response, output)
                    if dest.stat().st_size != end - start + 1:
                        raise OSError(f"Incomplete range {start}-{end}")
                    return dest
                except (URLError, OSError, IncompleteRead) as exc:
                    if attempt == 3:
                        raise RuntimeError(f"Failed checkpoint range {start}-{end}") from exc
                    time.sleep(1 + attempt)

        with ThreadPoolExecutor(max_workers=4) as pool:
            chunks = list(pool.map(part, range(0, size, chunk_size)))
        assembled = work / "assembled"
        with assembled.open("wb") as output:
            for chunk in chunks:
                with chunk.open("rb") as source:
                    shutil.copyfileobj(source, output)
                chunk.unlink()
        if digest(assembled) != expected:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
        assembled.replace(path)


def dataset(cache):
    import pyarrow.parquet as pq

    source = cache / f"no_robots-{DATA_REV}-test.parquet"
    url = f"https://huggingface.co/datasets/{DATA_REPO}/resolve/{DATA_REV}/data/test-00000-of-00001.parquet"
    fetch(url, source, DATA_HASH)
    table = pq.read_table(source)
    selected = table.slice(0, 64).to_pylist()
    assert len(selected) == 64
    lines = []
    for index, row in enumerate(selected):
        messages = [{k: turn[k] for k in ("role", "content")} for turn in row["messages"]]
        if not any(m["role"] == "assistant" and m["content"] for m in messages):
            raise ValueError(f"Missing assistant content in row {index}")
        lines.append(json.dumps({"id": str(row.get("prompt_id") or f"no_robots:test:{index}"),
                                 "source_index": index, "messages": messages}, ensure_ascii=False))
    destination = cache / "no_robots_test64.jsonl"
    with tempfile.NamedTemporaryFile(dir=cache, delete=False, mode="w", newline="\n",
                                     encoding="utf-8") as output:
        output.write("\n".join(lines) + "\n")
    Path(output.name).replace(destination)
    print(f"{destination} ({len(lines)} of {len(table)} test rows, SHA-256 {digest(destination)})", flush=True)


def model(cache, folder, repo, rev, files):
    destination = cache / folder
    for name, expected in files.items():
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{name}"
        if repo == QWEN_REPO and name == "model.safetensors":
            fetch_large_weights(url, destination / name, expected, 1503300328)
        else:
            fetch(url, destination / name, expected)
    print(f"{destination} ({repo}@{rev})", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(os.getenv("LOCALAPPDATA", Path.home() / ".cache")) / "sft-diff-cache")
    parser.add_argument("--only", choices=("dataset", "model", "both", "qwen", "tokenizer"), default="both",
                        help="both downloads No Robots and SmolLM2; tokenizer fetches just the SmolLM2 tokenizer inputs")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.only in ("dataset", "both"):
        dataset(args.cache)
    if args.only in ("model", "both"):
        model(args.cache, "smollm2-135m-instruct", MODEL_REPO, MODEL_REV, MODEL_FILES)
    if args.only == "tokenizer":
        files = {name: sha for name, sha in MODEL_FILES.items() if name not in ("model.safetensors", "generation_config.json")}
        model(args.cache, "smollm2-tokenizer", MODEL_REPO, MODEL_REV, files)
    if args.only == "qwen":
        model(args.cache, "qwen3-0.6b", QWEN_REPO, QWEN_REV, QWEN_FILES)
