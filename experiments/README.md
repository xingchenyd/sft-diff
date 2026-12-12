# Reproducing the public inputs and the Prime-RL case

The case tests a historical change to supervised fine-tuning. The public conversation slice tests how often deliberately different supervision rules change the training signal on held-out text. Neither experiment measures a model's task-solving accuracy.

## Current experiments

* [Qwen3-4B and 8B full checkpoints and 32B preflight](../docs/SCALE.md) uses a pinned tool-call fixture and records each effective coefficient.
* [Trainer gradients and one SGD update](../docs/TRAINER_CHECK.md) validates three denominator choices on seeded, synthetic inputs.
* [Multi-turn tool-call supervision](../docs/MULTI_TURN_TOOLCALL_AUDIT.md) preserves the original 0.6B and SmolLM2 measurements.

## Reproduce the renderer masks

The upstream issue was filed on May 14, 2026. The reporter associated training on role scaffolding with a loss decrease in a 50-step CI comparison using Qwen3-0.6B and Reverse-Text-SFT. Our case uses a single dialogue from the upstream regression test, “Hi” followed by “Hello world!”. [Original issue](https://github.com/PrimeIntellect-ai/prime-rl/issues/2492) · [Original run discussion](https://github.com/PrimeIntellect-ai/prime-rl/pull/2471) · [Upstream regression test](https://github.com/PrimeIntellect-ai/renderers/blob/01aeb004b8308e57f24c9ee5f9b81f6cff86fc10/tests/test_sampled_mask.py)

The script imports unmodified copies of the Qwen3 renderer and its `build_training_sample`. The affected revision uses the role attributed to a token. The fixed revision additionally checks the renderer's per-token `sampled_mask`, when available. The later downstream PR that closed the issue explicitly says its previous dependency pin already included the fix. [Affected code](https://github.com/PrimeIntellect-ai/renderers/blob/562db77effecca3410f3674cb2a29db7155059b6/renderers/base.py) · [Upstream fix](https://github.com/PrimeIntellect-ai/renderers/pull/33) · [Downstream closure](https://github.com/PrimeIntellect-ai/prime-rl/pull/2518)

Use Git and an isolated Python 3.10+ environment from the repository root. The renderer's top-level package imports optional backends, so its declared dependencies are needed even when replaying only Qwen.

```bash
python -m pip install -e . "transformers==4.57.1" "openai==1.108.1" "openai-harmony==0.0.8" "tiktoken==0.11.0"
python experiments/reproduce_prime2492.py --cache .cache/experiments
```

The run writes `prime_2492_evidence.json`, `prime_labels_before.jsonl`, and `prime_labels_after.jsonl` under `experiments/`. It also runs the four upstream `test_sampled_mask_*` functions on the Qwen3 renderer and the official Qwen3-8B tokenizer named in the upstream test matrix. Only tokenizer files are needed for that step. Each exported label row contains the unpadded 18 input IDs and the unshifted labels. The replay checks that the stock Hugging Face chat template gives those exact IDs for this fixture.

The four changed positions are the assistant's opening marker, its role, its opening newline and the newline after its turn-ending token. The assistant text is three tokens. Both revisions also supervise the four empty-think-block tokens and the turn-ending token. This fixture gives 12 trainable positions before and 8 afterward. The reporter's 47 versus 40 figures used a different dataset and comparison.

## Replay real model losses

Download the Apache-2.0 Qwen3-0.6B checkpoint (about 1.50 GB). The fetcher checks each file hash against the pinned revision. Run A/B/A/B against the genuine upstream labels using CPU FP32. The measurement stops the backward pass at logits. Its independent reference is 1/12 or 1/8 per supervised position and zero for masked positions after the first input token. [Qwen3-0.6B checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)

```bash
python experiments/fetch_public_inputs.py --only qwen --cache .cache/experiments
python experiments/replay_prime_weights.py --model .cache/experiments/qwen3-0.6b --out out/prime-weights
sft-diff compare --model .cache/experiments/qwen3-0.6b --data experiments/prime_2492.jsonl --a experiments/prime_replay.json --b experiments/prime_replay.json --labels-a experiments/prime_labels_before.jsonl --labels-b experiments/prime_labels_after.jsonl --out out/prime-cli
```

## Held-out conversations

No Robots contains human-authored and human-answered prompts. We use rows 0–63 of the official 500-row test split in the source parquet's original order, preserving all turns. The selected rows have 64 unique IDs and include 56 conversations with one assistant turn, seven with three, and one with five. The tokenizer and checkpoint for the separate benchmark are SmolLM2-135M-Instruct (134,515,008 parameters). This smaller model lets a CPU run all four configurations on the same real conversations. [No Robots dataset and CC BY-NC 4.0 license](https://huggingface.co/datasets/HuggingFaceH4/no_robots/tree/e6f9a4ac5c37faeb744ba9ecf0473184d7f8105b) · [SmolLM2 model card and Apache-2.0 license](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac)

```bash
python -m pip install pyarrow
python experiments/fetch_public_inputs.py --cache .cache/experiments
python experiments/benchmark.py --data .cache/experiments/no_robots_test64.jsonl --model .cache/experiments/smollm2-135m-instruct --output out/benchmark
```

The parquet SHA-256 is `60707b2636a46e37bb0c1e9ca263a18553f430317b7a53c691676d6a492fc0f2`. The prepared JSONL SHA-256 is `912479b7f1d0d2b30bea5cf87c4cb51026e39564afaac83e43a7870782bfee2b`. The repository distributes aggregate No Robots measurements. The source conversations remain in the local download cache under their dataset license.

## Tokenizer-only truncation benchmark

The v0.2 preflight uses the same pinned 64 conversations. Install `pyarrow` for the data fetch. These commands fetch only the tokenizer files and public data used by this check.

```bash
python experiments/fetch_public_inputs.py --only dataset --cache .cache/experiments
python experiments/fetch_public_inputs.py --only tokenizer --cache .cache/experiments
python experiments/benchmark_preflight.py --data .cache/experiments/no_robots_test64.jsonl --tokenizer .cache/experiments/smollm2-tokenizer --out out/preflight-benchmark
```

The script invokes the public `preflight` command at right-truncation limits 128, 256 and 512. It independently builds the pinned SmolLM2 ChatML string, checks native token IDs and counts assistant-content and EOS targets at each cutoff for every row. Zero-target counts were 11, 7 and 2; valid target totals were 2,815, 6,444 and 10,124. Keep the per-conversation reports local. Only `aggregate.json` is copied to [the published benchmark](../docs/data/preflight-benchmark.json).

The [public per-row preflight example](../docs/example/preflight.html) uses the two short repository-owned fixtures. Regenerate it with `sft-diff preflight --model tiny --data examples/preflight-demo.jsonl --config examples/preflight-demo.json --out docs/example`. The TRL comparison uses the [capture example and two CLI commands in the README](../README.md#接入真实的数据整理器).

## Regenerate the figures

After the two model runs above, build both the interactive site data and the README SVG from the measurements:

```bash
python experiments/publish_evidence.py --benchmark out/benchmark/showcase.json --case out/prime-weights/case.json
python -m http.server 8000 --directory docs
```

Open `http://localhost:8000`. The site and README use the Qwen case for the historical fix and SmolLM2 for the 64-conversation benchmark. A separate [SmolLM2 demonstration](../docs/data/smollm-case.json) changes only an explicitly declared header rule. It does not replace the upstream-label replay. The weight oracle compares observable gradient coefficients with an independent calculation from effective target counts. It covers positions in nonempty microbatches; positions in a fully masked microbatch have no defined mean to differentiate.

To regenerate the README animation and its still frame from the published `docs/data/showcase.json`, run the commands below from the repository root. On Linux the renderer uses the DejaVu and Noto Sans CJK fonts. It also recognizes common Windows and macOS system fonts. Both images go to `docs/media/`. The animation moves the annotation between measured positions and plays once.

```bash
python -m pip install Pillow
python experiments/render_readme_replay.py
```
