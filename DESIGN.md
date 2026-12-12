# What SFT Diff compares

Version 0.4 offers a tokenizer-only preflight for a single dataset and a measured comparison of two explicit training configurations. The measured comparison uses the same causal LM weights and tokenizer on both sides. An optional collator capture supplies actual unshifted labels for either path.

| Stage | Evidence retained | Failure or difference |
| --- | --- | --- |
| Render | Native chat-template output aligned to raw message index and character span | A token or span only exists on one side |
| Tokenize | Fast tokenizer IDs and offsets; IDs must match the tokenizer's native chat operation | Unsupported transforms fail with a row ID; a token crossing a source boundary is marked mixed |
| Truncate | Full token trace plus the kept slice | A source span survives in only one configuration |
| Supervise | Unshifted input labels, role, source versus template, and optional imported-collator labels | A position enters or leaves the objective |
| Differentiate | Hooks on logits consumed by the model's own scalar causal loss, checked against ordinary cross-entropy | A coefficient changes or cannot be identified |
| Compare | Row ID, source message, offsets and token identity; template tokens have gap-relative coordinates | Per-position stage, both values, tolerance and unresolved counts |

The first surviving token cannot be a next-token target. Padding is never a target. Offsets are half-open Unicode character positions. Content offsets refer to the original message. Template offsets refer to the gap between source messages. The reporter escapes dialogue text before inserting it into HTML.

## What each check observes

| Entry point | Evidence | Example question |
| --- | --- | --- |
| `sft-diff preflight` | Token IDs, original spans, retained range and unshifted labels from the configuration or an imported export | Did right truncation remove every answer target in this conversation? |
| `CollatorCapture` | Matching unpadded input IDs and labels from the actual batch returned by a supplied callable | Did this TRL configuration mask the prompt? |
| `sft-diff compare` | Two loss paths and their observed per-target coefficients on a fixed checkpoint | Did identical labels receive different coefficients after the microbatch split? |
| `sft-diff record` and `diff` | Portable single-side measurement snapshots joined later by source identity | Does an environment upgrade change effective supervision on our fixed input? |

Preflight excludes the first retained position from its effective-target count. With external labels, supervision outside a truncated export is unknown. It reports an assistant end token only where a single matching EOS token can be attributed immediately after the source reply. The preflight does not run the model or infer coefficient values. `--fail-on-zero-targets` exits 1 on a row with no effective targets, after saving the diagnostic.

The capture context accepts stable IDs alongside one finite pass over unpadded features in one process and thread. It verifies row correspondence, padding and ordinary causal alignment before publishing the new file. Identical token sequences within a batch make attribution ambiguous. Capture these rows in separate batches for label inspection if the collator is batch-independent. A recorded mask cannot establish how a trainer reduces its loss, computes gradients, or applies optimizer updates.

Both positions in a `label_only` comparison have status `no_predecessor`. The JSON preserves both raw supervision flags. The first position is never predicted. In unshifted_label_mean the same raw change can affect the denominator and produce real weight changes at later positions. Only the latter count as effective differences. Old schema-1 snapshots remain readable.

## v0.4 audit controls

The [policy](docs/POLICY.md) is an opt-in set of inclusive limits on the chosen training configuration. Length previews reuse the tokenized source, exclude the first retained position and never extrapolate externally captured labels. Failures write both reports before returning 1.

[Streaming weights](docs/SCALE.md) keep a CPU FP32 module resident only during its forward pass. The output projection supplies the differentiable logits for the native loss. This path supports local, unquantized Qwen3 and Llama safetensors, with sequential single-process execution and no parameter gradients. The regular path is unchanged.

[Trainer validation](docs/TRAINER_CHECK.md) covers a single SGD step with gradient accumulation on a small seeded model. The additional normalization mode `unshifted_label_mean` counts non-ignored labels before causal shifting across the entire logical batch, including the first position. The measured targets themselves still exclude the first position. Choose this mode only for a trainer with the matching denominator.

## Weights

For target class y, standard cross-entropy has logit gradient p − one_hot(y). Multiplying a token's loss by a coefficient scales that vector. The reader uses an independently computed unit cross-entropy gradient at the same FP32 precision and checks the gradient direction. Each logical batch is normalized independently. A global multiplier scales absolute weights, even when normalized shares stay constant. When native loss is inconsistent with ordinary mean cross-entropy, the result is explicitly unsupported. Numeric cutoffs, statuses, and the full verification logic are in [measure.py](src/sftdiff/measure.py).

The default runs backward up to the observed logits. Set `measure_parameter_gradients` to true to also compute the parameter gradient L2 norm per logical batch. Both paths use the real forward and loss. A zero gradient alone cannot establish masking. A target with insufficient signal or a detached logit tensor stays unresolved. Fully masked microbatches are recorded without differentiating an undefined mean. For microbatch means, only nonempty microbatches enter the average.

## Scope and trade-offs

- Same source rows in stable order, single CPU, FP32, text-only conversations, ordinary causal cross-entropy, unpacked rows and eager Hugging Face checkpoints.
- The CLI replays its declared settings. To trace labels prepared by another collator, supply per-row input IDs and unshifted labels. This imports the actual masking decisions. It does not execute arbitrary third-party optimizer, distributed, fused-loss or packing code.
- Source tracing checks an instrumented render against the actual render byte-for-byte. Templates that rewrite or reorder message content without a provable match fail with an error. Custom templates, repeated messages and literal whitespace have checks. Tool calls are supported when reserialization exactly matches the native template. Images, cross-document attention and arbitrary trainer callbacks are outside v0.4.
- A changed tokenization or a shifted template gap can create an unmatched span on both sides. These count as one-sided observations. A position's earliest observable difference describes the pipeline, not a proof about model behavior. Supervision coefficients do not measure downstream accuracy.
- Reports intentionally contain source text. Public benchmark publication contains aggregate data and a small explicitly sourced case. Keep reports for private conversations in local storage.

## Related tools

[Token X-ray](https://github.com/Kaushikdhola/token-xray/blob/main/xray/README.md) runs a configured training stack with a dedicated probe model and probe data; it also investigates cross-document leakage and other objectives. SFT Diff compares two explicit SFT configurations on the user's checkpoint and source conversations, including externally produced labels when IDs match. [Unsloth Studio](https://github.com/unslothai/unsloth/pull/13850) previews token masks. [Soup Rewind](https://github.com/MakazhanAlpamys/Soup/blob/main/docs/training.md) records sample-level training telemetry. [Plumbline](https://arxiv.org/abs/2611.13393) addresses broader training correctness. The contribution here is the reproducible, source-aligned A/B workflow and portable evidence.
