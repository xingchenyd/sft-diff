# What SFT Diff compares

Version 0.1 follows one set of text conversations through two explicit training configurations. Both sides use the same causal LM weights and tokenizer. Nothing steps the optimizer.

| Stage | Evidence retained | Failure or difference |
| --- | --- | --- |
| Render | Native chat-template output aligned to raw message index and character span | A token or span only exists on one side |
| Tokenize | Fast tokenizer IDs and offsets; IDs must match the tokenizer's native chat operation | Unsupported transforms fail with a row ID; a token crossing a source boundary is marked mixed |
| Truncate | Full token trace plus the kept slice | A source span survives in only one configuration |
| Supervise | Unshifted input labels, role, source versus template, and optional imported-collator labels | A position enters or leaves the objective |
| Differentiate | Hooks on logits consumed by the model's own scalar causal loss, checked against ordinary cross-entropy | A coefficient changes or cannot be identified |
| Compare | Row ID, source message, offsets and token identity; template tokens have gap-relative coordinates | Per-position stage, both values, tolerance and unresolved counts |

The first surviving token cannot be a next-token target. Padding is never a target. Offsets are half-open Unicode character positions. Content offsets refer to the original message. Template offsets refer to the gap between source messages. The reporter escapes dialogue text before inserting it into HTML.

## Weights

For target class y, standard cross-entropy has logit gradient p − one_hot(y). Multiplying a token's loss by a coefficient scales that vector. The reader uses an independently computed unit cross-entropy gradient at the same FP32 precision and checks the gradient direction. Each logical batch is normalized independently. A global multiplier scales absolute weights, even when normalized shares stay constant. When native loss is inconsistent with ordinary mean cross-entropy, the result is explicitly unsupported. Numeric cutoffs, statuses, and the full verification logic are in [measure.py](src/sftdiff/measure.py).

The default runs backward up to the observed logits. Set `measure_parameter_gradients` to true to also compute the parameter gradient L2 norm per logical batch. Both paths use the real forward and loss. A zero gradient alone cannot establish masking. A target with insufficient signal or a detached logit tensor stays unresolved. Fully masked microbatches are recorded without differentiating an undefined mean. For microbatch means, only nonempty microbatches enter the average.

## Scope and trade-offs

- Same source rows in stable order, single CPU, FP32, text-only conversations, ordinary causal cross-entropy, unpacked rows and eager Hugging Face checkpoints.
- The CLI replays its declared settings. To trace labels prepared by another collator, supply per-row input IDs and unshifted labels. This imports the actual masking decisions. It does not execute arbitrary third-party optimizer, distributed, fused-loss or packing code.
- Source tracing checks an instrumented render against the actual render byte-for-byte. Templates that rewrite or reorder message content without a provable match fail with an error. Custom templates, repeated messages and literal whitespace have checks. Generated tool-call objects, images, cross-document attention and arbitrary trainer callbacks are outside v0.1.
- A changed tokenization or a shifted template gap can create an unmatched span on both sides. These count as one-sided observations. A position's earliest observable difference describes the pipeline, not a proof about model behavior. Supervision coefficients do not measure downstream accuracy.
- Reports intentionally contain source text. Public benchmark publication contains aggregate data and a small explicitly sourced case. Keep reports for private conversations in local storage.

## Related tools

[Token X-ray](https://github.com/Kaushikdhola/token-xray/blob/main/xray/README.md) runs a configured training stack with a dedicated probe model and probe data; it also investigates cross-document leakage and other objectives. SFT Diff compares two explicit SFT configurations on the user's checkpoint and source conversations, including externally produced labels when IDs match. [Unsloth Studio](https://github.com/unslothai/unsloth/pull/13850) previews token masks. [Soup Rewind](https://github.com/MakazhanAlpamys/Soup/blob/main/docs/training.md) records sample-level training telemetry. [Plumbline](https://arxiv.org/abs/2611.13393) addresses broader training correctness. The contribution here is the reproducible, source-aligned A/B workflow and portable evidence.
