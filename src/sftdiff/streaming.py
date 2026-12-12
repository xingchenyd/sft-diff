"""Layer-wise CPU FP32 replay for local, unquantized Qwen3 and Llama checkpoints."""
from pathlib import Path

# A full Qwen3-8B vocabulary matrix alone is 2.32 GiB in FP32. Limit
# projection buffers independently of the size of the vocabulary.
_VOCAB_ROWS = 4096


def load_streamed_model(folder):
    """Materialize one weight-bearing module at a time. Intended for sequential replay."""
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.modeling_utils import init_empty_weights

    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError("--stream-weights requires a local safetensors checkpoint directory")
    config = AutoConfig.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    if config.model_type not in ("qwen3", "llama") or getattr(config, "quantization_config", None):
        raise ValueError("Streaming supports unquantized Qwen3 and Llama causal LMs")
    with init_empty_weights(include_buffers=False):
        model = AutoModelForCausalLM.from_config(
            config, dtype=torch.float32, attn_implementation="eager", trust_remote_code=False
        )
    if any(b.device.type != "cpu" for b in model.buffers()):
        raise ValueError("Streaming requires initialized CPU buffers")
    index = {}
    for shard in sorted(folder.glob("model*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as data:
            for key in data.keys():
                if key in index:
                    raise ValueError(f"Duplicate checkpoint parameter {key}")
                index[key] = shard
    if not index:
        raise ValueError("No model*.safetensors files in local checkpoint")
    if config.tie_word_embeddings and "lm_head.weight" not in index:
        # HF omits the duplicate output matrix for tied embedding checkpoints.
        alias = {"lm_head.weight": "model.embed_tokens.weight"}
    else:
        alias = {}
    model.requires_grad_(False)
    expected = set()
    for path, module in model.named_modules():
        params = dict(module.named_parameters(recurse=False))
        if not params:
            continue
        names = {name: alias.get(f"{path}.{name}", f"{path}.{name}") for name in params}
        for name, key in names.items():
            if key not in index:
                raise ValueError(f"Missing checkpoint parameter {key}")
            expected.add(key)
            with safe_open(index[key], framework="pt", device="cpu") as data:
                info = data.get_slice(key)
                if tuple(info.get_shape()) != tuple(params[name].shape):
                    raise ValueError(f"Incorrect shape for {key}")
                if info.get_dtype() not in ("BF16", "F16", "F32"):
                    raise ValueError(f"Unsupported checkpoint dtype for {key}")
        if (module is model.get_input_embeddings() and isinstance(module, torch.nn.Embedding)
                and module.max_norm is None and set(names) == {"weight"}):
            key = names["weight"]
            module.forward = _lookup(index[key], key)
        elif (module is model.get_output_embeddings() and isinstance(module, torch.nn.Linear)
              and set(names) == {"weight"}):
            key = names["weight"]
            module.forward = _project(index[key], key)
        else:
            _attach(module, params, names, index, module is model.get_output_embeddings())
    if set(index) != expected:
        raise ValueError(f"Unexpected checkpoint parameters: {sorted(set(index) - expected)[:3]}")
    model._sftdiff_streamed = True
    return model.eval()


def _lookup(path, key):
    """Gather only the input rows from the mapped file before casting to FP32."""
    import torch
    from safetensors import safe_open

    def forward(input):
        with safe_open(path, framework="pt", device="cpu") as data:
            return torch.nn.functional.embedding(input, data.get_tensor(key)).float()

    return forward


def _project(path, key):
    """Compute every output logit, copying a bounded range of weight rows at a time."""
    import torch
    from safetensors import safe_open

    def forward(input):
        with safe_open(path, framework="pt", device="cpu") as data, torch.no_grad():
            matrix = data.get_slice(key)
            vocab = matrix.get_shape()[0]
            logits = input.new_empty((*input.shape[:-1], vocab))
            for start in range(0, vocab, _VOCAB_ROWS):
                stop = min(vocab, start + _VOCAB_ROWS)
                logits[..., start:stop] = torch.nn.functional.linear(input, matrix[start:stop].float())
        return logits.requires_grad_(torch.is_grad_enabled())

    return forward


def _attach(module, placeholders, names, index, output_head):
    import torch
    from safetensors import safe_open

    def load(layer, _args):
        for name, key in names.items():
            with safe_open(index[key], framework="pt", device="cpu") as data:
                value = data.get_tensor(key).to(dtype=torch.float32, copy=True)
            setattr(layer, name, torch.nn.Parameter(value, requires_grad=False))

    def release(layer, _args, output):
        for name, original in placeholders.items():
            setattr(layer, name, original)
        # The native HF loss is computed *after* this module. Retain gradients
        # on its logits alone so the graph never pins earlier layer weights.
        if output_head and output is not None and torch.is_grad_enabled():
            output.requires_grad_(True)
        return output

    module.register_forward_pre_hook(load)
    module.register_forward_hook(release, always_call=True)
