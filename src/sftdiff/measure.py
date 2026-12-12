"""Read loss coefficients from a real CPU causal LM backward pass."""

from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager
import math


def load_model(model_id="tiny", *, revision=None, local_files_only=False,
               vocab_size=256, seed=17, max_positions=512):
    """Load a local/Hub checkpoint, or create a seeded, offline HF Llama model."""
    import torch
    from transformers import AutoModelForCausalLM, LlamaConfig

    if str(model_id) == "tiny":
        if vocab_size < 3 or max_positions < 2:
            raise ValueError("tiny requires vocab_size >= 3 and max_positions >= 2")
        settings = LlamaConfig(
            vocab_size=vocab_size, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=max_positions, attention_dropout=0.0,
            pad_token_id=0, bos_token_id=1, eos_token_id=2, use_cache=False,
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = AutoModelForCausalLM.from_config(settings, attn_implementation="eager")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_id), revision=revision, local_files_only=local_files_only,
            trust_remote_code=False, attn_implementation="eager", dtype=torch.float32,
        )
    return model.cpu().float().eval()


@contextmanager
def _isolated_backward(model):
    """An audit must preserve the caller's gradients and per-module train/eval flags."""
    saved_grads = [(p, p.grad) for p in model.parameters()]
    training = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        yield
    finally:
        for parameter, gradient in saved_grads:
            parameter.grad = gradient
        for module, flag in training:
            module.training = flag


def _positive_integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _prepare_rows(rows, vocab_size):
    result = []
    for row in rows:
        ids, labels = row["input_ids"], row["labels"]
        meta = row["tokens"]
        if not ids or len(labels) != len(ids) or len(meta) != len(ids):
            raise ValueError(f"row {row['id']!r} needs nonempty aligned input_ids, labels and tokens")
        if any(not isinstance(x, int) or not 0 <= x < vocab_size for x in ids):
            raise ValueError(f"row {row['id']!r} has input_ids outside the model vocabulary")
        if any(not isinstance(y, int) or (y != -100 and not 0 <= y < vocab_size) for y in labels):
            raise ValueError(f"row {row['id']!r} has an invalid label")
        records = []
        for pos, token in enumerate(meta):
            record = dict(token) if isinstance(token, Mapping) else {"token": token}
            record.update(position=pos, measured_weight=None,
                          status="no_predecessor" if pos == 0 else "missing_gradient")
            records.append(record)
        result.append({"id": row["id"], "tokens": records})
    return result


def _observe(logits, gradient, batch, reports, *, chunk_size=8, expected_weight=None):
    """Infer coefficients from non-target coordinates, then replay native FP32 CE."""
    import torch
    from torch.nn import functional as F

    loss_sum = 0.0
    for bi, (example, report) in enumerate(zip(batch, reports)):
        length = len(example["labels"])
        for start in range(1, length, chunk_size):
            stop = min(length, start + chunk_size)
            labels = torch.tensor(example["labels"][start:stop], dtype=torch.long)
            z = logits[bi, start-1:stop-1].detach().requires_grad_()
            g = gradient[bi, start-1:stop-1].detach().double()
            target = labels.clamp_min(0)[:, None]
            with torch.enable_grad():
                reference = F.cross_entropy(z, labels, reduction="none")
            loss_sum += reference.detach().double().sum().item()
            unit, = torch.autograd.grad(reference, z, torch.ones_like(reference), retain_graph=True)
            # The true-class coordinate subtracts nearly equal terms when the
            # model is confident. Non-target CE coordinates contain no subtraction.
            off_target = unit.double().scatter_(1, target, 0.0)
            observed_off = g.scatter(1, target, 0.0)
            norm_sq = off_target.square().sum(-1)
            coeff = (observed_off * off_target).sum(-1) / norm_sq.clamp_min(torch.finfo(torch.float64).tiny)
            # In FP32, scaling a unit gradient is not always identical to
            # scaling the loss before log_softmax backward, including for y.
            replay, = torch.autograd.grad(reference, z, coeff.float())
            observed_norm = torch.linalg.vector_norm(g, dim=1)
            residual = torch.linalg.vector_norm(g - replay.double(), dim=1)
            reference_peak = off_target.abs().amax(-1)
            observed_peak = observed_off.abs().amax(-1)
            noise_floor = torch.finfo(torch.float32).tiny * 32
            for off, label in enumerate(labels.tolist()):
                rec = report["tokens"][start + off]
                if not all(math.isfinite(float(x[off])) for x in (norm_sq, coeff, observed_norm, residual)):
                    rec["status"] = "non_finite_gradient"
                elif label == -100:
                    if observed_norm[off] == 0:
                        rec.update(status="masked", measured_weight=0.0)
                    else:
                        rec["status"] = "mask_violation"
                elif reference_peak[off] < noise_floor:
                    rec["status"] = "unidentifiable"
                elif 0 < observed_peak[off] < noise_floor:
                    rec["status"] = "unidentifiable"
                elif (observed_peak[off] == 0 and expected_weight is not None and expected_weight > 0
                      and reference_peak[off] * expected_weight < noise_floor):
                    rec["status"] = "unidentifiable"
                elif coeff[off] < 0 or residual[off] > 1e-4 * observed_norm[off]:
                    rec["status"] = "non_ce_gradient"
                else:
                    rec.update(status="measured", measured_weight=float(coeff[off]))
    return loss_sum


def _backward_microbatch(model, batch, reports, factor, num_targets, collect_parameters):
    import torch

    n = max(len(r["input_ids"]) for r in batch)
    ids = torch.zeros((len(batch), n), dtype=torch.long)
    attention = torch.zeros_like(ids)
    labels = torch.full_like(ids, -100)
    for i, row in enumerate(batch):
        length = len(row["input_ids"])
        ids[i, :length] = torch.tensor(row["input_ids"])
        attention[i, :length] = 1
        labels[i, :length] = torch.tensor(row["labels"])
    output = model(input_ids=ids, attention_mask=attention, labels=labels,
                   use_cache=False, return_dict=True)
    loss, logits = getattr(output, "loss", None), getattr(output, "logits", None)
    if not isinstance(loss, torch.Tensor) or loss.numel() != 1 or not torch.isfinite(loss):
        raise ValueError("model must expose a finite scalar training loss")
    if not isinstance(logits, torch.Tensor) or logits.ndim != 3 or logits.shape[:2] != ids.shape:
        raise ValueError("backend must expose full aligned logits from the actual loss path")
    if logits.dtype != torch.float32 or loss.dtype != torch.float32:
        raise ValueError("measurement requires FP32 logits and loss")
    # Python accepts scales which silently underflow or overflow in the model's
    # FP32 objective. Catch them before reporting a plausible Python-float loss.
    scale_tensor = loss.new_tensor(factor)
    scaled_loss = loss * scale_tensor
    if (not torch.isfinite(scale_tensor) or not torch.isfinite(scaled_loss)
            or (factor > 0 and float(scale_tensor / num_targets) < torch.finfo(torch.float32).tiny)):
        raise ValueError("loss_scale yields an overflowing or underflowing FP32 loss/target coefficient")
    scaled_value = float(scaled_loss.detach())
    expected = []
    def capture(g):
        expected.append(_observe(logits, g, batch, reports, expected_weight=factor/num_targets))

    handle = logits.register_hook(capture) if logits.requires_grad else None
    try:
        if not loss.requires_grad:
            raise ValueError("the training loss does not participate in autograd")
        if collect_parameters:
            scaled_loss.backward()
        elif logits.requires_grad:
            # Retain the real loss path but stop before expensive model parameter gradients.
            scaled_loss.backward(inputs=(logits,))
    finally:
        if handle is not None:
            handle.remove()
    native = float(loss.detach())
    if expected and not math.isclose(native, sum(expected)/num_targets, rel_tol=1e-4, abs_tol=2e-6):
        # A projected gradient may look collinear even for a different objective.
        for report in reports:
            for rec in report["tokens"][1:]:
                if rec["status"] == "measured":
                    rec.update(status="unsupported_loss", measured_weight=None)
        return native, scaled_value, "unsupported_loss"
    return native, scaled_value, "observed" if expected else "missing_gradient"


def _counts(reports):
    records = [t for row in reports for t in row["tokens"]]
    return (dict(Counter(t["status"] for t in records)),
            math.fsum(t["measured_weight"] for t in records if t["measured_weight"] is not None))


def measure(rows, model, config=None):
    """Measure target-indexed coefficients in each logical batch without stepping an optimizer.

    token_mean weights each native microbatch mean by its nonignored targets. In
    microbatch_mean each nonempty microbatch gets one equal share. Empty groups
    have no native CE mean and are recorded without a backward call.
    unshifted_label_mean counts all nonignored labels across the logical batch
    before the causal shift, as in Trainer paths using that denominator. loss_scale
    is an intentional multiplier on the objective, not an AMP scale.
    """
    import torch

    rows = list(rows)
    if not rows:
        raise ValueError("at least one encoded row is required")
    cfg = config or {}
    batch_size = _positive_integer(cfg.get("batch_size", len(rows)), "batch_size")
    micro_size = _positive_integer(cfg.get("microbatch_size", 1), "microbatch_size")
    normalization = cfg.get("normalization", "token_mean")
    if normalization not in ("token_mean", "microbatch_mean", "unshifted_label_mean"):
        raise ValueError("normalization must be token_mean, microbatch_mean or unshifted_label_mean")
    scale = float(cfg.get("loss_scale", 1.0))
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("loss_scale must be finite and nonnegative")
    if torch.is_inference_mode_enabled():
        raise ValueError("cannot measure inside torch.inference_mode")
    streamed = getattr(model, "_sftdiff_streamed", False)
    if streamed and cfg.get("measure_parameter_gradients", True):
        raise ValueError("Streamed weights support logits gradients only, set measure_parameter_gradients=false")
    if any(p.device.type != ("meta" if streamed else "cpu") or (p.is_floating_point() and p.dtype != torch.float32)
           for p in model.parameters()):
        raise ValueError("measurement supports CPU FP32 model parameters")

    reports = _prepare_rows(rows, model.config.vocab_size)
    collect_parameters = cfg.get("measure_parameter_gradients", True)
    target_counts = [sum(label != -100 for label in row["labels"][1:]) for row in rows]
    steps = []
    with torch.enable_grad(), torch.autocast("cpu", enabled=False), _isolated_backward(model):
        for start in range(0, len(rows), batch_size):
            end = min(len(rows), start + batch_size)
            slices = [(i, min(i+micro_size, end)) for i in range(start, end, micro_size)]
            targets = [sum(target_counts[i:j]) for i, j in slices]
            total, nonempty = sum(targets), sum(n > 0 for n in targets)
            denominator = total
            if normalization == "unshifted_label_mean":
                denominator += sum(row["labels"][0] != -100 for row in rows[start:end])
            model.zero_grad(set_to_none=True)
            microbatches = []
            step_loss = 0.0
            for (i, j), count in zip(slices, targets):
                if count == 0:
                    for rep in reports[i:j]:
                        for rec in rep["tokens"][1:]:
                            rec["status"] = "no_targets"
                    microbatches.append({"valid_targets": 0, "status": "no_targets"})
                    continue
                factor = scale * (1 / nonempty if normalization == "microbatch_mean" else count / denominator)
                native, scaled_value, status = _backward_microbatch(
                    model, rows[i:j], reports[i:j], factor, count, collect_parameters
                )
                step_loss += scaled_value
                microbatches.append({"status": status, "valid_targets": count,
                                     "native_loss": native, "multiplier": factor})
            for i in range(start, end):
                row = reports[i]
                status_counts, row["measured_weight_sum"] = _counts([row])
                row["valid_targets"] = target_counts[i]
                row["unresolved_count"] = target_counts[i] - status_counts.get("measured", 0)
                row["step"] = len(steps)
            counts, weight_sum = _counts(reports[start:end])
            gradient_l2 = None
            if nonempty and collect_parameters:
                gradient_l2 = math.hypot(*(float(torch.linalg.vector_norm(chunk, dtype=torch.float64))
                                           for p in model.parameters() if p.grad is not None
                                           for chunk in p.grad.detach().reshape(-1).split(262144)))
                if not math.isfinite(gradient_l2):
                    raise ValueError("the model produced nonfinite parameter gradients")
            steps.append({"step": len(steps), "absolute_weight_sum": weight_sum,
                          "valid_targets": total, "unresolved_count": total - counts.get("measured", 0),
                          "status_counts": counts, "gradient_l2": gradient_l2,
                          "loss": step_loss if nonempty else None, "microbatches": microbatches})
            if normalization == "unshifted_label_mean":
                steps[-1]["unshifted_denominator"] = denominator
    counts, weight_sum = _counts(reports)
    return {"rows": reports, "steps": steps,
            "summary": {"absolute_weight_sum": weight_sum, "valid_targets": sum(target_counts),
                        "unresolved_count": sum(s["unresolved_count"] for s in steps),
                        "status_counts": counts, "logical_steps": len(steps)}}
