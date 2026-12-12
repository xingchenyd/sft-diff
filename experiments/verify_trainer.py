"""Observe one real Hugging Face Trainer update per case, offline on a seeded tiny Llama."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import tempfile

import accelerate
import torch
import transformers
from transformers import Trainer, TrainerCallback, TrainingArguments

from sftdiff import __version__
from sftdiff.measure import load_model, measure


SEED = 17
LR = 0.01
COUNTS = (3, 151)
OUTPUT = Path(__file__).resolve().parent / "v04_results" / "trainer.json"


def example(count, label_bos):
    ids = [1] + [3 + i % 100 for i in range(count - 1)] + [2]
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": [1 if label_bos else -100, *ids[1:]]}


class Probe(TrainerCallback):
    """Read only. Trainer owns the loss, backward pass, accumulation and optimizer."""

    def __init__(self):
        self.batches = []
        self.gradients = []
        self.head_grad = None
        self.step_count = 0

    def before_head(self, module, inputs):
        self.hidden = inputs[0].detach().clone()

    def after_forward(self, model, inputs, kwargs, output):
        labels = kwargs["labels"].detach().clone()
        logits = output.logits.detach().clone()
        denominator = kwargs.get("num_items_in_batch")
        batch = dict(labels=labels, logits=logits, hidden=self.hidden,
                     num_items_in_batch=None if denominator is None else int(denominator))
        self.batches.append(batch)

        def capture(grad):
            self.gradients.append((batch, grad.detach().clone()))

        output.logits.register_hook(capture)

    def on_pre_optimizer_step(self, args, state, control, model, **kwargs):
        self.head_grad = model.lm_head.weight.grad.detach().clone()
        self.step_count += 1


def project(batch, gradient):
    """Fit grad = coefficient * (softmax(logits) - one_hot(label)) independently in FP64."""
    labels = batch["labels"][0, 1:]
    logits = batch["logits"][0, :-1].double()
    observed = gradient[0, :-1].double()
    if (labels == -100).any() or gradient[0, -1].count_nonzero():
        raise RuntimeError("Unexpected shifted targets or nonzero last-logit gradient")
    unit = logits.softmax(dim=-1)
    unit[torch.arange(len(labels)), labels] -= 1
    weights = (observed * unit).sum(dim=-1) / unit.square().sum(dim=-1)
    residual = torch.linalg.vector_norm(observed - weights[:, None] * unit, dim=-1)
    relative = residual / torch.linalg.vector_norm(observed, dim=-1)
    if not (torch.isfinite(relative).all() and relative.max() < 1e-5 and (weights > 0).all()):
        raise RuntimeError("Actual logit gradients do not match scaled next-token cross entropy")
    return weights, float(relative.max())


def offline_replay(samples, normalization):
    rows = [dict(sample, id=str(i), tokens=sample["input_ids"]) for i, sample in enumerate(samples)]
    result = measure(rows, load_model("tiny", seed=SEED), dict(batch_size=2, microbatch_size=1,
                     normalization=normalization, measure_parameter_gradients=False))
    if result["summary"]["unresolved_count"]:
        raise RuntimeError("Unresolved targets in SFT Diff replay")
    return {row["valid_targets"]: [t["measured_weight"] for t in row["tokens"][1:]]
            for row in result["rows"]}


def train_case(*, pass_count=True, label_bos=False):
    samples = [example(n, label_bos) for n in COUNTS]
    model = load_model("tiny", seed=SEED)
    if not pass_count:
        # Explicit opt-out recognized by Trainer. No change to Llama.forward or its native loss.
        model.accepts_loss_kwargs = False
    before = model.lm_head.weight.detach().clone()
    probe = Probe()
    head_hook = model.lm_head.register_forward_pre_hook(probe.before_head)
    model_hook = model.register_forward_hook(probe.after_forward, with_kwargs=True)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            args = TrainingArguments(output_dir=tmp, use_cpu=True, per_device_train_batch_size=1,
                                     gradient_accumulation_steps=2, max_steps=1, optim="sgd",
                                     learning_rate=LR, weight_decay=0, max_grad_norm=0,
                                     lr_scheduler_type="constant", seed=SEED, data_seed=SEED,
                                     save_strategy="no", logging_strategy="no", report_to="none",
                                     disable_tqdm=True, dataloader_pin_memory=False, dataloader_num_workers=0)
            if args.world_size != 1:
                raise RuntimeError("Run this experiment in one CPU process")
            trainer = Trainer(model=model, args=args, train_dataset=samples, callbacks=[probe])
            trained = trainer.train()
    finally:
        head_hook.remove()
        model_hook.remove()

    if (trained.global_step, probe.step_count, len(probe.batches), len(probe.gradients)) != (1, 1, 2, 2):
        raise RuntimeError("Expected one optimizer update and two observed microbatches")

    # Independently reconstruct dL/dW from each linear head input and its captured output gradient.
    summed = sum(grad[0].double().T @ batch["hidden"][0].double() for batch, grad in probe.gradients)
    head_error = float((summed - probe.head_grad.double()).abs().max())
    after = model.lm_head.weight.detach()
    delta = float(torch.linalg.vector_norm(after - before))
    update_error = float((after.double() - (before.double() - LR * summed)).abs().max())
    if not (head_error < 1e-5 and delta > 0 and update_error < 1e-6):
        raise RuntimeError("Captured gradients do not explain the accumulated lm_head update")

    mode = "token_mean" if pass_count else "microbatch_mean"
    if label_bos:
        mode = "unshifted_label_mean"
    replay = offline_replay(samples, mode)
    shifted_control = offline_replay(samples, "token_mean") if label_bos else None
    observations = {}
    for batch, gradient in probe.gradients:
        weights, residual = project(batch, gradient)
        n = len(weights)
        denom = batch["num_items_in_batch"]
        if (denom is not None) != pass_count or int(batch["labels"][0, 0]) != (1 if label_bos else -100):
            raise RuntimeError("Trainer did not exercise the requested count and first-label controls")
        expected = 1 / (denom if denom is not None else len(samples) * n)
        error = float((weights - expected).abs().max())
        if error > 1e-6:
            raise RuntimeError(f"Unexpected normalization for {n} targets and num_items_in_batch={denom}")
        reference = torch.tensor(replay[n], dtype=torch.float64)
        difference = float((weights - reference).abs().max())
        if difference > 1e-6:
            raise RuntimeError(f"Trainer and {mode} replay disagree: maximum absolute error {difference}")
        row = {
            "effective_targets": n,
            "unmasked_labels": int(batch["labels"].ne(-100).sum()),
            "num_items_in_batch": denom,
            "first_weight": float(weights[0]),
            "weight_sum": float(weights.sum()),
            "max_relative_projection_residual": residual,
            "max_abs_error_vs_forward_denominator": error,
            "replay_first_weight": float(reference[0]),
            "max_abs_difference_vs_replay": difference,
            "weights_in_target_order": weights.tolist(),
        }
        if shifted_control is not None:
            baseline = torch.tensor(shifted_control[n], dtype=torch.float64)
            row["token_mean_control"] = {
                "first_weight": float(baseline[0]),
                "max_abs_difference_vs_trainer": float((weights - baseline).abs().max()),
            }
        observations["short" if n == COUNTS[0] else "long"] = row
    if sorted(row["effective_targets"] for row in observations.values()) != list(COUNTS):
        raise RuntimeError("Trainer did not consume both distinct examples")
    return {
        "model_accepts_loss_kwargs": trainer.model_accepts_loss_kwargs,
        "label_bos": label_bos, "replay_normalization": mode,
        "optimizer_steps": trained.global_step, "microbatches": len(probe.gradients),
        "initial_head_sha256": hashlib.sha256(before.numpy().tobytes()).hexdigest(),
        "head_gradient_max_abs_error": head_error,
        "head_update_l2": delta, "head_update_max_abs_error": update_error,
        "weight_sum": math.fsum(row["weight_sum"] for row in observations.values()),
        **observations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cases = {
        "native": train_case(),
        "no_loss_kwargs": train_case(pass_count=False),
        "native_label_bos": train_case(label_bos=True),
    }
    if len({case["initial_head_sha256"] for case in cases.values()}) != 1:
        raise RuntimeError("Models did not start with equal output weights")
    short = cases["native"]["short"]["first_weight"]
    result = {
        "python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
        "accelerate": accelerate.__version__, "sft_diff": __version__,
        "model": "tiny seeded LlamaForCausalLM", "seed": SEED, "device": "cpu", "dtype": "float32",
        "threads": torch.get_num_threads(), "optimizer": "SGD", "learning_rate": LR,
        "gradient_accumulation_steps": 2, "per_device_train_batch_size": 1,
        "short_token_amplification": cases["no_loss_kwargs"]["short"]["first_weight"] / short,
        "bos_label_weight_ratio": cases["native_label_bos"]["short"]["first_weight"] / short,
        "cases": cases,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, case in cases.items():
        print(name, "num_items_in_batch", case["short"]["num_items_in_batch"],
              "short", case["short"]["first_weight"], "long", case["long"]["first_weight"],
              "total", case["weight_sum"], "lm_head update L2", case["head_update_l2"])
    print(args.out)


if __name__ == "__main__":
    main()
