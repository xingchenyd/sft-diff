"""Explicit, dataset-wide preflight limits. Omitting a rule leaves it unchecked."""
import hashlib
import json
from pathlib import Path


RULES = {
    "max_zero_target_ratio": "Fraction of conversations with no effective target",
    "max_supervised_prompt_targets": "Supervised user or system tokens",
    "max_supervised_tool_response_targets": "Supervised tool observation tokens",
    "max_partial_turn_loss": "Retained assistant turns with selective supervision loss",
    "max_missing_turn_eos": "Retained multi-turn answers missing effective EOS",
    "max_masked_assistant_eos": "Masked assistant end tokens",
    "max_unobserved_assistant_eos": "Assistant turns without an identifiable end token",
    "max_unattributed_mixed_targets": "Supervised tokens crossing a content boundary",
    "max_truncated_assistant_content_tokens": "Assistant text tokens lost to truncation",
}


def _unique_keys(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate policy key {name!r}")
        result[name] = value
    return result


def load_policy(path):
    raw = Path(path).read_bytes()
    try:
        limits = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique_keys)
    except ValueError as exc:
        raise ValueError(f"invalid policy in {path}: {exc}") from exc
    if not isinstance(limits, dict) or not limits:
        raise ValueError("policy must be a nonempty JSON object of maximum values")
    for key, limit in limits.items():
        if key not in RULES:
            raise ValueError(f"unknown policy key {key!r}, expected one of {', '.join(RULES)}")
        if key == "max_zero_target_ratio":
            if type(limit) not in (int, float) or not 0 <= limit <= 1:
                raise ValueError(f"{key} must be a number between 0 and 1 inclusive")
        elif type(limit) is not int or limit < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    return limits, hashlib.sha256(raw).hexdigest()


def evaluate_policy(report, limits):
    """Report every configured check, with up to five example IDs for failures."""
    summary = report["summary"]
    if not summary["rows"]:
        raise ValueError("cannot check a policy without conversations")
    checks = []
    for rule, limit in limits.items():
        metric = rule.removeprefix("max_")
        ratio = metric == "zero_target_ratio"
        actual = summary["zero_target_rows"] / summary["rows"] if ratio else summary[metric]
        passed = actual <= limit
        examples = []
        if not passed:
            for row in report["rows"]:
                affected = row["valid_targets"] == 0 if ratio else row[metric] > 0
                if affected:
                    examples.append(row["id"])
                    if len(examples) == 5:
                        break
        checks.append(dict(rule=rule, limit=limit, actual=actual, passed=passed, example_ids=examples))
    return {"passed": all(item["passed"] for item in checks), "checks": checks}
