"""Raw and prepared text RL rows, with an explicit chat generation boundary."""

import json

from ..verifiers import validate_target


def validate_prompt(ids, limit, vocab):
    if (not isinstance(ids, list) or not 0 < len(ids) <= limit
            or any(type(i) is not int or not 0 <= i < vocab for i in ids)):
        raise ValueError(f"Expected nonempty prompt_ids within the vocabulary and prompt limit {limit}")


def prepare_prompt(row, tokenizer, limit, vocab):
    messages = row.get("messages")
    if (not isinstance(messages, list) or not messages
            or any(not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant")
                   or not isinstance(m.get("content"), str) for m in messages)
            or messages[-1]["role"] != "user" or not messages[-1]["content"].strip()):
        raise ValueError("Text RL messages must end with a nonempty user request")
    rule, target = row.get("verifier"), row.get("target")
    validate_target(rule, target)
    ids, _ = tokenizer.messages(messages, add_generation_prompt=True)
    validate_prompt(ids, limit, vocab)
    record = dict(prompt_ids=ids, target=json.dumps(target, ensure_ascii=False, allow_nan=False,
                                                    separators=(",", ":")), verifier=rule)
    return record


def decode_prompt(row, limit, vocab):
    validate_prompt(row["prompt_ids"], limit, vocab)
    target = json.loads(row["target"])
    validate_target(row["verifier"], target)
    return {**row, "target": target}
