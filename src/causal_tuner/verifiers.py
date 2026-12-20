"""Deterministic CPU rewards for text responses and decoded JSON targets."""
import ast
import json
import operator
import re
import unicodedata
from collections import Counter
from decimal import Decimal
from fractions import Fraction

from . import text_rewards

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")


def expression(text, target):
    if len(text) > 96 or not re.fullmatch(r"[ 0-9()+*/-]+", text):
        return False
    if "**" in text or "//" in text or re.search(r"\d{4}", text):
        return False
    numbers = []
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            numbers.append(node.value)
            return Fraction(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError("Invalid arithmetic")

    value = visit(ast.parse(text, mode="eval").body)
    return value == target["goal"] and Counter(numbers) == Counter(target["numbers"])


def unique_pairs(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate JSON key")
    return result


def same(x, y):
    if type(x) is not type(y):
        return False
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(same(v, y[k]) for k, v in x.items())
    if isinstance(x, list):
        return len(x) == len(y) and all(same(a, b) for a, b in zip(x, y))
    return x == y


def reject(value):
    raise ValueError("Non-finite number")


def strings(refs):
    return bool(refs) and all(isinstance(s, str) and s.strip() and s == s.strip() and len(s) <= 4096 for s in refs)


def answer_key(text):
    """Normalize a single short response without extracting a claim from prose."""
    value = fold(text).replace("’", "'")
    return value[:-1].rstrip() if value.endswith((".", "。")) else value


def valid_scored_answers(target):
    if not isinstance(target, list) or not target:
        return False
    seen = set()
    for group in target:
        if not isinstance(group, dict) or set(group) != {"answers", "reward"}:
            return False
        values, reward = group["answers"], group["reward"]
        if (type(reward) not in (int, float) or not 0 <= reward <= 1
                or not isinstance(values, list) or not strings(values)
                or any(len(s.splitlines()) != 1 for s in values)):
            return False
        keys = set(map(answer_key, values))
        if "" in keys or not seen.isdisjoint(keys):
            return False
        seen.update(keys)
    return True


def valid_substring_match(target):
    if not isinstance(target, dict) or set(target) - {"groups", "count", "min_hits"}:
        return False
    groups, count, minimum = target.get("groups"), target.get("count"), target.get("min_hits", 1)
    if (not isinstance(groups, list) or type(count) is not int or type(minimum) is not int
            or not 1 <= minimum <= count <= len(groups)):
        return False
    seen = set()
    for group in groups:
        if not isinstance(group, list) or not strings(group):
            return False
        for word in group:
            if word in seen or "\r" in word:
                return False
            seen.add(word)
    return True


def validate_target(verifier, target):
    """Fail on a malformed task before generating any responses."""
    refs = target if isinstance(target, list) else [target]
    if verifier == "exact_match":
        valid = strings(refs)
    elif verifier == "substring_match":
        valid = valid_substring_match(target)
    elif verifier == "answer_groups":
        valid = text_rewards.valid_groups(target)
    elif verifier == "paired_items":
        valid = text_rewards.valid_pairs(target)
    elif verifier == "choice_parts":
        valid = text_rewards.valid_choices(target)
    elif verifier == "time_plan":
        valid = text_rewards.valid_schedule(target)
    elif verifier == "graph_solution":
        valid = text_rewards.valid_graph(target)
    elif verifier == "scored_answer":
        valid = valid_scored_answers(target)
    elif verifier == "list_items":
        valid = (isinstance(target, dict) and set(target) == {"items", "count"}
                 and type(target["count"]) is int and isinstance(target["items"], list)
                 and 1 <= target["count"] <= len(target["items"]) and strings(target["items"])
                 and all(len(s.splitlines()) == 1 for s in target["items"])
                 and len(set(map(fold, target["items"]))) == len(target["items"]))
    elif verifier == "numeric":
        valid = isinstance(target, str) and len(target) <= 64 and DECIMAL.fullmatch(target)
    elif verifier == "json_match":
        valid = refs and all(isinstance(obj, dict) for obj in refs)
    elif verifier == "expression":
        valid = (isinstance(target, dict) and set(target) == {"numbers", "goal"}
                 and type(target["goal"]) is int and isinstance(target["numbers"], list)
                 and 2 <= len(target["numbers"]) <= 16
                 and all(type(n) is int and 0 <= n <= 999 for n in target["numbers"]))
    else:
        raise ValueError(f"Unknown verifier {verifier!r}")
    if not valid:
        raise ValueError(f"Invalid target for {verifier}")
    json.dumps(target, allow_nan=False)


def fold(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def list_items(target, text):
    """Unordered selection without duplicate items or unbounded guesses."""
    count = target["count"]
    lines = text.splitlines()
    if not 1 <= len(lines) <= count or any(not v.strip() for v in lines):
        return 0.
    items = set(target["items"])
    if len(lines) == count and len(set(lines)) == count and items.issuperset(lines):
        return 1.
    expected = set(map(fold, items))
    answers = {fold(v) for v in lines}
    if len(answers) != len(lines):
        return 0.
    return .75 * len(answers & expected) / count


def substring_match(target, text):
    """Count each group of literal alternatives once, including in truncated prose."""
    count = target["count"]
    hits = 0
    for group in target["groups"]:
        if any(word in text for word in group):
            hits += 1
            if hits == count:
                return 1.
    return hits / count if hits >= target.get("min_hits", 1) else 0.


def score(verifier, target, response, *, complete=True, prompt=None):
    """Return a bounded reward for a decoded response."""
    if not isinstance(response, str) or len(response) > 4096 or not response.strip():
        return 0.
    text = response.strip().replace("\r\n", "\n").replace("\r", "\n")
    if verifier == "substring_match":
        return substring_match(target, text)
    if verifier == "answer_groups":
        return text_rewards.answer_groups(target, text, complete, prompt)
    if verifier == "paired_items":
        return text_rewards.paired_items(target, text)
    if verifier == "choice_parts":
        return text_rewards.choice_parts(target, text)
    if verifier == "time_plan":
        return text_rewards.time_plan(target, text)
    if verifier == "graph_solution":
        return text_rewards.graph_solution(target, text)
    if verifier == "scored_answer":
        if not complete or len(text.splitlines()) != 1:
            return 0.
        key = answer_key(text)
        for group in target:
            if key in map(answer_key, group["answers"]):
                return float(group["reward"])
        return 0.
    if verifier == "list_items":
        return list_items(target, text)
    return float(binary(verifier, target, text))


def verify(verifier, target, response, *, prompt=None):
    """Only a full score counts as a successful response."""
    return score(verifier, target, response, prompt=prompt) == 1.


def binary(verifier, target, text):
    try:
        if verifier == "exact_match":
            return text in target if isinstance(target, list) else text == target
        if verifier == "numeric":
            return len(text) <= 64 and DECIMAL.fullmatch(text) is not None and Decimal(text) == Decimal(target)
        if verifier == "expression":
            return expression(text, target)
        if verifier == "json_match":
            parsed = json.loads(text, object_pairs_hook=unique_pairs, parse_constant=reject)
            json.dumps(parsed, allow_nan=False)
            refs = target if isinstance(target, list) else [target]
            return isinstance(parsed, dict) and any(same(parsed, ref) for ref in refs)
    except (ValueError, SyntaxError, ArithmeticError, RecursionError):
        return False
    raise ValueError(f"Unknown verifier {verifier!r}")
