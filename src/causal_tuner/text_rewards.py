"""Small CPU rules for answers in prose, associations and graph constructions."""

import re
import unicodedata


def normalized(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return " ".join(text.split())


def _strings(values):
    return isinstance(values, list) and bool(values) and all(
        isinstance(v, str) and v and v == v.strip() and len(v) <= 4096 for v in values)


def valid_groups(target):
    if not isinstance(target, dict) or set(target) - {"groups", "abstain", "numbered"}:
        return False
    groups = target.get("groups")
    if not isinstance(groups, list) or not groups or type(target.get("numbered", False)) is not bool:
        return False
    seen = set()
    for group in groups:
        if not _strings(group):
            return False
        keys = set(map(normalized, group))
        if "" in keys or not seen.isdisjoint(keys):
            return False
        seen.update(keys)
    if "abstain" in target:
        abstain = target["abstain"]
        if not isinstance(abstain, dict) or set(abstain) != {"answers", "reward"} or len(groups) != 1:
            return False
        reward = abstain["reward"]
        correct = {_sentence(s) for s in seen}
        if (type(reward) not in (int, float) or not 0 <= reward <= 1 or not _strings(abstain["answers"])
                or any(len(v.splitlines()) != 1 or not _sentence(v) or _sentence(v) in correct
                       for v in abstain["answers"])):
            return False
    return True


def valid_pairs(target):
    return (isinstance(target, list) and bool(target)
            and all(_strings(pair) and len(pair) == 2 for pair in target)
            and len({normalized(v[0]) for v in target}) == len(target))


def valid_choices(target):
    return (isinstance(target, list) and bool(target)
            and all(_strings(choice) and len(choice) >= 2
                    and len(set(map(normalized, choice))) == len(choice) for choice in target))


def valid_schedule(target):
    if not isinstance(target, list) or not target:
        return False
    for event in target:
        if not isinstance(event, dict) or set(event) != {"starts", "duration"}:
            return False
        starts, duration = event["starts"], event["duration"]
        if (type(duration) is not int or duration <= 0 or not isinstance(starts, list) or not starts
                or not all(type(t) is int and 0 <= t <= 1440-duration for t in starts)):
            return False
    return True


def valid_graph(target):
    if not isinstance(target, dict) or set(target) not in ({"vertices", "edges"}, {"vertices", "edges", "colors"}):
        return False
    n, edges, colors = target["vertices"], target["edges"], target.get("colors", 2)
    return (type(n) is int and 2 <= n <= 10 and type(colors) is int and 2 <= colors <= 9
            and isinstance(edges, list) and bool(edges)
            and all(isinstance(edge, list) and len(edge) == 2 and edge[0] != edge[1]
                    and all(type(v) is int and 0 <= v < n for v in edge) for edge in edges))


def _sentence(text):
    return normalized(text).rstrip(".。").rstrip()


def _word(c):
    # Chinese and Japanese answers commonly touch other characters without spaces.
    return (c.isalnum() or c == "_") and not ("\u3040" <= c <= "\u30ff" or "\u3400" <= c <= "\u9fff"
                                              or "\U00020000" <= c <= "\U000323af")


def _spans(text, value):
    """Literal occurrences with word and numeric boundaries, including decimal values."""
    j = text.find(value)
    while j != -1:
        end = j + len(value)
        left, right = text[j-1:j] if j else "", text[end:end+1]
        cut_left = (left and _word(left) and _word(value[0]))
        cut_right = (right and _word(right) and _word(value[-1]))
        decimal = ((j >= 2 and left in ".," and text[j-2].isdigit() and value[0].isdigit())
                   or (end+1 < len(text) and right in ".," and text[end+1].isdigit() and value[-1].isdigit()))
        negative = (left in ("-", "−") and value[0].isdigit() and (j < 2 or not text[j-2].isdigit()))
        if not (cut_left or cut_right or decimal or negative):
            yield j, end
        j = text.find(value, j+1)


def _mentions(text, groups):
    matches = {(a, b, i) for i, group in enumerate(groups) for word in group
               for a, b in _spans(text, normalized(word))}
    # A nested name or a repeated mention cannot fill a second slot.
    used = bytearray(len(text))
    accepted = []
    for a, b, i in sorted(matches, key=lambda x: (x[0]-x[1], x[0], x[2])):
        if not any(used[a:b]):
            accepted.append((a, b, i))
            used[a:b] = b"\x01"*(b-a)
    return sorted(accepted)


_NUMBER = re.compile(
    r"(?<![^\s。;,])(?:\*\*)?(?:\((\d{1,2})\)|(\d{1,2})(?:[)、]|:(?!\d)|\.(?!\d)))(?:\*\*)?[ \t]*"
)


def _numbered_parts(text, groups):
    # Ordinals, dates and times (e.g. "1. Januar" or "19:30") can themselves be answers.
    spans = _mentions(text, groups)
    markers = []
    for m in _NUMBER.finditer(text):
        punctuation = m.end(1 if m[1] else 2)
        if any(start <= m.start() and punctuation < end for start, end, _ in spans):
            continue
        # A sentence-final number can be the answer itself, as in "1. Paris. 2. 42."
        # A label needs a body and cannot immediately follow another label.
        if text[punctuation] == ".":
            if m.end() == len(text) or (markers and markers[-1].end() == m.start()):
                continue
            if m.start() and int(m[2]) > len(groups):
                continue
        if m.start() and not markers and int(m[1] or m[2]) > len(groups):
            continue
        markers.append(m)
    for j, marker in enumerate(markers):
        end = markers[j+1].start() if j+1 < len(markers) else len(text)
        yield int(marker[1] or marker[2]), normalized(text[marker.end():end])


def answer_groups(target, text, complete, prompt):
    """Count each requested fact once, or bind explicitly numbered lines to their question."""
    groups = target["groups"]
    if "abstain" in target and len(text.splitlines()) == 1:
        refusal = target["abstain"]
        if _sentence(text) in map(_sentence, refusal["answers"]):
            return float(refusal["reward"]) if complete else 0.
    value = normalized(text)
    if prompt and (len(value) >= 96 or len(prompt) <= len(text)):
        # Keep natural short quotations while rejecting prompt or passage echoes.
        source = normalized(prompt)
        if source and source in value:
            return 0.
        if len(value) >= 96 and value in source and not any(
                value == normalized(word) for group in groups for word in group):
            return 0.
    if target.get("numbered"):
        parts = list(_numbered_parts(value, groups))
        if parts:
            numbers = {n for n, _ in parts}
            if len(numbers) != len(parts) or any(not 1 <= i <= len(groups) for i in numbers):
                return 0.
            correct = 0
            for number, body in parts:
                hits = {i for _, _, i in _mentions(body, groups)}
                correct += hits == {number-1}
            return correct/len(groups)
    return len({i for _, _, i in _mentions(value, groups)})/len(groups)


def paired_items(target, text):
    """A value must follow its own key before the next known key or record boundary."""
    keys = {normalized(k): i for i, (k, _) in enumerate(target)}
    values = {normalized(v) for _, v in target}
    terms = [[k] for k in keys.keys() | values]
    found = {}
    for part in re.split(r"[\n;；]", text):
        current = None
        # Resolve overlapping names and values together (e.g. "Lake (Iris Lake)").
        for _, _, idx in _mentions(normalized(part), terms):
            word = terms[idx][0]
            if current is not None and word in values and (word not in keys or not found[current]):
                found[current].add(word)
            elif word in keys:
                current = keys[word]
                found.setdefault(current, set())
    return sum(hits == {normalized(target[i][1])} for i, hits in found.items())/len(target)


def choice_parts(target, text):
    """All identified fields must belong to the same valid proposal."""
    choices = [set(map(normalized, choice)) for choice in target]
    terms = [[k] for k in set().union(*choices)]
    found = {terms[i][0] for _, _, i in _mentions(normalized(text), terms)}
    return float(found in choices)


_CLOCK = re.compile(r"(?<!\d)(上午|下午|晚上)?\s*([01]?\d|2[0-3])(?::([0-5]\d)|点(半|[0-5]?\d分?)?)(?!\d)")


def _minutes(match):
    period, hour, minute, spoken = match.groups()
    hour = int(hour)
    if period and not 1 <= hour <= 12:
        return -1
    if period:
        hour = hour % 12 + (12 if period != "上午" else 0)
    return 60*hour + (30 if spoken == "半" else int((minute or spoken or "0").rstrip("分")))


def time_plan(target, text):
    """Read the proposed start times in task order and validate all occupied intervals."""
    text = normalized(text)
    clocks = list(_CLOCK.finditer(text))
    intervals = []
    i = 0
    for event in target:
        if i >= len(clocks):
            return 0.
        start = _minutes(clocks[i])
        end = start + event["duration"]
        if start not in event["starts"] or any(start < b and a < end for a, b in intervals):
            return 0.
        intervals.append((start, end))
        i += 1
        if i < len(clocks) and text[clocks[i-1].end():clocks[i].start()].strip() in ("-", "–", "—", "至", "到"):
            if _minutes(clocks[i]) != end:
                return 0.
            i += 1
    return float(i == len(clocks))


def graph_solution(target, text):
    """Check all graph constraints without enumerating solutions or supplying an answer prefix."""
    value = normalized(text).removesuffix(".").removesuffix("。")
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    if not value.isdigit():
        if not re.fullmatch(r"[0-9](?:(?:\s*(?:->|→|[,、])\s*|\s+)[0-9])+", value.strip()):
            return 0.
        value = "".join(c for c in value if c.isdigit())
    if len(value) != target["vertices"] or not value.isascii() or not value.isdigit():
        return 0.
    digits = list(map(int, value))
    if "colors" in target:
        return float(all(1 <= i <= target["colors"] for i in digits)
                     and all(digits[a] != digits[b] for a, b in target["edges"]))
    return float(sorted(digits) == list(range(len(digits)))
                 and all(digits.index(a) < digits.index(b) for a, b in target["edges"]))
