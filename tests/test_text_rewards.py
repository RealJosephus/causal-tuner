import pytest

from causal_tuner.verifiers import score, validate_target, verify


@pytest.mark.parametrize("rule,target", [
    ("answer_groups", {"groups": []}),
    ("answer_groups", {"groups": [["Tokyo"], ["ＴＯＫＹＯ"]]}),
    ("answer_groups", {"groups": [["a"]], "numbered": 1}),
    ("answer_groups", {"groups": [["a"], ["b"]], "abstain": {"answers": ["unsure"], "reward": .5}}),
    ("answer_groups", {"groups": [["A"]], "abstain": {"answers": ["a."], "reward": .5}}),
    ("answer_groups", {"groups": [["A"]], "abstain": {"answers": ["x"], "reward": float("nan")}}),
    ("paired_items", [["Key", "One"], ["KEY", "Two"]]),
    ("paired_items", [["Key"]]),
    ("choice_parts", [["A", "a"]]),
    ("choice_parts", ["a", "b"]),
    ("time_plan", [{"starts": [-1], "duration": 30}]),
    ("time_plan", [{"starts": [1430], "duration": 15}]),
    ("time_plan", [{"starts": [600], "duration": True}]),
    ("graph_solution", {"vertices": 3, "edges": [[1, 3]]}),
    ("graph_solution", {"vertices": 3, "colors": False, "edges": [[1, 2]]}),
    ("graph_solution", {"vertices": 3, "edges": [[1, 1]]}),
])
def test_invalid_text_targets(rule, target):
    with pytest.raises(ValueError):
        validate_target(rule, target)


@pytest.mark.parametrize("rule", ["answer_groups", "substring_match"])
def test_score_uses_the_entire_long_response(rule):
    target = {"groups": [["Paris"], ["Rome"]]}
    if rule == "substring_match":
        target["count"] = 2
    validate_target(rule, target)
    prefix = "背景。" * 2000
    assert verify(rule, target, prefix + " Paris and Rome.")
    assert score(rule, target, prefix + " Paris.") == .5
    assert score(rule, target, prefix + " Lyon.") == 0
    assert score(rule, target, " " * 5000) == 0
    assert score(rule, target, None) == 0


def test_numbered_questions_and_free_prose():
    t = {"groups": [["林月"], ["青禾图书馆馆长", "图书馆馆长"]], "numbered": True}
    validate_target("answer_groups", t)
    assert verify("answer_groups", t, "小周的导师是林月，她是青禾图书馆馆长。")
    assert verify("answer_groups", t, "1. 林月 2. 青禾图书馆馆长")
    assert verify("answer_groups", t, "**2.** 图书馆馆长\n**1.** 林月")
    assert score("answer_groups", t, "林月，林月。", complete=False) == .5
    assert score("answer_groups", t, "（2）图书馆馆长") == .5
    assert score("answer_groups", t, "1：图书馆馆长\n2：林月") == 0
    assert score("answer_groups", t, "1. 林月\n1. 图书馆馆长") == 0
    assert score("answer_groups", t, "1. 林月、图书馆馆长") == 0
    assert score("answer_groups", t, "1. 林月\n2. 另有其人") == .5


def test_dates_and_numbers_are_not_question_labels():
    t = {"groups": [["1. Januar"], ["19:30"], ["im 6. Jahrhundert"]], "numbered": True}
    assert verify("answer_groups", t, "1. Januar\n19:30\nim 6. Jahrhundert")
    assert verify("answer_groups", t, "1. 1. Januar 2. 19:30 3. im 6. Jahrhundert")
    assert score("answer_groups", {"groups": [["York"], ["New York"]]}, "New York") == .5
    for wrong in ("149", "49.6", "0.49", "49,100", "-49", "49er"):
        assert not verify("answer_groups", {"groups": [["49"]]}, wrong)
    assert verify("answer_groups", {"groups": [["49"]]}, "当天有４９人到场。")
    assert not verify("answer_groups", {"groups": [["art"]]}, "The second part")


def test_numbered_numeric_answers_with_sentence_punctuation():
    t = {"groups": [["Paris"], ["42"]], "numbered": True}
    assert verify("answer_groups", t, "1. Paris. 2. 42.")
    assert verify("answer_groups", t, "2. 42.\n1. Paris.")
    assert verify("answer_groups", t, "1. Paris，2. 42. That's it.")
    assert score("answer_groups", t, "1. Paris. 2. 41.") == .5
    assert score("answer_groups", t, "1. 42. 2. Paris.") == 0
    assert score("answer_groups", t, "1. 42，2. Paris") == 0
    assert verify("answer_groups", {"groups": [["2"], ["Rome"]], "numbered": True}, "1. 2. 2. Rome.")


def test_answer_groups_abstention_and_copying():
    t = {"groups": [["Paris"]], "abstain": {"answers": ["I don't know"], "reward": .5}}
    validate_target("answer_groups", t)
    assert score("answer_groups", t, "I DON'T KNOW.") == .5
    assert score("answer_groups", t, "I don’t know", complete=False) == 0
    assert score("answer_groups", t, "I don’t know, maybe Lyon.") == 0
    assert score("answer_groups", t, "It is Paris, which", complete=False) == 1
    body = "Paris is the capital of France. " * 5
    prompt = body + "What city?"
    assert not verify("answer_groups", t, prompt, prompt=prompt)
    assert not verify("answer_groups", t, body, prompt=prompt)
    assert verify("answer_groups", t, "Paris", prompt=prompt)
    assert verify("answer_groups", {"groups": [[body.strip()]]}, body, prompt=prompt)


def test_key_value_binding():
    t = [["Lake", "Iris Lake"], ["Lantern", "O'Bell"], ["Alice", "Alice"]]
    validate_target("paired_items", t)
    assert verify("paired_items", t, "Lake (Iris Lake)\nLantern – O’Bell\nAlice: Alice")
    assert score("paired_items", t, "Alice: Alice; Alice: Alice") == 1/3
    assert score("paired_items", t, "Lake: O'Bell\nLantern: Iris Lake") == 0
    assert score("paired_items", t, "Lantern: O'Bell or Iris Lake") == 0
    assert score("paired_items", t, "Lantern\nO'Bell") == 0


def test_choose_one_coherent_plan():
    t = [["南园", "桂花楼", "80元"], ["北园", "晓月馆", "98元"]]
    validate_target("choice_parts", t)
    assert verify("choice_parts", t, "逛完南园就去桂花楼吃饭吧，一共80元。")
    assert not verify("choice_parts", t, "南园、晓月馆、80元")
    assert not verify("choice_parts", t, "北园、晓月馆、98元或80元")


def test_time_plan_windows_and_endpoints():
    t = [{"starts": [930, 990], "duration": 30}]
    validate_target("time_plan", t)
    assert verify("time_plan", t, "建议下午3点半开会。")
    assert verify("time_plan", t, "可以约在15：30 到 16:00。")
    assert not verify("time_plan", t, "15:30–16:30")
    assert not verify("time_plan", t, "15:30、16:30")
    t.append({"starts": [945, 960], "duration": 30})
    assert verify("time_plan", t, "第一项15:30，第二项16:00")
    assert not verify("time_plan", t, "15:30 15:45")
    assert not verify("time_plan", t, "16:00 15:30")
    assert not verify("time_plan", t, "15:30")


def test_graph_constraints_and_direction():
    t = {"vertices": 3, "edges": [[0, 1], [2, 1]]}
    validate_target("graph_solution", t)
    assert verify("graph_solution", t, "0 → 2 → 1")
    assert verify("graph_solution", t, "201")
    assert not verify("graph_solution", t, "0211")
    assert not verify("graph_solution", t, "001")
    assert not verify("graph_solution", t, "012")
    t["colors"] = 2
    assert verify("graph_solution", t, "[1, 2, 1]")
    assert not verify("graph_solution", t, "131")
    assert not verify("graph_solution", t, "211")
