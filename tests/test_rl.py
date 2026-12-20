"""Text RL interchange, policy parity, signed gradients and replay."""

import copy
import json

import pytest
import torch

from causal_tuner.arguments import parse_args
from causal_tuner.data.mixed import training_pipeline
from causal_tuner.modeling.model import CausalLM, Runtime
from causal_tuner.prepare import prepare_dataset
from causal_tuner.train import training_plan
from causal_tuner.training.engine import Trainer, make_optimizer
from causal_tuner.training.rl import advantages
from causal_tuner.training.rollout import (
    DecodeGraph,
    TextPolicy,
    cached_forward,
    generate,
)
from causal_tuner.verifiers import score, validate_target, verify


def record(target="one", rule="exact_match", text="one"):
    return {"messages": [{"role": "user", "content": text}], "target": target, "verifier": rule}


@pytest.mark.parametrize("reward", [0, .07, .73])
def test_scored_answer(reward):
    target = [{"answers": ["Tokyo", "東京"], "reward": 1},
              {"answers": ["I don't know", "我不知道"], "reward": reward}]
    validate_target("scored_answer", target)
    for response in ("TOKYO.", "東京。"):
        assert score("scored_answer", target, response) == 1
    for response in ("I don’t know.", "我不知道。"):
        assert score("scored_answer", target, response) == reward
        assert not verify("scored_answer", target, response)
    for response in ("", "Kyoto", "I don't know, maybe Tokyo", "我不知道\n東京", "[NO_EVIDENCE]"):
        assert score("scored_answer", target, response) == 0
    for response in ("Tokyo", "I don't know"):
        assert score("scored_answer", target, response, complete=False) == 0
    for bad in ([], ["  "], ["Tokyo."], ["A\nB"], "none", [False]):
        with pytest.raises(ValueError):
            validate_target("scored_answer", [target[0], {"answers": bad, "reward": reward}])
    for bad in (-1, 1.01, float("nan"), True, ".5"):
        with pytest.raises(ValueError):
            validate_target("scored_answer", [{"answers": ["x"], "reward": bad}])


def test_substring_match():
    rule = "substring_match"
    target = {"groups": [["東京", "Tokyo"], ["大阪"], ["京都"], ["札幌"]], "count": 3}
    validate_target(rule, target)
    for text in ("東京、大阪、京都", "京都\n東京\n大阪", "I went to Tokyo, then 大阪 and 京都."):
        assert score(rule, target, text, complete=False) == 1
        assert verify(rule, target, text)
    assert score(rule, target, "東京 (Tokyo), 東京") == 1 / 3
    assert score(rule, target, "東京、大阪，还想去京", complete=False) == 2 / 3
    assert not verify(rule, target, "東京、大阪")
    assert score(rule, target, "東京、大阪、京都、札幌") == 1
    assert score(rule, target, "tokyo") == 0
    assert score(rule, target, "Not Tokyo.") == 1 / 3
    assert score(rule, {"groups": [["a.b"]], "count": 1}, "axb") == 0
    pair = {**target, "count": 2, "min_hits": 2}
    validate_target(rule, pair)
    assert score(rule, pair, "Tokyo and 東京") == 0
    assert score(rule, pair, "大阪 or Tokyo", complete=False) == 1


def test_invalid_substring_match_targets():
    target = {"groups": [["red", "rouge"], ["blue"]], "count": 2}
    invalid = [None, [], {}, {"groups": [["red"]]}, {"count": 1}, {**target, "unknown": 1}]
    for groups in (None, [], ["red"], [[], ["blue"]], [["red"], [1]], [["red"], [" "]],
                   [["red"], ["red"]], [["red", "red"], ["blue"]], [["a\rb"], ["blue"]]):
        invalid.append({**target, "groups": groups})
    for field in ("count", "min_hits"):
        invalid.extend({**target, field: n} for n in (False, True, 0, -1, 3, 1.5, None))
    for value in invalid:
        with pytest.raises(ValueError):
            validate_target("substring_match", value)


def prepare(tmp_path, tokenizer, name, records, *, rl=True, flags=()):
    path = tmp_path / (name+".jsonl")
    path.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    args = parse_args(["--repo-id", "fixture", "--dataset-name", str(path),
                       "--output-dir", str(tmp_path/name), *(["--rl"] if rl else []), *flags], prepare=True)
    return str(prepare_dataset(args, tokenizer, 11))


def mixed(names, tokenizer, *flags, context=1024):
    args = parse_args(["--repo-id", "fixture", "--dataset-format", "prepared", "--dataset-name", *names, *flags])
    return args, training_pipeline(args, tokenizer, 11, context)


def test_native_prompt_roundtrip(tmp_path, tokenizer):
    from datasets import load_from_disk
    tokenizer.template += "{% if add_generation_prompt %}assistant {% endif %}"
    rows = [record(["one", "two"]), record("42", "numeric"), record({"get": {"name": "a"}}, "json_match"),
            record({"numbers": [3, 3, 8], "goal": 48}, "expression"),
            record({"groups": [["one", "1"], ["two"]], "count": 2}, "substring_match")]
    path = prepare(tmp_path, tokenizer, "rl", rows)
    ds = load_from_disk(path)
    assert set(ds.column_names) == {"prompt_ids", "verifier", "target"}
    assert ds.features["prompt_ids"].feature.dtype == "int32"
    assert all(r["prompt_ids"] == tokenizer.encode("user one </s> assistant ") for r in ds)
    assert [json.loads(r["target"]) for r in ds] == [r["target"] for r in rows]
    args, pipeline = mixed([path], tokenizer, "--no-shuffle")
    assert [b["_rl"][0]["target"] for b in pipeline.batches()] == [r["target"] for r in rows]
    assert training_plan(args, pipeline)["steps"] == len(rows)
    with pytest.raises(ValueError, match="context"):
        mixed([path], tokenizer, context=6)
    with pytest.raises(ValueError, match="RL row 1"):
        prepare(tmp_path, tokenizer, "over", rows, flags=["--max-sequence-length", "2"])


def test_arrow_json_target_roundtrip(tmp_path, tokenizer):
    import pyarrow as pa
    import pyarrow.parquet as pq
    if not hasattr(pa, "json_"):
        pytest.skip("Arrow JSON extension unavailable")
    rows = [record("42", "numeric"), record(["a", "b"]), record({"a": 1}, "json_match")]
    data = pa.table({"messages": [r["messages"] for r in rows], "verifier": [r["verifier"] for r in rows],
                     "target": pa.array([json.dumps(r["target"]) for r in rows], type=pa.json_())})
    path = tmp_path/"input.parquet"
    pq.write_table(data, path)
    args = parse_args(["--repo-id", "fixture", "--rl", "--dataset-name", str(path),
                       "--output-dir", str(tmp_path/"out")], prepare=True)
    dest = prepare_dataset(args, tokenizer, 11)
    _, pipeline = mixed([str(dest)], tokenizer, "--no-shuffle")
    assert [b["_rl"][0]["target"] for b in pipeline.batches()] == [r["target"] for r in rows]


def test_multi_source_updates_and_cursor(tmp_path, tokenizer):
    r1 = prepare(tmp_path, tokenizer, "r1", [record(text="one "*(i+1)) for i in range(7)])
    r2 = prepare(tmp_path, tokenizer, "r2", [record("42", "numeric")]*3)
    s1 = prepare(tmp_path, tokenizer, "s1", [{"text": "one two"}]*5, rl=False)
    s2 = prepare(tmp_path, tokenizer, "s2", [{"text": "three two"}]*3, rl=False,
                 flags=["--max-sequence-length", "5", "--packing"])
    args, pipe = mixed([r1, r2, s1], tokenizer, "--dataset-name", s2, "--rl-batch-size", "2",
                       "--gradient-accumulation-steps", "2", "--num-train-epochs", "1.5")
    def signature(b):
        return str(b.get("_rl")) if "_rl" in b else str(b["input_ids"].tolist())
    batches = list(pipe.batches())
    assert sum(b["_source_count"] for b in batches) == 17
    plans = training_plan(args, pipe)
    assert plans["batches"][0] == len(batches)
    assert plans["steps"] == 7+4
    i = 0
    while i < len(batches):
        count = batches[i]["_accumulate"]
        chunk = batches[i:i+count]
        assert len({b["_rl"][0]["verifier"] if "_rl" in b else "sft" for b in chunk}) == 1
        assert list(map(signature, pipe.batches(skip=i))) == list(map(signature, batches[i:]))
        i += count
    assert list(map(signature, pipe.batches(1))) != list(map(signature, batches))


@pytest.mark.parametrize("repeats", [(3, 1), (1, 3)])
def test_source_repeats_keep_tails_and_cursor(tmp_path, tokenizer, repeats):
    from collections import Counter
    r = prepare(tmp_path, tokenizer, "r", [record(text="one "*(i+1)) for i in range(7)])
    s = prepare(tmp_path, tokenizer, "s", [{"text": "one two"}]*5, rl=False)
    flags = ["--rl-batch-size", "2", "--gradient-accumulation-steps", "2", "--num-train-epochs", "1"]
    a, pipe = mixed([r, s], tokenizer, *flags, "--dataset-repeats", *map(str, repeats))
    once = mixed([r, s], tokenizer, *flags)[1]
    assert pipe.identity != once.identity
    assert mixed([r, s], tokenizer, *flags, "--dataset-repeats", "1", "1")[1].identity == once.identity
    assert pipe.source_count == 7*repeats[0]+5*repeats[1]
    groups = pipe._groups(0)
    assert groups == pipe._groups(0) and groups != pipe._groups(1)
    for i, size in enumerate((7, 5)):
        seen = Counter(k for j, ids, _ in groups if i == j for k in ids)
        assert seen == Counter({k: repeats[i] for k in range(size)})
    assert training_plan(a, pipe)["steps"] == 2*repeats[0]+3*repeats[1]
    batches = list(pipe.batches(0))
    assert len(batches) == 4*repeats[0]+5*repeats[1]
    assert sum(b["_source_count"] for b in batches) == pipe.source_count
    skip = batches[0]["_accumulate"]
    assert [str(b) for b in pipe.batches(0, skip)] == [str(b) for b in batches[skip:]]


@pytest.mark.parametrize("counts", [["2"], ["1", "0"], ["1", "-2"], ["1", "1", "1"]])
def test_invalid_dataset_repeats(counts, capsys):
    with pytest.raises(SystemExit):
        parse_args(["--repo-id", "base", "--dataset-format", "prepared", "--dataset-name", "a", "b",
                    "--dataset-repeats", *counts])
    assert "dataset_repeats requires one positive integer per dataset" in capsys.readouterr().err


def test_rewards_and_target_checks():
    assert verify("numeric", "42", "42.00") and not verify("numeric", "42", "42 kg")
    assert verify("exact_match", ["a\nb", "b\na"], "b\r\na")
    assert not verify("exact_match", "one", "someone")
    target = {"a": 1, "b": "x"}
    assert verify("json_match", target, '{"b":"x","a":1}')
    for bad in ['{"a":true,"b":"x"}', '{"a":1,"a":1,"b":"x"}', '{"a":NaN,"b":"x"}']:
        assert not verify("json_match", target, bad)
    expr = {"numbers": [3, 3, 8], "goal": 48}
    assert verify("expression", expr, "(3+3)*8")
    for bad in ("48", "6*8", "3**3+8", "3/(3-3)", "abs(3+3)*8"):
        assert not verify("expression", expr, bad)
    for name, value in [("bad", "one"), ("json_match", []), ("numeric", 42),
                        ("exact_match", [1]), ("expression", {"numbers": [2]})]:
        with pytest.raises(ValueError):
            validate_target(name, value)


def test_graded_rewards_are_opt_in():
    target = {"groups": [["Paris", "巴黎"]]}
    validate_target("answer_groups", target)
    assert score("answer_groups", target, "The answer is PARIS.") == 1
    assert score("answer_groups", target, "我认为是巴黎。") == 1
    assert score("answer_groups", target, "a Parisian") == 0
    assert score("exact_match", "Paris", "PARIS.") == 0
    items = {"count": 2, "items": ["one", "two", "three"]}
    validate_target("list_items", items)
    assert score("list_items", items, "two\none") == 1
    assert score("list_items", items, "two") == .375
    assert score("list_items", items, "one\nTwo") == .75
    for bad in ["one\nONE", "one\ntwo\nthree", "one\n\nthree", "one and two"]:
        assert score("list_items", items, bad) == 0
    for rule, value in [("answer_groups", {"groups": [["one"], ["ONE"]]}),
                        ("list_items", {"count": 2, "items": ["one", "ONE"]})]:
        with pytest.raises(ValueError):
            validate_target(rule, value)


def test_history_is_only_prompt_context(tmp_path, tokenizer):
    row = record({"groups": [["ONE"]]}, "answer_groups", "two")
    row["messages"][:0] = [{"role": "user", "content": "three"}, {"role": "assistant", "content": "one"}]
    path = prepare(tmp_path, tokenizer, "history", [row])
    _, pipeline = mixed([path], tokenizer)
    for epoch in (0, 1):
        decoded = next(pipeline.batches(epoch))["_rl"][0]
        assert decoded["prompt_ids"] == tokenizer.encode("user three </s> assistant one </s> user two </s>")
        assert decoded["target"] == {"groups": [["ONE"]]}


def small_model(config, *, device="cpu", flash=False):
    dtype = torch.bfloat16 if flash else torch.float32
    return CausalLM(config, Runtime(rank=4, base_dtype=dtype, compute_dtype=dtype, train_dtype=torch.float32,
                                    attention="flash_attention_2" if flash else "vanilla", checkpoint=False),
                    device=device)


@pytest.mark.parametrize("flash", [False, True])
@torch.no_grad()
def test_prefill_and_decode_match_independent_forwards(tiny_config, flash):
    if flash and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if flash:
        pytest.importorskip("flash_attn")
        tiny_config = copy.copy(tiny_config)
        object.__setattr__(tiny_config, "head_dim", 32)
    dev = "cuda" if flash else "cpu"
    model = small_model(tiny_config, device=dev, flash=flash)
    cache = [(torch.zeros((4, 6, 1, tiny_config.head_dim), device=dev, dtype=model.runtime.compute_dtype),
              torch.zeros((4, 6, 1, tiny_config.head_dim), device=dev, dtype=model.runtime.compute_dtype))
             for _ in model.model.layers]
    ids = torch.tensor([[3, 4, 1], [4, 5, 6]], device=dev)
    pos = torch.arange(3, device=dev).repeat(2, 1)
    first = cached_forward(model, ids, pos, cache, 2)
    lengths = torch.tensor([2, 2, 3, 3], device=dev, dtype=torch.int32)
    token = torch.tensor([[5], [6], [7], [8]], device=dev)
    later = cached_forward(model, token, lengths[:, None].long(), cache, 2, lengths)
    for i, n in enumerate(lengths.tolist()):
        text = torch.cat((ids[i//2, :n], token[i]))[None]
        expected = model({"input_ids": text, "attention_mask": torch.ones_like(text)})
        tol = .04 if flash else 2e-6
        torch.testing.assert_close(first[i//2, n-1], expected[0, n-1], atol=tol, rtol=tol)
        torch.testing.assert_close(later[i, 0], expected[0, n], atol=tol, rtol=tol)


@pytest.mark.parametrize("verifier,target,reward", [
    ("exact_match", "one", 1.), ("answer_groups", {"groups": [["ONE"], ["four"]]}, .5),
])
def test_rloo_signed_gradient_and_skip(monkeypatch, tokenizer, tiny_config, args, verifier, target, reward):
    assert advantages([1, 0, 0]) == [1, -.5, -.5]
    model = small_model(tiny_config)
    policy = TextPolicy(tokenizer, tiny_config, "cpu")
    args.max_grad_norm = 0
    args.weight_decay = .1
    trainer = Trainer(model, make_optimizer(model, args), args, device="cpu")
    rows = [{"prompt_ids": [3, 4], "target": target, "verifier": verifier}]
    monkeypatch.setattr("causal_tuner.training.rl.generate", lambda *a: [[5, 2], [6, 2]])
    head = policy.head(model)
    losses = []
    for arm in (5, 6):
        x = torch.tensor([[3, 4, arm]])
        h = model({"input_ids": x, "attention_mask": torch.ones_like(x)})
        losses.append(torch.nn.functional.cross_entropy(h[0, 1:] @ head.T, torch.tensor([arm, 2]), reduction="sum"))
    expected = reward*(losses[0]-losses[1])/2
    params = [p for p in model.parameters() if p.requires_grad]
    expected_grads = torch.autograd.grad(expected, params)
    m = trainer.rl_update([{"_rl": rows}], policy, step=0, total_steps=2)
    assert m["rl_reward"] == reward/2 and m["rl_informative_groups"] == 1
    assert m["rl_success_rate"] == (.5 if reward == 1 else 0.)
    assert m["loss"] == pytest.approx(expected.item(), abs=2e-6)
    for p, g in zip(params, expected_grads):
        torch.testing.assert_close(p.grad, g, atol=1e-6, rtol=1e-5)
    before = [p.clone() for p in params]
    rows[0]["target"] = {"groups": [["three"]]} if verifier == "answer_groups" else "three"
    m = trainer.rl_update([{"_rl": rows}], policy, step=1, total_steps=2)
    assert m["optimizer_skipped"] and m["microbatches"] == 0
    for p, old in zip(params, before):
        torch.testing.assert_close(p, old, rtol=0, atol=0)
        assert trainer.optimizer.state[p]["step"] == 1


def test_full_tokenizer_support(tokenizer, tiny_config):
    tokenizer.backend.add_special_tokens(["<|audio_0|>", "<|image_0|>", "[MASK]"])
    model = small_model(tiny_config)
    policy = TextPolicy(tokenizer, tiny_config, "cpu")
    assert policy.head(model).shape[0] == len(tokenizer.get_vocab())
    assert policy.stop.nonzero().flatten().tolist() == [2]
    with torch.no_grad():
        model.lm_head.weight.zero_()
    samples = generate(model, policy, [[3, 5]], 128, 3)
    ids = {i for seq in samples for i in seq}
    assert ids == set(tokenizer.get_vocab().values())
    assert all(2 not in seq[:-1] and (len(seq) == 3 or seq[-1] == 2) for seq in samples)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_graph_cache_replays_live_weights(tokenizer, tiny_config, args):
    pytest.importorskip("flash_attn")
    cfg = copy.copy(tiny_config)
    object.__setattr__(cfg, "head_dim", 32)
    args.rl_batch_size, args.rl_max_new_tokens = 2, 6
    args.attn_mechanism = "flash_attention_2"
    model = small_model(cfg, device="cuda", flash=True)
    plain = TextPolicy(tokenizer, cfg, "cuda")
    graph = TextPolicy(tokenizer, cfg, "cuda", args=args, max_prompt=6)
    for prompts in ([[3, 5, 6], [3, 5]], [[3], [3, 4, 5, 6]]):
        torch.manual_seed(91)
        expected = generate(model, plain, prompts, 2, 6)
        torch.manual_seed(91)
        assert generate(model, graph, prompts, 2, 6) == expected
        assert graph.graph is not None
        model.model.layers[0].mlp.down_proj.lora_B.normal_()
    torch.manual_seed(92)
    expected = generate(model, plain, [[3, 5]], 2, 4)
    torch.manual_seed(92)
    assert generate(model, graph, [[3, 5]], 2, 4) == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_graph_compaction_retains_each_live_prefix(tiny_config):
    pytest.importorskip("flash_attn")
    cfg = copy.copy(tiny_config)
    object.__setattr__(cfg, "head_dim", 32)
    model = small_model(cfg, flash=True, device="cuda")
    graph = DecodeGraph(model, 64, 12)
    tokens = torch.randint(3, 32, (32, 5), device="cuda")
    positions = torch.arange(5, device="cuda").repeat(32, 1)
    cached_forward(model, tokens, positions, graph.cache, 2)
    lengths = torch.full((64,), 5, dtype=torch.int32, device="cuda")
    follow = torch.randint(3, 32, (64, 2), device="cuda")
    graph(follow[:, 0], lengths)
    keep = torch.arange(1, 64, 3, device="cuda")
    graph.compact(keep, 6)
    next_graph = graph.fit(len(keep))
    assert next_graph is not graph
    last = next_graph(follow[keep, 1], lengths[keep]+1)
    actual = torch.cat((tokens[keep//2], follow[keep]), dim=1)
    expected = model({"input_ids": actual, "attention_mask": torch.ones_like(actual)})
    torch.testing.assert_close(last, expected[:, -1], rtol=.05, atol=.05)


@pytest.mark.parametrize("count,budget,expected", [
    (8, 1024, ((8, 104),)),
    (8, 80, ((8, 10), (4, 20), (2, 40), (1, 104))),
    (7, 45, ((7, 6), (3, 15), (1, 104))),
    (8, 9, ((1, 104),)),
    (1, 256, ((1, 104),)),
])
def test_sampling_shapes(args, count, budget, expected):
    from causal_tuner.data.rl import sampling_shapes
    args.rl_batch_size, args.rl_token_budget, args.rl_max_new_tokens = count, budget, 4
    assert sampling_shapes(args, 100) == expected


def test_automatic_sampling_limits_and_explicit_override():
    from causal_tuner.data.rl import sampling_shapes
    flags = ["--repo-id", "fixture", "--dataset-name", "fixture"]
    assert parse_args(flags).rl_batch_size == 512
    assert parse_args(flags).rl_token_budget == 131072
    flags.extend(["--rl-token-budget", "131072", "--rl-max-new-tokens", "256"])
    args = parse_args(flags + ["--rl-group-size", "4"])
    assert args.rl_batch_size == 512
    shapes = sampling_shapes(args, 131072)
    assert shapes[:2] == ((256, 512), (128, 1024))
    assert shapes[-1] == (1, 131328)
    assert parse_args(flags + ["--rl-group-size", "8"]).rl_batch_size == 256
    assert parse_args(flags + ["--rl-batch-size", "17"]).rl_batch_size == 17
    for bad in (["--rl-group-size", "0"], ["--rl-batch-size", "0"], ["--rl-token-budget", "0"]):
        with pytest.raises(SystemExit):
            parse_args(flags + bad)


def test_rl_token_budget_preserves_rows_and_resume(tmp_path, tokenizer):
    from collections import Counter

    from causal_tuner.data.rl import sampling_shapes
    lengths = [6]*17 + [7]*9 + [16]*6 + [17]*3 + [36]*4 + [37, 76, 80, 100]
    path = prepare(tmp_path, tokenizer, "lengths", [record(text="one "*(n-2)) for n in lengths])
    args, pipe = mixed([path], tokenizer, "--rl-batch-size", "8", "--rl-token-budget", "80",
                       "--rl-max-new-tokens", "4", "--gradient-accumulation-steps", "2",
                       "--dataset-repeats", "2", "--num-train-epochs", "1")
    assert pipe.max_prompt == max(lengths)
    shapes = sampling_shapes(args, pipe.max_prompt)
    batches = list(pipe.batches())
    assert Counter(len(r["prompt_ids"]) for b in batches for r in b["_rl"]) == Counter(lengths*2)
    assert {len(b["_rl"]) for b in batches} >= {1, 2, 4, 8}
    for batch in batches:
        rows = batch["_rl"]
        width = max(len(r["prompt_ids"]) for r in rows) + 4
        assert len(rows)*width <= 80 or len(rows) == 1
        assert any(len(rows) <= b and width <= cap for b, cap in shapes)
    skip = batches[0]["_accumulate"]
    assert list(pipe.batches(skip=skip)) == batches[skip:]
    plan = training_plan(args, pipe)
    assert plan["batches"] == [len(batches)]
    assert plan["steps"] == sum(1/b["_accumulate"] for b in batches)
    with pytest.raises(SystemExit):
        parse_args(["--repo-id", "fixture", "--dataset-name", "fixture", "--rl-token-budget", "-1"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_graph_shapes_share_storage_and_overwrite_prefixes(tokenizer, tiny_config, args):
    pytest.importorskip("flash_attn")
    cfg = copy.copy(tiny_config)
    object.__setattr__(cfg, "head_dim", 32)
    args.rl_batch_size, args.rl_group_size, args.rl_max_new_tokens = 4, 2, 4
    args.rl_token_budget, args.attn_mechanism = 32, "flash_attention_2"
    model = small_model(cfg, device="cuda", flash=True)
    graph = TextPolicy(tokenizer, cfg, "cuda", args=args, max_prompt=36)
    plain = TextPolicy(tokenizer, cfg, "cuda")
    assert graph.graph_shapes == ((8, 8), (4, 16), (2, 40))
    addresses = []
    for width, count in [(4, 4), (36, 1), (12, 2), (3, 3), (35, 1)]:
        prompts = [[3, 4]+[5+i]*(width-2) for i in range(count)]
        torch.manual_seed(19)
        expected = generate(model, plain, prompts, 2, 4)
        torch.manual_seed(19)
        assert generate(model, graph, prompts, 2, 4) == expected
        assert graph.graph is not None
        addresses.append(tuple(t.data_ptr() for pair in graph.graph.cache for t in pair))
    assert len(set(addresses)) == 1 and len(graph._graphs) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("sizes", [[64, 32, 24, 8], [48, 41, 12, 4]])
@torch.no_grad()
def test_packed_prefill_isolates_segments_and_cache(tiny_config, sizes):
    pytest.importorskip("flash_attn")
    from causal_tuner.training.rollout import _packed_prefill, allocate_cache
    cfg = copy.copy(tiny_config)
    object.__setattr__(cfg, "head_dim", 32)
    model = small_model(cfg, flash=True, device="cuda")
    count, width, group = len(sizes), 64, 3
    ids = torch.randint(3, 32, (count, width), device="cuda")
    lengths = torch.tensor(sizes, device="cuda", dtype=torch.int32)
    positions = torch.arange(width, device="cuda").repeat(count, 1)
    regular = allocate_cache(model, count*group, width+4)
    packed = allocate_cache(model, count*group, width+4)
    first = cached_forward(model, ids, positions, regular, group)
    actual = _packed_prefill(model, ids, lengths, sizes, packed, group)
    torch.testing.assert_close(actual, first[torch.arange(count), lengths-1], atol=.05, rtol=.05)
    for pair in packed:
        for tensor in pair:
            for row, n in enumerate(sizes):
                assert not tensor[row*group:(row+1)*group, n:].count_nonzero()
    lengths = lengths.repeat_interleave(group)
    tokens = torch.randint(3, 32, (count*group, 1), device="cuda")
    pos = lengths[:, None].long()
    a = cached_forward(model, tokens, pos, packed, 1, lengths)
    b = cached_forward(model, tokens, pos, regular, 1, lengths)
    torch.testing.assert_close(a, b, atol=.05, rtol=.05)
