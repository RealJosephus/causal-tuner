"""Batched on-policy text generation on the training model, with a temporary MQA/GQA cache."""

import torch
from torch.nn import functional as F

from ..modeling.rotary import rotary_values, rotate


class TextPolicy:
    """Use exactly the same output support for sampling and differentiating log probabilities."""

    def __init__(self, tokenizer, config, device, *, args=None, max_prompt=0):
        self.tokenizer = tokenizer
        self.prefill_budget = args.microbatch_token_budget if args is not None else 0
        self.graph = self.graph_shape = None
        if (args is not None and args.rl_cuda_graph and args.attn_mechanism == "flash_attention_2"
                and args.quantization == "none" and torch.device(device).type == "cuda" and max_prompt):
            self.graph_shape = (args.rl_batch_size * args.rl_group_size, max_prompt + args.rl_max_new_tokens)
        self.eos = config.eos_ids
        self.vocab_size = len(tokenizer.get_vocab())
        self.stop = torch.zeros(self.vocab_size, dtype=torch.bool, device=device)
        self.stop[list(self.eos)] = True

    def head(self, model):
        # Exclude only alignment padding at the end of the weight table.
        return model.lm_head.weight[:self.vocab_size]


def _attention(q, k, v, cache, lengths, group_size, flash):
    keys, values = cache
    if lengths is None:
        # Right padding never precedes a real query. Prefill each distinct
        # prompt once and copy the small KV heads to its independent branches.
        b, s = k.shape[:2]
        for dst, src in ((keys, k), (values, v)):
            dst[:b*group_size, :s].unflatten(0, (b, group_size)).copy_(src[:, None])
        if flash:
            from flash_attn import flash_attn_func
            return flash_attn_func(q, k, v, causal=True)
        mask = None
    elif flash:
        from flash_attn import flash_attn_with_kvcache
        return flash_attn_with_kvcache(q, keys, values, k=k, v=v, cache_seqlens=lengths)
    else:
        batch = torch.arange(len(q), device=q.device)
        keys[batch, lengths] = k[:, 0]
        values[batch, lengths] = v[:, 0]
        k, v = keys, values
        mask = torch.arange(keys.size(1), device=q.device)[None, None, None, :] <= lengths[:, None, None, None]
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                          attn_mask=mask, is_causal=lengths is None,
                                          enable_gqa=True).transpose(1, 2)


def cached_forward(model, ids, positions, cache, group_size, lengths=None):
    """Prompt prefill or one incremental token. Positions are local to each branch."""
    c, r = model.config, model.runtime
    cosine, sine = rotary_values(positions, c, r.compute_dtype)
    x = model.model.embed_tokens(ids).to(r.compute_dtype)
    for layer, state in zip(model.model.layers, cache, strict=True):
        a = layer.self_attn
        h = layer.input_layernorm(x)
        q = rotate(a.q_proj(h).unflatten(-1, (c.num_attention_heads, c.head_dim)), cosine, sine)
        k = rotate(a.k_proj(h).unflatten(-1, (c.num_key_value_heads, c.head_dim)), cosine, sine)
        v = a.v_proj(h).unflatten(-1, (c.num_key_value_heads, c.head_dim))
        y = _attention(q, k, v, state, lengths, group_size, r.attention == "flash_attention_2")
        x = x + a.o_proj(y.flatten(2))
        x = layer.mlp(layer.post_attention_layernorm(x), residual=x)
    return model.model.norm(x)


def allocate_cache(model, count, capacity):
    c, r = model.config, model.runtime
    device = model.lm_head.weight.device
    if device.type == "cuda":
        need = 2*c.num_hidden_layers*count*capacity*c.kv_size*r.compute_dtype.itemsize
        allocated = torch.cuda.memory_allocated(device)
        free = torch.cuda.mem_get_info(device)[0]+torch.cuda.memory_reserved(device)-allocated
        if r.gpu_budget_bytes is not None:
            free = min(free, r.gpu_budget_bytes-allocated)
        if need > free:
            raise MemoryError(f"RL KV cache needs {need/1024**3:.2f} GiB. Lower rl_batch_size or rl_group_size.")
    shape = (count, capacity, c.num_key_value_heads, c.head_dim)
    return [tuple(torch.zeros(shape, device=device, dtype=r.compute_dtype)
                  for _ in range(2)) for _ in model.model.layers]


class DecodeGraph:
    """Capture only the deterministic one-token decoder. Parameters update in place."""

    def __init__(self, model, count, capacity, *, cache=None):
        device = model.lm_head.weight.device
        self.cache = allocate_cache(model, count, capacity) if cache is None else cache
        # All graph sizes share the same KV allocation. Capture before
        # prefill, since warming the decoder writes into cache slot zero.
        self.smaller = None
        if count >= 64:
            half = [(k[:count//2], v[:count//2]) for k, v in self.cache]
            self.smaller = DecodeGraph(model, count//2, capacity, cache=half)
        self.ids = torch.zeros((count, 1), dtype=torch.long, device=device)
        self.lengths = torch.zeros(count, dtype=torch.int32, device=device)
        def decode():
            return cached_forward(model, self.ids, self.lengths[:, None].long(), self.cache, 1, self.lengths)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            decode()
            decode()
        torch.cuda.current_stream(device).wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = decode()

    def __call__(self, ids, lengths):
        # A partial batch can reuse the same graph. Inactive rows only write
        # their own slot zero and are not sampled or scored.
        n = len(ids)
        self.ids[:n].copy_(ids[:, None])
        self.lengths[:n].copy_(lengths)
        self.lengths[n:].zero_()
        self.graph.replay()
        return self.output[:n, 0]

    def fit(self, n):
        graph = self
        while graph.smaller is not None and len(graph.smaller.ids) >= n:
            graph = graph.smaller
        return graph

    def compact(self, active, width):
        # Only move the valid prefix. Scratch space is one layer's K or V.
        for pair in self.cache:
            for value in pair:
                prefix = value[:, :width]
                prefix[:len(active)].copy_(prefix.index_select(0, active))


@torch.no_grad()
def generate(model, policy, prompts, group_size, max_new_tokens):
    device = model.lm_head.weight.device
    c = model.config
    width = max(map(len, prompts))
    if not min(map(len, prompts)) or width + max_new_tokens > c.max_position_embeddings:
        raise ValueError("Prompt plus completion exceeds the model context")
    if policy.graph_shape:
        # Bound the number of shape-specialized prefill kernels. Extra right
        # padding does not enter the causal prefix or the cache sequence length.
        capacity = min(c.max_position_embeddings, policy.graph_shape[1]) - max_new_tokens
        width = max(width, min((width+15)//16*16, capacity))
    b = len(prompts)
    tokens = torch.tensor([p + [c.pad_token_id]*(width-len(p)) for p in prompts], device=device)
    lengths = torch.tensor(list(map(len, prompts)), dtype=torch.int32, device=device)
    graph = None
    if (policy.graph_shape and policy.graph_shape[0] >= b*group_size
            and width+max_new_tokens <= policy.graph_shape[1] and max_new_tokens > 1):
        if policy.graph is None:
            policy.graph = DecodeGraph(model, *policy.graph_shape)
        graph = policy.graph.fit(b*group_size)
    cache = graph.cache if graph else allocate_cache(model, b*group_size, width+max_new_tokens)
    # Bound prefill activations even when a large decode batch has long
    # prompts. Every chunk writes directly into its own branch slots.
    chunk = max(1, policy.prefill_budget//width) if policy.prefill_budget else b
    last_rows = []
    for offset in range(0, b, chunk):
        part = tokens[offset:offset+chunk]
        start, stop = offset*group_size, (offset+len(part))*group_size
        slots = [(k[start:stop], v[start:stop]) for k, v in cache]
        positions = torch.arange(width, device=device).expand(len(part), -1).contiguous()
        hidden = cached_forward(model, part, positions, slots, group_size)
        last_rows.append(hidden[torch.arange(len(part), device=device), lengths[offset:offset+chunk]-1])
        del hidden
    last = torch.cat(last_rows)
    lengths = lengths.repeat_interleave(group_size)
    head = policy.head(model).to(model.runtime.compute_dtype)
    finished = torch.zeros(b*group_size, dtype=torch.bool, device=device)
    outputs = torch.full((b*group_size, max_new_tokens), policy.eos[0], device=device, dtype=torch.long)
    original_rows = torch.arange(b*group_size, device=device)
    for step in range(max_new_tokens):
        logits = F.linear(last, head).float()
        if not step:
            logits = logits.repeat_interleave(group_size, dim=0)
        # Exponential race in log space gives independent categorical samples.
        next_ids = logits.sub_(torch.empty_like(logits).exponential_().log_()).argmax(dim=-1)
        del logits
        outputs[original_rows, step] = next_ids
        finished |= policy.stop[next_ids]
        live = len(finished) - int(finished.sum())
        if step + 1 == max_new_tokens or not live:
            break
        if graph:
            smaller = graph.fit(live)
            if smaller is not graph:
                keep = (~finished).nonzero().flatten()
                graph.compact(keep, width+step)
                original_rows = original_rows[keep]
                next_ids, lengths = next_ids[keep], lengths[keep]
                finished = finished[keep]
                graph = smaller
            last = graph(next_ids, lengths)
        else:
            last = cached_forward(model, next_ids[:, None], lengths[:, None].long(),
                                  cache, group_size, lengths)[:, 0]
        lengths += 1
    results = outputs[:, :step+1].tolist()
    # Keep the first EOS as an action in the objective, never decode trailing filler.
    for seq in results:
        end = next((i+1 for i, t in enumerate(seq) if t in policy.eos), len(seq))
        del seq[end:]
    return results
