"""Batched on-policy text generation on the training model, with a temporary MQA/GQA cache."""

import torch
from torch.nn import functional as F

from ..data.rl import sampling_shapes
from ..modeling.rotary import rotary_values


class TextPolicy:
    """Use exactly the same output support for sampling and differentiating log probabilities."""

    def __init__(self, tokenizer, config, device, *, args=None, max_prompt=0):
        self.tokenizer = tokenizer
        self.prefill_budget = args.microbatch_token_budget if args is not None else 0
        self.pack_prefill = bool(args is not None and args.attn_mechanism == "flash_attention_2"
                                 and args.quantization == "none" and torch.device(device).type == "cuda")
        self.graph = self._pool = None
        self.graph_shapes, self._graphs = (), {}
        if (args is not None and args.rl_cuda_graph and args.attn_mechanism == "flash_attention_2"
                and args.quantization == "none" and torch.device(device).type == "cuda" and max_prompt):
            self.graph_shapes = tuple((b*args.rl_group_size, capacity)
                                      for b, capacity in sampling_shapes(args, max_prompt))
        self.eos = config.eos_ids
        self.vocab_size = len(tokenizer.get_vocab())
        self.stop = torch.zeros(self.vocab_size, dtype=torch.bool, device=device)
        self.stop[list(self.eos)] = True

    def head(self, model):
        # Exclude only alignment padding at the end of the weight table.
        return model.lm_head.weight[:self.vocab_size]

    def decoder(self, model, shape):
        """Only one batch is live. Reinterpret the same KV storage for each graph."""
        if shape not in self._graphs:
            if self._pool is None:
                slots = max(count*capacity for count, capacity in self.graph_shapes)
                self._pool = allocate_cache(model, 1, slots)
            count, capacity = shape
            def view(tensor):
                return tensor[0, :count*capacity].unflatten(0, shape)
            cache = [(view(keys), view(values)) for keys, values in self._pool]
            self._graphs[shape] = DecodeGraph(model, count, capacity, cache=cache)
        self.graph = self._graphs[shape]
        return self.graph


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


def _packed_attention(q, k, v, cache, group_size, layout):
    from flash_attn import flash_attn_varlen_func
    offsets, maximum, slots = layout
    # Scatter only real tokens into the independent contiguous decode slots.
    n = slots.numel()//group_size
    for dst, src in zip(cache, (k, v), strict=True):
        dst.flatten(0, 1).index_copy_(0, slots, src[0, :n].repeat_interleave(group_size, dim=0))
    return flash_attn_varlen_func(q[0], k[0], v[0], offsets, offsets, maximum, maximum, causal=True)[None]


def _packed_prefill(model, ids, lengths, sizes, cache, group_size):
    """Keep local positions and isolate prompts in one variable-length FA2 call."""
    total = sum(sizes)
    # Limit kernel specializations. The alignment tail is a separate, discarded
    # segment. Small padding savings do not justify the per-layer cache scatter.
    pad = (-total) % 128
    if len(sizes) == 1 or 8*(total+pad) > 7*ids.numel():
        return None
    device = ids.device
    offsets = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
    last = offsets[1:].long()-1
    rows = torch.repeat_interleave(torch.arange(len(sizes), device=device), lengths, output_size=total)
    positions = torch.arange(total, device=device)-offsets[rows]
    stride = cache[0][0].size(1)
    branches = rows[:, None]*group_size + torch.arange(group_size, device=device)
    slots = (branches*stride+positions[:, None]).flatten()
    tokens = ids[rows, positions]
    if pad:
        offsets = F.pad(offsets, (0, 1), value=total+pad)
        tokens = F.pad(tokens, (0, pad), value=model.config.pad_token_id)
        positions = F.pad(positions, (0, pad))
    layout = offsets, max(max(sizes), pad), slots
    hidden = cached_forward(model, tokens[None], positions[None], cache, group_size, packed=layout)
    return hidden[0, last]


def cached_forward(model, ids, positions, cache, group_size, lengths=None, *, packed=None):
    """Prompt prefill or one incremental token. Positions are local to each branch."""
    c, r = model.config, model.runtime
    cosine, sine = rotary_values(positions, c, r.compute_dtype)
    x = model.model.embed_tokens(ids).to(r.compute_dtype)
    tile = 4096 if r.mlp_tile is None and ids.numel() >= 32768 else r.mlp_tile
    for layer, state in zip(model.model.layers, cache, strict=True):
        a = layer.self_attn
        q, k, v = a.project_qkv(layer.input_layernorm(x), cosine, sine)
        if packed is None:
            y = _attention(q, k, v, state, lengths, group_size, r.attention == "flash_attention_2")
        else:
            y = _packed_attention(q, k, v, state, group_size, packed)
        del q, k, v
        x = a.project_output(y, x)
        del y
        x = layer.mlp(layer.post_attention_layernorm(x), residual=x, tile=tile)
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
            raise MemoryError(f"RL KV cache needs {need/1024**3:.2f} GiB. Lower rl_token_budget or rl_group_size.")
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
    sizes = list(map(len, prompts))
    width = max(sizes)
    if not min(sizes) or width + max_new_tokens > c.max_position_embeddings:
        raise ValueError("Prompt plus completion exceeds the model context")
    b = len(prompts)
    shape = next((s for s in policy.graph_shapes
                  if b*group_size <= s[0] and width+max_new_tokens <= s[1]), None)
    if shape:
        # Bound the number of shape-specialized prefill kernels. Extra right
        # padding does not enter the causal prefix or the cache sequence length.
        capacity = min(c.max_position_embeddings, shape[1]) - max_new_tokens
        width = max(width, min((width+15)//16*16, capacity))
    tokens = torch.tensor([p + [c.pad_token_id]*(width-len(p)) for p in prompts], device=device)
    lengths = torch.tensor(sizes, dtype=torch.int32, device=device)
    graph = None
    if shape and max_new_tokens > 1:
        graph = policy.decoder(model, shape).fit(b*group_size)
    cache = graph.cache if graph else allocate_cache(model, b*group_size, width+max_new_tokens)
    # Bound prefill activations even when a large decode batch has long
    # prompts. Every chunk writes directly into its own branch slots.
    chunk = max(1, policy.prefill_budget//width) if policy.prefill_budget else b
    last_rows = []
    for offset in range(0, b, chunk):
        part = tokens[offset:offset+chunk]
        start, stop = offset*group_size, (offset+len(part))*group_size
        slots = [(k[start:stop], v[start:stop]) for k, v in cache]
        if policy.pack_prefill:
            packed = _packed_prefill(model, part, lengths[offset:offset+chunk], sizes[offset:offset+chunk],
                                     slots, group_size)
            if packed is not None:
                last_rows.append(packed)
                continue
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
