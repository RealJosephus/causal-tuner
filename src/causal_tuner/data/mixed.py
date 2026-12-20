"""Indexed prepared sources. Shuffle whole, single-objective accumulation groups."""

from collections import defaultdict
import copy
import math
import random

from .pipeline import DataPipeline, collate, compact, digest, footprint, normalize
from .rl import decode_prompt, sampling_shapes


def training_pipeline(args, tokenizer, vocab, context):
    if not isinstance(args.dataset_name, list):
        source = DataPipeline(args, tokenizer, vocab)
        if source.processing.get("objective") != "rl" and not args.dataset_repeats:
            return source
        sources = [source]
    else:
        sources = []
        for name in args.dataset_name:
            current = copy.copy(args)
            current.dataset_name = name
            sources.append(DataPipeline(current, tokenizer, vocab, multiple=True))
    return PreparedMix(args, sources, context)


class PreparedMix:
    """Only the row index, verifier and prompt length are needed for planning."""

    def __init__(self, args, sources, context):
        import pyarrow.compute as pc
        self.args, self.sources = args, sources
        self.repeats = args.dataset_repeats or [1]*len(sources)
        self.identity = digest(["prepared-mix-v1", [s.identity for s in sources]])
        if args.dataset_repeats:
            self.identity = digest([self.identity, self.repeats])
        self.source_count = sum(s.source_count*n for s, n in zip(sources, self.repeats, strict=True))
        self.pools = []
        self.has_rl = False
        self.max_prompt = 0
        for index, source in enumerate(sources):
            if source.processing.get("objective") != "rl":
                self.pools.append((index, range(source.source_count), args.total_batch_size))
                continue
            self.has_rl = True
            # load_from_disk and Hub parquet loads are indexed in physical row order.
            table = source.dataset.data
            sizes = pc.list_value_length(table.column("prompt_ids"))
            groups = defaultdict(list)
            shapes = sampling_shapes(args, source.processing["max_sequence_length"])
            for row, (rule, length) in enumerate(zip(table.column("verifier"), sizes, strict=True)):
                n = length.as_py()
                if not n or n > source.processing["max_sequence_length"]:
                    raise ValueError(f"RL prompt at row {row+1} exceeds the prepared limit")
                if n + args.rl_max_new_tokens > context:
                    raise ValueError(f"RL prompt at row {row+1} exceeds the model context limit")
                self.max_prompt = max(self.max_prompt, n)
                batch = next(b for b, capacity in shapes if n + args.rl_max_new_tokens <= capacity)
                groups[rule.as_py(), batch, self._bucket(n)].append(row)
            self.pools.extend((index, rows, batch) for (_, batch, _), rows in groups.items())

    @staticmethod
    def _bucket(n):
        # Keep short QA batches tight and long-tail batches full.
        width = 32 if n <= 128 else 128
        if n > 2048:
            # Eight bins per doubling avoid sparse tails on long documents.
            width = 1 << ((n-1).bit_length()-4)
        return ((n-1)//width+1)*width

    def _groups(self, epoch):
        rng = random.Random(self.args.seed + epoch)
        updates = []
        for index, pool, size in self.pools:
            width = size * self.args.gradient_accumulation_steps
            for _ in range(self.repeats[index]):
                rows = pool
                if self.args.shuffle:
                    rows = list(pool)
                    rng.shuffle(rows)
                for pos in range(0, len(rows), width):
                    updates.append((index, rows[pos:pos+width], size))
        if self.args.shuffle:
            rng.shuffle(updates)
        return updates

    def plan(self, epoch, fraction):
        updates = self._groups(epoch)
        take = math.ceil(len(updates) * fraction)
        return take, sum(math.ceil(len(ids)/size) for _, ids, size in updates[:take])

    def batches(self, epoch=0, skip=0):
        for index, ids, size in self._groups(epoch):
            count = math.ceil(len(ids)/size)
            if skip >= count:
                skip -= count
                continue
            if skip:
                raise ValueError("Mixed cursor splits a gradient accumulation group")
            source = self.sources[index]
            for offset in range(0, len(ids), size):
                batch = self._batch(source, ids[offset:offset+size])
                batch["_accumulate"] = count
                yield batch

    @staticmethod
    def _batch(source, ids):
        limit, budget = source.processing["max_sequence_length"], source.stage_budget
        rl = source.processing.get("objective") == "rl"
        group = []
        used = 0
        for i in ids:
            row = source.dataset[i]
            if footprint(row) + used > budget:
                raise MemoryError("A prepared batch exceeds the data stage budget")
            if rl:
                record = decode_prompt(row, limit, source.vocab)
            else:
                tokens = row.get("input_ids")
                if not tokens or len(tokens) > limit or any(len(v) != len(tokens) for v in row.values()):
                    raise ValueError("Invalid prepared SFT token lengths")
                record = compact(normalize(row, limit, source.vocab))
                record["_source_count"] = 1
            used += footprint(record)
            if used > budget:
                raise MemoryError("A decoded batch exceeds the data stage budget")
            group.append(record)
        if rl:
            return {"_rl": group, "_source_count": len(group)}
        return collate(group, budget)
