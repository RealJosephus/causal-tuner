"""On-policy REINFORCE with a per-prompt leave-one-out baseline."""

from dataclasses import dataclass

from ..data.pipeline import collate, compact, footprint
from ..verifiers import score
from .rollout import generate


def advantages(rewards):
    if len(rewards) < 2:
        raise ValueError("RLOO requires multiple responses to each prompt")
    total = sum(rewards)
    return [(len(rewards)*r-total)/(len(rewards)-1) for r in rewards]


def trajectory(prompt, response, advantage):
    # Drop the last input, retaining its label. Each action, including sampled
    # EOS, is predicted from exactly the context that preceded it.
    prefix = len(prompt)-1
    ids = prompt + response[:-1]
    n = len(ids)
    return compact({"input_ids": ids, "segment_ids": [1]*n, "attention_mask": [1]*n,
                    "position_ids": range(n), "_source_count": 1,
                    "prediction_targets": [0]*prefix + response,
                    "prediction_weights": [0.]*prefix + [advantage]*len(response)})


@dataclass
class RolloutStats:
    batches: int = 0
    prompts: int = 0
    responses: int = 0
    informative: int = 0
    reward: float = 0.
    successes: int = 0
    generated: int = 0
    prompt_tokens: int = 0
    truncated: int = 0
    verifier: str = ""

    def metrics(self):
        return dict(objective="rl", verifier=self.verifier, rl_prompts=self.prompts,
                    rl_responses=self.responses, rl_reward=self.reward/self.responses,
                    rl_success_rate=self.successes/self.responses,
                    rl_informative_groups=self.informative, rl_generated_tokens=self.generated,
                    rl_prompt_tokens=self.prompt_tokens,
                    rl_truncation_rate=self.truncated/self.responses, optimizer_skipped=not self.informative)


def rollout_batches(model, policy, args, batches, stats):
    size = args.rl_group_size
    budget = args.data_buffer_budget_mib * 1024**2 // 4
    for batch in batches:
        stats.batches += 1
        rows = batch["_rl"]
        if not stats.verifier:
            stats.verifier = rows[0]["verifier"]
        if any(row["verifier"] != stats.verifier for row in rows):
            raise ValueError("An RL update must share one verifier")
        responses = generate(model, policy, [row["prompt_ids"] for row in rows], size, args.rl_max_new_tokens)
        if len(responses) != len(rows)*size:
            raise ValueError("Incomplete rollout group")
        stats.prompts += len(rows)
        stats.prompt_tokens += sum(len(row["prompt_ids"]) for row in rows)
        stats.responses += len(responses)
        for i, row in enumerate(rows):
            group = responses[i*size:(i+1)*size]
            rewards = []
            prompt = policy.tokenizer.decode(row["prompt_ids"]) if row["verifier"] == "answer_groups" else None
            for response in group:
                eos = response[-1] in policy.eos
                text = policy.tokenizer.decode(response[:-1] if eos else response)
                reward = score(row["verifier"], row["target"], text, complete=eos, prompt=prompt)
                if not 0 <= reward <= 1:
                    raise ValueError("An RL reward must be finite and in [0, 1]")
                rewards.append(reward)
                stats.successes += int(reward == 1)
                stats.generated += len(response)
                stats.truncated += int(not eos)
            stats.reward += sum(rewards)
            if min(rewards) == max(rewards):
                continue
            stats.informative += 1
            for response, a in zip(group, advantages(rewards), strict=True):
                record = trajectory(row["prompt_ids"], response, a)
                if footprint(record) > budget:
                    raise MemoryError("One trajectory exceeds the data stage budget")
                yield collate([record], budget)
