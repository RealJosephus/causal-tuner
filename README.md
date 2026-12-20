# Causal Tuner

Causal Tuner provides single-device training, dataset preparation, checkpoint continuation, and weight export for Qwen2 decoders with proportional RoPE. It integrates with Hugging Face Hub for data and checkpoint storage, and with Weights & Biases for optional run tracking.

## Model files

Point `--repo-id` at a native `Qwen2ForCausalLM` directory or Hub repository with `config.json`, standard safetensors weights, `tokenizer.json` and `tokenizer_config.json`. Single-file and indexed sharded weights are supported. Training uses the stored projection layout and the original scale of `lm_head` throughout loading, loss computation, adapter merging and export. Model repository Python code is never imported.

The [configuration loader](src/causal_tuner/modeling/config.py) reads the model dimensions, head counts, context limit, normalization settings, vocabulary size and special token IDs from `config.json`. It expects full attention, Q/K/V biases, a SiLU-gated MLP and independent embedding and output tables. The nested `rope_parameters` object must specify `rope_type: "proportional"`, `rope_theta` and `partial_rotary_factor`. Each active coordinate pairs with its counterpart in the second half of the head. Frequencies use the full head width. The remaining channels in each half pass through unchanged.

Both ordinary and QAT updates use `num_attention_heads × head_dim` for the query width and `num_key_value_heads × head_dim` for the key and value widths. The query width can differ from `hidden_size`. Fresh base projections, embeddings and output weights use `initializer_range`. Loading a checkpoint replaces these weights with the stored tensors.

Use the model's tokenizer for preparation and training. Its IDs must be contiguous and its pad and EOS settings must match the model. The weight tables can contain additional padding rows. Training examples can only reference tokenizer IDs, while the output projection retains the full configured vocabulary width. Exports preserve the base `generation_config.json` when supplied, including suppression of unused rows.

## Installation

Training runs on `cuda:0` with compatible PyTorch, Triton, and FlashAttention 2 installations. Use `CUDA_VISIBLE_DEVICES` to select a GPU, and install the required CUDA backends for your platform. CPU execution is available for small-model development checks.

```bash
python -m pip install .
python -m pip install packaging ninja
python -m pip install 'flash-attn>=2.7,<3' --no-build-isolation
```

The package requires Python 3.11 or newer, PyTorch 2.8 or newer, and Triton 3.4 or newer. Triton is installed automatically on Linux; other platforms need a compatible backend installation. Use a CUDA-enabled PyTorch build compatible with the host driver. Install FlashAttention 2 against that PyTorch build; compilation from source requires the CUDA toolkit. See the [FlashAttention installation instructions](https://github.com/Dao-AILab/flash-attention#installation-and-features).

The standard installation includes data processing, Hub access, W&B, and bitsandbytes. Datasets 5.1 is supported. Dependency ranges are listed in [pyproject.toml](pyproject.toml). The optional `cut` loss backend also requires `cut-cross-entropy`.

## Train

```bash
CUDA_VISIBLE_DEVICES=0 causal-tune \
  --repo-id /models/base-model \
  --dataset-name /data/train.jsonl \
  --max-sequence-length 4096 --num-train-epochs 3 \
  --save-optimizer-state --save-steps 10 \
  --output-dir causal-tuner-output
```

Paths, lengths, and step counts in the examples are placeholders for the intended run. `--repo-id` accepts a local model directory or a Hub model repository. `--dataset-name` accepts a local data source or a Hub dataset repository.

`--num-train-epochs` sets an epoch-based run. A positive `--max-steps` overrides epochs and sets a step horizon. Its default is `-1`. Streaming epoch-based runs require an integer epoch count. For RL, see [how skipped updates count](#sampling-and-updates).

| Command | Purpose |
|---|---|
| `causal-tune` | Train or continue from a checkpoint. |
| `causal-tune-prepare` | Prepare data for later training. |
| `causal-tune-export` | Export weights from a saved checkpoint. |
| `causal-tune-merge` | Merge an exported LoRA adapter into standalone model weights. |

Use `--help` with each command for its options. Training and preprocessing defaults are defined in [arguments.json](src/causal_tuner/arguments.json), with constraints in [arguments.py](src/causal_tuner/arguments.py). Dashed and underscored option names are equivalent. Boolean options accept a bare switch, an explicit value, or `--no-...`.

### Training configuration

The default configuration uses rank-256 LoRA on the seven decoder projections, BF16 base weights and computation, and FP32 trainable weights, gradients, and Adam state. LoRA uses unit scaling.

`--lora-train-embed` and `--lora-train-lm-head` independently enable embedding and output-table training. `--quantization nf4` applies only to frozen decoder projections. `--param-dtype` controls frozen base storage. `--precision-recipe reference_bf16` changes trainable weights, gradients, and optimizer state to BF16. Full-parameter AdamW training is also available, subject to persistent-state memory checks.

`--qat` enables occasional quantization-aware LoRA updates. After each ordinary optimizer update there is a 5% chance of one additional update at the same learning rate. It reuses the same accumulated batches, token weights and MaskGIT masks. The seed, base-weight identity and ordinary update number determine the draw, including after a resume. Step limits, learning-rate schedules, checkpoints and the data cursor count ordinary updates. Logs include the cumulative `qat_updates` count. When a logged update includes QAT, its `qat` entry records the formats, loss and gradient norm.

Each extra update simulates rounding on the seven merged decoder projections (`base + B @ A`) and trains their LoRA parameters. The two weight tiers are equally likely.

- The 4-bit tier samples GGUF-style K-block weights with floating-point or 8-bit inputs, or NVFP4 weights and inputs. For GGUF-style steps, the Q4_K_M-style layout and the random mixed layout are equally likely. The mixed layout samples Q6_K or Q8_0 for some projections and uses Q4_K for the rest. Both layouts favor higher precision for V and FFN down projections.
- The 8-bit tier samples Q8_0 weights with floating-point or Q8_0 inputs, or row-wise INT8 or E4M3 FP8 weights with per-token inputs of the same format.

K after RoPE and V use the same cache precision. Each extra update draws it independently of the weight and input profile, with 80% probability for the original compute precision, 10% for Q8_0 and 10% for Q4_0. The input embedding and output head use floating-point computation. Their training flags apply to ordinary updates.

These simulations use range-based fitting for K-block scales. A specific GGUF export can use a different calibration matrix and tensor allocation. NVFP4 uses 16-value E2M1 blocks, E4M3 block scales, a tensor-wide weight scale and a fixed unit input tensor scale. Matrix multiplication runs at the configured compute precision. The usual adapter and merged-model export commands use the learned floating-point parameters.

Gradient accumulation sums weighted negative log-likelihood and gradients across an optimizer update, then divides once by `max(total_effective_weight, 1)`. AdamW applies weight decay to matrices. Padding-token lookup suppresses the configured padding row's gradient.

Warmup starts at zero and counts completed optimizer updates. It must fit within a known update horizon; a one-update run skips warmup. `--learning-rate-end` is the absolute final learning rate for a decay schedule.

## Text reinforcement learning

Prepare each source separately. Pass `--rl` to `causal-tune-prepare` for prompts that have a machine-checkable answer. The input needs three fields per row.

```jsonl
{"messages":[{"role":"user","content":"Mira took the bus to Rome. Where did she go and how did she get there?"}],"target":{"groups":[["Rome","Roma"],["bus"]]},"verifier":"answer_groups"}
{"messages":[{"role":"user","content":"What is 7 times 6? Answer with the number."}],"target":"42","verifier":"numeric"}
{"messages":[{"role":"user","content":"Give one primary color in the RGB model, in lowercase."}],"target":["red","green","blue"],"verifier":"exact_match"}
{"messages":[{"role":"user","content":"Return a JSON object with the key count and integer value three."}],"target":{"count":3},"verifier":"json_match"}
{"messages":[{"role":"user","content":"Make 48 with 3, 3 and 8. Give only the expression."}],"target":{"numbers":[3,3,8],"goal":48},"verifier":"expression"}
```

The final message is a user request. Earlier text turns can include system messages and assistant history. The tokenizer renders the chat with `add_generation_prompt=True`. Only messages enter the prompt. Set `--max-sequence-length` to the input limit at preparation time. Oversized inputs and invalid targets fail with a row number. RL preparation produces three columns, `prompt_ids` (int32 list), `target` (one JSON serialization) and `verifier`. It supports the same local and Hub destinations as SFT preparation, including `--hub-dataset-repo-id`.

```bash
causal-tune-prepare --repo-id /models/base-model --rl \
  --dataset-name /data/questions.jsonl --max-sequence-length 1536 \
  --output-dir /data/prompts

causal-tune --repo-id /models/base-model --dataset-format prepared \
  --dataset-name /data/prompts --rl-group-size 2 \
  --rl-max-new-tokens 64 --save-optimizer-state --output-dir run-rl

causal-tune --repo-id /models/base-model --dataset-format prepared \
  --dataset-name /data/prompts /data/more-prompts /data/packed-sft \
  --dataset-repeats 2 2 1 \
  --total-batch-size 1 --gradient-accumulation-steps 2 \
  --num-train-epochs 1 --save-optimizer-state --output-dir run-mixed
```

Multiple prepared sources can also be supplied by repeating `--dataset-name`. The training command reads the objective and preparation settings from each manifest. Each input must use the training tokenizer. The model context must fit the prompt plus the generation limit. Indexed loading is required for RL and multiple sources. Use the same source order, revisions and sampling settings to resume. The original single-source SFT path retains its processing signature checks.

### Sampling and updates

The trainer uses on-policy RLOO on the current weights. A batch groups prompts from one source by verifier and approximate length. Prefill runs once per prompt. Independent responses share the initial prompt state and then use separate KV cache slots. Sampling uses temperature 1, all tokenizer IDs including modality tokens, and no truncation of the probability distribution. The output stops at the first configured EOS or the generation limit. Weight-table padding beyond the tokenizer is excluded from both sampling and policy loss. FA2 runs can reuse a CUDA graph for incremental decoding on unquantized weights. Use `--no-rl-cuda-graph` to disable it.

The same `--microbatch-token-budget` that bounds gradient packs also chunks padded prefill work. For large batches the decoder reuses the KV buffers across graph sizes, compacting live responses as others finish. Cached graph storage stays allocated during SFT updates.

#### Mixing short and long prompts

Sampling adapts to prompt length by default. The positive `--rl-token-budget` defaults to 131,072. For example, the following training arguments support short questions and long documents from one prepared source.

```bash
causal-tune --repo-id /models/base-model --dataset-format prepared \
  --dataset-name /data/prompts --rl-token-budget 131072 \
  --rl-group-size 4 --rl-max-new-tokens 256 \
  --output-dir run-rl-lengths
```

The planner halves concurrency until `count × (longest prompt in the batch + generation limit)` fits the budget. It starts at up to 512 prompts or 2,048 concurrent responses, whichever allows fewer prompts, and always permits one complete group. Use `--rl-batch-size` to override this starting count. A single oversized prompt runs alone and still needs enough device and host memory. The example allows up to 256 prompts of 256 tokens, 128 prompts of 768 tokens, 8 prompts of 16,128 tokens, or one 131,072-token prompt. Preparation must allow the longest prompt, including its chat template.

On unquantized CUDA FA2 runs, prefill packs uneven prompts into isolated variable-length segments when this saves at least one eighth of the padded positions after alignment. Each prompt starts at position zero. Prompts with similar lengths keep the dense path when packing would save little.

All decode graphs reuse one KV allocation. Its capacity in token slots is at most `rl_group_size × max(rl_token_budget, longest_prompt + rl_max_new_tokens)`. The budget counts positions before branching and excludes weights, gradients, activations and other workspaces. With `--no-rl-cuda-graph`, the same planner applies and each sampling batch releases its KV storage before trajectory training.

Changing the budget or generation limit can change update membership and step counts. Gradient accumulation still counts batches, and every prompt keeps all its candidates. Use the same settings on resume. This is separate from SFT packing and from `--microbatch-token-budget`, which can combine independent trajectories after scoring. It never splits a single long context.

The [local verifiers](src/causal_tuner/verifiers.py) score the decoded response up to the first EOS or the configured limit, excluding the EOS marker. They trim outer whitespace, normalize line endings and never execute generated code. The row selects the rule.

| Verifier | Target and reward |
|---|---|
| `exact_match` | A string or list of complete alternatives. Exact matches earn 1. |
| `substring_match` | For `{"groups":[["Tokyo","東京"],["Kyoto","京都"]],"count":2}`, each group earns credit once if any of its literal, case-sensitive strings occurs anywhere in the response, including a truncated response. Reward is the number of matched groups divided by `count`, capped at 1. Optional `min_hits` (default 1) sets the threshold below which reward is zero. |
| `numeric` | A decimal string. A single equal decimal value earns 1. |
| `json_match` | An object or list of object alternatives. Matching values, keys and types earn 1. Duplicate keys are invalid. |
| `expression` | An object with `numbers` and `goal`. Exact operand counts and a correct arithmetic result earn 1. Uses rational arithmetic. |
| `answer_groups` | Each requested fact has its own list of aliases. Reward is the fraction of groups found in prose. Optional `"numbered":true` binds explicit numbers to their questions. An unnumbered answer can still earn full credit. |
| `paired_items` | For `[["Mira","Rome"],["Sam","Lima"]]`, each key needs its own value before the next key, newline or semicolon. Swapped values earn no credit. |
| `choice_parts` | Each alternative is a list of fields. The set of all recognized fields must match one complete alternative. |
| `time_plan` | A list of events such as `[{"starts":[540,600],"duration":30}]` uses minutes after midnight. Read clock times in task order and check allowed starts, end times if supplied, and overlap. |
| `graph_solution` | `{"vertices":3,"edges":[[0,2],[1,2]]}` accepts any valid topological order. Adding `"colors":2` requires one color per vertex, numbered from 1, with distinct colors on each edge. |
| `scored_answer` | A list of groups such as `[{"answers":["blue","red"],"reward":1},{"answers":["green"],"reward":0.4}]`. Each group supplies its own reward in [0, 1]. Single-line whole answers ignore case, spacing, curly apostrophes and a final period. Groups must be disjoint after normalization. Unmatched or truncated responses earn 0. |
| `list_items` | For `{"items":["red","blue","green"],"count":2}`, give two distinct items on separate lines, in either order. A complete exact set earns 1. Otherwise credit is 0.75 times the number of matching items divided by the requested count. Duplicate items, blank lines and excess guesses earn 0. |

Use `answer_groups` for several questions about the same passage. Each mention earns credit once. Matching normalizes Unicode width, case, apostrophes and whitespace and checks word and decimal boundaries. The trainer rejects whole prompt echoes and long verbatim passage copies except for an exact reference. These rules check lexical matches and cannot reliably detect negation or wrongly assigned facts in unlabeled prose.

A single fact can specify `"abstain":{"answers":["I don't know"],"reward":0.5}`. Only a complete, standalone refusal earns that reward. A correct factual mention can earn credit before EOS. With RLOO, half credit gives zero advantage only when the other candidates average 0.5.

For `substring_match`, supply nonempty groups of unique strings with `1 <= min_hits <= count <= len(groups)`. Matches can overlap and include quoted or negated mentions. Choose unambiguous alternatives and leave out strings that the model could copy from the prompt.

Other responses earn zero. `rl_reward` is the mean sampled reward and `rl_success_rate` is the fraction earning 1. Keep targets and verifiers consistent when preparing multiple sources. All supplied chat history stays in the prompt on every pass and is excluded from the policy loss. To change datasets between runs, start the next run from a [merged model](#merge-an-adapter) with a fresh output directory and optimizer.

For each response the advantage is its reward minus the mean reward of the other responses to that prompt. The loss is the negative sum of action log probabilities weighted by that advantage, averaged over all sampled responses in the update. Only generated tokens contribute, including a sampled EOS. Equal-reward groups contribute zero and need no gradient recomputation. If every group ties, the trainer consumes the batch without advancing AdamW, applying weight decay or advancing the learning-rate counter.

SFT retains its packed rows, masks and token weighting. MaskGIT and optional QAT replay apply to SFT only. Each mixed epoch uses one pass per source by default. Supply one positive integer per prepared source with `--dataset-repeats`. With RL first and SFT second, `--dataset-repeats 3 1 --num-train-epochs 1` uses each RL prompt three times with fresh samples and each packed SFT row once. Reverse the counts to repeat SFT. The scheduler independently shuffles each pass, keeps partial tails separate and shuffles whole accumulation groups together. It never recycles data to fill a batch. `--num-train-epochs` scales the entire mixture. A fractional epoch takes a prefix of the shuffled groups. Use the same repeat counts to resume. `--no-shuffle` preserves source and bucket order.

When RL is present, checkpoint numbers, `--max-steps`, `--stop-after-updates` and `step` count scheduled groups including all-tie groups. The separate `optimizer_updates` counter drives the learning rate. Logs include `objective`, `optimizer_skipped`, `rl_reward`, `rl_informative_groups`, `rl_generated_tokens` and `rl_truncation_rate`. RL `valid_tokens` measures gradient replay work. `rl_generated_tokens_per_second` uses sampled tokens and the whole step duration.

## Data

### Raw records

Local raw data can be JSONL, a JSON array, CSV, TSV, or Parquet. Remote datasets are loaded through Hugging Face Datasets. Raw text receives no additional EOS token.

For chat records, use `--dataset-text-field messages`. Assistant-only and last-assistant-only loss modes require generation spans in the chat template. Assistant `loss` and `weight` values can be non-negative floats. Token weighting uses the last overlapping generation span.

Chat templates use a bounded compilation cache. The `tojson` filter defaults to `ensure_ascii=False` and accepts explicit `ensure_ascii`, `indent`, `separators`, and `sort_keys` options. CSV and TSV readers allow long fields within the data budget, including quoted multiline records, and restore temporary field limits after each read.

EndPrompt changes logical positions without expanding the token sequence to the logical length. Packing inserts no separator between records. Attention boundaries and prediction targets remain separate across records, repeated segment labels, and masked gaps.

`--maskgit-probability` enables same-position supervision for assistant image tokens with explicit bidirectional attention groups. A selected image grid retains at least one positive-weight target without increasing its sampled mask count.

### Prepared datasets

```bash
causal-tune-prepare --repo-id /models/base-model \
  --dataset-name /data/train.jsonl --output-dir /data/prepared

causal-tune --repo-id /models/base-model \
  --dataset-name /data/prepared --dataset-format prepared \
  --max-steps 100 --save-optimizer-state --save-steps 10
```

Preparation uses `Dataset.from_generator` and removes columns whose values can be reconstructed exactly for every record. Input IDs are stored once; default masks, labels, segment IDs, positions, and unit weights are reconstructed during training. Non-default fields retain their values. Stored fields are variable-length lists without added padding: IDs and positions use int32, masks use int8, and weights retain float64 precision until batch construction. Local output uses `Dataset.save_to_disk` and can be read with `datasets.load_from_disk`.

Generation and saving use bounded row batches and a temporary build cache. Completed output is committed atomically. A `manifest.json` file records preprocessing and tokenizer signatures and checksums of the native files. Training requires a supported prepared format with matching metadata.

Reuse the same preprocessing options during training. Templates, EndPrompt, and packing are not applied a second time. Epoch planning uses the prepared record count without iterating token batches. Local prepared datasets use memory mapping.

### Batches and execution packs

`--total-batch-size` counts input records or stored packed rows per logical batch. `--gradient-accumulation-steps` combines logical batches into one optimizer update. `--max-sequence-length` limits each input or packed row, rather than the combined token count of a logical batch.

Each logical batch compacts valid tokens into one tensor row while preserving positions, attention boundaries, and prediction targets. Padding, internal gaps, and empty tail rows are excluded from projection and MLP computation.

Before device transfer, `--microbatch-token-budget` groups independent attention spans into execution packs. Its default is 12288 tokens. Compatible short packs can be combined across accumulated logical batches within the same optimizer update. Each pack is one forward/backward microbatch. A span larger than the target runs intact on its own. Zero preserves the original grouping.

This grouping preserves optimizer-update membership, supervision weights, MaskGIT sampling, data cursors, and the learning-rate schedule. It does not require preparing the dataset again. `--packing` separately controls how short raw records form logical input packs.

### Buffering and streaming

Tokenization, shuffle, packing, batch construction, and synchronous CPU prefetch have byte limits. Records and batches that exceed their stage budget raise an error. Batch loss weights use FP32. Transient Hub failures use capped-backoff retries; reopened streams verify the delivered prefix before continuing. Permanent failures stop the operation.

Epoch-based streaming reads to EOF without a counting pass and requires an integer number of epochs. Source counts are committed after successful updates. When a source count is known, it defines a fixed decay horizon of 105% of the estimated total, with progress capped at the estimate per epoch. After warmup, decay starts at the source position committed by the last warmup update. Unknown counts use update-based warmup followed by a constant learning rate. A positive `--max-steps` sets the update horizon instead. Continuation retains the saved plan and cursor.

## Execution and memory

CUDA attention uses FlashAttention 2 with the configured query and KV head counts and supports packed sequences. Projections and MLPs use LoRA backward operators, SwiGLU, and bounded workspaces. The fused projection loss processes supervised rows in tiles. RMSNorm, RoPE, and NF4 decoding use CUDA kernels. CPU and `vanilla` attention paths provide small-model reference implementations. CUDA execution does not silently fall back to them.

`--gradient-checkpointing auto` selects activation retention, caching, and checkpointing from the model configuration and the tokens in each execution pack. The automatic cache policy applies to rank-256 LoRA, frozen tables, unquantized BF16 base/compute, FP32 trainable state, FlashAttention 2, and single-layer checkpoint groups. It uses the configured layer dimensions and the available device memory to limit its cache budgets. Other configurations use checkpointing. The selection rules are defined in [execution.py](src/causal_tuner/training/execution.py).

Explicit `enabled` always checkpoints, while `disabled` retains activations. `--remat-group-size` adds an outer checkpoint over a group of layers. `--remat-inner-checkpoint False` retains intermediate activations during group replay instead of adding inner layer checkpoints. Groups of size one are unchanged.

| Option | Behavior |
|---|---|
| `--mlp-chunk-size` | Token rows per MLP tile. Unset selects from the execution pack; zero disables outer tiling. |
| `--projection-chunk-size` | Token rows per projection tile. Zero uses an untiled base projection with bounded adapter and backward workspaces. |
| `--mlp-cache-budget-gib` | Budget for saved LoRA MLP intermediates on non-checkpointed layers. Unset uses the automatic policy; zero disables caching. |
| `--attention-cache-budget-gib` | Budget for saved FlashAttention 2 outputs in checkpointed layers. Unset uses the automatic policy; zero disables caching. Explicit positive values require single-layer FlashAttention 2 checkpointing. |
| `--activation-offload` | `auto` makes bounded CPU storage available to checkpointed layers; `none` disables it; `cpu` enables it explicitly. |

Automatic cache budgets are capped using available device memory and estimates for other activations, workspaces, gradients, and Adam state. Cache budgets cover saved intermediates, not total GPU allocation or temporary workspaces. Execution choices are captured during the forward pass for checkpoint replay. Saved intermediates remain immutable during backward. A repeated backward on a retained graph recomputes cached attention outputs.

Tile sizes can change BF16 rounding and FP32 gradient-reduction order. Frozen BF16 pre-normalization can reconstruct normalized inputs from saved outputs when weight magnitudes are within the supported range, which also changes backward rounding. Other normalization paths use input-based derivatives.

`--loss-token-budget` limits projected rows per fused-loss tile. Rows without supervision skip projection. The optional `--loss-implementation cut` backend requires a frozen output head and uses its own tiling and dtype-dependent gradient filtering. `--cut-chunk-size` controls its outer chunks.

`--gpu-memory-budget-gib 0` lets CUDA manage available GPU memory. A positive value adds an explicit memory limit and an attention-workspace guard. `--host-memory-budget-gib`, `--checkpoint-host-budget-gib`, and `--pinned-memory-budget-gib` bound host storage and activation offload. Checkpoint and pinned budgets must fit within the host budget. Offload uses pageable storage, a worker, and bounded pinned staging buffers. Exceeding a configured limit raises an error.

## Save and resume

`--save-steps` controls periodic checkpoints and defaults to zero. `--save-optimizer-state` includes Adam state and defaults to false. Enable optimizer-state saving when continuation is required; Hub training checkpoints require it. `--save-total-limit` controls the number of retained local checkpoint directories.

Use `--stop-after-updates` to save and stop after a specified number of updates in the current invocation while preserving the training schedule. Repeating the training command loads the latest compatible checkpoint and continues the saved plan. Continuation requires matching dependencies, configuration, model, and dataset signatures. Missing optimizer state is rejected rather than recreated.

| File | Contents |
|---|---|
| `state.safetensors` | Trainable weights, saved Adam tensors and scalar steps, and Torch RNG state. |
| `manifest.json` | Checksums, Python/NumPy RNG state, data cursor, schedule, tracking identity, and compatibility metadata. |

Local checkpoints commit atomically. Tensor serialization uses bounded staging independently of file size, with a default staging limit of 64 MiB. Checkpoint state remains in one standard safetensors file.

## Hugging Face Hub

Authenticate with `hf auth login` or `HF_TOKEN` when required. To prepare data on the Hub and train with Hub checkpoints:

```bash
causal-tune-prepare --repo-id /models/base-model \
  --dataset-name source-owner/raw-data --dataset-split train \
  --dataset-text-field text --dataset-streaming \
  --max-sequence-length 4096 --packing \
  --hub-dataset-repo-id account/prepared-data

CUDA_VISIBLE_DEVICES=0 causal-tune --repo-id /models/base-model \
  --dataset-name account/prepared-data --dataset-format prepared \
  --dataset-text-field text --dataset-streaming \
  --max-sequence-length 4096 --packing \
  --max-steps 1000 --save-steps 50 --save-optimizer-state \
  --hub-model-repo-id account/training-run
```

Output repositories default to public visibility with manually approved gated access: `--hub-private False --hub-gated manual`. The repository page is public, while gated downloads require an approved user token. `--hub-private` and `--hub-gated auto|off` change these settings. Access settings are applied and verified before uploads. No output repository is created unless an output repository option is supplied.

Hub preparation uses a temporary native Dataset cache, calls `Dataset.push_to_hub`, and uploads the preprocessing manifest. The library manages Parquet compression and file sharding. It does not retain a prepared copy in `output_dir`. Serialization row counts are bounded using the largest prepared record and the data-stage budget, independently of file sharding.

Hub prepared data uses `datasets.load_dataset`; `--dataset-streaming` selects its iterable loader. Data and manifest use one resolved commit per invocation. Model weights, configuration, and the default tokenizer also share one commit. A separate processor source can be selected explicitly.

`--revision` and `--dataset-revision` select source revisions. When omitted, each invocation resolves the current default-branch commit. Continuation still checks that the resolved inputs match the saved identities.

### Hub checkpoints

`--hub-model-repo-id` stores checkpoints under `checkpoint/` in a model repository. Each save creates one Git commit. The Hub client reads a seekable safetensors stream directly from stable tensors, pre-uploads it, and commits it with the manifest. Training pauses during transfer to keep tensors at one optimizer step. A complete local checkpoint copy is not required for upload.

Restore pins one commit, downloads and verifies the state file into temporary disk storage, and copies tensor slices with bounded staging. Temporary disk space must accommodate the state file. The temporary file is released after restore.

Earlier checkpoints remain in repository history. Local `--save-total-limit` does not prune Hub history, and deleting a current path does not reclaim its historical storage. Final exports are published at the repository root in a separate commit alongside `checkpoint/`.

## Export weights

Training completion exports the configured adapter or model and tokenizer files. An incomplete or completed checkpoint can also be exported independently:

```bash
causal-tune-export --checkpoint causal-tuner-output/checkpoint-00000010 \
  --output-dir adapter-step-10 --format adapter

causal-tune-export --checkpoint account/training-run \
  --checkpoint-revision COMMIT_SHA \
  --output-dir merged-step-10 --format model --device cuda:0
```

Export writes a new local directory. Model weights are written to one `model.safetensors` file, with tensors merged individually and serialized in bounded chunks. It reads Hub repositories without changing their settings or creating commits. Omitting `--checkpoint-revision` resolves the current default branch. Export defaults to the saved output format and CPU loading; NF4 export requires a suitable CUDA device. `--format model` can merge a LoRA checkpoint into base weights. NF4 merges are identified as dequantized-base merges.

Saved base and processor revisions are reused and their identities checked. `--repo-id`, `--revision`, `--processor-repo-id`, and `--processor-revision` allow assets to be relocated while preserving those identities.

Independent export does not load training data, allocate an optimizer, restore training RNG, start W&B, or modify the source checkpoint. Exports commit atomically and include tokenizer files. Final export in Hub mode uses temporary disk space, which is released after upload. A failed final export can be retried from a completed checkpoint without loading optimizer state. Repeating an already completed and exported run exits without further updates.

## Merge an adapter

Use `causal-tune-merge` when the adapter has already been exported and a training checkpoint is not available:

```bash
causal-tune-merge --adapter causal-tuner-output/adapter-00000010 \
  --output-dir merged-model

causal-tune-merge --adapter account/adapter --adapter-revision COMMIT_SHA \
  --repo-id account/base-model --revision BASE_COMMIT_SHA \
  --output-dir merged-model --device cuda:0 --dtype bfloat16
```

From an uninstalled source checkout, set `PYTHONPATH` to `src` and run `python -m causal_tuner.merge` with the same options.

`--adapter` accepts a local directory or Hub repository containing `adapter_config.json` and `adapter_model.safetensors` exported by Causal Tuner. The base model defaults to `base_model_name_or_path` in the adapter configuration; `--repo-id` overrides its location. Use the same base weights and revision used for training. Remote adapter and base revisions are resolved to immutable commits before download. Model architecture and adapter tensor keys and shapes are checked before loading base weights.

The command merges `base + (lora_alpha / r) * B @ A`, restores any saved embedding and output tables, and writes one `model.safetensors` file, model configuration and tokenizer files to a new local directory. No sharding option is needed: weights are merged individually and written in bounded chunks without an extra whole-model CPU copy. Tokenizer files come from the adapter when it includes `tokenizer.json`, otherwise from the base model. Existing output directories are rejected, and source files are left unchanged. The output is committed atomically and is not uploaded to the Hub.

Loading and merging default to CPU. `--dtype` controls base storage and output precision; its default comes from the base configuration, falling back to BF16. Merge arithmetic uses FP32. The command loads the base model and adapter without training data or optimizer state, reusing the host memory budget checks used by checkpoint export. It supports the seven-projection LoRA format exported by this project, including optional trained embedding and output tables; other adapter variants are rejected. Merging always uses unquantized base weights, including for NF4-trained adapters. To merge against the dequantized NF4 base instead, use `causal-tune-export --format model --device cuda:0` with the training checkpoint.

## Tracking

The terminal shows completed optimizer steps, percentage, loss, step duration, and estimated remaining training time after every update. ETA uses the most recent 20 updates after the invocation's first warmup update. It excludes Triton-reported compilation and disk-cache loading, model loading, checkpoint saving, and logging. Remaining time is unavailable until a timing sample exists, or when streaming has no known update total; sequence lengths can change the estimate. The timing window restarts on continuation while the completed step count is restored.

Enable W&B with `--use-wandb`, after `wandb login` or setting `WANDB_API_KEY`. `--wandb-project`, `--wandb-run-name`, and optional `--wandb-entity` select the project, display name, and user or team.

The run ID, project, and entity are stored in local and Hub checkpoints. Continuation uses that identity through the SDK resume API. Changing project or entity for an existing tracked checkpoint is rejected.

At `--logging-steps` intervals and completion, JSON output and W&B record loss, learning rate, gradient norm, token counts, tokens per second, update duration, and data progress. They also include `progress_percent`, `eta_seconds`, `training_seconds`, `training_elapsed_seconds`, `mean_step_seconds`, and `compilation_seconds`. `--track-memory` adds GPU/host memory and offload metrics. Raw `elapsed_seconds` includes compilation within the update; `training_seconds` subtracts the compiler's reported time. Both exclude checkpoint saves, logging, and lookahead performed outside the timed update.

Charts use optimizer `step` as a custom axis, separate from W&B's append-only event counter. Replaying updates after an interruption can produce repeated optimizer-step values. Checkpoints remain in the selected local or Hub destination. Failed training finishes the W&B invocation with a nonzero exit status.

## Development checks

The test suite includes numerical and gradient comparisons, tensor-storage checks, data processing, checkpoint replay, offload, export, and continuation. Backend probes run before model weights are allocated. Optional-backend tests can be skipped when their dependencies are unavailable.

In a development environment with the required dependencies installed:

```bash
python -m pip install pytest httpx
python -m pytest -q -ra
python -m causal_tuner.smoke --device cpu
python -m causal_tuner.smoke --device cuda --offload
python -m causal_tuner.smoke --device cuda --bf16 --offload
```

Smoke commands use small model shapes to exercise training, saving, and continuation. Their inputs and scope are defined in [smoke.py](src/causal_tuner/smoke.py).
