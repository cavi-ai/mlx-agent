# LoRA and fuse

LoRA trains an adapter on a cached base model; fuse merges the adapter back into standalone weights.

Cache discovery honors `HF_HUB_CACHE`, then the legacy `HUGGINGFACE_HUB_CACHE`, then `HF_HOME/hub`, then `XDG_CACHE_HOME/huggingface/hub`. With none set, it uses `~/.cache/huggingface/hub`. An explicit `--hf-cache` takes precedence. Training never downloads a missing base.

## Train

Inspect prerequisites independently before preparing a training plan:

```bash
python3 scripts/mlx-agent lora inspect --repo <repo> --data ./my-dataset --batch-size 4 --json
```

The read-only report checks training executable availability, cached base
architecture and both dataset splits. Each split records an example count and
SHA-256 when valid, or a classified error and remediation. Missing optional
`--repo` or `--data` inputs appear as blockers. Blockers are report data, so a
successful inspection exits zero even when `ready` is false. Invalid command
arguments still fail. Inspection loads no model, downloads nothing and creates
no plan, output or receipt. It does not measure memory fit or authorize training;
preview and confirmation recheck the inputs.

```bash
python3 scripts/mlx-agent lora start --repo <repo> --data ./my-dataset --iters 1000
python3 scripts/mlx-agent lora start --repo <repo> --data ./my-dataset --iters 1000 --confirm --preview-hash <hash>
python3 scripts/mlx-agent lora status
```

Both `<dir>/train.jsonl` and `<dir>/valid.jsonl` are required. Use one JSON object per line. Each split uses one format, either a `text` string, a `messages` array of `{role, content}`, or a `prompt` and `completion` pair. Each split must contain at least `--batch-size` examples (default 4). Allowed ranges are 1–100000 for `--iters`, 1–64 for `--batch-size`, 1e-6–1e-2 for `--learning-rate`, and -1–128 for `--num-layers`.

For a cached base, preview reads `config.json` and checks its `model_type` against
the MLX-LM model registry. Installed package sources take precedence over the
bundled registry; no model weights or repository runtime code are loaded for
this check. Unsupported architectures, malformed configs and standalone
speculative drafters are refused before a job starts. The captured base identity
records the model type, declared loader and registry source. This architecture
check does not establish successful training or output quality.

`--hf-cache /absolute/cache/path` selects the same cache for base identity and
the local-model gate. Keep this option identical between preview and confirmation.

### Track one training run

A confirmed start returns `started`, the receipt and its `receipt_path`. Match the
receipt's `run_id` and `preview_hash` in `lora status --json`. The trainer can
start only after its receipt has been saved. It reads private, streamed copies
of the two splits, each checked against the reviewed digest.

A stop can return `cancelling` while a child is still running or its group
cannot be inspected. Poll status until `cancelled` before starting another job.
A successful native run requires exit code zero and verified output files.
The tensor checks cover types, shapes and full, nonoverlapping byte ranges.

### Train a model to return a label

Use a cached, instruction-tuned MLX-LM text-generation model with a chat
template. Write the full classification instruction and input as the prompt,
and put the exact label in the completion.

```jsonl
{"prompt":"Label this request as billing or support. Return only the label.\nI was charged twice.","completion":"billing"}
{"prompt":"Label this request as billing or support. Return only the label.\nI cannot sign in.","completion":"support"}
```

Pass `--mask-prompt` to inspection, preview and confirmation. This trains on
the completion tokens and also works with chat rows ending in a nonempty
assistant answer.

```bash
mlx-agent lora inspect --repo mlx-community/Qwen2.5-0.5B-Instruct-4bit --data ./labels --batch-size 1 --mask-prompt
mlx-agent lora start --repo mlx-community/Qwen2.5-0.5B-Instruct-4bit --data ./labels --batch-size 1 --mask-prompt
mlx-agent lora start --repo mlx-community/Qwen2.5-0.5B-Instruct-4bit --data ./labels --batch-size 1 --mask-prompt --confirm --preview-hash <hash>
```

For a first comparison, try Qwen2.5 Instruct at
[0.5B](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit),
[1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), or
[7B](https://huggingface.co/mlx-community/Qwen2.5-7B-Instruct-4bit).
Use the same held-out split and instructions for each candidate and its base
model. Include a majority-label baseline and report per-label recall, macro F1,
and missing or out-of-label answers along with accuracy. Keep that held-out
split out of training and validation.

Use the completed receipt to [serve the trained adapter](serve.md#serve-a-trained-adapter)
through the chat API. The typed classification
endpoint serves supported classifiers such as Laya through `/v1/systemone`.
Laya uses its own encoder and decision head and is outside the MLX-LM LoRA
training path.

## Fuse

```bash
python3 scripts/mlx-agent fuse start --repo <repo> --adapter ./adapter
python3 scripts/mlx-agent fuse start --repo <repo> --adapter ./adapter --confirm --preview-hash <hash>
python3 scripts/mlx-agent fuse status
```

The fusion preview includes the adapter configuration and tensor file digests.
Changing either file requires a new preview. A native launch also needs a
cached base, an installed runtime and a fresh output path. Match the run ID
and preview hash in `fuse status --json` to track the resulting model.

## Serve the result

### Evaluation suites and reviews

The Lab workspace operations `training-preview` and `training-evaluate` accept
either the legacy `prompt` and optional `max_tokens`, or a `prompt_suite` object
with `id`, `name`, and `prompts`. Each prompt contains `id`, `text`, and
`max_tokens`. Suites contain 1–16 uniquely identified text prompts, each limited
to 8,000 characters and 1–512 output tokens. Mixing the two request forms is
refused. Preview binds prompt order and settings to the training receipt and
base/adapter identities before confirmation.

Each variant loads once and generates every prompt with temperature zero and
seed 42 reset per prompt. A version-2 report retains all paired samples. Partial
results or changed inputs are refused. Legacy version-1 reports keep their
single-prompt format. New history rows record suite names and prompt counts.

`training-review` accepts `evaluation_id`, the retained `artifact_sha256`,
`prompt_id`, a preference (`baseline`, `adapter`, `tie`, or `neither`), and
optional notes up to 2,000 characters. Preferences are appended as separate
records under the workspace reviewer identity; they never rewrite generation
reports. Inspection returns the latest recorded preference per prompt alongside
the verified report. Reviews do not establish model quality or training success.

```bash
python3 scripts/mlx-agent serve start --repo <repo> --runtime mlx_lm --adapter-path ./adapter
```

Train on a quantized base, fuse to keep the quant, serve either the adapter or the fused model.

The serve command above is a preview; review it and confirm with its hash to
launch. Both training and fusion require local inputs, an installed runtime,
and a fresh output path. Keep every argument identical between preview and
confirmation. Inspect job status and logs before using outputs; starting a job
does not establish successful training or fusion. These model jobs are not
configuration rollback transactions. Training retains actual exit results,
verified adapter content identity, and pinned base/dataset inputs. A completed
adapter can produce a linked base-versus-adapter evaluation with matching prompt
and sampling settings. See [Experiments and training](laboratory.md) for retained
evaluations and the separate video-training qualification gates.
