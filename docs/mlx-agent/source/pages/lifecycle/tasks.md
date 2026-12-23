# Durable inference tasks

Use `task` for classification, text embeddings, music generation, transcription, speech
synthesis, image generation and understanding, video generation and
understanding, and 3D mesh generation that must outlive the calling process. The engine retains
accepted inputs, status, results and output files.
CLI and MCP clients use the same task IDs and storage. Existing synchronous
`convert decide` and `convert music` commands remain available.

Tasks require an existing compatible local model and its installed backend.
For classification, text embeddings, transcription and speech synthesis, the
planner only inspects installed packages that support the requested task.
It checks again before execution so a queued job can detect backend changes.
Embedding models must be supported by the MLX Embeddings runner.

When a conversion command can reuse a task endpoint, it checks the local
receipt, running process, model path and advertised tasks. It does not poll
every gateway for status. Use `serve discover` to inspect live gateway state.

Tasks do not download weights or install a runtime. Inspect supported kinds with:

```bash
python3 scripts/mlx-agent task capabilities --json
```

Capabilities describe the contract; they do not certify a selected model's
readiness, output quality or memory fit.

To inspect optional media settings for one local model, add
`--model-path /absolute/local/model`. This reads a bounded `config.json` without
loading weights or creating a task store. The response adds `model.path` and
`model.config_sha256`; clients can compare this binding before confirming a job.

Video and mesh entries include a `denoiser_cache` descriptor: supported `modes`,
the `off` default, an `approximate` flag and `cache_memory_mib` bounds/default.
Adaptive reuse is offered for single-model Wan2.1 text-to-video and TripoSG only.
Other architectures advertise only `off` with an `unavailable_reason`.
The feature-cache allowance is 8–4,096 MiB, default 256 MiB; it is separate from
model weights and allocator memory. Reuse can change frames or geometry.
Planners recheck the same eligibility rules when accepting generation settings.

## Start a task

Save a UTF-8 JSON file using schema `task-request/1`. Classification uses the
same `state` and typed `questions` content as `convert decide`:

```json
{
  "schema": "task-request/1",
  "kind": "classification",
  "model_path": "/absolute/local/classification-model",
  "parameters": {
    "state": "A customer requests a refund for a duplicate charge.",
    "questions": {
      "route": {
        "type": "choice",
        "instructions": "Which team should handle this request?",
        "criteria": ["billing", "technical support"]
      }
    }
  }
}
```

Music uses kind `music_generation`:

```json
{
  "schema": "task-request/1",
  "kind": "music_generation",
  "model_path": "/absolute/local/music-model",
  "parameters": {
    "caption": "A quiet piano instrumental",
    "lyrics": "[instrumental]",
    "duration": 15,
    "steps": 30,
    "seed": 42
  }
}
```

Music defaults to instrumental lyrics, 15 seconds, 30 steps and seed 42 when
those settings are omitted. Duration is greater than zero and at most 360
seconds, steps are 1–30, and seed is an unsigned 32-bit integer. Caption and
lyrics limits are 2,000 and 10,000 characters. Requests are limited to 1 MiB.

Speech tasks use `task-request/2`. Transcription accepts an absolute WAV, FLAC
or MP3 path, an optional lowercase language code and optional `words`; with
`"words": true` the `transcribe/1` result adds each word's start and end time
(Whisper models). The engine copies the
audio into private task storage before accepting the task; later execution
uses and verifies that snapshot even if the original file changes or disappears.

```json
{
  "schema": "task-request/2",
  "kind": "transcribe",
  "model_path": "/absolute/local/speech-model",
  "parameters": {"audio_path": "/absolute/audio.wav", "language": "en"}
}
```

Speech synthesis accepts text and optional backend-supported `voice`, `speed`
and `lang_code` values. Omitted options retain the operation's own defaults.
Successful synthesis publishes a WAV only after the engine validates that it
contains readable audio. Durable speech tasks use the speech operation's
600-second execution timeout; the task request has no timeout override.

```json
{
  "schema": "task-request/2",
  "kind": "speak",
  "model_path": "/absolute/local/speech-model",
  "parameters": {"text": "Hello from a local speech model."}
}
```

Image tasks also use `task-request/2`. Image generation accepts a prompt and
optional `width`, `height`, `steps` and `seed`; omitted values use the existing
image operation defaults. The operation validates its supported ranges. A
successful task retains `output.png` only after the selected backend's Pillow
runtime confirms the PNG can be fully decoded.

```json
{
  "schema": "task-request/2",
  "kind": "image_generation",
  "model_path": "/absolute/local/image-model",
  "parameters": {"prompt": "A quiet forest at dawn"}
}
```

Image understanding accepts an absolute PNG, JPEG or WebP `image_path`, a
prompt, and optional `max_tokens`, `temperature` and `max_pixels`. The engine
copies the image into private task storage before accepting the task and uses
that verified snapshot during inference. The result retains the full
`describe/1` text and the exact input artifact reference.

```json
{
  "schema": "task-request/2",
  "kind": "image_understanding",
  "model_path": "/absolute/local/vision-model",
  "parameters": {"image_path": "/absolute/photo.webp", "prompt": "Describe the scene."}
}
```

Video tasks also use `task-request/2`. Video understanding accepts an absolute
MP4, MOV or M4V `video_path`, a prompt, and the existing description options
`fps`, `temperature`, `max_tokens` and `max_pixels`. The engine snapshots the
video before acceptance and preserves the full `describe/1` result with its
canonical input reference. A backend that cannot decode video reports
`video_unsupported`.

```json
{
  "schema": "task-request/2",
  "kind": "video_understanding",
  "model_path": "/absolute/local/vision-model",
  "parameters": {"video_path": "/absolute/clip.mp4", "prompt": "What changes?"}
}
```

Video generation also accepts `denoiser_cache` (`off` or `adaptive`) and
`cache_memory_mib` (8..4096, default 256). Adaptive residual reuse applies to
single-model Wan2.1 T2V and may change generated frames. Its result metadata
reports actual reuse; jobs above the feature budget use full computation.

Video generation accepts a prompt and optional `width`, `height`, `frames`,
`fps`, `steps` and `seed`. Omitted values use the existing video planner's
defaults; model-specific size alignment, frame rules, limits and defaults stay
with that planner. The selected backend's OpenCV environment must decode a
video stream and report a positive duration before the task publishes
`output.mp4`.

```json
{
  "schema": "task-request/2",
  "kind": "video_generation",
  "model_path": "/absolute/local/video-model",
  "parameters": {"prompt": "A slow camera pan across a quiet lake."}
}
```

```bash
python3 scripts/mlx-agent task start --request /absolute/request.json --json
python3 scripts/mlx-agent task status --id TASK_UUID --json
python3 scripts/mlx-agent task list --limit 20 --json
python3 scripts/mlx-agent task list --active --limit 20 --json
python3 scripts/mlx-agent task result --id TASK_UUID --json
python3 scripts/mlx-agent task cancel --id TASK_UUID --json
python3 scripts/mlx-agent task verify-model --id TASK_UUID --json
```

Replace `TASK_UUID` with the returned `data.task.id`. Start captures the request
privately before returning. The task supervisor reserves the model's memory
estimate and holds a shared host compute lease, so tasks run beside other model
jobs that fit. An exclusive host owner or an estimate that does not fit becomes
a retained, actionable failure; tasks do not queue.
Status and history never launch inference. History is newest first, accepts a
limit of 1–100, and reports `has_more` when additional records exceed the limit
or response size bound. `list --active` applies both limits after filtering
for saved `starting` and `running` states. Use `status` to reconcile a task's
current state.

For a running, one-off Qwen-Image 2.1 task, `status --json` can include a
`data.progress` object with schema `task-progress/1`, `phase` (`generating`
or `finalizing`), `completed_steps`, `total_steps`, and monotonic
`elapsed_seconds` since generation began. Progress starts with the denoising
loop. Finalizing begins when denoising finishes and can include image decoding,
saving and artifact checks. The task state still determines the outcome.

## State, cancellation and results

States are `starting`, `running`, `succeeded`, `failed` and `cancelled`.
Cancellation records intent first. The supervisor sends TERM to its owned
execution group, waits up to five seconds, then uses KILL if necessary and
waits up to five more seconds. `cancelled` requires confirmation that the group
stopped. Uncertain process ownership produces an error without signaling an
unrelated process. A lost supervisor is reported as interrupted; unresolved
execution continues to block host compute. Inspect that error before retrying.

Results preserve the underlying `decide/1`, `music/1`, `transcribe/1`,
`separate/1`, `speak/1`, `generate/1`, `video/1` or `describe/1` metadata. Classification
answers and media descriptions are model judgments. Successful music and
speech synthesis confirm an output WAV; image generation confirms a fully
decodable PNG; video generation confirms a decodable MP4 video stream with
positive duration. Tasks do not rate output quality. Generated media artifacts
have a content hash, and retrieval refuses a missing or changed output. Task
completion does not confer a conversion verification or comparison award.

`result` includes an owned JSON artifact reference with path, SHA-256 and byte
size. Small results are also returned inline; results over 8,192 bytes use
`inline: false`. Command responses are bounded to 12,288 bytes; fewer history
rows or an artifact reference keep the response valid JSON. Read the referenced
local file for a larger result. Request text and process command lines are not
included in task summaries.

Before reusing a retained request, `verify-model` checks the recorded model,
backend manifest and executable identity against their current local values.
Success returns the task ID, model path, recorded fingerprint and `matches: true`.
A changed or missing dependency returns a structured error. This read-only check
does not start inference, claim compute, or change the task record. Historical
status and results remain accessible when the model has changed or disappeared.
Verification describes the files at check time; a later Start captures its own
current identity and checks it again during execution.

## Agent access through MCP

Hosts with the plugin installed expose these actions as `/mlx-task` (Codex:
`$mlx-agent:mlx-task`), backed by the same grammar. See
[Agent integration](../introduction/agents.md).

The `mlx_agent_execute` tool accepts capability `task`. Pass a task
command in `arguments`; the narrow grammar always requests JSON output:

```json
{
  "name": "mlx_agent_execute",
  "arguments": {
    "capability": "task",
    "arguments": "start --request /absolute/request.json --state-dir /absolute/task-state"
  }
}
```

Use the same capability for `status`, `list`, `result`, `cancel`, `verify-model`,
`storage-status`, `storage-budget`, `expire-media` and `media-provenance`.
Status, result, cancel, verify-model, expire-media and media-provenance take the
returned task ID. Storage-budget takes `--bytes`. Expire-media confirmation uses
the preview's `--confirm` digest. Prompt content stays inside the request file.
Quote paths containing spaces; MCP paths must be absolute and obey its existing
bounded argument grammar. Large results use the same local artifact references
as CLI calls, so the MCP response does not contain truncated result JSON.

## Local storage

Default storage is `~/Library/Application Support/mlx-agent/tasks` on macOS and
`${XDG_STATE_HOME:-~/.local/state}/mlx-agent/tasks` elsewhere. `tasks.sqlite3`
holds records; `artifacts/<UUID>/` holds that task's request, logs and outputs.
Directories and files are private to the current user. Task storage refuses
symlink traversal. Accepted input content is retained only after explicit Start;
the caller's original request and model files are not changed.

Every task command accepts an absolute `--state-dir`. Pass the same value from
each client to share the same history. It does not create a separate host compute
lease. The app and other clients must use commands rather than edit the database.

There is no automatic deletion of task history or artifacts, and these outputs
are independent of comparison caches. Keep sensitive input files, task snapshots,
logs and generated media private. Copy a chosen output explicitly when exporting.

Model provenance records file identities and hashes of small JSON files, plus
backend manifest and executable identity. The engine checks these before work
and before success. This metadata fingerprint does not hash every weight byte
or promise identical outputs across runs. Unavailable runtime version facts are
left absent.

## Generate a 3D mesh

Use `task-request/2` with kind `mesh_generation`, a compatible local model,
and an absolute `image_path`. Optional `steps`, `seed`, `resolution`,
`guidance` and `max_faces` use the same model-specific settings as
`convert mesh`. Omitted settings keep the model's defaults.

TripoSG also accepts `denoiser_cache: "adaptive"` and `cache_memory_mib`
(8..4096, default 256). The cache forecasts transformer residuals during
stable steps and may change geometry. It is off by default. Jobs above the
feature budget use full computation; result metadata reports actual reused
steps and the feature-memory reservation.

TRELLIS.2 loads the components needed for the requested resolution and reuses
them while its task worker remains resident. Worker memory status can report the
resident component names, load counts, load times and checkpoint file sizes;
checkpoint sizes are not measurements of resident RAM.

The engine retains a verified copy of the input image and publishes an owned
`output.glb` artifact with the `mesh/1` result. Status, cancellation and result
verification use the same task commands as the other media kinds. Tasks never
download model weights or install a backend.

TRELLIS.2 accepts an ordered `views` array of absolute image paths and an
optional absolute `guide` GLB path. Video generation accepts optional `image`
and `audio` paths. The engine retains and verifies each conditioning file;
requests with additional conditioning accept at most 16 files and 2 GiB total.
These requests produce `task-run/3` records. Primary-image-only
mesh and text-only video requests continue to produce `task-run/2` records.
Consumers that open conditioned jobs must support `task-run/3`.

## Segment an image

Use `task-request/2` with kind `image_segmentation`, a local SAM 2 checkpoint
(`model_type` `sam2` or `sam2_video`, one unsharded `model.safetensors`), an absolute
`image_path`, a `box` of four integer pixel coordinates `[x0, y0, x1, y1]` and
a `mask_threshold`. Optional `points` (`[x, y]` pairs) and `labels` (`1` to
include, `0` to exclude) refine the selection; the two lists must have the
same length. Coordinates apply to the image after its EXIF orientation, and
the box and every point must lie inside it.

The task needs the installed `sam2` backend. The engine publishes an owned
`output.png` artifact with the `segment/1` result: a single-channel mask at the
image size, 255 inside the selection and 0 outside. The result also reports the
input image digest, the image dimensions, the threshold and the model's IoU
score.

## Separate audio

Use `task-request/2` with kind `source_separation`, a local source-separation
model (Mel-Band-RoFormer for vocals, SAM-Audio for a prompted sound) and an
absolute `audio_path`. Optional `part` is `stem` (default: the vocals or the
prompted sound) or `rest` (everything else); SAM-Audio needs a `prompt` such as
`drums`, and Mel-Band-RoFormer takes none.

For a SAM-Audio excerpt up to 10 seconds, include
`"anchors": [["+",0.5,0.85],["-",1.0,1.35]]` alongside `prompt` in
`parameters`. The same [time span rules](local-inference.md) apply when
selecting either the stem or the remainder.

```json
{
  "schema": "task-request/2",
  "kind": "source_separation",
  "model_path": "/absolute/local/separation-model",
  "parameters": {"audio_path": "/absolute/mix.wav", "part": "rest"}
}
```

The task needs the installed `mlx-audio` backend. The engine publishes the
requested part as an owned `output.wav` artifact with the `separate/1` result;
`part` in the result names it. Run one task per part.

## Task storage

`mlx-agent task storage-budget --bytes N` enables a submission high-water mark
for task-owned artifacts; use `--bytes 0` to disable it. `storage-status` shows
the configured mark and a bounded inventory. A submission is refused when its
staged inputs and request would put the inventory above the mark. Existing
running jobs can grow after the check, so the mark is not an output reservation.

`mlx-agent task expire-media --id ID` previews the owned media for a settled
task. Repeat the command with `--confirm` and the preview's confirmation value
to expire those files. Requests, results, hashes, and task history remain;
source files and exports are not removed. Interrupted expiration can be retried
with the same confirmation value. `mlx-agent task media-provenance --id ID`
reads the preserved request, result, and media references after expiration.

## Text embeddings

Use `task-request/2`, kind `embedding`, and parameters `input` (1–128 nonempty
text strings) and optional `max_length` (1–8192 tokens, default 512). The pinned
MLX Embeddings backend supports BERT, ModernBERT, Qwen3, XLM-RoBERTa, LFM2,
Llama bidirectional and Gemma3 text embedding adapters. The checkpoint must be an
embedding model compatible with its adapter; a shared architecture name alone
does not establish the model's intended task. Image and multimodal embeddings
are not exposed by this text operation.

Results use `embed/1` with a finite rectangular `embeddings` array and its
`dimensions`. The backend's trained pooling and normalization are retained.
Existing local tokenizer files are required; remote code and downloads are refused.
For repeated requests with selectable weight residency, use a [typed endpoint](serve.md#typed-model-endpoints).
