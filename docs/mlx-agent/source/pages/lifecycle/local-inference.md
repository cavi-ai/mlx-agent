# Local inference

Task-specific commands run compatible local model directories through declared
backends. Choose a model with [Intake](intake.md), install its [backend](backends.md)
if needed, and finish [conversion](convert.md) before running these commands.

These commands execute directly; they do not use the preview/confirmation contract
of downloads and lifecycle starts. Review inputs, output paths, and resource needs.

For retained classification and media results, including generated meshes,
and cancellation across client exits,
use [Durable inference tasks](tasks.md).

When a live typed endpoint (`serve start --runtime tasks`) already serves the same
model directory and advertises the task kind, `convert speak`, `music`, `generate`,
`video` and `describe` submit the job to that endpoint instead of loading the model
again. The output artifact is written to `--out`, and the result carries
`served: {port, task_id}`. A busy endpoint returns `model_busy`. The endpoint
runs each job for at most the verb's default `--timeout`; a longer `--timeout`
returns `served_timeout_limit` before submission. A failed artifact transfer
returns `artifact_incomplete` and leaves nothing at `--out`. With no such
endpoint, the command runs locally.

## Speech

```bash
python3 scripts/mlx-agent convert transcribe --path /absolute/local/asr-model --audio ./recording.wav --json
python3 scripts/mlx-agent convert transcribe --path /absolute/local/whisper-model --audio ./vocals.wav --words --json
python3 scripts/mlx-agent convert speak --path /absolute/local/tts-model --text "Hello." --out /absolute/output/speech.wav --json
```

Transcription accepts an audio file and optional `--language`. `--words` prints
start and end times in seconds below the transcript. With `--json`, the timings
are returned as `words: [{word, start, end}]`. Models without word times, such as
Parakeet, return `words_unsupported`. When Whisper ends its text with a second or
more of the clip left, as it can on sung audio, decoding resumes from the last
heard segment. Speech output
requires a new absolute `.wav` path; voice, speed, and language depend on the model.
Speech generation has a 600-second execution timeout. For longer runs, pass
`--timeout` to `convert speak`; it accepts 1 to 7,200 seconds.

## Vocal separation

```bash
python3 scripts/mlx-agent convert separate --path /absolute/local/mel-roformer-model --audio ./song.wav --out /absolute/output/vocals.wav --rest /absolute/output/instrumental.wav --json
```

The audio backend splits a mix with Mel-Band-RoFormer checkpoints
(`model_type: mel_band_roformer`, such as `mlx-community/mel-roformer-kim-vocal-2-mlx`).
Use a published MLX checkpoint directly.
`--out` receives the vocal stem and the optional `--rest` receives the mix minus
that stem, both as new absolute 44.1 kHz stereo `.wav` paths. Long mixes run in
the checkpoint's `chunk_size` windows with `num_overlap` overlap. The default
timeout is 1,800 seconds; `--timeout` accepts 1 to 7,200.

## Stem separation

```bash
python3 scripts/mlx-agent convert separate --path /absolute/local/sam-audio-base --audio ./song.wav --prompt drums --out /absolute/output/drums.wav --rest /absolute/output/no-drums.wav --json
```

SAM-Audio checkpoints (`model_type: sam_audio`, such as `mlx-community/sam-audio-base`)
separate the sound `--prompt` names, one line of up to 500 characters such as
`drums`, `bass guitar`, or `backing vocals`. The T5 text encoder the checkpoint's
`config.json` names (`text_encoder.name`, `t5-base` for the published checkpoints)
is read from a folder of that name beside the checkpoint, such as
`/absolute/local/t5-base` from `google-t5/t5-base`. `--out` receives the stem and
the optional `--rest` receives the model's residual, both as new absolute 48 kHz
`.wav` paths the length of the mix. Each input channel is processed separately.
Mixes longer than 10 seconds run in
10-second windows with 3 seconds of crossfaded overlap. Vocal checkpoints refuse
`--prompt`; SAM-Audio checkpoints require it.

For SAM-Audio clips up to 10 seconds, add
`--anchors '[["+",0.5,0.85],["-",1.0,1.35]]'` to the prompted command.
Mark where the sound is present with `+` and absent with `-`. Times are
seconds from the start of the provided clip. Use 1–64 non-overlapping spans
inside the clip. Each span must reach at least one codec frame. Longer clips
require cropping because the chunked decoder would discard the timing.
The result reports the accepted spans. Always listen to the stem and residual.

## Music

```bash
python3 scripts/mlx-agent convert music --path /absolute/local/music-model --caption "A gentle piano melody" --lyrics '[instrumental]' --out /absolute/output/music.wav --duration 15 --steps 30 --seed 42 --json
```

The isolated audio backend supports MiniMax Music 3 from local weights. Duration
is a maximum request greater than zero and up to 360 seconds; steps range from
1 to 30. Lyrics may include section tags. Output is a new mono or stereo PCM
WAV. Reported duration, generation/load time, real-time factor, and memory do
not measure listening quality.

The checkpoint needs a real local tokenizer at `tokenizer/tokenizer.json` or
root `tokenizer.json`; a synthetic tokenizer fallback is refused. Already-exported
quantized checkpoints can be converted from a local `--source-path`, using the
model's layer policy while preserving tokenizer and scheduler assets.

Supported Music3 layouts automatically reuse causal depth-prefix work and
repeated prompt encodings. Retained workers can reuse caption/lyric encodings
across jobs. These paths preserve sampling controls and checkpoint precision;
floating-point changes can produce different audio from the same seed.

The `ace-step` backend runs ACE-Step 1.5 checkpoints such as `acestep-v15-turbo`
and `acestep-v15-xl-sft`. Pass the DiT folder inside the ACE-Step `checkpoints/`
folder; `vae` and `Qwen3-Embedding-0.6B` must sit beside it. When an
`acestep-5Hz-lm-*` planner sits there too, it plans the song's structure and
metadata before the DiT renders it. Automatic selection prefers the local 4B
planner, then 1.7B, then the first other available planner by name. Use
`--planner-mode off` to skip planning for a music render. When planning is on,
`--planner-temp` sets the sampling temperature (0 to 2). Set `--guidance`
(0 to 20) and `--shift` (0.1 to 10) to adjust diffusion separately.
The single-take
MLX planner uses the render seed. The JSON result includes a `fidelity`
object with the planner settings and a SHA-256 digest of generated audio
codes when available. Matching digests identify the same plan across takes.
For guided XL SFT text-to-music jobs the MLX runner checks the guidance
update against the XL reference and reports the mode and number of updates.
An incomplete count is marked `unverified`. Automatic selection skips
planner directories with missing weights or missing indexed shards.

Turbo checkpoints take 1 to 20 steps (8 is
typical) at shift 3; the others take up to 64 steps at guidance 7.

```bash
python3 scripts/mlx-agent convert music --path /absolute/ACE-Step-1.5/checkpoints/acestep-v15-turbo --caption "minimal tech house, four-on-the-floor kick" --out /absolute/output/music.wav --duration 120 --steps 8 --seed 7 --bpm 120 --time-signature 4 --json
```

`--bpm` (30 to 300), `--time-signature` (2, 3, 4 or 6 beats per bar),
`--key` (a note A-G, an optional `#`, `b`, `♯` or `♭`, and `major` or `minor`,
such as `"F# minor"`), `--reference` (an absolute audio file whose style the take
follows) and `--keep-caption` apply to ACE-Step checkpoints only. The planner
rewrites the caption before the DiT reads it unless `--keep-caption` is given;
the result's `planned` object holds the caption the DiT read and the tempo, key,
length, meter and language the planner chose. ACE-Step loads from a temporary
folder of links to the checkpoint files, so the model folder is never written.

`--task cover`, `--task repaint` and `--task complete` start from `--source`,
an absolute audio file, and the take keeps its length; `--duration` does not
apply and the planner does not run. A cover keeps the source's melody, rhythm,
chords and structure under the caption and lyrics; `--cover-strength` (0 to 1,
default 1) sets how much of the source it keeps. A repaint regenerates
`--repaint-start` to `--repaint-end` seconds and keeps the rest of the source.
A complete adds an accompaniment in the caption's style to a single track,
such as a vocal stem; each `--track` (`woodwinds`, `brass`, `fx`, `synth`,
`strings`, `percussion`, `keyboard`, `guitar`, `bass`, `drums`,
`backing_vocals`, `vocals`) names a part to add, and without `--track` it adds
a full accompaniment. Complete runs on base checkpoints only
(`acestep-v15-base`, `acestep-v15-xl-base`). Source tasks run in their own
process, never on a served endpoint, and the result reports `task`, `source`
and the cover strength, repaint window or tracks.

```bash
python3 scripts/mlx-agent convert music --path /absolute/ACE-Step-1.5/checkpoints/acestep-v15-turbo --caption "lo-fi jazz hip hop, Rhodes piano" --task cover --source /absolute/take/instrumental.wav --cover-strength 0.5 --out /absolute/output/cover.wav --steps 8 --json
python3 scripts/mlx-agent convert music --path /absolute/ACE-Step-1.5/checkpoints/acestep-v15-turbo --caption "trap, deep 808" --lyrics $'[verse]\nRun it local, run it fast' --task repaint --source /absolute/take/take.wav --repaint-start 10 --repaint-end 18 --out /absolute/output/repaint.wav --steps 8 --json
python3 scripts/mlx-agent convert music --path /absolute/ACE-Step-1.5/checkpoints/acestep-v15-xl-base --caption "boom bap, dusty drums, upright bass, Rhodes" --lyrics $'[verse]\nRun it local, run it fast' --task complete --source /absolute/take/vocals.wav --track drums --track bass --track keyboard --out /absolute/output/complete.wav --steps 50 --json
```

`convert compose` runs the planner on its own: it rewrites a caption into a
detailed one, structures the lyrics, and chooses tempo, key, length, meter and
language. `--bpm`, `--duration`, `--key`, `--time-signature` and `--language`
bind those values. A bound duration must be a whole number of seconds from 1
through 360. Nothing is rendered.

```bash
python3 scripts/mlx-agent convert compose --path /absolute/ACE-Step-1.5/checkpoints/acestep-v15-turbo --caption "boom bap, warm bass" --lyrics $'[verse]\nRun it local, run it fast' --bpm 96 --duration 30 --json
```

## Vision and classification

```bash
python3 scripts/mlx-agent convert describe --path /absolute/local/vision-model --image ./image.png --prompt "Describe this image." --json
python3 scripts/mlx-agent convert describe --path /absolute/local/vision-model --video ./clip.mp4 --prompt "Summarize this clip." --max-tokens 256 --json
python3 scripts/mlx-agent convert decide --path /absolute/local/classification-model --request ./request.json --json
```

Describe supports image or video input, bounded answer length, and media sampling
controls. Without `--image` or `--video` it answers the prompt (up to 16000
characters) from the text alone and always runs locally. Decide reads a JSON request with `state` and `questions` fields for a
compatible classification model. A text-generation model directory is not
interchangeable with these task-specific models.

## 3D generation

`convert mesh` generates a GLB from a local PNG, JPEG or WebP image through
TripoSG, TRELLIS.2 or Pixal3D. Supported resolutions and defaults come from the
converted model configuration. Use `--steps`, `--seed`, `--resolution`,
`--guidance` and `--max-faces` to select generation and export settings.

TripoSG automatically bounds point-query batches and compiles VAE query
execution for each generation. Fixed decoder conditioning is prepared once;
compiled queries retain no conditioning across jobs. Weights, sampling steps,
guidance and requested resolution are unchanged.

TripoSG defaults to 50 steps, resolution 512 and guidance 7. Adaptive denoiser
caching is optional and off by default:

```bash
python3 scripts/mlx-agent convert mesh --path /absolute/local/mesh-model --image /absolute/input/object.png --out /absolute/output/object.glb --denoiser-cache adaptive --cache-memory-mib 256 --json
```

Caching may change geometry. The feature budget is separate from model memory;
jobs above it use full computation. Adaptive mode requires TripoSG; other mesh
architectures use `--denoiser-cache off`. JSON metadata reports full/reused
steps and the feature-memory reservation. No sampling steps are removed.

## Image and video generation

Wan2.1 T2V supports optional adaptive denoiser caching. Add
`--denoiser-cache adaptive` to reuse transformer residuals during sufficiently
stable steps. This approximation can change generated frames. Caching is off
by default. `--cache-memory-mib 256` sets the retained-feature budget; jobs
that exceed it use full computation. JSON results include `denoiser_cache`
statistics with full and reused step counts, reserved bytes and refresh reasons.
For example, a short Wan2.1 clip can use
`--width 320 --height 192 --frames 33 --denoiser-cache adaptive --cache-memory-mib 256`.
Higher resolutions or frame counts need a larger feature budget to enable reuse.

```bash
python3 scripts/mlx-agent convert generate --path /absolute/local/image-model --prompt "A green apple on a table" --out /absolute/output/image.png --json
python3 scripts/mlx-agent convert video --path /absolute/local/video-model --prompt "A green apple rolling across a table" --out /absolute/output/video.mp4 --json
```

Use a new absolute output path ending in `.png` or `.mp4`. Width, height, steps,
frame counts, and task support depend on the backend/model. Command help gives
bounds and defaults:

```bash
python3 scripts/mlx-agent convert video --help
python3 scripts/mlx-agent convert describe --help
```

`convert generate --image /absolute/reference.png` (repeatable) conditions the
render on reference stills, so one character keeps its look across renders.
Qwen-Image 2.1 takes up to 10 references when the checkpoint keeps its vision
encoder: a conversion through the mflux backend writes `max_references` to
`config.json`. A text-only checkpoint refuses references with
`references_unsupported`. A referenced render runs in its own process, not on a
served endpoint.

Reference-enabled Qwen-Image 2.1 checkpoints require at least two steps. Reference
stills must be readable PNG, JPEG, or WebP files. The rendered PNG omits their
source paths.

```bash
python3 scripts/mlx-agent convert generate --path /absolute/local/image-model --prompt "The same figure on a stage" --image /absolute/input/figure.png --out /absolute/output/stage.png --json
```

Use `--timeout` to bound execution. Keep sensitive inputs and generated media
private. Synthetic adoption probes do not describe the privacy properties of
user-supplied inference inputs or their logs.
